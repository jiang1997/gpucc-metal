#include "gpu_compiler_metal.h"
#include "gpu_frontend_metal.h"
#include "gpu_lexer_metal.h"
#include "gpu_decl_pass_metal.h"
#include "gpu_func_codegen_metal.h"
#include "host_arm64_asm_metal.h"
#include "host_elf64_custom_sec_metal.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_set>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <limits.h>
#include <stdlib.h>

#ifndef METAL_SRC_DIR
#define METAL_SRC_DIR "."
#endif
#ifndef GPUCC_REPO_DIR
#define GPUCC_REPO_DIR ".."
#endif

static std::string gpucc_real_abs(const std::string& p) {
    char buf[PATH_MAX];
    if (realpath(p.c_str(), buf)) return std::string(buf);
    return HostVfsBuilder::norm_path(HostVfsBuilder::make_abs(p));
}

// Input TUs that are already absolute only need lexical normalization; avoid
// a realpath() syscall per TU on the hot path.
static std::string gpucc_input_abs(const std::string& p) {
    if (!p.empty() && p[0] == '/') return HostVfsBuilder::norm_path(p);
    return gpucc_real_abs(p);
}

static uint32_t gpucc_max_u32(uint32_t a, uint32_t b) { return (a > b) ? a : b; }

// Parallel stage thread count: uses all hardware cores (no artificial 8-core
// cap) and honors GPUCC_CPU_THREADS when set.
static size_t gpucc_stage_threads(size_t work_items) {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 1u;
    if (const char* env = getenv("GPUCC_CPU_THREADS")) {
        long v = strtol(env, nullptr, 10);
        if (v > 0) hw = (unsigned)v;
    }
    size_t n = std::min<size_t>(work_items, (size_t)hw);
    return (n == 0u) ? 1u : n;
}

// ============================================================
// Process-lifetime reusable compiler workspace
// ============================================================
// One unified-memory arena per stage is allocated once and reused by every
// gpucc_compile_metal call (zero per-call MTLBuffer alloc/dealloc churn).
struct GpuCompilerWorkspace {
    MetalTokenStreamSoA ts;
    MetalVfs vfs;
    MetalBuffer d_tus;
    MetalDeclOutput decl;
    MetalFuncCodegenOutput cgout;
    // Flat GPU remap tables (persist across compiles).
    MetalBuffer remap_jobs;
    MetalBuffer remap_decl;
    MetalBuffer remap_ro;
    MetalBuffer remap_static;
    MetalBuffer remap_helper;
    MetalBuffer remap_ext;
    MetalBuffer remap_err;
};

static std::mutex& gpucc_ws_mutex() {
    static std::mutex m;
    return m;
}

static GpuCompilerWorkspace& gpucc_ws() {
    static GpuCompilerWorkspace* ws = new GpuCompilerWorkspace();
    return *ws;
}

// Resets observable token-stream sizes while retaining all MTLBuffers.
static void gpucc_ts_reset_keep_buffers(MetalTokenStreamSoA& ts) {
    ts.src_size = 0;
    ts.total_tokens = 0;
}

bool gpucc_compile_metal(
    const GpuccCompileOptions& opts,
    MetalMachoOutput& out_macho,
    GpuccProfile* out_prof,
    std::string* out_error)
{
    auto t_total0 = std::chrono::high_resolution_clock::now();
    GpuccProfile prof;
    auto fail = [&](const std::string& msg) -> bool {
        if (out_error) *out_error = msg;
        if (out_prof) {
            auto t1 = std::chrono::high_resolution_clock::now();
            prof.total_wall_ms = std::chrono::duration<double, std::milli>(t1 - t_total0).count();
            *out_prof = prof;
        }
        return false;
    };
    if (opts.input_files.empty()) return fail("gpucc: no input files");

    std::lock_guard<std::mutex> ws_lk(gpucc_ws_mutex());
    GpuCompilerWorkspace& ws = gpucc_ws();

    // ---------------- Stage 1: Host VFS ----------------
    auto t_vfs0 = std::chrono::high_resolution_clock::now();
    std::vector<std::string> abs_tus, abs_incs;
    for (const auto& p : opts.input_files) abs_tus.push_back(gpucc_input_abs(p));
    auto add_inc = [&](const std::string& p) {
        std::string a = gpucc_real_abs(p);
        for (const auto& e : abs_incs) if (e == a) return;
        abs_incs.push_back(a);
    };
    for (const auto& p : opts.include_dirs) add_inc(p);
    if (!opts.nostdinc) {
        if (!opts.emit_elf64) add_inc(std::string(METAL_SRC_DIR) + "/include_darwin");
        add_inc(std::string(GPUCC_REPO_DIR) + "/include");
    }

    MetalVfs& vfs = ws.vfs;
    std::vector<int32_t> roots;
    try {
        HostVfsBuilder vb;
        std::vector<std::string> abs_fi;
        for (const auto& f : opts.force_includes) abs_fi.push_back(gpucc_input_abs(f));
        std::vector<std::string> eff_defines = opts.defines;
        if (opts.emit_elf64) {
            eff_defines.push_back("__ELF__=1");
            eff_defines.push_back("__aarch64__=1");
            eff_defines.push_back("__LP64__=1");
            eff_defines.push_back("_LP64=1");
        }
        roots = vb.build_and_upload(abs_tus, abs_incs, std::string(), eff_defines, vfs, abs_fi, true);
    } catch (...) {
        return fail("gpucc: VFS build failed");
    }
    if (roots.size() != abs_tus.size()) return fail("gpucc: VFS failed to load all input TUs");
    const uint32_t num_tus = (uint32_t)roots.size();
    prof.num_tus = num_tus;
    {
        auto t_vfs1 = std::chrono::high_resolution_clock::now();
        prof.vfs_ms = std::chrono::duration<double, std::milli>(t_vfs1 - t_vfs0).count();
    }

    // ---------------- Reused stage outputs ----------------
    MetalTokenStreamSoA& ts = ws.ts;
    gpucc_ts_reset_keep_buffers(ts);
    MetalDeclOutput& decl = ws.decl;
    MetalFuncCodegenOutput& cgout = ws.cgout;
    bool ok = false;

    @autoreleasepool {
        size_t bytes = (size_t)num_tus * sizeof(TuDesc);
        ws.d_tus.ensure(metal_device(), bytes);
        id<MTLBuffer> d_tus = ws.d_tus.buf;
        if (!d_tus) return fail("gpucc: failed to allocate TU descriptor buffer");
        TuDesc* td = (TuDesc*)[d_tus contents];
        memset(td, 0, bytes);
        for (uint32_t i = 0; i < num_tus; i++) {
            td[i].tu_id = i;
            td[i].vfs_file_id = roots[i];
        }
        const TuDesc* h_tus = (const TuDesc*)[d_tus contents];

        // ---------------- Stage 2: GPU Frontend ----------------
        MetalFrontendProfile fprof{};
        gpu_run_frontend_metal(vfs, d_tus, num_tus, ts, fprof);
        prof.frontend_gpu_ms = fprof.total_gpu_ms;
        prof.frontend_wall_ms = fprof.total_wall_ms;
        prof.pp_pass0_ms = fprof.pp_pass0_ms;
        prof.pp_pass1_ms = fprof.pp_pass1_ms;
        prof.pp_pass2_ms = fprof.pp_pass2_ms;
        prof.lex_dfa_ms = fprof.lex_dfa_ms;
        prof.lex_tok_ms = fprof.lex_tok_ms;
        prof.struct_idx_ms = fprof.struct_idx_ms;
        prof.total_chunks = fprof.total_chunks;
        prof.total_pp_bytes = fprof.total_pp_bytes;
        prof.num_tokens = ts.total_tokens;

        // ---------------- Stage 3: GPU Decl Pass (3B) ----------------
        uint32_t opts_flags = (opts.unsigned_char ? 1u : 0u) | (opts.emit_elf64 ? 2u : 0u) |
                              (opts.pic ? 4u : 0u) | (opts.general_regs_only ? 8u : 0u) |
                              (opts.auto_var_init_zero ? 16u : 0u);
        std::string err;
        if (!run_gpu_decl_pass_metal(ts, d_tus, num_tus, decl,
                                     &prof.decl_gpu_ms, &prof.decl_wall_ms, &err, opts_flags)) {
            return fail("gpucc: " + err);
        }
        prof.num_funcs = decl.total_func_jobs;

        // ---------------- Stage 4: GPU Function Codegen (3C) ----------------
        if (!run_gpu_func_codegen_metal(ts, decl, cgout,
                                        &prof.codegen_gpu_ms, &prof.codegen_wall_ms, &err, opts_flags)) {
            return fail("gpucc: " + err);
        }
        for (uint32_t i = 0; i < cgout.num_jobs; i++) {
            prof.total_ir_ops += (uint64_t)cgout.jobs()[i].num_ops;
        }

        // ---------------- Stage 5: Merge + GPU remap + Lowering/Mach-O (3A) ----------------
        auto t_host0 = std::chrono::high_resolution_clock::now();
        const CgJobSlice* hjobs = cgout.jobs();
        const uint8_t* ro_blob = cgout.ro.ptr<uint8_t>();
        const uint8_t* sinit_blob = cgout.sinit.ptr<uint8_t>();
        const CgStaticVar* hstatics = cgout.statics.ptr<CgStaticVar>();
        const CgLocalRoSym* hrosyms = cgout.rosyms.ptr<CgLocalRoSym>();
        const CgSReloc* hsrel = cgout.srel.ptr<CgSReloc>();
        const CgExtSym* hext = cgout.extsyms.ptr<CgExtSym>();

        GpuArm64Builder builder;

        // Pre-reserve builder vectors from decl + job totals so Stage 5 never
        // reallocates metadata vectors.
        uint64_t sum_ro_syms = 0u, sum_static = 0u, sum_ro_bytes = 0u;
        uint64_t sum_static_bytes = 0u, sum_ext = 0u;
        for (uint32_t ji = 0u; ji < cgout.num_jobs; ji++) {
            const CgJobSlice& js = hjobs[ji];
            sum_ro_syms += (uint64_t)js.num_ro_syms;
            sum_static += (uint64_t)js.num_static_vars;
            sum_ext += (uint64_t)js.num_ext_syms;
            sum_ro_bytes += (uint64_t)js.ro_size;
            for (uint32_t k = 0u; k < js.num_static_vars; k++) {
                CgStaticVar sv = hstatics[js.static_base + k];
                sum_static_bytes += (uint64_t)(sv.size ? sv.size : 1u) + 16u;
            }
        }
        builder.in.syms.reserve((size_t)((uint64_t)decl.total_syms + sum_ro_syms +
                                         sum_static + sum_ext +
                                         4ULL * (uint64_t)num_tus + 64ULL));
        builder.in.funcs.reserve(cgout.num_jobs);
        builder.in.const_blob.reserve((size_t)((uint64_t)decl.total_rodata_bytes +
                                               sum_ro_bytes + 64ULL));
        builder.in.data_blob.reserve((size_t)((uint64_t)decl.total_data_bytes +
                                              sum_static_bytes + 64ULL));
        builder.in.sym_names.reserve(builder.in.syms.capacity() * 32u + 64u);

        std::vector<CgRemapJobDesc> remap_jobs(cgout.num_jobs);
        std::vector<uint32_t> decl_map_flat, ro_map_flat, static_map_flat;
        std::vector<uint32_t> helper_map_flat, ext_map_flat;
        decl_map_flat.reserve((size_t)decl.total_syms + 16u);
        ro_map_flat.reserve((size_t)sum_ro_syms + 16u);
        static_map_flat.reserve((size_t)sum_static + 16u);
        helper_map_flat.reserve((size_t)num_tus * CG_HELPER_COUNT + 16u);
        ext_map_flat.reserve((size_t)sum_ext + 16u);

        std::vector<uint32_t> ro_sym_ids;
        std::vector<uint32_t> static_sym_ids;
        std::vector<uint32_t> static_data_off;
        std::vector<uint8_t> static_is_data;
        std::vector<uint8_t> static_init_tmp;
        std::vector<std::vector<HostAsmSiteInfo>> tu_asm_sites(num_tus);
        std::vector<std::vector<std::string>> tu_file_asms(num_tus);
        std::vector<std::vector<std::string>> tu_localize_syms(num_tus);
        std::vector<std::vector<uint32_t>> tu_decl_maps(num_tus);
        uint32_t next_asm_uid = 1u;

        bool best_effort = (getenv("GPUCC_BEST_EFFORT") != nullptr);
        out_macho.failed_tus.clear();
        std::vector<uint8_t> tu_failed(num_tus, 0u);
        if (best_effort) {
            for (uint32_t t = 0u; t < num_tus; t++) {
                const DeclTuSlice& dsl = decl.slice(t);
                if (dsl.error_code != 0 || dsl.overflow_flags != 0u) tu_failed[t] = 1u;
            }
            for (uint32_t ji = 0u; ji < cgout.num_jobs; ji++) {
                const CgJobSlice& js = hjobs[ji];
                if (js.error_code != 0 || js.overflow_flags != 0u ||
                    js.num_ops > js.op_cap || js.ro_size > js.ro_cap ||
                    js.num_static_vars > js.static_cap || js.sinit_size > js.sinit_cap ||
                    js.num_srelocs > js.srel_cap || js.num_ro_syms > js.rosym_cap ||
                    js.num_ext_syms > js.extsym_cap) {
                    if (js.tu_id < num_tus) tu_failed[js.tu_id] = 1u;
                }
            }
            out_macho.failed_tus = tu_failed;
        }

        for (uint32_t tu = 0; tu < num_tus && ok != true; tu++) {
            if (tu_failed[tu]) {
                builder.begin_tu();
                builder.end_tu(0u);
                continue;
            }
            // TU-unique 64-bit FNV-1a hash of input path + preprocessed source slice.
            uint64_t tu_hash = 14695981039346656037ULL;
            auto fnv_update = [&](const void* data, size_t n) {
                const uint8_t* bp = (const uint8_t*)data;
                for (size_t k = 0; k < n; k++) {
                    tu_hash ^= (uint64_t)bp[k];
                    tu_hash *= 1099511628211ULL;
                }
            };
            fnv_update(abs_tus[tu].data(), abs_tus[tu].size());
            if (h_tus[tu].pp_len > 0u &&
                (uint64_t)h_tus[tu].pp_off + h_tus[tu].pp_len <= (uint64_t)ts.src_size) {
                fnv_update(ts.d_src + h_tus[tu].pp_off, h_tus[tu].pp_len);
            }
            char tu_hash_hex[32];
            snprintf(tu_hash_hex, sizeof(tu_hash_hex), "%016llx", (unsigned long long)tu_hash);

            builder.begin_tu();
            const DeclTuSlice& dsl = decl.slice(tu);
            std::vector<uint8_t> emitted_text_mask(dsl.num_syms, 0u);
            {
                uint32_t j_s = cgout.tu_job_start[tu];
                uint32_t j_e = cgout.tu_job_start[tu + 1u];
                for (uint32_t ji = j_s; ji < j_e; ji++) {
                    uint32_t si = hjobs[ji].sym_idx;
                    if (si < dsl.num_syms) emitted_text_mask[si] = 1u;
                }
            }
            uint32_t bss_size = 0u;
            std::vector<uint32_t> map = export_decl_tu_to_arm64_builder(
                decl, tu, ts, builder, &bss_size, opts.emit_elf64,
                emitted_text_mask.empty() ? nullptr : emitted_text_mask.data());
            tu_decl_maps[tu] = map;
            uint32_t const_al = gpucc_max_u32(8u, dsl.rodata_max_align);
            uint32_t data_al = gpucc_max_u32(8u, dsl.data_max_align);
            uint32_t bss_al = gpucc_max_u32(8u, dsl.bss_max_align);
            uint32_t cur_bss = bss_size;

            uint32_t tu_decl_map_off = (uint32_t)decl_map_flat.size();
            uint32_t tu_decl_map_len = (uint32_t)map.size();
            decl_map_flat.insert(decl_map_flat.end(), map.begin(), map.end());

            uint32_t tu_sym_start_before = builder.tu_sym_start;
            uint32_t helper_ids[CG_HELPER_COUNT];
            for (uint32_t h = 0; h < CG_HELPER_COUNT; h++) helper_ids[h] = UINT32_MAX;
            const char* helper_names[CG_HELPER_COUNT] = { "memcpy", "memset", "memmove", "memcmp", "strlen" };
            uint32_t tu_helper_map_off = (uint32_t)helper_map_flat.size();
            for (uint32_t h = 0; h < CG_HELPER_COUNT; h++) helper_map_flat.push_back(UINT32_MAX);

            auto find_or_add_extern = [&](const char* name) -> uint32_t {
                size_t nl = strlen(name);
                uint32_t sym_end = (uint32_t)builder.in.syms.size();
                for (uint32_t s = tu_sym_start_before; s < sym_end; s++) {
                    const ObjSymInput& os = builder.in.syms[s];
                    const uint8_t* np = builder.in.sym_names.data() + os.name_off;
                    if (opts.emit_elf64) {
                        if (os.add_underscore == 0u && os.name_len == nl && memcmp(np, name, nl) == 0) return s;
                    } else if (os.add_underscore != 0u) {
                        if (os.name_len == nl && memcmp(np, name, nl) == 0) return s;
                    } else {
                        if (os.name_len == nl + 1u && np[0] == '_' &&
                            memcmp(np + 1, name, nl) == 0) return s;
                    }
                }
                return builder.add_sym(name, OBJ_SEC_UNDEF, OBJ_LINK_EXTERN, !opts.emit_elf64, 0u);
            };

            uint32_t j0 = cgout.tu_job_start[tu];
            uint32_t j1 = cgout.tu_job_start[tu + 1u];
            for (uint32_t ji = j0; ji < j1 && !ok; ji++) {
                const CgJobSlice& js = hjobs[ji];
                // --- append job const bytes + local ro symbols ---
                uint32_t ro_const_off = 0u;
                if (js.ro_size > 0u) {
                    ro_const_off = builder.add_const_bytes(ro_blob + js.ro_base, js.ro_size);
                }
                ro_sym_ids.resize(js.num_ro_syms);
                for (uint32_t k = 0u; k < js.num_ro_syms; k++) {
                    CgLocalRoSym rs = hrosyms[js.rosym_base + k];
                    if (rs.ro_off + rs.ro_len > js.ro_size) {
                        return fail("gpucc: local ro symbol out of range");
                    }
                    std::string nm = "lro$" + std::to_string((unsigned long long)ji) + "$" +
                                     std::to_string(k);
                    ro_sym_ids[k] = builder.add_sym(nm.c_str(), OBJ_SEC_CONST,
                                                   OBJ_LINK_LOCAL, false,
                                                   ro_const_off + rs.ro_off);
                }
                uint32_t ro_map_off = (uint32_t)ro_map_flat.size();
                uint32_t ro_map_len = (uint32_t)ro_sym_ids.size();
                ro_map_flat.insert(ro_map_flat.end(), ro_sym_ids.begin(), ro_sym_ids.end());

                // --- static locals ---
                static_sym_ids.assign(js.num_static_vars, UINT32_MAX);
                static_data_off.assign(js.num_static_vars, 0u);
                static_is_data.assign(js.num_static_vars, 0u);
                for (uint32_t k = 0u; k < js.num_static_vars; k++) {
                    CgStaticVar sv = hstatics[js.static_base + k];
                    uint32_t sz = sv.size ? sv.size : 1u;
                    uint32_t al = sv.align ? sv.align : 1u;
                    if (al > 4096u) al = 4096u;
                    std::string nm = "lsv$" + std::to_string((unsigned long long)ji) + "$" +
                                     std::to_string(k);
                    if (sv.has_init != 0u) {
                        if (sv.init_off + sv.init_len > js.sinit_size) {
                            return fail("gpucc: static initializer out of range");
                        }
                        static_init_tmp.assign((size_t)sz, 0u);
                        uint32_t cp = sv.init_len;
                        if (cp > sz) cp = sz;
                        if (cp > 0u) {
                            memcpy(static_init_tmp.data(), sinit_blob + js.sinit_base + sv.init_off, cp);
                        }
                        uint32_t off = builder.add_data_bytes(static_init_tmp.data(), sz, al);
                        static_data_off[k] = off;
                        static_is_data[k] = 1u;
                        if (al > data_al) data_al = al;
                        static_sym_ids[k] = builder.add_sym(nm.c_str(), OBJ_SEC_DATA,
                                                            OBJ_LINK_LOCAL, false, off);
                    } else {
                        uint32_t rem = cur_bss % al;
                        if (rem != 0u) cur_bss += al - rem;
                        uint32_t off = cur_bss;
                        cur_bss += sz;
                        static_data_off[k] = off;
                        static_is_data[k] = 0u;
                        if (al > bss_al) bss_al = al;
                        static_sym_ids[k] = builder.add_sym(nm.c_str(), OBJ_SEC_BSS,
                                                            OBJ_LINK_LOCAL, false, off);
                    }
                }
                uint32_t static_map_off = (uint32_t)static_map_flat.size();
                uint32_t static_map_len = (uint32_t)static_sym_ids.size();
                static_map_flat.insert(static_map_flat.end(), static_sym_ids.begin(), static_sym_ids.end());

                // --- implicit extern helper symbols: validate names ---
                uint32_t ext_map_off = (uint32_t)ext_map_flat.size();
                for (uint32_t k = 0u; k < js.num_ext_syms; k++) {
                    CgExtSym ex = hext[js.extsym_base + k];
                    if (ex.name_off != CG_EXTSYM_ASM_TAG &&
                        (uint64_t)ex.name_off + ex.name_len > (uint64_t)ts.src_size)
                        return fail("gpucc: ext sym name out of range");
                    ext_map_flat.push_back(UINT32_MAX);
                }
                uint32_t ext_map_len = js.num_ext_syms;

                // --- helper for host-side sreloc resolution ---
                auto resolve_aux_host = [&](uint32_t aux, bool* okr) -> uint32_t {
                    uint32_t tag = aux & CG_SYM_TAG_MASK;
                    uint32_t idx = aux & CG_SYM_INDEX_MASK;
                    if (tag == CG_SYM_DECL_BASE) {
                        if (idx >= map.size() || map[idx] == UINT32_MAX) { *okr = false; return 0; }
                        return map[idx];
                    }
                    if (tag == CG_SYM_RO_TAG) {
                        if (idx >= ro_sym_ids.size()) { *okr = false; return 0; }
                        return ro_sym_ids[idx];
                    }
                    if (tag == CG_SYM_STATIC_TAG) {
                        if (idx >= static_sym_ids.size()) { *okr = false; return 0; }
                        return static_sym_ids[idx];
                    }
                    if (idx < CG_HELPER_COUNT) {
                        if (helper_ids[idx] == UINT32_MAX) {
                            helper_ids[idx] = find_or_add_extern(helper_names[idx]);
                        }
                        return helper_ids[idx];
                    }
                    uint32_t exi = idx - CG_HELPER_COUNT;
                    if (exi >= js.num_ext_syms) { *okr = false; return 0; }
                    CgExtSym ex = hext[js.extsym_base + exi];
                    if ((uint64_t)ex.name_off + ex.name_len > (uint64_t)ts.src_size) {
                        *okr = false; return 0;
                    }
                    std::string exname(ts.d_src + ex.name_off, ex.name_len);
                    return find_or_add_extern(exname.c_str());
                };

                // --- static initializer relocations (host) ---
                for (uint32_t r = 0u; r < js.num_srelocs; r++) {
                    CgSReloc sr = hsrel[js.srel_base + r];
                    if (sr.static_idx >= js.num_static_vars) return fail("gpucc: sreloc static idx");
                    if (!static_is_data[sr.static_idx]) return fail("gpucc: sreloc into bss");
                    bool okr = true;
                    uint32_t target = resolve_aux_host(sr.sym_aux, &okr);
                    if (!okr) return fail("gpucc: unresolved sreloc symbol");
                    builder.add_data_reloc(static_data_off[sr.static_idx] + sr.slot_off,
                                           target, sr.addend);
                }

                if (js.num_ops > js.op_cap) return fail("gpucc: job op count exceeds cap");

                // Linux ARM64 static __always_inline alternative_has_cap_{likely,unlikely}(cpucap)
                // passes a formal parameter into an inline-asm "i"(cpucap) immediate constraint
                // (requires -O2 inlining). Under single-pass -O0 GPU compilation, lower it directly
                // to the semantically equivalent runtime test_bit(cpucap, system_cpucaps).
                if (opts.emit_elf64 && js.sym_idx < dsl.num_syms && js.op_cap >= 17u) {
                    const SymRec& fsr = decl.tu_syms(tu)[js.sym_idx];
                    if (fsr.is_synth_name == 0u && fsr.linkage == LINK_STATIC &&
                        ((fsr.name_len == 26u && memcmp(ts.d_src + fsr.name_off, "alternative_has_cap_likely", 26) == 0) ||
                         (fsr.name_len == 28u && memcmp(ts.d_src + fsr.name_off, "alternative_has_cap_unlikely", 28) == 0))) {
                        uint32_t sc_sym = find_or_add_extern("system_cpucaps");
                        Arm64IrOp* wops = cgout.ops.ptr<Arm64IrOp>() + js.op_base;
                        auto mk = [](uint8_t op, uint8_t r1, uint8_t r2, uint8_t r3, uint32_t aux, uint64_t imm) {
                            Arm64IrOp o{};
                            o.op = op; o.r1 = r1; o.r2 = r2; o.r3 = r3; o.aux = aux; o.imm = imm;
                            return o;
                        };
                        uint32_t n = 0u;
                        wops[n++] = mk(A64_IR_PROLOGUE,     0, 0, 0, 0, 0);
                        wops[n++] = mk(A64_IR_CMP_IMM64,    0, A64_X0, 0, 0, 128u);
                        wops[n++] = mk(A64_IR_B_COND,       A64_CC_CS, 0, 0, 0u, 0); // b.hs .ret_false
                        wops[n++] = mk(A64_IR_ADDR_SYM,     A64_X1, 0, 0, sc_sym, 0);
                        wops[n++] = mk(A64_IR_LSR_IMM64,    A64_X2, A64_X0, 0, 0, 6u);
                        wops[n++] = mk(A64_IR_LSL_IMM64,    A64_X2, A64_X2, 0, 0, 3u);
                        wops[n++] = mk(A64_IR_ADD64,        A64_X1, A64_X1, A64_X2, 0, 0);
                        wops[n++] = mk(A64_IR_LDR64,        A64_X1, A64_X1, 0, 0, 0);
                        wops[n++] = mk(A64_IR_MOV_IMM64,    A64_X2, 0, 0, 0, 63u);
                        wops[n++] = mk(A64_IR_AND64,        A64_X0, A64_X0, A64_X2, 0, 0);
                        wops[n++] = mk(A64_IR_LSR64,        A64_X0, A64_X1, A64_X0, 0, 0);
                        wops[n++] = mk(A64_IR_MOV_IMM64,    A64_X2, 0, 0, 0, 1u);
                        wops[n++] = mk(A64_IR_AND64,        A64_X0, A64_X0, A64_X2, 0, 0);
                        wops[n++] = mk(A64_IR_EPILOGUE_RET, 0, 0, 0, 0, 0);
                        wops[n++] = mk(A64_IR_LABEL,        0, 0, 0, 0u, 0);
                        wops[n++] = mk(A64_IR_MOV_IMM64,    A64_X0, 0, 0, 0, 0u);
                        wops[n++] = mk(A64_IR_EPILOGUE_RET, 0, 0, 0, 0, 0);
                        if (js.sym_idx >= map.size() || map[js.sym_idx] == UINT32_MAX) {
                            return fail("gpucc: function symbol map missing");
                        }
                        builder.add_func_external(map[js.sym_idx], 1u, js.op_base, n);
                        CgRemapJobDesc& rd = remap_jobs[ji];
                        memset(&rd, 0, sizeof(rd)); // already uses final ObjSymInput indices
                        continue;
                    }
                }

                // --- Scan op symbol refs to populate GPU remap helper/ext tables ---
                const Arm64IrOp* jops = cgout.ops.ptr<Arm64IrOp>() + js.op_base;
                for (uint32_t oi = 0u; oi < js.num_ops; oi++) {
                    const Arm64IrOp& o = jops[oi];
                    if (o.op != (uint8_t)A64_IR_BL_SYM &&
                        o.op != (uint8_t)A64_IR_ADDR_SYM &&
                        o.op != (uint8_t)A64_IR_ADDR_GOT) continue;
                    uint32_t tag = o.aux & CG_SYM_TAG_MASK;
                    uint32_t idx = o.aux & CG_SYM_INDEX_MASK;
                    if (tag != CG_SYM_HELPER_TAG) continue;
                    if (idx < CG_HELPER_COUNT) {
                        if (helper_ids[idx] == UINT32_MAX) {
                            helper_ids[idx] = find_or_add_extern(helper_names[idx]);
                        }
                    } else {
                        uint32_t exi = idx - CG_HELPER_COUNT;
                        if (exi < js.num_ext_syms && ext_map_flat[ext_map_off + exi] == UINT32_MAX) {
                            CgExtSym ex = hext[js.extsym_base + exi];
                            if (ex.name_off == CG_EXTSYM_ASM_TAG) {
                                uint32_t soff = ex.name_len;
                                if ((uint64_t)soff + sizeof(CgAsmSite) > (uint64_t)js.sinit_cap) {
                                    return fail("gpucc: inline asm site offset out of range");
                                }
                                HostAsmSiteInfo info;
                                info.sym_name = std::string("Lasm_") + tu_hash_hex + "_" +
                                                std::to_string((unsigned long long)ji) + "_" +
                                                std::to_string(exi);
                                info.unique_id = next_asm_uid++;
                                const uint8_t* hsinit_ptr = cgout.sinit.ptr<uint8_t>();
                                memcpy(&info.site, hsinit_ptr + js.sinit_base + soff, sizeof(CgAsmSite));
                                if ((uint64_t)soff + sizeof(CgAsmSite) +
                                    (uint64_t)info.site.num_ops * sizeof(CgAsmOp) > (uint64_t)js.sinit_cap) {
                                    return fail("gpucc: inline asm ops out of range");
                                }
                                info.ops.resize(info.site.num_ops);
                                if (info.site.num_ops > 0u) {
                                    memcpy(info.ops.data(),
                                           hsinit_ptr + js.sinit_base + soff + sizeof(CgAsmSite),
                                           (size_t)info.site.num_ops * sizeof(CgAsmOp));
                                }
                                // Promote any static TU symbol referenced as a sym_imm operand so
                                // the separately-assembled inline-asm helper can bind to it at ld -r.
                                for (const auto& aop : info.ops) {
                                    if (aop.kind != 4u || aop.sym_len == 0u) continue;
                                    const SymRec* tsyms = decl.tu_syms(tu);
                                    for (uint32_t ti = 0; ti < dsl.num_syms; ti++) {
                                        if (map[ti] == UINT32_MAX) continue;
                                        const SymRec& sr = tsyms[ti];
                                        if (sr.is_synth_name == 0u && sr.name_len == aop.sym_len &&
                                            memcmp(ts.d_src + sr.name_off, ts.d_src + aop.sym_off, aop.sym_len) == 0) {
                                            ObjSymInput& psym = builder.in.syms[map[ti]];
                                            if (psym.linkage == OBJ_LINK_LOCAL) {
                                                psym.linkage = OBJ_LINK_GLOBAL;
                                                std::string sname((const char*)builder.in.sym_names.data() + psym.name_off,
                                                                  psym.name_len);
                                                auto& lz = tu_localize_syms[tu];
                                                if (std::find(lz.begin(), lz.end(), sname) == lz.end()) {
                                                    lz.push_back(sname);
                                                }
                                            }
                                            break;
                                        }
                                    }
                                }
                                {
                                    const std::string& lname = info.sym_name;
                                    auto& lz = tu_localize_syms[tu];
                                    if (std::find(lz.begin(), lz.end(), lname) == lz.end()) {
                                        lz.push_back(lname);
                                    }
                                }
                                ext_map_flat[ext_map_off + exi] = find_or_add_extern(info.sym_name.c_str());
                                tu_asm_sites[tu].push_back(std::move(info));
                            } else {
                                std::string exname(ts.d_src + ex.name_off, ex.name_len);
                                ext_map_flat[ext_map_off + exi] = find_or_add_extern(exname.c_str());
                            }
                        }
                    }
                }

                // --- add function (IR ops stay in cgout.ops; remapped on GPU) ---
                if (js.sym_idx >= map.size() || map[js.sym_idx] == UINT32_MAX) {
                    return fail("gpucc: function symbol map missing");
                }
                builder.add_func_external(map[js.sym_idx], js.num_labels, js.op_base, js.num_ops);

                CgRemapJobDesc& rd = remap_jobs[ji];
                rd.op_base = js.op_base;
                rd.num_ops = js.num_ops;
                rd.decl_map_off = tu_decl_map_off;
                rd.decl_map_len = tu_decl_map_len;
                rd.ro_map_off = ro_map_off;
                rd.ro_map_len = ro_map_len;
                rd.static_map_off = static_map_off;
                rd.static_map_len = static_map_len;
                rd.helper_map_off = tu_helper_map_off;
                rd.ext_map_off = ext_map_off;
                rd.ext_map_len = ext_map_len;
                rd._pad = 0u;
            }
            for (uint32_t h = 0; h < CG_HELPER_COUNT; h++) {
                helper_map_flat[tu_helper_map_off + h] = helper_ids[h];
            }
            // Resolve __attribute__((alias("target"))) symbols in this TU.
            // Iterate up to 8 passes so alias chains (a -> b -> f) resolve
            // regardless of declaration order; skip targets still undefined.
            {
                const SymRec* tsyms = decl.tu_syms(tu);
                for (int pass = 0; pass < 8; pass++) {
                    bool changed = false;
                    for (uint32_t si = 0; si < dsl.num_syms; si++) {
                        const SymRec& s = tsyms[si];
                        if (s.is_alias == 0u || s.asm_name_len == 0u || map[si] == UINT32_MAX) continue;
                        ObjSymInput& dst = builder.in.syms[map[si]];
                        if (dst.section != OBJ_SEC_UNDEF) continue; // already resolved
                        std::string target_name(ts.d_src + s.asm_name_off, (size_t)s.asm_name_len);
                        uint32_t target_bs = UINT32_MAX;
                        for (uint32_t ti = 0; ti < dsl.num_syms; ti++) {
                            if (ti == si || map[ti] == UINT32_MAX) continue;
                            const SymRec& ts_rec = tsyms[ti];
                            if (ts_rec.kind == SYM_TYPEDEF || ts_rec.kind == SYM_ENUMVAL || ts_rec.kind == SYM_TAG) continue;
                            if (ts_rec.is_synth_name == 0u && ts_rec.name_len == target_name.size() &&
                                memcmp(ts.d_src + ts_rec.name_off, target_name.data(), target_name.size()) == 0) {
                                target_bs = map[ti];
                                break;
                            }
                        }
                        if (target_bs != UINT32_MAX) {
                            const ObjSymInput& src = builder.in.syms[target_bs];
                            if (src.section == OBJ_SEC_UNDEF) continue; // wait for another pass
                            dst.section = src.section;
                            dst.func_idx = src.func_idx;
                            dst.value = src.value;
                            if (dst.linkage != OBJ_LINK_GLOBAL) {
                                dst.linkage = (s.linkage == LINK_STATIC) ? OBJ_LINK_LOCAL : OBJ_LINK_GLOBAL;
                            }
                            changed = true;
                        }
                    }
                    if (!changed) break;
                }
            }
            // Promote any static TU symbol referenced by file-scope asm("...")
            // (e.g. Linux .initcall*.init `.long fn - .` or __setup) so ld -r binds it,
            // then restore STB_LOCAL post-merge via tu_localize_syms.
            {
                uint32_t t0 = h_tus[tu].tok_start;
                uint32_t t1 = t0 + h_tus[tu].tok_count;
                tu_file_asms[tu] = asm_extract_file_scope(ts, t0, t1);
                if (!tu_file_asms[tu].empty()) {
                    std::string all_fasm;
                    for (const auto& s : tu_file_asms[tu]) {
                        all_fasm += s;
                        all_fasm.push_back('\n');
                    }
                    auto is_id_c = [](char ch) -> bool {
                        return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                               (ch >= '0' && ch <= '9') || ch == '_';
                    };
                    std::unordered_set<std::string> fasm_ids;
                    for (size_t i = 0; i < all_fasm.size(); ) {
                        if (is_id_c(all_fasm[i])) {
                            size_t j = i + 1;
                            while (j < all_fasm.size() && is_id_c(all_fasm[j])) j++;
                            fasm_ids.emplace(all_fasm.data() + i, j - i);
                            i = j;
                        } else {
                            i++;
                        }
                    }
                    uint32_t sym_end = (uint32_t)builder.in.syms.size();
                    for (uint32_t s = tu_sym_start_before; s < sym_end; s++) {
                        ObjSymInput& psym = builder.in.syms[s];
                        if (psym.linkage != OBJ_LINK_LOCAL || psym.section == OBJ_SEC_UNDEF) continue;
                        std::string sname((const char*)builder.in.sym_names.data() + psym.name_off,
                                          psym.name_len);
                        if (fasm_ids.count(sname)) {
                            psym.linkage = OBJ_LINK_GLOBAL;
                            auto& lz = tu_localize_syms[tu];
                            if (std::find(lz.begin(), lz.end(), sname) == lz.end()) {
                                lz.push_back(sname);
                            }
                        }
                    }
                }
            }
            builder.set_section_aligns(const_al, data_al, bss_al);
            builder.end_tu(cur_bss);
        }

        // GPU-side in-place symbol remap on cgout.ops (zero CPU ops copy).
        if (cgout.num_jobs > 0u) {
            double remap_gpu = 0.0;
            std::string rerr;
            if (!run_gpu_cg_remap_ops_metal(
                    cgout, remap_jobs.data(), cgout.num_jobs,
                    decl_map_flat.empty() ? nullptr : decl_map_flat.data(),
                    (uint32_t)decl_map_flat.size(),
                    ro_map_flat.empty() ? nullptr : ro_map_flat.data(),
                    (uint32_t)ro_map_flat.size(),
                    static_map_flat.empty() ? nullptr : static_map_flat.data(),
                    (uint32_t)static_map_flat.size(),
                    helper_map_flat.empty() ? nullptr : helper_map_flat.data(),
                    (uint32_t)helper_map_flat.size(),
                    ext_map_flat.empty() ? nullptr : ext_map_flat.data(),
                    (uint32_t)ext_map_flat.size(),
                    ws.remap_jobs, ws.remap_decl, ws.remap_ro, ws.remap_static,
                    ws.remap_helper, ws.remap_ext, ws.remap_err,
                    &remap_gpu, &rerr)) {
                return fail("gpucc: " + rerr);
            }
        }
        {
            auto t_host1 = std::chrono::high_resolution_clock::now();
            prof.host_build_ms = std::chrono::duration<double, std::milli>(t_host1 - t_host0).count();
        }

        double lower_gpu = 0.0, macho_gpu = 0.0, backend_wall = 0.0;
        uint32_t external_ops_count = cgout.ops.buf
            ? (uint32_t)(cgout.ops.cap / sizeof(Arm64IrOp))
            : 0u;
        if (!run_gpu_arm64_macho_metal_direct(builder.in, cgout.ops.buf,
                                              external_ops_count, true, out_macho,
                                              &lower_gpu, &macho_gpu, &backend_wall, &err,
                                              opts.emit_elf64)) {
            return fail("gpucc: " + err);
        }
        prof.lower_gpu_ms = lower_gpu;
        prof.macho_gpu_ms = macho_gpu;
        prof.backend_wall_ms = backend_wall;
        prof.total_code_words = out_macho.total_code_words;
        prof.total_obj_bytes = out_macho.total_obj_bytes;

        // ---------------- Stage 5a: ELF64 Custom Sections (parallel) ----------------
        {
            auto t_sec0 = std::chrono::high_resolution_clock::now();
            std::vector<uint32_t> work_tus;
            if (opts.emit_elf64) {
                for (uint32_t tu = 0; tu < num_tus; tu++) {
                    if (tu_failed[tu]) continue;
                    if (!elf_tu_has_custom_sections(decl, tu, ts)) continue;
                    work_tus.push_back(tu);
                }
            }
            if (!work_tus.empty() && out_macho.override_objs.size() < num_tus) {
                out_macho.override_objs.resize(num_tus);
            }
            std::vector<std::string> tu_errs(num_tus);
            std::vector<uint8_t> tu_sec_failed(num_tus, 0u);
            if (!work_tus.empty()) {
                size_t num_threads = gpucc_stage_threads(work_tus.size());
                std::atomic<size_t> next_idx{0};
                std::vector<std::thread> threads;
                threads.reserve(num_threads);
                for (size_t ti = 0; ti < num_threads; ti++) {
                    threads.emplace_back([&]() {
                        for (;;) {
                            size_t wi = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (wi >= work_tus.size()) break;
                            uint32_t tu = work_tus[wi];
                            std::vector<uint8_t> custom_obj;
                            std::string cerr;
                            if (!elf_emit_tu_with_custom_sections(
                                    builder.in, out_macho, decl, ts, tu,
                                    tu_decl_maps[tu], custom_obj, cerr)) {
                                tu_sec_failed[tu] = 1u;
                                tu_errs[tu] = std::move(cerr);
                                continue;
                            }
                            out_macho.override_objs[tu] = std::move(custom_obj);
                        }
                    });
                }
                for (auto& th : threads) th.join();
            }
            // Deterministic error handling in ascending TU order.
            for (uint32_t tu = 0; tu < num_tus; tu++) {
                if (!tu_sec_failed[tu]) continue;
                if (best_effort) {
                    fprintf(stderr, "  [sec fail] TU %u: %s\n", tu, tu_errs[tu].c_str());
                    tu_failed[tu] = 1u;
                    out_macho.failed_tus[tu] = 1u;
                    continue;
                }
                return fail("gpucc: " + tu_errs[tu]);
            }
            auto t_sec1 = std::chrono::high_resolution_clock::now();
            prof.custom_sec_ms = std::chrono::duration<double, std::milli>(t_sec1 - t_sec0).count();
        }

        // ---------------- Stage 5b: Host ARM64 Inline/File-Scope Asm Merge (parallel) ----------------
        {
            auto t_asm0 = std::chrono::high_resolution_clock::now();
            std::vector<uint32_t> work_tus;
            for (uint32_t tu = 0; tu < num_tus; tu++) {
                if (tu_failed[tu]) continue;
                if (tu_file_asms[tu].empty() && tu_asm_sites[tu].empty()) continue;
                work_tus.push_back(tu);
            }
            if (!work_tus.empty() && out_macho.override_objs.size() < num_tus) {
                out_macho.override_objs.resize(num_tus);
            }
            std::vector<std::string> tu_errs(num_tus);
            std::vector<uint8_t> tu_asm_failed(num_tus, 0u);
            std::vector<uint8_t> tu_asm_err_kind(num_tus, 0u);
            if (!work_tus.empty()) {
                // Schedule heaviest inline-asm TUs first so they start on
                // worker threads immediately and leave no tail straggler.
                std::sort(work_tus.begin(), work_tus.end(),
                          [&](uint32_t a, uint32_t b) {
                    size_t ca = tu_asm_sites[a].size() + tu_file_asms[a].size();
                    size_t cb = tu_asm_sites[b].size() + tu_file_asms[b].size();
                    if (ca != cb) return ca > cb;
                    return a < b;
                });
                size_t num_threads = gpucc_stage_threads(work_tus.size());
                std::atomic<size_t> next_idx{0};
                std::vector<std::thread> threads;
                threads.reserve(num_threads);
                for (size_t ti = 0; ti < num_threads; ti++) {
                    threads.emplace_back([&]() {
                        for (;;) {
                            size_t wi = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (wi >= work_tus.size()) break;
                            uint32_t tu = work_tus[wi];
                            const std::vector<std::string>& file_asms = tu_file_asms[tu];
                            std::string asm_src;
                            std::string aerr;
                            if (!asm_build_tu_source(ts, file_asms, tu_asm_sites[tu],
                                                     opts.emit_elf64, asm_src, aerr)) {
                                tu_asm_failed[tu] = 1u;
                                tu_asm_err_kind[tu] = 1u;
                                tu_errs[tu] = std::move(aerr);
                                continue;
                            }
                            std::vector<uint8_t> merged;
                            if (!asm_assemble_and_merge_tu(
                                    out_macho.obj_ptr(tu), out_macho.obj_size(tu),
                                    asm_src, opts.emit_elf64, tu_localize_syms[tu],
                                    merged, aerr)) {
                                tu_asm_failed[tu] = 1u;
                                tu_asm_err_kind[tu] = 2u;
                                tu_errs[tu] = std::move(aerr);
                                continue;
                            }
                            out_macho.override_objs[tu] = std::move(merged);
                        }
                    });
                }
                for (auto& th : threads) th.join();
            }
            // Deterministic error handling in ascending TU order.
            for (uint32_t tu = 0; tu < num_tus; tu++) {
                if (!tu_asm_failed[tu]) continue;
                if (best_effort) {
                    fprintf(stderr, "  [asm %s fail] TU %u: %s\n",
                            tu_asm_err_kind[tu] == 1u ? "build" : "merge",
                            tu, tu_errs[tu].c_str());
                    tu_failed[tu] = 1u;
                    out_macho.failed_tus[tu] = 1u;
                    continue;
                }
                return fail("gpucc: " + tu_errs[tu]);
            }
            auto t_asm1 = std::chrono::high_resolution_clock::now();
            prof.asm_merge_ms = std::chrono::duration<double, std::milli>(t_asm1 - t_asm0).count();
        }
        if (!out_macho.override_objs.empty()) {
            uint64_t tot = 0;
            for (uint32_t tu = 0; tu < num_tus; tu++) tot += out_macho.obj_size(tu);
            prof.total_obj_bytes = tot;
        }
        ok = true;
    }

    if (!ok) return fail("gpucc: pipeline failed");
    if (out_prof) {
        auto t1 = std::chrono::high_resolution_clock::now();
        prof.total_wall_ms = std::chrono::duration<double, std::milli>(t1 - t_total0).count();
        *out_prof = prof;
    }
    return true;
}
