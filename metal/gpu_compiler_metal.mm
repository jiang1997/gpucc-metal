#include "gpu_compiler_metal.h"
#include "gpu_frontend_metal.h"
#include "gpu_lexer_metal.h"
#include "gpu_decl_pass_metal.h"
#include "gpu_func_codegen_metal.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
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
    return HostVfsBuilder::make_abs(p);
}

static uint32_t gpucc_max_u32(uint32_t a, uint32_t b) { return (a > b) ? a : b; }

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

    // ---------------- Stage 1: Host VFS ----------------
    auto t_vfs0 = std::chrono::high_resolution_clock::now();
    std::vector<std::string> abs_tus, abs_incs;
    for (const auto& p : opts.input_files) abs_tus.push_back(gpucc_real_abs(p));
    auto add_inc = [&](const std::string& p) {
        std::string a = gpucc_real_abs(p);
        for (const auto& e : abs_incs) if (e == a) return;
        abs_incs.push_back(a);
    };
    for (const auto& p : opts.include_dirs) add_inc(p);
    add_inc(std::string(METAL_SRC_DIR) + "/include_darwin");
    add_inc(std::string(GPUCC_REPO_DIR) + "/include");

    MetalVfs vfs;
    std::vector<int32_t> roots;
    try {
        HostVfsBuilder vb;
        roots = vb.build_and_upload(abs_tus, abs_incs, std::string(), opts.defines, vfs, {}, true);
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

    // ---------------- TU descriptors ----------------
    MetalTokenStreamSoA ts;
    id<MTLBuffer> d_tus = nil;
    MetalDeclOutput decl;
    MetalFuncCodegenOutput cgout;
    bool ok = false;

    // RAII cleanup of frontend-owned resources.
    struct Cleanup {
        MetalTokenStreamSoA* ts;
        id<MTLBuffer>* d_tus;
        ~Cleanup() {
            if (ts) metal_ts_release(*ts);
            if (d_tus && *d_tus) [*d_tus release];
        }
    } cleanup{&ts, &d_tus};

    @autoreleasepool {
        size_t bytes = (size_t)num_tus * sizeof(TuDesc);
        d_tus = [metal_device() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!d_tus) return fail("gpucc: failed to allocate TU descriptor buffer");
        TuDesc* td = (TuDesc*)[d_tus contents];
        memset(td, 0, bytes);
        for (uint32_t i = 0; i < num_tus; i++) {
            td[i].tu_id = i;
            td[i].vfs_file_id = roots[i];
        }

        // ---------------- Stage 2: GPU Frontend ----------------
        MetalFrontendProfile fprof{};
        gpu_run_frontend_metal(vfs, d_tus, num_tus, ts, fprof);
        prof.frontend_gpu_ms = fprof.total_gpu_ms;
        prof.frontend_wall_ms = fprof.total_wall_ms;
        prof.num_tokens = ts.total_tokens;

        // ---------------- Stage 3: GPU Decl Pass (3B) ----------------
        std::string err;
        if (!run_gpu_decl_pass_metal(ts, d_tus, num_tus, decl,
                                     &prof.decl_gpu_ms, &prof.decl_wall_ms, &err)) {
            return fail("gpucc: " + err);
        }
        prof.num_funcs = decl.total_func_jobs;

        // ---------------- Stage 4: GPU Function Codegen (3C) ----------------
        if (!run_gpu_func_codegen_metal(ts, decl, cgout,
                                        &prof.codegen_gpu_ms, &prof.codegen_wall_ms, &err)) {
            return fail("gpucc: " + err);
        }
        for (uint32_t i = 0; i < cgout.num_jobs; i++) {
            prof.total_ir_ops += (uint64_t)cgout.jobs()[i].num_ops;
        }

        // ---------------- Stage 5: Merge + GPU Lowering/Mach-O (3A) ----------------
        const CgJobSlice* hjobs = cgout.jobs();
        const uint8_t* ro_blob = cgout.ro.ptr<uint8_t>();
        const uint8_t* sinit_blob = cgout.sinit.ptr<uint8_t>();
        const CgStaticVar* hstatics = cgout.statics.ptr<CgStaticVar>();
        const CgLocalRoSym* hrosyms = cgout.rosyms.ptr<CgLocalRoSym>();
        const CgSReloc* hsrel = cgout.srel.ptr<CgSReloc>();
        const CgExtSym* hext = cgout.extsyms.ptr<CgExtSym>();

        GpuArm64Builder builder;
        for (uint32_t tu = 0; tu < num_tus && ok != true; tu++) {
            builder.begin_tu();
            uint32_t bss_size = 0u;
            std::vector<uint32_t> map = export_decl_tu_to_arm64_builder(decl, tu, ts, builder, &bss_size);
            const DeclTuSlice& dsl = decl.slice(tu);
            uint32_t const_al = gpucc_max_u32(8u, dsl.rodata_max_align);
            uint32_t data_al = gpucc_max_u32(8u, dsl.data_max_align);
            uint32_t bss_al = gpucc_max_u32(8u, dsl.bss_max_align);
            uint32_t cur_bss = bss_size;

            uint32_t tu_sym_start_before = builder.tu_sym_start;
            uint32_t helper_ids[CG_HELPER_COUNT];
            for (uint32_t h = 0; h < CG_HELPER_COUNT; h++) helper_ids[h] = UINT32_MAX;
            const char* helper_names[CG_HELPER_COUNT] = { "memcpy", "memset", "memmove", "memcmp" };

            auto find_or_add_extern = [&](const char* name) -> uint32_t {
                size_t nl = strlen(name);
                uint32_t sym_end = (uint32_t)builder.in.syms.size();
                for (uint32_t s = tu_sym_start_before; s < sym_end; s++) {
                    const ObjSymInput& os = builder.in.syms[s];
                    const uint8_t* np = builder.in.sym_names.data() + os.name_off;
                    if (os.add_underscore != 0u) {
                        if (os.name_len == nl && memcmp(np, name, nl) == 0) return s;
                    } else {
                        if (os.name_len == nl + 1u && np[0] == '_' &&
                            memcmp(np + 1, name, nl) == 0) return s;
                    }
                }
                return builder.add_sym(name, OBJ_SEC_UNDEF, OBJ_LINK_EXTERN, true, 0u);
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
                std::vector<uint32_t> ro_sym_ids;
                ro_sym_ids.resize(js.num_ro_syms);
                for (uint32_t k = 0u; k < js.num_ro_syms; k++) {
                    CgLocalRoSym rs = hrosyms[js.rosym_base + k];
                    if (rs.ro_off + rs.ro_len > js.ro_size) {
                        return fail("gpucc: local ro symbol out of range");
                    }
                    std::string nm = "Lro$" + std::to_string((unsigned long long)ji) + "$" +
                                     std::to_string(k);
                    ro_sym_ids[k] = builder.add_sym(nm.c_str(), OBJ_SEC_CONST,
                                                   OBJ_LINK_LOCAL, false,
                                                   ro_const_off + rs.ro_off);
                }
                // --- static locals ---
                std::vector<uint32_t> static_sym_ids(js.num_static_vars, UINT32_MAX);
                std::vector<uint32_t> static_data_off(js.num_static_vars, 0u);
                std::vector<uint8_t> static_is_data(js.num_static_vars, 0u);
                for (uint32_t k = 0u; k < js.num_static_vars; k++) {
                    CgStaticVar sv = hstatics[js.static_base + k];
                    uint32_t sz = sv.size ? sv.size : 1u;
                    uint32_t al = sv.align ? sv.align : 1u;
                    if (al > 4096u) al = 4096u;
                    std::string nm = "Lsv$" + std::to_string((unsigned long long)ji) + "$" +
                                     std::to_string(k);
                    if (sv.has_init != 0u) {
                        if (sv.init_off + sv.init_len > js.sinit_size) {
                            return fail("gpucc: static initializer out of range");
                        }
                        std::vector<uint8_t> tmp((size_t)sz, 0u);
                        uint32_t cp = sv.init_len;
                        if (cp > sz) cp = sz;
                        if (cp > 0u) {
                            memcpy(tmp.data(), sinit_blob + js.sinit_base + sv.init_off, cp);
                        }
                        uint32_t off = builder.add_data_bytes(tmp.data(), sz, al);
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
                // --- implicit extern helper symbols ---
                for (uint32_t k = 0u; k < js.num_ext_syms; k++) {
                    CgExtSym ex = hext[js.extsym_base + k];
                    if ((uint64_t)ex.name_off + ex.name_len > (uint64_t)ts.src_size)
                        return fail("gpucc: ext sym name out of range");
                    // not emitted by current codegen
                    (void)ex;
                }
                // --- resolve tagged symbols in IR ops ---
                auto resolve_aux = [&](uint32_t aux, bool* okr) -> uint32_t {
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
                    // helper or block-scope extern symbol
                    if (idx < CG_HELPER_COUNT) {
                        if (helper_ids[idx] == UINT32_MAX) {
                            helper_ids[idx] = find_or_add_extern(helper_names[idx]);
                        }
                        return helper_ids[idx];
                    }
                    uint32_t exi = idx - CG_HELPER_COUNT;
                    if (exi >= js.num_ext_syms) { *okr = false; return 0; }
                    {
                        CgExtSym ex = hext[js.extsym_base + exi];
                        if ((uint64_t)ex.name_off + ex.name_len > (uint64_t)ts.src_size) {
                            *okr = false; return 0;
                        }
                        std::string exname(ts.d_src + ex.name_off, ex.name_len);
                        return find_or_add_extern(exname.c_str());
                    }
                };
                if (js.num_ops > js.op_cap) return fail("gpucc: job op count exceeds cap");
                std::vector<Arm64IrOp> ops(js.num_ops);
                if (js.num_ops > 0u) {
                    memcpy(ops.data(), cgout.ops.ptr<Arm64IrOp>() + js.op_base,
                           (size_t)js.num_ops * sizeof(Arm64IrOp));
                }
                for (uint32_t oi = 0u; oi < js.num_ops; oi++) {
                    Arm64IrOp& o = ops[oi];
                    if (o.op == (uint8_t)A64_IR_BL_SYM ||
                        o.op == (uint8_t)A64_IR_ADDR_SYM ||
                        o.op == (uint8_t)A64_IR_ADDR_GOT) {
                        bool okr = true;
                        uint32_t naux = resolve_aux(o.aux, &okr);
                        if (!okr) {
                            char eb[128];
                            snprintf(eb, sizeof(eb), "gpucc: unresolved tagged symbol tu=%u job=%u op=%u aux=0x%x",
                                     tu, ji, (unsigned)o.op, o.aux);
                            return fail(eb);
                        }
                        o.aux = naux;
                    }
                }
                // --- static initializer relocations ---
                for (uint32_t r = 0u; r < js.num_srelocs; r++) {
                    CgSReloc sr = hsrel[js.srel_base + r];
                    if (sr.static_idx >= js.num_static_vars) return fail("gpucc: sreloc static idx");
                    if (!static_is_data[sr.static_idx]) return fail("gpucc: sreloc into bss");
                    bool okr = true;
                    uint32_t target = resolve_aux(sr.sym_aux, &okr);
                    if (!okr) return fail("gpucc: unresolved sreloc symbol");
                    builder.add_data_reloc(static_data_off[sr.static_idx] + sr.slot_off,
                                           target, sr.addend);
                }
                // --- add function ---
                if (js.sym_idx >= map.size() || map[js.sym_idx] == UINT32_MAX) {
                    return fail("gpucc: function symbol map missing");
                }
                builder.add_func(map[js.sym_idx], js.num_labels, ops);
            }
            builder.set_section_aligns(const_al, data_al, bss_al);
            builder.end_tu(cur_bss);
        }

        double lower_gpu = 0.0, macho_gpu = 0.0, backend_wall = 0.0;
        if (!run_gpu_arm64_macho_metal(builder.in, out_macho,
                                       &lower_gpu, &macho_gpu, &backend_wall, &err)) {
            return fail("gpucc: " + err);
        }
        prof.lower_gpu_ms = lower_gpu;
        prof.macho_gpu_ms = macho_gpu;
        prof.backend_wall_ms = backend_wall;
        prof.total_code_words = out_macho.total_code_words;
        prof.total_obj_bytes = out_macho.total_obj_bytes;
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
