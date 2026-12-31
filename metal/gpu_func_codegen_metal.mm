#include "gpu_func_codegen_metal.h"

#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <algorithm>

struct GpuCodegenCacheMetal {
    bool initialized = false;
    id<MTLComputePipelineState> p_codegen = nil;
    id<MTLComputePipelineState> p_remap = nil;

    // Persistent 512-worker scratch pool + work-stealing state (reused across runs).
    MetalBuffer scratch;
    MetalBuffer next_job_buf;
    MetalBuffer job_order_buf;

    void init() {
        if (initialized) return;
        id<MTLDevice> dev = metal_device();
        id<MTLLibrary> lib = metal_load_library(dev, "gpu_func_codegen.metal");
        p_codegen = metal_make_pipeline(dev, lib, "k_func_codegen_metal");
        p_remap = metal_make_pipeline(dev, lib, "k_cg_remap_ops_metal");
        [lib release];
        initialized = true;
    }
};

static GpuCodegenCacheMetal* g_cg_cache = nullptr;
static std::once_flag g_cg_cache_once;

static GpuCodegenCacheMetal& cg_cache() {
    std::call_once(g_cg_cache_once, [] {
        g_cg_cache = new GpuCodegenCacheMetal();
        g_cg_cache->init();
    });
    return *g_cg_cache;
}

static inline uint32_t cg_ceil_div(uint32_t a, uint32_t b) {
    return (a == 0u) ? 0u : (uint32_t)(((uint64_t)a + b - 1u) / b);
}

bool run_gpu_func_codegen_metal(
    const MetalTokenStreamSoA& ts,
    const MetalDeclOutput& decl,
    MetalFuncCodegenOutput& out,
    double* out_gpu_ms,
    double* out_wall_ms,
    std::string* out_error,
    uint32_t opts_flags)
{
    auto t_wall0 = std::chrono::high_resolution_clock::now();
    if (out_gpu_ms) *out_gpu_ms = 0.0;
    if (out_wall_ms) *out_wall_ms = 0.0;
    out.reset_for_reuse();

    auto fail = [&](const std::string& msg) -> bool {
        if (out_error) *out_error = msg;
        out.reset_for_reuse();
        if (out_wall_ms) {
            auto t1 = std::chrono::high_resolution_clock::now();
            *out_wall_ms = std::chrono::duration<double, std::milli>(t1 - t_wall0).count();
        }
        return false;
    };

    const uint32_t num_tus = decl.num_tus;
    out.tu_job_start.assign((size_t)num_tus + 1u, 0u);

    // Gather dense FuncJob list + per-job output capacities.
    struct JobBuild {
        CgJobSlice slice;
    };
    std::vector<CgJobSlice> jobs;
    uint64_t op_total = 0, ro_total = 0, static_total = 0, sinit_total = 0;
    uint64_t srel_total = 0, ltype_total = 0, lfield_total = 0, lparam_total = 0;
    uint64_t rosym_total = 0, extsym_total = 0;

    for (uint32_t t = 0u; t < num_tus; t++) {
        out.tu_job_start[t] = (uint32_t)jobs.size();
        const DeclTuSlice& dsl = decl.slice(t);
        const FuncJob* tjobs = decl.tu_jobs(t);
        const SymRec* tsy = decl.tu_syms(t);
        const uint8_t* tsynth = decl.tu_synth(t);
        const DeclDataReloc* tdrel = decl.tu_drelocs(t);

        // Reachability pruning of unreferenced `static inline` functions.
        std::vector<uint8_t> live(dsl.num_func_jobs, 1u);
        uint32_t num_si = 0u;
        for (uint32_t j = 0u; j < dsl.num_func_jobs; j++) {
            if (tjobs[j].linkage == LINK_STATIC && tjobs[j].is_inline != 0u) num_si++;
        }
        if (num_si > 0u) {
            live.assign(dsl.num_func_jobs, 0u);
            std::unordered_map<std::string_view, uint32_t> si_by_name;
            si_by_name.reserve((size_t)num_si * 2u);
            std::vector<uint32_t> sym_to_job(dsl.num_syms, UINT32_MAX);
            std::vector<uint32_t> bfs;
            bfs.reserve(dsl.num_func_jobs);
            for (uint32_t j = 0u; j < dsl.num_func_jobs; j++) {
                uint32_t si = tjobs[j].sym_idx;
                if (si < dsl.num_syms) sym_to_job[si] = j;
                if (tjobs[j].linkage == LINK_STATIC && tjobs[j].is_inline != 0u) {
                    if (si < dsl.num_syms) {
                        const SymRec& sr = tsy[si];
                        const char* np = sr.is_synth_name ? (const char*)(tsynth + sr.name_off)
                                                          : (ts.d_src + sr.name_off);
                        si_by_name[std::string_view(np, sr.name_len)] = j;
                    }
                } else {
                    live[j] = 1u;
                    bfs.push_back(j);
                }
            }
            for (uint32_t r = 0u; r < dsl.num_data_relocs; r++) {
                uint32_t si = tdrel[r].sym_idx;
                if (si < dsl.num_syms && sym_to_job[si] != UINT32_MAX) {
                    uint32_t tj = sym_to_job[si];
                    if (!live[tj]) { live[tj] = 1u; bfs.push_back(tj); }
                }
            }
            for (uint32_t si = 0u; si < dsl.num_syms; si++) {
                if (tsy[si].is_alias != 0u && tsy[si].asm_name_len != 0u) {
                    std::string_view tgt(ts.d_src + tsy[si].asm_name_off, tsy[si].asm_name_len);
                    auto it = si_by_name.find(tgt);
                    if (it != si_by_name.end() && !live[it->second]) {
                        live[it->second] = 1u;
                        bfs.push_back(it->second);
                    }
                }
            }
            for (size_t qh = 0; qh < bfs.size(); qh++) {
                const FuncJob& cur = tjobs[bfs[qh]];
                uint32_t bs = cur.body_start, be = cur.body_end;
                if (be >= ts.total_tokens) be = ts.total_tokens ? (ts.total_tokens - 1u) : 0u;
                for (uint32_t ti = bs; ti <= be; ti++) {
                    if (ts.d_kind[ti] != TK_IDENT) continue;
                    std::string_view nm(ts.d_src + ts.d_off[ti], ts.d_len[ti]);
                    auto it = si_by_name.find(nm);
                    if (it != si_by_name.end() && !live[it->second]) {
                        live[it->second] = 1u;
                        bfs.push_back(it->second);
                    }
                }
            }
        }

        for (uint32_t j = 0u; j < dsl.num_func_jobs; j++) {
            if (!live[j]) continue;
            FuncJob fj = tjobs[j];
            if (fj.body_end >= ts.total_tokens || fj.body_start >= fj.body_end) {
                return fail("codegen: invalid function body token range");
            }
            uint32_t ntok = fj.body_end - fj.body_start + 1u;
            CgJobSlice s;
            memset(&s, 0, sizeof(s));
            s.tu_id = t;
            s.job_idx_in_tu = j;
            s.sym_idx = fj.sym_idx;
            s.func_type_id = fj.func_type_id;
            s.body_start = fj.body_start;
            s.body_end = fj.body_end;
            s.params_start = fj.params_start;
            s.params_count = fj.params_count;
            s.is_variadic = fj.is_variadic ? 1u : 0u;
            s.opts_flags = opts_flags;

            uint32_t body_bytes = 0u;
            if (fj.body_end < ts.total_tokens && fj.body_start <= fj.body_end &&
                ts.d_off[fj.body_end] >= ts.d_off[fj.body_start]) {
                body_bytes = (ts.d_off[fj.body_end] - ts.d_off[fj.body_start]) +
                             ts.d_len[fj.body_end];
            }
            uint32_t asm_sites = 0u;
            for (uint32_t ti = fj.body_start; ti <= fj.body_end && ti < ts.total_tokens; ti++) {
                if (ts.d_kind[ti] == TK_ASM) asm_sites++;
            }
            uint32_t op_cap = 512u + ntok * 24u;
            uint32_t ro_cap = 512u + ntok * 4u + body_bytes;
            uint32_t static_cap = 8u + ntok / 16u;
            uint32_t sinit_cap = 512u + ntok * 6u + body_bytes / 2u + asm_sites * 64u;
            uint32_t srel_cap = 64u + ntok / 2u;
            uint32_t ltype_cap = 48u + ntok / 2u;
            uint32_t lfield_cap = 64u + ntok / 8u;
            uint32_t lparam_cap = 128u + ntok / 4u;
            uint32_t rosym_cap = 16u + ntok / 2u;
            uint32_t extsym_cap = 64u + ntok / 4u;

            s.op_base = (uint32_t)op_total;         s.op_cap = op_cap;
            s.ro_base = (uint32_t)ro_total;         s.ro_cap = ro_cap;
            s.static_base = (uint32_t)static_total; s.static_cap = static_cap;
            s.sinit_base = (uint32_t)sinit_total;   s.sinit_cap = sinit_cap;
            s.srel_base = (uint32_t)srel_total;     s.srel_cap = srel_cap;
            s.ltype_base = (uint32_t)ltype_total;   s.ltype_cap = ltype_cap;
            s.lfield_base = (uint32_t)lfield_total; s.lfield_cap = lfield_cap;
            s.lparam_base = (uint32_t)lparam_total; s.lparam_cap = lparam_cap;
            s.rosym_base = (uint32_t)rosym_total;   s.rosym_cap = rosym_cap;
            s.extsym_base = (uint32_t)extsym_total; s.extsym_cap = extsym_cap;
            s.scratch_base = 0u;

            op_total += op_cap;
            ro_total += ro_cap;
            static_total += static_cap;
            sinit_total += sinit_cap;
            srel_total += srel_cap;
            ltype_total += ltype_cap;
            lfield_total += lfield_cap;
            lparam_total += lparam_cap;
            rosym_total += rosym_cap;
            extsym_total += extsym_cap;
            if (op_total > 0xFFFFFFF0ULL || ro_total > 0xFFFFFFF0ULL ||
                static_total > 0xFFFFFFF0ULL || sinit_total > 0xFFFFFFF0ULL ||
                srel_total > 0xFFFFFFF0ULL || ltype_total > 0xFFFFFFF0ULL ||
                lfield_total > 0xFFFFFFF0ULL || lparam_total > 0xFFFFFFF0ULL ||
                rosym_total > 0xFFFFFFF0ULL || extsym_total > 0xFFFFFFF0ULL) {
                return fail("codegen: arena size exceeds 32-bit offsets");
            }
            jobs.push_back(s);
        }
    }
    out.tu_job_start[num_tus] = (uint32_t)jobs.size();
    const uint32_t num_jobs = (uint32_t)jobs.size();
    out.num_jobs = num_jobs;
    if (num_jobs == 0u) {
        if (out_wall_ms) {
            auto t1 = std::chrono::high_resolution_clock::now();
            *out_wall_ms = std::chrono::duration<double, std::milli>(t1 - t_wall0).count();
        }
        return true;
    }

    std::lock_guard<std::mutex> lk(metal_global_mutex());
    @autoreleasepool {
        GpuCodegenCacheMetal& C = cg_cache();
        id<MTLDevice> dev = metal_device();

        out.job_slices.ensure(dev, (size_t)num_jobs * sizeof(CgJobSlice));
        memcpy(out.job_slices.raw(), jobs.data(), (size_t)num_jobs * sizeof(CgJobSlice));
        out.ops.ensure(dev, (size_t)op_total * sizeof(Arm64IrOp));
        out.ro.ensure(dev, (size_t)ro_total);
        out.statics.ensure(dev, (size_t)static_total * sizeof(CgStaticVar));
        out.sinit.ensure(dev, (size_t)sinit_total);
        out.srel.ensure(dev, (size_t)srel_total * sizeof(CgSReloc));
        out.ltypes.ensure(dev, (size_t)ltype_total * sizeof(TypeRec));
        out.lfields.ensure(dev, (size_t)lfield_total * sizeof(FieldRec));
        out.lparams.ensure(dev, (size_t)lparam_total * sizeof(FuncParamRec));
        out.rosyms.ensure(dev, (size_t)rosym_total * sizeof(CgLocalRoSym));
        out.extsyms.ensure(dev, (size_t)extsym_total * sizeof(CgExtSym));

        // Persistent 512-worker scratch pool + work-stealing order.
        C.scratch.ensure(dev, (size_t)CG_MAX_WORKERS * (size_t)CG_JOB_SCRATCH_BYTES);
        C.next_job_buf.ensure(dev, 16u);
        C.job_order_buf.ensure(dev, (size_t)num_jobs * sizeof(uint32_t));

        // O(N) 16-bucket counting pass by log2(ntok), descending (largest first).
        std::vector<uint32_t> job_order(num_jobs);
        {
            std::vector<uint32_t> buckets[16];
            for (uint32_t j = 0u; j < num_jobs; j++) {
                uint32_t ntok = jobs[j].body_end - jobs[j].body_start + 1u;
                uint32_t b = 0u;
                if (ntok > 0u) b = 31u - (uint32_t)__builtin_clz(ntok);
                if (b > 15u) b = 15u;
                buckets[b].push_back(j);
            }
            size_t pos = 0u;
            for (int b = 15; b >= 0; b--) {
                for (uint32_t j : buckets[b]) job_order[pos++] = j;
            }
        }
        memcpy(C.job_order_buf.raw(), job_order.data(), (size_t)num_jobs * sizeof(uint32_t));
        memset(C.next_job_buf.raw(), 0, 16u);
        uint32_t num_workers = std::min<uint32_t>(num_jobs, CG_MAX_WORKERS);

        id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:C.p_codegen];
        [enc setBuffer:ts.kind_buf.buf offset:0 atIndex:0];
        [enc setBuffer:ts.off_buf.buf offset:0 atIndex:1];
        [enc setBuffer:ts.len_buf.buf offset:0 atIndex:2];
        [enc setBuffer:ts.val_buf.buf offset:0 atIndex:3];
        [enc setBuffer:ts.flags_buf.buf offset:0 atIndex:4];
        [enc setBuffer:ts.match_buf.buf offset:0 atIndex:5];
        [enc setBuffer:ts.src_buf offset:0 atIndex:6];
        [enc setBuffer:decl.tu_slices.buf offset:0 atIndex:7];
        [enc setBuffer:decl.types.buf offset:0 atIndex:8];
        [enc setBuffer:decl.fields.buf offset:0 atIndex:9];
        [enc setBuffer:decl.params.buf offset:0 atIndex:10];
        [enc setBuffer:decl.syms.buf offset:0 atIndex:11];
        [enc setBuffer:decl.synth_names.buf offset:0 atIndex:12];
        [enc setBuffer:decl.sym_hash.buf offset:0 atIndex:13];
        [enc setBuffer:decl.tag_hash.buf offset:0 atIndex:14];
        [enc setBuffer:decl.agg_classes.buf offset:0 atIndex:15];
        [enc setBuffer:out.job_slices.buf offset:0 atIndex:16];
        [enc setBuffer:out.ops.buf offset:0 atIndex:17];
        [enc setBuffer:out.ro.buf offset:0 atIndex:18];
        [enc setBuffer:out.statics.buf offset:0 atIndex:19];
        [enc setBuffer:out.sinit.buf offset:0 atIndex:20];
        [enc setBuffer:out.srel.buf offset:0 atIndex:21];
        [enc setBuffer:out.ltypes.buf offset:0 atIndex:22];
        [enc setBuffer:out.lfields.buf offset:0 atIndex:23];
        [enc setBuffer:out.lparams.buf offset:0 atIndex:24];
        [enc setBuffer:out.rosyms.buf offset:0 atIndex:25];
        [enc setBuffer:out.extsyms.buf offset:0 atIndex:26];
        [enc setBuffer:C.scratch.buf offset:0 atIndex:27];
        [enc setBytes:&num_jobs length:sizeof(uint32_t) atIndex:28];
        [enc setBuffer:C.job_order_buf.buf offset:0 atIndex:29];
        [enc setBuffer:C.next_job_buf.buf offset:0 atIndex:30];
        uint32_t tx = 64u;
        [enc dispatchThreadgroups:MTLSizeMake(cg_ceil_div(num_workers, tx), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
        [enc endEncoding];
        double gpu_ms = metal_commit_wait(cb);
        if (out_gpu_ms) *out_gpu_ms = gpu_ms;
    }

    // Validate per-job outputs + report first error (and optional verbose summary).
    const CgJobSlice* hs = out.jobs();
    bool verbose_err = (getenv("GPUCC_VERBOSE_ERRORS") != nullptr);
    bool best_effort = (getenv("GPUCC_BEST_EFFORT") != nullptr);
    uint32_t fail_count = 0u;
    std::string first_err;
    for (uint32_t i = 0u; i < num_jobs; i++) {
        const CgJobSlice& s = hs[i];
        if (s.error_code != 0 || s.overflow_flags != 0u ||
            s.num_ops > s.op_cap || s.ro_size > s.ro_cap ||
            s.num_static_vars > s.static_cap || s.sinit_size > s.sinit_cap ||
            s.num_srelocs > s.srel_cap || s.num_ro_syms > s.rosym_cap ||
            s.num_ext_syms > s.extsym_cap) {
            fail_count++;
            char buf[512];
            char tokbuf[160];
            tokbuf[0] = '\0';
            if (s.error_tok < ts.total_tokens) {
                uint32_t toff = ts.d_off[s.error_tok];
                uint32_t tlen = ts.d_len[s.error_tok];
                if (tlen > 48u) tlen = 48u;
                if (toff + tlen <= ts.src_size) {
                    memcpy(tokbuf, ts.d_src + toff, tlen);
                    tokbuf[tlen] = '\0';
                }
            }
            std::string ctx;
            if ((verbose_err || best_effort) && s.error_tok < ts.total_tokens) {
                uint32_t lo = (s.error_tok >= 4u) ? (s.error_tok - 4u) : 0u;
                uint32_t hi = (s.error_tok + 5u < ts.total_tokens) ? (s.error_tok + 5u) : ts.total_tokens;
                for (uint32_t ti = lo; ti < hi; ti++) {
                    if (ti == s.error_tok) ctx += " >>>";
                    uint32_t to = ts.d_off[ti], tl = ts.d_len[ti];
                    if (tl > 32u) tl = 32u;
                    if (to + tl <= ts.src_size) ctx.append((const char*)(ts.d_src + to), tl);
                    if (ti == s.error_tok) ctx += "<<< ";
                    else ctx += " ";
                }
            }
            snprintf(buf, sizeof(buf),
                     "codegen TU %u job %u failed: error_code=%d error_tok=%u overflow=0x%x tok='%s'",
                     s.tu_id, s.job_idx_in_tu, s.error_code, s.error_tok, s.overflow_flags, tokbuf);
            if (first_err.empty()) first_err = buf;
            if (verbose_err || best_effort) {
                if (fail_count <= 80u) {
                    fprintf(stderr, "  [cg fail %u] %s | ctx: %s\n", fail_count, buf, ctx.c_str());
                }
            } else {
                return fail(buf);
            }
        }
    }
    if (fail_count > 0u) {
        fprintf(stderr, "  Total codegen jobs: %u, passed: %u, failed: %u\n",
                num_jobs, num_jobs - fail_count, fail_count);
        if (!best_effort) return fail(first_err.c_str());
    }

    if (out_wall_ms) {
        auto t1 = std::chrono::high_resolution_clock::now();
        *out_wall_ms = std::chrono::duration<double, std::milli>(t1 - t_wall0).count();
    }
    return true;
}

bool run_gpu_cg_remap_ops_metal(
    const MetalFuncCodegenOutput& cgout,
    const CgRemapJobDesc* job_descs,
    uint32_t num_jobs,
    const uint32_t* decl_map, uint32_t decl_map_len,
    const uint32_t* ro_map, uint32_t ro_map_len,
    const uint32_t* static_map, uint32_t static_map_len,
    const uint32_t* helper_map, uint32_t helper_map_len,
    const uint32_t* ext_map, uint32_t ext_map_len,
    MetalBuffer& b_jobs, MetalBuffer& b_decl, MetalBuffer& b_ro,
    MetalBuffer& b_static, MetalBuffer& b_helper, MetalBuffer& b_ext,
    MetalBuffer& b_err,
    double* out_gpu_ms,
    std::string* out_error)
{
    if (out_gpu_ms) *out_gpu_ms = 0.0;
    if (num_jobs == 0u) return true;
    if (!cgout.ops.buf) {
        if (out_error) *out_error = "cg remap: codegen ops buffer is nil";
        return false;
    }
    std::lock_guard<std::mutex> lk(metal_global_mutex());
    @autoreleasepool {
        GpuCodegenCacheMetal& C = cg_cache();
        id<MTLDevice> dev = metal_device();
        auto upload = [&](MetalBuffer& b, const uint32_t* data, uint32_t count) {
            size_t bytes = (size_t)count * sizeof(uint32_t);
            b.ensure(dev, bytes ? bytes : 16u);
            if (bytes && data) memcpy(b.raw(), data, bytes);
        };
        b_jobs.ensure(dev, (size_t)num_jobs * sizeof(CgRemapJobDesc));
        memcpy(b_jobs.raw(), job_descs, (size_t)num_jobs * sizeof(CgRemapJobDesc));
        upload(b_decl, decl_map, decl_map_len);
        upload(b_ro, ro_map, ro_map_len);
        upload(b_static, static_map, static_map_len);
        upload(b_helper, helper_map, helper_map_len);
        upload(b_ext, ext_map, ext_map_len);
        b_err.ensure(dev, 16u);
        memset(b_err.raw(), 0, 16u);

        id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:C.p_remap];
        [enc setBuffer:b_jobs.buf offset:0 atIndex:0];
        [enc setBuffer:b_decl.buf offset:0 atIndex:1];
        [enc setBuffer:b_ro.buf offset:0 atIndex:2];
        [enc setBuffer:b_static.buf offset:0 atIndex:3];
        [enc setBuffer:b_helper.buf offset:0 atIndex:4];
        [enc setBuffer:b_ext.buf offset:0 atIndex:5];
        [enc setBuffer:cgout.ops.buf offset:0 atIndex:6];
        [enc setBuffer:b_err.buf offset:0 atIndex:7];
        [enc setBytes:&num_jobs length:sizeof(uint32_t) atIndex:8];
        uint32_t tx = 64u;
        [enc dispatchThreadgroups:MTLSizeMake(cg_ceil_div(num_jobs, tx), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
        [enc endEncoding];
        double gpu_ms = metal_commit_wait(cb);
        if (out_gpu_ms) *out_gpu_ms = gpu_ms;
        if (b_err.ptr<uint32_t>()[0] != 0u) {
            if (out_error) *out_error = "cg remap: unresolved tagged symbol";
            return false;
        }
    }
    return true;
}
