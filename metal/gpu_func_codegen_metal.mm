#include "gpu_func_codegen_metal.h"

#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

struct GpuCodegenCacheMetal {
    bool initialized = false;
    id<MTLComputePipelineState> p_codegen = nil;

    void init() {
        if (initialized) return;
        id<MTLDevice> dev = metal_device();
        id<MTLLibrary> lib = metal_load_library(dev, "gpu_func_codegen.metal");
        p_codegen = metal_make_pipeline(dev, lib, "k_func_codegen_metal");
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
    std::string* out_error)
{
    auto t_wall0 = std::chrono::high_resolution_clock::now();
    if (out_gpu_ms) *out_gpu_ms = 0.0;
    if (out_wall_ms) *out_wall_ms = 0.0;
    out.release();

    auto fail = [&](const std::string& msg) -> bool {
        if (out_error) *out_error = msg;
        out.release();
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
        for (uint32_t j = 0u; j < dsl.num_func_jobs; j++) {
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

            uint32_t op_cap = 256u + ntok * 16u;
            uint32_t ro_cap = 64u + ntok * 2u;
            uint32_t static_cap = 4u + ntok / 16u;
            uint32_t sinit_cap = 64u + ntok * 2u;
            uint32_t srel_cap = 16u;
            uint32_t ltype_cap = 48u + ntok / 2u;
            uint32_t lfield_cap = 32u;
            uint32_t lparam_cap = 64u;
            uint32_t rosym_cap = 8u + ntok / 8u;
            uint32_t extsym_cap = 8u;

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
            s.scratch_base = (uint32_t)((uint64_t)jobs.size() * (uint64_t)CG_JOB_SCRATCH_BYTES);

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
                rosym_total > 0xFFFFFFF0ULL || extsym_total > 0xFFFFFFF0ULL ||
                (uint64_t)jobs.size() * (uint64_t)CG_JOB_SCRATCH_BYTES > 0xFFFFFFFFULL) {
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
        out.scratch.ensure(dev, (size_t)num_jobs * (size_t)CG_JOB_SCRATCH_BYTES);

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
        [enc setBuffer:out.scratch.buf offset:0 atIndex:27];
        [enc setBytes:&num_jobs length:sizeof(uint32_t) atIndex:28];
        uint32_t tx = 64u;
        [enc dispatchThreadgroups:MTLSizeMake(cg_ceil_div(num_jobs, tx), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
        [enc endEncoding];
        double gpu_ms = metal_commit_wait(cb);
        if (out_gpu_ms) *out_gpu_ms = gpu_ms;
    }

    // Validate per-job outputs + report first error.
    const CgJobSlice* hs = out.jobs();
    for (uint32_t i = 0u; i < num_jobs; i++) {
        const CgJobSlice& s = hs[i];
        if (s.error_code != 0 || s.overflow_flags != 0u ||
            s.num_ops > s.op_cap || s.ro_size > s.ro_cap ||
            s.num_static_vars > s.static_cap || s.sinit_size > s.sinit_cap ||
            s.num_srelocs > s.srel_cap || s.num_ro_syms > s.rosym_cap ||
            s.num_ext_syms > s.extsym_cap) {
            char buf[512];
            char tokbuf[80];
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
            snprintf(buf, sizeof(buf),
                     "codegen TU %u job %u failed: error_code=%d error_tok=%u overflow=0x%x tok='%s'",
                     s.tu_id, s.job_idx_in_tu, s.error_code, s.error_tok, s.overflow_flags, tokbuf);
            return fail(buf);
        }
    }

    if (out_wall_ms) {
        auto t1 = std::chrono::high_resolution_clock::now();
        *out_wall_ms = std::chrono::duration<double, std::milli>(t1 - t_wall0).count();
    }
    return true;
}
