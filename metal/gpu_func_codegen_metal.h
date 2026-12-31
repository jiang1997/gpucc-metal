#pragma once

#include "codegen_types_metal.h"
#include "common_metal.h"
#include "gpu_decl_pass_metal.h"

#include <string>
#include <vector>
#include <stdint.h>

#ifdef __OBJC__

// Host RAII output of the GPU function codegen pass (Phase 3C).
struct MetalFuncCodegenOutput {
    MetalFuncCodegenOutput() = default;
    ~MetalFuncCodegenOutput() { release(); }
    MetalFuncCodegenOutput(const MetalFuncCodegenOutput&) = delete;
    MetalFuncCodegenOutput& operator=(const MetalFuncCodegenOutput&) = delete;

    // Resets observable counts/vectors while keeping all MTLBuffers alive so
    // ensure() reuses the unified-memory allocations with zero page faults.
    void reset_for_reuse() {
        num_jobs = 0;
        tu_job_start.clear();
    }

    void release() {
        job_slices.release();
        ops.release();
        ro.release();
        statics.release();
        sinit.release();
        srel.release();
        ltypes.release();
        lfields.release();
        lparams.release();
        rosyms.release();
        extsyms.release();
        scratch.release();
        num_jobs = 0;
        tu_job_start.clear();
    }

    MetalBuffer job_slices; // CgJobSlice[num_jobs]
    MetalBuffer ops;        // Arm64IrOp[sum op_cap]
    MetalBuffer ro;         // uchar[sum ro_cap]
    MetalBuffer statics;    // CgStaticVar[sum static_cap]
    MetalBuffer sinit;      // uchar[sum sinit_cap]
    MetalBuffer srel;       // CgSReloc[sum srel_cap]
    MetalBuffer ltypes;     // TypeRec[sum ltype_cap]
    MetalBuffer lfields;    // FieldRec[sum lfield_cap]
    MetalBuffer lparams;    // FuncParamRec[sum lparam_cap]
    MetalBuffer rosyms;     // CgLocalRoSym[sum rosym_cap]
    MetalBuffer extsyms;    // CgExtSym[sum extsym_cap]
    MetalBuffer scratch;    // uchar[sum CG_JOB_SCRATCH_BYTES]

    uint32_t num_jobs = 0;
    std::vector<uint32_t> tu_job_start; // host-side dense job range per TU

    const CgJobSlice* jobs() const { return job_slices.ptr<CgJobSlice>(); }
};

// Runs k_func_codegen_metal (1 thread per FuncJob, parallel across all TUs).
bool run_gpu_func_codegen_metal(
    const MetalTokenStreamSoA& ts,
    const MetalDeclOutput& decl,
    MetalFuncCodegenOutput& out,
    double* out_gpu_ms = nullptr,
    double* out_wall_ms = nullptr,
    std::string* out_error = nullptr,
    uint32_t opts_flags = 0u);

// Runs k_cg_remap_ops_metal: rewrites CG_SYM_* tagged aux fields in
// cgout.ops in-place on the GPU. Flat map buffers are supplied by the caller
// (the reusable compiler workspace) so they are reused across compiles.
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
    double* out_gpu_ms = nullptr,
    std::string* out_error = nullptr);

#endif // __OBJC__
