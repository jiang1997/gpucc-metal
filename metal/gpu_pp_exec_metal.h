#pragma once

#include "common_metal.h"
#include "vfs_metal.h"
#include "pp_types_metal.h"
#include "pp_exec_types.h"

struct MetalPpExecStats {
    uint32_t total_chunks = 0;
    uint32_t total_pp_bytes = 0;
    uint32_t p2_workers = 0;
    uint64_t peak_p2_scratch_bytes = 0;
    uint32_t p2_reps = 0;
    uint32_t p2_followers = 0;
    uint32_t p2_cache_hits = 0;
};

// Runs GPU Preprocessor Pass 1 (directive skeleton) and Pass 2 (parallel
// explicit-stack macro expander + coalesced gather) end-to-end.
// Writes the preprocessed source into ts.src_buf and updates d_tus[].pp_off/pp_len.
void run_gpu_preprocessor_metal(
    const MetalVfs& vfs,
    const MetalPpPass0& pass0,
    id<MTLBuffer> d_tus,
    uint32_t num_tus,
    MetalTokenStreamSoA& ts,
    double& out_p1_ms,
    double& out_p2_ms,
    double& out_wall_ms);

void run_gpu_preprocessor_metal_ex(
    const MetalVfs& vfs,
    const MetalPpPass0& pass0,
    id<MTLBuffer> d_tus,
    uint32_t num_tus,
    MetalTokenStreamSoA& ts,
    double& out_p1_ms,
    double& out_p2_ms,
    double& out_wall_ms,
    MetalPpExecStats* out_stats);
