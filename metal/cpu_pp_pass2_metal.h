#pragma once

#include "common_metal.h"
#include "vfs_metal.h"
#include "pp_types_metal.h"
#include "pp_exec_types.h"

#include <stdint.h>

// ============================================================
// Native CPU (Apple M4 UMA) multi-threaded Pass 2 runner
// ============================================================
// Executes the exact same gpu_pp_pass2.metal per-item helpers (compiled as
// ARM64 C++17 via msl_host_compat.h) across host threads over zero-copy
// unified-memory pointers. Bit-for-bit identical to the GPU kernels.

// Effective worker thread count for a given item count (honors the
// GPUCC_CPU_THREADS environment override, clamped to work_items).
uint32_t cpu_pp_pass2_thread_count(uint32_t work_items);

// Pass 2A/3: work-stealing chunk expansion over work_ids[0..pp.work_count).
void cpu_run_pp_pass2_expand_metal(
    const uint8_t* vfs_slab, const MetalVfsParams& vp,
    const VfsMacroDef* vmd_defs, const VfsMacroParam* vmd_params, const uint8_t* vmd_text,
    const PpMacroVer* d_tu_vers, const uint16_t* d_tu_htab, const uint32_t* d_tu_bloom,
    const PpChunk* d_chunks, const PpScratchLayout& layout,
    uint8_t* d_stage, uint32_t* d_out_len, uint32_t* d_stage_off,
    PpExecControl* ctrl, const PpPassParams& pp,
    const uint32_t* work_ids,
    const uint32_t* d_cid_to_rep_slot, PpRepMeta* d_rep_meta, PpDepRec* d_dep_pool);

// Phase 2: validate follower TU macro deps against representative deps.
void cpu_run_pp_pass2_validate_metal(
    const VfsMacroDef* vmd_defs, const PpMacroVer* d_tu_vers,
    const uint16_t* d_tu_htab, const uint32_t* d_tu_bloom,
    const PpChunk* d_chunks, const PpFollowerDesc* d_followers,
    const PpRepMeta* d_rep_meta, const PpDepRec* d_dep_pool,
    uint32_t* d_out_len, uint32_t* d_stage_off,
    const PpPassParams& pp);

// Final exclusive scan + per-TU offset update + coalesced gather into dst_src.
void cpu_run_pp_pass2_gather_metal(
    const uint8_t* d_stage, const uint32_t* d_stage_off,
    const uint32_t* d_out_len, uint32_t* d_out_off,
    uint8_t* dst_src, const uint8_t* vfs_slab,
    uint32_t total_chunks,
    const uint32_t* d_tu_chunk_off, const uint32_t* d_tu_nchunks,
    TuDesc* d_tus, uint32_t num_tus);
