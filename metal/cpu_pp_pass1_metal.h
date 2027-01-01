#pragma once

#include "common_metal.h"
#include "vfs_metal.h"
#include "pp_types_metal.h"
#include "pp_exec_types.h"

#include <stdint.h>

// ============================================================
// Native CPU (Apple M4 UMA) multi-threaded Pass 1 skeleton runner
// ============================================================
// Executes the exact same gpu_pp_pass1.metal source (compiled as ARM64
// C++17 via msl_host_compat.h) on host CPU threads over zero-copy
// unified-memory pointers. Bit-for-bit identical to the GPU kernel.

void cpu_run_pp_pass1_skeleton_metal(
    const uint8_t* vfs_slab, const MetalVfsParams& vp,
    const VfsDirEntry* dirs, const VfsFileIndex* file_idx,
    const VfsMacroDef* vmd_defs, const VfsMacroParam* vmd_params, const uint8_t* vmd_text,
    const uint32_t* predef_defs, const uint32_t* vnl_pre, const uint32_t* file_base_nl,
    PpMacroVer* d_tu_vers, uint16_t* d_tu_htab, uint32_t* d_tu_bloom,
    TuPpState* d_tu_state, PpChunk* d_raw_chunks, uint32_t* d_visited,
    const PpScratchLayout& layout, const TuDesc* d_tus,
    const PpPassParams& pp, uint32_t* d_tu_nchunks);

// Effective worker thread count for a given TU count (honors the
// GPUCC_CPU_THREADS environment override, clamped to [1, 2*hw]).
uint32_t cpu_pp_pass1_thread_count(uint32_t num_tus);
