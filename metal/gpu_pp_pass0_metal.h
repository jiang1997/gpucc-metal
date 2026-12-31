#pragma once

#include "pp_types_metal.h"

// Runs GPU Preprocessor Pass 0 over a MetalVfs.
// out_gpu_ms: sum of Metal command-buffer GPU timestamps.
// out_wall_ms: true end-to-end wall-clock time of the call.
void run_gpu_pp_pass0_metal(
    const MetalVfs& vfs,
    MetalPpPass0& out,
    double& out_gpu_ms,
    double& out_wall_ms);
