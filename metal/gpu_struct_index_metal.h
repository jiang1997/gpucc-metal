#pragma once

#include "common_metal.h"

void run_gpu_structural_indexer_metal(
    MetalTokenStreamSoA& ts,
    id<MTLBuffer> d_tus,
    uint32_t num_tus,
    double& out_ms);
