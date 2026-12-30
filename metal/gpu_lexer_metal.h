#pragma once

#include "common_metal.h"

void metal_ts_set_source(MetalTokenStreamSoA& ts, const char* data, uint32_t n);
void metal_ts_release(MetalTokenStreamSoA& ts);

void run_gpu_data_parallel_lexer(
    MetalTokenStreamSoA& ts,
    id<MTLBuffer> d_tus,
    uint32_t num_tus,
    double& out_dfa_ms,
    double& out_tok_ms);
