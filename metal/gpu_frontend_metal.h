#pragma once

#include "common_metal.h"
#include "vfs_metal.h"
#include "pp_exec_types.h"

// Full end-to-end Metal frontend:
//   Pass 0 (VFS directives) -> Pass 1 (skeleton) -> Pass 2 (expand+gather)
//   -> 12-state DFA Lexer -> Structural Brace Indexer.
// Fills ts with preprocessed source + token SoA and d_tus with pp/tok metadata.
void gpu_run_frontend_metal(
    const MetalVfs& vfs,
    id<MTLBuffer> d_tus,
    uint32_t num_tus,
    MetalTokenStreamSoA& ts,
    MetalFrontendProfile& prof);
