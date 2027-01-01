#pragma once

#include "common_metal.h"
#include "decl_types_metal.h"

#include <stdint.h>

// ============================================================
// Native CPU (Apple M4 UMA) multi-threaded Decl Pass runner
// ============================================================
// Executes the exact same gpu_decl_pass.metal source (compiled as ARM64
// C++17 via msl_host_compat.h) on host CPU threads over zero-copy
// unified-memory pointers, including cache-hot inline aggregate
// classification (classify_inline=true). Bit-for-bit identical to GPU.

void cpu_run_decl_pass_metal(
    const uint8_t* tok_kind,
    const uint32_t* tok_off,
    const uint32_t* tok_len,
    const uint64_t* tok_val,
    const uint16_t* tok_flags,
    const uint32_t* tok_match,
    const uint8_t* src,
    const TuDesc* tus,
    uint32_t num_tus,
    DeclTuSlice* slices,
    TypeRec* types_all,
    FieldRec* fields_all,
    FuncParamRec* params_all,
    SymRec* syms_all,
    uint8_t* synth_all,
    uint8_t* rodata_all,
    uint8_t* data_all,
    DeclDataReloc* drel_all,
    FuncJob* jobs_all,
    int32_t* sym_hash_all,
    int32_t* tag_hash_all,
    Arm64AggClass* agg_all,
    const uint32_t* tu_order);
