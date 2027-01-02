#pragma once

#include "common_metal.h"
#include "vfs_metal.h"
#include "gpu_arm64_macho_metal.h"

#include <string>
#include <vector>
#include <stdint.h>

// ============================================================
// Phase 3C end-to-end GPU compiler options & profile
// ============================================================
struct GpuccCompileOptions {
    std::vector<std::string> input_files;
    std::vector<std::string> include_dirs;
    std::vector<std::string> defines;
    std::vector<std::string> force_includes;
    std::string output_path;
    bool compile_only = false;
    bool emit_profile = false;
    bool unsigned_char = false;
    bool emit_elf64 = false;
    bool pic = false;
    bool nostdinc = false;
    bool general_regs_only = false;
    // -ftrivial-auto-var-init=zero: zero-initialize every automatic local
    // (including padding holes and uninitialized scalars/aggregates).
    bool auto_var_init_zero = false;
    std::vector<std::string> link_args;
};

struct GpuccProfile {
    // Honest GPU + wall timings (milliseconds)
    double vfs_ms = 0.0;
    double frontend_gpu_ms = 0.0;
    double frontend_wall_ms = 0.0;
    double decl_gpu_ms = 0.0;
    double decl_wall_ms = 0.0;
    double codegen_gpu_ms = 0.0;
    double codegen_wall_ms = 0.0;
    double lower_gpu_ms = 0.0;
    double macho_gpu_ms = 0.0;
    double backend_wall_ms = 0.0;
    double link_wall_ms = 0.0;
    double total_wall_ms = 0.0;

    // Frontend sub-stages (GPU ms)
    double pp_pass0_ms = 0.0;
    double pp_pass1_ms = 0.0;
    double pp_pass2_ms = 0.0;
    double lex_dfa_ms = 0.0;
    double lex_tok_ms = 0.0;
    double struct_idx_ms = 0.0;
    uint32_t total_chunks = 0;
    uint32_t total_pp_bytes = 0;
    // Stage 5 host sub-stages (wall ms)
    double host_build_ms = 0.0;
    double custom_sec_ms = 0.0;
    double asm_merge_ms = 0.0;

    // Counts
    uint32_t num_tus = 0;
    uint32_t num_tokens = 0;
    uint32_t num_funcs = 0;
    uint64_t total_ir_ops = 0;
    uint64_t total_code_words = 0;
    uint64_t total_obj_bytes = 0;
};

#ifdef __OBJC__

// Full pipeline:
//   VFS -> Frontend (PP+Lex+StructIdx) -> GPU Decl Pass (3B)
//   -> GPU Function Codegen (3C) -> GPU ARM64 Lowering + Mach-O (3A)
bool gpucc_compile_metal(
    const GpuccCompileOptions& opts,
    MetalMachoOutput& out_macho,
    GpuccProfile* out_prof = nullptr,
    std::string* out_error = nullptr);

#endif // __OBJC__
