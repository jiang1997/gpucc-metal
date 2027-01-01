#include "gpu_frontend_metal.h"
#include "gpu_pp_pass0_metal.h"
#include "gpu_pp_exec_metal.h"
#include "gpu_lexer_metal.h"
#include "gpu_struct_index_metal.h"

#include <chrono>
#include <mutex>

// Cached reusable Pass 0 output so repeated frontend runs reuse MTLBuffers
// (zero per-call buffer alloc/dealloc churn). The lock covers pass 0 and the
// preprocessor that consumes its buffers.
static std::mutex& frontend_pass0_mutex() {
    static std::mutex m;
    return m;
}

static MetalPpPass0& frontend_cached_pass0() {
    static MetalPpPass0 p;
    return p;
}

void gpu_run_frontend_metal(
    const MetalVfs& vfs,
    id<MTLBuffer> d_tus,
    uint32_t num_tus,
    MetalTokenStreamSoA& ts,
    MetalFrontendProfile& prof)
{
    prof = MetalFrontendProfile{};
    prof.total_tus = num_tus;
    auto t_wall0 = std::chrono::high_resolution_clock::now();

    std::lock_guard<std::mutex> pass0_lk(frontend_pass0_mutex());
    MetalPpPass0& pass0 = frontend_cached_pass0();

    // Pass 0: VFS directive predecode / macro pool / if-links.
    double p0_gpu = 0.0, p0_wall = 0.0;
    run_gpu_pp_pass0_metal(vfs, pass0, p0_gpu, p0_wall);
    prof.pp_pass0_ms = p0_gpu;

    // Pass 1 + Pass 2: skeleton + parallel macro expander + coalesced gather.
    double p1_gpu = 0.0, p2_gpu = 0.0, pp_wall = 0.0;
    MetalPpExecStats stats;
    run_gpu_preprocessor_metal_ex(vfs, pass0, d_tus, num_tus, ts,
                                  p1_gpu, p2_gpu, pp_wall, &stats);
    prof.pp_pass1_ms = p1_gpu;
    prof.pp_pass2_ms = p2_gpu;
    prof.total_chunks = stats.total_chunks;
    prof.total_pp_bytes = ts.src_size;
    prof.p2_workers = stats.p2_workers;
    prof.peak_p2_scratch_bytes = stats.peak_p2_scratch_bytes;
    prof.p2_reps = stats.p2_reps;
    prof.p2_followers = stats.p2_followers;
    prof.p2_cache_hits = stats.p2_cache_hits;

    // 12-state DFA lexer + token classifier.
    double dfa_ms = 0.0, tok_ms = 0.0;
    run_gpu_data_parallel_lexer(ts, d_tus, num_tus, dfa_ms, tok_ms);
    prof.lex_dfa_ms = dfa_ms;
    prof.lex_tok_ms = tok_ms;
    prof.total_tokens = ts.total_tokens;

    // Structural brace indexer.
    double idx_ms = 0.0;
    run_gpu_structural_indexer_metal(ts, d_tus, num_tus, idx_ms);
    prof.struct_idx_ms = idx_ms;

    prof.total_gpu_ms = prof.pp_pass0_ms + prof.pp_pass1_ms + prof.pp_pass2_ms +
                        prof.lex_dfa_ms + prof.lex_tok_ms + prof.struct_idx_ms;

    auto t_wall1 = std::chrono::high_resolution_clock::now();
    prof.total_wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
    if (getenv("GPUCC_PP_TRACE")) {
        fprintf(stderr, "  [frontend trace] p0=%.1fms p1=%.1fms p2=%.1fms dfa=%.1fms tok=%.1fms idx=%.1fms | chunks=%u pp_bytes=%u tokens=%u\n",
                prof.pp_pass0_ms, prof.pp_pass1_ms, prof.pp_pass2_ms,
                prof.lex_dfa_ms, prof.lex_tok_ms, prof.struct_idx_ms,
                prof.total_chunks, prof.total_pp_bytes, prof.total_tokens);
    }
}
