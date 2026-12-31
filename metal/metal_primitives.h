#pragma once

#include "common_metal.h"

// Metal replacements for CUB primitives used by the Phase 1 frontend.
// All buffers are unified-memory MTLBuffers (MTLResourceStorageModeShared).

class MetalPrimitives {
public:
    void init();

    // Hierarchical multi-level block exclusive scans (arbitrary n >= 1).
    void enc_exclusive_sum_u32(id<MTLCommandBuffer> cb, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n);
    void enc_exclusive_sum_i32(id<MTLCommandBuffer> cb, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n);
    // Non-commutative DFA monoid exclusive prefix scan (op(left,right) = left then right).
    void enc_exclusive_scan_dfa(id<MTLCommandBuffer> cb, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n);

    // LSD radix sorts (4-bit digits, stable).
    void enc_radix_sort_keys_u32(id<MTLCommandBuffer> cb,
                                 id<MTLBuffer> keys_in, id<MTLBuffer> keys_out, uint32_t n);
    void enc_radix_sort_pairs_u32(id<MTLCommandBuffer> cb,
                                  id<MTLBuffer> keys_in, id<MTLBuffer> keys_out,
                                  id<MTLBuffer> vals_in, id<MTLBuffer> vals_out,
                                  uint32_t n, uint32_t end_bit);
    void enc_radix_sort_pairs_u64(id<MTLCommandBuffer> cb,
                                  id<MTLBuffer> keys_in, id<MTLBuffer> keys_out,
                                  id<MTLBuffer> vals_in, id<MTLBuffer> vals_out,
                                  uint32_t n, uint32_t end_bit);

private:
    bool initialized = false;

    id<MTLComputePipelineState> p_scan_block = nil;
    id<MTLComputePipelineState> p_add_block = nil;
    id<MTLComputePipelineState> p_scan_block_dfa = nil;
    id<MTLComputePipelineState> p_add_block_dfa = nil;
    id<MTLComputePipelineState> p_radix_hist_rank = nil;
    id<MTLComputePipelineState> p_radix_hist_rank_u64 = nil;
    id<MTLComputePipelineState> p_radix_scan_bins = nil;
    id<MTLComputePipelineState> p_radix_bin_offsets = nil;
    id<MTLComputePipelineState> p_radix_scatter_keys = nil;
    id<MTLComputePipelineState> p_radix_scatter_pairs = nil;
    id<MTLComputePipelineState> p_radix_scatter_pairs_u64 = nil;

    static constexpr int MAX_LEVELS = 12;
    MetalBuffer scan_out[2][MAX_LEVELS]; // [0]=u32, [1]=dfa
    MetalBuffer scan_sum[2][MAX_LEVELS];
    MetalBuffer radix_keys_a, radix_keys_b;
    MetalBuffer radix_keys64_a, radix_keys64_b;
    MetalBuffer radix_vals_a, radix_vals_b;
    MetalBuffer radix_ranks, radix_hist, radix_bin_offsets;
};

MetalPrimitives& metal_prim();

// Convenience free functions (commit + wait internally).
void exclusive_sum_u32(id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n);
void exclusive_sum_i32(id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n);
void exclusive_scan_dfa(id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n);
void radix_sort_keys_u32(id<MTLBuffer> keys_in, id<MTLBuffer> keys_out, uint32_t n);
void radix_sort_pairs_u32(id<MTLBuffer> keys_in, id<MTLBuffer> keys_out,
                          id<MTLBuffer> vals_in, id<MTLBuffer> vals_out,
                          uint32_t n, uint32_t end_bit);
void radix_sort_pairs_u64(id<MTLBuffer> keys_in, id<MTLBuffer> keys_out,
                          id<MTLBuffer> vals_in, id<MTLBuffer> vals_out,
                          uint32_t n, uint32_t end_bit);

// Pipeline binary-archive cache statistics (hits/misses since process start).
void metal_binary_archive_stats(uint64_t* out_hits, uint64_t* out_misses);
