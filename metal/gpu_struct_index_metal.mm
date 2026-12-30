#include "gpu_struct_index_metal.h"
#include "metal_primitives.h"

struct GpuIdxCacheMetal {
    bool initialized = false;
    id<MTLComputePipelineState> p_block_reduce = nil;
    id<MTLComputePipelineState> p_fill_tu = nil;
    id<MTLComputePipelineState> p_fused_emit = nil;
    id<MTLComputePipelineState> p_link = nil;

    MetalBuffer blk_delta, blk_delta_pre;
    MetalBuffer blk_bcnt, blk_bcnt_pre;
    MetalBuffer eof_raw, eof_sorted;
    MetalBuffer num_eofs;
    MetalBuffer tu_base_depth;
    MetalBuffer keys_in, keys_out;
    MetalBuffer vals_in, vals_out;

    void init() {
        if (initialized) return;
        id<MTLDevice> dev = metal_device();
        id<MTLLibrary> lib = metal_load_library(dev, "gpu_struct_index.metal");
        p_block_reduce = metal_make_pipeline(dev, lib, "k_idx_block_reduce");
        p_fill_tu      = metal_make_pipeline(dev, lib, "k_idx_fill_tu_and_base_depth");
        p_fused_emit   = metal_make_pipeline(dev, lib, "k_idx_fused_emit");
        p_link         = metal_make_pipeline(dev, lib, "k_link_matched_braces");
        initialized = true;
    }
};

static GpuIdxCacheMetal& idx_cache_metal() {
    static GpuIdxCacheMetal* cache = nullptr;
    if (!cache) {
        cache = new GpuIdxCacheMetal();
        cache->init();
    }
    return *cache;
}

void run_gpu_structural_indexer_metal(
    MetalTokenStreamSoA& ts,
    id<MTLBuffer> d_tus,
    uint32_t num_tus,
    double& out_ms)
{
    out_ms = 0.0;
    uint32_t N = ts.total_tokens;
    if (N == 0u) return;

    @autoreleasepool {
        if (num_tus >= 65536u) {
            fprintf(stderr, "[Metal] structural indexer supports at most 65535 TUs in 32-bit key mode (got %u)\n",
                    num_tus);
            exit(1);
        }
        GpuIdxCacheMetal& I = idx_cache_metal();
        MetalPrimitives& mp = metal_prim();
        id<MTLDevice> dev = metal_device();

        uint32_t num_blocks = (N + IDX_TILE - 1u) / IDX_TILE;
        uint32_t eof_cap = num_tus + 4096u;

        I.blk_delta.ensure(dev, (size_t)(num_blocks + 1u) * sizeof(int32_t));
        I.blk_delta_pre.ensure(dev, (size_t)(num_blocks + 1u) * sizeof(int32_t));
        I.blk_bcnt.ensure(dev, (size_t)(num_blocks + 1u) * sizeof(uint32_t));
        I.blk_bcnt_pre.ensure(dev, (size_t)(num_blocks + 1u) * sizeof(uint32_t));
        I.eof_raw.ensure(dev, (size_t)eof_cap * sizeof(uint32_t));
        I.eof_sorted.ensure(dev, (size_t)(eof_cap + num_tus + 1u) * sizeof(uint32_t));
        I.num_eofs.ensure(dev, sizeof(uint32_t));
        I.tu_base_depth.ensure(dev, (size_t)(num_tus + 1u) * sizeof(int32_t));

        // Host-initialized sentinels / atomic counter (unified memory).
        I.blk_delta.ptr<int32_t>()[num_blocks] = 0;
        I.blk_bcnt.ptr<uint32_t>()[num_blocks] = 0u;
        *I.num_eofs.ptr<uint32_t>() = 0u;

        // ---------------- CB1: block brace delta/count + atomic EOF gather ----------------
        id<MTLCommandBuffer> cb1 = [metal_queue() commandBuffer];
        {
            id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
            [enc setComputePipelineState:I.p_block_reduce];
            [enc setBuffer:ts.kind_buf.buf offset:0 atIndex:0];
            [enc setBytes:&N length:sizeof(N) atIndex:1];
            [enc setBuffer:I.blk_delta.buf offset:0 atIndex:2];
            [enc setBuffer:I.blk_bcnt.buf offset:0 atIndex:3];
            [enc setBuffer:I.eof_raw.buf offset:0 atIndex:4];
            [enc setBuffer:I.num_eofs.buf offset:0 atIndex:5];
            [enc setBytes:&eof_cap length:sizeof(eof_cap) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(IDX_THREADS, 1, 1)];
            [enc endEncoding];
        }
        double ms1 = metal_commit_wait(cb1);

        uint32_t total_eofs = *I.num_eofs.ptr<uint32_t>();
        if (total_eofs > eof_cap) total_eofs = eof_cap;
        if (total_eofs >= 65536u) {
            fprintf(stderr, "[Metal] structural indexer supports at most 65535 EOF tokens in 32-bit key mode (got %u)\n",
                    total_eofs);
            exit(1);
        }

        // ---------------- CB2: block prefix scans + sort EOF indices ----------------
        id<MTLBuffer> eofs_final = nil;
        if (total_eofs == 0u) {
            memset(I.eof_sorted.ptr<uint32_t>(), 0, (size_t)(num_tus + 1u) * sizeof(uint32_t));
        }
        id<MTLCommandBuffer> cb2 = [metal_queue() commandBuffer];
        mp.enc_exclusive_sum_i32(cb2, I.blk_delta.buf, I.blk_delta_pre.buf, num_blocks + 1u);
        mp.enc_exclusive_sum_u32(cb2, I.blk_bcnt.buf, I.blk_bcnt_pre.buf, num_blocks + 1u);
        if (total_eofs > 1u) {
            mp.enc_radix_sort_keys_u32(cb2, I.eof_raw.buf, I.eof_sorted.buf, total_eofs);
            eofs_final = I.eof_sorted.buf;
        } else if (total_eofs == 1u) {
            eofs_final = I.eof_raw.buf;
        } else {
            eofs_final = I.eof_sorted.buf;
        }
        double ms2 = metal_commit_wait(cb2);

        uint32_t num_braces = I.blk_bcnt_pre.ptr<uint32_t>()[num_blocks];

        uint32_t kvcap = num_braces ? num_braces : 1u;
        I.keys_in.ensure(dev, (size_t)kvcap * sizeof(uint32_t));
        I.keys_out.ensure(dev, (size_t)kvcap * sizeof(uint32_t));
        I.vals_in.ensure(dev, (size_t)kvcap * sizeof(uint32_t));
        I.vals_out.ensure(dev, (size_t)kvcap * sizeof(uint32_t));

        // ---------------- CB3: TU fill + fused depth emit + brace sort + link ----------------
        id<MTLCommandBuffer> cb3 = [metal_queue() commandBuffer];

        if (num_tus > 0u) {
            uint32_t grid_tu = (num_tus + 63u) / 64u;
            id<MTLComputeCommandEncoder> enc = [cb3 computeCommandEncoder];
            [enc setComputePipelineState:I.p_fill_tu];
            [enc setBuffer:eofs_final offset:0 atIndex:0];
            [enc setBytes:&num_tus length:sizeof(num_tus) atIndex:1];
            [enc setBytes:&N length:sizeof(N) atIndex:2];
            [enc setBuffer:ts.kind_buf.buf offset:0 atIndex:3];
            [enc setBuffer:I.blk_delta_pre.buf offset:0 atIndex:4];
            [enc setBuffer:d_tus offset:0 atIndex:5];
            [enc setBuffer:I.tu_base_depth.buf offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(grid_tu, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
        }

        {
            id<MTLComputeCommandEncoder> enc = [cb3 computeCommandEncoder];
            [enc setComputePipelineState:I.p_fused_emit];
            [enc setBuffer:ts.kind_buf.buf offset:0 atIndex:0];
            [enc setBytes:&N length:sizeof(N) atIndex:1];
            [enc setBuffer:eofs_final offset:0 atIndex:2];
            [enc setBytes:&total_eofs length:sizeof(total_eofs) atIndex:3];
            [enc setBytes:&num_tus length:sizeof(num_tus) atIndex:4];
            [enc setBuffer:I.blk_delta_pre.buf offset:0 atIndex:5];
            [enc setBuffer:I.blk_bcnt_pre.buf offset:0 atIndex:6];
            [enc setBuffer:I.tu_base_depth.buf offset:0 atIndex:7];
            [enc setBuffer:ts.depth_buf.buf offset:0 atIndex:8];
            [enc setBuffer:ts.match_buf.buf offset:0 atIndex:9];
            [enc setBuffer:I.keys_in.buf offset:0 atIndex:10];
            [enc setBuffer:I.vals_in.buf offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(IDX_THREADS, 1, 1)];
            [enc endEncoding];
        }

        if (num_braces >= 2u) {
            int tu_bits = 1;
            uint32_t max_tu = (total_eofs > num_tus) ? total_eofs : num_tus;
            while ((1u << tu_bits) <= max_tu && tu_bits < 16) tu_bits++;
            uint32_t end_bit = (uint32_t)(16 + tu_bits);
            mp.enc_radix_sort_pairs_u32(
                cb3, I.keys_in.buf, I.keys_out.buf,
                I.vals_in.buf, I.vals_out.buf, num_braces, end_bit);

            uint32_t link_grid = (num_braces + 255u) / 256u;
            id<MTLComputeCommandEncoder> enc = [cb3 computeCommandEncoder];
            [enc setComputePipelineState:I.p_link];
            [enc setBuffer:I.keys_out.buf offset:0 atIndex:0];
            [enc setBuffer:I.vals_out.buf offset:0 atIndex:1];
            [enc setBytes:&num_braces length:sizeof(num_braces) atIndex:2];
            [enc setBuffer:ts.kind_buf.buf offset:0 atIndex:3];
            [enc setBuffer:ts.match_buf.buf offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(link_grid, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        double ms3 = metal_commit_wait(cb3);
        out_ms = ms1 + ms2 + ms3;
    }
}
