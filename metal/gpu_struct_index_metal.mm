#include "gpu_struct_index_metal.h"
#include "metal_primitives.h"

#include <mutex>

struct GpuIdxCacheMetal {
    bool initialized = false;
    id<MTLComputePipelineState> p_block_reduce = nil;
    id<MTLComputePipelineState> p_depth_minmax = nil;
    id<MTLComputePipelineState> p_emit_eofs = nil;
    id<MTLComputePipelineState> p_fill_tu = nil;
    id<MTLComputePipelineState> p_fused_emit = nil;
    id<MTLComputePipelineState> p_link = nil;
    id<MTLComputePipelineState> p_link_u64 = nil;

    MetalBuffer blk_delta, blk_delta_pre;
    MetalBuffer blk_bcnt, blk_bcnt_pre;
    MetalBuffer blk_ecnt, blk_ecnt_pre;
    MetalBuffer blk_min_rel, blk_max_rel;
    MetalBuffer depth_minmax;
    MetalBuffer eof_idx;
    MetalBuffer tu_base_depth;
    MetalBuffer keys_in, keys_out;
    MetalBuffer keys64_in, keys64_out;
    MetalBuffer vals_in, vals_out;

    void init() {
        if (initialized) return;
        id<MTLDevice> dev = metal_device();
        id<MTLLibrary> lib = metal_load_library(dev, "gpu_struct_index.metal");
        p_block_reduce = metal_make_pipeline(dev, lib, "k_idx_block_reduce");
        p_depth_minmax = metal_make_pipeline(dev, lib, "k_idx_depth_minmax");
        p_emit_eofs    = metal_make_pipeline(dev, lib, "k_idx_emit_eofs");
        p_fill_tu      = metal_make_pipeline(dev, lib, "k_idx_fill_tu_and_base_depth");
        p_fused_emit   = metal_make_pipeline(dev, lib, "k_idx_fused_emit");
        p_link         = metal_make_pipeline(dev, lib, "k_link_matched_braces");
        p_link_u64     = metal_make_pipeline(dev, lib, "k_link_matched_braces_u64");
        [lib release];
        initialized = true;
    }
};

static GpuIdxCacheMetal* g_idx_cache = nullptr;
static std::once_flag g_idx_cache_once;

static GpuIdxCacheMetal& idx_cache_metal() {
    std::call_once(g_idx_cache_once, [] {
        g_idx_cache = new GpuIdxCacheMetal();
        g_idx_cache->init();
    });
    return *g_idx_cache;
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

    std::lock_guard<std::mutex> lk(metal_global_mutex());
    @autoreleasepool {
        GpuIdxCacheMetal& I = idx_cache_metal();
        MetalPrimitives& mp = metal_prim();
        id<MTLDevice> dev = metal_device();

        size_t num_blocks_sz = ((size_t)N + IDX_TILE - 1u) / IDX_TILE;
        if (num_blocks_sz > (size_t)UINT32_MAX) {
            fprintf(stderr, "[Metal] structural indexer block count overflow: %zu\n", num_blocks_sz);
            exit(1);
        }
        uint32_t num_blocks = (uint32_t)num_blocks_sz;

        I.blk_delta.ensure(dev, (size_t)(num_blocks + 1u) * sizeof(int32_t));
        I.blk_delta_pre.ensure(dev, (size_t)(num_blocks + 1u) * sizeof(int32_t));
        I.blk_bcnt.ensure(dev, (size_t)(num_blocks + 1u) * sizeof(uint32_t));
        I.blk_bcnt_pre.ensure(dev, (size_t)(num_blocks + 1u) * sizeof(uint32_t));
        I.blk_ecnt.ensure(dev, (size_t)(num_blocks + 1u) * sizeof(uint32_t));
        I.blk_ecnt_pre.ensure(dev, (size_t)(num_blocks + 1u) * sizeof(uint32_t));
        I.blk_min_rel.ensure(dev, (size_t)num_blocks * sizeof(int32_t));
        I.blk_max_rel.ensure(dev, (size_t)num_blocks * sizeof(int32_t));
        I.depth_minmax.ensure(dev, 2u * sizeof(int32_t));
        I.tu_base_depth.ensure(dev, (size_t)((size_t)num_tus + 1u) * sizeof(int32_t));

        // Host-initialized sentinels (unified memory).
        I.blk_delta.ptr<int32_t>()[num_blocks] = 0;
        I.blk_bcnt.ptr<uint32_t>()[num_blocks] = 0u;
        I.blk_ecnt.ptr<uint32_t>()[num_blocks] = 0u;

        // ---------------- CB1: block reduce + 3 block scans + depth range ----------------
        id<MTLCommandBuffer> cb1 = [metal_queue() commandBuffer];
        {
            id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
            [enc setComputePipelineState:I.p_block_reduce];
            [enc setBuffer:ts.kind_buf.buf offset:0 atIndex:0];
            [enc setBytes:&N length:sizeof(N) atIndex:1];
            [enc setBuffer:I.blk_delta.buf offset:0 atIndex:2];
            [enc setBuffer:I.blk_bcnt.buf offset:0 atIndex:3];
            [enc setBuffer:I.blk_ecnt.buf offset:0 atIndex:4];
            [enc setBuffer:I.blk_min_rel.buf offset:0 atIndex:5];
            [enc setBuffer:I.blk_max_rel.buf offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(IDX_THREADS, 1, 1)];
            [enc endEncoding];
        }
        mp.enc_exclusive_sum_i32(cb1, I.blk_delta.buf, I.blk_delta_pre.buf, num_blocks + 1u);
        mp.enc_exclusive_sum_u32(cb1, I.blk_bcnt.buf, I.blk_bcnt_pre.buf, num_blocks + 1u);
        mp.enc_exclusive_sum_u32(cb1, I.blk_ecnt.buf, I.blk_ecnt_pre.buf, num_blocks + 1u);
        {
            id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
            [enc setComputePipelineState:I.p_depth_minmax];
            [enc setBuffer:I.blk_delta_pre.buf offset:0 atIndex:0];
            [enc setBuffer:I.blk_min_rel.buf offset:0 atIndex:1];
            [enc setBuffer:I.blk_max_rel.buf offset:0 atIndex:2];
            [enc setBytes:&num_blocks length:sizeof(num_blocks) atIndex:3];
            [enc setBuffer:I.depth_minmax.buf offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
        }
        double ms1 = metal_commit_wait(cb1);

        // Both totals are available after a single sync.
        uint32_t total_eofs = I.blk_ecnt_pre.ptr<uint32_t>()[num_blocks];
        uint32_t num_braces = I.blk_bcnt_pre.ptr<uint32_t>()[num_blocks];
        int gmin = I.depth_minmax.ptr<int32_t>()[0];
        int gmax = I.depth_minmax.ptr<int32_t>()[1];
        int64_t depth_span = (int64_t)gmax - (int64_t)gmin;

        // Fast 32-bit key path requires tu < 2^16, eofs < 2^16 and brace
        // depth fitting in biased 16-bit range [-32768, 32767].
        bool use_u64 = (num_tus >= 65536u || total_eofs >= 65536u || depth_span > 32767);

        uint32_t eof_cap = (total_eofs > 0u) ? total_eofs : 1u;
        I.eof_idx.ensure(dev, (size_t)eof_cap * sizeof(uint32_t));

        uint32_t kvcap = num_braces ? num_braces : 1u;
        I.keys_in.ensure(dev, (size_t)kvcap * sizeof(uint32_t));
        I.keys_out.ensure(dev, (size_t)kvcap * sizeof(uint32_t));
        I.vals_in.ensure(dev, (size_t)kvcap * sizeof(uint32_t));
        I.vals_out.ensure(dev, (size_t)kvcap * sizeof(uint32_t));
        if (use_u64) {
            I.keys64_in.ensure(dev, (size_t)kvcap * sizeof(uint64_t));
            I.keys64_out.ensure(dev, (size_t)kvcap * sizeof(uint64_t));
        } else if (!I.keys64_in.buf) {
            I.keys64_in.ensure(dev, 16u);
        }

        id<MTLBuffer> keys64_in_buf = I.keys64_in.buf;
        uint32_t use_u64_u32 = use_u64 ? 1u : 0u;

        // ---------------- CB2: emit sorted EOFs + fill TU + fused emit + brace sort + link ----------------
        id<MTLCommandBuffer> cb2 = [metal_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        bool have_disp = false;

        if (total_eofs > 0u) {
            [enc2 setComputePipelineState:I.p_emit_eofs];
            [enc2 setBuffer:ts.kind_buf.buf offset:0 atIndex:0];
            [enc2 setBytes:&N length:sizeof(N) atIndex:1];
            [enc2 setBuffer:I.blk_ecnt_pre.buf offset:0 atIndex:2];
            [enc2 setBuffer:I.eof_idx.buf offset:0 atIndex:3];
            [enc2 dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(IDX_THREADS, 1, 1)];
            have_disp = true;
        }
        if (num_tus > 0u) {
            if (have_disp) [enc2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t grid_tu = (uint32_t)(((uint64_t)num_tus + 63u) / 64u);
            [enc2 setComputePipelineState:I.p_fill_tu];
            [enc2 setBuffer:I.eof_idx.buf offset:0 atIndex:0];
            [enc2 setBytes:&total_eofs length:sizeof(total_eofs) atIndex:1];
            [enc2 setBytes:&num_tus length:sizeof(num_tus) atIndex:2];
            [enc2 setBytes:&N length:sizeof(N) atIndex:3];
            [enc2 setBuffer:ts.kind_buf.buf offset:0 atIndex:4];
            [enc2 setBuffer:I.blk_delta_pre.buf offset:0 atIndex:5];
            [enc2 setBuffer:d_tus offset:0 atIndex:6];
            [enc2 setBuffer:I.tu_base_depth.buf offset:0 atIndex:7];
            [enc2 dispatchThreadgroups:MTLSizeMake(grid_tu, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            have_disp = true;
        }
        {
            if (have_disp) [enc2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc2 setComputePipelineState:I.p_fused_emit];
            [enc2 setBuffer:ts.kind_buf.buf offset:0 atIndex:0];
            [enc2 setBytes:&N length:sizeof(N) atIndex:1];
            [enc2 setBuffer:I.eof_idx.buf offset:0 atIndex:2];
            [enc2 setBytes:&total_eofs length:sizeof(total_eofs) atIndex:3];
            [enc2 setBytes:&num_tus length:sizeof(num_tus) atIndex:4];
            [enc2 setBuffer:I.blk_delta_pre.buf offset:0 atIndex:5];
            [enc2 setBuffer:I.blk_bcnt_pre.buf offset:0 atIndex:6];
            [enc2 setBuffer:I.tu_base_depth.buf offset:0 atIndex:7];
            [enc2 setBuffer:ts.depth_buf.buf offset:0 atIndex:8];
            [enc2 setBuffer:ts.match_buf.buf offset:0 atIndex:9];
            [enc2 setBuffer:I.keys_in.buf offset:0 atIndex:10];
            [enc2 setBuffer:I.vals_in.buf offset:0 atIndex:11];
            [enc2 setBuffer:keys64_in_buf offset:0 atIndex:12];
            [enc2 setBytes:&use_u64_u32 length:sizeof(use_u64_u32) atIndex:13];
            [enc2 dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(IDX_THREADS, 1, 1)];
        }
        [enc2 endEncoding];

        if (num_braces >= 2u) {
            uint32_t link_grid = (uint32_t)(((uint64_t)num_braces + 255u) / 256u);
            if (!use_u64) {
                int tu_bits = 1;
                uint32_t max_tu = (total_eofs > num_tus) ? total_eofs : num_tus;
                while ((1u << tu_bits) <= max_tu && tu_bits < 16) tu_bits++;
                uint32_t end_bit = (uint32_t)(16 + tu_bits);
                mp.enc_radix_sort_pairs_u32(
                    cb2, I.keys_in.buf, I.keys_out.buf,
                    I.vals_in.buf, I.vals_out.buf, num_braces, end_bit);

                id<MTLComputeCommandEncoder> enc3 = [cb2 computeCommandEncoder];
                [enc3 setComputePipelineState:I.p_link];
                [enc3 setBuffer:I.keys_out.buf offset:0 atIndex:0];
                [enc3 setBuffer:I.vals_out.buf offset:0 atIndex:1];
                [enc3 setBytes:&num_braces length:sizeof(num_braces) atIndex:2];
                [enc3 setBuffer:ts.kind_buf.buf offset:0 atIndex:3];
                [enc3 setBuffer:ts.match_buf.buf offset:0 atIndex:4];
                [enc3 dispatchThreadgroups:MTLSizeMake(link_grid, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc3 endEncoding];
            } else {
                mp.enc_radix_sort_pairs_u64(
                    cb2, I.keys64_in.buf, I.keys64_out.buf,
                    I.vals_in.buf, I.vals_out.buf, num_braces, 64u);

                id<MTLComputeCommandEncoder> enc3 = [cb2 computeCommandEncoder];
                [enc3 setComputePipelineState:I.p_link_u64];
                [enc3 setBuffer:I.keys64_out.buf offset:0 atIndex:0];
                [enc3 setBuffer:I.vals_out.buf offset:0 atIndex:1];
                [enc3 setBytes:&num_braces length:sizeof(num_braces) atIndex:2];
                [enc3 setBuffer:ts.kind_buf.buf offset:0 atIndex:3];
                [enc3 setBuffer:ts.match_buf.buf offset:0 atIndex:4];
                [enc3 dispatchThreadgroups:MTLSizeMake(link_grid, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc3 endEncoding];
            }
        }
        double ms2 = metal_commit_wait(cb2);
        out_ms = ms1 + ms2;
    }
}
