#include "metal_primitives.h"

#include <string>
#include <vector>
#include <chrono>

#ifndef METAL_SRC_DIR
#define METAL_SRC_DIR "metal"
#endif

// ============================================================
// Runtime context / shader loading / timing
// ============================================================

MetalContext& metal_ctx() {
    static MetalContext* ctx = nullptr;
    if (!ctx) {
        ctx = new MetalContext();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "[Metal] MTLCreateSystemDefaultDevice() returned nil (no Metal GPU)\n");
            exit(1);
        }
        ctx->dev = [dev retain];
        id<MTLCommandQueue> q = [ctx->dev newCommandQueue];
        if (!q) {
            fprintf(stderr, "[Metal] failed to create command queue\n");
            exit(1);
        }
        ctx->queue = [q retain];
    }
    return *ctx;
}

static std::string metal_read_text_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[Metal] cannot open shader file: %s\n", path);
        exit(1);
    }
    std::string s;
    char buf[16384];
    size_t got;
    while ((got = fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, got);
    fclose(f);
    return s;
}

id<MTLLibrary> metal_load_library(id<MTLDevice> dev, const char* shader_file) {
    @autoreleasepool {
        std::string dir = METAL_SRC_DIR;
        std::string common_path = dir + "/metal_common.metal";
        std::string shader_path = dir + "/" + shader_file;
        std::string common_src = metal_read_text_file(common_path.c_str());
        std::string shader_src = metal_read_text_file(shader_path.c_str());

        const std::string inc = "#include \"metal_common.metal\"";
        size_t pos = shader_src.find(inc);
        if (pos != std::string::npos) {
            shader_src.replace(pos, inc.size(), common_src);
        } else {
            shader_src = common_src + "\n" + shader_src;
        }
        shader_src = "#include <metal_stdlib>\n" + shader_src;

        NSString* src = [[NSString alloc] initWithBytes:shader_src.data()
                                                 length:shader_src.size()
                                               encoding:NSUTF8StringEncoding];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "============================================================\n");
            fprintf(stderr, "[Metal] Shader compilation FAILED for %s\n", shader_path.c_str());
            if (err) {
                fprintf(stderr, "%s\n", [[err localizedDescription] UTF8String]);
                fprintf(stderr, "userInfo: %s\n", [[[err userInfo] description] UTF8String]);
            } else {
                fprintf(stderr, "(NSError was nil)\n");
            }
            fprintf(stderr, "============================================================\n");
            fflush(stderr);
            [src release];
            [opts release];
            exit(1);
        }
        [src release];
        [opts release];
        return lib;
    }
}

id<MTLComputePipelineState> metal_make_pipeline(
    id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn_name)
{
    @autoreleasepool {
        NSString* name = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            fprintf(stderr, "[Metal] kernel function '%s' not found in shader library\n", fn_name);
            exit(1);
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        [fn release];
        if (!pso) {
            fprintf(stderr, "[Metal] Failed to create pipeline state for '%s':\n%s\n",
                    fn_name, err ? [[err localizedDescription] UTF8String] : "(no error)");
            exit(1);
        }
        return pso;
    }
}

double metal_commit_wait(id<MTLCommandBuffer> cb, double* out_wall_ms) {
    auto t0 = std::chrono::high_resolution_clock::now();
    [cb commit];
    [cb waitUntilCompleted];
    auto t1 = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_wall_ms) *out_wall_ms = wall_ms;
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "[Metal] command buffer failed (status=%ld): %s\n",
                (long)cb.status, cb.error ? [[cb.error localizedDescription] UTF8String] : "(no error)");
        exit(1);
    }
    double gs = cb.GPUStartTime;
    double ge = cb.GPUEndTime;
    if (ge > gs && gs > 0.0) return (ge - gs) * 1000.0;
    return wall_ms;
}

static inline void metal_blit_copy(id<MTLCommandBuffer> cb,
                                   id<MTLBuffer> dst, id<MTLBuffer> src, size_t bytes) {
    if (!bytes || dst == src) return;
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
    [blit endEncoding];
}

// ============================================================
// MetalPrimitives
// ============================================================

MetalPrimitives& metal_prim() {
    static MetalPrimitives* p = nullptr;
    if (!p) {
        p = new MetalPrimitives();
        p->init();
    }
    return *p;
}

void MetalPrimitives::init() {
    if (initialized) return;
    id<MTLDevice> dev = metal_device();
    id<MTLLibrary> lib = metal_load_library(dev, "metal_primitives.metal");
    p_scan_block        = metal_make_pipeline(dev, lib, "k_scan_block_u32");
    p_add_block         = metal_make_pipeline(dev, lib, "k_add_block_prefix_u32");
    p_scan_block_dfa    = metal_make_pipeline(dev, lib, "k_scan_block_dfa");
    p_add_block_dfa     = metal_make_pipeline(dev, lib, "k_add_block_prefix_dfa");
    p_radix_hist_rank   = metal_make_pipeline(dev, lib, "k_radix_hist_rank");
    p_radix_scan_bins   = metal_make_pipeline(dev, lib, "k_radix_scan_bins");
    p_radix_bin_offsets = metal_make_pipeline(dev, lib, "k_radix_bin_offsets");
    p_radix_scatter_keys  = metal_make_pipeline(dev, lib, "k_radix_scatter_keys");
    p_radix_scatter_pairs = metal_make_pipeline(dev, lib, "k_radix_scatter_pairs");
    initialized = true;
}

static constexpr int MP_MAX_LEVELS = 12;

void MetalPrimitives::enc_exclusive_sum_u32(
    id<MTLCommandBuffer> cb, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n)
{
    if (n == 0) return;
    id<MTLDevice> dev = metal_device();

    uint32_t sizes[MP_MAX_LEVELS];
    uint32_t m = n;
    int L = 0;
    while (m > 256u) {
        if (L + 1 >= MP_MAX_LEVELS) {
            fprintf(stderr, "[Metal] exclusive_sum_u32: n=%u exceeds scan hierarchy depth\n", n);
            exit(1);
        }
        sizes[L] = m;
        m = (m + 255u) >> 8u;
        L++;
    }
    sizes[L] = m;

    // Ensure per-level scratch buffers.
    for (int l = 0; l <= L; l++) {
        uint32_t nb = (sizes[l] + 255u) >> 8u;
        if (nb == 0u) nb = 1u;
        scan_sum[0][l].ensure(dev, (size_t)nb * sizeof(uint32_t));
        if (l >= 1) scan_out[0][l].ensure(dev, (size_t)sizes[l] * sizeof(uint32_t));
    }

    for (int l = 0; l <= L; l++) {
        id<MTLBuffer> in_b  = (l == 0) ? src : scan_sum[0][l - 1].buf;
        id<MTLBuffer> out_b = (l == 0) ? dst : scan_out[0][l].buf;
        id<MTLBuffer> sum_b = scan_sum[0][l].buf;
        uint32_t grid = (sizes[l] + 255u) >> 8u;
        uint32_t len = sizes[l];

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_scan_block];
        [enc setBuffer:in_b  offset:0 atIndex:0];
        [enc setBuffer:out_b offset:0 atIndex:1];
        [enc setBuffer:sum_b offset:0 atIndex:2];
        [enc setBytes:&len length:sizeof(len) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    for (int l = L - 1; l >= 0; l--) {
        id<MTLBuffer> out_b  = (l == 0) ? dst : scan_out[0][l].buf;
        id<MTLBuffer> pref_b = scan_out[0][l + 1].buf;
        uint32_t len = sizes[l];
        uint32_t grid = (sizes[l] + 255u) >> 8u;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_add_block];
        [enc setBuffer:out_b  offset:0 atIndex:0];
        [enc setBuffer:pref_b offset:0 atIndex:1];
        [enc setBytes:&len length:sizeof(len) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }
}

void MetalPrimitives::enc_exclusive_sum_i32(
    id<MTLCommandBuffer> cb, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n)
{
    // Two's-complement addition is bitwise identical for signed/unsigned scans.
    enc_exclusive_sum_u32(cb, src, dst, n);
}

void MetalPrimitives::enc_exclusive_scan_dfa(
    id<MTLCommandBuffer> cb, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n)
{
    if (n == 0) return;
    id<MTLDevice> dev = metal_device();

    uint32_t sizes[MP_MAX_LEVELS];
    uint32_t m = n;
    int L = 0;
    while (m > 256u) {
        if (L + 1 >= MP_MAX_LEVELS) {
            fprintf(stderr, "[Metal] exclusive_scan_dfa: n=%u exceeds scan hierarchy depth\n", n);
            exit(1);
        }
        sizes[L] = m;
        m = (m + 255u) >> 8u;
        L++;
    }
    sizes[L] = m;

    for (int l = 0; l <= L; l++) {
        uint32_t nb = (sizes[l] + 255u) >> 8u;
        if (nb == 0u) nb = 1u;
        scan_sum[1][l].ensure(dev, (size_t)nb * sizeof(uint64_t));
        if (l >= 1) scan_out[1][l].ensure(dev, (size_t)sizes[l] * sizeof(uint64_t));
    }

    for (int l = 0; l <= L; l++) {
        id<MTLBuffer> in_b  = (l == 0) ? src : scan_sum[1][l - 1].buf;
        id<MTLBuffer> out_b = (l == 0) ? dst : scan_out[1][l].buf;
        id<MTLBuffer> sum_b = scan_sum[1][l].buf;
        uint32_t grid = (sizes[l] + 255u) >> 8u;
        uint32_t len = sizes[l];

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_scan_block_dfa];
        [enc setBuffer:in_b  offset:0 atIndex:0];
        [enc setBuffer:out_b offset:0 atIndex:1];
        [enc setBuffer:sum_b offset:0 atIndex:2];
        [enc setBytes:&len length:sizeof(len) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    for (int l = L - 1; l >= 0; l--) {
        id<MTLBuffer> out_b  = (l == 0) ? dst : scan_out[1][l].buf;
        id<MTLBuffer> pref_b = scan_out[1][l + 1].buf;
        uint32_t len = sizes[l];
        uint32_t grid = (sizes[l] + 255u) >> 8u;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_add_block_dfa];
        [enc setBuffer:out_b  offset:0 atIndex:0];
        [enc setBuffer:pref_b offset:0 atIndex:1];
        [enc setBytes:&len length:sizeof(len) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }
}

void MetalPrimitives::enc_radix_sort_keys_u32(
    id<MTLCommandBuffer> cb, id<MTLBuffer> keys_in, id<MTLBuffer> keys_out, uint32_t n)
{
    if (n == 0) return;
    id<MTLDevice> dev = metal_device();
    if (n == 1) {
        metal_blit_copy(cb, keys_out, keys_in, sizeof(uint32_t));
        return;
    }
    uint32_t num_blocks = (n + 255u) >> 8u;
    radix_keys_a.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_keys_b.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_ranks.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_hist.ensure(dev, ((size_t)num_blocks * 16u + 16u) * sizeof(uint32_t));
    radix_bin_offsets.ensure(dev, 16u * sizeof(uint32_t));

    id<MTLBuffer> kA = radix_keys_a.buf;
    id<MTLBuffer> kB = radix_keys_b.buf;
    id<MTLBuffer> cur = keys_in;
    bool need_copy = false;

    for (uint32_t pass = 0; pass < 8u; pass++) {
        uint32_t shift = pass * 4u;
        id<MTLBuffer> dest;
        if (pass == 7u) {
            if (keys_out != cur) {
                dest = keys_out;
            } else {
                dest = (cur == kA) ? kB : kA;
                need_copy = true;
            }
        } else {
            dest = (pass % 2u == 0u) ? kA : kB;
        }

        id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
        [e1 setComputePipelineState:p_radix_hist_rank];
        [e1 setBuffer:cur offset:0 atIndex:0];
        [e1 setBuffer:radix_ranks.buf offset:0 atIndex:1];
        [e1 setBuffer:radix_hist.buf offset:0 atIndex:2];
        [e1 setBytes:&n length:sizeof(n) atIndex:3];
        [e1 setBytes:&shift length:sizeof(shift) atIndex:4];
        [e1 dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e1 endEncoding];

        id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoder];
        [e2 setComputePipelineState:p_radix_scan_bins];
        [e2 setBuffer:radix_hist.buf offset:0 atIndex:0];
        [e2 setBytes:&num_blocks length:sizeof(num_blocks) atIndex:1];
        [e2 dispatchThreadgroups:MTLSizeMake(16, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e2 endEncoding];

        id<MTLComputeCommandEncoder> e2b = [cb computeCommandEncoder];
        [e2b setComputePipelineState:p_radix_bin_offsets];
        [e2b setBuffer:radix_hist.buf offset:0 atIndex:0];
        [e2b setBuffer:radix_bin_offsets.buf offset:0 atIndex:1];
        [e2b setBytes:&num_blocks length:sizeof(num_blocks) atIndex:2];
        [e2b dispatchThreadgroups:MTLSizeMake(1, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        [e2b endEncoding];

        id<MTLComputeCommandEncoder> e3 = [cb computeCommandEncoder];
        [e3 setComputePipelineState:p_radix_scatter_keys];
        [e3 setBuffer:cur offset:0 atIndex:0];
        [e3 setBuffer:radix_ranks.buf offset:0 atIndex:1];
        [e3 setBuffer:radix_hist.buf offset:0 atIndex:2];
        [e3 setBuffer:radix_bin_offsets.buf offset:0 atIndex:3];
        [e3 setBuffer:dest offset:0 atIndex:4];
        [e3 setBytes:&n length:sizeof(n) atIndex:5];
        [e3 setBytes:&shift length:sizeof(shift) atIndex:6];
        [e3 dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e3 endEncoding];

        cur = dest;
    }
    if (need_copy) metal_blit_copy(cb, keys_out, cur, (size_t)n * sizeof(uint32_t));
}

void MetalPrimitives::enc_radix_sort_pairs_u32(
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> keys_in, id<MTLBuffer> keys_out,
    id<MTLBuffer> vals_in, id<MTLBuffer> vals_out,
    uint32_t n, uint32_t end_bit)
{
    if (n == 0) return;
    if (end_bit > 32u) end_bit = 32u;
    uint32_t passes = (end_bit + 3u) >> 2u;

    id<MTLDevice> dev = metal_device();
    if (n == 1 || passes == 0u) {
        metal_blit_copy(cb, keys_out, keys_in, (size_t)n * sizeof(uint32_t));
        metal_blit_copy(cb, vals_out, vals_in, (size_t)n * sizeof(uint32_t));
        return;
    }

    uint32_t num_blocks = (n + 255u) >> 8u;
    radix_keys_a.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_keys_b.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_vals_a.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_vals_b.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_ranks.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_hist.ensure(dev, ((size_t)num_blocks * 16u + 16u) * sizeof(uint32_t));
    radix_bin_offsets.ensure(dev, 16u * sizeof(uint32_t));

    id<MTLBuffer> kA = radix_keys_a.buf, kB = radix_keys_b.buf;
    id<MTLBuffer> vA = radix_vals_a.buf, vB = radix_vals_b.buf;
    id<MTLBuffer> cur_k = keys_in, cur_v = vals_in;
    bool copy_k = false, copy_v = false;

    for (uint32_t pass = 0; pass < passes; pass++) {
        uint32_t shift = pass * 4u;
        id<MTLBuffer> dest_k, dest_v;
        bool last = (pass + 1u == passes);
        if (last) {
            if (keys_out != cur_k) {
                dest_k = keys_out;
            } else {
                dest_k = (cur_k == kA) ? kB : kA;
                copy_k = true;
            }
            if (vals_out != cur_v) {
                dest_v = vals_out;
            } else {
                dest_v = (cur_v == vA) ? vB : vA;
                copy_v = true;
            }
        } else {
            bool even = ((pass & 1u) == 0u);
            dest_k = even ? kA : kB;
            dest_v = even ? vA : vB;
        }

        id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
        [e1 setComputePipelineState:p_radix_hist_rank];
        [e1 setBuffer:cur_k offset:0 atIndex:0];
        [e1 setBuffer:radix_ranks.buf offset:0 atIndex:1];
        [e1 setBuffer:radix_hist.buf offset:0 atIndex:2];
        [e1 setBytes:&n length:sizeof(n) atIndex:3];
        [e1 setBytes:&shift length:sizeof(shift) atIndex:4];
        [e1 dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e1 endEncoding];

        id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoder];
        [e2 setComputePipelineState:p_radix_scan_bins];
        [e2 setBuffer:radix_hist.buf offset:0 atIndex:0];
        [e2 setBytes:&num_blocks length:sizeof(num_blocks) atIndex:1];
        [e2 dispatchThreadgroups:MTLSizeMake(16, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e2 endEncoding];

        id<MTLComputeCommandEncoder> e2b = [cb computeCommandEncoder];
        [e2b setComputePipelineState:p_radix_bin_offsets];
        [e2b setBuffer:radix_hist.buf offset:0 atIndex:0];
        [e2b setBuffer:radix_bin_offsets.buf offset:0 atIndex:1];
        [e2b setBytes:&num_blocks length:sizeof(num_blocks) atIndex:2];
        [e2b dispatchThreadgroups:MTLSizeMake(1, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        [e2b endEncoding];

        id<MTLComputeCommandEncoder> e3 = [cb computeCommandEncoder];
        [e3 setComputePipelineState:p_radix_scatter_pairs];
        [e3 setBuffer:cur_k offset:0 atIndex:0];
        [e3 setBuffer:cur_v offset:0 atIndex:1];
        [e3 setBuffer:radix_ranks.buf offset:0 atIndex:2];
        [e3 setBuffer:radix_hist.buf offset:0 atIndex:3];
        [e3 setBuffer:radix_bin_offsets.buf offset:0 atIndex:4];
        [e3 setBuffer:dest_k offset:0 atIndex:5];
        [e3 setBuffer:dest_v offset:0 atIndex:6];
        [e3 setBytes:&n length:sizeof(n) atIndex:7];
        [e3 setBytes:&shift length:sizeof(shift) atIndex:8];
        [e3 dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e3 endEncoding];

        cur_k = dest_k;
        cur_v = dest_v;
    }
    if (copy_k) metal_blit_copy(cb, keys_out, cur_k, (size_t)n * sizeof(uint32_t));
    if (copy_v) metal_blit_copy(cb, vals_out, cur_v, (size_t)n * sizeof(uint32_t));
}

// ============================================================
// Free-function wrappers
// ============================================================

void exclusive_sum_u32(id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n) {
    @autoreleasepool {
        MetalPrimitives& mp = metal_prim();
        id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
        mp.enc_exclusive_sum_u32(cb, src, dst, n);
        metal_commit_wait(cb);
    }
}

void exclusive_sum_i32(id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n) {
    @autoreleasepool {
        MetalPrimitives& mp = metal_prim();
        id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
        mp.enc_exclusive_sum_i32(cb, src, dst, n);
        metal_commit_wait(cb);
    }
}

void exclusive_scan_dfa(id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n) {
    @autoreleasepool {
        MetalPrimitives& mp = metal_prim();
        id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
        mp.enc_exclusive_scan_dfa(cb, src, dst, n);
        metal_commit_wait(cb);
    }
}

void radix_sort_keys_u32(id<MTLBuffer> keys_in, id<MTLBuffer> keys_out, uint32_t n) {
    @autoreleasepool {
        MetalPrimitives& mp = metal_prim();
        id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
        mp.enc_radix_sort_keys_u32(cb, keys_in, keys_out, n);
        metal_commit_wait(cb);
    }
}

void radix_sort_pairs_u32(id<MTLBuffer> keys_in, id<MTLBuffer> keys_out,
                          id<MTLBuffer> vals_in, id<MTLBuffer> vals_out,
                          uint32_t n, uint32_t end_bit) {
    @autoreleasepool {
        MetalPrimitives& mp = metal_prim();
        id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
        mp.enc_radix_sort_pairs_u32(cb, keys_in, keys_out, vals_in, vals_out, n, end_bit);
        metal_commit_wait(cb);
    }
}
