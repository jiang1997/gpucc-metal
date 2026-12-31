#include "gpu_lexer_metal.h"
#include "metal_primitives.h"

#include <algorithm>
#include <mutex>

// ============================================================
// Token stream source / unified-memory allocation helpers
// ============================================================

void metal_ts_set_source(MetalTokenStreamSoA& ts, const char* data, uint32_t n) {
    if (!ts.src_buf || n > ts.src_cap) {
        uint32_t newcap = (n < 16u) ? 16u : n;
        if (ts.src_buf) { [ts.src_buf release]; ts.src_buf = nil; }
        ts.src_buf = [metal_device() newBufferWithLength:(size_t)newcap
                                                 options:MTLResourceStorageModeShared];
        if (!ts.src_buf) {
            fprintf(stderr, "[Metal] failed to allocate source buffer (%u bytes)\n", newcap);
            exit(1);
        }
        ts.src_cap = newcap;
        ts.d_src = (char*)[ts.src_buf contents];
    }
    ts.src_size = n;
    if (n > 0 && data) memcpy(ts.d_src, data, n);
}

void metal_ts_release(MetalTokenStreamSoA& ts) {
    if (ts.src_buf) { [ts.src_buf release]; ts.src_buf = nil; }
    ts.d_src = nullptr;
    ts.src_size = 0;
    ts.src_cap = 0;
    ts.kind_buf.release();
    ts.off_buf.release();
    ts.len_buf.release();
    ts.val_buf.release();
    ts.flags_buf.release();
    ts.match_buf.release();
    ts.depth_buf.release();
    ts.d_kind = nullptr;
    ts.d_off = nullptr;
    ts.d_len = nullptr;
    ts.d_val = nullptr;
    ts.d_flags = nullptr;
    ts.d_match = nullptr;
    ts.d_depth = nullptr;
    ts.d_line = nullptr;
    ts.total_tokens = 0;
    ts.cap_tokens = 0;
}

static void metal_ts_ensure_tokens(MetalTokenStreamSoA& ts, uint32_t total_tokens) {
    if (total_tokens > ts.cap_tokens) {
        id<MTLDevice> dev = metal_device();
        // Overflow-safe growth: total + total/8 + 64K, clipped to uint32_t max.
        size_t newcap_sz = (size_t)total_tokens + ((size_t)total_tokens >> 3) + 65536u;
        if (newcap_sz > (size_t)UINT32_MAX) {
            fprintf(stderr, "[Metal] token capacity overflow: need %zu tokens\n", newcap_sz);
            exit(1);
        }
        uint32_t newcap = (uint32_t)newcap_sz;
        ts.kind_buf.ensure(dev, (size_t)newcap * sizeof(uint8_t));
        ts.off_buf.ensure(dev, (size_t)newcap * sizeof(uint32_t));
        ts.len_buf.ensure(dev, (size_t)newcap * sizeof(uint32_t));
        ts.val_buf.ensure(dev, (size_t)newcap * sizeof(uint64_t));
        ts.flags_buf.ensure(dev, (size_t)newcap * sizeof(uint16_t));
        ts.match_buf.ensure(dev, (size_t)newcap * sizeof(uint32_t));
        ts.depth_buf.ensure(dev, (size_t)newcap * sizeof(int32_t));
        ts.cap_tokens = newcap;
    }
    ts.total_tokens = total_tokens;
    ts.d_kind  = ts.kind_buf.ptr<uint8_t>();
    ts.d_off   = ts.off_buf.ptr<uint32_t>();
    ts.d_len   = ts.len_buf.ptr<uint32_t>();
    ts.d_val   = ts.val_buf.ptr<uint64_t>();
    ts.d_flags = ts.flags_buf.ptr<uint16_t>();
    ts.d_match = ts.match_buf.ptr<uint32_t>();
    ts.d_depth = ts.depth_buf.ptr<int32_t>();
    ts.d_line  = nullptr;
}

// ============================================================
// GPU Lexer pipelines + scratch cache
// ============================================================

struct GpuLexCacheMetal {
    bool initialized = false;
    id<MTLComputePipelineState> p_dfa_reduce = nil;
    id<MTLComputePipelineState> p_find_starts = nil;
    id<MTLComputePipelineState> p_count_chunks = nil;
    id<MTLComputePipelineState> p_emit_chunks = nil;
    id<MTLComputePipelineState> p_classify = nil;

    MetalBuffer chunk_trans;
    MetalBuffer chunk_prefix;
    MetalBuffer chunk_starts;
    MetalBuffer chunk_counts;
    MetalBuffer chunk_offsets;
    MetalBuffer float_ids;
    MetalBuffer float_count;
    MetalBuffer dfa_pair_tbl;

    void init() {
        if (initialized) return;
        id<MTLDevice> dev = metal_device();
        id<MTLLibrary> lib = metal_load_library(dev, "gpu_lexer.metal");
        p_dfa_reduce   = metal_make_pipeline(dev, lib, "k_dfa_chunk_reduce");
        p_find_starts  = metal_make_pipeline(dev, lib, "k_lex_find_starts");
        p_count_chunks = metal_make_pipeline(dev, lib, "k_lex_count_chunks");
        p_emit_chunks  = metal_make_pipeline(dev, lib, "k_lex_emit_chunks");
        p_classify     = metal_make_pipeline(dev, lib, "k_lex_classify_tokens");
        [lib release];
        // Build 2-byte DFA transition table (used by k_dfa_chunk_reduce).
        {
            static const uint32_t PAIR_N = 65536u;
            uint64_t* tbl = (uint64_t*)malloc((size_t)PAIR_N * sizeof(uint64_t));
            if (!tbl) { fprintf(stderr, "[Metal] failed to allocate DFA pair table\n"); exit(1); }
            uint64_t single[256];
            for (uint32_t c = 0; c < 256u; c++) single[c] = host_dfa_char_trans((unsigned char)c);
            for (uint32_t hi = 0; hi < 256u; hi++) {
                for (uint32_t lo = 0; lo < 256u; lo++) {
                    tbl[(hi << 8) | lo] = host_dfa_compose(single[lo], single[hi]);
                }
            }
            dfa_pair_tbl.ensure(dev, (size_t)PAIR_N * sizeof(uint64_t));
            memcpy(dfa_pair_tbl.raw(), tbl, (size_t)PAIR_N * sizeof(uint64_t));
            free(tbl);
        }
        initialized = true;
    }
};

static GpuLexCacheMetal* g_lex_cache = nullptr;
static std::once_flag g_lex_cache_once;

static GpuLexCacheMetal& lex_cache_metal() {
    std::call_once(g_lex_cache_once, [] {
        g_lex_cache = new GpuLexCacheMetal();
        g_lex_cache->init();
    });
    return *g_lex_cache;
}

// ============================================================
// Data-parallel GPU lexer (5 kernels, 2 command buffers)
// ============================================================

void run_gpu_data_parallel_lexer(
    MetalTokenStreamSoA& ts,
    id<MTLBuffer> d_tus,
    uint32_t num_tus,
    double& out_dfa_ms,
    double& out_tok_ms)
{
    (void)d_tus;
    (void)num_tus;
    std::lock_guard<std::mutex> lk(metal_global_mutex());
    @autoreleasepool {
        GpuLexCacheMetal& L = lex_cache_metal();
        MetalPrimitives& mp = metal_prim();
        id<MTLDevice> dev = metal_device();

        uint32_t n = ts.src_size;
        size_t num_chunks_sz = ((size_t)n + LEX_CHUNK - 1u) / LEX_CHUNK;
        if (num_chunks_sz == 0) num_chunks_sz = 1u;
        if (num_chunks_sz > (size_t)UINT32_MAX) {
            fprintf(stderr, "[Metal] lexer chunk count overflow: %zu\n", num_chunks_sz);
            exit(1);
        }
        uint32_t num_chunks = (uint32_t)num_chunks_sz;

        L.chunk_trans.ensure(dev, (size_t)num_chunks * sizeof(uint64_t));
        L.chunk_prefix.ensure(dev, (size_t)num_chunks * sizeof(uint64_t));
        L.chunk_starts.ensure(dev, (size_t)num_chunks * sizeof(uint32_t));
        L.chunk_counts.ensure(dev, (size_t)(num_chunks + 1u) * sizeof(uint32_t));
        L.chunk_offsets.ensure(dev, (size_t)(num_chunks + 1u) * sizeof(uint32_t));

        uint32_t grid  = (uint32_t)(((uint64_t)num_chunks + 255u) / 256u);
        uint32_t bgrid = (uint32_t)(((uint64_t)num_chunks + LEX_BLOCK - 1u) / LEX_BLOCK);

        // Host-initialized sentinel for the exclusive scan over chunk_counts.
        L.chunk_counts.ptr<uint32_t>()[num_chunks] = 0u;

        // ---------------- CB1: DFA reduce + scan + safe starts + count + prefix ----------------
        id<MTLCommandBuffer> cb1 = [metal_queue() commandBuffer];
        {
            id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
            [enc setComputePipelineState:L.p_dfa_reduce];
            [enc setBuffer:ts.src_buf offset:0 atIndex:0];
            [enc setBytes:&n length:sizeof(n) atIndex:1];
            [enc setBuffer:L.chunk_trans.buf offset:0 atIndex:2];
            [enc setBytes:&num_chunks length:sizeof(num_chunks) atIndex:3];
            [enc setBuffer:L.dfa_pair_tbl.buf offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(bgrid, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(LEX_BLOCK, 1, 1)];
            [enc endEncoding];
        }
        mp.enc_exclusive_scan_dfa(cb1, L.chunk_trans.buf, L.chunk_prefix.buf, num_chunks);
        {
            id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
            [enc setComputePipelineState:L.p_find_starts];
            [enc setBuffer:ts.src_buf offset:0 atIndex:0];
            [enc setBytes:&n length:sizeof(n) atIndex:1];
            [enc setBuffer:L.chunk_prefix.buf offset:0 atIndex:2];
            [enc setBuffer:L.chunk_starts.buf offset:0 atIndex:3];
            [enc setBytes:&num_chunks length:sizeof(num_chunks) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
            [enc setComputePipelineState:L.p_count_chunks];
            [enc setBuffer:ts.src_buf offset:0 atIndex:0];
            [enc setBytes:&n length:sizeof(n) atIndex:1];
            [enc setBuffer:L.chunk_starts.buf offset:0 atIndex:2];
            [enc setBuffer:L.chunk_counts.buf offset:0 atIndex:3];
            [enc setBytes:&num_chunks length:sizeof(num_chunks) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        mp.enc_exclusive_sum_u32(cb1, L.chunk_counts.buf, L.chunk_offsets.buf, num_chunks + 1u);
        out_dfa_ms = metal_commit_wait(cb1);

        uint32_t total_tokens = L.chunk_offsets.ptr<uint32_t>()[num_chunks];
        ts.total_tokens = total_tokens;
        metal_ts_ensure_tokens(ts, total_tokens);

        // Compact float-token id list: only the expected subset of tokens is
        // allocated (~1/16 of total) instead of total_tokens*4 bytes.
        uint32_t float_cap = std::max<uint32_t>(4096u, total_tokens / 16u);
        L.float_ids.ensure(dev, (size_t)float_cap * sizeof(uint32_t));
        L.float_count.ensure(dev, sizeof(uint32_t));

        // ---------------- CB2: coalesced emit + parallel classify ----------------
        double emit_ms = 0.0;
        if (total_tokens > 0u) {
            *L.float_count.ptr<uint32_t>() = 0u;
            id<MTLCommandBuffer> cb2 = [metal_queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            [enc setComputePipelineState:L.p_emit_chunks];
            [enc setBuffer:ts.src_buf offset:0 atIndex:0];
            [enc setBytes:&n length:sizeof(n) atIndex:1];
            [enc setBuffer:L.chunk_starts.buf offset:0 atIndex:2];
            [enc setBuffer:L.chunk_offsets.buf offset:0 atIndex:3];
            [enc setBytes:&num_chunks length:sizeof(num_chunks) atIndex:4];
            [enc setBuffer:ts.kind_buf.buf offset:0 atIndex:5];
            [enc setBuffer:ts.off_buf.buf offset:0 atIndex:6];
            [enc setBuffer:ts.len_buf.buf offset:0 atIndex:7];
            [enc setBuffer:ts.flags_buf.buf offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(bgrid, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(LEX_BLOCK, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            uint32_t tgrid = (uint32_t)(((uint64_t)total_tokens + 255u) / 256u);
            [enc setComputePipelineState:L.p_classify];
            [enc setBuffer:ts.src_buf offset:0 atIndex:0];
            [enc setBuffer:ts.kind_buf.buf offset:0 atIndex:1];
            [enc setBuffer:ts.off_buf.buf offset:0 atIndex:2];
            [enc setBuffer:ts.len_buf.buf offset:0 atIndex:3];
            [enc setBuffer:ts.val_buf.buf offset:0 atIndex:4];
            [enc setBuffer:ts.flags_buf.buf offset:0 atIndex:5];
            [enc setBytes:&total_tokens length:sizeof(total_tokens) atIndex:6];
            [enc setBuffer:L.float_ids.buf offset:0 atIndex:7];
            [enc setBuffer:L.float_count.buf offset:0 atIndex:8];
            [enc setBytes:&float_cap length:sizeof(float_cap) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(tgrid, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            emit_ms = metal_commit_wait(cb2);

            // Host FP64 post-pass over compact float token id list (unified memory).
            uint32_t nfloat = *L.float_count.ptr<uint32_t>();
            auto parse_float_token = [&](uint32_t tid) {
                uint32_t off = ts.d_off[tid];
                uint32_t len = ts.d_len[tid];
                const char* s = ts.d_src + off;
                bool is_hex = (len >= 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'));
                uint64_t bits = 0;
                uint16_t fl = 0;
                host_parse_float_token(s, len, is_hex, bits, fl);
                ts.d_val[tid] = bits;
                ts.d_flags[tid] = fl;
            };
            if (nfloat <= float_cap) {
                uint32_t* ids = L.float_ids.ptr<uint32_t>();
                for (uint32_t fi = 0; fi < nfloat; fi++) {
                    parse_float_token(ids[fi]);
                }
            } else {
                // Overflow of the compact list: fall back to scanning kinds.
                for (uint32_t tid = 0; tid < total_tokens; tid++) {
                    if (ts.d_kind[tid] == TK_FLOAT) parse_float_token(tid);
                }
            }
        }
        out_tok_ms = emit_ms;
    }
}
