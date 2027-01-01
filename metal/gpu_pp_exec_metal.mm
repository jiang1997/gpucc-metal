#include "gpu_pp_exec_metal.h"
#include "gpu_lexer_metal.h"
#include "cpu_pp_pass1_metal.h"
#include "cpu_pp_pass2_metal.h"
#include "metal_primitives.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

// ============================================================
// Scratch layout helpers
// ============================================================
struct PpRegionCaps {
    uint32_t tok;
    uint32_t cap_tok;
    uint32_t arena;
    uint32_t hide;
    uint32_t frames;
    uint32_t inv;
    uint32_t args;
    uint32_t out;
    uint32_t caps;
    uint32_t path;
};

static const PpRegionCaps PP1_BASE_CAPS = {
    1024u, 512u, 4096u, 512u, 64u, 16u, 128u, 16u, 16u, 4096u
};
static const PpRegionCaps PP2_BASE_CAPS = {
    2048u, 512u, 4096u, 1024u, 64u, 32u, 128u, 16384u, 32u, 16u
};

static PpRegionCaps scale_caps(const PpRegionCaps& b, uint32_t scale) {
    PpRegionCaps r;
    uint64_t s = scale;
    r.tok     = (uint32_t)((uint64_t)b.tok * s);
    r.cap_tok = (uint32_t)((uint64_t)b.cap_tok * s);
    r.arena   = (uint32_t)((uint64_t)b.arena * s);
    uint64_t hide_scaled = (uint64_t)b.hide * s;
    if (hide_scaled > 65534ULL) hide_scaled = 65534ULL;
    r.hide    = (uint32_t)hide_scaled;
    r.frames  = (uint32_t)((uint64_t)b.frames * s);
    r.inv     = (uint32_t)((uint64_t)b.inv * s);
    r.args    = (uint32_t)((uint64_t)b.args * s);
    r.out     = (uint32_t)((uint64_t)b.out * s);
    r.caps    = (uint32_t)((uint64_t)b.caps * s);
    r.path    = (uint32_t)((uint64_t)b.path * s);
    return r;
}

static PpScratchLayout build_layout(const PpRegionCaps& rc, bool with_deps) {
    PpScratchLayout L{};
    uint64_t off = 0;
    auto place = [&](uint64_t bytes, uint32_t& off_out, uint32_t& cap_out, uint32_t cap_val) {
        off = (off + 15ULL) & ~15ULL;
        if (off > 0x7FFFFFFFULL) {
            fprintf(stderr, "[Metal] scratch layout overflow\n");
            exit(1);
        }
        off_out = (uint32_t)off;
        cap_out = cap_val;
        off += bytes;
    };
    place((uint64_t)rc.tok * sizeof(PpTok), L.off_tok, L.cap_tok, rc.tok);
    place((uint64_t)rc.cap_tok * sizeof(PpTok), L.off_cap, L.cap_cap, rc.cap_tok);
    place((uint64_t)rc.arena, L.off_arena, L.cap_arena, rc.arena);
    uint32_t hide_cap = (rc.hide > 65534u) ? 65534u : rc.hide;
    place((uint64_t)hide_cap * sizeof(PpHideNode), L.off_hide, L.cap_hide, hide_cap);
    place((uint64_t)rc.frames * sizeof(PpFrame), L.off_frames, L.cap_frames, rc.frames);
    place((uint64_t)rc.inv * sizeof(PpInv), L.off_inv, L.cap_inv, rc.inv);
    place((uint64_t)rc.args * sizeof(PpArg), L.off_args, L.cap_args, rc.args);
    place((uint64_t)rc.out, L.off_out, L.cap_out, rc.out);
    place((uint64_t)rc.caps * sizeof(uint32_t), L.off_caps, L.cap_caps, rc.caps);
    place((uint64_t)rc.path, L.off_path, L.cap_path, rc.path);
    if (with_deps) {
        off = (off + 15ULL) & ~15ULL;
        if (off > 0x7FFFFFFFULL) {
            fprintf(stderr, "[Metal] scratch layout overflow\n");
            exit(1);
        }
        L.off_dep_tab = (uint32_t)off;
        off += (uint64_t)PP2_DEP_HASH_SLOTS * sizeof(PpDepRec);
        off = (off + 15ULL) & ~15ULL;
        if (off > 0x7FFFFFFFULL) {
            fprintf(stderr, "[Metal] scratch layout overflow\n");
            exit(1);
        }
        L.off_dep_idx = (uint32_t)off;
        off += (uint64_t)PP2_MAX_DEPS_PER_CHUNK * sizeof(uint16_t);
    } else {
        L.off_dep_tab = 0u;
        L.off_dep_idx = 0u;
    }
    off = (off + 15ULL) & ~15ULL;
    if (off > 0x7FFFFFFFULL) {
        fprintf(stderr, "[Metal] scratch stride overflow\n");
        exit(1);
    }
    L.stride = (uint32_t)off;
    return L;
}

// Cache key for Pass 2 same-wave chunk deduplication across TUs.
struct P2ChunkKey {
    uint32_t file_id;
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    bool operator==(const P2ChunkKey& o) const {
        return file_id == o.file_id && src_off == o.src_off &&
               src_len == o.src_len && line_start == o.line_start;
    }
};
struct P2ChunkKeyHash {
    size_t operator()(const P2ChunkKey& k) const noexcept {
        uint64_t x = ((uint64_t)k.file_id << 32) | (uint64_t)k.src_off;
        uint64_t y = ((uint64_t)k.src_len << 32) | (uint64_t)k.line_start;
        x ^= y + 0x9E3779B97F4A7C15ULL + (x << 6) + (x >> 2);
        x ^= x >> 33;
        x *= 0xFF51AFD7ED558CCDULL;
        x ^= x >> 33;
        return (size_t)x;
    }
};

static size_t checked_mul_sz(size_t a, size_t b, const char* what) {
    if (a != 0u && b > SIZE_MAX / a) {
        fprintf(stderr, "[Metal] %s size overflow\n", what);
        exit(1);
    }
    return a * b;
}

static uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
    return (a == 0u) ? 0u : (uint32_t)(((uint64_t)a + b - 1u) / b);
}

static uint32_t next_pow2_clamped(uint32_t v, uint32_t lo, uint32_t hi) {
    if (v <= lo) return lo;
    if (v >= hi) return hi;
    v--;
    v |= v >> 1; v |= v >> 2; v |= v >> 4; v |= v >> 8; v |= v >> 16;
    v++;
    if (v > hi) v = hi;
    return v;
}

// ============================================================
// Pipeline + scratch cache
// ============================================================
struct GpuPpExecCacheMetal {
    bool initialized = false;
    bool p1_initialized = false;
    bool p2_initialized = false;
    id<MTLComputePipelineState> p_p1_skeleton = nil;
    id<MTLComputePipelineState> p_p1_compact = nil;
    id<MTLComputePipelineState> p_p2_expand = nil;
    id<MTLComputePipelineState> p_p2_gather = nil;
    id<MTLComputePipelineState> p_p2_update_tus = nil;
    id<MTLComputePipelineState> p_p2_validate = nil;

    MetalBuffer tu_vers, tu_htab, tu_bloom, tu_state;
    MetalBuffer raw_chunks, visited, tu_nchunks, tu_chunk_off, chunks;
    MetalBuffer p1_scratch;
    MetalBuffer out_len, out_off, stage_off, stage, ctrl, p2_scratch, stitched_slab;
    MetalBuffer work_ids;
    MetalBuffer cid_to_rep_slot, rep_meta, dep_pool, followers;

    // Adaptive hints learned from overflow retries (shared across calls).
    uint32_t hint_max_vers = 1024u;
    uint32_t hint_max_chunks = 1024u;
    uint32_t hint_p1_scale = 1u;
    uint32_t hint_p2_scale = 1u;
    uint64_t stage_hint = 0u;

    // Lazy GPU Pass 1 pipeline init: default CPU UMA mode never compiles or
    // loads gpu_pp_pass1.metal on the GPU.
    void init_p1_gpu() {
        if (p1_initialized) return;
        id<MTLDevice> dev = metal_device();
        id<MTLLibrary> lib1 = metal_load_library(dev, "gpu_pp_pass1.metal");
        p_p1_skeleton = metal_make_pipeline(dev, lib1, "k_pp_pass1_skeleton");
        p_p1_compact  = metal_make_pipeline(dev, lib1, "k_pp_compact_chunks");
        [lib1 release];
        p1_initialized = true;
    }

    // Lazy GPU Pass 2 pipeline init: default CPU UMA mode never compiles or
    // loads gpu_pp_pass2.metal on the GPU.
    void init_p2_gpu() {
        if (p2_initialized) return;
        id<MTLDevice> dev = metal_device();
        id<MTLLibrary> lib2 = metal_load_library(dev, "gpu_pp_pass2.metal");
        p_p2_expand     = metal_make_pipeline(dev, lib2, "k_pp_expand_chunks");
        p_p2_gather     = metal_make_pipeline(dev, lib2, "k_pp_gather_chunks");
        p_p2_update_tus = metal_make_pipeline(dev, lib2, "k_pp_update_tus");
        p_p2_validate   = metal_make_pipeline(dev, lib2, "k_pp_validate_followers");
        [lib2 release];
        p2_initialized = true;
    }

    void init() {
        if (initialized) return;
        initialized = true;
    }
};

static GpuPpExecCacheMetal* g_pp_exec_cache = nullptr;
static std::once_flag g_pp_exec_cache_once;

static GpuPpExecCacheMetal& pp_exec_cache() {
    std::call_once(g_pp_exec_cache_once, [] {
        g_pp_exec_cache = new GpuPpExecCacheMetal();
        g_pp_exec_cache->init();
    });
    return *g_pp_exec_cache;
}

// ============================================================
// Main GPU preprocessor driver: Pass 1 + Pass 2
// ============================================================
static void run_gpu_preprocessor_impl(
    const MetalVfs& vfs,
    const MetalPpPass0& pass0,
    id<MTLBuffer> d_tus,
    uint32_t num_tus,
    MetalTokenStreamSoA& ts,
    double& out_p1_ms,
    double& out_p2_ms,
    double& out_wall_ms,
    MetalPpExecStats* out_stats)
{
    out_p1_ms = 0.0;
    out_p2_ms = 0.0;
    out_wall_ms = 0.0;
    if (out_stats) {
        out_stats->total_chunks = 0u;
        out_stats->total_pp_bytes = 0u;
        out_stats->p2_workers = 0u;
        out_stats->peak_p2_scratch_bytes = 0u;
        out_stats->p2_reps = 0u;
        out_stats->p2_followers = 0u;
        out_stats->p2_cache_hits = 0u;
    }

    std::lock_guard<std::mutex> lk(metal_global_mutex());
    @autoreleasepool {
        auto t_wall0 = std::chrono::high_resolution_clock::now();
        GpuPpExecCacheMetal& C = pp_exec_cache();
        MetalPrimitives& mp = metal_prim();
        id<MTLDevice> dev = metal_device();
        MetalVfsParams vp = vfs.params();
        const bool use_gpu_p1 = (getenv("GPUCC_GPU_P1") != nullptr);
        const bool use_gpu_p2 = (getenv("GPUCC_GPU_P2") != nullptr);
        if (use_gpu_p1) C.init_p1_gpu();
        if (use_gpu_p2) C.init_p2_gpu();

        if (num_tus == 0u) {
            ts.src_size = 0u;
            auto t_wall1 = std::chrono::high_resolution_clock::now();
            out_wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
            return;
        }

        uint32_t max_vers = std::min<uint32_t>(C.hint_max_vers, 65534u);
        uint32_t max_chunks = std::min<uint32_t>(C.hint_max_chunks, 1u << 20u);
        uint32_t p1_scale = C.hint_p1_scale;
        uint32_t visited_words = (vfs.num_files + 31u) / 32u;
        if (visited_words == 0u) visited_words = 1u;

        // Pre-seed Pass 1 capacities from Pass 0 counts so large (Linux) batches
        // avoid repeated doubling retries starting from 1024.
        {
            uint32_t est_vers = next_pow2_clamped(
                std::max<uint32_t>(1024u, pass0.num_vmd_defs / 2u), 1024u, 32768u);
            uint32_t est_chunks = next_pow2_clamped(
                std::max<uint32_t>(1024u, pass0.num_dirs / 4u), 1024u, 32768u);
            max_vers = std::max(max_vers, est_vers);
            max_chunks = std::max(max_chunks, est_chunks);
            if (max_vers > 65534u) max_vers = 65534u;
            if (max_chunks > (1u << 20)) max_chunks = 1u << 20;
        }

        // ---------------- Pass 1: skeleton + compaction ----------------
        double p1_gpu = 0.0;
        uint32_t total_chunks = 0u;
        int p1_attempts = 0;

        for (int attempt = 0; attempt < 24; attempt++) {
            p1_attempts = attempt + 1;
            PpScratchLayout L1 = build_layout(scale_caps(PP1_BASE_CAPS, p1_scale), false);
            if (use_gpu_p1) {
                size_t scratch_bytes = checked_mul_sz((size_t)num_tus, (size_t)L1.stride, "pass1 scratch");
                C.p1_scratch.ensure(dev, scratch_bytes);
            }
            C.tu_vers.ensure(dev, checked_mul_sz(checked_mul_sz((size_t)num_tus, (size_t)max_vers, "p1 vers"), sizeof(PpMacroVer), "p1 vers bytes"));
            C.tu_htab.ensure(dev, checked_mul_sz((size_t)num_tus * (size_t)PP1_HTAB_CAP, sizeof(uint16_t), "p1 htab"));
            C.tu_bloom.ensure(dev, checked_mul_sz((size_t)num_tus * (size_t)PP1_BLOOM_WORDS, sizeof(uint32_t), "p1 bloom"));
            C.tu_state.ensure(dev, checked_mul_sz((size_t)num_tus, sizeof(TuPpState), "p1 state"));
            C.raw_chunks.ensure(dev, checked_mul_sz(checked_mul_sz((size_t)num_tus, (size_t)max_chunks, "p1 chunks"), sizeof(PpChunk), "p1 chunks bytes"));
            C.visited.ensure(dev, checked_mul_sz((size_t)num_tus * (size_t)visited_words, sizeof(uint32_t), "p1 visited"));
            C.tu_nchunks.ensure(dev, ((size_t)num_tus + 1u) * sizeof(uint32_t));
            C.tu_chunk_off.ensure(dev, ((size_t)num_tus + 1u) * sizeof(uint32_t));

            PpPassParams pp{};
            pp.num_tus = num_tus;
            pp.max_vers_per_tu = max_vers;
            pp.max_chunks_per_tu = max_chunks;
            pp.visited_words = visited_words;
            pp.num_chunks = 0u;
            pp.num_predef_defs = pass0.num_predef_defs;
            pp.stage_cap = 0u;

            if (use_gpu_p1) {
                id<MTLCommandBuffer> cb1 = [metal_queue() commandBuffer];
                {
                    id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                    [enc setComputePipelineState:C.p_p1_skeleton];
                    [enc setBuffer:vfs.slab.buf offset:0 atIndex:0];
                    [enc setBytes:&vp length:sizeof(vp) atIndex:1];
                    [enc setBuffer:pass0.dirs.buf offset:0 atIndex:2];
                    [enc setBuffer:pass0.file_idx.buf offset:0 atIndex:3];
                    [enc setBuffer:pass0.vmd_defs.buf offset:0 atIndex:4];
                    [enc setBuffer:pass0.vmd_params.buf offset:0 atIndex:5];
                    [enc setBuffer:pass0.vmd_text.buf offset:0 atIndex:6];
                    [enc setBuffer:pass0.predef_defs.buf offset:0 atIndex:7];
                    [enc setBuffer:pass0.vnl_pre.buf offset:0 atIndex:8];
                    [enc setBuffer:pass0.file_base_nl.buf offset:0 atIndex:9];
                    [enc setBuffer:C.tu_vers.buf offset:0 atIndex:10];
                    [enc setBuffer:C.tu_htab.buf offset:0 atIndex:11];
                    [enc setBuffer:C.tu_bloom.buf offset:0 atIndex:12];
                    [enc setBuffer:C.tu_state.buf offset:0 atIndex:13];
                    [enc setBuffer:C.raw_chunks.buf offset:0 atIndex:14];
                    [enc setBuffer:C.visited.buf offset:0 atIndex:15];
                    [enc setBuffer:C.p1_scratch.buf offset:0 atIndex:16];
                    [enc setBytes:&L1 length:sizeof(L1) atIndex:17];
                    [enc setBuffer:d_tus offset:0 atIndex:18];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:19];
                    [enc setBuffer:C.tu_nchunks.buf offset:0 atIndex:20];
                    // One TU per threadgroup on small batches spreads every TU across
                    // all Apple M4 GPU cores with zero inter-TU SIMD divergence.
                    uint32_t tpg = (num_tus <= 256u) ? 1u : 32u;
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(num_tus, tpg), 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                    [enc endEncoding];
                }
                p1_gpu += metal_commit_wait(cb1);
            } else {
                // Default CPU UMA path: run the exact same Pass 1 skeleton source
                // compiled as native ARM64 C++17 across host threads.
                auto t_cpu0 = std::chrono::high_resolution_clock::now();
                cpu_run_pp_pass1_skeleton_metal(
                    (const uint8_t*)[vfs.slab.buf contents], vp,
                    pass0.dirs.ptr<VfsDirEntry>(), pass0.file_idx.ptr<VfsFileIndex>(),
                    pass0.vmd_defs.ptr<VfsMacroDef>(), pass0.vmd_params.ptr<VfsMacroParam>(),
                    pass0.vmd_text.ptr<uint8_t>(),
                    pass0.predef_defs.ptr<uint32_t>(), pass0.vnl_pre.ptr<uint32_t>(),
                    pass0.file_base_nl.ptr<uint32_t>(),
                    C.tu_vers.ptr<PpMacroVer>(), C.tu_htab.ptr<uint16_t>(),
                    C.tu_bloom.ptr<uint32_t>(), C.tu_state.ptr<TuPpState>(),
                    C.raw_chunks.ptr<PpChunk>(), C.visited.ptr<uint32_t>(),
                    L1, (const TuDesc*)[d_tus contents], pp,
                    C.tu_nchunks.ptr<uint32_t>());
                auto t_cpu1 = std::chrono::high_resolution_clock::now();
                p1_gpu += std::chrono::duration<double, std::milli>(t_cpu1 - t_cpu0).count();
            }

            // Inspect overflow flags across all TUs.
            const TuPpState* states = C.tu_state.ptr<TuPpState>();
            uint32_t all_ovf = 0u;
            for (uint32_t t = 0u; t < num_tus; t++) all_ovf |= states[t].overflow_flags;
            if (all_ovf == 0u) {
                uint64_t sum = 0u;
                const uint32_t* nch = C.tu_nchunks.ptr<uint32_t>();
                for (uint32_t t = 0u; t < num_tus; t++) sum += nch[t];
                if (sum > (uint64_t)UINT32_MAX) {
                    fprintf(stderr, "[Metal] pp: total chunk count overflow\n");
                    exit(1);
                }
                total_chunks = (uint32_t)sum;
                break;
            }
            bool progressed = false;
            if (all_ovf & PP_OVF_VERS) {
                if (max_vers >= 65534u) { fprintf(stderr, "[Metal] pp: max_vers cap exhausted\n"); exit(1); }
                max_vers = std::min<uint32_t>(65534u, max_vers * 2u);
                C.hint_max_vers = std::max(C.hint_max_vers, max_vers);
                progressed = true;
            }
            if (all_ovf & PP_OVF_CHUNKS) {
                if (max_chunks >= (1u << 22)) { fprintf(stderr, "[Metal] pp: max_chunks cap exhausted\n"); exit(1); }
                max_chunks *= 2u;
                C.hint_max_chunks = std::max(C.hint_max_chunks, max_chunks);
                progressed = true;
            }
            if (all_ovf & PP_OVF_P1_SCRATCH) {
                if (p1_scale >= 64u) { fprintf(stderr, "[Metal] pp: pass1 scratch cap exhausted\n"); exit(1); }
                p1_scale *= 2u;
                C.hint_p1_scale = std::max(C.hint_p1_scale, p1_scale);
                progressed = true;
            }
            if (all_ovf & PP_OVF_INC_DEPTH) {
                fprintf(stderr, "[Metal] pp: include depth > %u\n", (uint32_t)PP1_MAX_INC_DEPTH);
                exit(1);
            }
            if (all_ovf & ~(PP_OVF_VERS | PP_OVF_CHUNKS | PP_OVF_P1_SCRATCH | PP_OVF_INC_DEPTH)) {
                fprintf(stderr, "[Metal] pp: unknown pass1 overflow flags 0x%x\n", all_ovf);
                exit(1);
            }
            if (!progressed) {
                fprintf(stderr, "[Metal] pp: pass1 overflow without progress\n");
                exit(1);
            }
            if (attempt == 23) {
                fprintf(stderr, "[Metal] pp: pass1 retries exhausted\n");
                exit(1);
            }
        }
        if (getenv("GPUCC_PP_TRACE")) {
            if (use_gpu_p1) {
                fprintf(stderr, "  [p1] mode=GPU attempts=%d max_vers=%u max_chunks=%u p1_scale=%u\n",
                        p1_attempts, max_vers, max_chunks, p1_scale);
            } else {
                fprintf(stderr, "  [p1] mode=CPU(%u) attempts=%d max_vers=%u max_chunks=%u p1_scale=%u\n",
                        cpu_pp_pass1_thread_count(num_tus),
                        p1_attempts, max_vers, max_chunks, p1_scale);
            }
        }

        // Scan per-TU chunk counts and compact raw chunks into contiguous d_chunks.
        C.tu_nchunks.ptr<uint32_t>()[num_tus] = 0u;
        C.chunks.ensure(dev, checked_mul_sz((size_t)total_chunks, sizeof(PpChunk), "flat chunks"));

        if (use_gpu_p1) {
            id<MTLCommandBuffer> cb2 = [metal_queue() commandBuffer];
            mp.enc_exclusive_sum_u32(cb2, C.tu_nchunks.buf, C.tu_chunk_off.buf, num_tus + 1u);
            if (total_chunks > 0u) {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setComputePipelineState:C.p_p1_compact];
                [enc setBuffer:C.raw_chunks.buf offset:0 atIndex:0];
                [enc setBuffer:C.tu_chunk_off.buf offset:0 atIndex:1];
                [enc setBuffer:C.chunks.buf offset:0 atIndex:2];
                [enc setBytes:&max_chunks length:sizeof(max_chunks) atIndex:3];
                [enc setBytes:&num_tus length:sizeof(num_tus) atIndex:4];
                [enc setBytes:&total_chunks length:sizeof(total_chunks) atIndex:5];
                uint32_t tpg = 64u;
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(total_chunks, tpg), 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                [enc endEncoding];
            }
            p1_gpu += metal_commit_wait(cb2);
        } else {
            // CPU UMA path: exclusive prefix sum + raw->chunks compaction directly
            // on shared-memory buffers (zero GPU dispatch).
            auto t_comp0 = std::chrono::high_resolution_clock::now();
            uint32_t* off_host = C.tu_chunk_off.ptr<uint32_t>();
            const uint32_t* nch_host = C.tu_nchunks.ptr<uint32_t>();
            uint32_t acc = 0u;
            for (uint32_t t = 0u; t < num_tus; t++) {
                off_host[t] = acc;
                acc += nch_host[t];
            }
            off_host[num_tus] = acc;
            if (acc != total_chunks) {
                fprintf(stderr, "[Metal] pp: cpu chunk offset scan mismatch (%u vs %u)\n",
                        acc, total_chunks);
                exit(1);
            }
            if (total_chunks > 0u) {
                const PpChunk* raw = C.raw_chunks.ptr<PpChunk>();
                PpChunk* dst = C.chunks.ptr<PpChunk>();
                auto copy_tu = [&](uint32_t t) {
                    uint32_t n = nch_host[t];
                    if (n == 0u) return;
                    memcpy(dst + off_host[t],
                           raw + (size_t)t * (size_t)max_chunks,
                           (size_t)n * sizeof(PpChunk));
                };
                if (total_chunks > 16384u) {
                    uint32_t nt = cpu_pp_pass1_thread_count(num_tus);
                    if (nt <= 1u) {
                        for (uint32_t t = 0u; t < num_tus; t++) copy_tu(t);
                    } else {
                        std::atomic<uint32_t> next_t{0u};
                        auto compact_worker = [&]() {
                            for (;;) {
                                uint32_t t = next_t.fetch_add(1u, std::memory_order_relaxed);
                                if (t >= num_tus) break;
                                copy_tu(t);
                            }
                        };
                        std::vector<std::thread> threads;
                        threads.reserve(nt);
                        for (uint32_t i = 0u; i < nt; i++) threads.emplace_back(compact_worker);
                        for (auto& th : threads) th.join();
                    }
                } else {
                    for (uint32_t t = 0u; t < num_tus; t++) copy_tu(t);
                }
            }
            auto t_comp1 = std::chrono::high_resolution_clock::now();
            p1_gpu += std::chrono::duration<double, std::milli>(t_comp1 - t_comp0).count();
        }
        out_p1_ms = p1_gpu;

        // Verify exclusive scan total matches host sum.
        {
            uint32_t scan_total = C.tu_chunk_off.ptr<uint32_t>()[num_tus];
            if (scan_total != total_chunks) {
                fprintf(stderr, "[Metal] pp: chunk offset scan mismatch (%u vs %u)\n", scan_total, total_chunks);
                exit(1);
            }
        }

        // Stitch consecutive same-TU chunks when a function-like macro invocation
        // spans #if/#ifdef/#endif directives (e.g. Linux struct_group() in skbuff.h).
        id<MTLBuffer> pass2_slab = vfs.slab.buf;
        if (total_chunks > 1u) {
            PpChunk* ch = C.chunks.ptr<PpChunk>();
            const uint8_t* slab_bytes = (const uint8_t*)[vfs.slab.buf contents];
            auto scan_paren_delta = [&](uint32_t off, uint32_t len, int& depth) {
                uint32_t p = off, end = off + len;
                while (p < end) {
                    uint8_t b = slab_bytes[p];
                    if (b == '/' && p + 1u < end && slab_bytes[p + 1u] == '*') {
                        p += 2u;
                        while (p + 1u < end && !(slab_bytes[p] == '*' && slab_bytes[p + 1u] == '/')) p++;
                        if (p + 1u < end) p += 2u;
                        continue;
                    }
                    if (b == '/' && p + 1u < end && slab_bytes[p + 1u] == '/') {
                        p += 2u;
                        while (p < end && slab_bytes[p] != '\n') p++;
                        continue;
                    }
                    if (b == '"' || b == '\'') {
                        uint8_t q = b;
                        p++;
                        while (p < end && slab_bytes[p] != q) {
                            if (slab_bytes[p] == '\\' && p + 1u < end) p += 2u;
                            else p++;
                        }
                        if (p < end) p++;
                        continue;
                    }
                    if (b == '(') depth++;
                    else if (b == ')' && depth > 0) depth--;
                    p++;
                }
            };

            std::vector<uint8_t> stitched_extra;
            uint32_t base_slab_len = (uint32_t)[vfs.slab.buf length];
            uint32_t ci = 0u;
            while (ci < total_chunks) {
                if ((ch[ci].flags & (CHK_TU_END | CHK_PRAGMA_RAW)) != 0u || ch[ci].src_len == 0u) {
                    ci++;
                    continue;
                }
                int depth = 0;
                scan_paren_delta(ch[ci].src_off, ch[ci].src_len, depth);
                if (depth <= 0) {
                    ci++;
                    continue;
                }
                uint32_t tu_id = ch[ci].tu_id;
                uint32_t cj = ci + 1u;
                while (cj < total_chunks && depth > 0 && ch[cj].tu_id == tu_id &&
                       (ch[cj].flags & (CHK_TU_END | CHK_PRAGMA_RAW)) == 0u) {
                    if (ch[cj].src_len > 0u) {
                        scan_paren_delta(ch[cj].src_off, ch[cj].src_len, depth);
                    }
                    cj++;
                }
                if (cj > ci + 1u) {
                    uint64_t new_off64 = (uint64_t)base_slab_len + (uint64_t)stitched_extra.size();
                    if (new_off64 < 0x7FFFF000ULL) {
                        uint32_t new_off = (uint32_t)new_off64;
                        size_t start_sz = stitched_extra.size();
                        for (uint32_t k = ci; k < cj; k++) {
                            if (ch[k].src_len > 0u) {
                                const uint8_t* sp = slab_bytes + ch[k].src_off;
                                stitched_extra.insert(stitched_extra.end(), sp, sp + ch[k].src_len);
                                if (sp[ch[k].src_len - 1u] != '\n') stitched_extra.push_back('\n');
                            }
                            if (k > ci) {
                                ch[k].src_len = 0u;
                                ch[k].flags &= ~CHK_RAW_COPY_SAFE;
                            }
                        }
                        ch[ci].src_off = new_off;
                        ch[ci].src_len = (uint32_t)(stitched_extra.size() - start_sz);
                        ch[ci].flags &= ~CHK_RAW_COPY_SAFE;
                        ch[ci].flags |= CHK_STITCHED;
                    }
                }
                ci = cj;
            }
            if (!stitched_extra.empty()) {
                if (getenv("GPUCC_PP_TRACE")) {
                    uint32_t max_ch = 0u, n_nonzero = 0u;
                    for (uint32_t k = 0u; k < total_chunks; k++) {
                        if (ch[k].src_len > 0u) n_nonzero++;
                        if (ch[k].src_len > max_ch) max_ch = ch[k].src_len;
                    }
                    fprintf(stderr, "  [pp stitch] extra=%zu bytes, nonzero_chunks=%u/%u, max_chunk_len=%u\n",
                            stitched_extra.size(), n_nonzero, total_chunks, max_ch);
                }
                size_t tot_sz = (size_t)base_slab_len + stitched_extra.size();
                C.stitched_slab.ensure(dev, tot_sz);
                uint8_t* dst = C.stitched_slab.ptr<uint8_t>();
                memcpy(dst, slab_bytes, base_slab_len);
                memcpy(dst + base_slab_len, stitched_extra.data(), stitched_extra.size());
                pass2_slab = C.stitched_slab.buf;
            }
        }

        // ---------------- Pass 2: parallel expansion + gather ----------------
        double p2_gpu = 0.0;
        uint64_t est_stage = (uint64_t)vfs.data_size * 4ULL +
                             (uint64_t)total_chunks * 128ULL + 65536ULL;
        if (est_stage > 0x7FFFFFF0ULL) est_stage = 0x7FFFFFF0ULL;
        uint64_t stage_cap = std::max<uint64_t>(est_stage, C.stage_hint);
        if (stage_cap < 65536ULL) stage_cap = 65536ULL;
        if (stage_cap > 0x7FFFF000ULL) stage_cap = 0x7FFFF000ULL;

        uint32_t total_pp_bytes = 0u;
        uint32_t max_p2_workers = 0u;
        uint64_t peak_p2_scratch = 0u;
        uint32_t stat_reps = 0u;
        uint32_t stat_followers = 0u;
        uint32_t stat_hits = 0u;

        C.out_len.ensure(dev, ((size_t)total_chunks + 1u) * sizeof(uint32_t));
        C.out_off.ensure(dev, ((size_t)total_chunks + 1u) * sizeof(uint32_t));
        C.stage_off.ensure(dev, (size_t)total_chunks * sizeof(uint32_t));
        C.out_len.ptr<uint32_t>()[total_chunks] = 0u;
        uint32_t* out_len_host = C.out_len.ptr<uint32_t>();
        uint32_t* stage_off_host = C.stage_off.ptr<uint32_t>();

        if (total_chunks > 0u) {
            const PpChunk* chp = C.chunks.ptr<PpChunk>();
            C.ctrl.ensure(dev, sizeof(PpExecControl));

            // Build heavy-first work lists (descending log2(src_len) buckets).
            // Zero-length normal chunks need no GPU work at all.
            bool use_cache = (num_tus > 1u) && (total_chunks > 1u) &&
                             (getenv("GPUCC_NO_P2_CACHE") == nullptr);
            std::vector<uint32_t> normal_ids, large_ids;
            std::vector<PpFollowerDesc> followers;
            uint32_t num_reps = 0u;
            uint32_t dep_pool_cap = 0u;
            {
                std::vector<uint32_t> buckets[16];
                std::unordered_map<P2ChunkKey, uint32_t, P2ChunkKeyHash> key_map;
                std::vector<uint32_t> rep_slot_host;
                if (use_cache) {
                    key_map.reserve(std::max<size_t>((size_t)total_chunks / 4u, 16384u));
                    rep_slot_host.assign(total_chunks, PP2_REP_NONE);
                }
                auto add_bucket = [&](uint32_t cid) {
                    uint32_t len = chp[cid].src_len;
                    uint32_t b = 0u;
                    if (len > 0u) {
                        b = 31u - (uint32_t)__builtin_clz(len);
                        if (b > 15u) b = 15u;
                    }
                    buckets[b].push_back(cid);
                };
                for (uint32_t cid = 0u; cid < total_chunks; cid++) {
                    const PpChunk& ch = chp[cid];
                    if ((ch.flags & (CHK_TU_END | CHK_PRAGMA_RAW)) == 0u &&
                        ch.src_len == 0u) {
                        out_len_host[cid] = 0u;
                        stage_off_host[cid] = 0u;
                        continue;
                    }
                    if (use_cache && ch.file_id >= 0 && ch.src_len > 0u &&
                        (ch.flags & (CHK_TU_END | CHK_PRAGMA_RAW | CHK_STITCHED)) == 0u) {
                        P2ChunkKey key{(uint32_t)ch.file_id, ch.src_off, ch.src_len, ch.line_start};
                        auto it = key_map.find(key);
                        if (it == key_map.end()) {
                            key_map.emplace(key, cid);
                            add_bucket(cid);
                        } else {
                            uint32_t first = it->second;
                            uint32_t rs = rep_slot_host[first];
                            if (rs == PP2_REP_NONE) {
                                rs = num_reps++;
                                rep_slot_host[first] = rs;
                            }
                            PpFollowerDesc fd;
                            fd.fcid = cid;
                            fd.rcid = first;
                            fd.rep_slot = rs;
                            fd._pad = 0u;
                            followers.push_back(fd);
                        }
                    } else {
                        add_bucket(cid);
                    }
                }
                for (int b = 15; b >= 0; b--) {
                    for (uint32_t cid : buckets[b]) {
                        if (chp[cid].src_len > 12288u) large_ids.push_back(cid);
                        else normal_ids.push_back(cid);
                    }
                }
                if (use_cache && num_reps > 0u) {
                    C.cid_to_rep_slot.ensure(dev, (size_t)total_chunks * sizeof(uint32_t));
                    memcpy(C.cid_to_rep_slot.raw(), rep_slot_host.data(),
                           (size_t)total_chunks * sizeof(uint32_t));
                    C.rep_meta.ensure(dev, (size_t)num_reps * sizeof(PpRepMeta));
                    C.followers.ensure(dev,
                        (size_t)followers.size() * sizeof(PpFollowerDesc));
                    memcpy(C.followers.raw(), followers.data(),
                           (size_t)followers.size() * sizeof(PpFollowerDesc));
                    uint64_t want = std::max<uint64_t>(65536ULL, (uint64_t)num_reps * 96ULL);
                    dep_pool_cap = (uint32_t)std::min<uint64_t>(want, 4ULL * 1024ULL * 1024ULL);
                    C.dep_pool.ensure(dev, (size_t)dep_pool_cap * sizeof(PpDepRec));
                }
            }
            bool cache_active = use_cache && num_reps > 0u && !followers.empty();
            id<MTLBuffer> cache_rep_slot_buf = cache_active ? C.cid_to_rep_slot.buf : C.out_len.buf;
            id<MTLBuffer> cache_rep_meta_buf = cache_active ? C.rep_meta.buf : C.out_len.buf;
            id<MTLBuffer> cache_dep_pool_buf = cache_active ? C.dep_pool.buf : C.out_len.buf;
            id<MTLBuffer> cache_followers_buf = cache_active ? C.followers.buf : C.out_len.buf;
            stat_reps = num_reps;
            stat_followers = (uint32_t)followers.size();
            stat_hits = 0u;

            bool p2_done = normal_ids.empty() && large_ids.empty();
            int outer_attempt = 0;
            for (; outer_attempt < 24 && !p2_done; outer_attempt++) {
                C.stage.ensure(dev, (size_t)stage_cap + 16u);
                bool stage_initialized = false;
                bool need_stage_grow = false;

                auto fill_pp = [&](PpPassParams& pp) {
                    pp = PpPassParams{};
                    pp.num_tus = num_tus;
                    pp.max_vers_per_tu = max_vers;
                    pp.max_chunks_per_tu = max_chunks;
                    pp.visited_words = visited_words;
                    pp.num_chunks = total_chunks;
                    pp.num_predef_defs = pass0.num_predef_defs;
                    pp.stage_cap = (uint32_t)stage_cap;
                    pp.dep_pool_cap = dep_pool_cap;
                    pp.num_followers = (uint32_t)followers.size();
                };

                auto run_expand_pass = [&](const std::vector<uint32_t>& ids,
                                           uint32_t scale,
                                           uint32_t workers_cap,
                                           uint32_t tpg,
                                           bool reset_stage_bump) -> PpExecControl {
                    PpExecControl ctl{};
                    if (ids.empty()) return ctl;
                    uint32_t work_count = (uint32_t)ids.size();
                    uint32_t p2_workers = std::min<uint32_t>(work_count, workers_cap);
                    if (!use_gpu_p2) {
                        p2_workers = std::min<uint32_t>(work_count, cpu_pp_pass2_thread_count(work_count));
                    }
                    if (p2_workers == 0u) return ctl;
                    PpScratchLayout L2 = build_layout(scale_caps(PP2_BASE_CAPS, scale), cache_active);
                    size_t scratch2 = checked_mul_sz((size_t)p2_workers, (size_t)L2.stride, "pass2 scratch");
                    if ((uint64_t)scratch2 > peak_p2_scratch) peak_p2_scratch = (uint64_t)scratch2;
                    if (p2_workers > max_p2_workers) max_p2_workers = p2_workers;

                    // Preserve stage_bump/dep_bump across scratch-retry passes so retry
                    // chunks append without clobbering already-staged chunks.
                    PpExecControl* cp = C.ctrl.ptr<PpExecControl>();
                    if (reset_stage_bump) {
                        cp->stage_bump = 0u;
                        cp->dep_bump = 0u;
                    }
                    cp->overflow_flags = 0u;
                    cp->next_chunk = 0u;

                    PpPassParams pp;
                    fill_pp(pp);
                    pp.work_count = work_count;
                    pp.p2_workers = p2_workers;

                    if (use_gpu_p2) {
                        C.p2_scratch.ensure(dev, scratch2);
                        C.work_ids.ensure(dev, (size_t)total_chunks * sizeof(uint32_t));
                        memcpy(C.work_ids.raw(), ids.data(), (size_t)work_count * sizeof(uint32_t));

                        id<MTLCommandBuffer> cbx = [metal_queue() commandBuffer];
                        {
                            id<MTLComputeCommandEncoder> enc = [cbx computeCommandEncoder];
                            [enc setComputePipelineState:C.p_p2_expand];
                            [enc setBuffer:pass2_slab offset:0 atIndex:0];
                            [enc setBytes:&vp length:sizeof(vp) atIndex:1];
                            [enc setBuffer:pass0.vmd_defs.buf offset:0 atIndex:2];
                            [enc setBuffer:pass0.vmd_params.buf offset:0 atIndex:3];
                            [enc setBuffer:pass0.vmd_text.buf offset:0 atIndex:4];
                            [enc setBuffer:C.tu_vers.buf offset:0 atIndex:5];
                            [enc setBuffer:C.tu_htab.buf offset:0 atIndex:6];
                            [enc setBuffer:C.tu_bloom.buf offset:0 atIndex:7];
                            [enc setBuffer:C.chunks.buf offset:0 atIndex:8];
                            [enc setBuffer:C.p2_scratch.buf offset:0 atIndex:9];
                            [enc setBytes:&L2 length:sizeof(L2) atIndex:10];
                            [enc setBuffer:C.stage.buf offset:0 atIndex:11];
                            [enc setBuffer:C.out_len.buf offset:0 atIndex:12];
                            [enc setBuffer:C.stage_off.buf offset:0 atIndex:13];
                            [enc setBuffer:C.ctrl.buf offset:0 atIndex:14];
                            [enc setBytes:&pp length:sizeof(pp) atIndex:15];
                            [enc setBuffer:C.work_ids.buf offset:0 atIndex:16];
                            [enc setBuffer:cache_rep_slot_buf offset:0 atIndex:17];
                            [enc setBuffer:cache_rep_meta_buf offset:0 atIndex:18];
                            [enc setBuffer:cache_dep_pool_buf offset:0 atIndex:19];
                            [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(p2_workers, tpg), 1, 1)
                                  threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                            [enc endEncoding];
                        }
                        double att_ms = metal_commit_wait(cbx);
                        p2_gpu += att_ms;
                        ctl = *C.ctrl.ptr<PpExecControl>();
                        if (getenv("GPUCC_PP_TRACE")) {
                            fprintf(stderr, "  [p2 pass] mode=GPU outer=%d scale=%u stage_cap=%llu workers=%u work=%u tpg=%u gpu=%.1fms ovf=0x%x bump=%u dep=%u\n",
                                    outer_attempt, scale, (unsigned long long)stage_cap, p2_workers,
                                    work_count, tpg, att_ms, ctl.overflow_flags, ctl.stage_bump, ctl.dep_bump);
                        }
                        return ctl;
                    }

                    // Default CPU UMA path: exact same shared per-item helper
                    // compiled as native ARM64 C++17 over shared memory.
                    auto t_cpu0 = std::chrono::high_resolution_clock::now();
                    cpu_run_pp_pass2_expand_metal(
                        (const uint8_t*)[pass2_slab contents], vp,
                        pass0.vmd_defs.ptr<VfsMacroDef>(), pass0.vmd_params.ptr<VfsMacroParam>(),
                        pass0.vmd_text.ptr<uint8_t>(),
                        C.tu_vers.ptr<PpMacroVer>(), C.tu_htab.ptr<uint16_t>(),
                        C.tu_bloom.ptr<uint32_t>(), C.chunks.ptr<PpChunk>(), L2,
                        C.stage.ptr<uint8_t>(), out_len_host, stage_off_host,
                        cp, pp, ids.data(),
                        cache_active ? C.cid_to_rep_slot.ptr<uint32_t>() : out_len_host,
                        cache_active ? C.rep_meta.ptr<PpRepMeta>() : nullptr,
                        cache_active ? C.dep_pool.ptr<PpDepRec>() : nullptr);
                    auto t_cpu1 = std::chrono::high_resolution_clock::now();
                    double att_ms = std::chrono::duration<double, std::milli>(t_cpu1 - t_cpu0).count();
                    p2_gpu += att_ms;
                    ctl = *C.ctrl.ptr<PpExecControl>();
                    if (getenv("GPUCC_PP_TRACE")) {
                        fprintf(stderr, "  [p2 pass] mode=CPU(%u) outer=%d scale=%u stage_cap=%llu workers=%u work=%u cpu=%.1fms ovf=0x%x bump=%u dep=%u\n",
                                cpu_pp_pass2_thread_count(work_count),
                                outer_attempt, scale, (unsigned long long)stage_cap, p2_workers,
                                work_count, att_ms, ctl.overflow_flags, ctl.stage_bump, ctl.dep_bump);
                    }
                    return ctl;
                };

                auto check_ctl = [&](const PpExecControl& ctl, bool& got_err,
                                     bool& got_stage) {
                    got_err = (ctl.overflow_flags & PP_EXEC_OVF_ERR) != 0u;
                    got_stage = ((ctl.overflow_flags & PP_EXEC_OVF_STAGE) != 0u) ||
                                ((uint64_t)ctl.stage_bump > stage_cap);
                };

                auto calc_large_scale = [&](const std::vector<uint32_t>& ids) {
                    uint32_t sc = 1u;
                    if (!ids.empty()) {
                        uint32_t max_large_len = 0u;
                        for (uint32_t cid : ids) {
                            uint32_t l = chp[cid].src_len;
                            if (l > max_large_len) max_large_len = l;
                        }
                        while (sc < 32u &&
                               (uint64_t)PP2_BASE_CAPS.out * sc <
                                   (uint64_t)max_large_len * 2ULL) {
                            sc *= 2u;
                        }
                    }
                    return sc;
                };
                uint32_t large_scale = calc_large_scale(large_ids);

                auto run_retry_list = [&](std::vector<uint32_t>&& initial,
                                          uint32_t start_scale) {
                    uint32_t retry_scale = start_scale;
                    std::vector<uint32_t> cur = std::move(initial);
                    while (!cur.empty() && !need_stage_grow) {
                        if (retry_scale > 128u) {
                            fprintf(stderr, "[Metal] pp: pass2 scratch cap exhausted (scale>128)\n");
                            exit(1);
                        }
                        // Bound scratch memory while keeping enough SIMD groups to
                        // saturate all M4 GPU cores on heavy retry chunks.
                        PpScratchLayout Lr = build_layout(scale_caps(PP2_BASE_CAPS, retry_scale), cache_active);
                        const size_t p2_scratch_budget = 512ULL * 1024ULL * 1024ULL;
                        size_t bw = p2_scratch_budget / (size_t)Lr.stride;
                        if (bw < 1u) bw = 1u;
                        if (bw > 1024u) bw = 1024u;
                        PpExecControl ctl = run_expand_pass(cur, retry_scale,
                                                            (uint32_t)bw, 32u, false);
                        bool got_err = false, got_stage = false;
                        check_ctl(ctl, got_err, got_stage);
                        if (got_err) {
                            fprintf(stderr, "[Metal] pp: pass2 expansion error (ovf=0x%x)\n",
                                    ctl.overflow_flags);
                            exit(1);
                        }
                        if (got_stage) {
                            need_stage_grow = true;
                            break;
                        }
                        std::vector<uint32_t> next_retry;
                        for (uint32_t cid : cur) {
                            if (out_len_host[cid] == PP2_OUT_RETRY) next_retry.push_back(cid);
                        }
                        cur.swap(next_retry);
                        if (!cur.empty()) retry_scale *= 2u;
                    }
                };

                // Default CPU UMA mode starts normal chunks directly at scale 8
                // (<=10 worker threads -> ~7.7 MiB total scratch, hot in M4 L2),
                // eliminating the wasted scale=1 -> scale=8 double expansion of
                // heavy representatives. GPU fallback keeps the original scale=1
                // pass with 1024 threads.
                const uint32_t normal_start_scale = use_gpu_p2 ? 1u : 8u;
                const uint32_t normal_retry_scale = use_gpu_p2 ? 8u : 16u;

                // Pass 2A: normal chunks (<= 12288 bytes).
                // Retry any overflowed representatives immediately BEFORE Phase 2
                // validation so their followers can cache-hit instead of re-expanding
                // heavy macro chunks.
                if (!normal_ids.empty()) {
                    PpExecControl ctl = run_expand_pass(normal_ids, normal_start_scale, 1024u, 32u,
                                                        !stage_initialized);
                    stage_initialized = true;
                    bool got_err = false, got_stage = false;
                    check_ctl(ctl, got_err, got_stage);
                    if (got_err) {
                        fprintf(stderr, "[Metal] pp: pass2 expansion error (ovf=0x%x)\n",
                                ctl.overflow_flags);
                        exit(1);
                    }
                    if (got_stage) {
                        need_stage_grow = true;
                    } else {
                        std::vector<uint32_t> retry_ids;
                        for (uint32_t cid : normal_ids) {
                            if (out_len_host[cid] == PP2_OUT_RETRY) retry_ids.push_back(cid);
                        }
                        if (getenv("GPUCC_PP_TRACE")) {
                            uint32_t sumlen = 0u, maxlen = 0u;
                            for (uint32_t cid : retry_ids) { sumlen += chp[cid].src_len; if (chp[cid].src_len > maxlen) maxlen = chp[cid].src_len; }
                            fprintf(stderr, "  [retry n] count=%zu src_sum=%u src_max=%u first=%u\n", retry_ids.size(), sumlen, maxlen, retry_ids.empty()?0u:retry_ids[0]);
                        }
                        if (!retry_ids.empty()) {
                            // Heavy macro-dense chunks need a wider scratch arena;
                            // jump straight to the retry base scale so they are
                            // expanded once instead of recomputed at 2x/4x.
                            run_retry_list(std::move(retry_ids), normal_retry_scale);
                        }
                    }
                }

                // Pass 2B: large chunks (> 12288 bytes) with pre-sized scratch and <= 64 workers.
                if (!need_stage_grow && !large_ids.empty()) {
                    PpExecControl ctl = run_expand_pass(large_ids, large_scale, 64u, 1u,
                                                        !stage_initialized);
                    stage_initialized = true;
                    bool got_err = false, got_stage = false;
                    check_ctl(ctl, got_err, got_stage);
                    if (got_err) {
                        fprintf(stderr, "[Metal] pp: pass2 expansion error (ovf=0x%x)\n",
                                ctl.overflow_flags);
                        exit(1);
                    }
                    if (got_stage) {
                        need_stage_grow = true;
                    } else {
                        std::vector<uint32_t> retry_ids;
                        for (uint32_t cid : large_ids) {
                            if (out_len_host[cid] == PP2_OUT_RETRY) retry_ids.push_back(cid);
                        }
                        if (!retry_ids.empty()) {
                            run_retry_list(std::move(retry_ids),
                                           std::max<uint32_t>(2u, large_scale * 2u));
                        }
                    }
                }

                // Phase 2: validate follower TU macro dependencies against the
                // representative's recorded deps (1 thread per follower).
                double val_ms = 0.0;
                uint32_t dep_used = C.ctrl.ptr<PpExecControl>()->dep_bump;
                if (!need_stage_grow && cache_active) {
                    uint32_t nf = (uint32_t)followers.size();
                    PpPassParams vpp;
                    fill_pp(vpp);
                    if (use_gpu_p2) {
                        id<MTLCommandBuffer> cbv = [metal_queue() commandBuffer];
                        {
                            id<MTLComputeCommandEncoder> enc = [cbv computeCommandEncoder];
                            [enc setComputePipelineState:C.p_p2_validate];
                            [enc setBuffer:pass0.vmd_defs.buf offset:0 atIndex:0];
                            [enc setBuffer:C.tu_vers.buf offset:0 atIndex:1];
                            [enc setBuffer:C.tu_htab.buf offset:0 atIndex:2];
                            [enc setBuffer:C.tu_bloom.buf offset:0 atIndex:3];
                            [enc setBuffer:C.chunks.buf offset:0 atIndex:4];
                            [enc setBuffer:cache_followers_buf offset:0 atIndex:5];
                            [enc setBuffer:cache_rep_meta_buf offset:0 atIndex:6];
                            [enc setBuffer:cache_dep_pool_buf offset:0 atIndex:7];
                            [enc setBuffer:C.out_len.buf offset:0 atIndex:8];
                            [enc setBuffer:C.stage_off.buf offset:0 atIndex:9];
                            [enc setBytes:&vpp length:sizeof(vpp) atIndex:10];
                            [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(nf, 64u), 1, 1)
                                  threadsPerThreadgroup:MTLSizeMake(64u, 1, 1)];
                            [enc endEncoding];
                        }
                        val_ms = metal_commit_wait(cbv);
                        p2_gpu += val_ms;
                    } else {
                        auto t_val0 = std::chrono::high_resolution_clock::now();
                        cpu_run_pp_pass2_validate_metal(
                            pass0.vmd_defs.ptr<VfsMacroDef>(),
                            C.tu_vers.ptr<PpMacroVer>(), C.tu_htab.ptr<uint16_t>(),
                            C.tu_bloom.ptr<uint32_t>(), C.chunks.ptr<PpChunk>(),
                            followers.data(), C.rep_meta.ptr<PpRepMeta>(),
                            C.dep_pool.ptr<PpDepRec>(), out_len_host, stage_off_host, vpp);
                        auto t_val1 = std::chrono::high_resolution_clock::now();
                        val_ms = std::chrono::duration<double, std::milli>(t_val1 - t_val0).count();
                        p2_gpu += val_ms;
                    }

                    size_t hits = 0u, misses = 0u;
                    for (const auto& fd : followers) {
                        if (out_len_host[fd.fcid] == PP2_OUT_RETRY) misses++;
                        else hits++;
                    }
                    stat_hits = (uint32_t)hits;
                    std::vector<uint32_t> miss_retry_ids;

                    // Phase 3: expand cache misses (their cid_to_rep_slot is NONE,
                    // so they do not waste time recording dependencies).
                    if (misses > 0u) {
                        std::vector<uint32_t> mbuckets[16];
                        for (const auto& fd : followers) {
                            if (out_len_host[fd.fcid] != PP2_OUT_RETRY) continue;
                            uint32_t len = chp[fd.fcid].src_len;
                            uint32_t b = 0u;
                            if (len > 0u) {
                                b = 31u - (uint32_t)__builtin_clz(len);
                                if (b > 15u) b = 15u;
                            }
                            mbuckets[b].push_back(fd.fcid);
                        }
                        std::vector<uint32_t> miss_normal, miss_large;
                        for (int b = 15; b >= 0; b--) {
                            for (uint32_t cid : mbuckets[b]) {
                                if (chp[cid].src_len > 12288u) miss_large.push_back(cid);
                                else miss_normal.push_back(cid);
                            }
                        }
                        if (!miss_normal.empty()) {
                            PpExecControl ctl = run_expand_pass(miss_normal, normal_start_scale, 1024u, 32u, false);
                            bool got_err = false, got_stage = false;
                            check_ctl(ctl, got_err, got_stage);
                            if (got_err) {
                                fprintf(stderr, "[Metal] pp: pass2 expansion error (ovf=0x%x)\n",
                                        ctl.overflow_flags);
                                exit(1);
                            }
                            if (got_stage) {
                                need_stage_grow = true;
                            } else {
                                for (uint32_t cid : miss_normal) {
                                    if (out_len_host[cid] == PP2_OUT_RETRY) miss_retry_ids.push_back(cid);
                                }
                            }
                        }
                        if (!need_stage_grow && !miss_large.empty()) {
                            uint32_t miss_large_scale = calc_large_scale(miss_large);
                            PpExecControl ctl = run_expand_pass(miss_large, miss_large_scale, 64u, 1u, false);
                            bool got_err = false, got_stage = false;
                            check_ctl(ctl, got_err, got_stage);
                            if (got_err) {
                                fprintf(stderr, "[Metal] pp: pass2 expansion error (ovf=0x%x)\n",
                                        ctl.overflow_flags);
                                exit(1);
                            }
                            if (got_stage) {
                                need_stage_grow = true;
                            } else {
                                std::vector<uint32_t> retry_ids;
                                for (uint32_t cid : miss_large) {
                                    if (out_len_host[cid] == PP2_OUT_RETRY) retry_ids.push_back(cid);
                                }
                                if (!retry_ids.empty()) {
                                    run_retry_list(std::move(retry_ids),
                                                   std::max<uint32_t>(2u, miss_large_scale * 2u));
                                }
                            }
                        }
                    }

                    if (!need_stage_grow && !miss_retry_ids.empty()) {
                        // Group identical source chunks adjacent so SIMD lanes execute
                        // the same expansion path (minimal divergence, maximal locality).
                        std::sort(miss_retry_ids.begin(), miss_retry_ids.end(),
                                  [&](uint32_t a, uint32_t b) {
                            const PpChunk& ca = chp[a];
                            const PpChunk& cb = chp[b];
                            if (ca.file_id != cb.file_id) return ca.file_id < cb.file_id;
                            if (ca.src_off != cb.src_off) return ca.src_off < cb.src_off;
                            if (ca.src_len != cb.src_len) return ca.src_len < cb.src_len;
                            return ca.line_start < cb.line_start;
                        });
                        run_retry_list(std::move(miss_retry_ids), normal_retry_scale);
                    }
                    dep_used = C.ctrl.ptr<PpExecControl>()->dep_bump;
                    if (getenv("GPUCC_PP_TRACE")) {
                        uint32_t uncacheable_reps = 0u;
                        uint32_t uc_cnt = 0u, uc_maxdep = 0u, uc_probe = 0u, uc_conf = 0u, uc_pool = 0u;
                        const PpRepMeta* rmp = C.rep_meta.ptr<PpRepMeta>();
                        for (uint32_t r = 0u; r < num_reps; r++) {
                            uint32_t u = rmp[r].uncacheable;
                            if (u != 0u) {
                                uncacheable_reps++;
                                if (u & 1u) uc_cnt++;
                                if (u & 2u) uc_maxdep++;
                                if (u & 4u) uc_probe++;
                                if (u & 8u) uc_conf++;
                                if (u & 16u) uc_pool++;
                            }
                        }
                        double rate = followers.empty() ? 0.0
                            : 100.0 * (double)hits / (double)followers.size();
                        fprintf(stderr,
                                "  [p2 cache] reps=%u (uncacheable=%u: cnt=%u maxdep=%u probe=%u conf=%u pool=%u) followers=%zu hits=%zu misses=%zu (hit_rate=%.1f%%) dep_used=%u/%u val=%.1fms\n",
                                num_reps, uncacheable_reps, uc_cnt, uc_maxdep, uc_probe, uc_conf, uc_pool,
                                followers.size(), hits, misses, rate,
                                dep_used, dep_pool_cap, val_ms);
                    }
                }

                if (need_stage_grow) {
                    if (stage_cap >= 0x7FFFF000ULL) {
                        fprintf(stderr, "[Metal] pp: stage cap exhausted\n");
                        exit(1);
                    }
                    stage_cap = std::min<uint64_t>(0x7FFFF000ULL,
                                                   stage_cap * 2ULL + 65536ULL);
                    if (stage_cap + 16u > 0x80000000ULL) stage_cap = 0x7FFFF000ULL;
                    continue;
                }

                // Verify every active chunk completed and sum exact output sizes.
                uint64_t sum = 0u;
                for (uint32_t i = 0u; i < total_chunks; i++) {
                    uint32_t l = out_len_host[i];
                    if (l == PP2_OUT_RETRY) {
                        fprintf(stderr, "[Metal] pp: pass2 chunk %u left in retry state\n", i);
                        exit(1);
                    }
                    sum += l;
                }
                if (sum > (uint64_t)UINT32_MAX) {
                    fprintf(stderr, "[Metal] pp: preprocessed output > 4 GiB\n");
                    exit(1);
                }
                total_pp_bytes = (uint32_t)sum;
                p2_done = true;
            }
            if (!p2_done) {
                fprintf(stderr, "[Metal] pp: pass2 retries exhausted\n");
                exit(1);
            }
        }
        C.stage_hint = std::max<uint64_t>(C.stage_hint, stage_cap);

        // Allocate/grow ts.src_buf to exact total_pp_bytes.
        metal_ts_set_source(ts, nullptr, total_pp_bytes);
        ts.src_size = total_pp_bytes;

        if (use_gpu_p2) {
            id<MTLCommandBuffer> cbg = [metal_queue() commandBuffer];
            mp.enc_exclusive_sum_u32(cbg, C.out_len.buf, C.out_off.buf, total_chunks + 1u);
            {
                id<MTLComputeCommandEncoder> enc = [cbg computeCommandEncoder];
                // Update per-TU pp_off / pp_len.
                [enc setComputePipelineState:C.p_p2_update_tus];
                [enc setBuffer:C.out_off.buf offset:0 atIndex:0];
                [enc setBuffer:C.tu_chunk_off.buf offset:0 atIndex:1];
                [enc setBuffer:C.tu_nchunks.buf offset:0 atIndex:2];
                [enc setBuffer:d_tus offset:0 atIndex:3];
                [enc setBytes:&num_tus length:sizeof(num_tus) atIndex:4];
                uint32_t tpg = 64u;
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(num_tus, tpg), 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                // Gather chunk outputs into ts.src_buf.
                if (total_chunks > 0u) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:C.p_p2_gather];
                    [enc setBuffer:C.stage.buf offset:0 atIndex:0];
                    [enc setBuffer:C.stage_off.buf offset:0 atIndex:1];
                    [enc setBuffer:C.out_len.buf offset:0 atIndex:2];
                    [enc setBuffer:C.out_off.buf offset:0 atIndex:3];
                    [enc setBuffer:ts.src_buf offset:0 atIndex:4];
                    [enc setBytes:&total_chunks length:sizeof(total_chunks) atIndex:5];
                    [enc setBuffer:pass2_slab offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(total_chunks, tpg), 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                }
                [enc endEncoding];
            }
            p2_gpu += metal_commit_wait(cbg);
        } else {
            auto t_g0 = std::chrono::high_resolution_clock::now();
            cpu_run_pp_pass2_gather_metal(
                total_chunks > 0u ? C.stage.ptr<uint8_t>() : nullptr,
                stage_off_host,
                out_len_host, C.out_off.ptr<uint32_t>(),
                (uint8_t*)[ts.src_buf contents],
                (const uint8_t*)[pass2_slab contents],
                total_chunks,
                C.tu_chunk_off.ptr<uint32_t>(),
                C.tu_nchunks.ptr<uint32_t>(),
                (TuDesc*)[d_tus contents], num_tus);
            auto t_g1 = std::chrono::high_resolution_clock::now();
            p2_gpu += std::chrono::duration<double, std::milli>(t_g1 - t_g0).count();
        }
        out_p2_ms = p2_gpu;

        if (out_stats) {
            out_stats->total_chunks = total_chunks;
            out_stats->total_pp_bytes = total_pp_bytes;
            out_stats->p2_workers = max_p2_workers;
            out_stats->peak_p2_scratch_bytes = peak_p2_scratch;
            out_stats->p2_reps = stat_reps;
            out_stats->p2_followers = stat_followers;
            out_stats->p2_cache_hits = stat_hits;
        }

        auto t_wall1 = std::chrono::high_resolution_clock::now();
        out_wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
    }
}

void run_gpu_preprocessor_metal(
    const MetalVfs& vfs,
    const MetalPpPass0& pass0,
    id<MTLBuffer> d_tus,
    uint32_t num_tus,
    MetalTokenStreamSoA& ts,
    double& out_p1_ms,
    double& out_p2_ms,
    double& out_wall_ms)
{
    run_gpu_preprocessor_impl(vfs, pass0, d_tus, num_tus, ts, out_p1_ms, out_p2_ms, out_wall_ms, nullptr);
}

void run_gpu_preprocessor_metal_ex(
    const MetalVfs& vfs,
    const MetalPpPass0& pass0,
    id<MTLBuffer> d_tus,
    uint32_t num_tus,
    MetalTokenStreamSoA& ts,
    double& out_p1_ms,
    double& out_p2_ms,
    double& out_wall_ms,
    MetalPpExecStats* out_stats)
{
    run_gpu_preprocessor_impl(vfs, pass0, d_tus, num_tus, ts, out_p1_ms, out_p2_ms, out_wall_ms, out_stats);
}
