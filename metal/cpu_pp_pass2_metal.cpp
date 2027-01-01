#include "cpu_pp_pass2_metal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

// Compile the EXACT GPU Pass 2 shader source as native C++17.
// NOTE: msl_host_compat.h defines device/thread/constant macros, so it must
// come after every standard library header.
#include "msl_host_compat.h"

namespace gpucc_cpu_p2 {
#include "gpu_pp_pass2.metal"
}
#undef device
#undef thread
#undef constant

// Compile-time ABI layout identity between the C++ schema headers and the
// MSL schema structs compiled as C++17 in the gpucc_cpu_p2 namespace.
#define GPUCC_P2_LAYOUT_MATCH(T) \
    static_assert(sizeof(::T) == sizeof(gpucc_cpu_p2::T), #T " size mismatch"); \
    static_assert(alignof(::T) == alignof(gpucc_cpu_p2::T), #T " alignment mismatch");

GPUCC_P2_LAYOUT_MATCH(MetalVfsParams)
GPUCC_P2_LAYOUT_MATCH(VfsMacroDef)
GPUCC_P2_LAYOUT_MATCH(VfsMacroParam)
GPUCC_P2_LAYOUT_MATCH(PpMacroVer)
GPUCC_P2_LAYOUT_MATCH(PpChunk)
GPUCC_P2_LAYOUT_MATCH(PpScratchLayout)
GPUCC_P2_LAYOUT_MATCH(PpExecControl)
GPUCC_P2_LAYOUT_MATCH(PpPassParams)
GPUCC_P2_LAYOUT_MATCH(PpDepRec)
GPUCC_P2_LAYOUT_MATCH(PpRepMeta)
GPUCC_P2_LAYOUT_MATCH(PpFollowerDesc)
GPUCC_P2_LAYOUT_MATCH(TuDesc)

#undef GPUCC_P2_LAYOUT_MATCH

static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t),
              "std::atomic<uint32_t> size must match MSL atomic_uint");

uint32_t cpu_pp_pass2_thread_count(uint32_t work_items) {
    if (work_items == 0u) return 0u;
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 8u;
    if (const char* env = std::getenv("GPUCC_CPU_THREADS")) {
        long v = std::strtol(env, nullptr, 10);
        if (v > 0) {
            long cap = (long)hw * 2L;
            if (v > cap) v = cap;
            hw = (uint32_t)v;
        }
    }
    uint32_t n = (work_items < hw) ? work_items : hw;
    return (n == 0u) ? 1u : n;
}

void cpu_run_pp_pass2_expand_metal(
    const uint8_t* vfs_slab, const MetalVfsParams& vp,
    const VfsMacroDef* vmd_defs, const VfsMacroParam* vmd_params, const uint8_t* vmd_text,
    const PpMacroVer* d_tu_vers, const uint16_t* d_tu_htab, const uint32_t* d_tu_bloom,
    const PpChunk* d_chunks, const PpScratchLayout& layout,
    uint8_t* d_stage, uint32_t* d_out_len, uint32_t* d_stage_off,
    PpExecControl* ctrl, const PpPassParams& pp,
    const uint32_t* work_ids,
    const uint32_t* d_cid_to_rep_slot, PpRepMeta* d_rep_meta, PpDepRec* d_dep_pool)
{
    const uint32_t work_count = pp.work_count;
    if (work_count == 0u) return;
    uint32_t nthreads = pp.p2_workers;
    if (nthreads == 0u) nthreads = 1u;
    if (nthreads > work_count) nthreads = work_count;

    const gpucc_cpu_p2::MetalVfsParams* vp_m =
        reinterpret_cast<const gpucc_cpu_p2::MetalVfsParams*>(&vp);
    const uchar* vfs_m = reinterpret_cast<const uchar*>(vfs_slab);
    const gpucc_cpu_p2::VfsMacroDef* defs_m =
        reinterpret_cast<const gpucc_cpu_p2::VfsMacroDef*>(vmd_defs);
    const gpucc_cpu_p2::VfsMacroParam* params_m =
        reinterpret_cast<const gpucc_cpu_p2::VfsMacroParam*>(vmd_params);
    const uchar* text_m = reinterpret_cast<const uchar*>(vmd_text);
    const gpucc_cpu_p2::PpMacroVer* vers_m =
        reinterpret_cast<const gpucc_cpu_p2::PpMacroVer*>(d_tu_vers);
    const ushort* htab_m = reinterpret_cast<const ushort*>(d_tu_htab);
    const uint* bloom_m = reinterpret_cast<const uint*>(d_tu_bloom);
    const gpucc_cpu_p2::PpChunk* chunks_m =
        reinterpret_cast<const gpucc_cpu_p2::PpChunk*>(d_chunks);
    const gpucc_cpu_p2::PpScratchLayout* L_m =
        reinterpret_cast<const gpucc_cpu_p2::PpScratchLayout*>(&layout);
    uchar* stage_m = reinterpret_cast<uchar*>(d_stage);
    uint* out_len_m = reinterpret_cast<uint*>(d_out_len);
    uint* stage_off_m = reinterpret_cast<uint*>(d_stage_off);
    const gpucc_cpu_p2::PpPassParams* pp_m =
        reinterpret_cast<const gpucc_cpu_p2::PpPassParams*>(&pp);
    const uint* rep_slot_m = reinterpret_cast<const uint*>(d_cid_to_rep_slot);
    gpucc_cpu_p2::PpRepMeta* rep_meta_m =
        reinterpret_cast<gpucc_cpu_p2::PpRepMeta*>(d_rep_meta);
    gpucc_cpu_p2::PpDepRec* dep_pool_m =
        reinterpret_cast<gpucc_cpu_p2::PpDepRec*>(d_dep_pool);

    // Local standard C++17 atomics mirroring PpExecControl's 4 uint32 slots.
    // Zero UB: the shared expander only ever touches atomic_uint operations.
    std::atomic<uint32_t> actrl[4];
    actrl[0].store(ctrl->stage_bump, std::memory_order_relaxed);
    actrl[1].store(ctrl->overflow_flags, std::memory_order_relaxed);
    actrl[2].store(ctrl->next_chunk, std::memory_order_relaxed);
    actrl[3].store(ctrl->dep_bump, std::memory_order_relaxed);

    auto worker = [&]() {
        // One reusable heap scratch slice per worker thread.
        std::vector<uint8_t> worker_scratch((size_t)layout.stride);
        uchar* scratch_ptr = reinterpret_cast<uchar*>(worker_scratch.data());
        gpucc_cpu_p2::PpExecState st;
        gpucc_cpu_p2::pp2_init_worker_state(
            st, scratch_ptr, *L_m, vfs_m, *vp_m, defs_m, params_m, text_m, *pp_m);
        for (;;) {
            uint32_t wi = actrl[2].fetch_add(1u, std::memory_order_relaxed);
            if (wi >= work_count) break;
            uint32_t cid = work_ids[wi];
            if (!gpucc_cpu_p2::pp2_expand_one_chunk(
                    st, vfs_m, chunks_m, vers_m, htab_m, bloom_m, stage_m,
                    out_len_m, stage_off_m, actrl, *pp_m, rep_slot_m,
                    rep_meta_m, dep_pool_m, cid)) {
                break;
            }
        }
    };

    if (nthreads <= 1u) {
        worker();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(nthreads);
        for (uint32_t i = 0u; i < nthreads; i++) threads.emplace_back(worker);
        for (auto& t : threads) t.join();
    }

    ctrl->stage_bump = actrl[0].load(std::memory_order_relaxed);
    ctrl->overflow_flags = actrl[1].load(std::memory_order_relaxed);
    ctrl->next_chunk = actrl[2].load(std::memory_order_relaxed);
    ctrl->dep_bump = actrl[3].load(std::memory_order_relaxed);
}

void cpu_run_pp_pass2_validate_metal(
    const VfsMacroDef* vmd_defs, const PpMacroVer* d_tu_vers,
    const uint16_t* d_tu_htab, const uint32_t* d_tu_bloom,
    const PpChunk* d_chunks, const PpFollowerDesc* d_followers,
    const PpRepMeta* d_rep_meta, const PpDepRec* d_dep_pool,
    uint32_t* d_out_len, uint32_t* d_stage_off,
    const PpPassParams& pp)
{
    const uint32_t total = pp.num_followers;
    if (total == 0u) return;
    const uint32_t nthreads = cpu_pp_pass2_thread_count(total);

    const gpucc_cpu_p2::VfsMacroDef* defs_m =
        reinterpret_cast<const gpucc_cpu_p2::VfsMacroDef*>(vmd_defs);
    const gpucc_cpu_p2::PpMacroVer* vers_m =
        reinterpret_cast<const gpucc_cpu_p2::PpMacroVer*>(d_tu_vers);
    const ushort* htab_m = reinterpret_cast<const ushort*>(d_tu_htab);
    const uint* bloom_m = reinterpret_cast<const uint*>(d_tu_bloom);
    const gpucc_cpu_p2::PpChunk* chunks_m =
        reinterpret_cast<const gpucc_cpu_p2::PpChunk*>(d_chunks);
    const gpucc_cpu_p2::PpFollowerDesc* followers_m =
        reinterpret_cast<const gpucc_cpu_p2::PpFollowerDesc*>(d_followers);
    const gpucc_cpu_p2::PpRepMeta* rep_meta_m =
        reinterpret_cast<const gpucc_cpu_p2::PpRepMeta*>(d_rep_meta);
    const gpucc_cpu_p2::PpDepRec* dep_pool_m =
        reinterpret_cast<const gpucc_cpu_p2::PpDepRec*>(d_dep_pool);
    uint* out_len_m = reinterpret_cast<uint*>(d_out_len);
    uint* stage_off_m = reinterpret_cast<uint*>(d_stage_off);
    const gpucc_cpu_p2::PpPassParams* pp_m =
        reinterpret_cast<const gpucc_cpu_p2::PpPassParams*>(&pp);

    std::atomic<uint32_t> next{0u};
    constexpr uint32_t BLOCK = 256u;
    auto worker = [&]() {
        for (;;) {
            uint32_t start = next.fetch_add(BLOCK, std::memory_order_relaxed);
            if (start >= total) break;
            uint32_t end = std::min<uint32_t>(total, start + BLOCK);
            for (uint32_t i = start; i < end; i++) {
                gpucc_cpu_p2::pp2_validate_one_follower(
                    defs_m, vers_m, htab_m, bloom_m, chunks_m, followers_m,
                    rep_meta_m, dep_pool_m, out_len_m, stage_off_m, *pp_m, i);
            }
        }
    };
    if (nthreads <= 1u) {
        worker();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(nthreads);
        for (uint32_t i = 0u; i < nthreads; i++) threads.emplace_back(worker);
        for (auto& t : threads) t.join();
    }
}

void cpu_run_pp_pass2_gather_metal(
    const uint8_t* d_stage, const uint32_t* d_stage_off,
    const uint32_t* d_out_len, uint32_t* d_out_off,
    uint8_t* dst_src, const uint8_t* vfs_slab,
    uint32_t total_chunks,
    const uint32_t* d_tu_chunk_off, const uint32_t* d_tu_nchunks,
    TuDesc* d_tus, uint32_t num_tus)
{
    // Deterministic exclusive prefix sum over all chunk output lengths.
    uint32_t acc = 0u;
    for (uint32_t i = 0u; i < total_chunks; i++) {
        d_out_off[i] = acc;
        acc += d_out_len[i];
    }
    d_out_off[total_chunks] = acc;

    // Update per-TU pp_off / pp_len from the computed chunk offsets.
    for (uint32_t t = 0u; t < num_tus; t++) {
        uint32_t cs = d_tu_chunk_off[t];
        uint32_t ce = cs + d_tu_nchunks[t];
        uint32_t off = d_out_off[cs];
        uint32_t end = d_out_off[ce];
        d_tus[t].pp_off = off;
        d_tus[t].pp_len = end - off;
    }

    if (total_chunks == 0u) return;
    const uint32_t nthreads = cpu_pp_pass2_thread_count(total_chunks);

    const uchar* stage_m = reinterpret_cast<const uchar*>(d_stage);
    const uint* stage_off_m = reinterpret_cast<const uint*>(d_stage_off);
    const uint* out_len_m = reinterpret_cast<const uint*>(d_out_len);
    const uint* out_off_m = reinterpret_cast<const uint*>(d_out_off);
    uchar* dst_m = reinterpret_cast<uchar*>(dst_src);
    const uchar* vfs_m = reinterpret_cast<const uchar*>(vfs_slab);

    std::atomic<uint32_t> next{0u};
    constexpr uint32_t BLOCK = 256u;
    auto worker = [&]() {
        for (;;) {
            uint32_t start = next.fetch_add(BLOCK, std::memory_order_relaxed);
            if (start >= total_chunks) break;
            uint32_t end = std::min<uint32_t>(total_chunks, start + BLOCK);
            for (uint32_t i = start; i < end; i++) {
                gpucc_cpu_p2::pp2_gather_one_chunk(
                    stage_m, stage_off_m, out_len_m, out_off_m, dst_m, vfs_m, i);
            }
        }
    };
    if (nthreads <= 1u) {
        worker();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(nthreads);
        for (uint32_t i = 0u; i < nthreads; i++) threads.emplace_back(worker);
        for (auto& t : threads) t.join();
    }
}
