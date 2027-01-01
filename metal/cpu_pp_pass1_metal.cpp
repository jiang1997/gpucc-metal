#include "cpu_pp_pass1_metal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

// Compile the EXACT GPU Pass 1 shader source as native C++17.
// NOTE: msl_host_compat.h defines device/thread/constant macros, so it must
// come after every standard library header.
#include "msl_host_compat.h"

namespace gpucc_cpu_p1 {
#include "gpu_pp_pass1.metal"
}
#undef device
#undef thread
#undef constant

// Compile-time ABI layout identity between the C++ schema headers and the
// MSL schema structs compiled as C++17 in the gpucc_cpu_p1 namespace.
#define GPUCC_P1_LAYOUT_MATCH(T) \
    static_assert(sizeof(::T) == sizeof(gpucc_cpu_p1::T), #T " size mismatch"); \
    static_assert(alignof(::T) == alignof(gpucc_cpu_p1::T), #T " alignment mismatch");

GPUCC_P1_LAYOUT_MATCH(MetalVfsParams)
GPUCC_P1_LAYOUT_MATCH(VfsFileEntry)
GPUCC_P1_LAYOUT_MATCH(VfsLookupSlot)
GPUCC_P1_LAYOUT_MATCH(VfsDirEntry)
GPUCC_P1_LAYOUT_MATCH(VfsMacroDef)
GPUCC_P1_LAYOUT_MATCH(VfsMacroParam)
GPUCC_P1_LAYOUT_MATCH(VfsFileIndex)
GPUCC_P1_LAYOUT_MATCH(PpMacroVer)
GPUCC_P1_LAYOUT_MATCH(PpChunk)
GPUCC_P1_LAYOUT_MATCH(TuPpState)
GPUCC_P1_LAYOUT_MATCH(PpScratchLayout)
GPUCC_P1_LAYOUT_MATCH(TuDesc)
GPUCC_P1_LAYOUT_MATCH(PpPassParams)
GPUCC_P1_LAYOUT_MATCH(PpTok)
GPUCC_P1_LAYOUT_MATCH(PpHideNode)
GPUCC_P1_LAYOUT_MATCH(PpFrame)
GPUCC_P1_LAYOUT_MATCH(PpInv)
GPUCC_P1_LAYOUT_MATCH(PpArg)

#undef GPUCC_P1_LAYOUT_MATCH

static uint32_t pp1_effective_threads(uint32_t num_tus) {
    if (num_tus == 0u) return 0u;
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
    uint32_t n = (num_tus < hw) ? num_tus : hw;
    return (n == 0u) ? 1u : n;
}

uint32_t cpu_pp_pass1_thread_count(uint32_t num_tus) {
    return pp1_effective_threads(num_tus);
}

void cpu_run_pp_pass1_skeleton_metal(
    const uint8_t* vfs_slab, const MetalVfsParams& vp,
    const VfsDirEntry* dirs, const VfsFileIndex* file_idx,
    const VfsMacroDef* vmd_defs, const VfsMacroParam* vmd_params, const uint8_t* vmd_text,
    const uint32_t* predef_defs, const uint32_t* vnl_pre, const uint32_t* file_base_nl,
    PpMacroVer* d_tu_vers, uint16_t* d_tu_htab, uint32_t* d_tu_bloom,
    TuPpState* d_tu_state, PpChunk* d_raw_chunks, uint32_t* d_visited,
    const PpScratchLayout& layout, const TuDesc* d_tus,
    const PpPassParams& pp, uint32_t* d_tu_nchunks)
{
    const uint32_t num_tus = pp.num_tus;
    if (num_tus == 0u) return;
    const uint32_t nthreads = pp1_effective_threads(num_tus);

    const gpucc_cpu_p1::MetalVfsParams* vp_m =
        reinterpret_cast<const gpucc_cpu_p1::MetalVfsParams*>(&vp);
    const gpucc_cpu_p1::VfsDirEntry* dirs_m =
        reinterpret_cast<const gpucc_cpu_p1::VfsDirEntry*>(dirs);
    const gpucc_cpu_p1::VfsFileIndex* fidx_m =
        reinterpret_cast<const gpucc_cpu_p1::VfsFileIndex*>(file_idx);
    const gpucc_cpu_p1::VfsMacroDef* defs_m =
        reinterpret_cast<const gpucc_cpu_p1::VfsMacroDef*>(vmd_defs);
    const gpucc_cpu_p1::VfsMacroParam* params_m =
        reinterpret_cast<const gpucc_cpu_p1::VfsMacroParam*>(vmd_params);
    const uchar* text_m =
        reinterpret_cast<const uchar*>(vmd_text);
    const uint* predef_m =
        reinterpret_cast<const uint*>(predef_defs);
    const uint* vnl_m =
        reinterpret_cast<const uint*>(vnl_pre);
    const uint* fbase_m =
        reinterpret_cast<const uint*>(file_base_nl);
    gpucc_cpu_p1::PpMacroVer* vers_m =
        reinterpret_cast<gpucc_cpu_p1::PpMacroVer*>(d_tu_vers);
    ushort* htab_m =
        reinterpret_cast<ushort*>(d_tu_htab);
    uint* bloom_m =
        reinterpret_cast<uint*>(d_tu_bloom);
    gpucc_cpu_p1::TuPpState* state_m =
        reinterpret_cast<gpucc_cpu_p1::TuPpState*>(d_tu_state);
    gpucc_cpu_p1::PpChunk* raw_m =
        reinterpret_cast<gpucc_cpu_p1::PpChunk*>(d_raw_chunks);
    uint* vis_m =
        reinterpret_cast<uint*>(d_visited);
    const gpucc_cpu_p1::PpScratchLayout* L_m =
        reinterpret_cast<const gpucc_cpu_p1::PpScratchLayout*>(&layout);
    const gpucc_cpu_p1::TuDesc* tus_m =
        reinterpret_cast<const gpucc_cpu_p1::TuDesc*>(d_tus);
    const gpucc_cpu_p1::PpPassParams* pp_m =
        reinterpret_cast<const gpucc_cpu_p1::PpPassParams*>(&pp);
    uint* nch_m =
        reinterpret_cast<uint*>(d_tu_nchunks);

    std::atomic<uint32_t> next_tu{0u};
    auto worker = [&]() {
        // One scratch slice per worker, reused across every TU it steals.
        std::vector<uint8_t> worker_scratch((size_t)layout.stride);
        uchar* scratch_ptr = worker_scratch.data();
        for (;;) {
            uint32_t tu = next_tu.fetch_add(1u, std::memory_order_relaxed);
            if (tu >= num_tus) break;
            gpucc_cpu_p1::pp_pass1_skeleton_tu(
                reinterpret_cast<const uchar*>(vfs_slab), *vp_m,
                dirs_m, fidx_m, defs_m, params_m, text_m,
                predef_m, vnl_m, fbase_m,
                vers_m, htab_m, bloom_m, state_m, raw_m, vis_m,
                scratch_ptr, *L_m, tus_m, *pp_m, nch_m, tu);
        }
    };

    if (nthreads <= 1u) {
        worker();
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    for (uint32_t i = 0u; i < nthreads; i++) threads.emplace_back(worker);
    for (auto& t : threads) t.join();
}
