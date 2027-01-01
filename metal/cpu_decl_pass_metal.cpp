#include "cpu_decl_pass_metal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

// Compile the EXACT GPU Decl Pass shader source as native C++17.
// NOTE: msl_host_compat.h defines device/thread/constant macros, so it must
// come after every standard library header.
#include "msl_host_compat.h"

namespace gpucc_cpu_decl {
#include "metal_common.metal"
#include "gpu_decl_pass.metal"
}
#undef device
#undef thread
#undef constant

// Compile-time ABI layout identity between the C++ schema headers and the
// MSL schema structs compiled as C++17 in the gpucc_cpu_decl namespace.
#define GPUCC_DECL_LAYOUT_MATCH(T) \
    static_assert(sizeof(::T) == sizeof(gpucc_cpu_decl::T), #T " size mismatch"); \
    static_assert(alignof(::T) == alignof(gpucc_cpu_decl::T), #T " alignment mismatch");

GPUCC_DECL_LAYOUT_MATCH(TuDesc)
GPUCC_DECL_LAYOUT_MATCH(TypeRec)
GPUCC_DECL_LAYOUT_MATCH(FieldRec)
GPUCC_DECL_LAYOUT_MATCH(FuncParamRec)
GPUCC_DECL_LAYOUT_MATCH(SymRec)
GPUCC_DECL_LAYOUT_MATCH(DeclDataReloc)
GPUCC_DECL_LAYOUT_MATCH(FuncJob)
GPUCC_DECL_LAYOUT_MATCH(Arm64AggClass)
GPUCC_DECL_LAYOUT_MATCH(DeclTuSlice)

#undef GPUCC_DECL_LAYOUT_MATCH

static uint32_t decl_effective_threads(uint32_t num_tus) {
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

void cpu_run_decl_pass_metal(
    const uint8_t* tok_kind,
    const uint32_t* tok_off,
    const uint32_t* tok_len,
    const uint64_t* tok_val,
    const uint16_t* tok_flags,
    const uint32_t* tok_match,
    const uint8_t* src,
    const TuDesc* tus,
    uint32_t num_tus,
    DeclTuSlice* slices,
    TypeRec* types_all,
    FieldRec* fields_all,
    FuncParamRec* params_all,
    SymRec* syms_all,
    uint8_t* synth_all,
    uint8_t* rodata_all,
    uint8_t* data_all,
    DeclDataReloc* drel_all,
    FuncJob* jobs_all,
    int32_t* sym_hash_all,
    int32_t* tag_hash_all,
    Arm64AggClass* agg_all,
    const uint32_t* tu_order)
{
    if (num_tus == 0u) return;
    const uint32_t nthreads = decl_effective_threads(num_tus);

    const uchar* kind_m =
        reinterpret_cast<const uchar*>(tok_kind);
    const uint* off_m =
        reinterpret_cast<const uint*>(tok_off);
    const uint* len_m =
        reinterpret_cast<const uint*>(tok_len);
    const ulong* val_m =
        reinterpret_cast<const ulong*>(tok_val);
    const ushort* flags_m =
        reinterpret_cast<const ushort*>(tok_flags);
    const uint* match_m =
        reinterpret_cast<const uint*>(tok_match);
    const uchar* src_m =
        reinterpret_cast<const uchar*>(src);
    const gpucc_cpu_decl::TuDesc* tus_m =
        reinterpret_cast<const gpucc_cpu_decl::TuDesc*>(tus);
    gpucc_cpu_decl::DeclTuSlice* slices_m =
        reinterpret_cast<gpucc_cpu_decl::DeclTuSlice*>(slices);
    gpucc_cpu_decl::TypeRec* types_m =
        reinterpret_cast<gpucc_cpu_decl::TypeRec*>(types_all);
    gpucc_cpu_decl::FieldRec* fields_m =
        reinterpret_cast<gpucc_cpu_decl::FieldRec*>(fields_all);
    gpucc_cpu_decl::FuncParamRec* params_m =
        reinterpret_cast<gpucc_cpu_decl::FuncParamRec*>(params_all);
    gpucc_cpu_decl::SymRec* syms_m =
        reinterpret_cast<gpucc_cpu_decl::SymRec*>(syms_all);
    uchar* synth_m =
        reinterpret_cast<uchar*>(synth_all);
    uchar* rodata_m =
        reinterpret_cast<uchar*>(rodata_all);
    uchar* data_m =
        reinterpret_cast<uchar*>(data_all);
    gpucc_cpu_decl::DeclDataReloc* drel_m =
        reinterpret_cast<gpucc_cpu_decl::DeclDataReloc*>(drel_all);
    gpucc_cpu_decl::FuncJob* jobs_m =
        reinterpret_cast<gpucc_cpu_decl::FuncJob*>(jobs_all);
    int32_t* sym_hash_m =
        reinterpret_cast<int32_t*>(sym_hash_all);
    int32_t* tag_hash_m =
        reinterpret_cast<int32_t*>(tag_hash_all);
    gpucc_cpu_decl::Arm64AggClass* agg_m =
        reinterpret_cast<gpucc_cpu_decl::Arm64AggClass*>(agg_all);

    std::atomic<uint32_t> next_ord{0u};
    auto worker = [&]() {
        // One aligned 64 KiB DeclScratch per worker, reused across all TUs.
        void* mem = std::aligned_alloc(16u, (size_t)gpucc_cpu_decl::DECL_TU_SCRATCH_BYTES);
        if (!mem) std::abort();
        gpucc_cpu_decl::DeclScratch* S =
            reinterpret_cast<gpucc_cpu_decl::DeclScratch*>(mem);
        for (;;) {
            uint32_t ord = next_ord.fetch_add(1u, std::memory_order_relaxed);
            if (ord >= num_tus) break;
            uint32_t tu_id = tu_order[ord];
            const DeclTuSlice* sl = &slices[tu_id];
            // Parallel per-TU hash table initialization (owns disjoint slice).
            std::memset(sym_hash_all + sl->hash_base, 0xFF,
                        (size_t)sl->hash_cap * sizeof(int32_t));
            std::memset(tag_hash_all + sl->hash_base, 0xFF,
                        (size_t)sl->hash_cap * sizeof(int32_t));
            gpucc_cpu_decl::decl_pass_run_tu(
                kind_m, off_m, len_m, val_m, flags_m, match_m, src_m, tus_m,
                slices_m, types_m, fields_m, params_m, syms_m, synth_m,
                rodata_m, data_m, drel_m, jobs_m, sym_hash_m, tag_hash_m,
                agg_m, tu_id, S, true);
        }
        std::free(mem);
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
