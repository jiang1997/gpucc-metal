#pragma once

// ============================================================
// Host-only MSL compatibility shim (single-source-of-truth CPU path)
// ============================================================
// Included ONLY by dedicated C++17 translation units that compile shared
// .metal sources (gpu_pp_pass1.metal / gpu_decl_pass.metal and their
// transitively included schema files) as native ARM64 C++17.
// NEVER include this from .mm or .metal files: the device/thread/constant
// macros would pollute Objective-C++ and Metal headers.

#include <cstdint>
#include <cstddef>
#include <atomic>
#include <cstring>

// MSL scalar type aliases (macOS arm64 LP64: uint64_t == unsigned long long).
using uchar  = uint8_t;
using ushort = uint16_t;
using uint   = uint32_t;
using ulong  = uint64_t;

// MSL address space qualifiers -> no-ops on host.
#define device
#define thread
#define constant const

// MSL atomic shims (used by pp_common.metal helper).
using atomic_uint = std::atomic<uint32_t>;
inline constexpr std::memory_order memory_order_relaxed = std::memory_order_relaxed;

inline uint32_t atomic_fetch_or_explicit(std::atomic<uint32_t>* p, uint32_t v,
                                         std::memory_order mo) {
    return p->fetch_or(v, mo);
}

inline uint32_t atomic_fetch_add_explicit(std::atomic<uint32_t>* p, uint32_t v,
                                          std::memory_order mo) {
    return p->fetch_add(v, mo);
}

// Metal 64x64 -> high-64 multiply intrinsic.
inline ulong mulhi(ulong a, ulong b) {
    return (ulong)(((__uint128_t)a * (__uint128_t)b) >> 64);
}

// Metal bit intrinsics with defined-at-zero semantics.
// NOTE: on macOS LP64, uint64_t (== ulong) is unsigned long long while
// 1UL (unsigned long) is a distinct 64-bit type, so provide all three
// overloads for unambiguous overload resolution.
inline uint32_t clz(uint32_t x) {
    return x ? (uint32_t)__builtin_clz(x) : 32u;
}
inline unsigned long clz(unsigned long x) {
    return x ? (unsigned long)__builtin_clzl(x)
             : (unsigned long)(sizeof(unsigned long) * 8u);
}
inline unsigned long long clz(unsigned long long x) {
    return x ? (unsigned long long)__builtin_clzll(x) : 64ULL;
}

inline uint32_t ctz(uint32_t x) {
    return x ? (uint32_t)__builtin_ctz(x) : 32u;
}
inline unsigned long ctz(unsigned long x) {
    return x ? (unsigned long)__builtin_ctzl(x)
             : (unsigned long)(sizeof(unsigned long) * 8u);
}
inline unsigned long long ctz(unsigned long long x) {
    return x ? (unsigned long long)__builtin_ctzll(x) : 64ULL;
}

inline uint32_t popcount(uint32_t x) {
    return (uint32_t)__builtin_popcount(x);
}
inline unsigned long popcount(unsigned long x) {
    return (unsigned long)__builtin_popcountl(x);
}
inline unsigned long long popcount(unsigned long long x) {
    return (unsigned long long)__builtin_popcountll(x);
}
