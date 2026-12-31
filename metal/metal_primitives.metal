#include <metal_stdlib>
#include "metal_common.metal"
using namespace metal;

// ============================================================
// Hierarchical Block Exclusive Scan (256 elements/block)
// ============================================================

kernel void k_scan_block_u32(device const uint* src [[buffer(0)]],
                             device uint* dst [[buffer(1)]],
                             device uint* block_sums [[buffer(2)]],
                             constant uint& n [[buffer(3)]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint gid [[thread_position_in_grid]],
                             uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint s_groups[8];
    uint lane  = tid & 31u;
    uint group = tid >> 5u;
    uint v = (gid < n) ? src[gid] : 0u;
    uint ex = simd_prefix_exclusive_sum(v);
    uint gs = simd_sum(v);
    if (lane == 0u) s_groups[group] = gs;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gp = 0u;
    for (uint g = 0u; g < group; g++) gp += s_groups[g];
    uint total = 0u;
    for (uint g = 0u; g < 8u; g++) total += s_groups[g];
    if (gid < n) dst[gid] = gp + ex;
    if (tid == 0u) block_sums[bid] = total;
}

kernel void k_add_block_prefix_u32(device uint* dst [[buffer(0)]],
                                   device const uint* block_prefix [[buffer(1)]],
                                   constant uint& n [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]])
{
    if (gid >= n) return;
    uint bid = gid >> 8u;
    dst[gid] += block_prefix[bid];
}

// simd_shuffle_* only accepts 32-bit scalar/vector types; split ulong into two uint32 shuffles.
inline ulong dfa_shfl_up(ulong v, ushort delta) {
    uint lo = simd_shuffle_up((uint)v, delta);
    uint hi = simd_shuffle_up((uint)(v >> 32), delta);
    return ((ulong)hi << 32) | (ulong)lo;
}
inline ulong dfa_shfl_lane(ulong v, ushort lane_id) {
    uint lo = simd_shuffle((uint)v, lane_id);
    uint hi = simd_shuffle((uint)(v >> 32), lane_id);
    return ((ulong)hi << 32) | (ulong)lo;
}

// Non-commutative exclusive scan for the 9-state DFA monoid.
kernel void k_scan_block_dfa(device const ulong* src [[buffer(0)]],
                             device ulong* dst [[buffer(1)]],
                             device ulong* block_sums [[buffer(2)]],
                             constant uint& n [[buffer(3)]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint gid [[thread_position_in_grid]],
                             uint bid [[threadgroup_position_in_grid]])
{
    threadgroup ulong s_groups[8];
    uint lane  = tid & 31u;
    uint group = tid >> 5u;
    ulong v = (gid < n) ? src[gid] : DFA_IDENTITY_M;

    // Inclusive SIMD scan: strictly left-to-right composition via shuffle-up.
    ulong inc = v;
    ulong y;
    y = dfa_shfl_up(inc, (ushort)1);  if (lane >= 1u)  inc = dfa_compose(y, inc);
    y = dfa_shfl_up(inc, (ushort)2);  if (lane >= 2u)  inc = dfa_compose(y, inc);
    y = dfa_shfl_up(inc, (ushort)4);  if (lane >= 4u)  inc = dfa_compose(y, inc);
    y = dfa_shfl_up(inc, (ushort)8);  if (lane >= 8u)  inc = dfa_compose(y, inc);
    y = dfa_shfl_up(inc, (ushort)16); if (lane >= 16u) inc = dfa_compose(y, inc);

    ulong prev = dfa_shfl_up(inc, (ushort)1);
    ulong ex = (lane == 0u) ? DFA_IDENTITY_M : prev;
    ulong gtotal = dfa_shfl_lane(inc, (ushort)31);
    if (lane == 0u) s_groups[group] = gtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong gp = DFA_IDENTITY_M;
    for (uint g = 0u; g < group; g++) gp = dfa_compose(gp, s_groups[g]);
    ulong total = DFA_IDENTITY_M;
    for (uint g = 0u; g < 8u; g++) total = dfa_compose(total, s_groups[g]);
    if (gid < n) dst[gid] = dfa_compose(gp, ex);
    if (tid == 0u) block_sums[bid] = total;
}

kernel void k_add_block_prefix_dfa(device ulong* dst [[buffer(0)]],
                                   device const ulong* block_prefix [[buffer(1)]],
                                   constant uint& n [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]])
{
    if (gid >= n) return;
    uint bid = gid >> 8u;
    dst[gid] = dfa_compose(block_prefix[bid], dst[gid]);
}

// ============================================================
// Stable LSD Radix Sort (4-bit digits, 16 bins)
// ============================================================

// 256 threads/block, 1 element/thread. Computes per-block histogram and
// stable intra-block rank for each element's 4-bit digit (masked to the
// remaining end_bit on partial passes). Uses ballot+popcount instead of 16
// prefix sums.
kernel void k_radix_hist_rank(device const uint* keys [[buffer(0)]],
                              device uint* ranks [[buffer(1)]],
                              device uint* hist [[buffer(2)]],
                              constant uint& n [[buffer(3)]],
                              constant uint& shift [[buffer(4)]],
                              constant uint& mask [[buffer(5)]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint gid [[thread_position_in_grid]],
                              uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint s_hist[8 * 16];
    threadgroup uint s_goff[8 * 16];

    uint lane  = tid & 31u;
    uint group = tid >> 5u;
    bool active = (gid < n);
    uint key = active ? keys[gid] : 0u;
    uint digit = (key >> shift) & mask;
    uint rank_in_group = 0u;
    uint lane_mask = (1u << lane) - 1u;

    for (uint d = 0u; d < 16u; d++) {
        bool match = active && (digit == d);
        uint bm = static_cast<uint>(static_cast<simd_vote::vote_t>(simd_ballot(match)));
        if (match) rank_in_group = popcount(bm & lane_mask);
        if (lane == 31u) s_hist[group * 16u + d] = popcount(bm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        uint run = 0u;
        for (uint g = 0u; g < 8u; g++) {
            uint v = s_hist[g * 16u + tid];
            s_goff[g * 16u + tid] = run;
            run += v;
        }
        hist[bid * 16u + tid] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) ranks[gid] = s_goff[group * 16u + digit] + rank_in_group;
}

// 64-bit key variant for the wide structural-indexer key fallback.
kernel void k_radix_hist_rank_u64(device const ulong* keys [[buffer(0)]],
                                  device uint* ranks [[buffer(1)]],
                                  device uint* hist [[buffer(2)]],
                                  constant uint& n [[buffer(3)]],
                                  constant uint& shift [[buffer(4)]],
                                  constant uint& mask [[buffer(5)]],
                                  uint tid [[thread_position_in_threadgroup]],
                                  uint gid [[thread_position_in_grid]],
                                  uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint s_hist[8 * 16];
    threadgroup uint s_goff[8 * 16];

    uint lane  = tid & 31u;
    uint group = tid >> 5u;
    bool active = (gid < n);
    ulong key = active ? keys[gid] : 0UL;
    uint digit = (uint)((key >> shift) & (ulong)mask);
    uint rank_in_group = 0u;
    uint lane_mask = (1u << lane) - 1u;

    for (uint d = 0u; d < 16u; d++) {
        bool match = active && (digit == d);
        uint bm = static_cast<uint>(static_cast<simd_vote::vote_t>(simd_ballot(match)));
        if (match) rank_in_group = popcount(bm & lane_mask);
        if (lane == 31u) s_hist[group * 16u + d] = popcount(bm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        uint run = 0u;
        for (uint g = 0u; g < 8u; g++) {
            uint v = s_hist[g * 16u + tid];
            s_goff[g * 16u + tid] = run;
            run += v;
        }
        hist[bid * 16u + tid] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) ranks[gid] = s_goff[group * 16u + digit] + rank_in_group;
}

// Exclusive scan of each bin's block histogram across blocks (in place).
// Grid = 16 threadgroups, one per bin; 256 threads per group.
kernel void k_radix_scan_bins(device uint* hist [[buffer(0)]],
                              constant uint& num_blocks [[buffer(1)]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint bin [[threadgroup_position_in_grid]])
{
    threadgroup uint s_groups[8];
    uint lane  = tid & 31u;
    uint group = tid >> 5u;
    uint per = (num_blocks + 255u) >> 8u;
    if (per == 0u) per = 1u;
    uint start = tid * per;
    uint end = start + per;
    if (start > num_blocks) start = num_blocks;
    if (end > num_blocks) end = num_blocks;

    uint local = 0u;
    for (uint i = start; i < end; i++) local += hist[i * 16u + bin];

    uint ex = simd_prefix_exclusive_sum(local);
    uint gs = simd_sum(local);
    if (lane == 0u) s_groups[group] = gs;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gp = 0u;
    for (uint g = 0u; g < group; g++) gp += s_groups[g];
    uint run = gp + ex;
    for (uint i = start; i < end; i++) {
        uint v = hist[i * 16u + bin];
        hist[i * 16u + bin] = run;
        run += v;
    }
    if (tid == 0u) {
        uint total = 0u;
        for (uint g = 0u; g < 8u; g++) total += s_groups[g];
        hist[num_blocks * 16u + bin] = total;
    }
}

// Exclusive prefix sum of the 16 global bin totals.
kernel void k_radix_bin_offsets(device const uint* hist [[buffer(0)]],
                                device uint* bin_offsets [[buffer(1)]],
                                constant uint& num_blocks [[buffer(2)]],
                                uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0u) return;
    uint run = 0u;
    uint base = num_blocks * 16u;
    for (uint d = 0u; d < 16u; d++) {
        bin_offsets[d] = run;
        run += hist[base + d];
    }
}

kernel void k_radix_scatter_keys(device const uint* keys_in [[buffer(0)]],
                                 device const uint* ranks [[buffer(1)]],
                                 device const uint* hist [[buffer(2)]],
                                 device const uint* bin_offsets [[buffer(3)]],
                                 device uint* keys_out [[buffer(4)]],
                                 constant uint& n [[buffer(5)]],
                                 constant uint& shift [[buffer(6)]],
                                 constant uint& mask [[buffer(7)]],
                                 uint gid [[thread_position_in_grid]],
                                 uint bid [[threadgroup_position_in_grid]])
{
    if (gid >= n) return;
    uint key = keys_in[gid];
    uint digit = (key >> shift) & mask;
    uint pos = bin_offsets[digit] + hist[bid * 16u + digit] + ranks[gid];
    keys_out[pos] = key;
}

kernel void k_radix_scatter_pairs(device const uint* keys_in [[buffer(0)]],
                                  device const uint* vals_in [[buffer(1)]],
                                  device const uint* ranks [[buffer(2)]],
                                  device const uint* hist [[buffer(3)]],
                                  device const uint* bin_offsets [[buffer(4)]],
                                  device uint* keys_out [[buffer(5)]],
                                  device uint* vals_out [[buffer(6)]],
                                  constant uint& n [[buffer(7)]],
                                  constant uint& shift [[buffer(8)]],
                                  constant uint& mask [[buffer(9)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint bid [[threadgroup_position_in_grid]])
{
    if (gid >= n) return;
    uint key = keys_in[gid];
    uint digit = (key >> shift) & mask;
    uint pos = bin_offsets[digit] + hist[bid * 16u + digit] + ranks[gid];
    keys_out[pos] = key;
    vals_out[pos] = vals_in[gid];
}

kernel void k_radix_scatter_pairs_u64(device const ulong* keys_in [[buffer(0)]],
                                      device const uint* vals_in [[buffer(1)]],
                                      device const uint* ranks [[buffer(2)]],
                                      device const uint* hist [[buffer(3)]],
                                      device const uint* bin_offsets [[buffer(4)]],
                                      device ulong* keys_out [[buffer(5)]],
                                      device uint* vals_out [[buffer(6)]],
                                      constant uint& n [[buffer(7)]],
                                      constant uint& shift [[buffer(8)]],
                                      constant uint& mask [[buffer(9)]],
                                      uint gid [[thread_position_in_grid]],
                                      uint bid [[threadgroup_position_in_grid]])
{
    if (gid >= n) return;
    ulong key = keys_in[gid];
    uint digit = (uint)((key >> shift) & (ulong)mask);
    uint pos = bin_offsets[digit] + hist[bid * 16u + digit] + ranks[gid];
    keys_out[pos] = key;
    vals_out[pos] = vals_in[gid];
}
