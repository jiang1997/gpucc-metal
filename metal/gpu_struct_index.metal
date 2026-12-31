#include <metal_stdlib>
#include "metal_common.metal"
using namespace metal;

#define IDX_THREADS_M 256u
#define IDX_EPT_M     16u
#define IDX_TILE_M    4096u

// ============================================================
// Pass 1: vectorized 16-token/thread brace delta/count/EOF count
//         plus per-block relative prefix min/max depth
// ============================================================
kernel void k_idx_block_reduce(device const uchar* d_kind [[buffer(0)]],
                               constant uint& total_tokens [[buffer(1)]],
                               device int* d_blk_delta [[buffer(2)]],
                               device uint* d_blk_bcnt [[buffer(3)]],
                               device uint* d_blk_ecnt [[buffer(4)]],
                               device int* d_blk_min_rel [[buffer(5)]],
                               device int* d_blk_max_rel [[buffer(6)]],
                               uint tid [[thread_position_in_threadgroup]],
                               uint bid [[threadgroup_position_in_grid]])
{
    threadgroup int  s_delta[8];
    threadgroup uint s_bcnt[8];
    threadgroup uint s_ecnt[8];
    threadgroup int  s_min[8];
    threadgroup int  s_max[8];

    uint base = bid * IDX_TILE_M + tid * IDX_EPT_M;
    int  cur = 0;
    int  mn = 0;
    int  mx = 0;
    uint my_bcnt = 0u;
    uint my_eofs = 0u;

    if (base + IDX_EPT_M <= total_tokens) {
        uint4 v = reinterpret_cast<device const uint4*>(d_kind + base)[0];
        uint w[4] = { v.x, v.y, v.z, v.w };
        for (int wi = 0; wi < 4; wi++) {
            uint word = w[wi];
            for (int b = 0; b < 4; b++) {
                uchar k = (uchar)(word >> (b * 8));
                if (k == TK_LBRACE) {
                    cur++; my_bcnt++;
                    mn = min(mn, cur); mx = max(mx, cur);
                } else if (k == TK_RBRACE) {
                    cur--; my_bcnt++;
                    mn = min(mn, cur); mx = max(mx, cur);
                } else if (k == TK_EOF) {
                    my_eofs++;
                }
            }
        }
    } else if (base < total_tokens) {
        uint lim = total_tokens - base;
        for (uint b = 0u; b < lim; b++) {
            uchar k = d_kind[base + b];
            if (k == TK_LBRACE) {
                cur++; my_bcnt++;
                mn = min(mn, cur); mx = max(mx, cur);
            } else if (k == TK_RBRACE) {
                cur--; my_bcnt++;
                mn = min(mn, cur); mx = max(mx, cur);
            } else if (k == TK_EOF) {
                my_eofs++;
            }
        }
    }
    int my_delta = cur;

    uint lane  = tid & 31u;
    uint group = tid >> 5u;
    int  lane_d_ex = (int)simd_prefix_exclusive_sum((uint)my_delta);
    int  dsum = (int)simd_sum((uint)my_delta);
    uint bsum = simd_sum(my_bcnt);
    uint esum = simd_sum(my_eofs);
    if (lane == 0u) {
        s_delta[group] = dsum;
        s_bcnt[group]  = bsum;
        s_ecnt[group]  = esum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int  d_gp = 0;
    for (uint g = 0u; g < group; g++) d_gp += s_delta[g];
    int  t_off = d_gp + lane_d_ex;
    int  lmin = t_off + mn;
    int  lmax = t_off + mx;
    for (uint offs = 16u; offs > 0u; offs >>= 1u) {
        int omin = simd_shuffle_xor(lmin, (ushort)offs);
        int omax = simd_shuffle_xor(lmax, (ushort)offs);
        lmin = min(lmin, omin);
        lmax = max(lmax, omax);
    }
    if (lane == 0u) {
        s_min[group] = lmin;
        s_max[group] = lmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        int td = 0;
        uint tb = 0u;
        uint te = 0u;
        int tmin = 0;
        int tmax = 0;
        for (uint g = 0u; g < 8u; g++) {
            td += s_delta[g];
            tb += s_bcnt[g];
            te += s_ecnt[g];
            tmin = min(tmin, s_min[g]);
            tmax = max(tmax, s_max[g]);
        }
        d_blk_delta[bid]   = td;
        d_blk_bcnt[bid]    = tb;
        d_blk_ecnt[bid]    = te;
        d_blk_min_rel[bid] = tmin;
        d_blk_max_rel[bid] = tmax;
    }
}

// ============================================================
// Global raw brace-depth range (for fast 16-bit vs wide 64-bit key path)
// ============================================================
kernel void k_idx_depth_minmax(device const int* d_blk_delta_pre [[buffer(0)]],
                               device const int* d_blk_min_rel [[buffer(1)]],
                               device const int* d_blk_max_rel [[buffer(2)]],
                               constant uint& num_blocks [[buffer(3)]],
                               device int* d_minmax [[buffer(4)]],
                               uint gid [[thread_position_in_grid]])
{
    if (gid != 0u) return;
    int gmin = 0;
    int gmax = 0;
    for (uint b = 0u; b < num_blocks; b++) {
        int base_d = d_blk_delta_pre[b];
        int lo = base_d + d_blk_min_rel[b];
        int hi = base_d + d_blk_max_rel[b];
        gmin = min(gmin, lo);
        gmax = max(gmax, hi);
    }
    d_minmax[0] = gmin;
    d_minmax[1] = gmax;
}

// ============================================================
// Emit EOF token indices in strictly ascending order (no radix sort!)
// ============================================================
kernel void k_idx_emit_eofs(device const uchar* d_kind [[buffer(0)]],
                            constant uint& total_tokens [[buffer(1)]],
                            device const uint* d_blk_ecnt_pre [[buffer(2)]],
                            device uint* d_eof_idx [[buffer(3)]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint s_e[8];

    uint block_base = bid * IDX_TILE_M;
    if (block_base >= total_tokens) return;
    uint block_end = block_base + IDX_TILE_M;
    if (block_end > total_tokens) block_end = total_tokens;

    uint tbase = block_base + tid * IDX_EPT_M;
    uint tcnt = 0u;
    uint my_eofs = 0u;
    if (tbase + IDX_EPT_M <= total_tokens) {
        tcnt = IDX_EPT_M;
        uint4 v = reinterpret_cast<device const uint4*>(d_kind + tbase)[0];
        uint w[4] = { v.x, v.y, v.z, v.w };
        for (int wi = 0; wi < 4; wi++) {
            uint word = w[wi];
            for (int b = 0; b < 4; b++) {
                if ((uchar)(word >> (b * 8)) == TK_EOF) my_eofs++;
            }
        }
    } else if (tbase < total_tokens) {
        tcnt = total_tokens - tbase;
        for (uint b = 0u; b < tcnt; b++) {
            if (d_kind[tbase + b] == TK_EOF) my_eofs++;
        }
    }

    uint lane  = tid & 31u;
    uint group = tid >> 5u;
    uint ex = simd_prefix_exclusive_sum(my_eofs);
    uint gs = simd_sum(my_eofs);
    if (lane == 0u) s_e[group] = gs;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gp = 0u;
    for (uint g = 0u; g < group; g++) gp += s_e[g];
    uint pos = d_blk_ecnt_pre[bid] + gp + ex;

    if (tcnt > 0u && my_eofs > 0u) {
        for (uint b = 0u; b < tcnt; b++) {
            if (d_kind[tbase + b] == TK_EOF) d_eof_idx[pos++] = tbase + b;
        }
    }
    (void)block_end;
}

// ============================================================
// Middle: fill TuDesc tok_start/tok_count + TU base depths
// ============================================================
kernel void k_idx_fill_tu_and_base_depth(device const uint* d_eof_idx [[buffer(0)]],
                                         constant uint& total_eofs [[buffer(1)]],
                                         constant uint& num_tus [[buffer(2)]],
                                         constant uint& total_tokens [[buffer(3)]],
                                         device const uchar* d_kind [[buffer(4)]],
                                         device const int* d_blk_delta_pre [[buffer(5)]],
                                         device TuDesc* d_tus [[buffer(6)]],
                                         device int* d_tu_base_depth [[buffer(7)]],
                                         uint gid [[thread_position_in_grid]])
{
    if (gid >= num_tus) return;
    if (gid >= total_eofs) {
        // No matching EOF (or total_eofs == 0): never read stale scratch.
        d_tus[gid].tok_start = total_tokens;
        d_tus[gid].tok_count = 0u;
        d_tu_base_depth[gid] = 0;
        return;
    }
    uint start = (gid == 0u) ? 0u : (d_eof_idx[gid - 1u] + 1u);
    uint end   = d_eof_idx[gid];
    d_tus[gid].tok_start = start;
    d_tus[gid].tok_count = (end >= start) ? (end - start + 1u) : 0u;

    int d = 0;
    if (start < total_tokens) {
        uint bid = start >> 12u;
        d = d_blk_delta_pre[bid];
        uint b0 = bid << 12u;
        for (uint i = b0; i < start; i++) {
            uchar k = d_kind[i];
            if (k == TK_LBRACE) d++;
            else if (k == TK_RBRACE) d--;
        }
    }
    d_tu_base_depth[gid] = d;
}

// ============================================================
// Pass 2: fused uint4 depth emit + d_match init + brace key/val compaction
// Fast path: 32-bit key = (tu << 16) | ((kd + 32768) & 0xFFFF)
// Wide path: 64-bit key = (tu << 32) | (uint32_t)(kd + 0x40000000)
// ============================================================
kernel void k_idx_fused_emit(device const uchar* d_kind [[buffer(0)]],
                             constant uint& total_tokens [[buffer(1)]],
                             device const uint* d_eof_idx [[buffer(2)]],
                             constant uint& total_eofs [[buffer(3)]],
                             constant uint& num_tus [[buffer(4)]],
                             device const int* d_blk_delta_pre [[buffer(5)]],
                             device const uint* d_blk_bcnt_pre [[buffer(6)]],
                             device const int* d_tu_base_depth [[buffer(7)]],
                             device int* d_depth [[buffer(8)]],
                             device uint* d_match [[buffer(9)]],
                             device uint* d_keys_in [[buffer(10)]],
                             device uint* d_vals_in [[buffer(11)]],
                             device ulong* d_keys64_in [[buffer(12)]],
                             constant uint& use_u64 [[buffer(13)]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint bid [[threadgroup_position_in_grid]])
{
    threadgroup int  s_depth[IDX_TILE_M];
    threadgroup int  s_scan_d[8];
    threadgroup uint s_scan_b[8];
    threadgroup uint s_scan_e[8];
    threadgroup uint s_tu0;
    threadgroup uint s_has_eof;
    threadgroup int  s_blk_d0;
    threadgroup uint s_blk_b0;
    threadgroup int  s_tu_bdepth0;

    uint block_base = bid * IDX_TILE_M;
    if (block_base >= total_tokens) return;
    uint block_end = block_base + IDX_TILE_M;
    if (block_end > total_tokens) block_end = total_tokens;
    uint block_len = block_end - block_base;

    if (tid == 0u) {
        uint lo = 0u, hi = total_eofs;
        while (lo < hi) {
            uint mid = (lo + hi) >> 1u;
            if (d_eof_idx[mid] < block_base) lo = mid + 1u;
            else hi = mid;
        }
        s_tu0 = lo;
        s_has_eof = (lo < total_eofs && d_eof_idx[lo] < block_end) ? 1u : 0u;
        s_blk_d0 = d_blk_delta_pre[bid];
        s_blk_b0 = d_blk_bcnt_pre[bid];
        s_tu_bdepth0 = (lo < num_tus) ? d_tu_base_depth[lo] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tbase = block_base + tid * IDX_EPT_M;
    uchar ks[IDX_EPT_M];
    uint tcnt = 0u;
    int  my_delta = 0;
    uint my_bcnt = 0u;
    uint my_eofs = 0u;

    if (tbase + IDX_EPT_M <= total_tokens) {
        tcnt = IDX_EPT_M;
        uint4 v = reinterpret_cast<device const uint4*>(d_kind + tbase)[0];
        uint w[4] = { v.x, v.y, v.z, v.w };
        for (int wi = 0; wi < 4; wi++) {
            uint word = w[wi];
            for (int b = 0; b < 4; b++) {
                uchar k = (uchar)(word >> (b * 8));
                ks[wi * 4 + b] = k;
                if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
                else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
                else if (k == TK_EOF) { my_eofs++; }
            }
        }
    } else if (tbase < total_tokens) {
        tcnt = total_tokens - tbase;
        for (uint b = 0u; b < tcnt; b++) {
            uchar k = d_kind[tbase + b];
            ks[b] = k;
            if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
            else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
            else if (k == TK_EOF) { my_eofs++; }
        }
    }

    uint lane  = tid & 31u;
    uint group = tid >> 5u;
    uint d_ex  = simd_prefix_exclusive_sum((uint)my_delta);
    uint d_gs  = simd_sum((uint)my_delta);
    uint b_ex  = simd_prefix_exclusive_sum(my_bcnt);
    uint b_gs  = simd_sum(my_bcnt);
    uint e_ex  = simd_prefix_exclusive_sum(my_eofs);
    uint e_gs  = simd_sum(my_eofs);
    if (lane == 0u) {
        s_scan_d[group] = (int)d_gs;
        s_scan_b[group] = b_gs;
        s_scan_e[group] = e_gs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int  d_gp = 0;
    uint b_gp = 0u;
    uint e_gp = 0u;
    for (uint g = 0u; g < group; g++) {
        d_gp += s_scan_d[g];
        b_gp += s_scan_b[g];
        e_gp += s_scan_e[g];
    }
    int  t_d_off = d_gp + (int)d_ex;
    uint t_b_off = b_gp + b_ex;
    uint t_e_off = e_gp + e_ex;

    uint has_eof = s_has_eof;
    int  raw_d   = s_blk_d0 + t_d_off;
    uint bpos    = s_blk_b0 + t_b_off;
    uint cur_tu  = s_tu0 + t_e_off;
    int  tu_bd   = has_eof ? ((cur_tu < num_tus) ? d_tu_base_depth[cur_tu] : 0) : s_tu_bdepth0;
    uint lbase   = tid * IDX_EPT_M;

    for (uint b = 0u; b < tcnt; b++) {
        uchar k = ks[b];
        int norm_d = raw_d - tu_bd;
        s_depth[lbase + b] = norm_d;
        if (k == TK_LBRACE || k == TK_RBRACE) {
            int kd = (k == TK_RBRACE) ? (norm_d - 1) : norm_d;
            if (use_u64 != 0u) {
                d_keys64_in[bpos] = ((ulong)cur_tu << 32) | (ulong)(uint)(kd + 0x40000000);
            } else {
                d_keys_in[bpos] = (cur_tu << 16) | ((uint)(kd + 32768) & 0xFFFFu);
            }
            d_vals_in[bpos] = tbase + b;
            bpos++;
            raw_d += (k == TK_LBRACE) ? 1 : -1;
        } else if (k == TK_EOF && has_eof) {
            cur_tu++;
            tu_bd = (cur_tu < num_tus) ? d_tu_base_depth[cur_tu] : 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n4 = block_len >> 2u;
    device int4*  gd4 = reinterpret_cast<device int4*>(d_depth + block_base);
    device uint4* gm4 = reinterpret_cast<device uint4*>(d_match + block_base);
    uint4 ff4 = uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    for (uint i = tid; i < n4; i += IDX_THREADS_M) {
        int4 dv = int4(s_depth[i * 4u + 0u], s_depth[i * 4u + 1u],
                       s_depth[i * 4u + 2u], s_depth[i * 4u + 3u]);
        gd4[i] = dv;
        gm4[i] = ff4;
    }
    for (uint i = (n4 << 2u) + tid; i < block_len; i += IDX_THREADS_M) {
        d_depth[block_base + i] = s_depth[i];
        d_match[block_base + i] = 0xFFFFFFFFu;
    }
}

// ============================================================
// Pass 3: link matched braces from stable sorted key/val pairs
// ============================================================
kernel void k_link_matched_braces(device const uint* d_sorted_keys [[buffer(0)]],
                                  device const uint* d_sorted_vals [[buffer(1)]],
                                  constant uint& num_braces [[buffer(2)]],
                                  device const uchar* d_kind [[buffer(3)]],
                                  device uint* d_match [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]])
{
    if (gid + 1u >= num_braces) return;
    if (d_sorted_keys[gid] == d_sorted_keys[gid + 1u]) {
        uint a = d_sorted_vals[gid];
        uint b = d_sorted_vals[gid + 1u];
        if (d_kind[a] == TK_LBRACE && d_kind[b] == TK_RBRACE) {
            d_match[a] = b;
            d_match[b] = a;
        }
    }
}

kernel void k_link_matched_braces_u64(device const ulong* d_sorted_keys [[buffer(0)]],
                                      device const uint* d_sorted_vals [[buffer(1)]],
                                      constant uint& num_braces [[buffer(2)]],
                                      device const uchar* d_kind [[buffer(3)]],
                                      device uint* d_match [[buffer(4)]],
                                      uint gid [[thread_position_in_grid]])
{
    if (gid + 1u >= num_braces) return;
    if (d_sorted_keys[gid] == d_sorted_keys[gid + 1u]) {
        uint a = d_sorted_vals[gid];
        uint b = d_sorted_vals[gid + 1u];
        if (d_kind[a] == TK_LBRACE && d_kind[b] == TK_RBRACE) {
            d_match[a] = b;
            d_match[b] = a;
        }
    }
}
