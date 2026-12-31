#include <metal_stdlib>
#include "metal_common.metal"
#include "pp_common.metal"
#include "pp_exec_common.metal"

using namespace metal;

// ============================================================
// Pass 2: parallel per-chunk explicit-stack macro expander + gather
// ============================================================
// 1 GPU thread per PpChunk. All working buffers live in a per-chunk
// device scratch slice (no large thread-private arrays). Output is staged
// into a global unified buffer via an atomic aligned bump, then gathered
// into the compact preprocessed source stream with vectorized copies.

inline bool pp2_out_ensure(thread PpExecState& st, uint extra) {
    if (st.out_used + extra > st.out_cap) {
        st.overflow |= PP_EXEC_OVF_SCRATCH;
        return false;
    }
    return true;
}

inline void pp2_out_byte(thread PpExecState& st, uchar c) {
    if (st.out_used < st.out_cap) {
        st.out[st.out_used++] = c;
    } else {
        st.overflow |= PP_EXEC_OVF_SCRATCH;
    }
}

inline void pp2_out_bytes(thread PpExecState& st, device const uchar* src, uint n) {
    if (st.out_used + n > st.out_cap) {
        st.overflow |= PP_EXEC_OVF_SCRATCH;
        return;
    }
    for (uint i = 0; i < n; i++) st.out[st.out_used + i] = src[i];
    st.out_used += n;
}

kernel void k_pp_expand_chunks(
    device const uchar* vfs_slab [[buffer(0)]],
    constant MetalVfsParams& vp [[buffer(1)]],
    device const VfsMacroDef* vmd_defs [[buffer(2)]],
    device const VfsMacroParam* vmd_params [[buffer(3)]],
    device const uchar* vmd_text [[buffer(4)]],
    device const PpMacroVer* d_tu_vers [[buffer(5)]],
    device const ushort* d_tu_htab [[buffer(6)]],
    device const uint* d_tu_bloom [[buffer(7)]],
    device const PpChunk* d_chunks [[buffer(8)]],
    device uchar* d_scratch [[buffer(9)]],
    constant PpScratchLayout& layout [[buffer(10)]],
    device uchar* d_stage [[buffer(11)]],
    device uint* d_out_len [[buffer(12)]],
    device uint* d_stage_off [[buffer(13)]],
    device atomic_uint* ctrl [[buffer(14)]],
    constant PpPassParams& pp [[buffer(15)]],
    uint gid [[thread_position_in_grid]])
{
    uint num_workers = (pp.num_chunks < 512u) ? pp.num_chunks : 512u;
    if (gid >= num_workers) return;

    device uchar* base = d_scratch + (ulong)gid * (ulong)layout.stride;
    PpExecState st;
    st.tok = (device PpTok*)(base + layout.off_tok);
    st.tok_cap = layout.cap_tok;
    st.tok_used = 0u;
    st.cap_tok = (device PpTok*)(base + layout.off_cap);
    st.cap_cap = layout.cap_cap;
    st.cap_used = 0u;
    st.arena = (device uchar*)(base + layout.off_arena);
    st.arena_cap = layout.cap_arena;
    st.arena_used = 0u;
    st.hide = (device PpHideNode*)(base + layout.off_hide);
    st.hide_cap = layout.cap_hide;
    st.hide_used = 0u;
    st.frames = (device PpFrame*)(base + layout.off_frames);
    st.frame_cap = layout.cap_frames;
    st.frame_sp = 0u;
    st.invs = (device PpInv*)(base + layout.off_inv);
    st.inv_cap = layout.cap_inv;
    st.inv_sp = 0u;
    st.args = (device PpArg*)(base + layout.off_args);
    st.arg_cap = layout.cap_args;
    st.arg_sp = 0u;
    st.out = (device uchar*)(base + layout.off_out);
    st.out_cap = layout.cap_out;
    st.out_used = 0u;
    st.caps = (device uint*)(base + layout.off_caps);
    st.caps_cap = layout.cap_caps;
    st.cap_depth = 0u;

    st.vfs_data = vfs_slab;
    st.vmd_text = vmd_text;
    st.defs = vmd_defs;
    st.params = vmd_params;
    st.files = (device const VfsFileEntry*)(vfs_slab + vp.off_files);
    st.paths = (device const char*)(vfs_slab + vp.off_paths);
    st.vfs_hash = (device const VfsLookupSlot*)0;
    st.inc_off = (device const uint*)0;
    st.inc_len = (device const uint*)0;
    st.hash_cap = 0u;
    st.num_inc_dirs = 0u;
    st.num_files = vp.num_files;
    st.path_scratch = (device uchar*)0;
    st.path_scratch_cap = 0u;
    st.htab_cap = PP1_HTAB_CAP;
    st.max_vers = pp.max_vers_per_tu;

    while (true) {
        uint cid = atomic_fetch_add_explicit(ctrl + 2, 1u, memory_order_relaxed);
        if (cid >= pp.num_chunks) break;
        PpChunk c = d_chunks[cid];

        pp_reset_scratch(st);
        uint tu = c.tu_id;
        st.vers = d_tu_vers + (ulong)tu * (ulong)pp.max_vers_per_tu;
        st.htab = d_tu_htab + (ulong)tu * (ulong)PP1_HTAB_CAP;
        st.bloom = d_tu_bloom + (ulong)tu * (ulong)PP1_BLOOM_WORDS;
        st.epoch = c.epoch;
        st.cur_file_id = (c.file_id >= 0) ? (uint)c.file_id : 0u;
        st.defined_mode = 0u;
        st.token_mode = 0u;
        st.counter_val = 0u;
        st.overflow = 0u;
        st.err = 0u;
        st.pend_valid = 0u;
        st.pend_tok.off = 0u; st.pend_tok.len = 0u; st.pend_tok.hash = 0UL;
        st.pend_tok.line = 0u; st.pend_tok.hide_head = (ushort)PP_HIDE_EMPTY_M;
        st.pend_tok.kind = 0u; st.pend_tok.meta = 0u;
        st.pend_hide = (ushort)PP_HIDE_EMPTY_M;

        if ((c.flags & CHK_TU_END_M) != 0u) {
            pp2_out_byte(st, (uchar)0);
        } else if ((c.flags & CHK_PRAGMA_RAW_M) != 0u) {
            pp2_out_byte(st, (uchar)'\n');
            uint n = c.src_len;
            pp2_out_bytes(st, vfs_slab + c.src_off, n);
            if (n == 0u || vfs_slab[c.src_off + n - 1u] != '\n') {
                pp2_out_byte(st, (uchar)'\n');
            }
        } else if ((c.flags & CHK_RAW_COPY_SAFE_M) != 0u) {
            pp2_out_bytes(st, vfs_slab + c.src_off, c.src_len);
            pp2_out_byte(st, (uchar)'\n');
        } else {
            if (c.src_len > 0u) {
                pp_push_src_frame(st, 0u, c.src_off, c.src_len, c.line_start,
                                  (ushort)PP_HIDE_EMPTY_M);
                pp_run_expander(st);
            }
        }

        if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u) {
            atomic_fetch_or_explicit(ctrl + 1, PP_EXEC_OVF_SCRATCH, memory_order_relaxed);
            d_out_len[cid] = 0u;
            d_stage_off[cid] = 0u;
            break;
        }

        uint raw_len = st.out_used;
        if (raw_len == 0u) {
            d_out_len[cid] = 0u;
            d_stage_off[cid] = 0u;
            continue;
        }
        uint is_tu_end = ((c.flags & CHK_TU_END_M) != 0u) ? 1u : 0u;
        uint padded = (raw_len + 15u) & ~15u;
        uint soff = atomic_fetch_add_explicit(ctrl + 0, padded, memory_order_relaxed);
        if ((ulong)soff + (ulong)padded > (ulong)pp.stage_cap) {
            atomic_fetch_or_explicit(ctrl + 1, PP_EXEC_OVF_STAGE, memory_order_relaxed);
            d_out_len[cid] = 0u;
            d_stage_off[cid] = 0u;
            break;
        }
        // Coalesced 16-byte copy into staging + space-pad to 16-byte boundary.
        uint n16 = raw_len >> 4u;
        device const uint4* s16 = (device const uint4*)st.out;
        device uint4* d16 = (device uint4*)(d_stage + soff);
        for (uint k = 0; k < n16; k++) d16[k] = s16[k];
        device const uchar* sb = st.out;
        device uchar* db = d_stage + soff;
        for (uint k = n16 << 4u; k < raw_len; k++) db[k] = sb[k];
        for (uint k = raw_len; k < padded; k++) db[k] = (uchar)' ';
        d_out_len[cid] = (is_tu_end != 0u) ? 1u : padded;
        d_stage_off[cid] = soff;
    }
}

// ============================================================
// Coalesced gather: pack staged chunks into ts.src_buf
// ============================================================
kernel void k_pp_gather_chunks(
    device const uchar* d_stage [[buffer(0)]],
    device const uint* d_stage_off [[buffer(1)]],
    device const uint* d_out_len [[buffer(2)]],
    device const uint* d_out_off [[buffer(3)]],
    device uchar* dst_src [[buffer(4)]],
    constant uint& total_chunks [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= total_chunks) return;
    uint len = d_out_len[gid];
    if (len == 0u) return;
    uint soff = d_stage_off[gid];
    uint doff = d_out_off[gid];
    device const uchar* src = d_stage + soff;
    device uchar* dst = dst_src + doff;
    if (((soff | doff) & 15u) == 0u) {
        uint n16 = len >> 4u;
        device const uint4* s16 = (device const uint4*)src;
        device uint4* d16 = (device uint4*)dst;
        for (uint k = 0; k < n16; k++) d16[k] = s16[k];
        for (uint k = n16 << 4u; k < len; k++) dst[k] = src[k];
    } else if (((soff | doff) & 3u) == 0u) {
        uint n4 = len >> 2u;
        device const uint* s4 = (device const uint*)src;
        device uint* d4 = (device uint*)dst;
        for (uint k = 0; k < n4; k++) d4[k] = s4[k];
        for (uint k = n4 << 2u; k < len; k++) dst[k] = src[k];
    } else {
        for (uint k = 0; k < len; k++) dst[k] = src[k];
    }
}

// ============================================================
// Update per-TU pp_off / pp_len from gathered chunk offsets
// ============================================================
kernel void k_pp_update_tus(
    device const uint* d_out_off [[buffer(0)]],
    device const uint* d_tu_chunk_off [[buffer(1)]],
    device const uint* d_tu_nchunks [[buffer(2)]],
    device TuDesc* d_tus [[buffer(3)]],
    constant uint& num_tus [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= num_tus) return;
    uint cs = d_tu_chunk_off[gid];
    uint ce = cs + d_tu_nchunks[gid];
    uint off = d_out_off[cs];
    uint end = d_out_off[ce];
    d_tus[gid].pp_off = off;
    d_tus[gid].pp_len = end - off;
}
