#ifdef __METAL_VERSION__
#include <metal_stdlib>
#endif
#include "metal_common.metal"
#include "pp_common.metal"
#include "pp_exec_common.metal"

#ifdef __METAL_VERSION__
using namespace metal;
#endif

// ============================================================
// Pass 2: parallel per-chunk explicit-stack macro expander + gather
// ============================================================
// 1 thread per PpChunk. All working buffers live in a per-chunk
// device scratch slice (no large thread-private arrays). Output is staged
// into a global unified buffer via an atomic aligned bump, then gathered
// into the compact preprocessed source stream with vectorized copies.
// Unmodified chunks (no macros/comments/splices) bypass staging entirely and
// are gathered directly from the VFS slab via a high-bit descriptor tag.
//
// The per-item helpers below are compiled verbatim by BOTH the Metal GPU
// compiler and the host C++17 CPU UMA path (via msl_host_compat.h), so the
// GPU and CPU implementations stay a single source of truth.

inline bool pp2_out_ensure(thread PpExecState& st, uint extra) {
    if (st.out_used + extra > st.out_cap) {
        st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 23);
        return false;
    }
    return true;
}

inline void pp2_out_byte(thread PpExecState& st, uchar c) {
    if (st.out_used < st.out_cap) {
        st.out[st.out_used++] = c;
    } else {
        st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 24);
    }
}

// Copy n bytes from base[off..off+n) into st.out with vectorized 16B/4B
// chunks when source/destination offsets are suitably aligned.
inline void pp2_out_bytes(thread PpExecState& st, device const uchar* base, uint off, uint n) {
    if (st.out_used + n > st.out_cap) {
        st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 25);
        return;
    }
    device uchar* dst = st.out + st.out_used;
    device const uchar* src = base + off;
#ifdef __METAL_VERSION__
    if (n >= 16u && ((st.out_used | off) & 15u) == 0u) {
        uint n16 = n >> 4u;
        device const uint4* s16 = (device const uint4*)src;
        device uint4* d16 = (device uint4*)dst;
        for (uint k = 0; k < n16; k++) d16[k] = s16[k];
        for (uint k = n16 << 4u; k < n; k++) dst[k] = src[k];
    } else if (n >= 4u && ((st.out_used | off) & 3u) == 0u) {
        uint n4 = n >> 2u;
        device const uint* s4 = (device const uint*)src;
        device uint* d4 = (device uint*)dst;
        for (uint k = 0; k < n4; k++) d4[k] = s4[k];
        for (uint k = n4 << 2u; k < n; k++) dst[k] = src[k];
    } else {
        for (uint k = 0; k < n; k++) dst[k] = src[k];
    }
#else
    std::memcpy(dst, src, (size_t)n);
#endif
    st.out_used += n;
}

// Flush raw source bytes [run_start..p) into st.out and advance run_start.
inline void pp2_flush_raw(thread PpExecState& st, device const uchar* slab,
                          uint& run_start, uint p, bool& modified) {
    if (p > run_start) {
        pp2_out_bytes(st, slab, run_start, p - run_start);
    }
    modified = true;
    run_start = p;
}

// Scan a string/character literal body starting at its opening quote `p`.
// Handles escapes and `\\\n` line splices (flushing + removing the splice so
// materialized output matches C99 phase 2).
inline void pp2_scan_literal(thread PpExecState& st, device const uchar* slab, uint end,
                             uint& p, uint& ln, uint& run_start, bool& modified, uchar quote) {
    p++; // past opening quote
    while (p < end) {
        uint adv;
        if (pp_splice_at(slab, p, end, adv)) {
            pp2_flush_raw(st, slab, run_start, p, modified);
            p += adv;
            ln++;
            run_start = p;
            continue;
        }
        uchar ch = slab[p];
        if (ch == quote) { p++; break; }
        if (ch == '\n') { break; }
        if (ch == '\\') {
            p++;
            if (p < end) {
                uint adv2;
                if (pp_splice_at(slab, p, end, adv2)) {
                    pp2_flush_raw(st, slab, run_start, p, modified);
                    p += adv2;
                    ln++;
                    run_start = p;
                    continue;
                }
                p++;
            }
            continue;
        }
        p++;
    }
}

// Publish recorded dependencies for a representative chunk into the global
// dependency pool. Returns nothing; d_rep_meta[rep_slot] always written.
inline void pp2_publish_rep_deps(thread PpExecState& st, uint rep_slot,
                                 device PpRepMeta* d_rep_meta,
                                 device PpDepRec* d_dep_pool,
                                 device atomic_uint* ctrl,
                                 constant PpPassParams& pp)
{
    if (rep_slot == PP2_REP_NONE_M) return;
    PpRepMeta meta;
    meta._pad = 0u;
    if (st.dep_uncacheable != 0u) {
        meta.dep_off = 0u;
        meta.dep_count = 0u;
        meta.uncacheable = st.dep_uncacheable;
    } else if (st.dep_used == 0u) {
        meta.dep_off = 0u;
        meta.dep_count = 0u;
        meta.uncacheable = 0u;
    } else {
        uint doff = atomic_fetch_add_explicit(ctrl + 3, st.dep_used, memory_order_relaxed);
        if ((ulong)doff + (ulong)st.dep_used > (ulong)pp.dep_pool_cap) {
            meta.dep_off = 0u;
            meta.dep_count = 0u;
            meta.uncacheable = 16u;
        } else {
            for (uint k = 0u; k < st.dep_used; k++) {
                d_dep_pool[doff + k] = st.dep_tab[st.dep_idx[k]];
            }
            meta.dep_off = doff;
            meta.dep_count = st.dep_used;
            meta.uncacheable = 0u;
        }
    }
    d_rep_meta[rep_slot] = meta;
}

// ============================================================
// Per-worker scratch initialization (called once per worker thread)
// ============================================================
inline void pp2_init_worker_state(thread PpExecState& st,
                                  device uchar* base,
                                  constant PpScratchLayout& layout,
                                  device const uchar* vfs_slab,
                                  constant MetalVfsParams& vp,
                                  device const VfsMacroDef* vmd_defs,
                                  device const VfsMacroParam* vmd_params,
                                  device const uchar* vmd_text,
                                  constant PpPassParams& pp)
{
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

    st.dep_tab = (layout.off_dep_tab != 0u)
        ? (device PpDepRec*)(base + layout.off_dep_tab)
        : (device PpDepRec*)0;
    st.dep_idx = (layout.off_dep_idx != 0u)
        ? (device ushort*)(base + layout.off_dep_idx)
        : (device ushort*)0;
    st.dep_used = 0u;
    st.dep_recording = 0u;
    st.dep_uncacheable = 0u;
    if (layout.off_dep_tab != 0u) {
        // Scratch memory may be dirty from earlier passes: clear the table
        // once per worker thread before the work loop.
        PpDepRec z;
        z.name_hash = 0UL;
        z.def_id = 0;
        z.pad = 0u;
        for (uint di = 0u; di < PP2_DEP_HASH_SLOTS; di++) st.dep_tab[di] = z;
    }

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
}

// ============================================================
// Per-chunk expansion body (shared by GPU kernel and CPU runner)
// ============================================================
// Returns false when the worker loop must stop (fatal error or stage
// capacity overflow); returns true when the next work item may be claimed.
inline bool pp2_expand_one_chunk(thread PpExecState& st,
                                 device const uchar* vfs_slab,
                                 device const PpChunk* d_chunks,
                                 device const PpMacroVer* d_tu_vers,
                                 device const ushort* d_tu_htab,
                                 device const uint* d_tu_bloom,
                                 device uchar* d_stage,
                                 device uint* d_out_len,
                                 device uint* d_stage_off,
                                 device atomic_uint* ctrl,
                                 constant PpPassParams& pp,
                                 device const uint* d_cid_to_rep_slot,
                                 device PpRepMeta* d_rep_meta,
                                 device PpDepRec* d_dep_pool,
                                 uint cid)
{
    PpChunk c = d_chunks[cid];

    // Reset only the touched dependency hash slots from the previous chunk.
    for (uint k = 0u; k < st.dep_used; k++) {
        st.dep_tab[st.dep_idx[k]].pad = 0u;
    }
    st.dep_used = 0u;
    st.dep_uncacheable = 0u;
    uint rep_slot = PP2_REP_NONE_M;
    if (pp.num_followers > 0u) rep_slot = d_cid_to_rep_slot[cid];
    st.dep_recording = (rep_slot != PP2_REP_NONE_M) ? 1u : 0u;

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
        pp2_out_bytes(st, vfs_slab, c.src_off, n);
        if (n == 0u || vfs_slab[c.src_off + n - 1u] != '\n') {
            pp2_out_byte(st, (uchar)'\n');
        }
    } else if ((c.flags & CHK_RAW_COPY_SAFE_M) != 0u) {
        pp2_out_bytes(st, vfs_slab, c.src_off, c.src_len);
        pp2_out_byte(st, (uchar)'\n');
    } else {
        if (c.src_len > 0u) {
            // ------------------------------------------------------------
            // Register-resident raw fast scanner. Only macro/builtin hits
            // and splices/comments/literal-splices touch st.out or the
            // explicit-stack expander; plain C code advances p in
            // registers with zero device frame/out traffic.
            // ------------------------------------------------------------
            uint p = c.src_off;
            uint end = c.src_off + c.src_len;
            uint ln = c.line_start;
            uint run_start = p;
            bool modified = false;
            bool fatal = false;

            while (p < end) {
                uchar ch = vfs_slab[p];
                if (ch == '\\') {
                    uint adv;
                    if (pp_splice_at(vfs_slab, p, end, adv)) {
                        pp2_flush_raw(st, vfs_slab, run_start, p, modified);
                        p += adv;
                        ln++;
                        run_start = p;
                    } else {
                        p++;
                    }
                    if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u) { fatal = true; break; }
                    continue;
                }
                if (ch == '/') {
                    if (p + 1u < end) {
                        uchar nx = vfs_slab[p + 1u];
                        if (nx == '/' || nx == '*') {
                            pp2_flush_raw(st, vfs_slab, run_start, p, modified);
                            pp2_out_byte(st, (uchar)' ');
                            if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u) { fatal = true; break; }
                            if (nx == '/') {
                                p += 2u;
                                while (p < end) {
                                    uint adv;
                                    if (pp_splice_at(vfs_slab, p, end, adv)) {
                                        p += adv; ln++; continue;
                                    }
                                    if (vfs_slab[p] == '\n') break;
                                    p++;
                                }
                                // Leave '\n' for the raw scanner.
                                run_start = p;
                            } else {
                                p += 2u;
                                while (p < end) {
                                    uint adv;
                                    if (pp_splice_at(vfs_slab, p, end, adv)) {
                                        p += adv; ln++; continue;
                                    }
                                    uchar c2 = vfs_slab[p];
                                    if (c2 == '*' && p + 1u < end && vfs_slab[p + 1u] == '/') {
                                        p += 2u; break;
                                    }
                                    if (c2 == '\n') ln++;
                                    p++;
                                }
                                run_start = p;
                            }
                            continue;
                        }
                    }
                    p++;
                    continue;
                }
                if (ch == '\n') {
                    ln++;
                    p++;
                    continue;
                }
                if (ch == '"' || ch == '\'') {
                    pp2_scan_literal(st, vfs_slab, end, p, ln, run_start, modified, ch);
                    if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u) { fatal = true; break; }
                    continue;
                }
                // Scan pp-numbers as a unit so integer/float suffixes like `1UL`, `0x1ULL`,
                // `1e5` are never mistakenly split when `UL`/`ULL` is also a macro name!
                if (pp_is_digit(ch) || (ch == '.' && p + 1u < end && pp_is_digit(vfs_slab[p + 1u]))) {
                    p++;
                    bool exp_sign = false;
                    while (p < end) {
                        uchar nc = vfs_slab[p];
                        if (pp_is_ident_cont(nc)) {
                            exp_sign = (nc == 'e' || nc == 'E' || nc == 'p' || nc == 'P');
                            p++; continue;
                        }
                        if (nc == '.') { exp_sign = false; p++; continue; }
                        if (exp_sign && (nc == '+' || nc == '-')) { exp_sign = false; p++; continue; }
                        break;
                    }
                    continue;
                }
                if (pp_is_ident_start(ch)) {
                    uint id_start = p;
                    ulong h = 14695981039346656037UL;
                    while (p < end) {
                        uchar cc = vfs_slab[p];
                        if (!pp_is_ident_cont(cc)) break;
                        h ^= (ulong)cc;
                        h *= 1099511628211UL;
                        p++;
                    }
                    if (h == 0UL) h = 1UL;
                    uint id_len = p - id_start;

                    // String/char literal prefix (L/u/U/u8) is not a macro.
                    if (p < end && (vfs_slab[p] == '"' || vfs_slab[p] == '\'')) {
                        uchar c0 = vfs_slab[id_start];
                        bool pref = (id_len == 1u &&
                                     (c0 == 'L' || c0 == 'u' || c0 == 'U')) ||
                                    (id_len == 2u && c0 == 'u' &&
                                     vfs_slab[id_start + 1u] == '8');
                        if (pref) {
                            pp2_scan_literal(st, vfs_slab, end, p, ln,
                                             run_start, modified, vfs_slab[p]);
                            if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u) {
                                fatal = true; break;
                            }
                            continue;
                        }
                    }

                    // Possible splice inside/after identifier: use expander
                    // for this token so materialization matches the lexer.
                    bool force_expand = (p < end && vfs_slab[p] == '\\');
                    if (!force_expand) {
                        bool bloom_hit = pp_bloom_test_tu(st.bloom, h);
                        bool maybe_bi = (id_len >= 8u &&
                                         vfs_slab[id_start] == '_' &&
                                         vfs_slab[id_start + 1u] == '_');
                        if (!bloom_hit) pp_record_dep(st, h, -1);
                        if (!bloom_hit && !maybe_bi) continue;
                        int def_id = -1;
                        if (bloom_hit) {
                            def_id = pp_lookup_active_nobloom(st, vfs_slab + id_start, id_len, h);
                            pp_record_dep(st, h, def_id);
                        }
                        bool is_bi = maybe_bi &&
                            pp_is_builtin_defined_name(vfs_slab + id_start, id_len);
                        if (def_id < 0 && !is_bi) continue;
                    }

                    // Actual active macro / builtin (or splice) hit.
                    pp2_flush_raw(st, vfs_slab, run_start, id_start, modified);
                    run_start = id_start;
                    if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u) { fatal = true; break; }
                    if (st.out_used > 0u) {
                        uchar last = st.out[st.out_used - 1u];
                        if (!pp_is_space(last)) {
                            pp2_out_byte(st, (uchar)' ');
                            if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u) {
                                fatal = true; break;
                            }
                        }
                    }
                    pp_push_src_frame(st, 0u, id_start, end - id_start, ln,
                                      (ushort)PP_HIDE_EMPTY_M);
                    if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u) { fatal = true; break; }

                    uint steps = 0u;
                    uint prev_fsp = st.frame_sp;
                    while (st.frame_sp > 0u) {
                        if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u || st.err != 0u) {
                            fatal = true; break;
                        }
                        if (steps > 0u && st.frame_sp == 1u &&
                            st.frames[0].kind == (uchar)PF_SRC_M &&
                            st.cap_depth == 0u && st.pend_valid == 0u &&
                            st.inv_sp == 0u) {
                            break;
                        }
                        if (st.frame_sp < prev_fsp) pp_reclaim_pools(st);
                        prev_fsp = st.frame_sp;
                        uint idx = st.frame_sp - 1u;
                        if (st.frames[idx].kind == (uchar)PF_CONT_M) {
                            pp_handle_cont(st);
                            steps++;
                            continue;
                        }
                        PpTok t; ushort fh;
                        if (!pp_pop_next_token(st, t, fh)) { steps++; continue; }
                        pp_process_token(st, t, fh);
                        steps++;
                    }
                    if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u || st.err != 0u) {
                        fatal = true; break;
                    }
                    if (st.frame_sp == 0u) {
                        p = end;
                        run_start = end;
                        break;
                    }
                    p = st.frames[0].pos;
                    ln = st.frames[0].line;
                    st.frame_sp = 0u;
                    st.tok_used = 0u;
                    st.cap_used = 0u;
                    st.arena_used = 0u;
                    st.hide_used = 0u;
                    st.inv_sp = 0u;
                    st.arg_sp = 0u;
                    st.cap_depth = 0u;
                    st.pend_valid = 0u;
                    run_start = p;
                    if (st.out_used > 0u && p < end && !pp_is_space(vfs_slab[p])) {
                        pp2_out_byte(st, (uchar)' ');
                        if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u) {
                            fatal = true; break;
                        }
                    }
                    continue;
                }
                // Ordinary non-special byte: advance in register only.
                p++;
            }

            if (!fatal) {
                // Zero-stage direct-VFS fast path: whole normal chunk is
                // unmodified and newline-terminated -> no st.out, no stage
                // bump, gather reads straight from vfs_slab.
                if (!modified && st.out_used == 0u && run_start == c.src_off &&
                    (c.src_off & 0x80000000u) == 0u &&
                    vfs_slab[c.src_off + c.src_len - 1u] == (uchar)'\n') {
                    d_out_len[cid] = c.src_len;
                    d_stage_off[cid] = 0x80000000u | c.src_off;
                    pp2_publish_rep_deps(st, rep_slot, d_rep_meta, d_dep_pool, ctrl, pp);
                    return true;
                }
                if (run_start < end) {
                    pp2_out_bytes(st, vfs_slab, run_start, end - run_start);
                }
            }
        }
    }

    if (st.err != 0u) {
        atomic_fetch_or_explicit(ctrl + 1, PP_EXEC_OVF_ERR, memory_order_relaxed);
        d_out_len[cid] = 0u;
        d_stage_off[cid] = 0u;
        return false;
    }
    if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u) {
        atomic_fetch_or_explicit(ctrl + 1, st.overflow, memory_order_relaxed);
        d_out_len[cid] = PP2_OUT_RETRY;
        d_stage_off[cid] = 0u;
        return true;
    }

    uint raw_len = st.out_used;
    if (raw_len == 0u) {
        d_out_len[cid] = 0u;
        d_stage_off[cid] = 0u;
        pp2_publish_rep_deps(st, rep_slot, d_rep_meta, d_dep_pool, ctrl, pp);
        return true;
    }
    uint is_tu_end = ((c.flags & CHK_TU_END_M) != 0u) ? 1u : 0u;
    uint padded = (raw_len + 15u) & ~15u;
    uint soff = atomic_fetch_add_explicit(ctrl + 0, padded, memory_order_relaxed);
    if ((ulong)soff + (ulong)padded > (ulong)pp.stage_cap) {
        atomic_fetch_or_explicit(ctrl + 1, PP_EXEC_OVF_STAGE, memory_order_relaxed);
        d_out_len[cid] = PP2_OUT_RETRY;
        d_stage_off[cid] = 0u;
        return false;
    }
    // Coalesced 16-byte copy into staging + space-pad to 16-byte boundary.
#ifdef __METAL_VERSION__
    uint n16 = raw_len >> 4u;
    device const uint4* s16 = (device const uint4*)st.out;
    device uint4* d16 = (device uint4*)(d_stage + soff);
    for (uint k = 0; k < n16; k++) d16[k] = s16[k];
    device const uchar* sb = st.out;
    device uchar* db = d_stage + soff;
    for (uint k = n16 << 4u; k < raw_len; k++) db[k] = sb[k];
    for (uint k = raw_len; k < padded; k++) db[k] = (uchar)' ';
#else
    std::memcpy(d_stage + soff, st.out, (size_t)raw_len);
    uchar* db = d_stage + soff;
    for (uint k = raw_len; k < padded; k++) db[k] = (uchar)' ';
#endif
    d_out_len[cid] = (is_tu_end != 0u) ? 1u : padded;
    d_stage_off[cid] = soff;
    pp2_publish_rep_deps(st, rep_slot, d_rep_meta, d_dep_pool, ctrl, pp);
    return true;
}

// ============================================================
// Phase 2 validator: verify follower TU macro deps == representative
// ============================================================
inline void pp2_validate_one_follower(device const VfsMacroDef* vmd_defs,
                                      device const PpMacroVer* d_tu_vers,
                                      device const ushort* d_tu_htab,
                                      device const uint* d_tu_bloom,
                                      device const PpChunk* d_chunks,
                                      device const PpFollowerDesc* d_followers,
                                      device const PpRepMeta* d_rep_meta,
                                      device const PpDepRec* d_dep_pool,
                                      device uint* d_out_len,
                                      device uint* d_stage_off,
                                      constant PpPassParams& pp,
                                      uint fid)
{
    PpFollowerDesc fd = d_followers[fid];
    PpRepMeta rm = d_rep_meta[fd.rep_slot];
    uint rlen = d_out_len[fd.rcid];
    if (rm.uncacheable != 0u || rlen == PP2_OUT_RETRY) {
        d_out_len[fd.fcid] = PP2_OUT_RETRY;
        d_stage_off[fd.fcid] = 0u;
        return;
    }

    PpChunk fc = d_chunks[fd.fcid];
    uint ftu = fc.tu_id;
    uint fepoch = fc.epoch;
    device const PpMacroVer* f_vers = d_tu_vers + (ulong)ftu * (ulong)pp.max_vers_per_tu;
    device const ushort* f_htab = d_tu_htab + (ulong)ftu * (ulong)PP1_HTAB_CAP;
    device const uint* f_bloom = d_tu_bloom + (ulong)ftu * (ulong)PP1_BLOOM_WORDS;

    bool ok = true;
    for (uint k = 0u; k < rm.dep_count; k++) {
        PpDepRec dep = d_dep_pool[rm.dep_off + k];
        int actual = -1;
        if (pp_bloom_test_tu(f_bloom, dep.name_hash)) {
            uint bucket = (uint)dep.name_hash & (PP1_HTAB_CAP - 1u);
            ushort cur = f_htab[bucket];
            ushort tag = (ushort)(dep.name_hash >> 32);
            bool found = false;
            for (uint guard = 0u; guard < 128u; guard++) {
                if (cur == (ushort)PP_HASH_EMPTY_M) break;
                PpMacroVer mv = f_vers[cur];
                if (mv.tag16 == tag && mv.def_epoch <= fepoch && fepoch < mv.undef_epoch &&
                    vmd_defs[mv.def_id].name_hash == dep.name_hash) {
                    actual = (int)mv.def_id;
                    found = true;
                    break;
                }
                cur = mv.next;
            }
            if (!found && cur != (ushort)PP_HASH_EMPTY_M) {
                ok = false; // probe chain > 128 -> conservative miss
                break;
            }
        }
        if (actual != dep.def_id) {
            ok = false;
            break;
        }
    }

    if (ok) {
        d_out_len[fd.fcid] = rlen;
        d_stage_off[fd.fcid] = d_stage_off[fd.rcid];
    } else {
        d_out_len[fd.fcid] = PP2_OUT_RETRY;
        d_stage_off[fd.fcid] = 0u;
    }
}

// ============================================================
// Coalesced gather: pack staged/direct-VFS chunks into ts.src_buf
// ============================================================
inline void pp2_gather_one_chunk(device const uchar* d_stage,
                                 device const uint* d_stage_off,
                                 device const uint* d_out_len,
                                 device const uint* d_out_off,
                                 device uchar* dst_src,
                                 device const uchar* vfs_slab,
                                 uint cid)
{
    uint len = d_out_len[cid];
    if (len == 0u) return;
    uint soff = d_stage_off[cid];
    uint doff = d_out_off[cid];
    bool direct_vfs = (soff & 0x80000000u) != 0u;
    uint src_off = direct_vfs ? (soff & 0x7FFFFFFFu) : soff;
    device const uchar* src = direct_vfs ? (vfs_slab + src_off) : (d_stage + src_off);
    device uchar* dst = dst_src + doff;
#ifdef __METAL_VERSION__
    if (((src_off | doff) & 15u) == 0u) {
        uint n16 = len >> 4u;
        device const uint4* s16 = (device const uint4*)src;
        device uint4* d16 = (device uint4*)dst;
        for (uint k = 0; k < n16; k++) d16[k] = s16[k];
        for (uint k = n16 << 4u; k < len; k++) dst[k] = src[k];
    } else if (((src_off | doff) & 3u) == 0u) {
        uint n4 = len >> 2u;
        device const uint* s4 = (device const uint*)src;
        device uint* d4 = (device uint*)dst;
        for (uint k = 0; k < n4; k++) d4[k] = s4[k];
        for (uint k = n4 << 2u; k < len; k++) dst[k] = src[k];
    } else {
        for (uint k = 0; k < len; k++) dst[k] = src[k];
    }
#else
    std::memcpy(dst, src, (size_t)len);
#endif
}

#ifdef __METAL_VERSION__
// ============================================================
// GPU kernels (thin per-item dispatch over the shared helpers)
// ============================================================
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
    device const uint* d_work_ids [[buffer(16)]],
    device const uint* d_cid_to_rep_slot [[buffer(17)]],
    device PpRepMeta* d_rep_meta [[buffer(18)]],
    device PpDepRec* d_dep_pool [[buffer(19)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= pp.p2_workers) return;

    device uchar* base = d_scratch + (ulong)gid * (ulong)layout.stride;
    PpExecState st;
    pp2_init_worker_state(st, base, layout, vfs_slab, vp, vmd_defs, vmd_params,
                          vmd_text, pp);

    while (true) {
        uint wi = atomic_fetch_add_explicit(ctrl + 2, 1u, memory_order_relaxed);
        if (wi >= pp.work_count) break;
        uint cid = d_work_ids[wi];
        if (!pp2_expand_one_chunk(st, vfs_slab, d_chunks, d_tu_vers, d_tu_htab,
                                  d_tu_bloom, d_stage, d_out_len, d_stage_off,
                                  ctrl, pp, d_cid_to_rep_slot, d_rep_meta,
                                  d_dep_pool, cid)) {
            break;
        }
    }
}

kernel void k_pp_validate_followers(
    device const VfsMacroDef* vmd_defs [[buffer(0)]],
    device const PpMacroVer* d_tu_vers [[buffer(1)]],
    device const ushort* d_tu_htab [[buffer(2)]],
    device const uint* d_tu_bloom [[buffer(3)]],
    device const PpChunk* d_chunks [[buffer(4)]],
    device const PpFollowerDesc* d_followers [[buffer(5)]],
    device const PpRepMeta* d_rep_meta [[buffer(6)]],
    device const PpDepRec* d_dep_pool [[buffer(7)]],
    device uint* d_out_len [[buffer(8)]],
    device uint* d_stage_off [[buffer(9)]],
    constant PpPassParams& pp [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= pp.num_followers) return;
    pp2_validate_one_follower(vmd_defs, d_tu_vers, d_tu_htab, d_tu_bloom,
                              d_chunks, d_followers, d_rep_meta, d_dep_pool,
                              d_out_len, d_stage_off, pp, gid);
}

kernel void k_pp_gather_chunks(
    device const uchar* d_stage [[buffer(0)]],
    device const uint* d_stage_off [[buffer(1)]],
    device const uint* d_out_len [[buffer(2)]],
    device const uint* d_out_off [[buffer(3)]],
    device uchar* dst_src [[buffer(4)]],
    constant uint& total_chunks [[buffer(5)]],
    device const uchar* vfs_slab [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= total_chunks) return;
    pp2_gather_one_chunk(d_stage, d_stage_off, d_out_len, d_out_off, dst_src,
                         vfs_slab, gid);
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
#endif // __METAL_VERSION__
