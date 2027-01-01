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
// Pass 1: per-TU directive skeleton + iterative #if evaluator
// ============================================================
// One GPU thread per TU. Reads MetalVfs + MetalPpPass0, simulates the
// preprocessor directive stream with explicit include stack + bitset visited
// files, writes per-TU macro versions (PpMacroVer), hash buckets, Bloom filter,
// and raw live source chunks (PpChunk) into per-TU slices.

struct Pp1Tbl {
    device PpMacroVer* vers;
    uint max_vers;
    uint num_vers;
    device ushort* htab;
    uint htab_cap;
    device uint* bloom;
    device const VfsMacroDef* defs;
    device const uchar* vmd_text;
    uint cur_epoch;
    uint ovf;
};

struct Pp1Ctx {
    device PpChunk* raw;
    uint max_chunks;
    uint num_chunks;
    uint tu;
    uint epoch;
    uint ovf;
    device const uchar* data;
    device const uint* vnl_pre;
    device const uint* file_base_nl;
    device const VfsFileEntry* files;
    uint counter;
};

inline ushort pp1_bloom_h32(ulong h) { return (ushort)(h >> 32); }

inline void pp1_bloom_set(device uint* bloom, ulong h) {
    uint b1 = (uint)h & PP1_BLOOM_MASK;
    uint b2 = (uint)(h >> 32) & PP1_BLOOM_MASK;
    bloom[b1 >> 5] |= (1u << (b1 & 31u));
    bloom[b2 >> 5] |= (1u << (b2 & 31u));
}

inline bool pp1_bloom_test(device const uint* bloom, ulong h) {
    uint b1 = (uint)h & PP1_BLOOM_MASK;
    uint b2 = (uint)(h >> 32) & PP1_BLOOM_MASK;
    return (((bloom[b1 >> 5] >> (b1 & 31u)) & 1u) != 0u) &&
           (((bloom[b2 >> 5] >> (b2 & 31u)) & 1u) != 0u);
}

PP_NOINLINE inline int pp1_find_active(thread Pp1Tbl& tb, ulong h, device const uchar* name, uint len) {
    if (!pp1_bloom_test(tb.bloom, h)) return -1;
    uint bucket = (uint)h & (tb.htab_cap - 1u);
    ushort cur = tb.htab[bucket];
    ushort tag = pp1_bloom_h32(h);
    uint guard = 0u;
    while (cur != (ushort)PP_HASH_EMPTY_M && guard < tb.max_vers) {
        PpMacroVer mv = tb.vers[cur];
        if (mv.undef_epoch == 0xFFFFFFFFu && mv.tag16 == tag) {
            VfsMacroDef d = tb.defs[mv.def_id];
            if (d.name_hash == h && d.name_len == len &&
                pp_bytes_eq(tb.vmd_text + d.name_off, name, len)) {
                return (int)cur;
            }
        }
        cur = mv.next;
        guard++;
    }
    return -1;
}

inline int pp1_find_active_hash(thread Pp1Tbl& tb, ulong h) {
    if (!pp1_bloom_test(tb.bloom, h)) return -1;
    uint bucket = (uint)h & (tb.htab_cap - 1u);
    ushort cur = tb.htab[bucket];
    ushort tag = pp1_bloom_h32(h);
    uint guard = 0u;
    while (cur != (ushort)PP_HASH_EMPTY_M && guard < tb.max_vers) {
        PpMacroVer mv = tb.vers[cur];
        if (mv.undef_epoch == 0xFFFFFFFFu && mv.tag16 == tag) {
            VfsMacroDef d = tb.defs[mv.def_id];
            if (d.name_hash == h) return (int)cur;
        }
        cur = mv.next;
        guard++;
    }
    return -1;
}

PP_NOINLINE inline bool pp1_install(thread Pp1Tbl& tb, uint def_id, uint def_epoch) {
    if (def_id == 0xFFFFFFFFu) return true;
    if (tb.num_vers >= tb.max_vers || tb.num_vers >= 0xFFFDu) {
        tb.ovf |= PP_OVF_VERS;
        return false;
    }
    VfsMacroDef nd = tb.defs[def_id];
    ulong h = nd.name_hash;
    uint bucket = (uint)h & (tb.htab_cap - 1u);
    ushort tag = pp1_bloom_h32(h);
    // Invalidate any currently-active version with the same name.
    ushort cur = tb.htab[bucket];
    uint guard = 0u;
    while (cur != (ushort)PP_HASH_EMPTY_M && guard < tb.max_vers) {
        PpMacroVer mv = tb.vers[cur];
        if (mv.undef_epoch == 0xFFFFFFFFu && mv.tag16 == tag) {
            VfsMacroDef od = tb.defs[mv.def_id];
            if (od.name_hash == h && od.name_len == nd.name_len &&
                pp_bytes_eq(tb.vmd_text + od.name_off, tb.vmd_text + nd.name_off, nd.name_len)) {
                tb.vers[cur].undef_epoch = def_epoch;
            }
        }
        cur = mv.next;
        guard++;
    }
    uint idx = tb.num_vers++;
    PpMacroVer nv;
    nv.def_id = def_id;
    nv.def_epoch = def_epoch;
    nv.undef_epoch = 0xFFFFFFFFu;
    nv.next = tb.htab[bucket];
    nv.tag16 = tag;
    tb.vers[idx] = nv;
    tb.htab[bucket] = (ushort)idx;
    pp1_bloom_set(tb.bloom, h);
    return true;
}

PP_NOINLINE inline void pp1_undef(thread Pp1Tbl& tb, ulong h, device const uchar* name, uint len) {
    int vi = pp1_find_active(tb, h, name, len);
    if (vi < 0) return;
    tb.cur_epoch++;
    tb.vers[vi].undef_epoch = tb.cur_epoch;
}

inline uint pp1_line_at(device const uchar* data, device const uint* vnl_pre,
                        device const uint* file_base_nl, uint fid, uint off)
{
    uint cid = off >> 8u;
    uint nl = vnl_pre[cid];
    uint cs = cid << 8u;
    for (uint i = cs; i < off; i++) if (data[i] == '\n') nl++;
    uint base = file_base_nl[fid];
    return (nl >= base) ? (nl - base + 1u) : 1u;
}

inline void pp1_emit_chunk(thread Pp1Ctx& c, uint fid, uint off, uint len, uint line, uint flags) {
    if (c.ovf & PP_OVF_CHUNKS) return;
    if (c.num_chunks >= c.max_chunks) {
        c.ovf |= PP_OVF_CHUNKS;
        return;
    }
    PpChunk ch;
    ch.tu_id = c.tu;
    ch.file_id = (int)fid;
    ch.src_off = off;
    ch.src_len = len;
    ch.line_start = line;
    ch.epoch = c.epoch;
    ch.flags = flags;
    ch._pad = 0u;
    c.raw[c.num_chunks++] = ch;
}

inline uint pp1_skip_ws_com(device const uchar* data, uint p, uint q) {
    while (p < q) {
        uchar c = data[p];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v') { p++; continue; }
        if (c == '\\' && p + 1u < q && data[p + 1u] == '\n') { p += 2u; continue; }
        if (c == '\\' && p + 2u < q && data[p + 1u] == '\r' && data[p + 2u] == '\n') { p += 3u; continue; }
        if (c == '/' && p + 1u < q && data[p + 1u] == '*') {
            p += 2u;
            while (p + 1u < q && !(data[p] == '*' && data[p + 1u] == '/')) p++;
            if (p + 1u < q) p += 2u; else p = q;
            continue;
        }
        if (c == '/' && p + 1u < q && data[p + 1u] == '/') {
            p += 2u;
            while (p < q && data[p] != '\n') p++;
            continue;
        }
        break;
    }
    return p;
}

// Find a token-safe split point in (p, q); returns split index (exclusive end of
// left chunk) or q if no safe boundary exists. Prefers near target = 4096.
PP_NOINLINE inline uint pp1_find_split(device const uchar* data, uint p, uint q, uint target) {
    uint limit = p + target;
    if (limit > q) limit = q;
    uint state = 0u; // 0 code, 1 lcom, 2 bcom, 3 str, 4 chr
    int depth = 0;
    uint last_split = 0u;
    uint i = p;
    while (i < q) {
        if (last_split > p && last_split >= limit) break;
        uchar c = data[i];
        if (c == '\\' && i + 1u < q && data[i + 1u] == '\n') { i += 2u; continue; }
        if (c == '\\' && i + 2u < q && data[i + 1u] == '\r' && data[i + 2u] == '\n') { i += 3u; continue; }
        if (state == 0u) {
            if (c == '/' && i + 1u < q && data[i + 1u] == '/') { state = 1u; i += 2u; continue; }
            if (c == '/' && i + 1u < q && data[i + 1u] == '*') { state = 2u; i += 2u; continue; }
            if (c == '"') { state = 3u; i++; continue; }
            if (c == '\'') { state = 4u; i++; continue; }
            if (c == '(') depth++;
            else if (c == ')' && depth > 0) depth--;
            if (c == '\n' && depth == 0) {
                uint sa = i + 1u;
                uint ns = pp1_skip_ws_com(data, sa, q);
                bool bad = (ns < q) && (data[ns] == '(' || data[ns] == '#');
                if (!bad) last_split = sa;
            }
            i++;
            continue;
        }
        if (state == 1u) {
            if (c == '\n') {
                state = 0u;
                i++;
                if (depth == 0) {
                    uint sa = i;
                    uint ns = pp1_skip_ws_com(data, sa, q);
                    bool bad = (ns < q) && (data[ns] == '(' || data[ns] == '#');
                    if (!bad) last_split = sa;
                }
                continue;
            }
            i++;
            continue;
        }
        if (state == 2u) {
            if (c == '*' && i + 1u < q && data[i + 1u] == '/') { state = 0u; i += 2u; continue; }
            i++;
            continue;
        }
        if (state == 3u) {
            if (c == '\n') { state = 0u; i++; continue; }
            if (c == '\\' && i + 1u < q) { i += 2u; continue; }
            if (c == '"') state = 0u;
            i++;
            continue;
        }
        // state == 4 (char literal)
        if (c == '\n') { state = 0u; i++; continue; }
        if (c == '\\' && i + 1u < q) { i += 2u; continue; }
        if (c == '\'') state = 0u;
        i++;
    }
    if (last_split > p && last_split <= q) return last_split;
    return q;
}

PP_NOINLINE inline void pp1_emit_gap(thread Pp1Ctx& c, uint fid, uint p, uint q) {
    while (p < q && !(c.ovf & PP_OVF_CHUNKS)) {
        uint rem = q - p;
        uint len = rem;
        if (rem > PP_GAP_SPLIT_MAX) {
            uint sp = pp1_find_split(c.data, p, q, PP_GAP_SPLIT_MAX);
            if (sp > p && sp < q) len = sp - p;
        }
        if (len == 0u) break;
        uint line = pp1_line_at(c.data, c.vnl_pre, c.file_base_nl, fid, p);
        pp1_emit_chunk(c, fid, p, len, line, CHK_NORMAL_M);
        p += len;
    }
}

// ============================================================
// Per-TU macro expansion setup for #if / computed include
// ============================================================
inline void pp1_bind_exec(thread PpExecState& st, thread Pp1Tbl& tb, thread Pp1Ctx& c,
                          device uchar* scratch_base, constant PpScratchLayout& L,
                          device const uchar* vfs_slab, constant MetalVfsParams& vp,
                          device const VfsMacroDef* defs, device const VfsMacroParam* params,
                          device const uchar* vmd_text)
{
    device uchar* base = scratch_base;
    st.tok = (device PpTok*)(base + L.off_tok);
    st.tok_cap = L.cap_tok;
    st.tok_used = 0u;
    st.cap_tok = (device PpTok*)(base + L.off_cap);
    st.cap_cap = L.cap_cap;
    st.cap_used = 0u;
    st.arena = (device uchar*)(base + L.off_arena);
    st.arena_cap = L.cap_arena;
    st.arena_used = 0u;
    st.hide = (device PpHideNode*)(base + L.off_hide);
    st.hide_cap = L.cap_hide;
    st.hide_used = 0u;
    st.frames = (device PpFrame*)(base + L.off_frames);
    st.frame_cap = L.cap_frames;
    st.frame_sp = 0u;
    st.invs = (device PpInv*)(base + L.off_inv);
    st.inv_cap = L.cap_inv;
    st.inv_sp = 0u;
    st.args = (device PpArg*)(base + L.off_args);
    st.arg_cap = L.cap_args;
    st.arg_sp = 0u;
    st.out = (device uchar*)(base + L.off_out);
    st.out_cap = L.cap_out;
    st.out_used = 0u;
    st.caps = (device uint*)(base + L.off_caps);
    st.caps_cap = L.cap_caps;
    st.cap_depth = 0u;

    st.vfs_data = vfs_slab;
    st.vmd_text = vmd_text;
    st.defs = defs;
    st.params = params;
    st.files = (device const VfsFileEntry*)(vfs_slab + vp.off_files);
    st.paths = (device const char*)(vfs_slab + vp.off_paths);
    st.vfs_hash = (device const VfsLookupSlot*)(vfs_slab + vp.off_hash);
    st.inc_off = (device const uint*)(vfs_slab + vp.off_inc_off);
    st.inc_len = (device const uint*)(vfs_slab + vp.off_inc_len);
    st.hash_cap = vp.hash_cap;
    st.num_inc_dirs = vp.num_inc_dirs;
    st.num_files = vp.num_files;
    st.path_scratch = (device uchar*)(base + L.off_path);
    st.path_scratch_cap = L.cap_path;
    st.vers = tb.vers;
    st.htab = tb.htab;
    st.bloom = tb.bloom;
    st.max_vers = tb.max_vers;
    st.htab_cap = tb.htab_cap;
    st.epoch = tb.cur_epoch;
    st.cur_file_id = 0u;
    st.defined_mode = 0u;
    st.token_mode = 0u;
    st.counter_val = c.counter;
    st.overflow = 0u;
    st.err = 0u;
    st.pend_valid = 0u;
    st.dep_tab = (device PpDepRec*)0;
    st.dep_idx = (device ushort*)0;
    st.dep_used = 0u;
    st.dep_recording = 0u;
    st.dep_uncacheable = 0u;
}

PP_NOINLINE inline bool pp1_eval_if(thread PpExecState& st, thread Pp1Tbl& tb, thread Pp1Ctx& c,
                        uint fid, uint arg_off, uint arg_len, uint line)
{
    st.epoch = tb.cur_epoch;
    st.cur_file_id = fid;
    st.defined_mode = 1u;
    st.counter_val = c.counter;
    uint start = 0u, cnt = 0u;
    bool ok = pp_expand_span_to_tokens(st, arg_off, arg_len, line, start, cnt);
    c.counter = st.counter_val;
    if (!ok || st.overflow != 0u) {
        c.ovf |= PP_OVF_P1_SCRATCH;
        return false;
    }
    bool res = false;
    bool eok = pp_eval_if_tokens(st, start, cnt, res);
    if (!eok) return false;
    return res;
}

PP_NOINLINE inline int pp1_resolve_computed_include(thread PpExecState& st, thread Pp1Tbl& tb, thread Pp1Ctx& c,
                                        uint fid, uint arg_off, uint arg_len, uint line, bool is_next)
{
    st.epoch = tb.cur_epoch;
    st.cur_file_id = fid;
    st.defined_mode = 0u;
    st.counter_val = c.counter;
    uint start = 0u, cnt = 0u;
    bool ok = pp_expand_span_to_tokens(st, arg_off, arg_len, line, start, cnt);
    c.counter = st.counter_val;
    if (!ok || st.overflow != 0u) {
        c.ovf |= PP_OVF_P1_SCRATCH;
        return -1;
    }
    if (st.path_scratch_cap < 4096u) return -1;
    device char* relbuf = (device char*)(st.path_scratch + 3072u);
    uint rel_len = 0u;
    bool is_quoted = false;
    if (cnt == 0u) return -1;
    PpTok t0 = st.tok[start];
    if (t0.kind == (uchar)PT_STR_M) {
        is_quoted = true;
        device const uchar* p = pp_tok_text(st, t0);
        uint len = t0.len;
        uint q0 = 0u, q1 = 0u;
        if (len >= 2u && p[0] == '"') {
            q0 = 1u; q1 = len - 1u;
            if (p[len - 1u] != '"') q1 = len;
        } else {
            // wide prefix
            for (uint i = 0; i < len; i++) {
                if (p[i] == '"') { q0 = i + 1u; break; }
            }
            q1 = len;
            if (q1 > q0 && p[q1 - 1u] == '"') q1--;
        }
        for (uint i = q0; i < q1 && rel_len < 1024u; i++) relbuf[rel_len++] = (char)p[i];
    } else if (t0.kind == (uchar)PT_PUNCT_M && t0.len == 1u && pp_tok_text(st, t0)[0] == '<') {
        is_quoted = false;
        for (uint i = 1u; i < cnt; i++) {
            PpTok ti = st.tok[start + i];
            device const uchar* p = pp_tok_text(st, ti);
            if (ti.kind == (uchar)PT_PUNCT_M && ti.len == 1u && p[0] == '>') break;
            for (uint k = 0; k < ti.len && rel_len < 1024u; k++) relbuf[rel_len++] = (char)p[k];
        }
    } else {
        return -1;
    }
    if (rel_len == 0u) return -1;
    return pp_resolve_include_vfs(st, fid, relbuf, rel_len, is_quoted, is_next);
}

// ============================================================
// Main Pass 1 Skeleton Kernel
// ============================================================
struct PpIncFrame {
    uint file_id;
    uint dir_cur;
    uint dir_end;
    uint src_pos;
    int  inc_dir_id;
    uint chain_target;
    uchar check_vis;
};

// Per-TU driver body, shared between the GPU kernel and the native CPU
// multi-threaded UMA runner (single source of truth).
// tu_scratch points directly at this TU's scratch slice (layout.stride bytes).
inline void pp_pass1_skeleton_tu(
    device const uchar* vfs_slab,
    constant MetalVfsParams& vp,
    device const VfsDirEntry* dirs,
    device const VfsFileIndex* file_idx,
    device const VfsMacroDef* vmd_defs,
    device const VfsMacroParam* vmd_params,
    device const uchar* vmd_text,
    device const uint* predef_defs,
    device const uint* vnl_pre,
    device const uint* file_base_nl,
    device PpMacroVer* d_tu_vers,
    device ushort* d_tu_htab,
    device uint* d_tu_bloom,
    device TuPpState* d_tu_state,
    device PpChunk* d_raw_chunks,
    device uint* d_visited,
    device uchar* tu_scratch,
    constant PpScratchLayout& layout,
    device const TuDesc* d_tus,
    constant PpPassParams& pp,
    device uint* d_tu_nchunks,
    uint tu)
{
    (void)vmd_params;
    device const uchar* data = vfs_slab;
    device const VfsFileEntry* files = (device const VfsFileEntry*)(vfs_slab + vp.off_files);

    // Per-TU macro table
    Pp1Tbl tb;
    tb.vers = d_tu_vers + (ulong)tu * (ulong)pp.max_vers_per_tu;
    tb.max_vers = pp.max_vers_per_tu;
    tb.num_vers = 0u;
    tb.htab = d_tu_htab + (ulong)tu * (ulong)PP1_HTAB_CAP;
    tb.htab_cap = PP1_HTAB_CAP;
    tb.bloom = d_tu_bloom + (ulong)tu * (ulong)PP1_BLOOM_WORDS;
    tb.defs = vmd_defs;
    tb.vmd_text = vmd_text;
    tb.cur_epoch = 0u;
    tb.ovf = 0u;

    // Zero per-TU hash buckets, Bloom filter, visited bitset
    for (uint i = 0; i < PP1_HTAB_CAP; i++) tb.htab[i] = (ushort)PP_HASH_EMPTY_M;
    for (uint i = 0; i < PP1_BLOOM_WORDS; i++) tb.bloom[i] = 0u;
    uint vw = pp.visited_words;
    device uint* vis = d_visited + (ulong)tu * (ulong)vw;
    for (uint i = 0; i < vw; i++) vis[i] = 0u;

    Pp1Ctx ctx;
    ctx.raw = d_raw_chunks + (ulong)tu * (ulong)pp.max_chunks_per_tu;
    ctx.max_chunks = pp.max_chunks_per_tu;
    ctx.num_chunks = 0u;
    ctx.tu = tu;
    ctx.epoch = 0u;
    ctx.ovf = 0u;
    ctx.data = data;
    ctx.vnl_pre = vnl_pre;
    ctx.file_base_nl = file_base_nl;
    ctx.files = files;
    ctx.counter = 0u;

    // Load CLI -D predefs at epoch 0
    for (uint i = 0; i < pp.num_predef_defs && (tb.ovf & PP_OVF_VERS) == 0u; i++) {
        uint def_id = predef_defs[i];
        pp1_install(tb, def_id, 0u);
    }

    // Exec state bound to scratch for #if / computed include expansion
    PpExecState st;
    pp1_bind_exec(st, tb, ctx, tu_scratch, layout, vfs_slab, vp, vmd_defs, vmd_params, vmd_text);

    PpIncFrame stk[PP1_MAX_INC_DEPTH];
    uint sp = 0u;
    bool aborted = false;

    uint num_files = vp.num_files;
    uint main_fid = (uint)d_tus[tu].vfs_file_id;
    // Push main TU file first (bottom), then force includes in reverse so
    // force_inc_fids[0] is processed first.
    if (main_fid < num_files) {
        uint ds = file_idx[main_fid].dir_start;
        stk[sp].file_id = main_fid;
        stk[sp].dir_cur = ds;
        stk[sp].dir_end = ds + file_idx[main_fid].dir_count;
        stk[sp].src_pos = files[main_fid].data_off;
        stk[sp].inc_dir_id = files[main_fid].include_dir_id;
        stk[sp].chain_target = 0xFFFFFFFFu;
        stk[sp].check_vis = 0u;
        sp++;
        if (file_idx[main_fid].is_pragma_once && main_fid < vp.num_files) {
            vis[main_fid >> 5] |= (1u << (main_fid & 31u));
        }
    }
    for (int k = (int)vp.num_force_inc - 1; k >= 0; k--) {
        int ffid = vp.force_inc_fids[k];
        if (ffid < 0 || (uint)ffid >= num_files) continue;
        uint fid = (uint)ffid;
        if (((vis[fid >> 5] >> (fid & 31u)) & 1u) != 0u) continue;
        if (sp >= PP1_MAX_INC_DEPTH) { tb.ovf |= PP_OVF_INC_DEPTH; aborted = true; break; }
        uint ds = file_idx[fid].dir_start;
        stk[sp].file_id = fid;
        stk[sp].dir_cur = ds;
        stk[sp].dir_end = ds + file_idx[fid].dir_count;
        stk[sp].src_pos = files[fid].data_off;
        stk[sp].inc_dir_id = files[fid].include_dir_id;
        stk[sp].chain_target = 0xFFFFFFFFu;
        bool po = (file_idx[fid].is_pragma_once != 0u);
        stk[sp].check_vis = po ? 0u : 1u;
        sp++;
        if (po) {
            vis[fid >> 5] |= (1u << (fid & 31u));
        }
    }

    while (sp > 0u && !aborted) {
        if ((tb.ovf | ctx.ovf) != 0u) { aborted = true; break; }
        uint top = sp - 1u;
        uint fid = stk[top].file_id;
        if (stk[top].check_vis != 0u) {
            stk[top].check_vis = 0u;
            if (((vis[fid >> 5] >> (fid & 31u)) & 1u) != 0u) {
                sp--;
                continue;
            }
        }
        uint dc = stk[top].dir_cur;
        uint de = stk[top].dir_end;
        if (dc >= de) {
            uint fe = files[fid].data_off + files[fid].data_len;
            uint sp_pos = stk[top].src_pos;
            if (sp_pos < fe) {
                pp1_emit_gap(ctx, fid, sp_pos, fe);
                if (ctx.ovf & PP_OVF_CHUNKS) { aborted = true; break; }
            }
            sp--;
            continue;
        }
        VfsDirEntry d = dirs[dc];
        uint sp_pos = stk[top].src_pos;
        if (d.off > sp_pos) {
            pp1_emit_gap(ctx, fid, sp_pos, d.off);
            if (ctx.ovf & PP_OVF_CHUNKS) { aborted = true; break; }
            sp_pos = d.off;
        }
        bool is_chain = (stk[top].chain_target == dc);
        if (is_chain) stk[top].chain_target = 0xFFFFFFFFu;

        bool advance = true;
        bool skip_to_false = false;
        uint jump_idx = 0xFFFFFFFFu;
        bool chain_new = false;

        uint kind = (uint)d.kind;
        if (kind == (uint)DIR_DEFINE) {
            if (d.def_id != 0xFFFFFFFFu) {
                tb.cur_epoch++;
                pp1_install(tb, d.def_id, tb.cur_epoch);
                if (tb.ovf & PP_OVF_VERS) { aborted = true; break; }
            }
            ctx.epoch = tb.cur_epoch;
        } else if (kind == (uint)DIR_UNDEF) {
            if (d.arg_len > 0u) {
                pp1_undef(tb, d.arg_hash, data + d.arg_off, d.arg_len);
                ctx.epoch = tb.cur_epoch;
            }
        } else if (kind == (uint)DIR_PRAGMA_ONCE) {
            vis[fid >> 5] |= (1u << (fid & 31u));
        } else if (kind == (uint)DIR_PRAGMA_PACK) {
            uint line = d.line_no;
            uint raw_len = (d.end_off > d.off) ? (d.end_off - d.off) : 0u;
            pp1_emit_chunk(ctx, fid, d.off, raw_len, line, CHK_PRAGMA_RAW_M);
            if (ctx.ovf & PP_OVF_CHUNKS) { aborted = true; break; }
        } else if (kind == (uint)DIR_IF_0 || kind == (uint)DIR_IF_1 ||
                   kind == (uint)DIR_IFDEF || kind == (uint)DIR_IFNDEF ||
                   kind == (uint)DIR_IF) {
            bool cond = false;
            if (kind == (uint)DIR_IF_1) cond = true;
            else if (kind == (uint)DIR_IF_0) cond = false;
            else if (kind == (uint)DIR_IFDEF || kind == (uint)DIR_IFNDEF) {
                bool found = false;
                if (d.arg_len > 0u) {
                    found = pp1_find_active(tb, d.arg_hash, data + d.arg_off, d.arg_len) >= 0;
                    if (!found) found = pp_is_builtin_defined_name(data + d.arg_off, d.arg_len);
                }
                cond = (kind == (uint)DIR_IFDEF) ? found : !found;
            } else {
                uint lstart = d.line_no;
                cond = pp1_eval_if(st, tb, ctx, fid, d.arg_off, d.arg_len, lstart);
                if (ctx.ovf & PP_OVF_P1_SCRATCH) { aborted = true; break; }
            }
            if (!cond) {
                jump_idx = d.jump_false;
                if (jump_idx == 0xFFFFFFFFu) { advance = true; }
                else { advance = false; skip_to_false = true; chain_new = true; }
            }
        } else if (kind == (uint)DIR_ELIF || kind == (uint)DIR_ELIF_0 ||
                   kind == (uint)DIR_ELIF_1 || kind == (uint)DIR_ELSE) {
            if (!is_chain) {
                // Previous branch was taken -> skip remaining branches to #endif.
                jump_idx = d.jump_end;
                if (jump_idx == 0xFFFFFFFFu) {
                    advance = true;
                } else {
                    advance = false;
                    skip_to_false = true;
                    chain_new = false;
                }
            } else {
                if (kind == (uint)DIR_ELSE) {
                    advance = true;
                } else {
                    bool cond = false;
                    if (kind == (uint)DIR_ELIF_1) cond = true;
                    else if (kind == (uint)DIR_ELIF_0) cond = false;
                    else {
                        cond = pp1_eval_if(st, tb, ctx, fid, d.arg_off, d.arg_len, d.line_no);
                        if (ctx.ovf & PP_OVF_P1_SCRATCH) { aborted = true; break; }
                    }
                    if (!cond) {
                        jump_idx = d.jump_false;
                        if (jump_idx == 0xFFFFFFFFu) { advance = true; }
                        else { advance = false; skip_to_false = true; chain_new = true; }
                    }
                }
            }
        } else if (kind == (uint)DIR_ENDIF) {
            advance = true;
        } else if (kind == (uint)DIR_INCLUDE || kind == (uint)DIR_INCLUDE_NEXT) {
            int rfid = d.resolved_fid;
            bool is_next = (kind == (uint)DIR_INCLUDE_NEXT);
            if (rfid == -2) {
                rfid = pp1_resolve_computed_include(st, tb, ctx, fid, d.arg_off, d.arg_len, d.line_no, is_next);
                if (ctx.ovf & PP_OVF_P1_SCRATCH) { aborted = true; break; }
            }
            bool inc_taken = false;
            if (rfid >= 0 && (uint)rfid < num_files) {
                uint nfid = (uint)rfid;
                bool skip = false;
                VfsFileIndex nfi = file_idx[nfid];
                if (((vis[nfid >> 5] >> (nfid & 31u)) & 1u) != 0u) {
                    skip = true;
                }
                if (!skip && nfi.guard_hash != 0UL && nfi.guard_dir_idx != 0xFFFFFFFFu) {
                    VfsDirEntry gd = dirs[nfi.guard_dir_idx];
                    device const uchar* gname = data + gd.arg_off;
                    uint glen = gd.arg_len;
                    if (glen > 0u && pp1_find_active(tb, nfi.guard_hash, gname, glen) >= 0) skip = true;
                }
                if (!skip) {
                    if (sp >= PP1_MAX_INC_DEPTH) {
                        tb.ovf |= PP_OVF_INC_DEPTH;
                        aborted = true;
                        break;
                    }
                    // Advance parent past this include directive.
                    stk[top].dir_cur = dc + 1u;
                    stk[top].src_pos = d.end_off;
                    if (nfi.is_pragma_once) vis[nfid >> 5] |= (1u << (nfid & 31u));
                    uint nds = nfi.dir_start;
                    stk[sp].file_id = nfid;
                    stk[sp].dir_cur = nds;
                    stk[sp].dir_end = nds + nfi.dir_count;
                    stk[sp].src_pos = files[nfid].data_off;
                    stk[sp].inc_dir_id = files[nfid].include_dir_id;
                    stk[sp].chain_target = 0xFFFFFFFFu;
                    stk[sp].check_vis = 0u;
                    sp++;
                    inc_taken = true;
                }
            }
            if (!inc_taken) {
                advance = true;
            } else {
                advance = false;
            }
        } else {
            // DIR_OTHER / unrecognized directives are dropped.
            advance = true;
        }

        if (aborted) break;
        if (advance) {
            stk[top].dir_cur = dc + 1u;
            stk[top].src_pos = d.end_off;
        } else if (skip_to_false) {
            stk[top].dir_cur = jump_idx;
            stk[top].src_pos = dirs[jump_idx].off;
            stk[top].chain_target = chain_new ? jump_idx : 0xFFFFFFFFu;
        } else {
            // Illegal/fall-off path: advance minimally to avoid infinite loop.
            stk[top].dir_cur = dc + 1u;
            stk[top].src_pos = d.end_off;
        }
    }

    // Emit TU_END chunk
    if (!aborted && (tb.ovf | ctx.ovf) == 0u) {
        pp1_emit_chunk(ctx, (main_fid < num_files) ? main_fid : 0u, 0u, 0u, 0u, CHK_TU_END_M);
        if (ctx.ovf & PP_OVF_CHUNKS) aborted = true;
    }

    d_tu_state[tu].num_vers = tb.num_vers;
    d_tu_state[tu].num_chunks = ctx.num_chunks;
    d_tu_state[tu].cur_epoch = tb.cur_epoch;
    d_tu_state[tu].counter_val = ctx.counter;
    d_tu_state[tu].overflow_flags = tb.ovf | ctx.ovf;
    d_tu_nchunks[tu] = ctx.num_chunks;
}

#ifdef __METAL_VERSION__
// ============================================================
// GPU Main Pass 1 Skeleton Kernel (1 thread per TU)
// ============================================================
kernel void k_pp_pass1_skeleton(
    device const uchar* vfs_slab [[buffer(0)]],
    constant MetalVfsParams& vp [[buffer(1)]],
    device const VfsDirEntry* dirs [[buffer(2)]],
    device const VfsFileIndex* file_idx [[buffer(3)]],
    device const VfsMacroDef* vmd_defs [[buffer(4)]],
    device const VfsMacroParam* vmd_params [[buffer(5)]],
    device const uchar* vmd_text [[buffer(6)]],
    device const uint* predef_defs [[buffer(7)]],
    device const uint* vnl_pre [[buffer(8)]],
    device const uint* file_base_nl [[buffer(9)]],
    device PpMacroVer* d_tu_vers [[buffer(10)]],
    device ushort* d_tu_htab [[buffer(11)]],
    device uint* d_tu_bloom [[buffer(12)]],
    device TuPpState* d_tu_state [[buffer(13)]],
    device PpChunk* d_raw_chunks [[buffer(14)]],
    device uint* d_visited [[buffer(15)]],
    device uchar* d_scratch [[buffer(16)]],
    constant PpScratchLayout& layout [[buffer(17)]],
    device const TuDesc* d_tus [[buffer(18)]],
    constant PpPassParams& pp [[buffer(19)]],
    device uint* d_tu_nchunks [[buffer(20)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= pp.num_tus) return;
    pp_pass1_skeleton_tu(
        vfs_slab, vp, dirs, file_idx, vmd_defs, vmd_params, vmd_text,
        predef_defs, vnl_pre, file_base_nl, d_tu_vers, d_tu_htab, d_tu_bloom,
        d_tu_state, d_raw_chunks, d_visited,
        d_scratch + (ulong)gid * (ulong)layout.stride, layout,
        d_tus, pp, d_tu_nchunks, gid);
}

// ============================================================
// Compaction: pack per-TU raw chunk slices into contiguous d_chunks
// ============================================================
kernel void k_pp_compact_chunks(
    device const PpChunk* d_raw_chunks [[buffer(0)]],
    device const uint* d_tu_chunk_off [[buffer(1)]],
    device PpChunk* d_chunks [[buffer(2)]],
    constant uint& max_chunks_per_tu [[buffer(3)]],
    constant uint& num_tus [[buffer(4)]],
    constant uint& total_chunks [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= total_chunks) return;
    // Binary search TU owning this flat chunk id.
    uint lo = 0u, hi = num_tus;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1u;
        if (d_tu_chunk_off[mid] <= gid) lo = mid; else hi = mid;
    }
    uint tu = lo;
    uint local = gid - d_tu_chunk_off[tu];
    d_chunks[gid] = d_raw_chunks[(ulong)tu * (ulong)max_chunks_per_tu + (ulong)local];
}
#endif // __METAL_VERSION__
