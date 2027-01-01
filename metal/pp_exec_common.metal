#ifndef PP_EXEC_COMMON_METAL
#define PP_EXEC_COMMON_METAL

// ============================================================
// Shared Pass 1 / Pass 2 execution types & explicit-stack macro expander
// ============================================================
// Included textually by gpu_pp_pass1.metal and gpu_pp_pass2.metal after
// metal_common.metal and pp_common.metal. ZERO recursion anywhere.

constant uint PP_HASH_EMPTY_M   = 0xFFFFu;
constant uint PP_HIDE_EMPTY_M   = 0xFFFFu;
constant uchar PP_TOK_PLACEMARKER_M = 0u;
constant uint PP1_MAX_INC_DEPTH = 32u;
constant uint PP1_HTAB_CAP      = 8192u;
constant uint PP1_BLOOM_WORDS   = 2048u;
constant uint PP1_BLOOM_MASK    = (PP1_BLOOM_WORDS * 32u) - 1u;
constant uint PP_GAP_SPLIT_MAX  = 4096u;

constant uint PP_OVF_VERS        = 1u << 0;
constant uint PP_OVF_CHUNKS      = 1u << 1;
constant uint PP_OVF_INC_DEPTH   = 1u << 2;
constant uint PP_OVF_P1_SCRATCH  = 1u << 8;
constant uint PP_EXEC_OVF_SCRATCH = 1u << 0;
constant uint PP_EXEC_OVF_STAGE   = 1u << 1;
constant uint PP_EXEC_OVF_ERR     = 1u << 2;
constant uint PP2_OUT_RETRY       = 0xFFFFFFFFu;

constant uint CHK_NORMAL_M        = 0u;
constant uint CHK_RAW_COPY_SAFE_M = 1u << 0;
constant uint CHK_TU_END_M        = 1u << 1;
constant uint CHK_PRAGMA_RAW_M    = 1u << 2;
constant uint CHK_STITCHED_M      = 1u << 3;

constant uint PP2_DEP_HASH_SLOTS     = 1024u;
constant uint PP2_MAX_DEPS_PER_CHUNK = 512u;
constant uint PP2_REP_NONE_M         = 0xFFFFFFFFu;

struct PpDepRec {
    ulong name_hash;
    int   def_id;
    uint  pad;
};
static_assert(sizeof(PpDepRec) == 16, "PpDepRec layout mismatch with C++");

struct PpRepMeta {
    uint dep_off;
    uint dep_count;
    uint uncacheable;
    uint _pad;
};
static_assert(sizeof(PpRepMeta) == 16, "PpRepMeta layout mismatch with C++");

struct PpFollowerDesc {
    uint fcid;
    uint rcid;
    uint rep_slot;
    uint _pad;
};
static_assert(sizeof(PpFollowerDesc) == 16, "PpFollowerDesc layout mismatch with C++");

enum PpTokKindM {
    PT_IDENT_M = 1,
    PT_NUM_M   = 2,
    PT_STR_M   = 3,
    PT_CHR_M   = 4,
    PT_PUNCT_M = 5,
    PT_OTHER_M = 6
};

enum PpFrameKindM {
    PF_SRC_M  = 0,
    PF_TOK_M  = 1,
    PF_CONT_M = 2
};

enum PpContOpM {
    OP_EXPAND_ARGS_M = 1,
    OP_ARG_DONE_M    = 2
};

struct PpMacroVer {
    uint def_id;
    uint def_epoch;
    uint undef_epoch;
    ushort next;
    ushort tag16;
};
static_assert(sizeof(PpMacroVer) == 16, "PpMacroVer layout mismatch with C++");

struct PpChunk {
    uint tu_id;
    int  file_id;
    uint src_off;
    uint src_len;
    uint line_start;
    uint epoch;
    uint flags;
    uint _pad;
};
static_assert(sizeof(PpChunk) == 32, "PpChunk layout mismatch with C++");

struct TuPpState {
    uint num_vers;
    uint num_chunks;
    uint cur_epoch;
    uint counter_val;
    uint overflow_flags;
};
static_assert(sizeof(TuPpState) == 20, "TuPpState layout mismatch with C++");

struct PpTok {
    uint off;
    uint len;
    ulong hash;
    uint line;
    ushort hide_head;
    uchar kind;
    uchar meta;
};
static_assert(sizeof(PpTok) == 24, "PpTok layout mismatch with C++");

struct PpHideNode {
    uint h32;
    ushort parent;
    ushort _pad;
};
static_assert(sizeof(PpHideNode) == 8, "PpHideNode layout mismatch with C++");

struct PpFrame {
    uint pos;
    uint end;
    uint line;
    uint aux;
    uint op;
    uint sel;
    ushort hide_head;
    uchar kind;
    uchar base;
};
static_assert(sizeof(PpFrame) == 28, "PpFrame layout mismatch with C++");

struct PpInv {
    uint def_id;
    uint arg_base;
    uint total_args;
    uint num_named;
    uint inv_line;
    uint next_arg;
    uint body_start;
    uint body_cnt;
    ushort inv_hide;
    uchar flags;
    uchar _pad;
    ulong need_mask;
    ulong done_mask;
};
static_assert(sizeof(PpInv) == 56, "PpInv layout mismatch with C++");

struct PpArg {
    uint raw_start;
    uint raw_cnt;
    uint exp_start;
    uint exp_cnt;
};
static_assert(sizeof(PpArg) == 16, "PpArg layout mismatch with C++");

struct PpScratchLayout {
    uint stride;
    uint off_tok;    uint cap_tok;
    uint off_cap;    uint cap_cap;
    uint off_arena;  uint cap_arena;
    uint off_hide;   uint cap_hide;
    uint off_frames; uint cap_frames;
    uint off_inv;    uint cap_inv;
    uint off_args;   uint cap_args;
    uint off_out;    uint cap_out;
    uint off_caps;   uint cap_caps;
    uint off_path;   uint cap_path;
    uint off_dep_tab;
    uint off_dep_idx;
};
static_assert(sizeof(PpScratchLayout) == 92, "PpScratchLayout layout mismatch with C++");

struct PpExecControl {
    uint stage_bump;
    uint overflow_flags;
    uint next_chunk;
    uint dep_bump;
};
static_assert(sizeof(PpExecControl) == 16, "PpExecControl layout mismatch with C++");

struct PpPassParams {
    uint num_tus;
    uint max_vers_per_tu;
    uint max_chunks_per_tu;
    uint visited_words;
    uint num_chunks;
    uint num_predef_defs;
    uint stage_cap;
    uint work_count;
    uint p2_workers;
    uint dep_pool_cap;
    uint num_followers;
};
static_assert(sizeof(PpPassParams) == 44, "PpPassParams layout mismatch with C++");

// ============================================================
// Worker execution state (all pointers are device address space)
// ============================================================
struct PpExecState {
    // Scratch regions (per-worker slices, all in one unified-memory slab)
    device PpTok*       tok;
    uint                tok_cap;
    uint                tok_used;
    device PpTok*       cap_tok;
    uint                cap_cap;
    uint                cap_used;
    device uchar*       arena;
    uint                arena_cap;
    uint                arena_used;
    device PpHideNode*  hide;
    uint                hide_cap;
    uint                hide_used;
    device PpFrame*     frames;
    uint                frame_cap;
    uint                frame_sp;
    device PpInv*       invs;
    uint                inv_cap;
    uint                inv_sp;
    device PpArg*       args;
    uint                arg_cap;
    uint                arg_sp;
    device uchar*       out;
    uint                out_cap;
    uint                out_used;
    device uint*        caps;
    uint                caps_cap;
    uint                cap_depth;

    // Shared read-only inputs
    device const uchar*          vfs_data;
    device const uchar*          vmd_text;
    device const VfsMacroDef*    defs;
    device const VfsMacroParam*  params;
    device const VfsFileEntry*   files;
    device const char*           paths;
    device const VfsLookupSlot*  vfs_hash;
    device const uint*           inc_off;
    device const uint*           inc_len;
    uint                         hash_cap;
    uint                         num_inc_dirs;
    uint                         num_files;
    device uchar*                path_scratch;
    uint                         path_scratch_cap;

    // TU macro table snapshot
    device const PpMacroVer* vers;
    device const ushort*     htab;
    device const uint*       bloom;
    uint                     max_vers;
    uint                     htab_cap;
    uint                     epoch;

    // Context for dynamic predefined macros
    uint cur_file_id;
    uint defined_mode;
    uint token_mode;
    uint counter_val;
    uint overflow;
    uint err;

    // One-token lookahead pushback
    PpTok  pend_tok;
    ushort pend_hide;
    uint   pend_valid;

    // Pass 2 same-wave cache dependency recording (fixed 17 KB per worker,
    // only touched when expanding a representative chunk).
    device PpDepRec* dep_tab;
    device ushort*   dep_idx;
    uint             dep_used;
    uint             dep_recording;
    uint             dep_uncacheable;
};

#define PP_NOINLINE __attribute__((noinline))

inline void pp_record_dep(thread PpExecState& st, ulong h, int def_id) {
    if (st.dep_recording == 0u || st.dep_uncacheable != 0u) return;
    uint mask = PP2_DEP_HASH_SLOTS - 1u;
    uint slot = (uint)(h ^ (h >> 32)) & mask;
    for (uint probe = 0u; probe < 16u; probe++) {
        uint idx = (slot + probe) & mask;
        PpDepRec cur = st.dep_tab[idx];
        if (cur.pad == 0u) {
            if (st.dep_used >= PP2_MAX_DEPS_PER_CHUNK) {
                st.dep_uncacheable |= 2u;
                return;
            }
            PpDepRec nr;
            nr.name_hash = h;
            nr.def_id = def_id;
            nr.pad = 1u;
            st.dep_tab[idx] = nr;
            st.dep_idx[st.dep_used++] = (ushort)idx;
            return;
        }
        if (cur.name_hash == h) {
            if (cur.def_id != def_id) st.dep_uncacheable |= 8u; // defensive
            return;
        }
    }
    st.dep_uncacheable |= 4u; // probe chain > 16 -> graceful fallback
}

// ============================================================
// Small helpers
// ============================================================
inline ulong pp_hash_bytes(device const uchar* p, uint len) {
    ulong h = 14695981039346656037UL;
    for (uint i = 0; i < len; i++) {
        h ^= (ulong)p[i];
        h *= 1099511628211UL;
    }
    return h ? h : 1UL;
}

inline bool pp_bytes_eq(device const uchar* a, device const uchar* b, uint len) {
    for (uint i = 0; i < len; i++) if (a[i] != b[i]) return false;
    return true;
}

inline bool pp_tok_src_is_space(PpTok t) { return (t.meta & 1u) != 0u; }
inline uint pp_tok_src_kind(PpTok t) { return (uint)((t.meta >> 1u) & 3u); }

inline device const uchar* pp_tok_text(thread PpExecState& st, PpTok t) {
    uint sk = pp_tok_src_kind(t);
    if (sk == 0u) return st.vfs_data + t.off;
    if (sk == 1u) return st.vmd_text + t.off;
    return st.arena + t.off;
}

inline bool pp_tok_eq_lit(device const uchar* p, uint len, uint l0, uint l1, uint l2, uint l3) {
    // helper for <=4-byte literals
    (void)p;
    if (len != l0) return false;
    (void)l1; (void)l2; (void)l3;
    return true;
}

inline bool pp_is_hash_tok(thread PpExecState& st, PpTok t) {
    if (t.kind != (uchar)PT_PUNCT_M || t.len != 1u) return false;
    return pp_tok_text(st, t)[0] == '#';
}
inline bool pp_is_hashhash_tok(thread PpExecState& st, PpTok t) {
    if (t.kind != (uchar)PT_PUNCT_M || t.len != 2u) return false;
    device const uchar* p = pp_tok_text(st, t);
    return p[0] == '#' && p[1] == '#';
}
inline bool pp_is_comma_tok(thread PpExecState& st, PpTok t) {
    if (t.kind != (uchar)PT_PUNCT_M || t.len != 1u) return false;
    return pp_tok_text(st, t)[0] == ',';
}

// ============================================================
// Arena allocation / token construction
// ============================================================
inline uint pp_arena_alloc(thread PpExecState& st, uint n) {
    if (st.arena_used + n > st.arena_cap) {
        st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 8);
        return 0xFFFFFFFFu;
    }
    uint o = st.arena_used;
    st.arena_used += n;
    return o;
}

inline bool pp_append_tok(thread PpExecState& st, PpTok t) {
    if (st.tok_used >= st.tok_cap) {
        st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 9);
        return false;
    }
    st.tok[st.tok_used++] = t;
    return true;
}

inline bool pp_append_tok_raw(thread PpExecState& st, device const uchar* buf, uint len, uchar kind,
                              uint line, bool space_before)
{
    uint o = pp_arena_alloc(st, len);
    if (o == 0xFFFFFFFFu) return false;
    for (uint i = 0; i < len; i++) st.arena[o + i] = buf[i];
    PpTok t;
    t.off = o; t.len = len; t.hash = 0UL; t.line = line;
    t.hide_head = (ushort)PP_HIDE_EMPTY_M;
    t.kind = kind;
    t.meta = (uchar)(((uint)2u << 1u) | (space_before ? 1u : 0u));
    return pp_append_tok(st, t);
}

inline bool pp_make_one_tok(thread PpExecState& st, uint line) {
    uint o = pp_arena_alloc(st, 1u);
    if (o == 0xFFFFFFFFu) return false;
    st.arena[o] = '1';
    PpTok t;
    t.off = o; t.len = 1u; t.hash = 0UL; t.line = line;
    t.hide_head = (ushort)PP_HIDE_EMPTY_M;
    t.kind = (uchar)PT_NUM_M;
    t.meta = (uchar)(((uint)2u << 1u) | 1u);
    return pp_append_tok(st, t);
}

inline bool pp_make_stdc_version_tok(thread PpExecState& st, uint line) {
    uint o = pp_arena_alloc(st, 7u);
    if (o == 0xFFFFFFFFu) return false;
    st.arena[o + 0u] = '1';
    st.arena[o + 1u] = '9';
    st.arena[o + 2u] = '9';
    st.arena[o + 3u] = '9';
    st.arena[o + 4u] = '0';
    st.arena[o + 5u] = '1';
    st.arena[o + 6u] = 'L';
    PpTok t;
    t.off = o; t.len = 7u; t.hash = 0UL; t.line = line;
    t.hide_head = (ushort)PP_HIDE_EMPTY_M;
    t.kind = (uchar)PT_NUM_M;
    t.meta = (uchar)(((uint)2u << 1u) | 1u);
    return pp_append_tok(st, t);
}

inline bool pp_make_uint_tok(thread PpExecState& st, uint line, ulong v, uint suffix_chars) {
    uchar tmp[24];
    uint n = 0;
    if (v == 0UL) tmp[n++] = '0';
    else {
        uchar rev[24];
        uint rn = 0;
        while (v > 0UL) { rev[rn++] = (uchar)('0' + (v % 10UL)); v /= 10UL; }
        while (rn > 0u) tmp[n++] = rev[--rn];
    }
    if (suffix_chars == 1u) tmp[n++] = 'L';
    uint o = pp_arena_alloc(st, n);
    if (o == 0xFFFFFFFFu) return false;
    for (uint i = 0; i < n; i++) st.arena[o + i] = tmp[i];
    PpTok t;
    t.off = o; t.len = n; t.hash = 0UL; t.line = line;
    t.hide_head = (ushort)PP_HIDE_EMPTY_M;
    t.kind = (uchar)PT_NUM_M;
    t.meta = (uchar)(((uint)2u << 1u) | 1u);
    return pp_append_tok(st, t);
}

// ============================================================
// Hideset pool (immutable linked chains)
// ============================================================
inline bool pp_hide_contains(device const PpHideNode* pool, ushort head, uint h32) {
    uint guard = 0u;
    while (head != (ushort)PP_HIDE_EMPTY_M && guard < 512u) {
        PpHideNode nd = pool[head];
        if (nd.h32 == h32) return true;
        head = nd.parent;
        guard++;
    }
    return false;
}

inline ushort pp_hide_add(thread PpExecState& st, ushort head, uint h32) {
    if (pp_hide_contains(st.hide, head, h32)) return head;
    if (st.hide_used >= st.hide_cap || st.hide_used >= 0xFFFEu) {
        st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 10);
        return head;
    }
    ushort idx = (ushort)st.hide_used++;
    st.hide[idx].h32 = h32;
    st.hide[idx].parent = head;
    st.hide[idx]._pad = 0;
    return idx;
}

inline ushort pp_hide_union(thread PpExecState& st, ushort a, ushort b) {
    if (a == (ushort)PP_HIDE_EMPTY_M) return b;
    if (b == (ushort)PP_HIDE_EMPTY_M) return a;
    if (a == b) return a;
    ushort r = a;
    ushort cur = b;
    uint guard = 0u;
    while (cur != (ushort)PP_HIDE_EMPTY_M && guard < 128u) {
        PpHideNode nd = st.hide[cur];
        r = pp_hide_add(st, r, nd.h32);
        cur = nd.parent;
        guard++;
    }
    return r;
}

inline ushort pp_eff_hide(thread PpExecState& st, ushort token_hide, ushort frame_hide) {
    if (token_hide == (ushort)PP_HIDE_EMPTY_M) return frame_hide;
    if (frame_hide == (ushort)PP_HIDE_EMPTY_M) return token_hide;
    if (token_hide == frame_hide) return token_hide;
    return pp_hide_union(st, token_hide, frame_hide);
}

// ============================================================
// Tokenizer (C99 preprocessing tokens; strips comments/splices)
// ============================================================
inline bool pp_splice_at(device const uchar* b, uint pos, uint end, uint& adv) {
    if (pos + 1u < end && b[pos] == '\\') {
        if (b[pos + 1u] == '\n') { adv = 2u; return true; }
        if (pos + 2u < end && b[pos + 1u] == '\r' && b[pos + 2u] == '\n') { adv = 3u; return true; }
    }
    return false;
}

inline bool pp_materialize_splices(thread PpExecState& st, device const uchar* b, uint s, uint e,
                                   uint& out_off, uint& out_len)
{
    uint n = 0u;
    uint p = s;
    while (p < e) {
        uint adv;
        if (pp_splice_at(b, p, e, adv)) { p += adv; continue; }
        p++; n++;
    }
    uint o = pp_arena_alloc(st, n);
    if (o == 0xFFFFFFFFu) return false;
    p = s;
    uint q = o;
    while (p < e) {
        uint adv;
        if (pp_splice_at(b, p, e, adv)) { p += adv; continue; }
        st.arena[q++] = b[p++];
    }
    out_off = o;
    out_len = n;
    return true;
}

inline bool pp_is_quote_prefix(device const uchar* b, uint pos, uint end, uint& prefix_len, uchar& quote) {
    uchar c = b[pos];
    if (c == '"' || c == '\'') { prefix_len = 0u; quote = c; return true; }
    if (c == 'L' && pos + 1u < end && (b[pos + 1u] == '"' || b[pos + 1u] == '\'')) {
        prefix_len = 1u; quote = b[pos + 1u]; return true;
    }
    if (c == 'u' && pos + 1u < end && (b[pos + 1u] == '"' || b[pos + 1u] == '\'')) {
        prefix_len = 1u; quote = b[pos + 1u]; return true;
    }
    if (c == 'U' && pos + 1u < end && (b[pos + 1u] == '"' || b[pos + 1u] == '\'')) {
        prefix_len = 1u; quote = b[pos + 1u]; return true;
    }
    if (c == 'u' && pos + 2u < end && b[pos + 1u] == '8' &&
        (b[pos + 2u] == '"' || b[pos + 2u] == '\'')) {
        prefix_len = 2u; quote = b[pos + 2u]; return true;
    }
    return false;
}

PP_NOINLINE inline bool pp_lex_next(thread PpExecState& st,
                        device const uchar* b, uint base_kind,
                        uint& pos, uint end, uint& line, PpTok& out)
{
    bool saw_space = false;
    // Skip whitespace, comments, and line splices.
    while (pos < end) {
        uint adv;
        if (pp_splice_at(b, pos, end, adv)) { line++; pos += adv; saw_space = true; continue; }
        uchar c = b[pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v') { pos++; saw_space = true; continue; }
        if (c == '\n') { pos++; line++; saw_space = true; continue; }
        if (c == '/' && pos + 1u < end && b[pos + 1u] == '/') {
            saw_space = true; pos += 2u;
            while (pos < end) {
                if (pp_splice_at(b, pos, end, adv)) { line++; pos += adv; continue; }
                if (b[pos] == '\n') { pos++; line++; break; }
                pos++;
            }
            continue;
        }
        if (c == '/' && pos + 1u < end && b[pos + 1u] == '*') {
            saw_space = true; pos += 2u;
            while (pos < end) {
                if (pp_splice_at(b, pos, end, adv)) { line++; pos += adv; continue; }
                if (b[pos] == '*' && pos + 1u < end && b[pos + 1u] == '/') { pos += 2u; break; }
                if (b[pos] == '\n') line++;
                pos++;
            }
            continue;
        }
        break;
    }
    if (pos >= end) return false;

    uint tstart = pos;
    uint tline = line;
    uint prefix_len = 0u;
    uchar quote = 0u;

    // String / character literal (with optional L/u/U/u8 prefix)
    if (pp_is_quote_prefix(b, pos, end, prefix_len, quote)) {
        uint rp = pos + prefix_len + 1u; // past opening quote
        bool has_sp = false;
        bool closed = false;
        while (rp < end) {
            uint adv;
            if (pp_splice_at(b, rp, end, adv)) { has_sp = true; line++; rp += adv; continue; }
            uchar ch = b[rp];
            if (ch == quote) { rp++; closed = true; break; }
            if (ch == '\n') { break; }
            if (ch == '\\') {
                rp++;
                if (rp < end) {
                    if (pp_splice_at(b, rp, end, adv)) { has_sp = true; line++; rp += adv; continue; }
                    rp++;
                }
                continue;
            }
            rp++;
        }
        (void)closed;
        uint olen = rp - tstart;
        uint ooff = tstart;
        if (has_sp) {
            if (!pp_materialize_splices(st, b, tstart, rp, ooff, olen)) return false;
        }
        out.off = ooff;
        out.len = olen;
        out.hash = 0UL;
        out.line = tline;
        out.hide_head = (ushort)PP_HIDE_EMPTY_M;
        out.kind = (quote == '"') ? (uchar)PT_STR_M : (uchar)PT_CHR_M;
        out.meta = (uchar)(((base_kind) << 1u) | (saw_space ? 1u : 0u));
        if (has_sp) out.meta = (uchar)(((uint)2u << 1u) | (saw_space ? 1u : 0u));
        pos = rp;
        return true;
    }

    uchar c = b[pos];

    // Identifier
    if (pp_is_ident_start(c)) {
        uint rp = pos;
        bool has_sp = false;
        uint n = 0u;
        while (rp < end) {
            uint adv;
            if (pp_splice_at(b, rp, end, adv)) { has_sp = true; line++; rp += adv; continue; }
            uchar ch = b[rp];
            bool ok = (n == 0u) ? pp_is_ident_start(ch) : pp_is_ident_cont(ch);
            if (!ok) break;
            rp++; n++;
        }
        uint olen = rp - tstart;
        uint ooff = tstart;
        device const uchar* hp = b + tstart;
        if (has_sp) {
            if (!pp_materialize_splices(st, b, tstart, rp, ooff, olen)) return false;
            hp = st.arena + ooff;
        }
        out.off = ooff;
        out.len = olen;
        out.hash = pp_hash_bytes(hp, olen);
        out.line = tline;
        out.hide_head = (ushort)PP_HIDE_EMPTY_M;
        out.kind = (uchar)PT_IDENT_M;
        out.meta = (uchar)((((has_sp ? 2u : base_kind)) << 1u) | (saw_space ? 1u : 0u));
        pos = rp;
        return true;
    }

    // pp-number
    bool num_start = pp_is_digit(c) ||
                     (c == '.' && pos + 1u < end && pp_is_digit(b[pos + 1u]));
    if (num_start) {
        uint rp = pos;
        bool has_sp = false;
        uint n = 0u;
        bool expect_sign = false;
        while (rp < end) {
            uint adv;
            if (pp_splice_at(b, rp, end, adv)) { has_sp = true; line++; rp += adv; continue; }
            uchar ch = b[rp];
            if (n == 0u) {
                if (pp_is_digit(ch) || ch == '.') {
                    rp++; n++; expect_sign = false; continue;
                }
                break;
            }
            if (pp_is_ident_cont(ch)) {
                expect_sign = (ch == 'e' || ch == 'E' || ch == 'p' || ch == 'P');
                rp++; n++; continue;
            }
            if (ch == '.') { expect_sign = false; rp++; n++; continue; }
            if (expect_sign && (ch == '+' || ch == '-')) {
                expect_sign = false; rp++; n++; continue;
            }
            break;
        }
        uint olen = rp - tstart;
        uint ooff = tstart;
        if (has_sp) {
            if (!pp_materialize_splices(st, b, tstart, rp, ooff, olen)) return false;
        }
        out.off = ooff;
        out.len = olen;
        out.hash = 0UL;
        out.line = tline;
        out.hide_head = (ushort)PP_HIDE_EMPTY_M;
        out.kind = (uchar)PT_NUM_M;
        out.meta = (uchar)((((has_sp ? 2u : base_kind)) << 1u) | (saw_space ? 1u : 0u));
        pos = rp;
        return true;
    }

    // Punctuator (maximal munch for C99 operators)
    uint plen = 1u;
    if (pos + 2u < end) {
        uchar c1 = b[pos + 1u], c2 = b[pos + 2u];
        if ((c == '.' && c1 == '.' && c2 == '.') ||
            (c == '<' && c1 == '<' && c2 == '=') ||
            (c == '>' && c1 == '>' && c2 == '=')) {
            plen = 3u;
        }
    }
    if (plen == 1u && pos + 1u < end) {
        uchar c1 = b[pos + 1u];
        bool two = false;
        if (c == '-' && (c1 == '>' || c1 == '-' || c1 == '=')) two = true;
        else if (c == '+' && (c1 == '+' || c1 == '=')) two = true;
        else if (c == '&' && (c1 == '&' || c1 == '=')) two = true;
        else if (c == '|' && (c1 == '|' || c1 == '=')) two = true;
        else if (c == '=' && c1 == '=') two = true;
        else if (c == '!' && c1 == '=') two = true;
        else if (c == '<' && (c1 == '<' || c1 == '=')) two = true;
        else if (c == '>' && (c1 == '>' || c1 == '=')) two = true;
        else if (c == '*' && c1 == '=') two = true;
        else if (c == '/' && c1 == '=') two = true;
        else if (c == '%' && c1 == '=') two = true;
        else if (c == '^' && c1 == '=') two = true;
        else if (c == '#' && c1 == '#') two = true;
        if (two) plen = 2u;
    }
    out.off = tstart;
    out.len = plen;
    out.hash = 0UL;
    out.line = tline;
    out.hide_head = (ushort)PP_HIDE_EMPTY_M;
    out.kind = (uchar)PT_PUNCT_M;
    out.meta = (uchar)(((base_kind) << 1u) | (saw_space ? 1u : 0u));
    pos = tstart + plen;
    return true;
}

// ============================================================
// Frames & token pop
// ============================================================
inline bool pp_push_frame(thread PpExecState& st, uchar kind, uchar base,
                          uint pos, uint end, uint line, ushort hide,
                          uint op, uint sel, uint aux)
{
    if (st.frame_sp >= st.frame_cap) {
        st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 11);
        return false;
    }
    uint i = st.frame_sp++;
    PpFrame f;
    f.pos = pos; f.end = end; f.line = line; f.aux = aux;
    f.op = op; f.sel = sel;
    f.hide_head = hide; f.kind = kind; f.base = base;
    st.frames[i] = f;
    return true;
}

inline void pp_push_src_frame(thread PpExecState& st, uchar base_sel, uint off, uint len,
                              uint line, ushort hide)
{
    if (!pp_push_frame(st, (uchar)PF_SRC_M, base_sel, off, off + len, line, hide, 0u, 0u, 0u)) return;
}

inline void pp_push_tok_frame(thread PpExecState& st, uint start, uint end_idx, ushort hide)
{
    if (start >= end_idx) return;
    pp_push_frame(st, (uchar)PF_TOK_M, 0u, start, end_idx, 0u, hide, 0u, 0u, 0u);
}

inline bool pp_push_cont(thread PpExecState& st, uint op, uint sel, uint aux, ushort hide) {
    return pp_push_frame(st, (uchar)PF_CONT_M, 0u, 0u, 0u, 0u, hide, op, sel, aux);
}

inline void pp_unget_token(thread PpExecState& st, PpTok t, ushort hide) {
    st.pend_tok = t;
    st.pend_hide = hide;
    st.pend_valid = 1u;
}

inline void pp_reclaim_pools(thread PpExecState& st) {
    if (st.tok_used < 512u && st.hide_used < 512u) return;
    if (st.cap_depth != 0u || st.inv_sp != 0u || st.arg_sp != 0u || st.pend_valid != 0u) return;
    uint max_tok = 0u;
    uint max_h = 0u;
    for (uint fi = 0u; fi < st.frame_sp; fi++) {
        if (st.frames[fi].kind == (uchar)PF_TOK_M && st.frames[fi].end > max_tok) {
            max_tok = st.frames[fi].end;
        }
        ushort hh = st.frames[fi].hide_head;
        if (hh != (ushort)PP_HIDE_EMPTY_M && (uint)hh + 1u > max_h) max_h = (uint)hh + 1u;
    }
    if (max_tok < st.tok_used) st.tok_used = max_tok;
    if (st.tok_used == 0u) {
        if (max_h < st.hide_used) st.hide_used = max_h;
    } else if (st.hide_used >= (st.hide_cap >> 1)) {
        for (uint ti = 0u; ti < st.tok_used; ti++) {
            ushort hh = st.tok[ti].hide_head;
            if (hh != (ushort)PP_HIDE_EMPTY_M && (uint)hh + 1u > max_h) max_h = (uint)hh + 1u;
        }
        if (max_h < st.hide_used) st.hide_used = max_h;
    }
}

PP_NOINLINE inline bool pp_pop_next_token(thread PpExecState& st, PpTok& out, ushort& out_hide) {
    if (st.pend_valid) {
        st.pend_valid = 0u;
        out = st.pend_tok;
        out_hide = st.pend_hide;
        return true;
    }
    while (st.frame_sp > 0u) {
        uint idx = st.frame_sp - 1u;
        uchar kind = st.frames[idx].kind;
        if (kind == (uchar)PF_CONT_M) return false;
        if (kind == (uchar)PF_TOK_M) {
            uint p = st.frames[idx].pos;
            uint e = st.frames[idx].end;
            if (p >= e) {
                st.frame_sp--;
                continue;
            }
            PpTok t = st.tok[p];
            st.frames[idx].pos = p + 1u;
            out = t;
            out_hide = st.frames[idx].hide_head;
            return true;
        }
        uchar base_sel = st.frames[idx].base;
        device const uchar* base = (base_sel == 0u) ? st.vfs_data : st.vmd_text;
        uint p = st.frames[idx].pos;
        uint e = st.frames[idx].end;
        uint ln = st.frames[idx].line;
        PpTok t;
        if (pp_lex_next(st, base, (uint)base_sel, p, e, ln, t)) {
            st.frames[idx].pos = p;
            st.frames[idx].line = ln;
            out = t;
            out_hide = st.frames[idx].hide_head;
            return true;
        }
        st.frames[idx].pos = p;
        st.frames[idx].line = ln;
        st.frame_sp--;
    }
    return false;
}

// ============================================================
// Per-TU macro table lookup (epoch-aware, Bloom guarded)
// ============================================================
inline bool pp_bloom_test_tu(device const uint* bloom, ulong h) {
    uint b1 = (uint)h & PP1_BLOOM_MASK;
    uint b2 = (uint)(h >> 32) & PP1_BLOOM_MASK;
    return (((bloom[b1 >> 5] >> (b1 & 31u)) & 1u) != 0u) &&
           (((bloom[b2 >> 5] >> (b2 & 31u)) & 1u) != 0u);
}

PP_NOINLINE inline int pp_lookup_active_nobloom(thread PpExecState& st, device const uchar* name, uint len, ulong h) {
    uint bucket = (uint)h & (st.htab_cap - 1u);
    ushort cur = st.htab[bucket];
    ushort tag = (ushort)(h >> 32);
    uint guard = 0u;
    while (cur != (ushort)PP_HASH_EMPTY_M && guard < st.max_vers) {
        PpMacroVer mv = st.vers[cur];
        if (mv.tag16 == tag && mv.def_epoch <= st.epoch && st.epoch < mv.undef_epoch) {
            VfsMacroDef d = st.defs[mv.def_id];
            if (d.name_hash == h && d.name_len == len &&
                pp_bytes_eq(st.vmd_text + d.name_off, name, len)) {
                return (int)mv.def_id;
            }
        }
        cur = mv.next;
        guard++;
    }
    return -1;
}

PP_NOINLINE inline int pp_lookup_macro_by_name(thread PpExecState& st, device const uchar* name, uint len, ulong h) {
    if (!pp_bloom_test_tu(st.bloom, h)) {
        pp_record_dep(st, h, -1);
        return -1;
    }
    int did = pp_lookup_active_nobloom(st, name, len, h);
    pp_record_dep(st, h, did);
    return did;
}

PP_NOINLINE inline int pp_lookup_macro_tok(thread PpExecState& st, PpTok t) {
    if (t.kind != (uchar)PT_IDENT_M) return -1;
    return pp_lookup_macro_by_name(st, pp_tok_text(st, t), t.len, t.hash);
}

// ============================================================
// Builtin identifier checks (explicit byte compares, no recursion)
// ============================================================
inline bool pp_is_defined_kw(device const uchar* p, uint len) {
    return len == 7u && p[0] == 'd' && p[1] == 'e' && p[2] == 'f' && p[3] == 'i' &&
           p[4] == 'n' && p[5] == 'e' && p[6] == 'd';
}
inline bool pp_is_builtin_line(device const uchar* p, uint len) {
    return len == 8u && p[0] == '_' && p[1] == '_' && p[2] == 'L' && p[3] == 'I' &&
           p[4] == 'N' && p[5] == 'E' && p[6] == '_' && p[7] == '_';
}
inline bool pp_is_builtin_file(device const uchar* p, uint len) {
    return len == 8u && p[0] == '_' && p[1] == '_' && p[2] == 'F' && p[3] == 'I' &&
           p[4] == 'L' && p[5] == 'E' && p[6] == '_' && p[7] == '_';
}
inline bool pp_is_builtin_counter(device const uchar* p, uint len) {
    return len == 11u && p[0] == '_' && p[1] == '_' && p[2] == 'C' && p[3] == 'O' &&
           p[4] == 'U' && p[5] == 'N' && p[6] == 'T' && p[7] == 'E' && p[8] == 'R' &&
           p[9] == '_' && p[10] == '_';
}
inline bool pp_is_builtin_stdc(device const uchar* p, uint len) {
    return len == 8u && p[0] == '_' && p[1] == '_' && p[2] == 'S' && p[3] == 'T' &&
           p[4] == 'D' && p[5] == 'C' && p[6] == '_' && p[7] == '_';
}
inline bool pp_is_builtin_stdc_ver(device const uchar* p, uint len) {
    return len == 16u && p[0] == '_' && p[1] == '_' && p[2] == 'S' && p[3] == 'T' &&
           p[4] == 'D' && p[5] == 'C' && p[6] == '_' && p[7] == 'V' && p[8] == 'E' &&
           p[9] == 'R' && p[10] == 'S' && p[11] == 'I' && p[12] == 'O' && p[13] == 'N' &&
           p[14] == '_' && p[15] == '_';
}

inline bool pp_is_builtin_defined_name(device const uchar* p, uint len) {
    return pp_is_builtin_line(p, len) || pp_is_builtin_file(p, len) ||
           pp_is_builtin_counter(p, len) || pp_is_builtin_stdc(p, len) ||
           pp_is_builtin_stdc_ver(p, len);
}

// ============================================================
// Output emission
// ============================================================
inline void pp_emit_tok(thread PpExecState& st, PpTok t, ushort base_hide) {
    if (t.kind == PP_TOK_PLACEMARKER_M) return;
    if (st.cap_depth > 0u) {
        if (st.cap_used >= st.cap_cap) {
            st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 14);
            return;
        }
        PpTok c = t;
        if (t.kind == (uchar)PT_IDENT_M && base_hide != (ushort)PP_HIDE_EMPTY_M) {
            c.hide_head = pp_eff_hide(st, t.hide_head, base_hide);
        }
        st.cap_tok[st.cap_used++] = c;
    } else {
        if (st.out == (device uchar*)0) return;
        device const uchar* p = pp_tok_text(st, t);
        uint len = t.len;
        if (st.out_used + len + 1u > st.out_cap) {
            st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 15);
            return;
        }
        for (uint i = 0; i < len; i++) st.out[st.out_used++] = p[i];
        st.out[st.out_used++] = ' ';
    }
}

// ============================================================
// Parameter matching & arg helpers
// ============================================================
PP_NOINLINE inline int pp_param_index(thread PpExecState& st, VfsMacroDef def, PpTok t) {
    if (t.kind != (uchar)PT_IDENT_M) return -1;
    uint named = (uint)def.num_params;
    bool is_var = (def.is_variadic != 0u);
    bool has_nva = (def.has_named_va != 0u);
    uint nstored = named + ((is_var && has_nva) ? 1u : 0u);
    device const uchar* tptr = pp_tok_text(st, t);
    for (uint i = 0; i < nstored; i++) {
        VfsMacroParam pm = st.params[def.param_start + i];
        if (pm.hash == t.hash && pm.len == t.len &&
            pp_bytes_eq(st.vmd_text + pm.off, tptr, t.len)) {
            return (int)i;
        }
    }
    if (is_var && !has_nva) {
        device const uchar* p = tptr;
        uint len = t.len;
        bool is_va = len == 11u && p[0] == '_' && p[1] == '_' && p[2] == 'V' && p[3] == 'A' &&
                     p[4] == '_' && p[5] == 'A' && p[6] == 'R' && p[7] == 'G' && p[8] == 'S' &&
                     p[9] == '_' && p[10] == '_';
        if (is_va) return (int)named;
    }
    return -1;
}

inline void pp_append_arg_range(thread PpExecState& st, uint start, uint cnt) {
    for (uint i = 0; i < cnt; i++) {
        if (st.tok_used >= st.tok_cap) { st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 16); return; }
        PpTok t = st.tok[start + i];
        st.tok[st.tok_used++] = t;
    }
}

inline void pp_append_arg(thread PpExecState& st, PpInv inv, uint p, bool use_exp) {
    PpArg ae = st.args[inv.arg_base + p];
    if (use_exp && ae.exp_cnt > 0u) {
        pp_append_arg_range(st, ae.exp_start, ae.exp_cnt);
    } else if (use_exp && ae.exp_cnt == 0u && ((inv.need_mask >> p) & 1UL) != 0UL) {
        // pre-expanded to empty
        return;
    } else {
        pp_append_arg_range(st, ae.raw_start, ae.raw_cnt);
    }
}

// Stringify raw argument tokens into a string literal token (arena backed).
PP_NOINLINE inline bool pp_make_stringified(thread PpExecState& st, PpInv inv, uint p, PpTok& out, bool space_before) {
    PpArg ae = st.args[inv.arg_base + p];
    uint need = 2u;
    bool prev_alnum = false;
    for (uint i = 0; i < ae.raw_cnt; i++) {
        PpTok t = st.tok[ae.raw_start + i];
        bool cur_alnum = (t.kind == (uchar)PT_IDENT_M || t.kind == (uchar)PT_NUM_M);
        if (i > 0u && (pp_tok_src_is_space(t) || (prev_alnum && cur_alnum))) need += 1u;
        bool esc_tok = (t.kind == (uchar)PT_STR_M || t.kind == (uchar)PT_CHR_M);
        device const uchar* p2 = pp_tok_text(st, t);
        for (uint k = 0; k < t.len; k++) {
            uchar ch = p2[k];
            need += (esc_tok && (ch == '\\' || ch == '"')) ? 2u : 1u;
        }
        prev_alnum = cur_alnum;
    }
    uint o = pp_arena_alloc(st, need);
    if (o == 0xFFFFFFFFu) return false;
    uint q = o;
    st.arena[q++] = '"';
    prev_alnum = false;
    for (uint i = 0; i < ae.raw_cnt; i++) {
        PpTok t = st.tok[ae.raw_start + i];
        bool cur_alnum = (t.kind == (uchar)PT_IDENT_M || t.kind == (uchar)PT_NUM_M);
        if (i > 0u && (pp_tok_src_is_space(t) || (prev_alnum && cur_alnum))) st.arena[q++] = ' ';
        bool esc_tok = (t.kind == (uchar)PT_STR_M || t.kind == (uchar)PT_CHR_M);
        device const uchar* p2 = pp_tok_text(st, t);
        for (uint k = 0; k < t.len; k++) {
            uchar ch = p2[k];
            if (esc_tok && (ch == '\\' || ch == '"')) { st.arena[q++] = '\\'; st.arena[q++] = ch; }
            else st.arena[q++] = ch;
        }
        prev_alnum = cur_alnum;
    }
    st.arena[q++] = '"';
    out.off = o;
    out.len = need;
    out.hash = 0UL;
    out.line = inv.inv_line;
    out.hide_head = (ushort)PP_HIDE_EMPTY_M;
    out.kind = (uchar)PT_STR_M;
    out.meta = (uchar)(((uint)2u << 1u) | (space_before ? 1u : 0u));
    return true;
}

// Paste two tokens by concatenating spellings into arena and re-lexing.
// Placemarker operands follow C99 6.10.3.3: placemarker ## X = X, X ## placemarker = X.
PP_NOINLINE inline void pp_do_paste(thread PpExecState& st, PpTok left, PpTok right, uint line) {
    // Remove the previous result token (left side is always last emitted).
    if (st.tok_used == 0u) return;
    if (left.kind == PP_TOK_PLACEMARKER_M) {
        if (right.kind != PP_TOK_PLACEMARKER_M) st.tok[st.tok_used - 1u] = right;
        return;
    }
    if (right.kind == PP_TOK_PLACEMARKER_M) return;
    st.tok_used--;
    device const uchar* lp = pp_tok_text(st, left);
    device const uchar* rp = pp_tok_text(st, right);
    uint n = left.len + right.len;
    uint o = pp_arena_alloc(st, n);
    if (o == 0xFFFFFFFFu) return;
    for (uint i = 0; i < left.len; i++) st.arena[o + i] = lp[i];
    for (uint i = 0; i < right.len; i++) st.arena[o + left.len + i] = rp[i];
    uint p = o;
    uint end = o + n;
    uint ln = line;
    bool emitted = false;
    for (uint guard = 0; guard < 8u && p < end; guard++) {
        PpTok nt;
        if (!pp_lex_next(st, st.arena, 2u, p, end, ln, nt)) break;
        nt.hide_head = (ushort)PP_HIDE_EMPTY_M;
        nt.line = line;
        if (!emitted) {
            nt.meta = (uchar)((nt.meta & ~1u) | (left.meta & 1u));
            emitted = true;
        }
        if (!pp_append_tok(st, nt)) break;
    }
    if (!emitted) {
        PpTok t = left;
        pp_append_tok(st, t);
    }
}

// ============================================================
// Lex/scan macro definition body into tok pool & compute need_mask
// ============================================================
PP_NOINLINE inline bool pp_prepare_inv(thread PpExecState& st, uint inv_idx, uint def_id) {
    PpInv inv = st.invs[inv_idx];
    VfsMacroDef def = st.defs[def_id];
    inv.def_id = def_id;
    inv.inv_line = inv.inv_line; // preserved
    uint named = (uint)def.num_params;
    bool is_var = (def.is_variadic != 0u);
    uint total = named + (is_var ? 1u : 0u);
    inv.num_named = named;
    inv.total_args = total;

    // Lex body tokens into tok_pool.
    uint bstart = st.tok_used;
    device const uchar* base = st.vmd_text;
    uint p = def.body_off;
    uint e = def.body_off + def.body_len;
    uint line = inv.inv_line;
    uint cnt = 0u;
    while (p < e) {
        PpTok bt;
        if (!pp_lex_next(st, base, 1u, p, e, line, bt)) break;
        bt.line = inv.inv_line;
        bt.hide_head = (ushort)PP_HIDE_EMPTY_M;
        if (!pp_append_tok(st, bt)) { return false; }
        cnt++;
    }
    inv.body_start = bstart;
    inv.body_cnt = cnt;

    // Determine which parameters are used not directly adjacent to # or ##.
    ulong need = 0UL;
    for (uint j = 0; j < cnt; j++) {
        PpTok bt = st.tok[bstart + j];
        if (bt.kind != (uchar)PT_IDENT_M) continue;
        int pi = pp_param_index(st, def, bt);
        if (pi < 0) continue;
        uint pidx = (uint)pi;
        bool raw = false;
        if (j > 0u) {
            PpTok prev = st.tok[bstart + j - 1u];
            if (pp_is_hash_tok(st, prev) || pp_is_hashhash_tok(st, prev)) raw = true;
        }
        if (j + 1u < cnt) {
            PpTok next = st.tok[bstart + j + 1u];
            if (pp_is_hashhash_tok(st, next)) raw = true;
        }
        // GNU `, ## __VA_ARGS__` / `, ##args`: when non-empty the variadic arg
        // is expanded normally; when empty the comma is elided.
        if (raw && is_var && pidx == named && j >= 2u) {
            PpTok prev = st.tok[bstart + j - 1u];
            PpTok prev2 = st.tok[bstart + j - 2u];
            if (pp_is_hashhash_tok(st, prev) && pp_is_comma_tok(st, prev2)) raw = false;
        }
        if (!raw && pidx < 64u) need |= (1UL << pidx);
    }
    inv.need_mask = need;
    inv.done_mask = 0UL;
    inv.next_arg = 0u;
    st.invs[inv_idx] = inv;
    return true;
}

// Process an object-like macro replacement list that contains '#': perform
// token pasting (##) on the raw replacement list, then push for rescanning.
PP_NOINLINE inline void pp_process_object_paste(thread PpExecState& st, VfsMacroDef def,
                                                uint line, ushort new_hide)
{
    uint bstart = st.tok_used;
    device const uchar* base = st.vmd_text;
    uint p = def.body_off;
    uint e = def.body_off + def.body_len;
    uint ln = line;
    uint bcnt = 0u;
    while (p < e) {
        PpTok bt;
        if (!pp_lex_next(st, base, 1u, p, e, ln, bt)) break;
        bt.line = line;
        bt.hide_head = (ushort)PP_HIDE_EMPTY_M;
        if (!pp_append_tok(st, bt)) return;
        bcnt++;
    }
    uint out_start = st.tok_used;
    uint j = 0u;
    while (j < bcnt) {
        if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u) return;
        PpTok bt = st.tok[bstart + j];
        if (pp_is_hashhash_tok(st, bt)) {
            if (st.tok_used <= out_start) { j++; continue; }
            if (j + 1u >= bcnt) { j++; continue; }
            PpTok left = st.tok[st.tok_used - 1u];
            PpTok right = st.tok[bstart + j + 1u];
            pp_do_paste(st, left, right, line);
            j += 2u;
            continue;
        }
        if (!pp_append_tok(st, bt)) return;
        j++;
    }
    uint out_cnt = st.tok_used - out_start;
    if (out_cnt > 0u) {
        pp_push_tok_frame(st, out_start, out_start + out_cnt, new_hide);
    }
}

// ============================================================
// Forward declarations of engine helpers
// ============================================================
PP_NOINLINE inline void pp_process_token(thread PpExecState& st, PpTok t, ushort frame_hide);
PP_NOINLINE inline void pp_handle_cont(thread PpExecState& st);
PP_NOINLINE inline void pp_build_substitution_and_push(thread PpExecState& st, uint inv_idx) {
    PpInv inv = st.invs[inv_idx];
    VfsMacroDef def = st.defs[inv.def_id];
    uint out_start = st.tok_used;
    uint bstart = inv.body_start;
    uint bcnt = inv.body_cnt;
    uint j = 0u;
    bool aborted = false;
    PpTok pm;
    pm.off = 0u; pm.len = 0u; pm.hash = 0UL; pm.line = inv.inv_line;
    pm.hide_head = (ushort)PP_HIDE_EMPTY_M;
    pm.kind = PP_TOK_PLACEMARKER_M;
    pm.meta = 0u;
    while (j < bcnt) {
        if (st.overflow != 0u) { aborted = true; break; }
        PpTok bt = st.tok[bstart + j];
        // '#' parameter stringification
        if (pp_is_hash_tok(st, bt) && j + 1u < bcnt) {
            PpTok nt = st.tok[bstart + j + 1u];
            int pi = pp_param_index(st, def, nt);
            if (pi >= 0) {
                PpTok strt;
                bool sb = ((bt.meta & 1u) != 0u);
                if (pp_make_stringified(st, inv, (uint)pi, strt, sb)) {
                    if (!pp_append_tok(st, strt)) { aborted = true; break; }
                }
                j += 2u;
                continue;
            }
        }
        // '##' token pasting
        if (pp_is_hashhash_tok(st, bt)) {
            if (st.tok_used <= out_start) { j++; continue; } // leading ##
            if (j + 1u >= bcnt) { j++; continue; }
            PpTok nt = st.tok[bstart + j + 1u];
            int pi = (nt.kind == (uchar)PT_IDENT_M) ? pp_param_index(st, def, nt) : -1;
            bool is_var_slot = (pi >= 0) && def.is_variadic && ((uint)pi == (uint)def.num_params);
            PpTok left = st.tok[st.tok_used - 1u];
            if (is_var_slot && pp_is_comma_tok(st, left)) {
                PpArg ae = st.args[inv.arg_base + (uint)pi];
                if (ae.raw_cnt == 0u) {
                    st.tok_used--; // GNU comma elision
                    j += 2u;
                    continue;
                }
                // Non-empty variadic: substitute expanded tokens (comma remains)
                bool use_exp = ((inv.need_mask >> (uint)pi) & 1UL) != 0UL;
                pp_append_arg(st, inv, (uint)pi, use_exp);
                j += 2u;
                continue;
            }
            if (pi >= 0) {
                // Operand adjacent to ## always uses the raw argument tokens.
                PpArg ae = st.args[inv.arg_base + (uint)pi];
                if (ae.raw_cnt == 0u) {
                    pp_do_paste(st, left, pm, inv.inv_line);
                } else {
                    PpTok first = st.tok[ae.raw_start];
                    pp_do_paste(st, left, first, inv.inv_line);
                    if (ae.raw_cnt > 1u) {
                        pp_append_arg_range(st, ae.raw_start + 1u, ae.raw_cnt - 1u);
                    }
                }
                j += 2u;
                continue;
            }
            pp_do_paste(st, left, nt, inv.inv_line);
            j += 2u;
            continue;
        }
        if (bt.kind == (uchar)PT_IDENT_M) {
            int pi = pp_param_index(st, def, bt);
            if (pi >= 0) {
                uint pidx = (uint)pi;
                bool next_paste = (j + 1u < bcnt) &&
                                  pp_is_hashhash_tok(st, st.tok[bstart + j + 1u]);
                if (next_paste) {
                    // Left operand of ##: raw argument tokens, or placemarker if empty.
                    PpArg ae = st.args[inv.arg_base + pidx];
                    if (ae.raw_cnt == 0u) {
                        if (!pp_append_tok(st, pm)) { aborted = true; break; }
                    } else {
                        uint before = st.tok_used;
                        pp_append_arg_range(st, ae.raw_start, ae.raw_cnt);
                        if (st.tok_used > before && (bt.meta & 1u) != 0u) st.tok[before].meta |= 1u;
                    }
                } else {
                    bool use_exp = ((inv.need_mask >> pidx) & 1UL) != 0UL;
                    uint before = st.tok_used;
                    pp_append_arg(st, inv, pidx, use_exp);
                    if (st.tok_used > before && (bt.meta & 1u) != 0u) st.tok[before].meta |= 1u;
                }
                j++;
                continue;
            }
        }
        if (!pp_append_tok(st, bt)) { aborted = true; break; }
        j++;
    }
    // Discard any remaining placemarkers from the substituted list.
    if (!aborted) {
        uint w = out_start;
        for (uint r = out_start; r < st.tok_used; r++) {
            PpTok tk = st.tok[r];
            if (tk.kind == PP_TOK_PLACEMARKER_M) continue;
            if (w != r) st.tok[w] = tk;
            w++;
        }
        st.tok_used = w;
    }
    uint out_cnt = st.tok_used - out_start;
    ushort frame_hide = inv.inv_hide;
    // Pop invocation & free arg descriptor stack (tok_pool temp tokens persist).
    st.inv_sp = inv_idx;
    st.arg_sp = inv.arg_base;
    if (!aborted && out_cnt > 0u) {
        pp_push_tok_frame(st, out_start, out_start + out_cnt, frame_hide);
    }
}

// ============================================================
// Continuation handlers
// ============================================================
PP_NOINLINE inline void pp_cont_expand_args(thread PpExecState& st, uint inv_idx) {
    if (inv_idx >= st.inv_sp) { st.err = 1u; return; }
    PpInv inv = st.invs[inv_idx];
    uint p = inv.next_arg;
    ulong need = inv.need_mask & ~inv.done_mask;
    while (p < inv.total_args && ((need >> p) & 1UL) == 0UL) p++;
    if (p < inv.total_args) {
        ulong bit = 1UL << p;
        inv.next_arg = p + 1u;
        inv.done_mask |= bit;
        st.invs[inv_idx] = inv;
        if (st.cap_depth >= st.caps_cap) { st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 17); return; }
        st.caps[st.cap_depth] = st.cap_used;
        st.cap_depth++;
        if (!pp_push_cont(st, (uint)OP_ARG_DONE_M, inv_idx, p, (ushort)PP_HIDE_EMPTY_M)) return;
        PpArg ae = st.args[inv.arg_base + p];
        pp_push_tok_frame(st, ae.raw_start, ae.raw_start + ae.raw_cnt, (ushort)PP_HIDE_EMPTY_M);
    } else {
        pp_build_substitution_and_push(st, inv_idx);
    }
}

PP_NOINLINE inline void pp_cont_arg_done(thread PpExecState& st, uint inv_idx, uint p) {
    if (st.cap_depth == 0u) { st.err = 1u; return; }
    uint start = st.caps[st.cap_depth - 1u];
    uint cnt = st.cap_used - start;
    if (st.tok_used + cnt > st.tok_cap) {
        st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 18);
        st.cap_depth--;
        st.cap_used = start;
        return;
    }
    uint dst = st.tok_used;
    for (uint i = 0; i < cnt; i++) {
        st.tok[st.tok_used++] = st.cap_tok[start + i];
    }
    st.cap_depth--;
    st.cap_used = start;
    if (inv_idx < st.inv_sp) {
        PpInv inv = st.invs[inv_idx];
        uint ai = inv.arg_base + p;
        if (ai < st.arg_sp) {
            st.args[ai].exp_start = dst;
            st.args[ai].exp_cnt = cnt;
        }
    }
    pp_push_cont(st, (uint)OP_EXPAND_ARGS_M, inv_idx, 0u, (ushort)PP_HIDE_EMPTY_M);
}

PP_NOINLINE inline void pp_handle_cont(thread PpExecState& st) {
    if (st.frame_sp == 0u) return;
    uint idx = st.frame_sp - 1u;
    PpFrame f = st.frames[idx];
    st.frame_sp--;
    if (f.op == (uint)OP_EXPAND_ARGS_M) pp_cont_expand_args(st, f.sel);
    else if (f.op == (uint)OP_ARG_DONE_M) pp_cont_arg_done(st, f.sel, f.aux);
}

// ============================================================
// Function-like macro argument collection
// ============================================================
PP_NOINLINE inline bool pp_collect_and_start_call(thread PpExecState& st, PpTok name_tok, ushort frame_hide,
                                      uint def_id, ushort inv_hide)
{
    (void)frame_hide;
    VfsMacroDef def = st.defs[def_id];
    uint named = (uint)def.num_params;
    bool is_var = (def.is_variadic != 0u);
    uint total_slots = named + (is_var ? 1u : 0u);
    if (total_slots > 64u) { st.err = 1u; return false; }

    if (st.inv_sp >= st.inv_cap) { st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 12); return false; }
    uint inv_idx = st.inv_sp;
    if (st.arg_sp + total_slots > st.arg_cap) { st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 13); return false; }
    uint arg_base = st.arg_sp;
    st.arg_sp += total_slots;
    for (uint i = 0; i < total_slots; i++) {
        PpArg ae;
        ae.raw_start = st.tok_used; ae.raw_cnt = 0u;
        ae.exp_start = 0u; ae.exp_cnt = 0u;
        st.args[arg_base + i] = ae;
    }

    uint cur_arg = 0u;
    uint cur_start = st.tok_used;
    uint cur_cnt = 0u;
    uint depth = 1u;
    bool saw_comma = false;
    bool closed = false;

    while (depth > 0u) {
        PpTok tk; ushort fh;
        if (!pp_pop_next_token(st, tk, fh)) { break; }
        bool is_lp = (tk.kind == (uchar)PT_PUNCT_M && tk.len == 1u &&
                      pp_tok_text(st, tk)[0] == '(');
        bool is_rp = (tk.kind == (uchar)PT_PUNCT_M && tk.len == 1u &&
                      pp_tok_text(st, tk)[0] == ')');
        bool is_cm = (tk.kind == (uchar)PT_PUNCT_M && tk.len == 1u &&
                      pp_tok_text(st, tk)[0] == ',');
        if (is_lp) depth++;
        if (is_rp) {
            depth--;
            if (depth == 0u) { closed = true; break; }
        }
        if (is_cm && depth == 1u) {
            if (is_var && cur_arg >= named) {
                // comma belongs to __VA_ARGS__ / named variadic arg (non-ident: no hideset needed)
                if (cur_arg < total_slots) {
                    if (st.tok_used >= st.tok_cap) { st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 19); return false; }
                    st.tok[st.tok_used++] = tk;
                    cur_cnt++;
                }
                continue;
            }
            if (cur_arg < total_slots) {
                st.args[arg_base + cur_arg].raw_start = cur_start;
                st.args[arg_base + cur_arg].raw_cnt = cur_cnt;
            }
            cur_arg++;
            cur_start = st.tok_used;
            cur_cnt = 0u;
            saw_comma = true;
            continue;
        }
        // Append token to current argument range (merge frame hide only for identifiers).
        if (tk.kind == (uchar)PT_IDENT_M) {
            tk.hide_head = pp_eff_hide(st, tk.hide_head, fh);
        }
        if (st.tok_used >= st.tok_cap) { st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 20); return false; }
        st.tok[st.tok_used++] = tk;
        if (cur_arg < total_slots) cur_cnt++;
    }
    (void)closed; (void)saw_comma;
    if (cur_arg < total_slots) {
        st.args[arg_base + cur_arg].raw_start = cur_start;
        st.args[arg_base + cur_arg].raw_cnt = cur_cnt;
    }
    // Allocate & initialize invocation state.
    PpInv inv;
    inv.def_id = def_id;
    inv.arg_base = arg_base;
    inv.total_args = total_slots;
    inv.num_named = named;
    inv.inv_line = name_tok.line;
    inv.next_arg = 0u;
    inv.body_start = 0u;
    inv.body_cnt = 0u;
    inv.inv_hide = inv_hide;
    inv.flags = 0u;
    inv._pad = 0u;
    inv.need_mask = 0UL;
    inv.done_mask = 0UL;
    st.invs[inv_idx] = inv;
    st.inv_sp = inv_idx + 1u;
    if (!pp_prepare_inv(st, inv_idx, def_id)) return false;
    // Schedule OP_EXPAND_ARGS continuation.
    if (!pp_push_cont(st, (uint)OP_EXPAND_ARGS_M, inv_idx, 0u, (ushort)PP_HIDE_EMPTY_M)) return false;
    return true;
}

// ============================================================
// Main token processing
// ============================================================
inline void pp_emit_builtin_number(thread PpExecState& st, PpTok t, ushort frame_hide, ulong val) {
    // Append a new number token to tok_pool temporarily then emit it. Using
    // tok_pool lets us reuse pp_make_uint_tok without special casing output.
    uint save = st.tok_used;
    if (pp_make_uint_tok(st, t.line, val, 0u)) {
        PpTok gen = st.tok[st.tok_used - 1u];
        st.tok_used = save;
        pp_emit_tok(st, gen, frame_hide);
    }
}

inline void pp_emit_builtin_file(thread PpExecState& st, PpTok t, ushort frame_hide) {
    uint fid = st.cur_file_id;
    if (fid >= st.num_files) { pp_emit_builtin_number(st, t, frame_hide, 0UL); return; }
    VfsFileEntry fe = st.files[fid];
    device const uchar* path = (device const uchar*)(st.paths + fe.path_off);
    uint plen = fe.path_len;
    uint need = 2u;
    for (uint i = 0; i < plen; i++) {
        uchar ch = path[i];
        need += (ch == '\\' || ch == '"') ? 2u : 1u;
    }
    uint o = pp_arena_alloc(st, need);
    if (o == 0xFFFFFFFFu) return;
    uint q = o;
    st.arena[q++] = '"';
    for (uint i = 0; i < plen; i++) {
        uchar ch = path[i];
        if (ch == '\\' || ch == '"') { st.arena[q++] = '\\'; st.arena[q++] = ch; }
        else st.arena[q++] = ch;
    }
    st.arena[q++] = '"';
    PpTok gen;
    gen.off = o; gen.len = need; gen.hash = 0UL; gen.line = t.line;
    gen.hide_head = (ushort)PP_HIDE_EMPTY_M;
    gen.kind = (uchar)PT_STR_M;
    gen.meta = (uchar)(((uint)2u << 1u) | 1u);
    pp_emit_tok(st, gen, frame_hide);
}

PP_NOINLINE inline void pp_process_token(thread PpExecState& st, PpTok t, ushort frame_hide) {
    if (t.kind != (uchar)PT_IDENT_M) {
        pp_emit_tok(st, t, frame_hide);
        return;
    }
    device const uchar* name = pp_tok_text(st, t);
    uint nlen = t.len;

    // `defined X` / `defined(X)` in #if conditions (Pass 1 only)
    if (st.defined_mode && pp_is_defined_kw(name, nlen)) {
        PpTok nxt; ushort nh;
        bool ok = pp_pop_next_token(st, nxt, nh);
        if (!ok) { pp_emit_builtin_number(st, t, frame_hide, 0UL); return; }
        bool par = (nxt.kind == (uchar)PT_PUNCT_M && nxt.len == 1u &&
                    pp_tok_text(st, nxt)[0] == '(');
        if (par) {
            ok = pp_pop_next_token(st, nxt, nh);
            if (!ok) { pp_emit_builtin_number(st, t, frame_hide, 0UL); return; }
        }
        int found = -1;
        if (nxt.kind == (uchar)PT_IDENT_M) {
            device const uchar* np = pp_tok_text(st, nxt);
            found = pp_lookup_macro_by_name(st, np, nxt.len, nxt.hash);
            if (found < 0 && pp_is_builtin_defined_name(np, nxt.len)) found = 0;
        }
        if (par) {
            PpTok close; ushort ch;
            pp_pop_next_token(st, close, ch);
        }
        pp_emit_builtin_number(st, t, frame_hide, (found >= 0) ? 1UL : 0UL);
        return;
    }

    // User/TU macro table lookup.
    int did = -1;
    if (nlen >= 1u) did = pp_lookup_macro_by_name(st, name, nlen, t.hash);
    if (did >= 0) {
        VfsMacroDef def = st.defs[did];
        uint h32 = (uint)(def.name_hash & 0xFFFFFFFFUL);
        bool hidden = pp_hide_contains(st.hide, t.hide_head, h32) ||
                      pp_hide_contains(st.hide, frame_hide, h32);
        if (!hidden) {
            ushort eff = pp_eff_hide(st, t.hide_head, frame_hide);
            if (def.num_params < 0) {
                // object-like macro
                if (def.body_len == 0u) return; // VMD_EMPTY fast path
                if ((def.flags & (uchar)VMD_SIMPLE_LIT) != 0u && st.cap_depth == 0u &&
                    st.out != (device uchar*)0) {
                    // VMD_SIMPLE_LIT fast path: body has no identifiers and no '#'
                    // outside strings/chars, so no rescan is needed.
                    if (st.out_used + def.body_len + 1u > st.out_cap) {
                        st.overflow |= PP_EXEC_OVF_SCRATCH | (1u << 21);
                        return;
                    }
                    for (uint k = 0; k < def.body_len; k++) {
                        st.out[st.out_used++] = st.vmd_text[def.body_off + k];
                    }
                    st.out[st.out_used++] = ' ';
                    return;
                }
                ushort new_hide = pp_hide_add(st, eff, h32);
                if ((def.flags & (uchar)VMD_HAS_HASH) != 0u) {
                    pp_process_object_paste(st, def, t.line, new_hide);
                } else {
                    pp_push_src_frame(st, 1u, def.body_off, def.body_len, t.line, new_hide);
                }
                return;
            }
            // function-like macro: need '(' as next token
            PpTok nxt; ushort nh;
            bool have = pp_pop_next_token(st, nxt, nh);
            bool is_lp = have && nxt.kind == (uchar)PT_PUNCT_M && nxt.len == 1u &&
                         pp_tok_text(st, nxt)[0] == '(';
            if (!is_lp) {
                if (have) pp_unget_token(st, nxt, nh);
                pp_emit_tok(st, t, frame_hide);
                return;
            }
            ushort inv_hide = pp_hide_add(st, eff, h32);
            pp_collect_and_start_call(st, t, frame_hide, (uint)did, inv_hide);
            return;
        }
        // Macro hidden (blue-painted): fall through to builtin check / emit.
    }

    // Dynamic predefined macros (when not overridden by an active user macro).
    if (nlen >= 8u) {
        if (pp_is_builtin_line(name, nlen)) {
            if (!pp_hide_contains(st.hide, t.hide_head, (uint)(t.hash & 0xFFFFFFFFUL)) &&
                !pp_hide_contains(st.hide, frame_hide, (uint)(t.hash & 0xFFFFFFFFUL))) {
                pp_emit_builtin_number(st, t, frame_hide, (ulong)t.line);
                return;
            }
        } else if (pp_is_builtin_file(name, nlen)) {
            pp_emit_builtin_file(st, t, frame_hide);
            return;
        } else if (pp_is_builtin_counter(name, nlen)) {
            st.dep_uncacheable = 1u; // volatile builtin: never deduplicate
            uint v = st.counter_val++;
            pp_emit_builtin_number(st, t, frame_hide, (ulong)v);
            return;
        } else if (pp_is_builtin_stdc(name, nlen)) {
            uint save = st.tok_used;
            if (pp_make_one_tok(st, t.line)) {
                PpTok gen = st.tok[st.tok_used - 1u];
                st.tok_used = save;
                pp_emit_tok(st, gen, frame_hide);
            }
            return;
        } else if (pp_is_builtin_stdc_ver(name, nlen)) {
            uint save = st.tok_used;
            if (pp_make_stdc_version_tok(st, t.line)) {
                PpTok gen = st.tok[st.tok_used - 1u];
                st.tok_used = save;
                pp_emit_tok(st, gen, frame_hide);
            }
            return;
        }
    }

    pp_emit_tok(st, t, frame_hide);
}

// ============================================================
// Top-level explicit-stack expansion loop (ZERO recursion)
// ============================================================
PP_NOINLINE inline void pp_run_expander(thread PpExecState& st) {
    uint guard = 0u;
    uint prev_fsp = st.frame_sp;
    while (st.frame_sp > 0u) {
        if ((st.overflow & PP_EXEC_OVF_SCRATCH) != 0u) return;
        if (st.err != 0u) return;
        if (st.frame_sp < prev_fsp) pp_reclaim_pools(st);
        prev_fsp = st.frame_sp;
        uint idx = st.frame_sp - 1u;
        if (st.frames[idx].kind == (uchar)PF_CONT_M) {
            pp_handle_cont(st);
            continue;
        }
        PpTok t; ushort fh;
        if (!pp_pop_next_token(st, t, fh)) continue;
        pp_process_token(st, t, fh);
        guard++;
        (void)guard;
    }
}

inline void pp_reset_scratch(thread PpExecState& st) {
    st.tok_used = 0u;
    st.cap_used = 0u;
    st.arena_used = 0u;
    st.hide_used = 0u;
    st.frame_sp = 0u;
    st.inv_sp = 0u;
    st.arg_sp = 0u;
    st.out_used = 0u;
    st.cap_depth = 0u;
    st.pend_valid = 0u;
    st.err = 0u;
    st.overflow = 0u;
}

// Expand a raw source span into a token slice in tok_pool (Pass 1 uses this
// for #if conditions and computed #include operands).
PP_NOINLINE inline bool pp_expand_span_to_tokens(thread PpExecState& st,
                                     uint src_off, uint src_len, uint line_start,
                                     uint& out_start, uint& out_cnt)
{
    pp_reset_scratch(st);
    st.token_mode = 1u;
    st.cap_depth = 0u;
    if (st.caps_cap == 0u) return false;
    st.caps[0] = 0u;
    st.cap_depth = 1u;
    pp_push_src_frame(st, 0u, src_off, src_len, line_start, (ushort)PP_HIDE_EMPTY_M);
    pp_run_expander(st);
    uint cnt = st.cap_used;
    uint start = st.tok_used;
    if (st.tok_used + cnt > st.tok_cap) {
        st.overflow |= PP_EXEC_OVF_SCRATCH;
        return false;
    }
    for (uint i = 0; i < cnt; i++) st.tok[st.tok_used++] = st.cap_tok[i];
    st.cap_used = 0u;
    st.cap_depth = 0u;
    out_start = start;
    out_cnt = cnt;
    return (st.overflow & PP_EXEC_OVF_SCRATCH) == 0u;
}

// ============================================================
// Iterative C99 #if constant expression evaluator (ZERO recursion)
// ============================================================
enum PpIfOp {
    IFOP_COMMA = 1,
    IFOP_QUEST = 2,
    IFOP_COLON = 3,
    IFOP_LOR   = 4,
    IFOP_LAND  = 5,
    IFOP_BOR   = 6,
    IFOP_BXOR  = 7,
    IFOP_BAND  = 8,
    IFOP_EQ    = 9,
    IFOP_NE    = 10,
    IFOP_LT    = 11,
    IFOP_LE    = 12,
    IFOP_GT    = 13,
    IFOP_GE    = 14,
    IFOP_SHL   = 15,
    IFOP_SHR   = 16,
    IFOP_ADD   = 17,
    IFOP_SUB   = 18,
    IFOP_MUL   = 19,
    IFOP_DIV   = 20,
    IFOP_MOD   = 21,
    IFOP_UPLUS = 22,
    IFOP_UMINUS = 23,
    IFOP_UTILDE = 24,
    IFOP_UNOT  = 25,
    IFOP_LPAREN = 26
};

struct PpIfSt {
    long val_stk[64];
    uchar is_u_stk[64];
    uchar op_stk[64];
    uint vsp;
    uint osp;
};

inline uint pp_if_prec(uchar op) {
    switch (op) {
        case (uchar)IFOP_COMMA: return 1u;
        case (uchar)IFOP_COLON: return 2u;
        case (uchar)IFOP_LOR:   return 3u;
        case (uchar)IFOP_LAND:  return 4u;
        case (uchar)IFOP_BOR:   return 5u;
        case (uchar)IFOP_BXOR:  return 6u;
        case (uchar)IFOP_BAND:  return 7u;
        case (uchar)IFOP_EQ:
        case (uchar)IFOP_NE:    return 8u;
        case (uchar)IFOP_LT:
        case (uchar)IFOP_LE:
        case (uchar)IFOP_GT:
        case (uchar)IFOP_GE:    return 9u;
        case (uchar)IFOP_SHL:
        case (uchar)IFOP_SHR:   return 10u;
        case (uchar)IFOP_ADD:
        case (uchar)IFOP_SUB:   return 11u;
        case (uchar)IFOP_MUL:
        case (uchar)IFOP_DIV:
        case (uchar)IFOP_MOD:   return 12u;
        case (uchar)IFOP_UPLUS:
        case (uchar)IFOP_UMINUS:
        case (uchar)IFOP_UTILDE:
        case (uchar)IFOP_UNOT:  return 13u;
        default: return 0u;
    }
}

inline void pp_if_apply_top(thread PpIfSt& s) {
    if (s.osp == 0u) return;
    uchar op = s.op_stk[--s.osp];
    if (op == (uchar)IFOP_UPLUS || op == (uchar)IFOP_UMINUS ||
        op == (uchar)IFOP_UTILDE || op == (uchar)IFOP_UNOT) {
        if (s.vsp == 0u) return;
        long a = s.val_stk[s.vsp - 1u];
        uchar au = s.is_u_stk[s.vsp - 1u];
        long r = 0;
        uchar ru = au;
        if (op == (uchar)IFOP_UPLUS) { r = a; }
        else if (op == (uchar)IFOP_UMINUS) { r = (long)(0UL - (ulong)a); }
        else if (op == (uchar)IFOP_UTILDE) { r = (long)(~((ulong)a)); }
        else { r = (a == 0) ? 1 : 0; ru = 0u; }
        s.val_stk[s.vsp - 1u] = r;
        s.is_u_stk[s.vsp - 1u] = ru;
        return;
    }
    if (op == (uchar)IFOP_COLON) {
        if (s.vsp < 3u) return;
        long f = s.val_stk[s.vsp - 1u]; uchar fu = s.is_u_stk[s.vsp - 1u]; s.vsp--;
        long t = s.val_stk[s.vsp - 1u]; uchar tu = s.is_u_stk[s.vsp - 1u]; s.vsp--;
        long c = s.val_stk[s.vsp - 1u]; s.vsp--;
        long r = (c != 0) ? t : f;
        s.val_stk[s.vsp] = r;
        s.is_u_stk[s.vsp] = (uchar)(tu | fu);
        s.vsp++;
        return;
    }
    if (s.vsp < 2u) return;
    long b = s.val_stk[s.vsp - 1u]; uchar bu = s.is_u_stk[s.vsp - 1u]; s.vsp--;
    long a = s.val_stk[s.vsp - 1u]; uchar au = s.is_u_stk[s.vsp - 1u]; s.vsp--;
    ulong ua = (ulong)a, ub = (ulong)b;
    uchar u = (uchar)(au | bu);
    long r = 0;
    uchar ru = u;
    switch (op) {
        case (uchar)IFOP_COMMA: r = b; ru = bu; break;
        case (uchar)IFOP_ADD:   r = (long)(ua + ub); break;
        case (uchar)IFOP_SUB:   r = (long)(ua - ub); break;
        case (uchar)IFOP_MUL:   r = (long)(ua * ub); break;
        case (uchar)IFOP_DIV:
            if (b == 0) r = 0;
            else if (u) r = (long)(ua / ub);
            else if (a == (long)0x8000000000000000UL && b == -1) r = a;
            else r = a / b;
            break;
        case (uchar)IFOP_MOD:
            if (b == 0) r = 0;
            else if (u) r = (long)(ua % ub);
            else if (a == (long)0x8000000000000000UL && b == -1) r = 0;
            else r = a % b;
            break;
        case (uchar)IFOP_SHL:
        case (uchar)IFOP_SHR: {
            ulong cnt = bu ? (ub & 0xFFUL) : (ulong)(b < 0 ? 64 : b);
            ru = au;
            if (cnt >= 64UL) r = 0;
            else if (op == (uchar)IFOP_SHL) r = (long)(ua << cnt);
            else if (au) r = (long)(ua >> cnt);
            else {
                long sa = a;
                if (sa >= 0) r = (long)((ulong)sa >> cnt);
                else {
                    ulong hi = ~0UL << (64UL - cnt);
                    r = (long)(((ulong)sa >> cnt) | (cnt == 0UL ? 0UL : hi));
                }
            }
            break;
        }
        case (uchar)IFOP_BAND: r = (long)(ua & ub); break;
        case (uchar)IFOP_BXOR: r = (long)(ua ^ ub); break;
        case (uchar)IFOP_BOR:  r = (long)(ua | ub); break;
        case (uchar)IFOP_EQ:   r = (u ? (ua == ub) : (a == b)) ? 1 : 0; ru = 0u; break;
        case (uchar)IFOP_NE:   r = (u ? (ua != ub) : (a != b)) ? 1 : 0; ru = 0u; break;
        case (uchar)IFOP_LT:   r = (u ? (ua < ub) : (a < b)) ? 1 : 0; ru = 0u; break;
        case (uchar)IFOP_LE:   r = (u ? (ua <= ub) : (a <= b)) ? 1 : 0; ru = 0u; break;
        case (uchar)IFOP_GT:   r = (u ? (ua > ub) : (a > b)) ? 1 : 0; ru = 0u; break;
        case (uchar)IFOP_GE:   r = (u ? (ua >= ub) : (a >= b)) ? 1 : 0; ru = 0u; break;
        case (uchar)IFOP_LAND: r = ((a != 0) && (b != 0)) ? 1 : 0; ru = 0u; break;
        case (uchar)IFOP_LOR:  r = ((a != 0) || (b != 0)) ? 1 : 0; ru = 0u; break;
        default: break;
    }
    s.val_stk[s.vsp] = r;
    s.is_u_stk[s.vsp] = ru;
    s.vsp++;
}

inline ulong pp_decode_char_literal(device const uchar* p, uint len) {
    uint i = 0u;
    // skip optional prefix
    if (len >= 2u && (p[0] == 'L' || p[0] == 'u' || p[0] == 'U')) {
        if (p[0] == 'u' && len >= 3u && p[1] == '8') i = 2u; else i = 1u;
    }
    if (i >= len || p[i] != '\'') return 0UL;
    i++;
    uint end = len;
    if (end > 0u && p[end - 1u] == '\'') end--;
    ulong ch = 0UL;
    while (i < end) {
        uchar c = p[i++];
        uint cv;
        if (c == '\\' && i < end) {
            uchar e = p[i++];
            switch (e) {
                case 'a': cv = 7; break;
                case 'b': cv = 8; break;
                case 'f': cv = 12; break;
                case 'n': cv = 10; break;
                case 'r': cv = 13; break;
                case 't': cv = 9; break;
                case 'v': cv = 11; break;
                case '\\': cv = '\\'; break;
                case '\'': cv = '\''; break;
                case '"': cv = '"'; break;
                case '?': cv = '?'; break;
                case 'e': cv = 27; break;
                case 'x': {
                    uint v = 0u;
                    while (i < end && pp_is_xdigit(p[i])) {
                        uchar d = p[i++];
                        uint dv = (d >= '0' && d <= '9') ? (uint)(d - '0') :
                                  (d >= 'a' && d <= 'f') ? (uint)(d - 'a' + 10) :
                                  (uint)(d - 'A' + 10);
                        v = (v << 4) | dv;
                    }
                    cv = v;
                    break;
                }
                default: {
                    if (e >= '0' && e <= '7') {
                        uint v = (uint)(e - '0');
                        for (uint k = 0; k < 2u && i < end && p[i] >= '0' && p[i] <= '7'; k++) {
                            v = (v << 3) | (uint)(p[i++] - '0');
                        }
                        cv = v;
                    } else {
                        cv = (uint)e;
                    }
                    break;
                }
            }
        } else {
            cv = (uint)c;
        }
        ch = (ch << 8) | (ulong)(cv & 0xFFu);
    }
    return ch;
}

inline bool pp_parse_int_literal(device const uchar* p, uint len, long& out_val, uchar& out_u) {
    if (len == 0u) return false;
    uint i = 0u;
    ulong v = 0UL;
    if (len >= 2u && p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
        i = 2u;
        uint digits = 0u;
        while (i < len && pp_is_xdigit(p[i])) {
            uchar c = p[i++];
            ulong d = (c >= '0' && c <= '9') ? (ulong)(c - '0') :
                      (c >= 'a' && c <= 'f') ? (ulong)(c - 'a' + 10) : (ulong)(c - 'A' + 10);
            v = (v << 4) | d;
            digits++;
        }
        if (digits == 0u) return false;
    } else if (len >= 2u && p[0] == '0' && (p[1] == 'b' || p[1] == 'B')) {
        i = 2u;
        uint digits = 0u;
        while (i < len && (p[i] == '0' || p[i] == '1')) {
            v = (v << 1) | (ulong)(p[i++] - '0');
            digits++;
        }
        if (digits == 0u) return false;
    } else if (p[0] == '0' && len > 1u) {
        i = 1u;
        while (i < len && p[i] >= '0' && p[i] <= '7') {
            v = (v << 3) | (ulong)(p[i++] - '0');
        }
    } else {
        uint digits = 0u;
        while (i < len && pp_is_digit(p[i])) {
            v = v * 10UL + (ulong)(p[i++] - '0');
            digits++;
        }
        if (digits == 0u) return false;
    }
    bool has_u = false;
    while (i < len) {
        uchar c = p[i++];
        if (c == 'u' || c == 'U') has_u = true;
        else if (c == 'l' || c == 'L') { }
        else { /* trailing garbage - ignore */ }
    }
    if (v > 0x7FFFFFFFFFFFFFFFUL) has_u = true;
    out_val = (long)v;
    out_u = has_u ? 1u : 0u;
    return true;
}

PP_NOINLINE inline bool pp_eval_if_tokens(thread PpExecState& st, uint start, uint cnt, bool& out_true) {
    out_true = false;
    PpIfSt s;
    s.vsp = 0u;
    s.osp = 0u;
    bool expect_operand = true;
    bool bad = false;
    for (uint i = 0; i < cnt && !bad; i++) {
        PpTok t = st.tok[start + i];
        device const uchar* p = pp_tok_text(st, t);
        uint len = t.len;
        if (t.kind == (uchar)PT_NUM_M) {
            if (!expect_operand) { bad = true; break; }
            long v = 0; uchar uu = 0;
            if (!pp_parse_int_literal(p, len, v, uu)) { v = 0; uu = 0; }
            if (s.vsp < 64u) { s.val_stk[s.vsp] = v; s.is_u_stk[s.vsp] = uu; s.vsp++; }
            expect_operand = false;
            continue;
        }
        if (t.kind == (uchar)PT_CHR_M) {
            if (!expect_operand) { bad = true; break; }
            long v = (long)pp_decode_char_literal(p, len);
            if (s.vsp < 64u) { s.val_stk[s.vsp] = v; s.is_u_stk[s.vsp] = 0u; s.vsp++; }
            expect_operand = false;
            continue;
        }
        if (t.kind == (uchar)PT_IDENT_M) {
            if (!expect_operand) { bad = true; break; }
            if (s.vsp < 64u) { s.val_stk[s.vsp] = 0; s.is_u_stk[s.vsp] = 0u; s.vsp++; }
            expect_operand = false;
            continue;
        }
        if (t.kind != (uchar)PT_PUNCT_M) {
            // String literals / other tokens are not valid in #if.
            bad = true;
            break;
        }
        // Identify punctuator/operator
        uchar op = 0u;
        bool is_open = false, is_close = false;
        if (len == 1u) {
            uchar c = p[0];
            switch (c) {
                case '+': op = (uchar)IFOP_ADD; break;
                case '-': op = (uchar)IFOP_SUB; break;
                case '*': op = (uchar)IFOP_MUL; break;
                case '/': op = (uchar)IFOP_DIV; break;
                case '%': op = (uchar)IFOP_MOD; break;
                case '<': op = (uchar)IFOP_LT; break;
                case '>': op = (uchar)IFOP_GT; break;
                case '&': op = (uchar)IFOP_BAND; break;
                case '^': op = (uchar)IFOP_BXOR; break;
                case '|': op = (uchar)IFOP_BOR; break;
                case '~': op = (uchar)IFOP_UTILDE; break;
                case '!': op = (uchar)IFOP_UNOT; break;
                case '?': op = (uchar)IFOP_QUEST; break;
                case ':': op = (uchar)IFOP_COLON; break;
                case ',': op = (uchar)IFOP_COMMA; break;
                case '(': is_open = true; break;
                case ')': is_close = true; break;
                default: bad = true; break;
            }
        } else if (len == 2u) {
            uchar a = p[0], b = p[1];
            if (a == '<' && b == '<') op = (uchar)IFOP_SHL;
            else if (a == '>' && b == '>') op = (uchar)IFOP_SHR;
            else if (a == '<' && b == '=') op = (uchar)IFOP_LE;
            else if (a == '>' && b == '=') op = (uchar)IFOP_GE;
            else if (a == '=' && b == '=') op = (uchar)IFOP_EQ;
            else if (a == '!' && b == '=') op = (uchar)IFOP_NE;
            else if (a == '&' && b == '&') op = (uchar)IFOP_LAND;
            else if (a == '|' && b == '|') op = (uchar)IFOP_LOR;
            else bad = true;
        } else {
            bad = true;
        }
        if (bad) break;

        if (is_open) {
            if (!expect_operand) { bad = true; break; }
            if (s.osp < 64u) s.op_stk[s.osp++] = (uchar)IFOP_LPAREN;
            continue;
        }
        if (is_close) {
            if (expect_operand) { bad = true; break; }
            while (s.osp > 0u && s.op_stk[s.osp - 1u] != (uchar)IFOP_LPAREN) pp_if_apply_top(s);
            if (s.osp == 0u) { bad = true; break; }
            s.osp--; // pop '('
            expect_operand = false;
            continue;
        }
        if (expect_operand) {
            if (op == (uchar)IFOP_ADD) op = (uchar)IFOP_UPLUS;
            else if (op == (uchar)IFOP_SUB) op = (uchar)IFOP_UMINUS;
            else if (op != (uchar)IFOP_UTILDE && op != (uchar)IFOP_UNOT &&
                     op != (uchar)IFOP_LPAREN) {
                bad = true; break;
            }
            if (op == (uchar)IFOP_UPLUS || op == (uchar)IFOP_UMINUS ||
                op == (uchar)IFOP_UTILDE || op == (uchar)IFOP_UNOT) {
                if (s.osp < 64u) s.op_stk[s.osp++] = op;
                expect_operand = true;
                continue;
            }
        }
        // Operator when expecting operand==false
        if (op == (uchar)IFOP_QUEST) {
            while (s.osp > 0u) {
                uchar top = s.op_stk[s.osp - 1u];
                if (top == (uchar)IFOP_LPAREN || top == (uchar)IFOP_QUEST) break;
                if (pp_if_prec(top) <= 2u) break;
                pp_if_apply_top(s);
            }
            if (s.osp < 64u) s.op_stk[s.osp++] = (uchar)IFOP_QUEST;
            expect_operand = true;
            continue;
        }
        if (op == (uchar)IFOP_COLON) {
            while (s.osp > 0u) {
                uchar top = s.op_stk[s.osp - 1u];
                if (top == (uchar)IFOP_LPAREN || top == (uchar)IFOP_QUEST) break;
                pp_if_apply_top(s);
            }
            if (s.osp == 0u || s.op_stk[s.osp - 1u] != (uchar)IFOP_QUEST) { bad = true; break; }
            s.op_stk[s.osp - 1u] = (uchar)IFOP_COLON;
            expect_operand = true;
            continue;
        }
        if (op == (uchar)IFOP_UTILDE || op == (uchar)IFOP_UNOT) { bad = true; break; }
        // Binary operator
        uint prec = pp_if_prec(op);
        if (prec == 0u) { bad = true; break; }
        while (s.osp > 0u) {
            uchar top = s.op_stk[s.osp - 1u];
            if (top == (uchar)IFOP_LPAREN || top == (uchar)IFOP_QUEST) break;
            if (pp_if_prec(top) < prec) break;
            pp_if_apply_top(s);
        }
        if (s.osp < 64u) s.op_stk[s.osp++] = op;
        expect_operand = true;
    }
    if (!bad && expect_operand) bad = true;
    if (!bad) {
        while (s.osp > 0u) {
            uchar top = s.op_stk[s.osp - 1u];
            if (top == (uchar)IFOP_LPAREN || top == (uchar)IFOP_QUEST) { bad = true; break; }
            pp_if_apply_top(s);
        }
    }
    if (!bad && s.vsp == 1u) {
        out_true = (s.val_stk[0] != 0);
        return true;
    }
    return false;
}

// ============================================================
// VFS path normalization / lookup / include resolution (GPU)
// ============================================================
inline uint pp_path_fnva(device const char* p, uint len) {
    ulong h = 14695981039346656037UL;
    for (uint i = 0; i < len; i++) {
        h ^= (ulong)(uchar)p[i];
        h *= 1099511628211UL;
    }
    return (uint)h;
}

PP_NOINLINE inline uint pp_norm_join_path(thread PpExecState& st,
                              device const char* dir, uint dir_len,
                              device const char* rel, uint rel_len,
                              device char* out, uint out_cap)
{
    const uint TMP_CAP = 1024u;
    const uint MAX_SEG = 64u;
    if (st.path_scratch_cap < 4096u) return 0u;
    device uchar* tmp = st.path_scratch;
    device ushort* seg_s = (device ushort*)(st.path_scratch + 2048u);
    device ushort* seg_l = (device ushort*)(st.path_scratch + 2304u);
    uint tlen = 0u;
    if (rel_len > 0u && rel[0] == '/') {
        if (rel_len >= TMP_CAP) return 0u;
        for (uint i = 0; i < rel_len; i++) tmp[tlen++] = (uchar)rel[i];
    } else {
        if (dir_len >= TMP_CAP) return 0u;
        for (uint i = 0; i < dir_len; i++) tmp[tlen++] = (uchar)dir[i];
        if (tlen > 0u && tmp[tlen - 1u] != '/') {
            if (tlen + 1u >= TMP_CAP) return 0u;
            tmp[tlen++] = '/';
        }
        if (tlen + rel_len >= TMP_CAP) return 0u;
        for (uint i = 0; i < rel_len; i++) tmp[tlen++] = (uchar)rel[i];
    }
    int nseg = 0;
    bool abs = (tlen > 0u && tmp[0] == '/');
    uint i = 0u;
    while (i < tlen) {
        while (i < tlen && tmp[i] == '/') i++;
        uint j = i;
        while (j < tlen && tmp[j] != '/') j++;
        uint sl = j - i;
        if (sl > 0u) {
            if (sl == 1u && tmp[i] == '.') {
            } else if (sl == 2u && tmp[i] == '.' && tmp[i + 1u] == '.') {
                if (nseg > 0) nseg--;
            } else {
                if (nseg >= (int)MAX_SEG || sl > 0xFFFFu) return 0u;
                seg_s[nseg] = (ushort)i;
                seg_l[nseg] = (ushort)sl;
                nseg++;
            }
        }
        i = j;
    }
    uint o = 0u;
    if (abs) {
        if (o >= out_cap) return 0u;
        out[o++] = '/';
    }
    for (int k = 0; k < nseg; k++) {
        if (k > 0) {
            if (o >= out_cap) return 0u;
            out[o++] = '/';
        }
        for (uint c = 0; c < seg_l[k]; c++) {
            if (o >= out_cap) return 0u;
            out[o++] = (char)tmp[seg_s[k] + c];
        }
    }
    return o;
}

inline device const uchar* pp_lex_arena(thread PpExecState& st, uint off) {
    return st.arena + off;
}

inline int pp_vfs_lookup_path(thread PpExecState& st, device const char* path, uint len) {
    ulong h = 14695981039346656037UL;
    for (uint i = 0; i < len; i++) {
        h ^= (ulong)(uchar)path[i];
        h *= 1099511628211UL;
    }
    if (h == 0UL) h = 1UL;
    uint mask = st.hash_cap - 1u;
    uint slot = (uint)h & mask;
    for (uint probe = 0; probe < st.hash_cap; probe++) {
        VfsLookupSlot sl = st.vfs_hash[slot];
        if (sl.file_id < 0) return -1;
        if (sl.key_hash == h && sl.key_len == len &&
            pp_bytes_eq((device const uchar*)(st.paths + sl.key_off), (device const uchar*)path, len)) {
            return sl.file_id;
        }
        slot = (slot + 1u) & mask;
    }
    return -1;
}

PP_NOINLINE inline int pp_resolve_include_vfs(thread PpExecState& st, uint fid,
                                  device const char* rel, uint rel_len,
                                  bool is_quoted, bool is_next)
{
    if (st.path_scratch_cap < 4096u) return -1;
    device char* cand = (device char*)(st.path_scratch + 1024u);
    int cur_inc_dir = (fid < st.num_files) ? st.files[fid].include_dir_id : -1;
    if (is_quoted && !is_next && fid < st.num_files) {
        VfsFileEntry cf = st.files[fid];
        uint clen = pp_norm_join_path(st, st.paths + cf.dir_off, cf.dir_len, rel, rel_len, cand, 1024u);
        if (clen > 0u) {
            int id = pp_vfs_lookup_path(st, cand, clen);
            if (id >= 0) return id;
        }
    }
    int start_dir = is_next ? (cur_inc_dir + 1) : 0;
    if (start_dir < 0) start_dir = 0;
    for (int d = start_dir; d < (int)st.num_inc_dirs; d++) {
        uint ioff = st.inc_off[d];
        uint ilen = st.inc_len[d];
        device const char* idir = st.paths + ioff;
        uint clen = pp_norm_join_path(st, idir, ilen, rel, rel_len, cand, 1024u);
        if (clen == 0u) continue;
        int id = pp_vfs_lookup_path(st, cand, clen);
        if (id >= 0) {
            if (is_next && id == (int)fid) continue;
            return id;
        }
    }
    return -1;
}

#endif // PP_EXEC_COMMON_METAL
