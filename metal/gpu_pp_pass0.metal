#include <metal_stdlib>
#include "metal_common.metal"
#include "pp_common.metal"

using namespace metal;

// ============================================================
// Pass 0 device helpers
// ============================================================
constant uint VFS_DFA_CHUNK_M = 256u;

inline bool is_dfa_special(uchar c) {
    return c == '/' || c == '*' || c == '"' || c == '\'' || c == '\\' ||
           c == '\n' || c == '\r' || c == '\0' || c == '#';
}

inline bool is_dir_line_start(device const uchar* data, uint pos) {
    uint ls = pos;
    while (ls > 0u) {
        uchar prev = data[ls - 1u];
        if (prev == '\n' || prev == '\0') break;
        if (prev == ' ' || prev == '\t') { ls--; continue; }
        if (prev == '/' && ls >= 2u && data[ls - 2u] == '*') {
            // Skip a complete block comment ending just before `ls`.
            if (ls < 4u) return false;
            int cand = -1;
            for (int k = (int)ls - 4; k >= 0; k--) {
                uchar a = data[(uint)k];
                uchar b = data[(uint)k + 1u];
                if (a == '/' && b == '*') { cand = k; continue; }
                if (a == '*' && b == '/') break;
            }
            if (cand < 0) return false;
            ls = (uint)cand;
            continue;
        }
        return false;
    }
    if (ls >= 2u && data[ls - 1u] == '\n' && data[ls - 2u] == '\\') return false;
    if (ls >= 3u && data[ls - 1u] == '\n' && data[ls - 2u] == '\r' && data[ls - 3u] == '\\') return false;
    return true;
}

inline uint scan_directive_end(device const uchar* data, uint n, uint pos) {
    uint end_p = pos + 1u;
    bool in_bcom = false, in_str = false, in_chr = false;
    while (end_p < n && data[end_p] != 0) {
        uchar ch = data[end_p];
        if (in_bcom) {
            if (ch == '*' && end_p + 1u < n && data[end_p + 1u] == '/') {
                in_bcom = false; end_p += 2u; continue;
            }
            end_p++; continue;
        }
        if (ch == '\\') {
            if (end_p + 1u < n && data[end_p + 1u] == '\n') { end_p += 2u; continue; }
            if (end_p + 2u < n && data[end_p + 1u] == '\r' && data[end_p + 2u] == '\n') { end_p += 3u; continue; }
        }
        if (ch == '\n') { end_p++; break; }
        if (!in_str && !in_chr) {
            if (ch == '/' && end_p + 1u < n && data[end_p + 1u] == '*') {
                in_bcom = true; end_p += 2u; continue;
            }
            if (ch == '/' && end_p + 1u < n && data[end_p + 1u] == '/') {
                end_p += 2u;
                while (end_p < n && data[end_p] != '\n' && data[end_p] != 0) {
                    if (data[end_p] == '\\') {
                        if (end_p + 1u < n && data[end_p + 1u] == '\n') { end_p += 2u; continue; }
                        if (end_p + 2u < n && data[end_p + 1u] == '\r' && data[end_p + 2u] == '\n') { end_p += 3u; continue; }
                    }
                    end_p++;
                }
                if (end_p < n && data[end_p] == '\n') end_p++;
                break;
            }
            if (ch == '"') in_str = true;
            else if (ch == '\'') in_chr = true;
        } else if (in_str) {
            if (ch == '\\' && end_p + 1u < n) {
                if (end_p + 2u < n && data[end_p + 1u] == '\r' && data[end_p + 2u] == '\n') { end_p += 3u; continue; }
                end_p += 2u; continue;
            }
            if (ch == '"') in_str = false;
        } else {
            if (ch == '\\' && end_p + 1u < n) {
                if (end_p + 2u < n && data[end_p + 1u] == '\r' && data[end_p + 2u] == '\n') { end_p += 3u; continue; }
                end_p += 2u; continue;
            }
            if (ch == '\'') in_chr = false;
        }
        end_p++;
    }
    return end_p;
}

// ============================================================
// String / comment stripping (comment -> space, splice \LF and \CRLF)
// ============================================================
inline uint strip_general_dev(device const uchar* src, uint slen,
                              thread uchar* dst, uint dcap, bool collapse_ws)
{
    uint o = 0, i = 0;
    bool prev_ws = false;
    while (i < slen && o + 1u < dcap) {
        if (src[i] == '\\' && i + 1u < slen && src[i + 1u] == '\n') { i += 2u; continue; }
        if (src[i] == '\\' && i + 2u < slen && src[i + 1u] == '\r' && src[i + 2u] == '\n') { i += 3u; continue; }
        if (src[i] == '/' && i + 1u < slen && src[i + 1u] == '/') break;
        if (src[i] == '/' && i + 1u < slen && src[i + 1u] == '*') {
            i += 2u;
            if (!collapse_ws || !prev_ws) { dst[o++] = ' '; prev_ws = true; }
            while (i + 1u < slen && !(src[i] == '*' && src[i + 1u] == '/')) i++;
            if (i + 1u < slen) i += 2u;
            continue;
        }
        if (src[i] == '"' || src[i] == '\'') {
            prev_ws = false;
            uchar q = src[i];
            dst[o++] = src[i++];
            while (i < slen && src[i] != q && o + 2u < dcap) {
                if (src[i] == '\\' && i + 1u < slen) {
                    dst[o++] = src[i++];
                    dst[o++] = src[i++];
                } else {
                    dst[o++] = src[i++];
                }
            }
            if (i < slen && o + 1u < dcap) dst[o++] = src[i++];
            continue;
        }
        uchar ch = src[i++];
        if (collapse_ws && (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n')) {
            if (!prev_ws) { dst[o++] = ' '; prev_ws = true; }
            continue;
        }
        prev_ws = false;
        dst[o++] = ch;
    }
    while (o > 0u && (dst[o - 1u] == ' ' || dst[o - 1u] == '\t' ||
                      dst[o - 1u] == '\n' || dst[o - 1u] == '\r')) o--;
    return o;
}

// Define cleaner writes into the shared clean scratch buffer (device memory).
inline uint strip_define_clean_dev(device const uchar* src, uint slen,
                                   device uchar* dst, uint dcap)
{
    uint o = 0, i = 0;
    bool prev_ws = false;
    while (i < slen && o + 1u < dcap) {
        if (src[i] == '\\' && i + 1u < slen && src[i + 1u] == '\n') { i += 2u; continue; }
        if (src[i] == '\\' && i + 2u < slen && src[i + 1u] == '\r' && src[i + 2u] == '\n') { i += 3u; continue; }
        if (src[i] == '/' && i + 1u < slen && src[i + 1u] == '/') break;
        if (src[i] == '/' && i + 1u < slen && src[i + 1u] == '*') {
            i += 2u;
            if (!prev_ws) { dst[o++] = ' '; prev_ws = true; }
            while (i + 1u < slen && !(src[i] == '*' && src[i + 1u] == '/')) i++;
            if (i + 1u < slen) i += 2u;
            continue;
        }
        if (src[i] == '"' || src[i] == '\'') {
            prev_ws = false;
            uchar q = src[i];
            dst[o++] = src[i++];
            while (i < slen && src[i] != q && o + 2u < dcap) {
                // C99 Phase 2 line splicing applies inside string/char literals too.
                if (src[i] == '\\' && i + 1u < slen && src[i + 1u] == '\n') { i += 2u; continue; }
                if (src[i] == '\\' && i + 2u < slen && src[i + 1u] == '\r' && src[i + 2u] == '\n') { i += 3u; continue; }
                if (src[i] == '\\' && i + 1u < slen) {
                    dst[o++] = src[i++];
                    dst[o++] = src[i++];
                } else {
                    dst[o++] = src[i++];
                }
            }
            if (i < slen && o + 1u < dcap) dst[o++] = src[i++];
            continue;
        }
        uchar ch = src[i++];
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            if (!prev_ws) { dst[o++] = ' '; prev_ws = true; }
            continue;
        }
        prev_ws = false;
        dst[o++] = ch;
    }
    while (o > 0u && (dst[o - 1u] == ' ' || dst[o - 1u] == '\t' ||
                      dst[o - 1u] == '\n' || dst[o - 1u] == '\r')) o--;
    return o;
}

// ============================================================
// Keyword matchers (avoid string-literal address space issues)
// ============================================================
inline bool kw_define(device const uchar* p, uint l) {
    return l == 6u && p[0] == 'd' && p[1] == 'e' && p[2] == 'f' && p[3] == 'i' && p[4] == 'n' && p[5] == 'e';
}
inline bool kw_undef(device const uchar* p, uint l) {
    return l == 5u && p[0] == 'u' && p[1] == 'n' && p[2] == 'd' && p[3] == 'e' && p[4] == 'f';
}
inline bool kw_ifdef(device const uchar* p, uint l) {
    return l == 5u && p[0] == 'i' && p[1] == 'f' && p[2] == 'd' && p[3] == 'e' && p[4] == 'f';
}
inline bool kw_ifndef(device const uchar* p, uint l) {
    return l == 6u && p[0] == 'i' && p[1] == 'f' && p[2] == 'n' && p[3] == 'd' && p[4] == 'e' && p[5] == 'f';
}
inline bool kw_if(device const uchar* p, uint l) {
    return l == 2u && p[0] == 'i' && p[1] == 'f';
}
inline bool kw_elif(device const uchar* p, uint l) {
    return l == 4u && p[0] == 'e' && p[1] == 'l' && p[2] == 'i' && p[3] == 'f';
}
inline bool kw_else(device const uchar* p, uint l) {
    return l == 4u && p[0] == 'e' && p[1] == 'l' && p[2] == 's' && p[3] == 'e';
}
inline bool kw_endif(device const uchar* p, uint l) {
    return l == 5u && p[0] == 'e' && p[1] == 'n' && p[2] == 'd' && p[3] == 'i' && p[4] == 'f';
}
inline bool kw_include(device const uchar* p, uint l) {
    return l == 7u && p[0] == 'i' && p[1] == 'n' && p[2] == 'c' && p[3] == 'l' && p[4] == 'u' && p[5] == 'd' && p[6] == 'e';
}
inline bool kw_include_next(device const uchar* p, uint l) {
    return l == 12u && p[0] == 'i' && p[1] == 'n' && p[2] == 'c' && p[3] == 'l' && p[4] == 'u' &&
           p[5] == 'd' && p[6] == 'e' && p[7] == '_' && p[8] == 'n' && p[9] == 'e' && p[10] == 'x' && p[11] == 't';
}
inline bool kw_pragma(device const uchar* p, uint l) {
    return l == 6u && p[0] == 'p' && p[1] == 'r' && p[2] == 'a' && p[3] == 'g' && p[4] == 'm' && p[5] == 'a';
}

// ============================================================
// Include path normalization / lookup / resolution (GPU)
// ============================================================
inline ulong fnv_thread(thread const char* s, uint len) {
    ulong h = 14695981039346656037UL;
    for (uint i = 0; i < len; i++) {
        h ^= (ulong)(uchar)s[i];
        h *= 1099511628211UL;
    }
    return h ? h : 1UL;
}

inline uint norm_join_path_thread(device const char* dir, uint dir_len,
                                  thread const char* rel, uint rel_len,
                                  thread char* out, uint out_cap)
{
    const uint TMP_CAP = 1024u;
    const uint MAX_SEG = 64u;
    uchar tmp[TMP_CAP];
    uint tlen = 0;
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
    ushort seg_s[MAX_SEG];
    ushort seg_l[MAX_SEG];
    int nseg = 0;
    bool abs = (tlen > 0u && tmp[0] == '/');
    uint i = 0;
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
    uint o = 0;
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

inline bool eq_dev_thread(device const char* a, thread const char* b, uint len) {
    for (uint i = 0; i < len; i++) if (a[i] != b[i]) return false;
    return true;
}

inline int lookup_path_thread(device const char* paths, device const VfsLookupSlot* htab,
                              uint hash_cap, thread const char* path, uint len)
{
    ulong h = fnv_thread(path, len);
    uint mask = hash_cap - 1u;
    uint slot = (uint)h & mask;
    for (uint probe = 0; probe < hash_cap; probe++) {
        VfsLookupSlot s = htab[slot];
        if (s.file_id < 0) return -1;
        if (s.key_hash == h && s.key_len == len &&
            eq_dev_thread(paths + s.key_off, path, len)) {
            return s.file_id;
        }
        slot = (slot + 1u) & mask;
    }
    return -1;
}

inline int resolve_include_dev(uint fid,
                               thread const char* rel, uint rel_len,
                               bool is_quoted, bool is_next,
                               device const VfsFileEntry* files,
                               device const char* paths,
                               device const VfsLookupSlot* htab,
                               device const uint* inc_off,
                               device const uint* inc_len,
                               constant MetalVfsParams& vp)
{
    char cand[1024];
    int cur_inc_dir = (fid < vp.num_files) ? files[fid].include_dir_id : -1;
    if (is_quoted && !is_next && fid < vp.num_files) {
        VfsFileEntry cf = files[fid];
        uint clen = norm_join_path_thread(paths + cf.dir_off, cf.dir_len, rel, rel_len, cand, 1024u);
        if (clen > 0u) {
            int id = lookup_path_thread(paths, htab, vp.hash_cap, cand, clen);
            if (id >= 0) return id;
        }
    }
    int start_dir = is_next ? (cur_inc_dir + 1) : 0;
    if (start_dir < 0) start_dir = 0;
    for (int d = start_dir; d < (int)vp.num_inc_dirs; d++) {
        device const char* idir = paths + inc_off[d];
        uint ilen = inc_len[d];
        uint clen = norm_join_path_thread(idir, ilen, rel, rel_len, cand, 1024u);
        if (clen == 0u) continue;
        int id = lookup_path_thread(paths, htab, vp.hash_cap, cand, clen);
        if (id >= 0) {
            if (is_next && id == (int)fid) continue;
            return id;
        }
    }
    return -1;
}

// ============================================================
// #define parsing on cleaned string (must match CPU oracle exactly)
// ============================================================
struct ParsedDefine {
    bool valid;
    ulong name_hash;
    uint name_off;
    uint name_len;
    uint body_off;
    uint body_len;
    uint text_bytes;
    uint param_count;
    short num_params;
    uchar is_variadic;
    uchar has_named_va;
    uchar flags;
    long simple_int_val;
};

inline long fnv_incremental(long h, uchar c) {
    return (h ^ (long)c) * 1099511628211L;
}

inline bool parse_simple_int_lit_tmp(thread const uchar* s, uint n,
                                     thread long& out_val, thread bool& out_is_u)
{
    uint p = 0, e = n;
    while (p < e && pp_is_space(s[p])) p++;
    while (e > p && pp_is_space(s[e - 1u])) e--;
    while (p + 1u < e && s[p] == '(' && s[e - 1u] == ')') {
        p++; e--;
        while (p < e && pp_is_space(s[p])) p++;
        while (e > p && pp_is_space(s[e - 1u])) e--;
    }
    uchar uop = 0;
    if (p < e && (s[p] == '+' || s[p] == '-' || s[p] == '~')) {
        uop = s[p++];
        while (p < e && pp_is_space(s[p])) p++;
    }
    if (p >= e || !pp_is_digit(s[p])) return false;
    const ulong U64MAX = ~0UL;
    ulong v = 0;
    if (s[p] == '0' && p + 1u < e && (s[p + 1u] == 'x' || s[p + 1u] == 'X')) {
        p += 2u;
        uint digits = 0;
        while (p < e && pp_is_xdigit(s[p])) {
            uchar c = s[p++];
            ulong d = (c >= '0' && c <= '9') ? (ulong)(c - '0') :
                      (c >= 'a' && c <= 'f') ? (ulong)(c - 'a' + 10) : (ulong)(c - 'A' + 10);
            if (v > (U64MAX >> 4)) return false;
            v = (v << 4) | d;
            digits++;
        }
        if (digits == 0u) return false;
    } else if (s[p] == '0' && p + 1u < e && (s[p + 1u] == 'b' || s[p + 1u] == 'B')) {
        p += 2u;
        uint digits = 0;
        while (p < e && (s[p] == '0' || s[p] == '1')) {
            if (v > (U64MAX >> 1)) return false;
            v = (v << 1) | (ulong)(s[p++] - '0');
            digits++;
        }
        if (digits == 0u) return false;
    } else if (s[p] == '0') {
        p++;
        while (p < e && s[p] >= '0' && s[p] <= '7') {
            if (v > (U64MAX >> 3)) return false;
            v = (v << 3) | (ulong)(s[p++] - '0');
        }
    } else {
        while (p < e && pp_is_digit(s[p])) {
            ulong d = (ulong)(s[p++] - '0');
            if (v > 1844674407370955161UL ||
                (v == 1844674407370955161UL && d > 5UL)) return false;
            v = v * 10UL + d;
        }
    }
    uint sl = e - p;
    if (sl > 3u) return false;
    bool has_u = false;
    if (sl == 1u) {
        uchar a = s[p];
        if (a == 'u' || a == 'U') has_u = true;
        else if (a != 'l' && a != 'L') return false;
    } else if (sl == 2u) {
        uchar a = s[p], b = s[p + 1u];
        if ((a == 'u' || a == 'U') && (b == 'l' || b == 'L')) has_u = true;
        else if ((a == 'l' || a == 'L') && (b == 'u' || b == 'U')) has_u = true;
        else if (!(a == 'l' && b == 'l') && !(a == 'L' && b == 'L')) return false;
    } else if (sl == 3u) {
        uchar a = s[p], b = s[p + 1u], c = s[p + 2u];
        if ((a == 'u' || a == 'U') && b == 'l' && c == 'l') has_u = true;
        else if ((a == 'u' || a == 'U') && b == 'L' && c == 'L') has_u = true;
        else if (a == 'l' && b == 'l' && (c == 'u' || c == 'U')) has_u = true;
        else if (a == 'L' && b == 'L' && (c == 'u' || c == 'U')) has_u = true;
        else return false;
    }
    bool is_u = has_u;
    if (!is_u && v > 0x7FFFFFFFFFFFFFFFUL) is_u = true;
    long iv;
    if (uop == '-') iv = (long)(0UL - v);
    else if (uop == '~') iv = (long)(~v);
    else iv = (long)v;
    out_val = iv;
    out_is_u = is_u;
    return true;
}

inline void parse_define_clean(device const uchar* clean, uint clen,
                               bool emit,
                               device uchar* text_base,
                               uint text_off,
                               device VfsMacroParam* params_base,
                               thread ParsedDefine& out)
{
    out.valid = false;
    out.name_hash = 0;
    out.name_off = 0;
    out.name_len = 0;
    out.body_off = 0;
    out.body_len = 0;
    out.text_bytes = 0;
    out.param_count = 0;
    out.num_params = -1;
    out.is_variadic = 0;
    out.has_named_va = 0;
    out.flags = 0;
    out.simple_int_val = 0;

    uint p = 0;
    while (p < clen && clean[p] == ' ') p++;
    if (p >= clen || !pp_is_ident_start(clean[p])) return;
    uint name_s = p;
    while (p < clen && pp_is_ident_cont(clean[p])) p++;
    uint name_len = p - name_s;
    ulong nh = pp_fnva_hash_ptr((device const char*)clean + name_s, name_len);
    uint tpos = name_len + 1u; // name + NUL
    if (emit) {
        for (uint i = 0; i < name_len; i++) text_base[i] = clean[name_s + i];
        text_base[name_len] = 0;
    }
    out.valid = true;
    out.name_hash = nh;
    out.name_off = text_off;
    out.name_len = name_len;

    short num_params = -1;
    uchar is_var = 0, has_nva = 0;
    uint pcnt = 0;
    if (p < clen && clean[p] == '(') {
        num_params = 0;
        p++;
        while (p < clen) {
            while (p < clen && clean[p] == ' ') p++;
            if (p < clen && clean[p] == ')') { p++; break; }
            if (p + 2u < clen && clean[p] == '.' && clean[p + 1u] == '.' && clean[p + 2u] == '.') {
                is_var = 1; p += 3u;
                while (p < clen && clean[p] == ' ') p++;
                if (p < clen && clean[p] == ')') p++;
                break;
            }
            if (p < clen && pp_is_ident_start(clean[p])) {
                uint ps = p;
                while (p < clen && pp_is_ident_cont(clean[p])) p++;
                uint pl = p - ps;
                while (p < clen && clean[p] == ' ') p++;
                if (p + 2u < clen && clean[p] == '.' && clean[p + 1u] == '.' && clean[p + 2u] == '.') {
                    is_var = 1; has_nva = 1;
                    if (pcnt < PP_MAX_PARAMS_M) {
                        ulong ph = pp_fnva_hash_ptr((device const char*)clean + ps, pl);
                        if (emit) {
                            for (uint i = 0; i < pl; i++) text_base[tpos + i] = clean[ps + i];
                            text_base[tpos + pl] = 0;
                            params_base[pcnt].hash = ph;
                            params_base[pcnt].off = text_off + tpos;
                            params_base[pcnt].len = pl;
                        }
                        tpos += pl + 1u;
                        pcnt++;
                    }
                    p += 3u;
                    while (p < clen && clean[p] == ' ') p++;
                    if (p < clen && clean[p] == ')') p++;
                    break;
                }
                if (pcnt < PP_MAX_PARAMS_M) {
                    ulong ph = pp_fnva_hash_ptr((device const char*)clean + ps, pl);
                    if (emit) {
                        for (uint i = 0; i < pl; i++) text_base[tpos + i] = clean[ps + i];
                        text_base[tpos + pl] = 0;
                        params_base[pcnt].hash = ph;
                        params_base[pcnt].off = text_off + tpos;
                        params_base[pcnt].len = pl;
                    }
                    tpos += pl + 1u;
                    pcnt++;
                    num_params++;
                }
            }
            while (p < clen && clean[p] == ' ') p++;
            if (p < clen && clean[p] == ',') { p++; continue; }
            if (p < clen && clean[p] == ')') { p++; break; }
            break;
        }
    }

    while (p < clen && clean[p] == ' ') p++;
    uint body_s = p;
    uint body_len = (p < clen) ? (clen - p) : 0u;

    bool has_hash = false, has_ident = false;
    bool in_str = false, in_chr = false;
    uchar tmp[128];
    bool tmp_ok = (body_len < 128u);
    for (uint i = 0; i < body_len; i++) {
        uchar c = clean[body_s + i];
        if (tmp_ok) tmp[i] = c;
        if (in_str) {
            if (c == '\\' && i + 1u < body_len) {
                i++;
                if (tmp_ok) tmp[i] = clean[body_s + i];
                continue;
            }
            if (c == '"') in_str = false;
            continue;
        }
        if (in_chr) {
            if (c == '\\' && i + 1u < body_len) {
                i++;
                if (tmp_ok) tmp[i] = clean[body_s + i];
                continue;
            }
            if (c == '\'') in_chr = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == '\'') { in_chr = true; continue; }
        if (c == '#') has_hash = true;
        else if (pp_is_ident_start(c)) has_ident = true;
    }
    if (tmp_ok) tmp[body_len] = 0;

    uchar fl = 0;
    long sval = 0;
    if (body_len == 0u) fl |= (uchar)VMD_EMPTY;
    if (has_hash) fl |= (uchar)VMD_HAS_HASH;
    if (num_params < 0 && body_len < 128u) {
        long v = 0; bool is_u = false;
        if (parse_simple_int_lit_tmp(tmp, body_len, v, is_u)) {
            fl |= (uchar)VMD_SIMPLE_INT;
            sval = v;
            if (is_u) fl |= (uchar)VMD_INT_UNSIGNED;
        }
    }
    if (num_params < 0 && body_len > 0u && !has_hash && !has_ident) {
        fl |= (uchar)VMD_SIMPLE_LIT;
    }

    out.body_len = body_len;
    out.body_off = body_len ? (text_off + tpos) : 0u;
    if (emit && body_len > 0u) {
        for (uint i = 0; i < body_len; i++) text_base[tpos + i] = clean[body_s + i];
        text_base[tpos + body_len] = 0;
    }
    if (body_len > 0u) tpos += body_len + 1u;

    out.text_bytes = tpos;
    out.param_count = pcnt;
    out.num_params = num_params;
    out.is_variadic = is_var;
    out.has_named_va = has_nva;
    out.flags = fl;
    out.simple_int_val = (fl & (uchar)VMD_SIMPLE_INT) ? sval : 0L;
}

// ============================================================
// Kernel 1: DFA reduce over 256-byte chunks
// ============================================================
kernel void k_vfs_dfa_reduce(device const uchar* data [[buffer(0)]],
                             constant uint& n [[buffer(1)]],
                             device ulong* chunk_trans [[buffer(2)]],
                             device uint* chunk_nl [[buffer(3)]],
                             constant uint& num_chunks [[buffer(4)]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint s_buf[4096]; // 16 KB = 64 chunks * 256 B
    uint block_byte0 = (bid * 64u) * VFS_DFA_CHUNK_M;
    uint rem = (block_byte0 < n) ? (n - block_byte0) : 0u;
    if (rem > 16384u) rem = 16384u;
    uint full_words = rem >> 2u;
    device const uint* src32 = (device const uint*)(data + block_byte0);
    for (uint w = tid; w < full_words; w += 64u) s_buf[w] = src32[w];
    if (tid == 0u && (rem & 3u)) {
        uint tail = 0;
        uint base = full_words << 2u;
        for (uint k = 0; k < (rem & 3u); k++) {
            tail |= ((uint)data[block_byte0 + base + k]) << (k * 8u);
        }
        s_buf[full_words] = tail;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cid = bid * 64u + tid;
    if (cid >= num_chunks) return;
    uint s = cid * VFS_DFA_CHUNK_M;
    uint len = (s + VFS_DFA_CHUNK_M <= n) ? VFS_DFA_CHUNK_M : (n - s);
    threadgroup const uchar* chunk = reinterpret_cast<threadgroup const uchar*>(s_buf) + tid * VFS_DFA_CHUNK_M;
    ulong acc = DFA_IDENTITY_M;
    uint nl = 0;
    bool prev_def = false;
    for (uint i = 0; i < len; i++) {
        uchar c = chunk[i];
        if (!is_dfa_special(c)) {
            if (!prev_def) {
                acc = dfa_compose(acc, dfa_char_trans(c));
                prev_def = true;
            }
        } else {
            acc = dfa_compose(acc, dfa_char_trans(c));
            prev_def = false;
            if (c == '\n') nl++;
        }
    }
    chunk_trans[cid] = acc;
    chunk_nl[cid] = nl;
}

// ============================================================
// Kernel 2: directive count per 256-byte chunk
// ============================================================
kernel void k_vfs_dir_count(device const uchar* data [[buffer(0)]],
                            constant uint& n [[buffer(1)]],
                            device const ulong* chunk_dfa_pre [[buffer(2)]],
                            device uint* chunk_dcnt [[buffer(3)]],
                            constant uint& num_chunks [[buffer(4)]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint s_buf[4096];
    uint block_byte0 = (bid * 64u) * VFS_DFA_CHUNK_M;
    uint rem = (block_byte0 < n) ? (n - block_byte0) : 0u;
    if (rem > 16384u) rem = 16384u;
    uint full_words = rem >> 2u;
    device const uint* src32 = (device const uint*)(data + block_byte0);
    for (uint w = tid; w < full_words; w += 64u) s_buf[w] = src32[w];
    if (tid == 0u && (rem & 3u)) {
        uint tail = 0;
        uint base = full_words << 2u;
        for (uint k = 0; k < (rem & 3u); k++) {
            tail |= ((uint)data[block_byte0 + base + k]) << (k * 8u);
        }
        s_buf[full_words] = tail;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cid = bid * 64u + tid;
    if (cid >= num_chunks) return;
    uint s = cid * VFS_DFA_CHUNK_M;
    uint len = (s + VFS_DFA_CHUNK_M <= n) ? VFS_DFA_CHUNK_M : (n - s);
    threadgroup const uchar* chunk = reinterpret_cast<threadgroup const uchar*>(s_buf) + tid * VFS_DFA_CHUNK_M;

    if (len == VFS_DFA_CHUNK_M) {
        threadgroup const ulong* w64 = reinterpret_cast<threadgroup const ulong*>(chunk);
        ulong has_h = 0UL;
        for (uint k = 0; k < 32u; k++) {
            ulong x = w64[k] ^ 0x2323232323232323UL;
            has_h |= (x - 0x0101010101010101UL) & ~x & 0x8080808080808080UL;
        }
        if (has_h == 0UL) { chunk_dcnt[cid] = 0u; return; }
    }

    uchar st = dfa_apply(chunk_dfa_pre[cid], (uchar)S_BOL);
    uint cnt = 0;
    for (uint off = 0; off < len; off++) {
        uchar c = chunk[off];
        if (c == '#' && (st == (uchar)S_CODE || st == (uchar)S_BOL)) {
            if (is_dir_line_start(data, s + off)) cnt++;
        }
        st = lex_step(st, c);
    }
    chunk_dcnt[cid] = cnt;
}

// ============================================================
// Kernel 3: emit VfsDirEntry per directive
// ============================================================
kernel void k_vfs_dir_emit(device const uchar* data [[buffer(0)]],
                           constant uint& n [[buffer(1)]],
                           device const ulong* chunk_dfa_pre [[buffer(2)]],
                           device const uint* chunk_dcnt [[buffer(3)]],
                           device const uint* chunk_doff [[buffer(4)]],
                           constant uint& num_chunks [[buffer(5)]],
                           device VfsDirEntry* out_dirs [[buffer(6)]],
                           uint gid [[thread_position_in_grid]])
{
    uint cid = gid;
    if (cid >= num_chunks) return;
    if (chunk_dcnt[cid] == 0u) return;
    uint s = cid * VFS_DFA_CHUNK_M;
    uint e = s + VFS_DFA_CHUNK_M;
    if (e > n) e = n;
    uchar st = dfa_apply(chunk_dfa_pre[cid], (uchar)S_BOL);
    uint out_base = chunk_doff[cid];
    uint cnt = 0;
    for (uint pos = s; pos < e; pos++) {
        uchar c = data[pos];
        if (c == '#' && (st == (uchar)S_CODE || st == (uchar)S_BOL)) {
            if (is_dir_line_start(data, pos)) {
                VfsDirEntry d{};
                d.file_id = 0u;
                d.line_no = 0u;
                d.off = pos;
                d.end_off = 0u;
                d.arg_off = 0u;
                d.arg_len = 0u;
                d.kind = (uchar)DIR_OTHER;
                d.flags = 0u;
                d.resolved_fid = -1;
                d.def_id = PP_U32_MAX;
                d.jump_false = PP_U32_MAX;
                d.jump_end = PP_U32_MAX;
                d.arg_hash = 0UL;
                out_dirs[out_base + cnt] = d;
                cnt++;
            }
        }
        st = lex_step(st, c);
    }
}

// ============================================================
// Kernel 4: per-file [dir_start, dir_count) + base line
// ============================================================
kernel void k_vfs_map_file_dirs(device const VfsFileEntry* files [[buffer(0)]],
                                constant uint& num_files [[buffer(1)]],
                                device const VfsDirEntry* dirs [[buffer(2)]],
                                constant uint& total_dirs [[buffer(3)]],
                                device const uint* chunk_nl_pre [[buffer(4)]],
                                device const uchar* data [[buffer(5)]],
                                device VfsFileIndex* file_idx [[buffer(6)]],
                                device uint* file_base_nl [[buffer(7)]],
                                uint gid [[thread_position_in_grid]])
{
    uint fid = gid;
    if (fid >= num_files) return;
    uint lo_off = files[fid].data_off;
    uint hi_off = lo_off + files[fid].data_len;

    uint l = 0, r = total_dirs;
    while (l < r) {
        uint m = (l + r) >> 1u;
        if (dirs[m].off < lo_off) l = m + 1u; else r = m;
    }
    uint ds = l;
    r = total_dirs;
    while (l < r) {
        uint m = (l + r) >> 1u;
        if (dirs[m].off < hi_off) l = m + 1u; else r = m;
    }
    VfsFileIndex fi{};
    fi.dir_start = ds;
    fi.dir_count = l - ds;
    fi.guard_dir_idx = PP_U32_MAX;
    fi.is_pragma_once = 0u;
    fi.guard_hash = 0UL;
    file_idx[fid] = fi;

    uint cid = lo_off >> 8u;
    uint nl = chunk_nl_pre[cid];
    uint chunk_s = cid << 8u;
    for (uint i = chunk_s; i < lo_off; i++) if (data[i] == '\n') nl++;
    file_base_nl[fid] = nl;
}

// ============================================================
// Kernel 5: per-directive owner file_id + 1-based line_no
// ============================================================
kernel void k_vfs_dir_owner(device const VfsFileEntry* files [[buffer(0)]],
                            constant uint& num_files [[buffer(1)]],
                            device VfsDirEntry* dirs [[buffer(2)]],
                            constant uint& total_dirs [[buffer(3)]],
                            device const uint* chunk_nl_pre [[buffer(4)]],
                            device const uchar* data [[buffer(5)]],
                            device const uint* file_base_nl [[buffer(6)]],
                            constant uint& data_size [[buffer(7)]],
                            uint gid [[thread_position_in_grid]])
{
    uint did = gid;
    if (did >= total_dirs) return;
    uint key = dirs[did].off;
    dirs[did].end_off = scan_directive_end(data, data_size, key);
    uint l = 0, r = num_files;
    while (l < r) {
        uint m = (l + r) >> 1u;
        if (files[m].data_off + files[m].data_len <= key) l = m + 1u; else r = m;
    }
    int32_t fid = -1;
    if (l < num_files && key >= files[l].data_off && key < files[l].data_off + files[l].data_len) {
        fid = (int32_t)l;
    }
    if (fid < 0) { dirs[did].file_id = 0u; dirs[did].line_no = 0u; return; }
    dirs[did].file_id = (uint)fid;
    uint cid = key >> 8u;
    uint nl = chunk_nl_pre[cid];
    uint chunk_s = cid << 8u;
    for (uint i = chunk_s; i < key; i++) if (data[i] == '\n') nl++;
    uint base = file_base_nl[(uint)fid];
    dirs[did].line_no = (nl >= base) ? (nl - base + 1u) : 1u;
}

inline uint skip_dir_ws_com_dev(device const uchar* data, uint p, uint e) {
    while (p < e) {
        uchar c = data[p];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v') { p++; continue; }
        if (c == '\\' && p + 1u < e && data[p + 1u] == '\n') { p += 2u; continue; }
        if (c == '\\' && p + 2u < e && data[p + 1u] == '\r' && data[p + 2u] == '\n') { p += 3u; continue; }
        if (c == '/' && p + 1u < e && data[p + 1u] == '*') {
            p += 2u;
            while (p + 1u < e && !(data[p] == '*' && data[p + 1u] == '/')) p++;
            if (p + 1u < e) p += 2u; else p = e;
            continue;
        }
        break;
    }
    return p;
}

// ============================================================
// Kernel 6: predecode every directive (kinds, if-folds, include pre-resolve, define stats)
// ============================================================
kernel void k_vfs_predecode_dirs(device const uchar* data [[buffer(0)]],
                                 device const VfsFileEntry* files [[buffer(1)]],
                                 device const char* paths [[buffer(2)]],
                                 device const VfsLookupSlot* htab [[buffer(3)]],
                                 device const uint* inc_off [[buffer(4)]],
                                 device const uint* inc_len [[buffer(5)]],
                                 constant MetalVfsParams& vp [[buffer(6)]],
                                 device VfsDirEntry* dirs [[buffer(7)]],
                                 constant uint& num_dirs [[buffer(8)]],
                                 device uchar* clean_scratch [[buffer(9)]],
                                 device uint* stat_isdef [[buffer(10)]],
                                 device uint* stat_text [[buffer(11)]],
                                 device uint* stat_param [[buffer(12)]],
                                 device atomic_uint* global_bloom [[buffer(13)]],
                                 device atomic_uint* undef_bloom [[buffer(14)]],
                                 uint gid [[thread_position_in_grid]])
{
    uint did = gid;
    if (did >= num_dirs) return;
    VfsDirEntry out = dirs[did];
    out.kind = (uchar)DIR_OTHER;
    out.flags = 0u;
    out.arg_off = 0u;
    out.arg_len = 0u;
    out.arg_hash = 0UL;
    out.resolved_fid = -1;
    out.def_id = PP_U32_MAX;
    stat_isdef[did] = 0u;
    stat_text[did] = 0u;
    stat_param[did] = 0u;

    uint fid = out.file_id;
    uint file_end = (fid < vp.num_files) ? (files[fid].data_off + files[fid].data_len) : vp.data_size;
    uint g_end = (out.end_off > file_end) ? file_end : out.end_off;
    uint dp = out.off + 1u;
    while (dp < g_end && (data[dp] == ' ' || data[dp] == '\t')) dp++;
    uint kw_s = dp;
    while (dp < g_end && pp_is_ident_cont(data[dp])) dp++;
    uint kw_l = dp - kw_s;
    uint rest_s = dp;
    uint rest_e = g_end;
    if (rest_e > rest_s && data[rest_e - 1u] == '\n') rest_e--;
    if (rest_e > rest_s && data[rest_e - 1u] == '\r') rest_e--;
    uint rlen = (rest_e > rest_s) ? (rest_e - rest_s) : 0u;

    if (kw_define(data + kw_s, kw_l)) {
        out.kind = (uchar)DIR_DEFINE;
        uint cap = (out.end_off > out.off) ? (out.end_off - out.off) : 1u;
        device uchar* cdst = clean_scratch + out.off;
        uint clen = strip_define_clean_dev(data + rest_s, rlen, cdst, cap);
        cdst[clen] = 0;
        ParsedDefine pd;
        parse_define_clean(cdst, clen, false, nullptr, 0u, nullptr, pd);
        if (pd.valid) {
            stat_isdef[did] = 1u;
            stat_text[did] = pd.text_bytes;
            stat_param[did] = pd.param_count;
            out.arg_hash = pd.name_hash;
        }
    } else if (kw_undef(data + kw_s, kw_l)) {
        out.kind = (uchar)DIR_UNDEF;
        uint k = rest_s;
        while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
        uint ns = k;
        while (k < rest_e && pp_is_ident_cont(data[k])) k++;
        if (k > ns) {
            out.arg_off = ns;
            out.arg_len = k - ns;
            out.arg_hash = pp_fnva_hash_ptr((device const char*)data + ns, k - ns);
            pp_bloom_set_atomic(undef_bloom, PP_UBLOOM_MASK_M, out.arg_hash);
        }
    } else if (kw_ifdef(data + kw_s, kw_l) || kw_ifndef(data + kw_s, kw_l)) {
        out.kind = kw_ifdef(data + kw_s, kw_l) ? (uchar)DIR_IFDEF : (uchar)DIR_IFNDEF;
        uint k = rest_s;
        while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
        uint ns = k;
        while (k < rest_e && pp_is_ident_cont(data[k])) k++;
        if (k > ns) {
            out.arg_off = ns;
            out.arg_len = k - ns;
            out.arg_hash = pp_fnva_hash_ptr((device const char*)data + ns, k - ns);
        }
    } else if (kw_if(data + kw_s, kw_l)) {
        out.kind = (uchar)DIR_IF;
        uchar cl[512];
        uint cln = 0;
        if (rlen < 500u) cln = strip_general_dev(data + rest_s, rlen, cl, 512u, false);
        bool folded = false;
        if (cln > 0u) {
            uint lo = 0, hi = cln;
            while (lo < hi && (cl[lo] == ' ' || cl[lo] == '\t')) lo++;
            while (hi > lo && (cl[hi - 1u] == ' ' || cl[hi - 1u] == '\t')) hi--;
            while (hi > lo + 1u && cl[lo] == '(' && cl[hi - 1u] == ')') {
                lo++; hi--;
                while (lo < hi && (cl[lo] == ' ' || cl[lo] == '\t')) lo++;
                while (hi > lo && (cl[hi - 1u] == ' ' || cl[hi - 1u] == '\t')) hi--;
            }
            if (hi - lo == 1u && (cl[lo] == '0' || cl[lo] == '1')) {
                out.kind = (cl[lo] == '0') ? (uchar)DIR_IF_0 : (uchar)DIR_IF_1;
                folded = true;
            }
        }
        if (!folded && cln > 0u) {
            uint p = 0;
            while (p < cln && (cl[p] == ' ' || cl[p] == '\t')) p++;
            bool neg = false;
            if (p < cln && cl[p] == '!') {
                neg = true; p++;
                while (p < cln && (cl[p] == ' ' || cl[p] == '\t')) p++;
            }
            if (p + 7u <= cln &&
                cl[p] == 'd' && cl[p + 1u] == 'e' && cl[p + 2u] == 'f' &&
                cl[p + 3u] == 'i' && cl[p + 4u] == 'n' && cl[p + 5u] == 'e' &&
                cl[p + 6u] == 'd' &&
                (p + 7u == cln || !pp_is_ident_cont(cl[p + 7u]))) {
                uint k = p + 7u;
                while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                bool par = false;
                if (k < cln && cl[k] == '(') {
                    par = true; k++;
                    while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                }
                uint ns = k;
                while (k < cln && pp_is_ident_cont(cl[k])) k++;
                uint ne = k;
                if (par) {
                    while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                    if (k < cln && cl[k] == ')') k++;
                }
                while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                if (k == cln && ne > ns) {
                    // Locate identifier substring in raw directive data.
                    uint idlen = ne - ns;
                    uint rk = rest_s;
                    bool found = false;
                    while (rk + idlen <= rest_e) {
                        bool match = true;
                        for (uint q = 0; q < idlen; q++) {
                            if (data[rk + q] != cl[ns + q]) { match = false; break; }
                        }
                        if (match &&
                            (rk == rest_s || !pp_is_ident_cont(data[rk - 1u])) &&
                            (rk + idlen == rest_e || !pp_is_ident_cont(data[rk + idlen]))) {
                            out.kind = neg ? (uchar)DIR_IFNDEF : (uchar)DIR_IFDEF;
                            out.arg_off = rk;
                            out.arg_len = idlen;
                            out.arg_hash = pp_fnva_hash_ptr((device const char*)data + rk, idlen);
                            found = true;
                            break;
                        }
                        rk++;
                    }
                    if (found) folded = true;
                }
            }
        }
        if (!folded) {
            out.kind = (uchar)DIR_IF;
            out.arg_off = rest_s;
            out.arg_len = rlen;
        }
    } else if (kw_elif(data + kw_s, kw_l)) {
        out.kind = (uchar)DIR_ELIF;
        uchar cl[512];
        uint cln = 0;
        if (rlen < 500u) cln = strip_general_dev(data + rest_s, rlen, cl, 512u, false);
        bool folded = false;
        if (cln > 0u) {
            uint lo = 0, hi = cln;
            while (lo < hi && (cl[lo] == ' ' || cl[lo] == '\t')) lo++;
            while (hi > lo && (cl[hi - 1u] == ' ' || cl[hi - 1u] == '\t')) hi--;
            while (hi > lo + 1u && cl[lo] == '(' && cl[hi - 1u] == ')') {
                lo++; hi--;
                while (lo < hi && (cl[lo] == ' ' || cl[lo] == '\t')) lo++;
                while (hi > lo && (cl[hi - 1u] == ' ' || cl[hi - 1u] == '\t')) hi--;
            }
            if (hi - lo == 1u && (cl[lo] == '0' || cl[lo] == '1')) {
                out.kind = (cl[lo] == '0') ? (uchar)DIR_ELIF_0 : (uchar)DIR_ELIF_1;
                folded = true;
            }
        }
        if (!folded) {
            out.kind = (uchar)DIR_ELIF;
            out.arg_off = rest_s;
            out.arg_len = rlen;
        }
    } else if (kw_else(data + kw_s, kw_l)) {
        out.kind = (uchar)DIR_ELSE;
    } else if (kw_endif(data + kw_s, kw_l)) {
        out.kind = (uchar)DIR_ENDIF;
    } else if (kw_include(data + kw_s, kw_l) || kw_include_next(data + kw_s, kw_l)) {
        bool is_next = kw_include_next(data + kw_s, kw_l);
        out.kind = is_next ? (uchar)DIR_INCLUDE_NEXT : (uchar)DIR_INCLUDE;
        uint p = skip_dir_ws_com_dev(data, rest_s, rest_e);
        if (p < rest_e && (data[p] == '"' || data[p] == '<')) {
            bool quoted = (data[p] == '"');
            uchar close_ch = quoted ? (uchar)'"' : (uchar)'>';
            uint rs = p + 1u;
            uint q = rs;
            thread char relbuf[1024];
            uint rlen = 0;
            bool closed = false, over = false;
            while (q < rest_e) {
                uchar ch = data[q];
                if (ch == '\\' && q + 1u < rest_e && data[q + 1u] == '\n') { q += 2u; continue; }
                if (ch == '\\' && q + 2u < rest_e && data[q + 1u] == '\r' && data[q + 2u] == '\n') { q += 3u; continue; }
                if (ch == close_ch) { closed = true; break; }
                if (ch == '\n' || ch == 0) break;
                if (rlen >= 1024u) { over = true; break; }
                relbuf[rlen++] = (char)ch;
                q++;
            }
            if (closed && !over) {
                out.arg_off = rs;
                out.arg_len = q - rs;
                if (rlen > 0u) {
                    out.resolved_fid = resolve_include_dev(
                        fid, relbuf, rlen, quoted, is_next,
                        files, paths, htab, inc_off, inc_len, vp);
                } else {
                    out.resolved_fid = -1;
                }
            } else {
                out.resolved_fid = -1;
            }
        } else if (p < rest_e) {
            out.resolved_fid = (int)PP_INCLUDE_COMPUTED;
            uint ae = rest_e;
            while (ae > p && (data[ae - 1u] == ' ' || data[ae - 1u] == '\t' ||
                              data[ae - 1u] == '\r' || data[ae - 1u] == '\n')) ae--;
            out.arg_off = p;
            out.arg_len = (ae > p) ? (ae - p) : 0u;
        } else {
            out.resolved_fid = -1;
        }
    } else if (kw_pragma(data + kw_s, kw_l)) {
        uchar cl[256];
        uint cln = 0;
        if (rlen < 250u) cln = strip_general_dev(data + rest_s, rlen, cl, 256u, false);
        uint k = 0;
        while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
        if (k + 4u <= cln && cl[k] == 'o' && cl[k + 1u] == 'n' && cl[k + 2u] == 'c' && cl[k + 3u] == 'e' &&
            (k + 4u == cln || !pp_is_ident_cont(cl[k + 4u]))) {
            out.kind = (uchar)DIR_PRAGMA_ONCE;
        } else if (k + 4u <= cln && cl[k] == 'p' && cl[k + 1u] == 'a' && cl[k + 2u] == 'c' && cl[k + 3u] == 'k' &&
                   (k + 4u == cln || !pp_is_ident_cont(cl[k + 4u]))) {
            out.kind = (uchar)DIR_PRAGMA_PACK;
        }
    }

    dirs[did] = out;
}

// ============================================================
// Kernel 7: deterministic define emit (2nd pass)
// ============================================================
kernel void k_vfs_emit_defines(device VfsDirEntry* dirs [[buffer(0)]],
                               constant uint& num_dirs [[buffer(1)]],
                               device const uint* stat_isdef [[buffer(2)]],
                               device const uint* defid_pre [[buffer(3)]],
                               device const uint* text_pre [[buffer(4)]],
                               device const uint* param_pre [[buffer(5)]],
                               device const uchar* clean_scratch [[buffer(6)]],
                               device VfsMacroDef* vmd_defs [[buffer(7)]],
                               device VfsMacroParam* vmd_params [[buffer(8)]],
                               device uchar* vmd_text [[buffer(9)]],
                               device atomic_uint* global_bloom [[buffer(10)]],
                               uint gid [[thread_position_in_grid]])
{
    uint did = gid;
    if (did >= num_dirs) return;
    if (stat_isdef[did] == 0u) return;
    uint def_id = defid_pre[did];
    device const uchar* clean = clean_scratch + dirs[did].off;
    uint clen = 0;
    while (clean[clen] != 0) clen++;
    uint text_off = text_pre[did];
    device uchar* text_base = vmd_text + text_off;
    device VfsMacroParam* params_base = vmd_params + param_pre[did];
    ParsedDefine pd;
    parse_define_clean(clean, clen, true, text_base, text_off, params_base, pd);
    VfsMacroDef def{};
    def.name_hash = pd.name_hash;
    def.simple_int_val = pd.simple_int_val;
    def.name_off = pd.name_off;
    def.name_len = pd.name_len;
    def.body_off = pd.body_off;
    def.body_len = pd.body_len;
    def.param_start = param_pre[did];
    def.num_params = pd.num_params;
    def.is_variadic = pd.is_variadic;
    def.has_named_va = pd.has_named_va;
    def.flags = pd.flags;
    vmd_defs[def_id] = def;
    dirs[did].def_id = def_id;
    dirs[did].arg_hash = pd.name_hash;
    pp_bloom_set_atomic(global_bloom, PP_GBLOOM_MASK_M, pd.name_hash);
}

// ============================================================
// Kernel 8: parse CLI -D predefs (single thread, deterministic)
// ============================================================
kernel void k_vfs_parse_predefs(device const char* predefs [[buffer(0)]],
                                constant uint& predefs_len [[buffer(1)]],
                                device uchar* clean_scratch [[buffer(2)]],
                                constant uint& clean_base_off [[buffer(3)]],
                                device VfsMacroDef* vmd_defs [[buffer(4)]],
                                device VfsMacroParam* vmd_params [[buffer(5)]],
                                device uchar* vmd_text [[buffer(6)]],
                                device atomic_uint* global_bloom [[buffer(7)]],
                                device uint* predef_defs [[buffer(8)]],
                                device uint* counters [[buffer(9)]],
                                constant uint& base_defs [[buffer(10)]],
                                constant uint& base_params [[buffer(11)]],
                                constant uint& base_text [[buffer(12)]])
{
    uint def_idx = base_defs;
    uint par_idx = base_params;
    uint txt_cur = base_text;
    uint cnt = 0;
    uint p = 0;
    while (p < predefs_len) {
        uint ls = p;
        while (p < predefs_len && predefs[p] != '\n') p++;
        uint le = p;
        if (p < predefs_len) p++;
        if (le - ls > 8u &&
            predefs[ls] == '#' && predefs[ls + 1u] == 'd' && predefs[ls + 2u] == 'e' &&
            predefs[ls + 3u] == 'f' && predefs[ls + 4u] == 'i' && predefs[ls + 5u] == 'n' &&
            predefs[ls + 6u] == 'e' && predefs[ls + 7u] == ' ') {
            uint rlen = le - ls - 8u;
            device uchar* cdst = clean_scratch + clean_base_off + ls;
            uint cap = rlen + 2u;
            uint clen = strip_define_clean_dev((device const uchar*)(predefs + ls + 8u), rlen, cdst, cap);
            cdst[clen] = 0;
            device uchar* text_base = vmd_text + txt_cur;
            device VfsMacroParam* params_base = vmd_params + par_idx;
            ParsedDefine pd;
            parse_define_clean(cdst, clen, true, text_base, txt_cur, params_base, pd);
            if (pd.valid) {
                VfsMacroDef def{};
                def.name_hash = pd.name_hash;
                def.simple_int_val = pd.simple_int_val;
                def.name_off = pd.name_off;
                def.name_len = pd.name_len;
                def.body_off = pd.body_off;
                def.body_len = pd.body_len;
                def.param_start = par_idx;
                def.num_params = pd.num_params;
                def.is_variadic = pd.is_variadic;
                def.has_named_va = pd.has_named_va;
                def.flags = pd.flags;
                vmd_defs[def_idx] = def;
                predef_defs[cnt] = def_idx;
                pp_bloom_set_atomic(global_bloom, PP_GBLOOM_MASK_M, pd.name_hash);
                def_idx++;
                cnt++;
                par_idx += pd.param_count;
                txt_cur += pd.text_bytes;
            }
        }
    }
    counters[0] = cnt;
    counters[1] = def_idx;
    counters[2] = par_idx;
    counters[3] = txt_cur;
}

// ============================================================
// Kernel 9: O(1) #if/#endif links + include-guard detection
// ============================================================
inline bool ws_comments_only(device const uchar* data, uint start, uint end) {
    uint p = start;
    while (p < end) {
        uchar c = data[p];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') { p++; continue; }
        if (c == '/' && p + 1u < end && data[p + 1u] == '/') {
            p += 2u;
            while (p < end && data[p] != '\n') p++;
            continue;
        }
        if (c == '/' && p + 1u < end && data[p + 1u] == '*') {
            p += 2u;
            while (p + 1u < end && !(data[p] == '*' && data[p + 1u] == '/')) p++;
            if (p + 1u < end) p += 2u; else p = end;
            continue;
        }
        return false;
    }
    return true;
}

kernel void k_vfs_link_if_and_guards(device const uchar* data [[buffer(0)]],
                                     device const VfsFileEntry* files [[buffer(1)]],
                                     constant uint& num_files [[buffer(2)]],
                                     device VfsDirEntry* dirs [[buffer(3)]],
                                     device VfsFileIndex* file_idx [[buffer(4)]],
                                     uint gid [[thread_position_in_grid]])
{
    uint fid = gid;
    if (fid >= num_files) return;
    uint ds = file_idx[fid].dir_start;
    uint de = ds + file_idx[fid].dir_count;

    uint stk_open[PP_MAX_IF_DEPTH_M];
    uint stk_prev[PP_MAX_IF_DEPTH_M];
    int sp = 0;
    int overflow_depth = 0;
    uint is_po = 0u;
    for (uint i = ds; i < de; i++) {
        uint k = dirs[i].kind;
        bool top_level = (sp == 0 && overflow_depth == 0);
        if (k == DIR_PRAGMA_ONCE && top_level) is_po = 1u;
        if (k == DIR_IF || k == DIR_IF_0 || k == DIR_IF_1 || k == DIR_IFDEF || k == DIR_IFNDEF) {
            if (sp < (int)PP_MAX_IF_DEPTH_M) {
                stk_open[sp] = i;
                stk_prev[sp] = i;
                sp++;
            } else {
                overflow_depth++;
            }
        } else if (k == DIR_ELIF || k == DIR_ELIF_0 || k == DIR_ELIF_1 || k == DIR_ELSE) {
            if (overflow_depth == 0 && sp > 0) {
                uint prev = stk_prev[sp - 1];
                dirs[prev].jump_false = i;
                stk_prev[sp - 1] = i;
            }
        } else if (k == DIR_ENDIF) {
            if (overflow_depth > 0) {
                overflow_depth--;
            } else if (sp > 0) {
                sp--;
                uint prev = stk_prev[sp];
                dirs[prev].jump_false = i;
                uint cur = stk_open[sp];
                while (cur < i) {
                    dirs[cur].jump_end = i;
                    uint nx = dirs[cur].jump_false;
                    if (nx <= cur || nx >= i) break;
                    cur = nx;
                }
            }
        }
    }

    uint file_start = files[fid].data_off;
    uint file_end = file_start + files[fid].data_len;
    uint cnt = de - ds;
    uint guard_dir = PP_U32_MAX;
    ulong guard_hash = 0UL;
    if (!is_po && cnt >= 2u &&
        dirs[ds].kind == DIR_IFNDEF &&
        dirs[ds].arg_hash != 0UL &&
        dirs[ds].jump_end == de - 1u &&
        dirs[ds].jump_false == de - 1u &&
        dirs[de - 1u].kind == DIR_ENDIF &&
        dirs[ds + 1u].kind == DIR_DEFINE &&
        dirs[ds + 1u].arg_hash == dirs[ds].arg_hash &&
        ws_comments_only(data, dirs[ds].end_off, dirs[ds + 1u].off) &&
        ws_comments_only(data, file_start, dirs[ds].off) &&
        ws_comments_only(data, dirs[de - 1u].end_off, file_end)) {
        bool has_undef = false;
        for (uint j = ds; j < de; j++) {
            if (dirs[j].kind == DIR_UNDEF && dirs[j].arg_hash == dirs[ds].arg_hash) {
                has_undef = true;
                break;
            }
        }
        if (!has_undef) {
            guard_dir = ds;
            guard_hash = dirs[ds].arg_hash;
        }
    }
    file_idx[fid].is_pragma_once = (uchar)is_po;
    file_idx[fid].guard_dir_idx = guard_dir;
    file_idx[fid].guard_hash = guard_hash;
}
