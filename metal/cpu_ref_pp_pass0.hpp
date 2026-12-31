#pragma once

#include "pp_types_metal.h"

#include <cstring>
#include <string>
#include <vector>

// ============================================================
// Independent single-threaded CPU reference oracle for Pass 0
// ============================================================
struct CpuRefPpPass0 {
    std::vector<VfsDirEntry> dirs;
    std::vector<VfsFileIndex> file_idx;
    std::vector<VfsMacroDef> vmd_defs;
    std::vector<VfsMacroParam> vmd_params;
    std::string vmd_text;
    std::vector<uint32_t> global_bloom;
    std::vector<uint32_t> undef_bloom;
    std::vector<uint32_t> predef_defs;

    uint32_t num_dirs = 0;
    uint32_t num_vmd_defs = 0;
    uint32_t num_vmd_params = 0;
    uint32_t vmd_text_len = 0;
    uint32_t num_predef_defs = 0;
    uint32_t predef_def_start = 0;
};

namespace cpu_pp0_detail {

inline uint64_t fnv1a(const char* s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

inline bool ident_start(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$';
}
inline bool ident_cont(unsigned char c) {
    return ident_start(c) || (c >= '0' && c <= '9');
}
inline bool is_digit_c(unsigned char c) { return c >= '0' && c <= '9'; }
inline bool is_xdigit_c(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
inline bool is_space_c(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}
inline bool is_ident_start_ch(unsigned char c) { return ident_start(c); }

inline void bloom_set(std::vector<uint32_t>& bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    bloom[b1 >> 5] |= (1u << (b1 & 31));
    bloom[b2 >> 5] |= (1u << (b2 & 31));
}

inline bool is_directive_line_start(const char* data, size_t pos) {
    size_t ls = pos;
    while (ls > 0) {
        unsigned char prev = (unsigned char)data[ls - 1];
        if (prev == '\n' || prev == '\0') break;
        if (prev == ' ' || prev == '\t') { ls--; continue; }
        if (prev == '/' && ls >= 2 && data[ls - 2] == '*') {
            if (ls < 4) return false;
            long long cand = -1;
            for (long long k = (long long)ls - 4; k >= 0; k--) {
                unsigned char a = (unsigned char)data[(size_t)k];
                unsigned char b = (unsigned char)data[(size_t)k + 1];
                if (a == '/' && b == '*') { cand = k; continue; }
                if (a == '*' && b == '/') break;
            }
            if (cand < 0) return false;
            ls = (size_t)cand;
            continue;
        }
        return false;
    }
    if (ls >= 2 && data[ls - 1] == '\n' && data[ls - 2] == '\\') return false;
    if (ls >= 3 && data[ls - 1] == '\n' && data[ls - 2] == '\r' && data[ls - 3] == '\\') return false;
    return true;
}

inline size_t scan_directive_end(const char* data, size_t n, size_t pos) {
    size_t end_p = pos + 1;
    bool in_bcom = false, in_str = false, in_chr = false;
    while (end_p < n && data[end_p] != '\0') {
        unsigned char ch = (unsigned char)data[end_p];
        if (in_bcom) {
            if (ch == '*' && end_p + 1 < n && data[end_p + 1] == '/') {
                in_bcom = false; end_p += 2; continue;
            }
            end_p++; continue;
        }
        if (ch == '\\') {
            if (end_p + 1 < n && data[end_p + 1] == '\n') { end_p += 2; continue; }
            if (end_p + 2 < n && data[end_p + 1] == '\r' && data[end_p + 2] == '\n') { end_p += 3; continue; }
        }
        if (ch == '\n') { end_p++; break; }
        if (!in_str && !in_chr) {
            if (ch == '/' && end_p + 1 < n && data[end_p + 1] == '*') { in_bcom = true; end_p += 2; continue; }
            if (ch == '/' && end_p + 1 < n && data[end_p + 1] == '/') {
                end_p += 2;
                while (end_p < n && data[end_p] != '\n' && data[end_p] != '\0') {
                    if (data[end_p] == '\\') {
                        if (end_p + 1 < n && data[end_p + 1] == '\n') { end_p += 2; continue; }
                        if (end_p + 2 < n && data[end_p + 1] == '\r' && data[end_p + 2] == '\n') { end_p += 3; continue; }
                    }
                    end_p++;
                }
                if (end_p < n && data[end_p] == '\n') end_p++;
                break;
            }
            if (ch == '"') in_str = true;
            else if (ch == '\'') in_chr = true;
        } else if (in_str) {
            if (ch == '\\' && end_p + 1 < n) {
                if (end_p + 2 < n && data[end_p + 1] == '\r' && data[end_p + 2] == '\n') { end_p += 3; continue; }
                end_p += 2; continue;
            }
            if (ch == '"') in_str = false;
        } else {
            if (ch == '\\' && end_p + 1 < n) {
                if (end_p + 2 < n && data[end_p + 1] == '\r' && data[end_p + 2] == '\n') { end_p += 3; continue; }
                end_p += 2; continue;
            }
            if (ch == '\'') in_chr = false;
        }
        end_p++;
    }
    return end_p;
}

inline std::string strip_clean(const char* src, size_t slen, bool collapse_ws) {
    std::string dst;
    dst.reserve(slen + 1);
    size_t i = 0;
    bool prev_ws = false;
    while (i < slen) {
        unsigned char sc = (unsigned char)src[i];
        if (sc == '\\' && i + 1 < slen && src[i + 1] == '\n') { i += 2; continue; }
        if (sc == '\\' && i + 2 < slen && src[i + 1] == '\r' && src[i + 2] == '\n') { i += 3; continue; }
        if (sc == '/' && i + 1 < slen && src[i + 1] == '/') break;
        if (sc == '/' && i + 1 < slen && src[i + 1] == '*') {
            i += 2;
            if (!collapse_ws || !prev_ws) { dst.push_back(' '); prev_ws = true; }
            while (i + 1 < slen && !(src[i] == '*' && src[i + 1] == '/')) i++;
            if (i + 1 < slen) i += 2;
            continue;
        }
        if (sc == '"' || sc == '\'') {
            prev_ws = false;
            char q = (char)sc;
            dst.push_back(src[i++]);
            while (i < slen && src[i] != q) {
                if (src[i] == '\\' && i + 1 < slen) {
                    dst.push_back(src[i++]);
                    dst.push_back(src[i++]);
                } else {
                    dst.push_back(src[i++]);
                }
            }
            if (i < slen) dst.push_back(src[i++]);
            continue;
        }
        unsigned char ch = (unsigned char)src[i++];
        if (collapse_ws && (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n')) {
            if (!prev_ws) { dst.push_back(' '); prev_ws = true; }
            continue;
        }
        prev_ws = false;
        dst.push_back((char)ch);
    }
    while (!dst.empty() && (dst.back() == ' ' || dst.back() == '\t' ||
                            dst.back() == '\n' || dst.back() == '\r')) {
        dst.pop_back();
    }
    return dst;
}

inline std::string strip_define_clean_cpu(const char* src, size_t slen) {
    std::string dst;
    dst.reserve(slen + 1);
    size_t i = 0;
    bool prev_ws = false;
    while (i < slen) {
        unsigned char sc = (unsigned char)src[i];
        if (sc == '\\' && i + 1 < slen && src[i + 1] == '\n') { i += 2; continue; }
        if (sc == '\\' && i + 2 < slen && src[i + 1] == '\r' && src[i + 2] == '\n') { i += 3; continue; }
        if (sc == '/' && i + 1 < slen && src[i + 1] == '/') break;
        if (sc == '/' && i + 1 < slen && src[i + 1] == '*') {
            i += 2;
            if (!prev_ws) { dst.push_back(' '); prev_ws = true; }
            while (i + 1 < slen && !(src[i] == '*' && src[i + 1] == '/')) i++;
            if (i + 1 < slen) i += 2;
            continue;
        }
        if (sc == '"' || sc == '\'') {
            prev_ws = false;
            char q = (char)sc;
            dst.push_back(src[i++]);
            while (i < slen && src[i] != q) {
                if (src[i] == '\\' && i + 1 < slen && src[i + 1] == '\n') { i += 2; continue; }
                if (src[i] == '\\' && i + 2 < slen && src[i + 1] == '\r' && src[i + 2] == '\n') { i += 3; continue; }
                if (src[i] == '\\' && i + 1 < slen) {
                    dst.push_back(src[i++]);
                    dst.push_back(src[i++]);
                } else {
                    dst.push_back(src[i++]);
                }
            }
            if (i < slen) dst.push_back(src[i++]);
            continue;
        }
        unsigned char ch = (unsigned char)src[i++];
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            if (!prev_ws) { dst.push_back(' '); prev_ws = true; }
            continue;
        }
        prev_ws = false;
        dst.push_back((char)ch);
    }
    while (!dst.empty() && (dst.back() == ' ' || dst.back() == '\t' ||
                            dst.back() == '\n' || dst.back() == '\r')) {
        dst.pop_back();
    }
    return dst;
}

inline bool parse_simple_int_lit(const unsigned char* s, size_t n, long& out_val, bool& out_is_u) {
    size_t p = 0, e = n;
    while (p < e && is_space_c(s[p])) p++;
    while (e > p && is_space_c(s[e - 1])) e--;
    while (p + 1 < e && s[p] == '(' && s[e - 1] == ')') {
        p++; e--;
        while (p < e && is_space_c(s[p])) p++;
        while (e > p && is_space_c(s[e - 1])) e--;
    }
    unsigned char uop = 0;
    if (p < e && (s[p] == '+' || s[p] == '-' || s[p] == '~')) {
        uop = s[p++];
        while (p < e && is_space_c(s[p])) p++;
    }
    if (p >= e || !is_digit_c(s[p])) return false;
    uint64_t v = 0;
    if (s[p] == '0' && p + 1 < e && (s[p + 1] == 'x' || s[p + 1] == 'X')) {
        p += 2;
        size_t digits = 0;
        while (p < e && is_xdigit_c(s[p])) {
            unsigned char c = s[p++];
            uint64_t d = (c >= '0' && c <= '9') ? (uint64_t)(c - '0') :
                         (c >= 'a' && c <= 'f') ? (uint64_t)(c - 'a' + 10) : (uint64_t)(c - 'A' + 10);
            if (v > (UINT64_MAX >> 4)) return false;
            v = (v << 4) | d;
            digits++;
        }
        if (digits == 0) return false;
    } else if (s[p] == '0' && p + 1 < e && (s[p + 1] == 'b' || s[p + 1] == 'B')) {
        p += 2;
        size_t digits = 0;
        while (p < e && (s[p] == '0' || s[p] == '1')) {
            if (v > (UINT64_MAX >> 1)) return false;
            v = (v << 1) | (uint64_t)(s[p++] - '0');
            digits++;
        }
        if (digits == 0) return false;
    } else if (s[p] == '0') {
        p++;
        while (p < e && s[p] >= '0' && s[p] <= '7') {
            if (v > (UINT64_MAX >> 3)) return false;
            v = (v << 3) | (uint64_t)(s[p++] - '0');
        }
    } else {
        while (p < e && is_digit_c(s[p])) {
            uint64_t d = (uint64_t)(s[p++] - '0');
            if (v > 1844674407370955161ULL ||
                (v == 1844674407370955161ULL && d > 5ULL)) return false;
            v = v * 10ULL + d;
        }
    }
    size_t sl = e - p;
    if (sl > 3) return false;
    bool has_u = false;
    if (sl == 1) {
        unsigned char a = s[p];
        if (a == 'u' || a == 'U') has_u = true;
        else if (a != 'l' && a != 'L') return false;
    } else if (sl == 2) {
        unsigned char a = s[p], b = s[p + 1];
        if ((a == 'u' || a == 'U') && (b == 'l' || b == 'L')) has_u = true;
        else if ((a == 'l' || a == 'L') && (b == 'u' || b == 'U')) has_u = true;
        else if (!(a == 'l' && b == 'l') && !(a == 'L' && b == 'L')) return false;
    } else if (sl == 3) {
        unsigned char a = s[p], b = s[p + 1], c = s[p + 2];
        if ((a == 'u' || a == 'U') && b == 'l' && c == 'l') has_u = true;
        else if ((a == 'u' || a == 'U') && b == 'L' && c == 'L') has_u = true;
        else if (a == 'l' && b == 'l' && (c == 'u' || c == 'U')) has_u = true;
        else if (a == 'L' && b == 'L' && (c == 'u' || c == 'U')) has_u = true;
        else return false;
    }
    bool is_u = has_u;
    if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
    uint64_t uv = (uop == '-') ? (0ULL - v) : (uop == '~') ? (~v) : v;
    out_val = (long)(int64_t)uv;
    out_is_u = is_u;
    return true;
}

struct ParsedDefCpu {
    bool valid = false;
    uint64_t name_hash = 0;
    uint32_t name_off = 0;
    uint32_t name_len = 0;
    uint32_t body_off = 0;
    uint32_t body_len = 0;
    uint32_t text_bytes = 0;
    uint32_t param_count = 0;
    int16_t num_params = -1;
    uint8_t is_variadic = 0;
    uint8_t has_named_va = 0;
    uint8_t flags = 0;
    int64_t simple_int_val = 0;
};

inline uint32_t parse_define_cpu(const std::string& clean, bool emit,
                                 CpuRefPpPass0& out, ParsedDefCpu& pd)
{
    pd = ParsedDefCpu{};
    size_t p = 0;
    while (p < clean.size() && clean[p] == ' ') p++;
    if (p >= clean.size() || !ident_start((unsigned char)clean[p])) return 0;
    size_t name_s = p;
    while (p < clean.size() && ident_cont((unsigned char)clean[p])) p++;
    uint32_t name_len = (uint32_t)(p - name_s);
    uint64_t nh = fnv1a(clean.data() + name_s, name_len);
    uint32_t base_off = (uint32_t)out.vmd_text.size();
    if (emit) {
        out.vmd_text.append(clean.data() + name_s, name_len);
        out.vmd_text.push_back('\0');
    }
    uint32_t tpos = name_len + 1u;
    pd.valid = true;
    pd.name_hash = nh;
    pd.name_off = base_off;
    pd.name_len = name_len;

    int16_t num_params = -1;
    uint8_t is_var = 0, has_nva = 0;
    uint32_t pcnt = 0;
    if (p < clean.size() && clean[p] == '(') {
        num_params = 0;
        p++;
        while (p < clean.size()) {
            while (p < clean.size() && clean[p] == ' ') p++;
            if (p < clean.size() && clean[p] == ')') { p++; break; }
            if (p + 2 < clean.size() && clean[p] == '.' && clean[p + 1] == '.' && clean[p + 2] == '.') {
                is_var = 1; p += 3;
                while (p < clean.size() && clean[p] == ' ') p++;
                if (p < clean.size() && clean[p] == ')') p++;
                break;
            }
            if (p < clean.size() && ident_start((unsigned char)clean[p])) {
                size_t ps = p;
                while (p < clean.size() && ident_cont((unsigned char)clean[p])) p++;
                uint32_t pl = (uint32_t)(p - ps);
                while (p < clean.size() && clean[p] == ' ') p++;
                if (p + 2 < clean.size() && clean[p] == '.' && clean[p + 1] == '.' && clean[p + 2] == '.') {
                    is_var = 1; has_nva = 1;
                    if (pcnt < PP_MAX_PARAMS_M) {
                        uint64_t ph = fnv1a(clean.data() + ps, pl);
                        if (emit) {
                            VfsMacroParam pr{};
                            pr.hash = ph;
                            pr.off = base_off + tpos;
                            pr.len = pl;
                            out.vmd_text.append(clean.data() + ps, pl);
                            out.vmd_text.push_back('\0');
                            out.vmd_params.push_back(pr);
                        }
                        tpos += pl + 1u;
                        pcnt++;
                    }
                    p += 3;
                    while (p < clean.size() && clean[p] == ' ') p++;
                    if (p < clean.size() && clean[p] == ')') p++;
                    break;
                }
                if (pcnt < PP_MAX_PARAMS_M) {
                    uint64_t ph = fnv1a(clean.data() + ps, pl);
                    if (emit) {
                        VfsMacroParam pr{};
                        pr.hash = ph;
                        pr.off = base_off + tpos;
                        pr.len = pl;
                        out.vmd_text.append(clean.data() + ps, pl);
                        out.vmd_text.push_back('\0');
                        out.vmd_params.push_back(pr);
                    }
                    tpos += pl + 1u;
                    pcnt++;
                    num_params++;
                }
            }
            while (p < clean.size() && clean[p] == ' ') p++;
            if (p < clean.size() && clean[p] == ',') { p++; continue; }
            if (p < clean.size() && clean[p] == ')') { p++; break; }
            break;
        }
    }

    while (p < clean.size() && clean[p] == ' ') p++;
    size_t body_s = p;
    uint32_t body_len = (uint32_t)(clean.size() - p);

    bool has_hash = false, has_ident = false;
    bool in_str = false, in_chr = false;
    unsigned char tmp[128];
    bool tmp_ok = (body_len < 128u);
    for (uint32_t i = 0; i < body_len; i++) {
        unsigned char c = (unsigned char)clean[body_s + i];
        if (tmp_ok) tmp[i] = c;
        if (in_str) {
            if (c == '\\' && i + 1 < body_len) {
                i++;
                if (tmp_ok) tmp[i] = (unsigned char)clean[body_s + i];
                continue;
            }
            if (c == '"') in_str = false;
            continue;
        }
        if (in_chr) {
            if (c == '\\' && i + 1 < body_len) {
                i++;
                if (tmp_ok) tmp[i] = (unsigned char)clean[body_s + i];
                continue;
            }
            if (c == '\'') in_chr = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == '\'') { in_chr = true; continue; }
        if (c == '#') has_hash = true;
        else if (ident_start(c)) has_ident = true;
    }
    if (tmp_ok) tmp[body_len] = 0;

    uint8_t fl = 0;
    long sval = 0;
    if (body_len == 0) fl |= VMD_EMPTY;
    if (has_hash) fl |= VMD_HAS_HASH;
    if (num_params < 0 && body_len < 128u) {
        long v = 0; bool is_u = false;
        if (parse_simple_int_lit(tmp, body_len, v, is_u)) {
            fl |= VMD_SIMPLE_INT;
            sval = v;
            if (is_u) fl |= VMD_INT_UNSIGNED;
        }
    }
    if (num_params < 0 && body_len > 0 && !has_hash && !has_ident) {
        fl |= VMD_SIMPLE_LIT;
    }

    pd.body_len = body_len;
    pd.body_off = body_len ? (base_off + tpos) : 0u;
    if (emit && body_len > 0) {
        out.vmd_text.append(clean.data() + body_s, body_len);
        out.vmd_text.push_back('\0');
    }
    if (body_len > 0) tpos += body_len + 1u;
    pd.text_bytes = tpos;
    pd.param_count = pcnt;
    pd.num_params = num_params;
    pd.is_variadic = is_var;
    pd.has_named_va = has_nva;
    pd.flags = fl;
    pd.simple_int_val = (fl & VMD_SIMPLE_INT) ? (int64_t)sval : 0;
    return base_off;
}

inline int fold_const01(const std::string& cl) {
    if (cl.empty()) return -1;
    size_t lo = 0, hi = cl.size();
    while (lo < hi && (cl[lo] == ' ' || cl[lo] == '\t')) lo++;
    while (hi > lo && (cl[hi - 1] == ' ' || cl[hi - 1] == '\t')) hi--;
    while (hi > lo + 1 && cl[lo] == '(' && cl[hi - 1] == ')') {
        lo++; hi--;
        while (lo < hi && (cl[lo] == ' ' || cl[lo] == '\t')) lo++;
        while (hi > lo && (cl[hi - 1] == ' ' || cl[hi - 1] == '\t')) hi--;
    }
    if (hi - lo == 1 && (cl[lo] == '0' || cl[lo] == '1')) return cl[lo] - '0';
    return -1;
}

inline uint32_t norm_join_path_cpu(const char* dir, uint32_t dir_len,
                                   const char* rel, uint32_t rel_len,
                                   std::string& out)
{
    const size_t TMP_CAP = 1024u;
    const int MAX_SEG = 64;
    std::string tmp;
    tmp.reserve(dir_len + rel_len + 2);
    if (rel_len > 0 && rel[0] == '/') {
        if (rel_len >= TMP_CAP) return 0;
        tmp.assign(rel, rel_len);
    } else {
        if (dir_len >= TMP_CAP) return 0;
        tmp.assign(dir, dir_len);
        if (!tmp.empty() && tmp.back() != '/') {
            if (tmp.size() + 1u >= TMP_CAP) return 0;
            tmp.push_back('/');
        }
        if (tmp.size() + rel_len >= TMP_CAP) return 0;
        tmp.append(rel, rel_len);
    }
    struct Seg { uint16_t s, l; };
    Seg segs[MAX_SEG];
    int nseg = 0;
    bool abs = (!tmp.empty() && tmp[0] == '/');
    size_t i = 0, tlen = tmp.size();
    while (i < tlen) {
        while (i < tlen && tmp[i] == '/') i++;
        size_t j = i;
        while (j < tlen && tmp[j] != '/') j++;
        size_t sl = j - i;
        if (sl > 0) {
            if (sl == 1 && tmp[i] == '.') {
            } else if (sl == 2 && tmp[i] == '.' && tmp[i + 1] == '.') {
                if (nseg > 0) nseg--;
            } else {
                if (nseg >= MAX_SEG || sl > 0xFFFFu) return 0;
                segs[nseg].s = (uint16_t)i;
                segs[nseg].l = (uint16_t)sl;
                nseg++;
            }
        }
        i = j;
    }
    out.clear();
    if (abs) out.push_back('/');
    for (int k = 0; k < nseg; k++) {
        if (k > 0) out.push_back('/');
        out.append(tmp.data() + segs[k].s, segs[k].l);
    }
    return (uint32_t)out.size();
}

inline int32_t lookup_path_cpu(const MetalVfs& vfs, const std::string& path) {
    uint64_t h = fnv1a(path.data(), path.size());
    uint32_t mask = vfs.hash_cap - 1u;
    uint32_t slot = (uint32_t)h & mask;
    for (uint32_t probe = 0; probe < vfs.hash_cap; probe++) {
        VfsLookupSlot s = vfs.d_hash[slot];
        if (s.file_id < 0) return -1;
        if (s.key_hash == h && s.key_len == path.size() &&
            memcmp(vfs.d_paths + s.key_off, path.data(), path.size()) == 0) {
            return s.file_id;
        }
        slot = (slot + 1u) & mask;
    }
    return -1;
}

inline int32_t resolve_include_cpu(const MetalVfs& vfs, int32_t cur_fid,
                                   const std::string& rel, bool is_quoted, bool is_next)
{
    std::string cand;
    int32_t cur_inc_dir = (cur_fid >= 0) ? vfs.d_files[cur_fid].include_dir_id : -1;
    if (is_quoted && !is_next && cur_fid >= 0) {
        const VfsFileEntry& cf = vfs.d_files[cur_fid];
        uint32_t clen = norm_join_path_cpu(vfs.d_paths + cf.dir_off, cf.dir_len,
                                           rel.data(), (uint32_t)rel.size(), cand);
        if (clen > 0) {
            int32_t id = lookup_path_cpu(vfs, cand);
            if (id >= 0) return id;
        }
    }
    int start_dir = is_next ? (cur_inc_dir + 1) : 0;
    if (start_dir < 0) start_dir = 0;
    for (int d = start_dir; d < (int)vfs.num_inc_dirs; d++) {
        const char* idir = vfs.d_paths + vfs.d_inc_off[d];
        uint32_t ilen = vfs.d_inc_len[d];
        uint32_t clen = norm_join_path_cpu(idir, ilen, rel.data(), (uint32_t)rel.size(), cand);
        if (clen == 0) continue;
        int32_t id = lookup_path_cpu(vfs, cand);
        if (id >= 0) {
            if (is_next && id == cur_fid) continue;
            return id;
        }
    }
    return -1;
}

inline bool ws_comments_only(const char* data, size_t start, size_t end) {
    size_t p = start;
    while (p < end) {
        unsigned char c = (unsigned char)data[p];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') { p++; continue; }
        if (c == '/' && p + 1 < end && data[p + 1] == '/') {
            p += 2;
            while (p < end && data[p] != '\n') p++;
            continue;
        }
        if (c == '/' && p + 1 < end && data[p + 1] == '*') {
            p += 2;
            while (p + 1 < end && !(data[p] == '*' && data[p + 1] == '/')) p++;
            if (p + 1 < end) p += 2; else p = end;
            continue;
        }
        return false;
    }
    return true;
}

} // namespace cpu_pp0_detail

inline CpuRefPpPass0 cpu_ref_pp_pass0(const MetalVfs& vfs) {
    using namespace cpu_pp0_detail;
    CpuRefPpPass0 out;
    out.global_bloom.assign(PP_GBLOOM_WORDS_M, 0u);
    out.undef_bloom.assign(PP_UBLOOM_WORDS_M, 0u);

    const char* data = vfs.d_data;
    size_t data_size = vfs.data_size;

    // 1. Scan directives per file.
    out.file_idx.resize(vfs.num_files);
    for (uint32_t fid = 0; fid < vfs.num_files; fid++) {
        const VfsFileEntry& fe = vfs.d_files[fid];
        uint32_t ds = (uint32_t)out.dirs.size();
        uint8_t st = S_BOL;
        uint32_t nl = 0;
        for (size_t pos = fe.data_off; pos < (size_t)fe.data_off + fe.data_len; pos++) {
            unsigned char c = (unsigned char)data[pos];
            if (c == '#' && (st == S_CODE || st == S_BOL) && is_directive_line_start(data, pos)) {
                size_t end_p = scan_directive_end(data, data_size, pos);
                VfsDirEntry d{};
                d.file_id = fid;
                d.line_no = nl + 1u;
                d.off = (uint32_t)pos;
                d.end_off = (uint32_t)end_p;
                d.arg_off = 0u;
                d.arg_len = 0u;
                d.kind = DIR_OTHER;
                d.flags = 0u;
                d.resolved_fid = -1;
                d.def_id = UINT32_MAX;
                d.jump_false = UINT32_MAX;
                d.jump_end = UINT32_MAX;
                d.arg_hash = 0ULL;
                out.dirs.push_back(d);
            }
            st = host_dfa_apply(host_dfa_char_trans(c), st);
            if (c == '\n') nl++;
        }
        VfsFileIndex fi{};
        fi.dir_start = ds;
        fi.dir_count = (uint32_t)out.dirs.size() - ds;
        fi.guard_dir_idx = UINT32_MAX;
        fi.is_pragma_once = 0;
        fi.guard_hash = 0;
        out.file_idx[fid] = fi;
    }

    // 2. Decode all directives + build macro pool.
    auto kw_eq = [](const char* p, uint32_t l, const char* kw, uint32_t kl) -> bool {
        return l == kl && memcmp(p, kw, kl) == 0;
    };
    for (uint32_t did = 0; did < (uint32_t)out.dirs.size(); did++) {
        VfsDirEntry& d = out.dirs[did];
        uint32_t fid = d.file_id;
        uint32_t file_end = (fid < vfs.num_files) ? (vfs.d_files[fid].data_off + vfs.d_files[fid].data_len) : vfs.data_size;
        uint32_t g_end = (d.end_off > file_end) ? file_end : d.end_off;
        uint32_t dp = d.off + 1u;
        while (dp < g_end && (data[dp] == ' ' || data[dp] == '\t')) dp++;
        uint32_t kw_s = dp;
        while (dp < g_end && ident_cont((unsigned char)data[dp])) dp++;
        uint32_t kw_l = dp - kw_s;
        uint32_t rest_s = dp;
        uint32_t rest_e = g_end;
        if (rest_e > rest_s && data[rest_e - 1] == '\n') rest_e--;
        if (rest_e > rest_s && data[rest_e - 1] == '\r') rest_e--;
        uint32_t rlen = (rest_e > rest_s) ? (rest_e - rest_s) : 0u;
        const char* kw = data + kw_s;

        if (kw_eq(kw, kw_l, "define", 6)) {
            d.kind = DIR_DEFINE;
            std::string clean = strip_define_clean_cpu(data + rest_s, rlen);
            uint32_t param_start = (uint32_t)out.vmd_params.size();
            ParsedDefCpu pd;
            parse_define_cpu(clean, true, out, pd);
            if (pd.valid) {
                VfsMacroDef def{};
                def.name_hash = pd.name_hash;
                def.simple_int_val = pd.simple_int_val;
                def.name_off = pd.name_off;
                def.name_len = pd.name_len;
                def.body_off = pd.body_off;
                def.body_len = pd.body_len;
                def.param_start = param_start;
                def.num_params = pd.num_params;
                def.is_variadic = pd.is_variadic;
                def.has_named_va = pd.has_named_va;
                def.flags = pd.flags;
                uint32_t def_id = (uint32_t)out.vmd_defs.size();
                out.vmd_defs.push_back(def);
                d.def_id = def_id;
                d.arg_hash = pd.name_hash;
                bloom_set(out.global_bloom, PP_GBLOOM_MASK_M, pd.name_hash);
            }
        } else if (kw_eq(kw, kw_l, "undef", 5)) {
            d.kind = DIR_UNDEF;
            uint32_t k = rest_s;
            while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
            uint32_t ns = k;
            while (k < rest_e && ident_cont((unsigned char)data[k])) k++;
            if (k > ns) {
                d.arg_off = ns; d.arg_len = k - ns;
                d.arg_hash = fnv1a(data + ns, k - ns);
                bloom_set(out.undef_bloom, PP_UBLOOM_MASK_M, d.arg_hash);
            }
        } else if (kw_eq(kw, kw_l, "ifdef", 5) || kw_eq(kw, kw_l, "ifndef", 6)) {
            d.kind = kw_eq(kw, kw_l, "ifdef", 5) ? DIR_IFDEF : DIR_IFNDEF;
            uint32_t k = rest_s;
            while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
            uint32_t ns = k;
            while (k < rest_e && ident_cont((unsigned char)data[k])) k++;
            if (k > ns) {
                d.arg_off = ns; d.arg_len = k - ns;
                d.arg_hash = fnv1a(data + ns, k - ns);
            }
        } else if (kw_eq(kw, kw_l, "if", 2)) {
            d.kind = DIR_IF;
            std::string cl = (rlen < 500u) ? strip_clean(data + rest_s, rlen, false) : std::string();
            bool folded = false;
            int c01 = fold_const01(cl);
            if (c01 == 0) { d.kind = DIR_IF_0; folded = true; }
            else if (c01 == 1) { d.kind = DIR_IF_1; folded = true; }
            if (!folded && !cl.empty()) {
                size_t p = 0;
                while (p < cl.size() && (cl[p] == ' ' || cl[p] == '\t')) p++;
                bool neg = false;
                if (p < cl.size() && cl[p] == '!') {
                    neg = true; p++;
                    while (p < cl.size() && (cl[p] == ' ' || cl[p] == '\t')) p++;
                }
                if (p + 7 <= cl.size() && cl.compare(p, 7, "defined") == 0 &&
                    (p + 7 == cl.size() || !ident_cont((unsigned char)cl[p + 7]))) {
                    size_t k = p + 7;
                    while (k < cl.size() && (cl[k] == ' ' || cl[k] == '\t')) k++;
                    bool par = false;
                    if (k < cl.size() && cl[k] == '(') {
                        par = true; k++;
                        while (k < cl.size() && (cl[k] == ' ' || cl[k] == '\t')) k++;
                    }
                    size_t ns = k;
                    while (k < cl.size() && ident_cont((unsigned char)cl[k])) k++;
                    size_t ne = k;
                    if (par) {
                        while (k < cl.size() && (cl[k] == ' ' || cl[k] == '\t')) k++;
                        if (k < cl.size() && cl[k] == ')') k++;
                    }
                    while (k < cl.size() && (cl[k] == ' ' || cl[k] == '\t')) k++;
                    if (k == cl.size() && ne > ns) {
                        uint32_t idlen = (uint32_t)(ne - ns);
                        uint32_t rk = rest_s;
                        bool found = false;
                        while ((size_t)rk + idlen <= rest_e) {
                            bool match = true;
                            for (uint32_t q = 0; q < idlen; q++) {
                                if (data[rk + q] != cl[ns + q]) { match = false; break; }
                            }
                            if (match &&
                                (rk == rest_s || !ident_cont((unsigned char)data[rk - 1])) &&
                                (rk + idlen == rest_e || !ident_cont((unsigned char)data[rk + idlen]))) {
                                d.kind = neg ? DIR_IFNDEF : DIR_IFDEF;
                                d.arg_off = rk; d.arg_len = idlen;
                                d.arg_hash = fnv1a(data + rk, idlen);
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
                d.kind = DIR_IF;
                d.arg_off = rest_s;
                d.arg_len = rlen;
            }
        } else if (kw_eq(kw, kw_l, "elif", 4)) {
            d.kind = DIR_ELIF;
            std::string cl = (rlen < 500u) ? strip_clean(data + rest_s, rlen, false) : std::string();
            int c01 = fold_const01(cl);
            if (c01 == 0) d.kind = DIR_ELIF_0;
            else if (c01 == 1) d.kind = DIR_ELIF_1;
            else {
                d.kind = DIR_ELIF;
                d.arg_off = rest_s;
                d.arg_len = rlen;
            }
        } else if (kw_eq(kw, kw_l, "else", 4)) {
            d.kind = DIR_ELSE;
        } else if (kw_eq(kw, kw_l, "endif", 5)) {
            d.kind = DIR_ENDIF;
        } else if (kw_eq(kw, kw_l, "include", 7) || kw_eq(kw, kw_l, "include_next", 12)) {
            bool is_next = kw_eq(kw, kw_l, "include_next", 12);
            d.kind = is_next ? DIR_INCLUDE_NEXT : DIR_INCLUDE;
            uint32_t p = rest_s;
            while (p < rest_e) {
                unsigned char c = (unsigned char)data[p];
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v') { p++; continue; }
                if (c == '\\' && p + 1 < rest_e && data[p + 1] == '\n') { p += 2; continue; }
                if (c == '\\' && p + 2 < rest_e && data[p + 1] == '\r' && data[p + 2] == '\n') { p += 3; continue; }
                if (c == '/' && p + 1 < rest_e && data[p + 1] == '*') {
                    p += 2;
                    while (p + 1 < rest_e && !(data[p] == '*' && data[p + 1] == '/')) p++;
                    if (p + 1 < rest_e) p += 2; else p = rest_e;
                    continue;
                }
                break;
            }
            if (p < rest_e && (data[p] == '"' || data[p] == '<')) {
                bool quoted = (data[p] == '"');
                char close_ch = quoted ? '"' : '>';
                uint32_t rs = p + 1;
                uint32_t q = rs;
                std::string rel;
                bool closed = false, over = false;
                while (q < rest_e) {
                    unsigned char ch = (unsigned char)data[q];
                    if (ch == '\\' && q + 1 < rest_e && data[q + 1] == '\n') { q += 2; continue; }
                    if (ch == '\\' && q + 2 < rest_e && data[q + 1] == '\r' && data[q + 2] == '\n') { q += 3; continue; }
                    if ((char)ch == close_ch) { closed = true; break; }
                    if (ch == '\n' || ch == 0) break;
                    if (rel.size() >= 1024u) { over = true; break; }
                    rel.push_back((char)ch);
                    q++;
                }
                if (closed && !over) {
                    d.arg_off = rs;
                    d.arg_len = q - rs;
                    if (!rel.empty()) {
                        d.resolved_fid = resolve_include_cpu(vfs, (int32_t)fid, rel, quoted, is_next);
                    } else {
                        d.resolved_fid = -1;
                    }
                } else {
                    d.resolved_fid = -1;
                }
            } else if (p < rest_e) {
                d.resolved_fid = PP_INCLUDE_COMPUTED;
                uint32_t ae = rest_e;
                while (ae > p && (data[ae - 1] == ' ' || data[ae - 1] == '\t' ||
                                  data[ae - 1] == '\r' || data[ae - 1] == '\n')) ae--;
                d.arg_off = p;
                d.arg_len = (ae > p) ? (ae - p) : 0u;
            } else {
                d.resolved_fid = -1;
            }
        } else if (kw_eq(kw, kw_l, "pragma", 6)) {
            std::string cl = (rlen < 250u) ? strip_clean(data + rest_s, rlen, false) : std::string();
            size_t k = 0;
            while (k < cl.size() && (cl[k] == ' ' || cl[k] == '\t')) k++;
            if (cl.compare(k, 4, "once") == 0 &&
                (k + 4 == cl.size() || !ident_cont((unsigned char)cl[k + 4]))) {
                d.kind = DIR_PRAGMA_ONCE;
            } else if (cl.compare(k, 4, "pack") == 0 &&
                       (k + 4 == cl.size() || !ident_cont((unsigned char)cl[k + 4]))) {
                d.kind = DIR_PRAGMA_PACK;
            }
        }
    }

    // Predefs appended after VFS macros.
    out.predef_def_start = (uint32_t)out.vmd_defs.size();
    {
        uint32_t p = 0;
        while (p < vfs.predefs_len) {
            uint32_t ls = p;
            while (p < vfs.predefs_len && vfs.d_predefs[p] != '\n') p++;
            uint32_t le = p;
            if (p < vfs.predefs_len) p++;
            if (le - ls > 8 && memcmp(vfs.d_predefs + ls, "#define ", 8) == 0) {
                std::string clean = strip_define_clean_cpu(vfs.d_predefs + ls + 8, le - ls - 8);
                uint32_t param_start = (uint32_t)out.vmd_params.size();
                ParsedDefCpu pd;
                parse_define_cpu(clean, true, out, pd);
                if (pd.valid) {
                    VfsMacroDef def{};
                    def.name_hash = pd.name_hash;
                    def.simple_int_val = pd.simple_int_val;
                    def.name_off = pd.name_off;
                    def.name_len = pd.name_len;
                    def.body_off = pd.body_off;
                    def.body_len = pd.body_len;
                    def.param_start = param_start;
                    def.num_params = pd.num_params;
                    def.is_variadic = pd.is_variadic;
                    def.has_named_va = pd.has_named_va;
                    def.flags = pd.flags;
                    uint32_t def_id = (uint32_t)out.vmd_defs.size();
                    out.vmd_defs.push_back(def);
                    out.predef_defs.push_back(def_id);
                    bloom_set(out.global_bloom, PP_GBLOOM_MASK_M, pd.name_hash);
                }
            }
        }
        out.num_predef_defs = (uint32_t)out.predef_defs.size();
    }

    // 3. Link #if/#endif jumps and detect guards per file.
    for (uint32_t fid = 0; fid < vfs.num_files; fid++) {
        uint32_t ds = out.file_idx[fid].dir_start;
        uint32_t de = ds + out.file_idx[fid].dir_count;
        uint32_t stk_open[PP_MAX_IF_DEPTH_M];
        uint32_t stk_prev[PP_MAX_IF_DEPTH_M];
        int sp = 0;
        int overflow_depth = 0;
        uint8_t is_po = 0;
        for (uint32_t i = ds; i < de; i++) {
            uint8_t k = out.dirs[i].kind;
            bool top_level = (sp == 0 && overflow_depth == 0);
            if (k == DIR_PRAGMA_ONCE && top_level) is_po = 1;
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
                    uint32_t prev = stk_prev[sp - 1];
                    out.dirs[prev].jump_false = i;
                    stk_prev[sp - 1] = i;
                }
            } else if (k == DIR_ENDIF) {
                if (overflow_depth > 0) {
                    overflow_depth--;
                } else if (sp > 0) {
                    sp--;
                    uint32_t prev = stk_prev[sp];
                    out.dirs[prev].jump_false = i;
                    uint32_t cur = stk_open[sp];
                    while (cur < i) {
                        out.dirs[cur].jump_end = i;
                        uint32_t nx = out.dirs[cur].jump_false;
                        if (nx <= cur || nx >= i) break;
                        cur = nx;
                    }
                }
            }
        }
        uint32_t file_start = vfs.d_files[fid].data_off;
        uint32_t file_end = file_start + vfs.d_files[fid].data_len;
        uint32_t cnt = de - ds;
        uint32_t guard_dir = UINT32_MAX;
        uint64_t guard_hash = 0;
        if (!is_po && cnt >= 2 &&
            out.dirs[ds].kind == DIR_IFNDEF &&
            out.dirs[ds].arg_hash != 0 &&
            out.dirs[ds].jump_end == de - 1 &&
            out.dirs[ds].jump_false == de - 1 &&
            out.dirs[de - 1].kind == DIR_ENDIF &&
            out.dirs[ds + 1].kind == DIR_DEFINE &&
            out.dirs[ds + 1].arg_hash == out.dirs[ds].arg_hash &&
            ws_comments_only(data, out.dirs[ds].end_off, out.dirs[ds + 1].off) &&
            ws_comments_only(data, file_start, out.dirs[ds].off) &&
            ws_comments_only(data, out.dirs[de - 1].end_off, file_end)) {
            bool has_undef = false;
            for (uint32_t j = ds; j < de; j++) {
                if (out.dirs[j].kind == DIR_UNDEF && out.dirs[j].arg_hash == out.dirs[ds].arg_hash) {
                    has_undef = true;
                    break;
                }
            }
            if (!has_undef) {
                guard_dir = ds;
                guard_hash = out.dirs[ds].arg_hash;
            }
        }
        out.file_idx[fid].is_pragma_once = is_po;
        out.file_idx[fid].guard_dir_idx = guard_dir;
        out.file_idx[fid].guard_hash = guard_hash;
    }

    out.num_dirs = (uint32_t)out.dirs.size();
    out.num_vmd_defs = (uint32_t)out.vmd_defs.size();
    out.num_vmd_params = (uint32_t)out.vmd_params.size();
    out.vmd_text_len = (uint32_t)out.vmd_text.size();
    return out;
}

// ============================================================
// Field-by-field verifier: GPU output vs CPU oracle
// ============================================================
inline bool verify_pp_pass0(const MetalPpPass0& gpu, const CpuRefPpPass0& ref,
                            std::string& err)
{
    char buf[256];
    auto fail = [&](const std::string& msg) -> bool {
        if (err.size() < 4096) err += msg + "\n";
        return false;
    };
    if (gpu.num_dirs != ref.num_dirs) {
        snprintf(buf, sizeof(buf), "num_dirs gpu=%u cpu=%u", gpu.num_dirs, ref.num_dirs);
        return fail(buf);
    }
    if (gpu.num_vmd_defs != ref.num_vmd_defs) {
        snprintf(buf, sizeof(buf), "num_vmd_defs gpu=%u cpu=%u", gpu.num_vmd_defs, ref.num_vmd_defs);
        return fail(buf);
    }
    if (gpu.num_vmd_params != ref.num_vmd_params) {
        snprintf(buf, sizeof(buf), "num_vmd_params gpu=%u cpu=%u", gpu.num_vmd_params, ref.num_vmd_params);
        return fail(buf);
    }
    if (gpu.vmd_text_len != ref.vmd_text_len) {
        snprintf(buf, sizeof(buf), "vmd_text_len gpu=%u cpu=%u", gpu.vmd_text_len, ref.vmd_text_len);
        return fail(buf);
    }
    if (gpu.num_predef_defs != ref.num_predef_defs) {
        snprintf(buf, sizeof(buf), "num_predef_defs gpu=%u cpu=%u", gpu.num_predef_defs, ref.num_predef_defs);
        return fail(buf);
    }
    if (gpu.predef_def_start != ref.predef_def_start) {
        snprintf(buf, sizeof(buf), "predef_def_start gpu=%u cpu=%u", gpu.predef_def_start, ref.predef_def_start);
        return fail(buf);
    }

    const VfsDirEntry* gd = gpu.dirs.ptr<VfsDirEntry>();
    for (uint32_t i = 0; i < ref.num_dirs; i++) {
        const VfsDirEntry& a = gd[i];
        const VfsDirEntry& b = ref.dirs[i];
        bool eq = a.file_id == b.file_id && a.line_no == b.line_no && a.off == b.off &&
                  a.end_off == b.end_off && a.arg_off == b.arg_off && a.arg_len == b.arg_len &&
                  a.kind == b.kind && a.flags == b.flags &&
                  a.resolved_fid == b.resolved_fid && a.def_id == b.def_id &&
                  a.jump_false == b.jump_false && a.jump_end == b.jump_end &&
                  a.arg_hash == b.arg_hash;
        if (!eq) {
            snprintf(buf, sizeof(buf),
                     "dir[%u] mismatch: gpu(fid=%u line=%u off=%u end=%u kind=%u arg=%u+%u hash=%llx rfid=%d def=%u jf=%u je=%u flags=%u) "
                     "cpu(fid=%u line=%u off=%u end=%u kind=%u arg=%u+%u hash=%llx rfid=%d def=%u jf=%u je=%u flags=%u)",
                     i, a.file_id, a.line_no, a.off, a.end_off, (unsigned)a.kind, a.arg_off, a.arg_len,
                     (unsigned long long)a.arg_hash, a.resolved_fid, a.def_id, a.jump_false, a.jump_end,
                     (unsigned)a.flags,
                     b.file_id, b.line_no, b.off, b.end_off, (unsigned)b.kind, b.arg_off, b.arg_len,
                     (unsigned long long)b.arg_hash, b.resolved_fid, b.def_id, b.jump_false, b.jump_end,
                     (unsigned)b.flags);
            return fail(buf);
        }
    }

    const VfsFileIndex* gf = gpu.file_idx.ptr<VfsFileIndex>();
    for (uint32_t i = 0; i < ref.file_idx.size(); i++) {
        const VfsFileIndex& a = gf[i];
        const VfsFileIndex& b = ref.file_idx[i];
        if (a.dir_start != b.dir_start || a.dir_count != b.dir_count ||
            a.guard_dir_idx != b.guard_dir_idx || a.is_pragma_once != b.is_pragma_once ||
            a.guard_hash != b.guard_hash) {
            snprintf(buf, sizeof(buf),
                     "file_idx[%u] mismatch: gpu(start=%u cnt=%u po=%u gidx=%u ghash=%llx) "
                     "cpu(start=%u cnt=%u po=%u gidx=%u ghash=%llx)",
                     i, a.dir_start, a.dir_count, (unsigned)a.is_pragma_once, a.guard_dir_idx,
                     (unsigned long long)a.guard_hash,
                     b.dir_start, b.dir_count, (unsigned)b.is_pragma_once, b.guard_dir_idx,
                     (unsigned long long)b.guard_hash);
            return fail(buf);
        }
    }

    const VfsMacroDef* gm = gpu.vmd_defs.ptr<VfsMacroDef>();
    for (uint32_t i = 0; i < ref.num_vmd_defs; i++) {
        const VfsMacroDef& a = gm[i];
        const VfsMacroDef& b = ref.vmd_defs[i];
        bool eq = a.name_hash == b.name_hash && a.simple_int_val == b.simple_int_val &&
                  a.name_off == b.name_off && a.name_len == b.name_len &&
                  a.body_off == b.body_off && a.body_len == b.body_len &&
                  a.param_start == b.param_start && a.num_params == b.num_params &&
                  a.is_variadic == b.is_variadic && a.has_named_va == b.has_named_va &&
                  a.flags == b.flags;
        if (!eq) {
            snprintf(buf, sizeof(buf),
                     "def[%u] mismatch: gpu(hash=%llx val=%lld noff=%u nlen=%u boff=%u blen=%u pstart=%u nparam=%d var=%u nva=%u flags=%u) "
                     "cpu(hash=%llx val=%lld noff=%u nlen=%u boff=%u blen=%u pstart=%u nparam=%d var=%u nva=%u flags=%u)",
                     i, (unsigned long long)a.name_hash, (long long)a.simple_int_val,
                     a.name_off, a.name_len, a.body_off, a.body_len, a.param_start,
                     (int)a.num_params, (unsigned)a.is_variadic, (unsigned)a.has_named_va, (unsigned)a.flags,
                     (unsigned long long)b.name_hash, (long long)b.simple_int_val,
                     b.name_off, b.name_len, b.body_off, b.body_len, b.param_start,
                     (int)b.num_params, (unsigned)b.is_variadic, (unsigned)b.has_named_va, (unsigned)b.flags);
            return fail(buf);
        }
    }

    const VfsMacroParam* gp = gpu.vmd_params.ptr<VfsMacroParam>();
    for (uint32_t i = 0; i < ref.num_vmd_params; i++) {
        const VfsMacroParam& a = gp[i];
        const VfsMacroParam& b = ref.vmd_params[i];
        if (a.hash != b.hash || a.off != b.off || a.len != b.len) {
            snprintf(buf, sizeof(buf),
                     "param[%u] mismatch: gpu(hash=%llx off=%u len=%u) cpu(hash=%llx off=%u len=%u)",
                     i, (unsigned long long)a.hash, a.off, a.len,
                     (unsigned long long)b.hash, b.off, b.len);
            return fail(buf);
        }
    }

    const char* gt = gpu.vmd_text.ptr<char>();
    if (ref.vmd_text_len && memcmp(gt, ref.vmd_text.data(), ref.vmd_text_len) != 0) {
        for (uint32_t i = 0; i < ref.vmd_text_len; i++) {
            if (gt[i] != ref.vmd_text[i]) {
                snprintf(buf, sizeof(buf), "vmd_text mismatch at %u: gpu=%d cpu=%d", i,
                         (int)(unsigned char)gt[i], (int)(unsigned char)ref.vmd_text[i]);
                return fail(buf);
            }
        }
    }

    const uint32_t* gb = gpu.global_bloom.ptr<uint32_t>();
    for (uint32_t i = 0; i < PP_GBLOOM_WORDS_M; i++) {
        if (gb[i] != ref.global_bloom[i]) {
            snprintf(buf, sizeof(buf), "global_bloom[%u] gpu=%08x cpu=%08x", i, gb[i], ref.global_bloom[i]);
            return fail(buf);
        }
    }
    const uint32_t* ub = gpu.undef_bloom.ptr<uint32_t>();
    for (uint32_t i = 0; i < PP_UBLOOM_WORDS_M; i++) {
        if (ub[i] != ref.undef_bloom[i]) {
            snprintf(buf, sizeof(buf), "undef_bloom[%u] gpu=%08x cpu=%08x", i, ub[i], ref.undef_bloom[i]);
            return fail(buf);
        }
    }
    const uint32_t* gpd = gpu.predef_defs.ptr<uint32_t>();
    for (uint32_t i = 0; i < ref.num_predef_defs; i++) {
        if (gpd[i] != ref.predef_defs[i]) {
            snprintf(buf, sizeof(buf), "predef_defs[%u] gpu=%u cpu=%u", i, gpd[i], ref.predef_defs[i]);
            return fail(buf);
        }
    }
    return true;
}
