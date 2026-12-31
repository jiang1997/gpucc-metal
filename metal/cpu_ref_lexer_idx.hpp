#pragma once

#include "common_metal.h"

#include <vector>
#include <algorithm>
#include <utility>

// ============================================================
// CPU Reference Oracle: lexer + classifier + structural indexer
// (single-threaded, mirrors the GPU Phase 1 semantics exactly)
// ============================================================

struct CpuToken {
    uint8_t  kind;
    uint16_t flags;
    uint32_t off;
    uint32_t len;
    uint64_t val;
    int32_t  depth;
    uint32_t match;
};

struct CpuRefResult {
    std::vector<CpuToken> tokens;
    std::vector<TuDesc>   tus;
};

inline bool cpu_is_space(unsigned char c) {
    return c == ' ' || (unsigned)(c - 9u) <= 4u;
}
inline bool cpu_is_id_s(unsigned char c) {
    return ((unsigned)((c | 32u) - 'a') <= 25u) || c == '_' || c == '$';
}
inline bool cpu_is_id_c(unsigned char c) {
    return ((unsigned)((c | 32u) - 'a') <= 25u) || ((unsigned)(c - '0') <= 9u) || c == '_' || c == '$';
}
inline bool cpu_is_digit(unsigned char c) { return (unsigned)(c - '0') <= 9u; }
inline bool cpu_is_xdigit(unsigned char c) {
    return ((unsigned)(c - '0') <= 9u) || ((unsigned)((c | 32u) - 'a') <= 5u);
}

inline int cpu_classify_underscore_kw(uint64_t h, uint32_t len) {
    if (len < 5u || len > 30u) return TK_IDENT;
    switch (h) {
        case 0xD9DAA9CCD28A3322ULL: return (len == 5u)  ? TK_BOOL : TK_IDENT;
        case 0x65ED1C7C3F2ABECFULL: return (len == 8u)  ? TK_GENERIC : TK_IDENT;
        case 0x665F94EA6319E2EDULL: return (len == 11u) ? TK_AUTO_TYPE : TK_IDENT;
        case 0xDF0DB049EB3CF7BEULL: return (len == 8u)  ? TK_COMPLEX : TK_IDENT;
        case 0x594D329ABC5F6292ULL: return (len == 8u)  ? TK_ALIGNOF : TK_IDENT;
        case 0x597D4F9ABC88B79BULL: return (len == 8u)  ? TK_ALIGNAS : TK_IDENT;
        case 0x3CEA097745E3F8E7ULL: return (len == 9u)  ? TK_NORETURN : TK_IDENT;
        case 0xCD47CCF774D8A325ULL: return (len == 8u)  ? TK_FLOAT32 : TK_IDENT;
        case 0xCD36C8F774CA2926ULL: return (len == 8u)  ? TK_FLOAT64 : TK_IDENT;
        case 0xA9A4A57B8C1D9707ULL: return (len == 9u)  ? TK_FLOAT32X : TK_IDENT;
        case 0x7E40DA7B73844ABAULL: return (len == 9u)  ? TK_FLOAT64X : TK_IDENT;
        case 0x35BE516825DF7E8FULL: return (len == 14u) ? TK_STATIC_ASSERT : TK_IDENT;
        case 0xD4CAA3900A493BDEULL: return (len == 13u) ? TK_THREAD : TK_IDENT;
        case 0x85F245B159D8AD47ULL: return (len == 13u) ? TK_ATTRIBUTE : TK_IDENT;
        case 0xA13258963E92A5E9ULL: return (len == 11u) ? TK_ATTRIBUTE : TK_IDENT;
        case 0xEE2158933B69B23AULL: return (len == 13u) ? TK_EXTENSION : TK_IDENT;
        case 0x2E54DE0BE012CB93ULL: return (len == 10u) ? TK_RESTRICT : TK_IDENT;
        case 0x492B76BD25511B81ULL: return (len == 12u) ? TK_RESTRICT : TK_IDENT;
        case 0x82459FB519AE536AULL: return (len == 8u)  ? TK_INLINE : TK_IDENT;
        case 0x47F4BC23571DC0F0ULL: return (len == 10u) ? TK_INLINE : TK_IDENT;
        case 0xCA0A010FBFE28EEEULL: return (len == 7u)  ? TK_CONST : TK_IDENT;
        case 0x2D980170BD318B14ULL: return (len == 9u)  ? TK_CONST : TK_IDENT;
        case 0x596670491D98ED2BULL: return (len == 10u) ? TK_VOLATILE : TK_IDENT;
        case 0xBE836B2632F425D9ULL: return (len == 12u) ? TK_VOLATILE : TK_IDENT;
        case 0x2FFA249AD4D3258FULL: return (len == 8u)  ? TK_SIGNED : TK_IDENT;
        case 0x593B70299BF80FDDULL: return (len == 10u) ? TK_SIGNED : TK_IDENT;
        case 0xB2C7F0F658EB0F26ULL: return (len == 5u)  ? TK_ASM : TK_IDENT;
        case 0xA5321922CB500B0CULL: return (len == 7u)  ? TK_ASM : TK_IDENT;
        case 0xE499D936BD1683CEULL: return (len == 8u)  ? TK_TYPEOF : TK_IDENT;
        case 0x3DCB6C9C466662F4ULL: return (len == 10u) ? TK_TYPEOF : TK_IDENT;
        case 0x97BD425DEB4D8439ULL: return (len == 9u)  ? TK_ALIGNOF : TK_IDENT;
        case 0x13D71E4B749C3117ULL: return (len == 11u) ? TK_ALIGNOF : TK_IDENT;
        case 0x43CFC8B676310BCBULL: return (len == 8u)  ? TK_THREAD : TK_IDENT;
        case 0xF1BEE3EE654D5095ULL: return (len == 8u)  ? TK_INT128 : TK_IDENT;
        case 0x841A379C699922BEULL: return (len == 10u) ? TK_INT128 : TK_IDENT;
        case 0xD5AAA2EA7DDF943BULL: return (len == 17u) ? TK_BUILTIN_VA_LIST : TK_IDENT;
        case 0xEE0115FF7911B981ULL: return (len == 18u) ? TK_BUILTIN_VA_START : TK_IDENT;
        case 0x59C934271F589011ULL: return (len == 16u) ? TK_BUILTIN_VA_ARG : TK_IDENT;
        case 0x7DA7C52734022860ULL: return (len == 16u) ? TK_BUILTIN_VA_END : TK_IDENT;
        case 0x46AD6F6DE7299B3AULL: return (len == 17u) ? TK_BUILTIN_VA_COPY : TK_IDENT;
        case 0x9783492EF58D8F35ULL: return (len == 18u) ? TK_BUILTIN_OFFSETOF : TK_IDENT;
        case 0xD7E3AA29C8C7691EULL: return (len == 16u) ? TK_BUILTIN_EXPECT : TK_IDENT;
        case 0xB7EE479837C34984ULL: return (len == 20u) ? TK_BUILTIN_CONSTANT_P : TK_IDENT;
        case 0x96BC66ABD5053587ULL: return (len == 21u) ? TK_BUILTIN_UNREACHABLE : TK_IDENT;
        case 0xCEF163ACD25B140FULL: return (len == 17u) ? TK_BUILTIN_BSWAP16 : TK_IDENT;
        case 0xCEF7EFACD2606DA1ULL: return (len == 17u) ? TK_BUILTIN_BSWAP32 : TK_IDENT;
        case 0xCF0263ACD2698742ULL: return (len == 17u) ? TK_BUILTIN_BSWAP64 : TK_IDENT;
        case 0xC7DBA1C8502EFA76ULL: return (len == 13u) ? TK_BUILTIN_CLZ : TK_IDENT;
        case 0xC92E01603FD2FA2EULL: return (len == 14u) ? TK_BUILTIN_CLZLL : TK_IDENT;
        case 0xAC26988C737F3E26ULL: return (len == 15u) ? TK_BUILTIN_CLZLL : TK_IDENT;
        case 0xC78AA1C84FEAA34EULL: return (len == 13u) ? TK_BUILTIN_CTZ : TK_IDENT;
        case 0xFB34095FCBB332C6ULL: return (len == 14u) ? TK_BUILTIN_CTZLL : TK_IDENT;
        case 0x8C9E97C7217F16DEULL: return (len == 15u) ? TK_BUILTIN_CTZLL : TK_IDENT;
        case 0xDEBE7069AB286579ULL: return (len == 18u) ? TK_BUILTIN_POPCOUNT : TK_IDENT;
        case 0xA5FE188DD5A3C2AFULL: return (len == 19u) ? TK_BUILTIN_POPCOUNTLL : TK_IDENT;
        case 0xB2867C020543F159ULL: return (len == 20u) ? TK_BUILTIN_POPCOUNTLL : TK_IDENT;
        case 0x94D097C833890B46ULL: return (len == 13u) ? TK_BUILTIN_INF : TK_IDENT;
        case 0x677D092F91DDE760ULL: return (len == 14u) ? TK_BUILTIN_INF : TK_IDENT;
        case 0xA4345A3289778364ULL: return (len == 18u) ? TK_BUILTIN_INF : TK_IDENT;
        case 0x695BD2C81AE155F8ULL: return (len == 13u) ? TK_BUILTIN_NAN : TK_IDENT;
        case 0xE85CC805ACE47B7AULL: return (len == 14u) ? TK_BUILTIN_NAN : TK_IDENT;
        case 0x0C62CBD138F1470CULL: return (len == 21u) ? TK_BUILTIN_CHOOSE_EXPR : TK_IDENT;
        case 0x1DB42E6E1D2E3300ULL: return (len == 28u) ? TK_BUILTIN_TYPES_COMPAT : TK_IDENT;
        case 0x0D6F18D5DC8AEEE8ULL: return (len == 14u) ? TK_BUILTIN_TRAP : TK_IDENT;
        case 0x110623D4A3C7C150ULL: return (len == 18u) ? TK_BUILTIN_PREFETCH : TK_IDENT;
        case 0x4C4624E213D9ED87ULL: return (len == 29u) ? TK_BUILTIN_EXTRACT_RET : TK_IDENT;
        case 0xAEB227C8422A743CULL: return (len == 13u) ? TK_BUILTIN_FFS : TK_IDENT;
        case 0x032DE9486E23A3F0ULL: return (len == 14u) ? TK_BUILTIN_FFSLL : TK_IDENT;
        case 0x8AA70213268F0214ULL: return (len == 15u) ? TK_BUILTIN_FFSLL : TK_IDENT;
        case 0x78E53609D9BEDCE8ULL: return (len == 21u) ? TK_BUILTIN_OBJ_SIZE : TK_IDENT;
        case 0x9843EDCF6C311F82ULL: return (len == 29u) ? TK_BUILTIN_OBJ_SIZE : TK_IDENT;
        case 0x20AA2328055008EEULL: return (len == 24u) ? TK_BUILTIN_RET_ADDR : TK_IDENT;
        case 0x2168DC1F0209F77FULL: return (len == 23u) ? TK_BUILTIN_FRAME_ADDR : TK_IDENT;
        case 0xFA816C06EA7E6BAAULL: return (len == 16u) ? TK_BUILTIN_MEMCPY : TK_IDENT;
        case 0x838BFB0737AD5904ULL: return (len == 16u) ? TK_BUILTIN_MEMSET : TK_IDENT;
        case 0xEE051B49C5E16139ULL: return (len == 17u) ? TK_BUILTIN_MEMMOVE : TK_IDENT;
        case 0xFA8B5706EA869C80ULL: return (len == 16u) ? TK_BUILTIN_MEMCMP : TK_IDENT;
        case 0x4A87A4D355173F9DULL: return (len == 16u) ? TK_BUILTIN_STRLEN : TK_IDENT;
        case 0xA36CC88298CB6835ULL: return (len == 22u) ? TK_BUILTIN_ADD_OVF : TK_IDENT;
        case 0x7C19A2058E475E82ULL: return (len == 22u) ? TK_BUILTIN_SUB_OVF : TK_IDENT;
        case 0xBC7B5E5DFEB5C176ULL: return (len == 22u) ? TK_BUILTIN_MUL_OVF : TK_IDENT;
        case 0xCB1DD26C7AD60F0FULL: return (len == 16u) ? TK_BUILTIN_ALLOCA : TK_IDENT;
        case 0x45DB88DA912FD5D7ULL: return (len == 30u) ? TK_BUILTIN_ALLOCA : TK_IDENT;
        case 0x594B8891F890A73FULL: return (len == 11u) ? TK_INT128 : TK_IDENT;
        case 0x7414BD2D6BAA2A11ULL: return (len == 17u) ? TK_TYPEOF : TK_IDENT;
        default: return TK_IDENT;
    }
}

inline int cpu_classify_keyword_fast(unsigned char c0, uint64_t h, uint32_t len) {
    if (c0 == '_') return cpu_classify_underscore_kw(h, len);
    if (len < 2u || len > 13u || c0 < 'a' || c0 > 'w' ||
        !((0x007E097Fu >> (unsigned)(c0 - 'a')) & 1u)) return TK_IDENT;
    if (!((0x69DB4171A0332261ULL >> (unsigned)(h & 63ULL)) & 1ULL) ||
        !((0x40022272EBC9EF58ULL >> (unsigned)((h >> 13) & 63ULL)) & 1ULL) ||
        !((0x2340E363F2190C3AULL >> (unsigned)((h >> 27) & 63ULL)) & 1ULL)) {
        return TK_IDENT;
    }
    switch (h) {
        case 0x6188E0AFCC81A8C9ULL: return (len == 13u) ? TK_TYPEOF : TK_IDENT;
        case 0x5DC77784260A7236ULL: return (len == 4u)  ? TK_AUTO : TK_IDENT;
        case 0xE7599C190572C560ULL: return (len == 3u)  ? TK_ASM : TK_IDENT;
        case 0x93B7591DEBC7CE38ULL: return (len == 5u)  ? TK_BREAK : TK_IDENT;
        case 0xB55E6190E8792FD1ULL: return (len == 4u)  ? TK_CASE : TK_IDENT;
        case 0xF2A393910B5B3EBDULL: return (len == 4u)  ? TK_CHAR_KW : TK_IDENT;
        case 0x65C9718E19E3DF34ULL: return (len == 5u)  ? TK_CONST : TK_IDENT;
        case 0xD2BFD5ACCD1966A4ULL: return (len == 8u)  ? TK_CONTINUE : TK_IDENT;
        case 0x08915907B53BB494ULL: return (len == 2u)  ? TK_DO : TK_IDENT;
        case 0xA0880A9CE131DEA8ULL: return (len == 6u)  ? TK_DOUBLE : TK_IDENT;
        case 0xEBADA5168620C5FEULL: return (len == 7u)  ? TK_DEFAULT : TK_IDENT;
        case 0x7F2B6C605332DD30ULL: return (len == 4u)  ? TK_ELSE : TK_IDENT;
        case 0x915EA6605DC15D80ULL: return (len == 4u)  ? TK_ENUM : TK_IDENT;
        case 0x05CC53B62EA063F7ULL: return (len == 6u)  ? TK_EXTERN : TK_IDENT;
        case 0xDCB27818FED9DA90ULL: return (len == 3u)  ? TK_FOR : TK_IDENT;
        case 0xA00A62A942B20165ULL: return (len == 5u)  ? TK_FLOAT_KW : TK_IDENT;
        case 0x9D40D1720EEAE746ULL: return (len == 4u)  ? TK_GOTO : TK_IDENT;
        case 0x08B73007B55C3E26ULL: return (len == 2u)  ? TK_IF : TK_IDENT;
        case 0x2B9FFF192BD4C83EULL: return (len == 3u)  ? TK_INT_KW : TK_IDENT;
        case 0x0E43C3B14F8FD3D4ULL: return (len == 6u)  ? TK_INLINE : TK_IDENT;
        case 0xCDE8C9AD70D16733ULL: return (len == 4u)  ? TK_LONG : TK_IDENT;
        case 0xC5C7B983377CAD5FULL: return (len == 6u)  ? TK_RETURN : TK_IDENT;
        case 0x134DCF77C0B3EEA0ULL: return (len == 8u)  ? TK_REGISTER : TK_IDENT;
        case 0x10B91A2BC6CB7785ULL: return (len == 8u)  ? TK_RESTRICT : TK_IDENT;
        case 0xF6915548F781CD55ULL: return (len == 5u)  ? TK_SHORT : TK_IDENT;
        case 0x5055C58F7A753B55ULL: return (len == 6u)  ? TK_SIGNED : TK_IDENT;
        case 0x8A4A6236192E319DULL: return (len == 6u)  ? TK_SIZEOF : TK_IDENT;
        case 0xC534816D6D11E97BULL: return (len == 6u)  ? TK_STATIC : TK_IDENT;
        case 0xC318A9D898991720ULL: return (len == 6u)  ? TK_STRUCT : TK_IDENT;
        case 0xA5A87AC5B0B379B1ULL: return (len == 6u)  ? TK_SWITCH : TK_IDENT;
        case 0xE51F408EA2730BE4ULL: return (len == 7u)  ? TK_TYPEDEF : TK_IDENT;
        case 0x6904003F4C35B8C0ULL: return (len == 6u)  ? TK_TYPEOF : TK_IDENT;
        case 0x4B2A584E9A909034ULL: return (len == 5u)  ? TK_UNION : TK_IDENT;
        case 0xB7B1A6ED402882E6ULL: return (len == 8u)  ? TK_UNSIGNED : TK_IDENT;
        case 0x3173C900E37AE1DFULL: return (len == 4u)  ? TK_VOID : TK_IDENT;
        case 0x9575F08FB5A48F0DULL: return (len == 8u)  ? TK_VOLATILE : TK_IDENT;
        case 0xCE87A3885811296EULL: return (len == 5u)  ? TK_WHILE : TK_IDENT;
        default: return TK_IDENT;
    }
}

inline CpuRefResult cpu_ref_lex_and_index(const char* src, uint32_t n, uint32_t num_tus) {
    CpuRefResult res;
    res.tokens.reserve((size_t)(n / 4u) + 16u);

    auto push_tok = [&](uint8_t kind, uint32_t off, uint32_t len, uint16_t flags) {
        CpuToken t;
        t.kind = kind;
        t.flags = flags;
        t.off = off;
        t.len = len;
        t.val = 0;
        t.depth = 0;
        t.match = UINT32_MAX;
        res.tokens.push_back(t);
    };

    // ---------------- Pass 1+2: maximal-munch tokenization (tokenize_range) ----------------
    uint32_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)src[i];
        if (cpu_is_space(c)) { i++; continue; }
        if (c == '\0') {
            push_tok(TK_EOF, i, 1u, 0);
            i++;
            continue;
        }
        if (c == '/' && i + 1u < n) {
            unsigned char c1 = (unsigned char)src[i + 1u];
            if (c1 == '/') {
                i += 2u;
                while (i < n) {
                    unsigned char cc = (unsigned char)src[i];
                    if (cc == '\n' || cc == '\0') break;
                    i++;
                }
                continue;
            }
            if (c1 == '*') {
                i += 2u;
                while (i < n) {
                    unsigned char cc = (unsigned char)src[i];
                    if (cc == '\0') break;
                    if (i + 1u < n && cc == '*' && src[i + 1u] == '/') { i += 2u; break; }
                    i++;
                }
                continue;
            }
        }
        if (c == '#') {
            unsigned char prev = (i > 0u) ? (unsigned char)src[i - 1u] : (unsigned char)'\0';
            if (prev == '\n' || prev == '\0') {
                uint32_t j = i + 1u;
                while (j < n && (src[j] == ' ' || src[j] == '\t')) j++;
                bool is_pragma = (j + 6u <= n &&
                    src[j] == 'p' && src[j + 1u] == 'r' && src[j + 2u] == 'a' &&
                    src[j + 3u] == 'g' && src[j + 4u] == 'm' && src[j + 5u] == 'a' &&
                    (j + 6u == n || !cpu_is_id_c((unsigned char)src[j + 6u])));
                if (!is_pragma) {
                    bool esc = false;
                    while (i < n) {
                        unsigned char cc = (unsigned char)src[i];
                        if (cc == '\0') break;
                        if (cc == '\n') {
                            if (!esc) break;
                            i++;
                            esc = false;
                            continue;
                        }
                        if (cc == '\\') esc = true;
                        else if (cc != '\r') esc = false;
                        i++;
                    }
                    continue;
                }
            }
        }

        uint32_t tstart = i;
        uint8_t kind = TK_EOF;
        uint16_t flags = 0;

        if (c == 'L' && i + 1u < n) {
            unsigned char c1 = (unsigned char)src[i + 1u];
            if (c1 == '"' || c1 == '\'') {
                flags = TF_WIDE;
                i++;
                c = c1;
            }
        }

        if (c == '"') {
            kind = TK_STR;
            i++;
            while (i < n) {
                unsigned char cc = (unsigned char)src[i];
                if (cc == '"' || cc == '\n' || cc == '\0') {
                    if (cc == '"') i++;
                    break;
                }
                if (cc == '\\' && i + 1u < n && src[i + 1u] != '\0' && src[i + 1u] != '\n') i += 2u;
                else i++;
            }
        } else if (c == '\'') {
            kind = TK_CHAR;
            i++;
            while (i < n) {
                unsigned char cc = (unsigned char)src[i];
                if (cc == '\'' || cc == '\n' || cc == '\0') {
                    if (cc == '\'') i++;
                    break;
                }
                if (cc == '\\' && i + 1u < n && src[i + 1u] != '\0' && src[i + 1u] != '\n') i += 2u;
                else i++;
            }
        } else if (cpu_is_id_s(c)) {
            kind = TK_IDENT;
            i++;
            while (i < n && cpu_is_id_c((unsigned char)src[i])) i++;
        } else if (cpu_is_digit(c) || (c == '.' && i + 1u < n && cpu_is_digit((unsigned char)src[i + 1u]))) {
            kind = TK_INT;
            unsigned char c1 = (i + 1u < n) ? (unsigned char)src[i + 1u] : 0;
            bool hex = (c == '0' && (c1 == 'x' || c1 == 'X'));
            i++;
            while (i < n) {
                unsigned char nc = (unsigned char)src[i];
                if (cpu_is_id_c(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) ||
                        (hex && (nc == 'p' || nc == 'P'))) {
                        i++;
                        if (i < n) {
                            unsigned char sc = (unsigned char)src[i];
                            if (sc == '+' || sc == '-') i++;
                        }
                        continue;
                    }
                    i++;
                } else {
                    break;
                }
            }
        } else {
            i++;
            switch (c) {
                case '(': kind = TK_LPAREN; break;
                case ')': kind = TK_RPAREN; break;
                case '[': kind = TK_LBRACK; break;
                case ']': kind = TK_RBRACK; break;
                case '{': kind = TK_LBRACE; break;
                case '}': kind = TK_RBRACE; break;
                case ';': kind = TK_SEMI; break;
                case ',': kind = TK_COMMA; break;
                case '?': kind = TK_QUEST; break;
                case ':': kind = TK_COLON; break;
                case '~': kind = TK_TILDE; break;
                default: {
                    unsigned char c2 = (i < n) ? (unsigned char)src[i] : 0;
                    switch (c) {
                        case '.':
                            if (c2 == '.' && i + 1u < n && src[i + 1u] == '.') { kind = TK_ELLIPSIS; i += 2u; }
                            else kind = TK_DOT;
                            break;
                        case '-':
                            if (c2 == '>') { kind = TK_ARROW; i++; }
                            else if (c2 == '-') { kind = TK_DEC; i++; }
                            else if (c2 == '=') { kind = TK_SUB_ASSIGN; i++; }
                            else kind = TK_MINUS;
                            break;
                        case '+':
                            if (c2 == '+') { kind = TK_INC; i++; }
                            else if (c2 == '=') { kind = TK_ADD_ASSIGN; i++; }
                            else kind = TK_PLUS;
                            break;
                        case '*':
                            if (c2 == '=') { kind = TK_MUL_ASSIGN; i++; }
                            else kind = TK_STAR;
                            break;
                        case '/':
                            if (c2 == '=') { kind = TK_DIV_ASSIGN; i++; }
                            else kind = TK_SLASH;
                            break;
                        case '%':
                            if (c2 == '=') { kind = TK_MOD_ASSIGN; i++; }
                            else kind = TK_PERCENT;
                            break;
                        case '&':
                            if (c2 == '&') { kind = TK_LAND; i++; }
                            else if (c2 == '=') { kind = TK_AND_ASSIGN; i++; }
                            else kind = TK_AMP;
                            break;
                        case '|':
                            if (c2 == '|') { kind = TK_LOR; i++; }
                            else if (c2 == '=') { kind = TK_OR_ASSIGN; i++; }
                            else kind = TK_PIPE;
                            break;
                        case '^':
                            if (c2 == '=') { kind = TK_XOR_ASSIGN; i++; }
                            else kind = TK_CARET;
                            break;
                        case '!':
                            if (c2 == '=') { kind = TK_NE; i++; }
                            else kind = TK_BANG;
                            break;
                        case '=':
                            if (c2 == '=') { kind = TK_EQ; i++; }
                            else kind = TK_ASSIGN;
                            break;
                        case '<':
                            if (c2 == '<') {
                                if (i + 1u < n && src[i + 1u] == '=') { kind = TK_SHL_ASSIGN; i += 2u; }
                                else { kind = TK_SHL; i++; }
                            } else if (c2 == '=') { kind = TK_LE; i++; }
                            else kind = TK_LT;
                            break;
                        case '>':
                            if (c2 == '>') {
                                if (i + 1u < n && src[i + 1u] == '=') { kind = TK_SHR_ASSIGN; i += 2u; }
                                else { kind = TK_SHR; i++; }
                            } else if (c2 == '=') { kind = TK_GE; i++; }
                            else kind = TK_GT;
                            break;
                        case '#':
                            if (c2 == '#') { kind = TK_HASHHASH; i++; }
                            else kind = TK_HASH;
                            break;
                        default:
                            continue; // stray byte ignored
                    }
                    break;
                }
            }
        }
        push_tok(kind, tstart, i - tstart, flags);
    }

    // ---------------- Pass 3: classify identifiers / ints / floats / chars ----------------
    for (size_t ti = 0; ti < res.tokens.size(); ti++) {
        CpuToken& tok = res.tokens[ti];
        uint8_t k = tok.kind;
        const char* s = src + tok.off;
        uint32_t len = tok.len;
        if (k == TK_IDENT) {
            unsigned char c0 = (unsigned char)s[0];
            uint64_t h = 14695981039346656037ULL;
            h ^= c0; h *= 1099511628211ULL;
            for (uint32_t q = 1u; q < len; q++) {
                h ^= (unsigned char)s[q];
                h *= 1099511628211ULL;
            }
            if (h == 0ULL) h = 1ULL;
            int kw = cpu_classify_keyword_fast(c0, h, len);
            if (kw != TK_IDENT) {
                tok.kind = (uint8_t)kw;
                tok.val = 0;
            } else {
                tok.val = h;
            }
        } else if (k == TK_INT) {
            if (len == 1u) {
                tok.val = (uint64_t)((unsigned char)s[0] - '0');
            } else {
                uint8_t nk = TK_INT;
                uint64_t nv = 0;
                uint16_t nf = 0;
                host_parse_number_token(s, len, nk, nv, nf);
                tok.kind = nk;
                tok.val = nv;
                tok.flags = nf;
            }
        } else if (k == TK_CHAR) {
            uint32_t ci = (tok.flags & TF_WIDE) ? 2u : 1u;
            uint32_t cend = (len > 0u) ? (len - 1u) : 0u;
            uint64_t ch = 0;
            while (ci < cend) {
                int cv;
                if (s[ci] == '\\') {
                    ci++;
                    cv = host_decode_escape_char(s, ci, cend);
                } else {
                    cv = (unsigned char)s[ci++];
                }
                ch = (ch << 8) | (uint64_t)(cv & 0xFF);
            }
            tok.val = ch;
        } else {
            tok.val = 0;
        }
    }

    // ---------------- Structural indexer ----------------
    const uint32_t N = (uint32_t)res.tokens.size();
    res.tus.resize(num_tus);

    std::vector<uint32_t> eof_idx;
    eof_idx.reserve(num_tus);
    for (uint32_t t = 0; t < N; t++) {
        if (res.tokens[t].kind == TK_EOF) eof_idx.push_back(t);
    }

    // Global cumulative brace delta before each token.
    std::vector<int32_t> brace_prefix((size_t)N + 1u, 0);
    for (uint32_t t = 0; t < N; t++) {
        int32_t d = 0;
        if (res.tokens[t].kind == TK_LBRACE) d = 1;
        else if (res.tokens[t].kind == TK_RBRACE) d = -1;
        brace_prefix[t + 1u] = brace_prefix[t] + d;
    }

    std::vector<int32_t> tu_base(num_tus, 0);
    for (uint32_t t = 0; t < num_tus; t++) {
        TuDesc& td = res.tus[t];
        memset(&td, 0, sizeof(TuDesc));
        td.tu_id = t;
        td.vfs_file_id = -1;
        if (t >= eof_idx.size()) {
            // No matching EOF: distinct zero-length range at end of stream.
            td.tok_start = N;
            td.tok_count = 0u;
            tu_base[t] = 0;
            continue;
        }
        uint32_t start = (t == 0u) ? 0u : (eof_idx[t - 1u] + 1u);
        uint32_t end = eof_idx[t];
        td.tok_start = start;
        td.tok_count = (end >= start) ? (end - start + 1u) : 0u;
        tu_base[t] = (start < N) ? brace_prefix[start] : 0;
    }

    // Per-token relative depth (raw cumulative depth minus TU base depth).
    uint32_t tu_idx = 0;
    for (uint32_t t = 0; t < N; t++) {
        CpuToken& tok = res.tokens[t];
        int32_t tu_bd = (tu_idx < num_tus) ? tu_base[tu_idx] : 0;
        int32_t raw_d = brace_prefix[t];
        tok.depth = raw_d - tu_bd;
        if (tok.kind == TK_EOF) tu_idx++;
    }

    // Exact stack-based per-TU brace matching (independent oracle).
    std::vector<uint32_t> stack;
    stack.reserve(256);
    for (uint32_t t = 0; t < N; t++) {
        CpuToken& tok = res.tokens[t];
        if (tok.kind == TK_LBRACE) {
            stack.push_back(t);
        } else if (tok.kind == TK_RBRACE) {
            if (!stack.empty()) {
                uint32_t open_t = stack.back();
                stack.pop_back();
                tok.match = open_t;
                res.tokens[open_t].match = t;
            }
        } else if (tok.kind == TK_EOF) {
            stack.clear();
        }
    }

    return res;
}
