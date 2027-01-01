#ifndef METAL_COMMON_METAL
#define METAL_COMMON_METAL

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#endif

// ============================================================
// Shared enums / constants matching src/common.cuh
// ============================================================

enum TokKind {
    TK_EOF = 0,
    TK_IDENT,
    TK_INT,
    TK_FLOAT,
    TK_STR,
    TK_CHAR,

    TK_AUTO,
    TK_BOOL,
    TK_BREAK,
    TK_CASE,
    TK_CHAR_KW,
    TK_COMPLEX,
    TK_CONST,
    TK_CONTINUE,
    TK_DEFAULT,
    TK_DO,
    TK_DOUBLE,
    TK_ELSE,
    TK_ENUM,
    TK_EXTERN,
    TK_FLOAT_KW,
    TK_FOR,
    TK_GOTO,
    TK_IF,
    TK_INLINE,
    TK_INT_KW,
    TK_LONG,
    TK_REGISTER,
    TK_RESTRICT,
    TK_RETURN,
    TK_SHORT,
    TK_SIGNED,
    TK_SIZEOF,
    TK_STATIC,
    TK_STRUCT,
    TK_SWITCH,
    TK_TYPEDEF,
    TK_UNION,
    TK_UNSIGNED,
    TK_VOID,
    TK_VOLATILE,
    TK_WHILE,

    TK_ATTRIBUTE,
    TK_EXTENSION,
    TK_ASM,
    TK_TYPEOF,
    TK_ALIGNOF,
    TK_ALIGNAS,
    TK_STATIC_ASSERT,
    TK_NORETURN,
    TK_THREAD,
    TK_BUILTIN_VA_LIST,
    TK_BUILTIN_VA_START,
    TK_BUILTIN_VA_ARG,
    TK_BUILTIN_VA_END,
    TK_BUILTIN_VA_COPY,
    TK_BUILTIN_OFFSETOF,
    TK_BUILTIN_EXPECT,
    TK_BUILTIN_CONSTANT_P,
    TK_BUILTIN_UNREACHABLE,
    TK_BUILTIN_BSWAP16,
    TK_BUILTIN_BSWAP32,
    TK_BUILTIN_BSWAP64,
    TK_BUILTIN_CLZ,
    TK_BUILTIN_CLZLL,
    TK_BUILTIN_CTZ,
    TK_BUILTIN_CTZLL,
    TK_BUILTIN_POPCOUNT,
    TK_BUILTIN_POPCOUNTLL,
    TK_BUILTIN_INF,
    TK_BUILTIN_NAN,
    TK_GENERIC,
    TK_AUTO_TYPE,
    TK_BUILTIN_CHOOSE_EXPR,
    TK_BUILTIN_TYPES_COMPAT,
    TK_BUILTIN_TRAP,
    TK_BUILTIN_PREFETCH,
    TK_BUILTIN_EXTRACT_RET,
    TK_BUILTIN_FFS,
    TK_BUILTIN_FFSLL,
    TK_BUILTIN_OBJ_SIZE,
    TK_BUILTIN_RET_ADDR,
    TK_BUILTIN_FRAME_ADDR,
    TK_BUILTIN_MEMCPY,
    TK_BUILTIN_MEMSET,
    TK_BUILTIN_MEMMOVE,
    TK_BUILTIN_MEMCMP,
    TK_BUILTIN_STRLEN,
    TK_BUILTIN_ADD_OVF,
    TK_BUILTIN_SUB_OVF,
    TK_BUILTIN_MUL_OVF,
    TK_BUILTIN_ALLOCA,
    TK_INT128,
    TK_FLOAT32,
    TK_FLOAT64,
    TK_FLOAT32X,
    TK_FLOAT64X,

    TK_LPAREN,
    TK_RPAREN,
    TK_LBRACK,
    TK_RBRACK,
    TK_LBRACE,
    TK_RBRACE,
    TK_DOT,
    TK_ARROW,
    TK_INC,
    TK_DEC,
    TK_AMP,
    TK_STAR,
    TK_PLUS,
    TK_MINUS,
    TK_TILDE,
    TK_BANG,
    TK_SLASH,
    TK_PERCENT,
    TK_SHL,
    TK_SHR,
    TK_LT,
    TK_GT,
    TK_LE,
    TK_GE,
    TK_EQ,
    TK_NE,
    TK_CARET,
    TK_PIPE,
    TK_LAND,
    TK_LOR,
    TK_QUEST,
    TK_COLON,
    TK_SEMI,
    TK_ELLIPSIS,
    TK_ASSIGN,
    TK_MUL_ASSIGN,
    TK_DIV_ASSIGN,
    TK_MOD_ASSIGN,
    TK_ADD_ASSIGN,
    TK_SUB_ASSIGN,
    TK_SHL_ASSIGN,
    TK_SHR_ASSIGN,
    TK_AND_ASSIGN,
    TK_XOR_ASSIGN,
    TK_OR_ASSIGN,
    TK_COMMA,
    TK_HASH,
    TK_HASHHASH
};

enum TokFlagsM {
    TF_NONE     = 0,
    TF_UNSIGNED = 1 << 0,
    TF_LONG     = 1 << 1,
    TF_LLONG    = 1 << 2,
    TF_FLOAT32  = 1 << 3,
    TF_LDOUBLE  = 1 << 4,
    TF_WIDE     = 1 << 5,
    TF_HEX      = 1 << 6
};

enum LexDfaStateM {
    S_CODE  = 0,
    S_LCOM  = 1,
    S_BCOM  = 2,
    S_STR   = 3,
    S_STR_E = 4,
    S_CHR   = 5,
    S_CHR_E = 6,
    S_SLASH = 7,
    S_BSTAR = 8,
    S_BOL   = 9,
    S_DIR   = 10,
    S_DIR_E = 11
};

constant ulong DFA_IDENTITY_M = 0xBA9876543210UL;

struct TuDesc {
    uint tu_id;
    int  vfs_file_id;
    uint pp_off;
    uint pp_len;
    uint tok_start;
    uint tok_count;
    uint func_start;
    uint func_count;
    int  error_code;
    uint error_line;
    char error_msg[128];
};

// ============================================================
// Register ALU character classifiers
// ============================================================
inline bool lex_is_space(uchar c)  { return (c == ' ') | ((uint)(c - 9u) <= 4u); }
inline bool lex_is_id_s(uchar c)   { return ((uint)((c | 32u) - 'a') <= 25u) | (c == '_') | (c == '$'); }
inline bool lex_is_id_c(uchar c)   { return ((uint)((c | 32u) - 'a') <= 25u) | ((uint)(c - '0') <= 9u) | (c == '_') | (c == '$'); }
inline bool lex_is_digit(uchar c)  { return (uint)(c - '0') <= 9u; }
inline bool lex_is_xdigit(uchar c) { return ((uint)(c - '0') <= 9u) | ((uint)((c | 32u) - 'a') <= 5u); }

// Fast single-character DFA transition (equivalent to dfa_apply(dfa_char_trans(c), st)
// but avoids materializing the 48-bit transition function for one char).
inline uchar lex_step(uchar st, uchar c) {
    if (c == 0u) return S_BOL;
    if (st == S_DIR) {
        if (c == '\n') return S_BOL;
        if (c == '\\') return S_DIR_E;
        return S_DIR;
    }
    if (st == S_DIR_E) {
        if (c == '\n') return S_DIR;
        if (c == '\r') return S_DIR_E;
        return S_DIR;
    }
    if (st == S_BOL) {
        if (c == '#') return S_DIR;
        st = S_CODE;
    }
    if (c == '\n') {
        if (st == S_BCOM) return S_BCOM;
        if (st == S_STR_E) return S_STR;
        if (st == S_CHR_E) return S_CHR;
        return S_BOL;
    }
    switch ((int)st) {
        case S_CODE:
            if (c == '/') return S_SLASH;
            if (c == '"') return S_STR;
            if (c == '\'') return S_CHR;
            return S_CODE;
        case S_SLASH:
            if (c == '/') return S_LCOM;
            if (c == '*') return S_BCOM;
            return S_CODE;
        case S_LCOM:
            return S_LCOM;
        case S_BCOM:
            if (c == '*') return S_BSTAR;
            return S_BCOM;
        case S_BSTAR:
            if (c == '/') return S_CODE;
            if (c == '*') return S_BSTAR;
            return S_BCOM;
        case S_STR:
            if (c == '"') return S_CODE;
            if (c == '\\') return S_STR_E;
            return S_STR;
        case S_STR_E:
            return S_STR;
        case S_CHR:
            if (c == '\'') return S_CODE;
            if (c == '\\') return S_CHR_E;
            return S_CHR;
        case S_CHR_E:
            return S_CHR;
        default:
            return S_CODE;
    }
}

// ============================================================
// 12-State DFA transition monoid (48 bits)
// ============================================================
inline ulong dfa_pack(
    ulong s0, ulong s1, ulong s2, ulong s3,
    ulong s4, ulong s5, ulong s6, ulong s7, ulong s8,
    ulong s9, ulong s10, ulong s11)
{
    return (s0) | (s1 << 4) | (s2 << 8) | (s3 << 12) | (s4 << 16) |
           (s5 << 20) | (s6 << 24) | (s7 << 28) | (s8 << 32) |
           (s9 << 36) | (s10 << 40) | (s11 << 44);
}

// State order: CODE, LCOM, BCOM, STR, STR_E, CHR, CHR_E, SLASH, BSTAR, BOL, DIR, DIR_E
inline ulong dfa_char_trans(uchar c) {
    switch (c) {
        case '/':
            return dfa_pack(S_SLASH, S_LCOM, S_BCOM, S_STR, S_STR, S_CHR, S_CHR,
                            S_LCOM, S_CODE, S_SLASH, S_DIR, S_DIR);
        case '*':
            return dfa_pack(S_CODE, S_LCOM, S_BSTAR, S_STR, S_STR, S_CHR, S_CHR,
                            S_BCOM, S_BSTAR, S_CODE, S_DIR, S_DIR);
        case '"':
            return dfa_pack(S_STR, S_LCOM, S_BCOM, S_CODE, S_STR, S_CHR, S_CHR,
                            S_STR, S_BCOM, S_STR, S_DIR, S_DIR);
        case '\'':
            return dfa_pack(S_CHR, S_LCOM, S_BCOM, S_STR, S_STR, S_CODE, S_CHR,
                            S_CHR, S_BCOM, S_CHR, S_DIR, S_DIR);
        case '\\':
            return dfa_pack(S_CODE, S_LCOM, S_BCOM, S_STR_E, S_STR, S_CHR_E, S_CHR,
                            S_CODE, S_BCOM, S_CODE, S_DIR_E, S_DIR);
        case '\n':
            return dfa_pack(S_BOL, S_BOL, S_BCOM, S_BOL, S_STR, S_BOL, S_CHR,
                            S_BOL, S_BCOM, S_BOL, S_BOL, S_DIR);
        case '\r':
            return dfa_pack(S_CODE, S_LCOM, S_BCOM, S_STR, S_STR, S_CHR, S_CHR,
                            S_CODE, S_BCOM, S_CODE, S_DIR, S_DIR_E);
        case '\0':
            return dfa_pack(S_BOL, S_BOL, S_BOL, S_BOL, S_BOL, S_BOL, S_BOL,
                            S_BOL, S_BOL, S_BOL, S_BOL, S_BOL);
        case '#':
            return dfa_pack(S_CODE, S_LCOM, S_BCOM, S_STR, S_STR, S_CHR, S_CHR,
                            S_CODE, S_BCOM, S_DIR, S_DIR, S_DIR);
        default:
            return dfa_pack(S_CODE, S_LCOM, S_BCOM, S_STR, S_STR, S_CHR, S_CHR,
                            S_CODE, S_BCOM, S_CODE, S_DIR, S_DIR);
    }
}

// op(f, g): apply f first, then g (non-commutative!)
inline ulong dfa_compose(ulong f, ulong g) {
    ulong r = 0;
    #pragma unroll
    for (int s = 0; s < 12; s++) {
        uint mid = (uint)((f >> (s * 4)) & 0xFUL);
        ulong dst = (g >> (mid * 4)) & 0xFUL;
        r |= (dst << (s * 4));
    }
    return r;
}

inline uchar dfa_apply(ulong f, uchar st) {
    return (uchar)((f >> ((uint)st * 4u)) & 0xFUL);
}

#endif // METAL_COMMON_METAL
