#pragma once

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

// ============================================================
// Shared enums / structs matching src/common.cuh
// ============================================================

// Token kinds (C99 + essential glibc/GNU compatibility tokens)
enum TokKind : uint8_t {
    TK_EOF = 0,
    TK_IDENT,
    TK_INT,
    TK_FLOAT,
    TK_STR,
    TK_CHAR,

    // C99 Keywords
    TK_AUTO,
    TK_BOOL,        // _Bool
    TK_BREAK,
    TK_CASE,
    TK_CHAR_KW,
    TK_COMPLEX,     // _Complex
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

    // Essential GNU / C11 / glibc keywords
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

    // Punctuators & Operators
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
    TK_HASHHASH,

    TK_COUNT
};

// Token flags
enum TokFlags : uint16_t {
    TF_NONE     = 0,
    TF_UNSIGNED = 1 << 0,
    TF_LONG     = 1 << 1,
    TF_LLONG    = 1 << 2,
    TF_FLOAT32  = 1 << 3,
    TF_LDOUBLE  = 1 << 4,
    TF_WIDE     = 1 << 5,
    TF_HEX      = 1 << 6,
};

// Shared 9-State Lexical DFA Monoid
enum LexDfaState : uint8_t {
    S_CODE  = 0,
    S_LCOM  = 1,
    S_BCOM  = 2,
    S_STR   = 3,
    S_STR_E = 4,
    S_CHR   = 5,
    S_CHR_E = 6,
    S_SLASH = 7,
    S_BSTAR = 8
};

static constexpr uint64_t DFA_IDENTITY = 0x0876543210ULL;

// Shared kernel geometry constants
static constexpr uint32_t LEX_CHUNK      = 32;
static constexpr uint32_t LEX_BLOCK      = 128;
static constexpr uint32_t LEX_SMEM_TOKS  = 1536;
static constexpr uint32_t LEX_PAD_W      = (LEX_CHUNK / 4) + 1; // 9 words/chunk
static constexpr uint32_t LEX_PAD_B      = LEX_PAD_W * 4;       // 36 bytes/chunk
static constexpr uint32_t IDX_THREADS    = 256;
static constexpr uint32_t IDX_EPT        = 16;
static constexpr uint32_t IDX_TILE       = IDX_THREADS * IDX_EPT; // 4096 tokens/block

// Translation Unit descriptor (exact same layout as src/common.cuh)
struct TuDesc {
    uint32_t tu_id;
    int32_t  vfs_file_id;
    uint32_t pp_off;
    uint32_t pp_len;
    uint32_t tok_start;
    uint32_t tok_count;
    uint32_t func_start;
    uint32_t func_count;
    int32_t  error_code;
    uint32_t error_line;
    char     error_msg[128];
};

static_assert(sizeof(TuDesc) == 168, "TuDesc layout must match CUDA");

// ============================================================
// Host-side shared helpers (also used by CPU reference oracle)
// ============================================================

inline uint64_t host_dfa_pack(
    uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
    uint64_t s4, uint64_t s5, uint64_t s6, uint64_t s7, uint64_t s8)
{
    return (s0) | (s1 << 4) | (s2 << 8) | (s3 << 12) | (s4 << 16) |
           (s5 << 20) | (s6 << 24) | (s7 << 28) | (s8 << 32);
}

inline uint64_t host_dfa_char_trans(unsigned char c) {
    switch (c) {
        case '/':  return host_dfa_pack(S_SLASH, S_LCOM, S_BCOM, S_STR, S_STR, S_CHR, S_CHR, S_LCOM, S_CODE);
        case '*':  return host_dfa_pack(S_CODE,  S_LCOM, S_BSTAR, S_STR, S_STR, S_CHR, S_CHR, S_BCOM, S_BSTAR);
        case '"':  return host_dfa_pack(S_STR,   S_LCOM, S_BCOM, S_CODE, S_STR, S_CHR, S_CHR, S_STR,  S_BCOM);
        case '\'': return host_dfa_pack(S_CHR,   S_LCOM, S_BCOM, S_STR,  S_STR, S_CODE, S_CHR, S_CHR, S_BCOM);
        case '\\': return host_dfa_pack(S_CODE,  S_LCOM, S_BCOM, S_STR_E, S_STR, S_CHR_E, S_CHR, S_CODE, S_BCOM);
        case '\n': return host_dfa_pack(S_CODE,  S_CODE, S_BCOM, S_CODE, S_STR, S_CODE, S_CHR, S_CODE, S_BCOM);
        case '\0': return host_dfa_pack(S_CODE,  S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE);
        default:   return host_dfa_pack(S_CODE,  S_LCOM, S_BCOM, S_STR,  S_STR, S_CHR,  S_CHR, S_CODE, S_BCOM);
    }
}

// op(f, g): apply f first, then g (non-commutative)
inline uint64_t host_dfa_compose(uint64_t f, uint64_t g) {
    uint64_t r = 0;
    for (int s = 0; s < 9; s++) {
        uint32_t mid = (uint32_t)((f >> (s * 4)) & 0xFULL);
        uint64_t dst = (g >> (mid * 4)) & 0xFULL;
        r |= (dst << (s * 4));
    }
    return r;
}

inline uint8_t host_dfa_apply(uint64_t f, uint8_t st) {
    return (uint8_t)((f >> (st * 4)) & 0xFULL);
}

inline bool host_is_xdigit(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
inline bool host_is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
inline bool host_is_space_ch(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

inline int host_decode_escape_char(const char* s, uint32_t& i, uint32_t end) {
    if (i >= end) return 0;
    char c = s[i++];
    switch (c) {
        case 'a': return '\a';
        case 'b': return '\b';
        case 'f': return '\f';
        case 'n': return '\n';
        case 'r': return '\r';
        case 't': return '\t';
        case 'v': return '\v';
        case '\\': return '\\';
        case '\'': return '\'';
        case '"': return '"';
        case '?': return '?';
        case 'e': return 27;
        case 'x': {
            int val = 0;
            while (i < end && host_is_xdigit((unsigned char)s[i])) {
                char d = s[i++];
                int v = (d >= '0' && d <= '9') ? (d - '0') :
                        (d >= 'a' && d <= 'f') ? (d - 'a' + 10) : (d - 'A' + 10);
                val = (val << 4) | v;
            }
            return val;
        }
        default:
            if (c >= '0' && c <= '7') {
                int val = c - '0';
                for (int k = 0; k < 2 && i < end && s[i] >= '0' && s[i] <= '7'; k++) {
                    val = (val << 3) | (s[i++] - '0');
                }
                return val;
            }
            return (unsigned char)c;
    }
}

// Exact double parsing logic from src/gpu_lexer.cuh parse_float_token()
inline void host_parse_float_token(
    const char* s, uint32_t len, bool is_hex, uint64_t& out_val, uint16_t& out_flags)
{
    uint16_t fl = 0;
    uint32_t end = len;
    if (end > 0 && (s[end - 1] == 'f' || s[end - 1] == 'F')) { fl |= TF_FLOAT32; end--; }
    else if (end > 0 && (s[end - 1] == 'l' || s[end - 1] == 'L')) { fl |= TF_LDOUBLE; end--; }

    double dv = 0.0;
    if (is_hex) {
        uint32_t i = 2;
        double mant = 0.0;
        while (i < end && host_is_xdigit((unsigned char)s[i])) {
            char c = s[i++];
            int d = (c >= '0' && c <= '9') ? (c - '0') :
                    (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
            mant = mant * 16.0 + d;
        }
        if (i < end && s[i] == '.') {
            i++;
            double frac = 1.0 / 16.0;
            while (i < end && host_is_xdigit((unsigned char)s[i])) {
                char c = s[i++];
                int d = (c >= '0' && c <= '9') ? (c - '0') :
                        (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
                mant += d * frac;
                frac /= 16.0;
            }
        }
        int exp2 = 0;
        if (i < end && (s[i] == 'p' || s[i] == 'P')) {
            i++;
            int sign = 1;
            if (i < end && (s[i] == '+' || s[i] == '-')) { if (s[i] == '-') sign = -1; i++; }
            while (i < end && host_is_digit((unsigned char)s[i])) exp2 = exp2 * 10 + (s[i++] - '0');
            exp2 *= sign;
        }
        dv = ldexp(mant, exp2);
    } else {
        uint32_t i = 0;
        double mant = 0.0;
        int exp10 = 0;
        int sig_digits = 0;
        while (i < end && host_is_digit((unsigned char)s[i])) {
            if (sig_digits < 19) {
                mant = mant * 10.0 + (s[i] - '0');
                if (mant > 0.0) sig_digits++;
            } else {
                exp10++;
            }
            i++;
        }
        if (i < end && s[i] == '.') {
            i++;
            while (i < end && host_is_digit((unsigned char)s[i])) {
                if (sig_digits < 19) {
                    mant = mant * 10.0 + (s[i] - '0');
                    if (mant > 0.0) sig_digits++;
                    exp10--;
                }
                i++;
            }
        }
        if (i < end && (s[i] == 'e' || s[i] == 'E')) {
            i++;
            int sign = 1;
            if (i < end && (s[i] == '+' || s[i] == '-')) { if (s[i] == '-') sign = -1; i++; }
            int e = 0;
            while (i < end && host_is_digit((unsigned char)s[i])) {
                if (e < 10000) e = e * 10 + (s[i] - '0');
                i++;
            }
            exp10 += sign * e;
        }
        if (exp10 != 0 && mant != 0.0) {
            dv = mant * pow(10.0, (double)exp10);
        } else {
            dv = mant;
        }
    }
    uint64_t bits = 0;
    memcpy(&bits, &dv, sizeof(double));
    out_val = bits;
    out_flags = fl;
}

inline void host_parse_number_token(
    const char* s, uint32_t len, uint8_t& out_kind, uint64_t& out_val, uint16_t& out_flags)
{
    bool is_float = false;
    bool is_hex = (len >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'));
    for (uint32_t i = 0; i < len; i++) {
        char c = s[i];
        if (c == '.') { is_float = true; break; }
        if (!is_hex && (c == 'e' || c == 'E')) { is_float = true; break; }
        if (is_hex && (c == 'p' || c == 'P')) { is_float = true; break; }
    }
    if (!is_float) {
        out_kind = TK_INT;
        uint16_t fl = is_hex ? TF_HEX : 0;
        uint64_t v = 0;
        uint32_t i = 0;
        if (is_hex) {
            i = 2;
            while (i < len && host_is_xdigit((unsigned char)s[i])) {
                char c = s[i++];
                uint64_t d = (c >= '0' && c <= '9') ? (c - '0') :
                             (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
                v = (v << 4) | d;
            }
        } else if (len >= 2 && s[0] == '0' && (s[1] == 'b' || s[1] == 'B')) {
            i = 2;
            while (i < len && (s[i] == '0' || s[i] == '1')) {
                v = (v << 1) | (s[i++] - '0');
            }
        } else if (s[0] == '0' && len > 1) {
            i = 1;
            while (i < len && s[i] >= '0' && s[i] <= '7') {
                v = (v << 3) | (s[i++] - '0');
            }
        } else {
            while (i < len && host_is_digit((unsigned char)s[i])) {
                v = v * 10ULL + (uint64_t)(s[i++] - '0');
            }
        }
        int lcnt = 0;
        while (i < len) {
            char c = s[i++];
            if (c == 'u' || c == 'U') fl |= TF_UNSIGNED;
            else if (c == 'l' || c == 'L') lcnt++;
        }
        if (lcnt >= 2) fl |= TF_LLONG;
        else if (lcnt == 1) fl |= TF_LONG;
        out_val = v;
        out_flags = fl;
    } else {
        out_kind = TK_FLOAT;
        host_parse_float_token(s, len, is_hex, out_val, out_flags);
    }
}

// ============================================================
// Objective-C++ / Metal runtime helpers
// ============================================================
#ifdef __OBJC__

struct MetalContext {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
};

MetalContext& metal_ctx();

inline id<MTLDevice> metal_device() { return metal_ctx().dev; }
inline id<MTLCommandQueue> metal_queue() { return metal_ctx().queue; }

// Loads <METAL_SRC_DIR>/<shader_file>, prepending metal_common.metal
// (replacing an `#include "metal_common.metal"` line if present).
id<MTLLibrary> metal_load_library(id<MTLDevice> dev, const char* shader_file);

id<MTLComputePipelineState> metal_make_pipeline(
    id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn_name);

// Commit, wait, validate, and return GPU time in milliseconds.
// Falls back to wall-clock ms only if GPU timestamps are unavailable.
double metal_commit_wait(id<MTLCommandBuffer> cb, double* out_wall_ms = nullptr);

// Unified-memory (shared) buffer helper with cached capacity.
struct MetalBuffer {
    id<MTLBuffer> buf = nil;
    size_t cap = 0;

    void ensure(id<MTLDevice> dev, size_t bytes) {
        if (bytes < 16) bytes = 16;
        if (buf && cap >= bytes) return;
        if (buf) { [buf release]; buf = nil; }
        buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) {
            fprintf(stderr, "[Metal] failed to allocate %zu bytes (device=%s)\n",
                    bytes, dev ? [[dev name] UTF8String] : "nil");
            exit(1);
        }
        cap = bytes;
    }

    void release() {
        if (buf) { [buf release]; buf = nil; }
        cap = 0;
    }

    void* raw() const { return buf ? [buf contents] : nullptr; }

    template <typename T>
    T* ptr() const { return (T*)raw(); }
};

// GPU-resident token stream backed by unified-memory MTLBuffers (zero copy).
struct MetalTokenStreamSoA {
    id<MTLBuffer> src_buf = nil;
    char* d_src = nullptr;
    uint32_t src_size = 0;
    uint32_t src_cap = 0;

    MetalBuffer kind_buf;
    MetalBuffer off_buf;
    MetalBuffer len_buf;
    MetalBuffer val_buf;
    MetalBuffer flags_buf;
    MetalBuffer match_buf;
    MetalBuffer depth_buf;

    uint8_t*  d_kind  = nullptr;
    uint32_t* d_off   = nullptr;
    uint32_t* d_len   = nullptr;
    uint64_t* d_val   = nullptr;
    uint16_t* d_flags = nullptr;
    uint32_t* d_match = nullptr;
    int32_t*  d_depth = nullptr;
    uint32_t* d_line  = nullptr; // unused in Phase 1

    uint32_t total_tokens = 0;
    uint32_t cap_tokens = 0;
};

#endif // __OBJC__
