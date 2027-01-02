#ifndef DECL_COMMON_METAL
#define DECL_COMMON_METAL

// Shared C++/MSL declaration-pass schema, pure-integer IEEE-754 helpers,
// type helpers, iterative aggregate classification and hash tables.
// Mirrors decl_types_metal.h byte-for-byte (explicit padding).

enum TypeKindM : uint {
    TY_VOID = 0,
    TY_BOOL,
    TY_I8,
    TY_U8,
    TY_I16,
    TY_U16,
    TY_I32,
    TY_U32,
    TY_I64,
    TY_U64,
    TY_F32,
    TY_F64,
    TY_F80,
    TY_PTR,
    TY_ARRAY,
    TY_FUNC,
    TY_STRUCT,
    TY_UNION,
    TY_ENUM,
    TY_VA_LIST,
    TY_I128,
    TY_U128
};

enum BuiltinTypeIdM : uint {
    TID_VOID = 0,
    TID_BOOL = 1,
    TID_I8 = 2,
    TID_U8 = 3,
    TID_I16 = 4,
    TID_U16 = 5,
    TID_I32 = 6,
    TID_U32 = 7,
    TID_I64 = 8,
    TID_U64 = 9,
    TID_F32 = 10,
    TID_F64 = 11,
    TID_F80 = 12,
    TID_PTR = 13,
    TID_CHAR_PTR = 14,
    TID_VA_LIST = 15,
    TID_I128 = 16,
    TID_U128 = 17,
    TID_FIRST_CUSTOM = 18
};

enum Arm64AggKindM : uchar {
    A64_AGG_NONE = 0,
    A64_AGG_HFA_F32 = 1,
    A64_AGG_HFA_F64 = 2,
    A64_AGG_GPR = 3,
    A64_AGG_INDIRECT = 4
};

struct Arm64AggClass {
    uchar kind;
    uchar count;
    ushort _pad0;
};
static_assert(sizeof(Arm64AggClass) == 4, "Arm64AggClass layout");

struct TypeRec {
    ushort align;
    ushort _pad0;
    uint   size;
    uint   base;
    uint   array_len;
    uint   members_start;
    uint   members_count;
    uint   ptr_tid;
    uchar  kind;
    uchar  is_unsigned;
    uchar  is_variadic;
    uchar  is_complete;
    uchar  is_packed;
    uchar  is_const;
    uchar  is_transparent;
    uchar  _pad1;
};
static_assert(sizeof(TypeRec) == 36, "TypeRec layout");

struct FieldRec {
    ulong name_hash;
    uint  name_off;
    uint  name_len;
    uint  type_id;
    uint  offset;
    uchar bit_offset;
    uchar bit_width;
    uchar is_anon;
    uchar _pad;
};
static_assert(sizeof(FieldRec) == 32, "FieldRec layout");

struct FuncParamRec {
    ulong name_hash;
    uint  name_off;
    uint  name_len;
    uint  type_id;
    uint  _pad;
};
static_assert(sizeof(FuncParamRec) == 24, "FuncParamRec layout");

enum SymKindM : uchar {
    SYM_VAR = 0,
    SYM_FUNC = 1,
    SYM_TYPEDEF = 2,
    SYM_ENUMVAL = 3,
    SYM_TAG = 4
};

enum SymLinkageM : uchar {
    LINK_EXTERN = 0,
    LINK_GLOBAL = 1,
    LINK_STATIC = 2,
    LINK_LOCAL = 3
};

enum SymSectionM : uchar {
    SEC_UNDEF = 0,
    SEC_TEXT = 1,
    SEC_CONST = 2,
    SEC_DATA = 3,
    SEC_BSS = 4
};

struct SymRec {
    ulong name_hash;
    long  val;
    uint  name_off;
    uint  name_len;
    uint  type_id;
    int   next_hash;
    uint  func_job_idx;
    uint  asm_name_off;
    uint  asm_name_len;
    uchar kind;
    uchar linkage;
    uchar section;
    uchar is_defined;
    uchar is_referenced;
    uchar is_weak;
    uchar is_synth_name;
    uchar is_tentative;
    ushort align;
    uchar is_alias;
    uchar _pad;
    uint  sec_name_off;
    uint  sec_name_len;
};
static_assert(sizeof(SymRec) == 64, "SymRec layout");

struct DeclDataReloc {
    uint tu_id;
    uint data_off;
    uint sym_idx;
    int  addend;
};
static_assert(sizeof(DeclDataReloc) == 16, "DeclDataReloc layout");

struct FuncJob {
    uint  tu_id;
    uint  sym_idx;
    uint  func_type_id;
    uint  body_start;
    uint  body_end;
    uint  params_start;
    uint  params_count;
    uchar linkage;
    uchar is_inline;
    uchar is_variadic;
    uchar _pad;
};
static_assert(sizeof(FuncJob) == 32, "FuncJob layout");

constant uint DECL_TU_SCRATCH_BYTES = 65536u;

constant uint DECL_OVF_TYPES   = 1u << 0;
constant uint DECL_OVF_FIELDS  = 1u << 1;
constant uint DECL_OVF_PARAMS  = 1u << 2;
constant uint DECL_OVF_SYMS    = 1u << 3;
constant uint DECL_OVF_RODATA  = 1u << 4;
constant uint DECL_OVF_DATA    = 1u << 5;
constant uint DECL_OVF_DRELOCS = 1u << 6;
constant uint DECL_OVF_JOBS    = 1u << 7;
constant uint DECL_OVF_SCRATCH = 1u << 8;

constant int DECL_OK = 0;
constant int DECL_ERR_SYNTAX = 1;
constant int DECL_ERR_UNKNOWN_TYPE = 2;
constant int DECL_ERR_BAD_INIT = 3;
constant int DECL_ERR_UNSUPPORTED = 4;
constant int DECL_ERR_TOO_DEEP = 5;
constant int DECL_ERR_NOMEM = 6;

struct DeclTuSlice {
    uint type_base, type_cap;
    uint field_base, field_cap;
    uint param_base, param_cap;
    uint sym_base, sym_cap;
    uint synth_base, synth_cap;
    uint rodata_base, rodata_cap;
    uint data_base, data_cap;
    uint bss_cap;
    uint drel_base, drel_cap;
    uint job_base, job_cap;
    uint hash_base, hash_cap;
    uint num_types;
    uint num_fields;
    uint num_params;
    uint num_syms;
    uint synth_size;
    uint rodata_size;
    uint data_size;
    uint bss_size;
    uint num_data_relocs;
    uint num_func_jobs;
    int  error_code;
    uint error_tok;
    uint overflow_flags;
    uint rodata_max_align;
    uint data_max_align;
    uint bss_max_align;
    uint opts_flags;
};
static_assert(sizeof(DeclTuSlice) == 152, "DeclTuSlice layout");

// ============================================================
// FNV-1a 64-bit name hashing
// ============================================================
inline ulong decl_hash_bytes(device const uchar* p, uint len) {
    ulong h = 14695981039346656037UL;
    for (uint i = 0u; i < len; i++) {
        h ^= (ulong)p[i];
        h *= 1099511628211UL;
    }
    if (h == 0UL) h = 1UL;
    return h;
}

inline ulong decl_hash_src(device const uchar* src, uint off, uint len) {
    return decl_hash_bytes(src + off, len);
}

// ============================================================
// Pure-integer IEEE-754 helpers (NO double type in MSL)
// ============================================================
inline uint decl_clz64(ulong x) {
    if (x == 0UL) return 64u;
    uint n = 0u;
    if ((x >> 32) == 0UL) { n += 32u; x <<= 32; }
    if ((x >> 48) == 0UL) { n += 16u; x <<= 16; }
    if ((x >> 56) == 0UL) { n += 8u;  x <<= 8;  }
    if ((x >> 60) == 0UL) { n += 4u;  x <<= 4;  }
    if ((x >> 62) == 0UL) { n += 2u;  x <<= 2;  }
    if ((x >> 63) == 0UL) { n += 1u; }
    return n;
}

// Exact IEEE-754 binary64 -> binary32, round-to-nearest-even.
inline uint f64_bits_to_f32_bits(ulong d) {
    uint sign = (uint)((d >> 63) & 1UL);
    uint exp64 = (uint)((d >> 52) & 0x7FFUL);
    ulong frac64 = d & 0xFFFFFFFFFFFFFUL;
    uint sign32 = sign << 31;

    if (exp64 == 0x7FFu) {
        if (frac64 == 0UL) return sign32 | 0x7F800000u; // Inf
        // NaN: preserve sign, force quiet, keep high mantissa bits
        uint m = (uint)(frac64 >> 29);
        m |= 0x00400000u;
        return sign32 | 0x7F800000u | (m & 0x007FFFFFu);
    }
    if (exp64 == 0u) {
        // double zero or subnormal (always underflows to signed zero in f32)
        return sign32;
    }

    int e = (int)exp64 - 1023;
    ulong sig = (1UL << 52) | frac64; // 53-bit significand

    if (e > 127) {
        return sign32 | 0x7F800000u; // overflow -> Inf
    }

    if (e >= -126) {
        // Normal f32 range: keep 24 bits, drop 29
        const uint rshift = 29u;
        ulong rem = sig & ((1UL << rshift) - 1UL);
        ulong halfbit = 1UL << (rshift - 1u);
        ulong top = sig >> rshift;
        if (rem > halfbit || (rem == halfbit && ((top & 1UL) != 0UL))) top += 1UL;
        int exp32 = e + 127;
        if (top == (1UL << 24)) {
            top >>= 1;
            exp32 += 1;
        }
        if (exp32 >= 255) return sign32 | 0x7F800000u;
        return sign32 | ((uint)exp32 << 23) | (uint)(top & 0x7FFFFFUL);
    }

    // Subnormal f32 range: value = sig * 2^(e-52); unit = 2^-149
    // m = value / 2^-149 = sig * 2^(e+97)
    int shift_i = -e - 97; // e in [-150..-127] => shift in [30..53]
    if (shift_i < 0) shift_i = 0;
    uint m = 0u;
    if (shift_i >= 64) {
        m = 0u;
    } else {
        uint sh = (uint)shift_i;
        ulong top = (sh == 0u) ? sig : (sig >> sh);
        if (sh == 0u) {
            m = (uint)top;
        } else {
            ulong mask = (1UL << sh) - 1UL;
            ulong rem = sig & mask;
            ulong halfbit = 1UL << (sh - 1u);
            if (rem > halfbit || (rem == halfbit && ((top & 1UL) != 0UL))) top += 1UL;
            if (top >= (1UL << 23)) {
                // rounded up to smallest normal
                return sign32 | (1u << 23);
            }
            m = (uint)top;
        }
    }
    return sign32 | m;
}

// Exact binary32 -> binary64 bit conversion.
inline ulong f32_bits_to_f64_bits(uint f) {
    ulong sign64 = ((ulong)(f >> 31) & 1UL) << 63;
    uint exp8 = (f >> 23) & 0xFFu;
    uint frac23 = f & 0x7FFFFFu;
    if (exp8 == 0xFFu) {
        if (frac23 == 0u) return sign64 | 0x7FF0000000000000UL;
        ulong m = ((ulong)frac23) << 29;
        if (m == 0UL) m = 1UL << 51;
        return sign64 | 0x7FF0000000000000UL | m;
    }
    if (exp8 == 0u) {
        if (frac23 == 0u) return sign64;
        // Subnormal f32 -> normal f64
        ulong fr = (ulong)frac23;
        uint k = 63u - decl_clz64(fr); // msb index 0..22
        int e = (int)k - 149;
        ulong frac64 = (fr << (52u - k)) & 0xFFFFFFFFFFFFFUL;
        ulong exp64 = (ulong)(e + 1023);
        return sign64 | (exp64 << 52) | frac64;
    }
    int e = (int)exp8 - 127;
    ulong exp64 = (ulong)(e + 1023);
    return sign64 | (exp64 << 52) | (((ulong)frac23) << 29);
}

// Exact signed 64 -> binary64 (round-to-nearest-even).
inline ulong i64_to_f64_bits(long v) {
    ulong mag;
    ulong sign = 0UL;
    if (v < 0L) {
        sign = 1UL << 63;
        mag = (ulong)(-(v + 1L)) + 1UL;
    } else {
        mag = (ulong)v;
    }
    if (mag == 0UL) return sign;
    uint k = 63u - decl_clz64(mag);
    ulong exp = (ulong)((int)k + 1023);
    ulong top;
    if (k <= 52u) {
        top = mag << (52u - k);
    } else {
        uint drop = k - 52u;
        top = mag >> drop;
        ulong mask = (1UL << drop) - 1UL;
        ulong rem = mag & mask;
        ulong halfbit = 1UL << (drop - 1u);
        if (rem > halfbit || (rem == halfbit && ((top & 1UL) != 0UL))) top += 1UL;
        if (top == (1UL << 53)) {
            top >>= 1;
            exp += 1UL;
        }
    }
    return sign | (exp << 52) | (top & 0xFFFFFFFFFFFFFUL);
}

inline ulong u64_to_f64_bits(ulong v) {
    if (v == 0UL) return 0UL;
    uint k = 63u - decl_clz64(v);
    ulong exp = (ulong)((int)k + 1023);
    ulong top;
    if (k <= 52u) {
        top = v << (52u - k);
    } else {
        uint drop = k - 52u;
        top = v >> drop;
        ulong mask = (1UL << drop) - 1UL;
        ulong rem = v & mask;
        ulong halfbit = 1UL << (drop - 1u);
        if (rem > halfbit || (rem == halfbit && ((top & 1UL) != 0UL))) top += 1UL;
        if (top == (1UL << 53)) {
            top >>= 1;
            exp += 1UL;
        }
    }
    return (exp << 52) | (top & 0xFFFFFFFFFFFFFUL);
}

// Exact integer -> binary32 rounding (round-to-nearest-even, no double intermediate).
inline uint decl_u64_to_f32_bits(ulong mag, uint sign32) {
    if (mag == 0UL) return sign32;
    uint k = 63u - decl_clz64(mag);
    if (k > 127u) return sign32 | 0x7F800000u;
    ulong top;
    uint exp;
    if (k <= 23u) {
        top = mag << (23u - k);
        exp = k + 127u;
    } else {
        uint drop = k - 23u;
        top = mag >> drop;
        ulong mask = (1UL << drop) - 1UL;
        ulong rem = mag & mask;
        ulong halfbit = 1UL << (drop - 1u);
        if (rem > halfbit || (rem == halfbit && ((top & 1UL) != 0UL))) top += 1UL;
        if (top == (1UL << 24)) { top >>= 1; k += 1u; }
        exp = k + 127u;
        if (exp >= 255u) return sign32 | 0x7F800000u;
    }
    return sign32 | (exp << 23) | (uint)(top & 0x7FFFFFUL);
}

inline uint i64_to_f32_bits(long v) {
    ulong mag;
    uint sign32 = 0u;
    if (v < 0L) {
        sign32 = 0x80000000u;
        mag = (ulong)(-(v + 1L)) + 1UL;
    } else {
        mag = (ulong)v;
    }
    return decl_u64_to_f32_bits(mag, sign32);
}

inline uint u64_to_f32_bits(ulong v) {
    return decl_u64_to_f32_bits(v, 0u);
}

inline ulong f64_bits_neg(ulong d) {
    return d ^ 0x8000000000000000UL;
}

inline ulong f64_pack_round(ulong sign, int exp, ulong sig56, ulong sticky) {
    if (sig56 == 0UL) return sign << 63;
    if (exp < -1022) {
        int sh = -1022 - exp;
        if (sh >= 63) {
            sticky |= (sig56 != 0UL) ? 1UL : 0UL;
            sig56 = 0UL;
        } else {
            ulong lost_mask = (1UL << (uint)sh) - 1UL;
            if ((sig56 & lost_mask) != 0UL) sticky = 1UL;
            sig56 >>= (uint)sh;
        }
        ulong g = (sig56 >> 2) & 1UL;
        ulong r = (sig56 >> 1) & 1UL;
        ulong s = (sig56 & 1UL) | ((sticky != 0UL) ? 1UL : 0UL);
        ulong mant = sig56 >> 3;
        if (g != 0UL && (r != 0UL || s != 0UL || (mant & 1UL) != 0UL)) mant++;
        if (mant >= (1UL << 52)) {
            return (sign << 63) | (1UL << 52) | (mant & 0xFFFFFFFFFFFFFUL);
        }
        return (sign << 63) | (mant & 0xFFFFFFFFFFFFFUL);
    }
    ulong g = (sig56 >> 2) & 1UL;
    ulong r = (sig56 >> 1) & 1UL;
    ulong s = (sig56 & 1UL) | ((sticky != 0UL) ? 1UL : 0UL);
    ulong mant = sig56 >> 3;
    if (g != 0UL && (r != 0UL || s != 0UL || (mant & 1UL) != 0UL)) {
        mant++;
        if (mant >= (1UL << 53)) {
            mant >>= 1;
            exp++;
        }
    }
    if (exp >= 1024) return (sign << 63) | 0x7FF0000000000000UL;
    return (sign << 63) | ((ulong)(exp + 1023) << 52) | (mant & 0xFFFFFFFFFFFFFUL);
}

inline void f64_unpack_norm(ulong d, thread ulong* out_sign, thread int* out_exp, thread ulong* out_sig53) {
    *out_sign = (d >> 63) & 1UL;
    uint e = (uint)((d >> 52) & 0x7FFUL);
    ulong f = d & 0xFFFFFFFFFFFFFUL;
    if (e == 0u) {
        if (f == 0UL) { *out_exp = -1022; *out_sig53 = 0UL; return; }
        uint lz = (uint)clz(f);
        uint sh = lz - 11u;
        *out_sig53 = f << sh;
        *out_exp = -1022 - (int)sh;
        return;
    }
    *out_exp = (int)e - 1023;
    *out_sig53 = (1UL << 52) | f;
}

inline ulong f64_bits_add(ulong a, ulong b) {
    uint ea_raw = (uint)((a >> 52) & 0x7FFUL), eb_raw = (uint)((b >> 52) & 0x7FFUL);
    ulong fa = a & 0xFFFFFFFFFFFFFUL, fb = b & 0xFFFFFFFFFFFFFUL;
    ulong sa = (a >> 63) & 1UL, sb = (b >> 63) & 1UL;
    if ((ea_raw == 0x7FFu && fa != 0UL) || (eb_raw == 0x7FFu && fb != 0UL)) return 0x7FF8000000000000UL;
    if (ea_raw == 0x7FFu && eb_raw == 0x7FFu) return (sa == sb) ? a : 0x7FF8000000000000UL;
    if (ea_raw == 0x7FFu) return a;
    if (eb_raw == 0x7FFu) return b;
    if ((a & 0x7FFFFFFFFFFFFFFFUL) == 0UL) return ((b & 0x7FFFFFFFFFFFFFFFUL) == 0UL) ? ((sa & sb) << 63) : b;
    if ((b & 0x7FFFFFFFFFFFFFFFUL) == 0UL) return a;
    int ea, eb; ulong siga, sigb;
    f64_unpack_norm(a, &sa, &ea, &siga);
    f64_unpack_norm(b, &sb, &eb, &sigb);
    siga <<= 3; sigb <<= 3;
    if (ea < eb || (ea == eb && siga < sigb)) {
        ulong ts = sa; sa = sb; sb = ts;
        int te = ea; ea = eb; eb = te;
        ulong tg = siga; siga = sigb; sigb = tg;
    }
    int diff = ea - eb;
    ulong sticky = 0UL;
    if (diff >= 63) {
        sticky = (sigb != 0UL) ? 1UL : 0UL;
        sigb = 0UL;
    } else if (diff > 0) {
        ulong mask = (1UL << (uint)diff) - 1UL;
        if ((sigb & mask) != 0UL) sticky = 1UL;
        sigb >>= (uint)diff;
    }
    if (sa == sb) {
        ulong res = siga + sigb;
        if (res >= (1UL << 56)) {
            sticky |= (res & 1UL);
            res >>= 1;
            ea++;
        }
        return f64_pack_round(sa, ea, res, sticky);
    } else {
        ulong res = siga - sigb;
        if (sticky != 0UL) {
            res -= 1UL;
            res |= 1UL;
        }
        if (res == 0UL) return 0UL;
        uint lz = (uint)clz(res);
        if (lz > 8u) {
            uint sh = lz - 8u;
            res <<= sh;
            ea -= (int)sh;
        }
        return f64_pack_round(sa, ea, res, 0UL);
    }
}

inline ulong f64_bits_sub(ulong a, ulong b) {
    return f64_bits_add(a, f64_bits_neg(b));
}

inline ulong f64_bits_mul(ulong a, ulong b) {
    uint ea_raw = (uint)((a >> 52) & 0x7FFUL), eb_raw = (uint)((b >> 52) & 0x7FFUL);
    ulong fa = a & 0xFFFFFFFFFFFFFUL, fb = b & 0xFFFFFFFFFFFFFUL;
    ulong sr = ((a ^ b) >> 63) & 1UL;
    if ((ea_raw == 0x7FFu && fa != 0UL) || (eb_raw == 0x7FFu && fb != 0UL)) return 0x7FF8000000000000UL;
    bool az = ((a & 0x7FFFFFFFFFFFFFFFUL) == 0UL), bz = ((b & 0x7FFFFFFFFFFFFFFFUL) == 0UL);
    if ((ea_raw == 0x7FFu && bz) || (eb_raw == 0x7FFu && az)) return 0x7FF8000000000000UL;
    if (ea_raw == 0x7FFu || eb_raw == 0x7FFu) return (sr << 63) | 0x7FF0000000000000UL;
    if (az || bz) return sr << 63;
    ulong sa, sb, siga, sigb; int ea, eb;
    f64_unpack_norm(a, &sa, &ea, &siga);
    f64_unpack_norm(b, &sb, &eb, &sigb);
    ulong ma = siga << 11;
    ulong mb = sigb << 11;
    ulong hi = mulhi(ma, mb);
    ulong lo = ma * mb;
    int exp = ea + eb;
    ulong sig56, sticky;
    if ((hi & (1UL << 63)) != 0UL) {
        exp += 1;
        sig56 = hi >> 8;
        sticky = ((hi & 0xFFUL) != 0UL || lo != 0UL) ? 1UL : 0UL;
    } else {
        sig56 = hi >> 7;
        sticky = ((hi & 0x7FUL) != 0UL || lo != 0UL) ? 1UL : 0UL;
    }
    return f64_pack_round(sr, exp, sig56, sticky);
}

inline ulong f64_bits_div(ulong a, ulong b) {
    uint ea_raw = (uint)((a >> 52) & 0x7FFUL), eb_raw = (uint)((b >> 52) & 0x7FFUL);
    ulong fa = a & 0xFFFFFFFFFFFFFUL, fb = b & 0xFFFFFFFFFFFFFUL;
    ulong sr = ((a ^ b) >> 63) & 1UL;
    if ((ea_raw == 0x7FFu && fa != 0UL) || (eb_raw == 0x7FFu && fb != 0UL)) return 0x7FF8000000000000UL;
    bool az = ((a & 0x7FFFFFFFFFFFFFFFUL) == 0UL), bz = ((b & 0x7FFFFFFFFFFFFFFFUL) == 0UL);
    if ((ea_raw == 0x7FFu && eb_raw == 0x7FFu) || (az && bz)) return 0x7FF8000000000000UL;
    if (ea_raw == 0x7FFu || bz) return (sr << 63) | 0x7FF0000000000000UL;
    if (az || eb_raw == 0x7FFu) return sr << 63;
    ulong sa, sb, siga, sigb; int ea, eb;
    f64_unpack_norm(a, &sa, &ea, &siga);
    f64_unpack_norm(b, &sb, &eb, &sigb);
    int exp = ea - eb;
    if (siga < sigb) { siga <<= 1; exp--; }
    ulong q = 0UL;
    for (int i = 0; i < 56; i++) {
        q <<= 1;
        if (siga >= sigb) { siga -= sigb; q |= 1UL; }
        siga <<= 1;
    }
    ulong sticky = (siga != 0UL) ? 1UL : 0UL;
    return f64_pack_round(sr, exp, q, sticky);
}

// Truncate toward zero to signed 64-bit.
inline long f64_bits_to_i64(ulong d) {
    ulong sign = (d >> 63) & 1UL;
    uint exp = (uint)((d >> 52) & 0x7FFUL);
    ulong frac = d & 0xFFFFFFFFFFFFFUL;
    if (exp == 0x7FFu) return 0L;
    if (exp < 1023u) return 0L;
    int e = (int)exp - 1023;
    ulong sig = (1UL << 52) | frac;
    if (e >= 63) {
        return sign ? (long)0x8000000000000000UL : (long)0x7FFFFFFFFFFFFFFFUL;
    }
    ulong mag;
    if (e >= 52) {
        mag = sig << (uint)(e - 52);
    } else {
        mag = sig >> (uint)(52 - e);
    }
    if (sign) return -(long)mag;
    return (long)mag;
}

// Truncate toward zero to unsigned 64-bit.
inline ulong f64_bits_to_u64(ulong d) {
    ulong sign = (d >> 63) & 1UL;
    uint exp = (uint)((d >> 52) & 0x7FFUL);
    ulong frac = d & 0xFFFFFFFFFFFFFUL;
    if (exp == 0x7FFu) return 0UL;
    if (exp < 1023u) return 0UL;
    if (sign) return 0UL;
    int e = (int)exp - 1023;
    ulong sig = (1UL << 52) | frac;
    if (e >= 64) return 0xFFFFFFFFFFFFFFFFUL;
    if (e >= 52) return sig << (uint)(e - 52);
    return sig >> (uint)(52 - e);
}

// ============================================================
// Type helpers
// ============================================================
inline uchar ty_kind_at(device const TypeRec* types, uint tid) {
    return types[tid].kind;
}

inline void tu_init_builtin_types(device TypeRec* types) {
    for (uint i = 0u; i < TID_FIRST_CUSTOM; i++) {
        TypeRec t;
        t.align = 1u;
        t._pad0 = 0u;
        t.size = 0u;
        t.base = 0u;
        t.array_len = 0u;
        t.members_start = 0u;
        t.members_count = 0u;
        t.ptr_tid = 0xFFFFFFFFu;
        t.kind = (uchar)TY_VOID;
        t.is_unsigned = 0u;
        t.is_variadic = 0u;
        t.is_complete = 1u;
        t.is_packed = 0u;
        t.is_const = 0u;
        t.is_transparent = 0u;
        t._pad1 = 0u;
        types[i] = t;
    }
    // void: size 0, align 1, incomplete-ish but usable for pointers
    types[TID_VOID].kind = (uchar)TY_VOID;
    types[TID_VOID].size = 0u;
    types[TID_VOID].align = 1u;
    types[TID_VOID].is_complete = 0u;

    types[TID_BOOL].kind = (uchar)TY_BOOL;
    types[TID_BOOL].size = 1u;
    types[TID_BOOL].align = 1u;
    types[TID_BOOL].is_unsigned = 1u;

    types[TID_I8].kind = (uchar)TY_I8;
    types[TID_I8].size = 1u;
    types[TID_I8].align = 1u;

    types[TID_U8].kind = (uchar)TY_U8;
    types[TID_U8].size = 1u;
    types[TID_U8].align = 1u;
    types[TID_U8].is_unsigned = 1u;

    types[TID_I16].kind = (uchar)TY_I16;
    types[TID_I16].size = 2u;
    types[TID_I16].align = 2u;

    types[TID_U16].kind = (uchar)TY_U16;
    types[TID_U16].size = 2u;
    types[TID_U16].align = 2u;
    types[TID_U16].is_unsigned = 1u;

    types[TID_I32].kind = (uchar)TY_I32;
    types[TID_I32].size = 4u;
    types[TID_I32].align = 4u;

    types[TID_U32].kind = (uchar)TY_U32;
    types[TID_U32].size = 4u;
    types[TID_U32].align = 4u;
    types[TID_U32].is_unsigned = 1u;

    types[TID_I64].kind = (uchar)TY_I64;
    types[TID_I64].size = 8u;
    types[TID_I64].align = 8u;

    types[TID_U64].kind = (uchar)TY_U64;
    types[TID_U64].size = 8u;
    types[TID_U64].align = 8u;
    types[TID_U64].is_unsigned = 1u;

    types[TID_F32].kind = (uchar)TY_F32;
    types[TID_F32].size = 4u;
    types[TID_F32].align = 4u;

    types[TID_F64].kind = (uchar)TY_F64;
    types[TID_F64].size = 8u;
    types[TID_F64].align = 8u;

    // Apple ARM64 Darwin: long double is 8 bytes / align 8
    types[TID_F80].kind = (uchar)TY_F80;
    types[TID_F80].size = 8u;
    types[TID_F80].align = 8u;

    // void*
    types[TID_PTR].kind = (uchar)TY_PTR;
    types[TID_PTR].size = 8u;
    types[TID_PTR].align = 8u;
    types[TID_PTR].base = TID_VOID;

    // char*
    types[TID_CHAR_PTR].kind = (uchar)TY_PTR;
    types[TID_CHAR_PTR].size = 8u;
    types[TID_CHAR_PTR].align = 8u;
    types[TID_CHAR_PTR].base = TID_I8;

    // Apple ARM64 Darwin: __builtin_va_list is 8 bytes / align 8
    types[TID_VA_LIST].kind = (uchar)TY_VA_LIST;
    types[TID_VA_LIST].size = 8u;
    types[TID_VA_LIST].align = 8u;

    types[TID_I128].kind = (uchar)TY_I128;
    types[TID_I128].size = 16u;
    types[TID_I128].align = 16u;

    types[TID_U128].kind = (uchar)TY_U128;
    types[TID_U128].size = 16u;
    types[TID_U128].align = 16u;
    types[TID_U128].is_unsigned = 1u;
}

inline uint tu_alloc_type(DeclTuSlice* sl, device TypeRec* types, uchar kind) {
    uint id = sl->num_types;
    if (id >= sl->type_cap) {
        sl->overflow_flags |= DECL_OVF_TYPES;
        return 0u;
    }
    TypeRec t;
    t.align = 1u;
    t._pad0 = 0u;
    t.size = 0u;
    t.base = 0u;
    t.array_len = 0u;
    t.members_start = 0u;
    t.members_count = 0u;
    t.ptr_tid = 0xFFFFFFFFu;
    t.kind = kind;
    t.is_unsigned = 0u;
    t.is_variadic = 0u;
    t.is_complete = 1u;
    t.is_packed = 0u;
    t.is_const = 0u;
    t.is_transparent = 0u;
    t._pad1 = 0u;
    types[id] = t;
    sl->num_types = id + 1u;
    return id;
}

inline uint tu_make_ptr(DeclTuSlice* sl, device TypeRec* types, uint base_tid) {
    if (base_tid == TID_VOID) return TID_PTR;
    if (base_tid < sl->num_types) {
        uint cached = types[base_tid].ptr_tid;
        if (cached != 0xFFFFFFFFu && cached < sl->num_types) return cached;
    }
    uint id = tu_alloc_type(sl, types, (uchar)TY_PTR);
    if (id == 0u) return 0u;
    TypeRec t = types[id];
    t.size = 8u;
    t.align = 8u;
    t.base = base_tid;
    t.is_complete = 1u;
    t.ptr_tid = 0xFFFFFFFFu;
    types[id] = t;
    if (base_tid < sl->num_types) types[base_tid].ptr_tid = id;
    return id;
}

inline uint tu_make_array(DeclTuSlice* sl, device TypeRec* types, uint elem_tid, uint len) {
    uint id = tu_alloc_type(sl, types, (uchar)TY_ARRAY);
    if (id == 0u) return 0u;
    TypeRec et = (elem_tid < sl->num_types) ? types[elem_tid] : types[TID_I32];
    TypeRec t = types[id];
    t.base = elem_tid;
    t.array_len = len;
    t.align = et.align;
    if (len != 0u) {
        ulong sz = (ulong)et.size * (ulong)len;
        if (sz > 0xFFFFFFFFUL) {
            if (sl->error_code == DECL_OK) {
                sl->error_code = DECL_ERR_BAD_INIT;
                sl->error_tok = 0u;
            }
            t.size = 0xFFFFFFFFu;
        } else {
            t.size = (uint)sz;
        }
        t.is_complete = 1u;
    } else {
        t.size = 0u;
        t.is_complete = 0u;
    }
    types[id] = t;
    return id;
}

inline uint tu_make_func(DeclTuSlice* sl, device TypeRec* types, uint ret_tid,
                         uint params_start, uint params_count, uint is_variadic) {
    uint id = tu_alloc_type(sl, types, (uchar)TY_FUNC);
    if (id == 0u) return 0u;
    TypeRec t = types[id];
    t.base = ret_tid;
    t.members_start = params_start;
    t.members_count = params_count;
    t.is_variadic = (uchar)(is_variadic ? 1u : 0u);
    t.size = 0u;
    t.align = 1u;
    t.is_complete = 1u;
    types[id] = t;
    return id;
}

inline uint ty_is_int(device const TypeRec* types, uint tid) {
    if (tid >= 0xFFFFFFFFu) return 0u;
    uchar k = types[tid].kind;
    if (k == TY_BOOL || (k >= TY_I8 && k <= TY_U64) || k == TY_ENUM ||
        k == TY_I128 || k == TY_U128) return 1u;
    return 0u;
}

inline uint ty_is_float(device const TypeRec* types, uint tid) {
    if (tid >= 0xFFFFFFFFu) return 0u;
    uchar k = types[tid].kind;
    return (k == TY_F32 || k == TY_F64 || k == TY_F80) ? 1u : 0u;
}

inline uint ty_is_arith(device const TypeRec* types, uint tid) {
    return (ty_is_int(types, tid) != 0u || ty_is_float(types, tid) != 0u) ? 1u : 0u;
}

inline uint ty_is_ptr(device const TypeRec* types, uint tid) {
    if (tid >= 0xFFFFFFFFu) return 0u;
    return (types[tid].kind == TY_PTR) ? 1u : 0u;
}

inline uint ty_is_scalar(device const TypeRec* types, uint tid) {
    if (tid >= 0xFFFFFFFFu) return 0u;
    uchar k = types[tid].kind;
    if (ty_is_arith(types, tid) != 0u) return 1u;
    if (k == TY_PTR || k == TY_VA_LIST) return 1u;
    return 0u;
}

inline uint ty_is_agg(device const TypeRec* types, uint tid) {
    if (tid >= 0xFFFFFFFFu) return 0u;
    uchar k = types[tid].kind;
    return (k == TY_STRUCT || k == TY_UNION || k == TY_ARRAY) ? 1u : 0u;
}

inline uint ty_int_promote(device const TypeRec* types, uint tid) {
    if (tid >= 0xFFFFFFFFu) return TID_I32;
    TypeRec tr = types[tid];
    uchar k = tr.kind;
    switch (k) {
        case TY_BOOL:
        case TY_I8:
        case TY_U8:
        case TY_I16:
        case TY_U16:
            return TID_I32;
        case TY_ENUM:
            if (tr.size >= 8u) return tr.is_unsigned ? TID_U64 : TID_I64;
            return tr.is_unsigned ? TID_U32 : TID_I32;
        case TY_I32: return TID_I32;
        case TY_U32: return TID_U32;
        case TY_I64: return TID_I64;
        case TY_U64: return TID_U64;
        case TY_I128: return TID_I128;
        case TY_U128: return TID_U128;
        default:
            return tid;
    }
}

inline uint decl_kind_to_builtin_tid(uchar k, uchar is_unsigned) {
    switch (k) {
        case TY_VOID: return TID_VOID;
        case TY_BOOL: return TID_BOOL;
        case TY_I8: return TID_I8;
        case TY_U8: return TID_U8;
        case TY_I16: return TID_I16;
        case TY_U16: return TID_U16;
        case TY_I32: return TID_I32;
        case TY_U32: return TID_U32;
        case TY_I64: return TID_I64;
        case TY_U64: return TID_U64;
        case TY_F32: return TID_F32;
        case TY_F64: return TID_F64;
        case TY_F80: return TID_F80;
        case TY_I128: return TID_I128;
        case TY_U128: return TID_U128;
        default: return is_unsigned ? TID_U64 : TID_I64;
    }
}

inline int decl_int_rank(uchar k) {
    switch (k) {
        case TY_BOOL: return 0;
        case TY_I8: case TY_U8: return 1;
        case TY_I16: case TY_U16: return 2;
        case TY_I32: case TY_U32: case TY_ENUM: return 3;
        case TY_I64: case TY_U64: return 4;
        case TY_I128: case TY_U128: return 5;
        default: return 0;
    }
}

inline uint ty_usual_arith(DeclTuSlice* sl, device TypeRec* types, uint a, uint b) {
    if (a >= sl->num_types) return TID_I32;
    if (b >= sl->num_types) return TID_I32;
    TypeRec ta = types[a];
    TypeRec tb = types[b];
    uint fa = ty_is_float(types, a);
    uint fb = ty_is_float(types, b);
    if (fa != 0u || fb != 0u) {
        if ((fa && ta.kind == TY_F80) || (fb && tb.kind == TY_F80)) return TID_F80;
        if ((fa && ta.kind == TY_F64) || (fb && tb.kind == TY_F64)) return TID_F64;
        if ((fa && ta.kind == TY_F32) || (fb && tb.kind == TY_F32)) return TID_F32;
        // fallthrough if malformed
    }
    uint pa = ty_int_promote(types, a);
    uint pb = ty_int_promote(types, b);
    if (pa == pb) return pa;
    TypeRec tpa = types[pa];
    TypeRec tpb = types[pb];
    uchar ka = tpa.kind;
    uchar kb = tpb.kind;
    int ra = decl_int_rank(ka);
    int rb = decl_int_rank(kb);
    uchar ua = tpa.is_unsigned;
    uchar ub = tpb.is_unsigned;
    if (ua == ub) {
        return (ra >= rb) ? pa : pb;
    }
    uint uu = ua ? pa : pb;
    uint ss = ua ? pb : pa;
    int ru = ua ? ra : rb;
    int rs = ua ? rb : ra;
    TypeRec tu = ua ? tpa : tpb;
    if (ru >= rs) return uu;
    // signed rank higher: can it represent all unsigned values?
    if (tu.size < types[ss].size || tu.size == 8u || tu.size == 16u) {
        // signed 64 can represent u32; signed 128 can represent u64
        // If signed size > unsigned size, pick signed type
        if (types[ss].size > tu.size) return ss;
    }
    // convert signed type to unsigned version of same rank
    return decl_kind_to_builtin_tid(tu.kind, 1u);
}

inline uint ty_decay(DeclTuSlice* sl, device TypeRec* types, uint tid) {
    if (tid >= sl->num_types) return tid;
    uchar k = types[tid].kind;
    if (k == TY_ARRAY) return tu_make_ptr(sl, types, types[tid].base);
    if (k == TY_FUNC) return tu_make_ptr(sl, types, tid);
    return tid;
}

// ============================================================
// Iterative field lookup (nested anonymous structs/unions)
// ============================================================
inline uint decl_name_eq(device const uchar* src, uint off_a, uint len_a,
                         device const uchar* src_b, uint off_b, uint len_b) {
    (void)src;
    (void)src_b;
    if (len_a != len_b) return 0u;
    for (uint i = 0u; i < len_a; i++) {
        if (src[off_a + i] != src[off_b + i]) return 0u;
    }
    return 1u;
}

// Finds a field (possibly inside nested anonymous structs/unions).
// Returns: 0 not found, 1 found. out_off = accumulated byte offset,
// out_field = local field index within its containing aggregate,
// out_top_idx = top-level field index in the root aggregate.
inline uint tu_find_field(device const TypeRec* types, device const FieldRec* fields,
                          uint root_tid, ulong nhash,
                          device const uchar* src, uint name_off, uint name_len,
                          thread uint* out_off, thread uint* out_field, thread uint* out_top_idx) {
    uint st_tid[16];
    uint st_base[16];
    uint st_pos[16];
    uint st_end[16];
    uint st_top[16];
    int sp = 1;
    st_tid[0] = root_tid;
    st_base[0] = 0u;
    st_pos[0] = 0u;
    st_end[0] = 0u;
    st_top[0] = 0u;
    if (root_tid >= 0xFFFFFFFFu) return 0u;
    TypeRec rt = types[root_tid];
    if (rt.kind != TY_STRUCT && rt.kind != TY_UNION) return 0u;
    st_pos[0] = rt.members_start;
    st_end[0] = rt.members_start + rt.members_count;

    while (sp > 0) {
        int lv = sp - 1;
        if (st_pos[lv] >= st_end[lv]) {
            sp--;
            continue;
        }
        uint fi = st_pos[lv];
        st_pos[lv] = fi + 1u;
        FieldRec f = fields[fi];
        uint is_top = (lv == 0) ? 1u : 0u;
        uint top_idx = is_top ? (fi - types[st_tid[0]].members_start) : st_top[lv];
        if (f.name_len != 0u && f.name_hash == nhash) {
            if (decl_name_eq(src, f.name_off, f.name_len, src, name_off, name_len) != 0u) {
                if (out_off) *out_off = st_base[lv] + f.offset;
                if (out_field) *out_field = fi;
                if (out_top_idx) *out_top_idx = top_idx;
                return 1u;
            }
        }
        if (f.is_anon != 0u) {
            TypeRec ft = types[f.type_id];
            if ((ft.kind == TY_STRUCT || ft.kind == TY_UNION) && sp < 16) {
                st_tid[sp] = f.type_id;
                st_base[sp] = st_base[lv] + f.offset;
                st_pos[sp] = ft.members_start;
                st_end[sp] = ft.members_start + ft.members_count;
                st_top[sp] = top_idx;
                sp++;
            }
        }
    }
    return 0u;
}

// ============================================================
// Iterative AAPCS64 / Darwin ARM64 aggregate classifier
// Bounded explicit-postorder summary (ZERO recursion).
// ============================================================
struct AggSummary {
    uint ok;
    uint hkind;   // 1 = f32, 2 = f64/f80
    uint count;
};

struct AggFrame {
    uint  tid;
    uint  size;
    uint  idx;
    uint  end;
    uint  hkind;
    uint  count;
    uint  child_tid;
    uint  child_off;
    uchar fkind;    // 0 = struct, 1 = union, 2 = array
    uchar waiting;
    uchar ok;
    uchar started;
};

inline void agg_frame_init(device const TypeRec* types, AggFrame* f, uint tid) {
    TypeRec t = types[tid];
    f->tid = tid;
    f->size = t.size;
    f->idx = 0u;
    f->end = 0u;
    f->hkind = 0u;
    f->count = 0u;
    f->child_tid = 0xFFFFFFFFu;
    f->child_off = 0u;
    f->waiting = 0u;
    f->ok = 1u;
    f->started = 0u;
    uchar k = t.kind;
    if (k == (uchar)TY_STRUCT) {
        f->fkind = 0u;
        f->idx = t.members_start;
        f->end = t.members_start + t.members_count;
    } else if (k == (uchar)TY_UNION) {
        f->fkind = 1u;
        f->idx = t.members_start;
        f->end = t.members_start + t.members_count;
    } else if (k == (uchar)TY_ARRAY) {
        f->fkind = 2u;
        f->idx = t.array_len;
        f->end = 0u;
        f->child_tid = t.base;
    } else {
        f->fkind = 3u;
        f->ok = 0u;
    }
}

inline void agg_frame_apply(AggFrame* f, AggSummary ch) {
    if (f->waiting == 0u) return;
    f->waiting = 0u;
    if (ch.ok == 0u || ch.hkind == 0u || ch.count == 0u) { f->ok = 0u; return; }
    uint elem = (ch.hkind == 1u) ? 4u : 8u;
    if (f->fkind == 0u) {
        if (f->hkind == 0u) f->hkind = ch.hkind;
        else if (f->hkind != ch.hkind) { f->ok = 0u; return; }
        if ((ulong)f->child_off != (ulong)f->count * (ulong)elem) { f->ok = 0u; return; }
        ulong nc = (ulong)f->count + (ulong)ch.count;
        if (nc > 4UL) { f->ok = 0u; return; }
        f->count = (uint)nc;
    } else if (f->fkind == 1u) {
        if (f->child_off != 0u) { f->ok = 0u; return; }
        if (f->hkind == 0u) f->hkind = ch.hkind;
        else if (f->hkind != ch.hkind) { f->ok = 0u; return; }
        if (ch.count > f->count) f->count = ch.count;
        if (f->count > 4u) { f->ok = 0u; return; }
    } else if (f->fkind == 2u) {
        if (f->hkind == 0u) f->hkind = ch.hkind;
        else if (f->hkind != ch.hkind) { f->ok = 0u; return; }
        ulong len = (ulong)f->idx;
        ulong nc = len * (ulong)ch.count;
        if (nc == 0UL || nc > 4UL) { f->ok = 0u; return; }
        f->count = (uint)nc;
    } else {
        f->ok = 0u;
    }
}

inline Arm64AggClass classify_arm64_agg(device const TypeRec* types,
                                        device const FieldRec* fields,
                                        uint root_tid) {
    Arm64AggClass res;
    res.kind = (uchar)A64_AGG_NONE;
    res.count = 0u;
    res._pad0 = 0u;
    if (root_tid >= 0xFFFFFFFFu) return res;
    TypeRec root = types[root_tid];
    uchar rk = root.kind;
    if (rk != (uchar)TY_STRUCT && rk != (uchar)TY_UNION) return res;
    if (root.size == 0u) return res;

    AggFrame st[48];
    int sp = 0;
    agg_frame_init(types, &st[sp], root_tid);
    sp = 1;
    AggSummary pending;
    pending.ok = 0u; pending.hkind = 0u; pending.count = 0u;
    bool have_pending = false;
    AggSummary root_sum;
    root_sum.ok = 0u; root_sum.hkind = 0u; root_sum.count = 0u;
    bool done = false;

    while (sp > 0 && !done) {
        AggFrame* f = &st[sp - 1];
        if (have_pending) {
            have_pending = false;
            if (f->waiting != 0u) agg_frame_apply(f, pending);
        }
        if (f->waiting != 0u) continue;

        if (f->fkind == 2u) {
            if (f->started == 0u) {
                f->started = 1u;
                ulong len = (ulong)f->idx;
                uint bt = f->child_tid;
                if (len == 0UL || bt >= 0xFFFFFFFFu) {
                    f->ok = 0u;
                } else {
                    TypeRec et = types[bt];
                    if (et.size == 0u) {
                        f->ok = 0u;
                    } else if (et.kind == (uchar)TY_F32 || et.kind == (uchar)TY_F64 ||
                               et.kind == (uchar)TY_F80) {
                        AggSummary ch;
                        ch.ok = 1u;
                        ch.hkind = (et.kind == (uchar)TY_F32) ? 1u : 2u;
                        ch.count = 1u;
                        f->waiting = 1u;
                        f->child_off = 0u;
                        agg_frame_apply(f, ch);
                    } else if (et.kind == (uchar)TY_STRUCT || et.kind == (uchar)TY_UNION ||
                               et.kind == (uchar)TY_ARRAY) {
                        if (sp >= 48) {
                            f->ok = 0u;
                        } else {
                            f->waiting = 1u;
                            agg_frame_init(types, &st[sp], bt);
                            sp++;
                            continue;
                        }
                    } else {
                        f->ok = 0u;
                    }
                }
            }
            AggSummary out;
            out.ok = 0u; out.hkind = 0u; out.count = 0u;
            uint elem = (f->hkind == 1u) ? 4u : 8u;
            if (f->ok != 0u && f->hkind != 0u && f->count >= 1u && f->count <= 4u &&
                f->size == f->count * elem) {
                out.ok = 1u; out.hkind = f->hkind; out.count = f->count;
            }
            sp--;
            if (sp == 0) { root_sum = out; done = true; }
            else { pending = out; have_pending = true; }
            continue;
        }

        if (f->fkind == 0u || f->fkind == 1u) {
            if (f->ok != 0u) {
                bool pushed = false;
                while (f->idx < f->end) {
                    FieldRec fd = fields[f->idx];
                    if (fd.bit_width == 0u && fd.name_len == 0u && fd.is_anon == 0u) {
                        f->idx++; continue;
                    }
                    if (fd.bit_width != 0u) { f->ok = 0u; break; }
                    if (fd.name_len == 0u && fd.is_anon == 0u) { f->idx++; continue; }
                    uint ctid = fd.type_id;
                    if (ctid >= 0xFFFFFFFFu) { f->ok = 0u; break; }
                    TypeRec ct = types[ctid];
                    if (ct.size == 0u) { f->idx++; continue; }
                    f->idx++;
                    f->child_tid = ctid;
                    f->child_off = fd.offset;
                    if (ct.kind == (uchar)TY_F32 || ct.kind == (uchar)TY_F64 ||
                        ct.kind == (uchar)TY_F80) {
                        AggSummary ch;
                        ch.ok = 1u;
                        ch.hkind = (ct.kind == (uchar)TY_F32) ? 1u : 2u;
                        ch.count = 1u;
                        f->waiting = 1u;
                        agg_frame_apply(f, ch);
                        if (f->ok == 0u) break;
                        continue;
                    }
                    if (ct.kind == (uchar)TY_STRUCT || ct.kind == (uchar)TY_UNION ||
                        ct.kind == (uchar)TY_ARRAY) {
                        if (sp >= 48) { f->ok = 0u; break; }
                        f->waiting = 1u;
                        agg_frame_init(types, &st[sp], ctid);
                        sp++;
                        pushed = true;
                        break;
                    }
                    f->ok = 0u;
                    break;
                }
                if (pushed) continue;
            }
        }

        // finish struct / union (or malformed frame)
        AggSummary out;
        out.ok = 0u; out.hkind = 0u; out.count = 0u;
        uint elem = (f->hkind == 1u) ? 4u : 8u;
        if (f->ok != 0u && f->hkind != 0u && f->count >= 1u && f->count <= 4u &&
            f->size == f->count * elem) {
            out.ok = 1u; out.hkind = f->hkind; out.count = f->count;
        }
        sp--;
        if (sp == 0) { root_sum = out; done = true; }
        else { pending = out; have_pending = true; }
    }

    if (done && root_sum.ok != 0u) {
        res.kind = (uchar)((root_sum.hkind == 1u) ? A64_AGG_HFA_F32 : A64_AGG_HFA_F64);
        res.count = (uchar)root_sum.count;
        return res;
    }
    if (root.size <= 16u) {
        res.kind = (uchar)A64_AGG_GPR;
        res.count = (root.size > 8u) ? 2u : 1u;
    } else {
        res.kind = (uchar)A64_AGG_INDIRECT;
        res.count = 0u;
    }
    return res;
}

// ============================================================
// Iterative type compatibility (explicit stack depth 16)
// ============================================================
inline uint ty_are_compatible(device const TypeRec* types,
                              device const FuncParamRec* params,
                              uint a, uint b) {
    if (a == b) return 1u;
    if (a >= 0xFFFFFFFFu || b >= 0xFFFFFFFFu) return 0u;
    uint sa[16];
    uint sb[16];
    int sp = 1;
    sa[0] = a;
    sb[0] = b;
    while (sp > 0) {
        sp--;
        uint x = sa[sp];
        uint y = sb[sp];
        if (x == y) continue;
        if (x >= 0xFFFFFFFFu || y >= 0xFFFFFFFFu) return 0u;
        TypeRec tx = types[x];
        TypeRec ty = types[y];
        if (tx.kind != ty.kind) return 0u;
        uchar k = tx.kind;
        if (k == TY_STRUCT || k == TY_UNION || k == TY_ENUM) {
            return 0u; // nominal types within a TU
        } else if (k == TY_PTR) {
            if (sp >= 16) return 0u;
            sa[sp] = tx.base; sb[sp] = ty.base; sp++;
        } else if (k == TY_ARRAY) {
            if (tx.array_len != ty.array_len) return 0u;
            if (sp >= 16) return 0u;
            sa[sp] = tx.base; sb[sp] = ty.base; sp++;
        } else if (k == TY_FUNC) {
            if (tx.is_variadic != ty.is_variadic) return 0u;
            if (tx.members_count != ty.members_count) return 0u;
            if (sp >= 16) return 0u;
            sa[sp] = tx.base; sb[sp] = ty.base; sp++;
            for (uint i = 0u; i < tx.members_count; i++) {
                if (sp >= 16) return 0u;
                sa[sp] = params[tx.members_start + i].type_id;
                sb[sp] = params[ty.members_start + i].type_id;
                sp++;
            }
        } else {
            if (tx.size != ty.size) return 0u;
            if (tx.is_unsigned != ty.is_unsigned) return 0u;
        }
    }
    return 1u;
}

// ============================================================
// Hash tables (per-TU power-of-2 chaining)
// ============================================================
inline int tu_find_sym(device const SymRec* syms,
                       device const int32_t* sym_hash_tu, uint hash_cap,
                       ulong h, device const uchar* src, uint name_off, uint name_len) {
    uint mask = hash_cap - 1u;
    if (hash_cap == 0u) return -1;
    int idx = sym_hash_tu[h & mask];
    uint guard = 0u;
    while (idx >= 0 && guard <= hash_cap) {
        guard++;
        SymRec s = syms[idx];
        if (s.is_synth_name == 0u && s.name_hash == h && s.name_len == name_len) {
            uint ok = 1u;
            for (uint i = 0u; i < name_len; i++) {
                if (src[s.name_off + i] != src[name_off + i]) { ok = 0u; break; }
            }
            if (ok != 0u) return idx;
        }
        idx = s.next_hash;
    }
    return -1;
}

// Inserts a new symbol record (no dedup). Returns local sym index or UINT_MAX.
inline uint tu_insert_sym(DeclTuSlice* sl, device SymRec* syms,
                          device int32_t* hash_tu, uint hash_cap,
                          ulong h, SymRec rec) {
    uint idx = sl->num_syms;
    if (idx >= sl->sym_cap) {
        sl->overflow_flags |= DECL_OVF_SYMS;
        return 0xFFFFFFFFu;
    }
    uint mask = hash_cap - 1u;
    int prev = (hash_cap != 0u) ? hash_tu[h & mask] : -1;
    rec.name_hash = h;
    rec.next_hash = prev;
    syms[idx] = rec;
    if (hash_cap != 0u) hash_tu[h & mask] = (int)idx;
    sl->num_syms = idx + 1u;
    return idx;
}

inline uint tu_find_typedef_tid(device const SymRec* syms,
                                device const int32_t* sym_hash_tu, uint hash_cap,
                                ulong h, device const uchar* src, uint name_off, uint name_len) {
    int idx = tu_find_sym(syms, sym_hash_tu, hash_cap, h, src, name_off, name_len);
    if (idx < 0) return 0xFFFFFFFFu;
    SymRec s = syms[idx];
    if (s.kind == (uchar)SYM_TYPEDEF) return s.type_id;
    return 0xFFFFFFFFu;
}

inline uint tu_find_tag_tid(device const SymRec* syms,
                            device const int32_t* tag_hash_tu, uint hash_cap,
                            ulong h, device const uchar* src, uint name_off, uint name_len) {
    if (hash_cap == 0u) return 0xFFFFFFFFu;
    uint mask = hash_cap - 1u;
    int idx = tag_hash_tu[h & mask];
    uint guard = 0u;
    while (idx >= 0 && guard <= hash_cap) {
        guard++;
        SymRec s = syms[idx];
        if (s.is_synth_name == 0u && s.name_hash == h && s.name_len == name_len) {
            uint ok = 1u;
            for (uint i = 0u; i < name_len; i++) {
                if (src[s.name_off + i] != src[name_off + i]) { ok = 0u; break; }
            }
            if (ok != 0u && s.kind == (uchar)SYM_TAG) return s.type_id;
        }
        idx = s.next_hash;
    }
    return 0xFFFFFFFFu;
}

inline uint tu_insert_tag(DeclTuSlice* sl, device SymRec* syms,
                          device int32_t* tag_hash_tu, uint hash_cap,
                          ulong h, uint type_id, device const uchar* src, uint name_off, uint name_len) {
    uint idx = sl->num_syms;
    if (idx >= sl->sym_cap) {
        sl->overflow_flags |= DECL_OVF_SYMS;
        return 0xFFFFFFFFu;
    }
    uint mask = hash_cap - 1u;
    int prev = (hash_cap != 0u) ? tag_hash_tu[h & mask] : -1;
    SymRec rec;
    rec.name_hash = h;
    rec.val = 0;
    rec.name_off = name_off;
    rec.name_len = name_len;
    rec.type_id = type_id;
    rec.next_hash = prev;
    rec.func_job_idx = 0xFFFFFFFFu;
    rec.asm_name_off = 0u;
    rec.asm_name_len = 0u;
    rec.kind = (uchar)SYM_TAG;
    rec.linkage = (uchar)LINK_LOCAL;
    rec.section = (uchar)SEC_UNDEF;
    rec.is_defined = 0u;
    rec.is_referenced = 0u;
    rec.is_weak = 0u;
    rec.is_synth_name = 0u;
    rec.is_tentative = 0u;
    rec.align = 0u;
    rec.is_alias = 0u;
    rec._pad = 0u;
    rec.sec_name_off = 0u;
    rec.sec_name_len = 0u;
    (void)src;
    syms[idx] = rec;
    if (hash_cap != 0u) tag_hash_tu[h & mask] = (int)idx;
    sl->num_syms = idx + 1u;
    return idx;
}

// Spec-compatible aliases for the per-TU hash table operations.
inline uint tu_add_sym(DeclTuSlice* sl, device SymRec* syms,
                       device int32_t* sym_hash_tu, uint hash_cap,
                       ulong h, SymRec rec) {
    return tu_insert_sym(sl, syms, sym_hash_tu, hash_cap, h, rec);
}

inline uint tu_lookup_typedef_tid(device const SymRec* syms,
                                  device const int32_t* sym_hash_tu, uint hash_cap,
                                  ulong h, device const uchar* src, uint name_off, uint name_len) {
    return tu_find_typedef_tid(syms, sym_hash_tu, hash_cap, h, src, name_off, name_len);
}

inline uint tu_lookup_tag_tid(device const SymRec* syms,
                              device const int32_t* tag_hash_tu, uint hash_cap,
                              ulong h, device const uchar* src, uint name_off, uint name_len) {
    return tu_find_tag_tid(syms, tag_hash_tu, hash_cap, h, src, name_off, name_len);
}

// ============================================================
// Aligned arena allocators with overflow flags
// ============================================================
inline uint decl_align_up(uint v, uint a) {
    if (a <= 1u) return v;
    uint rem = v % a;
    return (rem == 0u) ? v : (v + (a - rem));
}

inline uint tu_rodata_alloc(DeclTuSlice* sl, device uchar* rodata_tu, uint len, uint align) {
    if (align == 0u) align = 1u;
    if (align > sl->rodata_max_align) sl->rodata_max_align = align;
    uint off = decl_align_up(sl->rodata_size, align);
    ulong end = (ulong)off + (ulong)len;
    if (end > (ulong)sl->rodata_cap || end > 0xFFFFFFFFUL) {
        sl->overflow_flags |= DECL_OVF_RODATA;
        return 0xFFFFFFFFu;
    }
    for (uint i = sl->rodata_size; i < (uint)end; i++) rodata_tu[i] = 0u;
    sl->rodata_size = (uint)end;
    return off;
}

inline void tu_data_ensure(DeclTuSlice* sl, device uchar* data_tu, uint off, uint len) {
    ulong end = (ulong)off + (ulong)len;
    if (end > (ulong)sl->data_cap || end > 0xFFFFFFFFUL) {
        sl->overflow_flags |= DECL_OVF_DATA;
        return;
    }
    if ((uint)end > sl->data_size) {
        for (uint i = sl->data_size; i < (uint)end; i++) data_tu[i] = 0u;
        sl->data_size = (uint)end;
    }
}

inline uint tu_data_alloc(DeclTuSlice* sl, device uchar* data_tu, uint len, uint align) {
    if (align == 0u) align = 1u;
    if (align > sl->data_max_align) sl->data_max_align = align;
    uint off = decl_align_up(sl->data_size, align);
    tu_data_ensure(sl, data_tu, off, len);
    return off;
}

inline uint tu_bss_alloc(DeclTuSlice* sl, uint len, uint align) {
    if (align == 0u) align = 1u;
    if (align > sl->bss_max_align) sl->bss_max_align = align;
    uint off = decl_align_up(sl->bss_size, align);
    ulong end = (ulong)off + (ulong)len;
    if (end > (ulong)sl->bss_cap || end > 0xFFFFFFFFUL) {
        sl->overflow_flags |= DECL_OVF_DATA;
        return 0u;
    }
    sl->bss_size = (uint)end;
    return off;
}

inline void decl_data_w8(DeclTuSlice* sl, device uchar* data_tu, uint off, uint v) {
    if (off >= sl->data_cap) { sl->overflow_flags |= DECL_OVF_DATA; return; }
    tu_data_ensure(sl, data_tu, off, 1u);
    if (off < sl->data_cap) data_tu[off] = (uchar)(v & 0xFFu);
}

inline void decl_data_w16(DeclTuSlice* sl, device uchar* data_tu, uint off, uint v) {
    decl_data_w8(sl, data_tu, off, v);
    decl_data_w8(sl, data_tu, off + 1u, v >> 8);
}

inline void decl_data_w32(DeclTuSlice* sl, device uchar* data_tu, uint off, uint v) {
    decl_data_w16(sl, data_tu, off, v);
    decl_data_w16(sl, data_tu, off + 2u, v >> 16);
}

inline void decl_data_w64(DeclTuSlice* sl, device uchar* data_tu, uint off, ulong v) {
    decl_data_w32(sl, data_tu, off, (uint)(v & 0xFFFFFFFFUL));
    decl_data_w32(sl, data_tu, off + 4u, (uint)(v >> 32));
}

inline void decl_data_write_bits(DeclTuSlice* sl, device uchar* data_tu,
                                 uint bit_pos, uint width, ulong value) {
    if (width == 0u) return;
    if (width > 64u) width = 64u;
    for (uint i = 0u; i < width; i++) {
        uint bit = (uint)((value >> i) & 1UL);
        uint bp = bit_pos + i;
        uint byte_off = bp >> 3;
        uint bit_in = bp & 7u;
        if (byte_off >= sl->data_cap) { sl->overflow_flags |= DECL_OVF_DATA; continue; }
        tu_data_ensure(sl, data_tu, byte_off, 1u);
        if (byte_off < sl->data_cap) {
            uchar mask = (uchar)(1u << bit_in);
            if (bit != 0u) data_tu[byte_off] |= mask;
            else data_tu[byte_off] &= (uchar)(~mask);
        }
    }
}

// ============================================================
// C string literal decoder (escapes + byte output)
// ============================================================
inline int decl_hex_val(uchar c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

// Decodes the contents of one TK_STR token (including surrounding quotes,
// with optional leading L/u/U prefix) into bytes. Returns decoded byte count;
// if dst is non-null writes at most cap bytes and stores written count.
inline uint decl_decode_str_token(device const uchar* src, uint tok_off, uint tok_len,
                                  device uchar* dst, uint cap, thread uint* out_written) {
    uint i = 0u;
    while (i < tok_len && src[tok_off + i] != '"') i++;
    uint start = tok_off + i + 1u;
    uint end = tok_off + tok_len;
    if (end > start && src[end - 1u] == '"') end--;
    uint written = 0u;
    uint p = start;
    while (p < end) {
        int v;
        uchar c = src[p++];
        if (c == '\\' && p < end) {
            uchar e = src[p++];
            switch (e) {
                case 'a': v = 7; break;
                case 'b': v = 8; break;
                case 'f': v = 12; break;
                case 'n': v = 10; break;
                case 'r': v = 13; break;
                case 't': v = 9; break;
                case 'v': v = 11; break;
                case '\\': v = 92; break;
                case '\'': v = 39; break;
                case '"': v = 34; break;
                case '?': v = 63; break;
                case 'e': v = 27; break;
                case 'x': {
                    int val = 0;
                    int digits = 0;
                    while (p < end) {
                        int hv = decl_hex_val(src[p]);
                        if (hv < 0) break;
                        val = (val << 4) | hv;
                        p++;
                        digits++;
                        if (digits > 16) break;
                    }
                    v = val & 0xFF;
                    break;
                }
                default:
                    if (e >= '0' && e <= '7') {
                        int val = (int)(e - '0');
                        for (int k = 0; k < 2 && p < end; k++) {
                            uchar o = src[p];
                            if (o < '0' || o > '7') break;
                            val = (val << 3) | (int)(o - '0');
                            p++;
                        }
                        v = val & 0xFF;
                    } else {
                        v = (int)e;
                    }
                    break;
            }
        } else {
            v = (int)c;
        }
        if (dst != 0 && written < cap) dst[written] = (uchar)(v & 0xFF);
        written++;
    }
    if (out_written) *out_written = (written < cap) ? written : cap;
    return written;
}

#endif // DECL_COMMON_METAL
