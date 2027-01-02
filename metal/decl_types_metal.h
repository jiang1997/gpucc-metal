#pragma once

#include <stdint.h>
#include <stddef.h>

// ============================================================
// Shared C++/MSL Type & Declaration Pass Types (Phase 3B)
// ============================================================
// Mirrored byte-for-byte in decl_common.metal. All padding is explicit
// so C++ (Apple Silicon arm64 LP64) and MSL agree.

enum TypeKind : uint8_t {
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

enum BuiltinTypeId : uint32_t {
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

// Apple ARM64 (Darwin LP64 / AAPCS64) aggregate classification.
enum Arm64AggKind : uint8_t {
    A64_AGG_NONE = 0,      // size 0
    A64_AGG_HFA_F32 = 1,   // 1..4 homogeneous floats
    A64_AGG_HFA_F64 = 2,   // 1..4 homogeneous doubles / long doubles
    A64_AGG_GPR = 3,       // size <= 16B, non-HFA
    A64_AGG_INDIRECT = 4   // size > 16B
};

struct Arm64AggClass {
    uint8_t  kind;
    uint8_t  count;
    uint16_t _pad0;
};
static_assert(sizeof(Arm64AggClass) == 4, "Arm64AggClass layout mismatch");

struct TypeRec {
    uint16_t align;          // offset 0
    uint16_t _pad0;          // offset 2
    uint32_t size;           // offset 4
    uint32_t base;           // offset 8  (pointee / element / return type, TU-local)
    uint32_t array_len;      // offset 12
    uint32_t members_start;  // offset 16 (field or param slice start, TU-local)
    uint32_t members_count;  // offset 20
    uint32_t ptr_tid;        // offset 24 (cached pointer-to-this TID or UINT32_MAX)
    uint8_t  kind;           // offset 28
    uint8_t  is_unsigned;    // offset 29
    uint8_t  is_variadic;    // offset 30
    uint8_t  is_complete;    // offset 31
    uint8_t  is_packed;      // offset 32
    uint8_t  is_const;       // offset 33
    uint8_t  is_transparent; // offset 34 (__attribute__((transparent_union)))
    uint8_t  _pad1;          // offset 35
};
static_assert(sizeof(TypeRec) == 36, "TypeRec layout mismatch");
static_assert(offsetof(TypeRec, size) == 4, "TypeRec size offset");
static_assert(offsetof(TypeRec, base) == 8, "TypeRec base offset");
static_assert(offsetof(TypeRec, array_len) == 12, "TypeRec array_len offset");
static_assert(offsetof(TypeRec, members_start) == 16, "TypeRec members_start offset");
static_assert(offsetof(TypeRec, members_count) == 20, "TypeRec members_count offset");
static_assert(offsetof(TypeRec, ptr_tid) == 24, "TypeRec ptr_tid offset");
static_assert(offsetof(TypeRec, kind) == 28, "TypeRec kind offset");

struct FieldRec {
    uint64_t name_hash;      // offset 0
    uint32_t name_off;       // offset 8
    uint32_t name_len;       // offset 12
    uint32_t type_id;        // offset 16 (TU-local type id)
    uint32_t offset;         // offset 20 (byte offset)
    uint8_t  bit_offset;     // offset 24
    uint8_t  bit_width;      // offset 25 (0 = normal)
    uint8_t  is_anon;        // offset 26
    uint8_t  _pad;           // offset 27
};
static_assert(sizeof(FieldRec) == 32, "FieldRec layout mismatch");

struct FuncParamRec {
    uint64_t name_hash;      // offset 0
    uint32_t name_off;       // offset 8
    uint32_t name_len;       // offset 12
    uint32_t type_id;        // offset 16 (TU-local type id)
    uint32_t _pad;           // offset 20
};
static_assert(sizeof(FuncParamRec) == 24, "FuncParamRec layout mismatch");

enum SymKind : uint8_t {
    SYM_VAR = 0,
    SYM_FUNC = 1,
    SYM_TYPEDEF = 2,
    SYM_ENUMVAL = 3,
    SYM_TAG = 4
};

enum SymLinkage : uint8_t {
    LINK_EXTERN = 0,
    LINK_GLOBAL = 1,
    LINK_STATIC = 2,
    LINK_LOCAL = 3
};

enum SymSection : uint8_t {
    SEC_UNDEF = 0,
    SEC_TEXT = 1,
    SEC_CONST = 2,
    SEC_DATA = 3,
    SEC_BSS = 4
};

struct SymRec {
    uint64_t name_hash;      // offset 0
    int64_t  val;            // offset 8 (enum value or section byte offset)
    uint32_t name_off;       // offset 16
    uint32_t name_len;       // offset 20
    uint32_t type_id;        // offset 24 (TU-local type id)
    int32_t  next_hash;      // offset 28 (TU-local sym idx or -1)
    uint32_t func_job_idx;   // offset 32 (global FuncJob idx or UINT32_MAX)
    uint32_t asm_name_off;   // offset 36
    uint32_t asm_name_len;   // offset 40
    uint8_t  kind;           // offset 44
    uint8_t  linkage;        // offset 45
    uint8_t  section;        // offset 46
    uint8_t  is_defined;     // offset 47
    uint8_t  is_referenced;  // offset 48
    uint8_t  is_weak;        // offset 49
    uint8_t  is_synth_name;  // offset 50
    uint8_t  is_tentative;   // offset 51
    uint16_t align;          // offset 52 (effective object alignment)
    uint8_t  is_alias;       // offset 54 (1 => __attribute__((alias(...))) target in asm_name)
    uint8_t  _pad;           // offset 55
    uint32_t sec_name_off;   // offset 56 (bit 31 => offset in tu_synth, else offset in src)
    uint32_t sec_name_len;   // offset 60 (0 => default section)
};
static_assert(sizeof(SymRec) == 64, "SymRec layout mismatch");
static_assert(offsetof(SymRec, next_hash) == 28, "SymRec next_hash offset");
static_assert(offsetof(SymRec, func_job_idx) == 32, "SymRec func_job_idx offset");
static_assert(offsetof(SymRec, kind) == 44, "SymRec kind offset");
static_assert(offsetof(SymRec, is_tentative) == 51, "SymRec is_tentative offset");
static_assert(offsetof(SymRec, align) == 52, "SymRec align offset");

struct DeclDataReloc {
    uint32_t tu_id;          // global TU id
    uint32_t data_off;       // TU-local byte offset in __data
    uint32_t sym_idx;        // TU-local index into TU's sym slice
    int32_t  addend;         // byte addend
};
static_assert(sizeof(DeclDataReloc) == 16, "DeclDataReloc layout mismatch");

struct FuncJob {
    uint32_t tu_id;          // offset 0
    uint32_t sym_idx;        // offset 4 (TU-local)
    uint32_t func_type_id;   // offset 8 (TU-local)
    uint32_t body_start;     // offset 12 (token idx of '{')
    uint32_t body_end;       // offset 16 (token idx of matching '}')
    uint32_t params_start;   // offset 20 (TU-local param index)
    uint32_t params_count;   // offset 24
    uint8_t  linkage;        // offset 28
    uint8_t  is_inline;      // offset 29
    uint8_t  is_variadic;    // offset 30
    uint8_t  _pad;           // offset 31
};
static_assert(sizeof(FuncJob) == 32, "FuncJob layout mismatch");

// Overflow flag bits in DeclTuSlice::overflow_flags
enum DeclOverflowBits : uint32_t {
    DECL_OVF_TYPES   = 1u << 0,
    DECL_OVF_FIELDS  = 1u << 1,
    DECL_OVF_PARAMS  = 1u << 2,
    DECL_OVF_SYMS    = 1u << 3,
    DECL_OVF_RODATA  = 1u << 4,
    DECL_OVF_DATA    = 1u << 5,
    DECL_OVF_DRELOCS = 1u << 6,
    DECL_OVF_JOBS    = 1u << 7,
    DECL_OVF_SCRATCH = 1u << 8
};

// Error codes in DeclTuSlice::error_code
enum DeclErrorCode : int32_t {
    DECL_OK = 0,
    DECL_ERR_SYNTAX = 1,
    DECL_ERR_UNKNOWN_TYPE = 2,
    DECL_ERR_BAD_INIT = 3,
    DECL_ERR_UNSUPPORTED = 4,
    DECL_ERR_TOO_DEEP = 5,
    DECL_ERR_NOMEM = 6
};

// Per-TU arenas (bases/capacities are global indices into output arrays)
// plus GPU-written counts.
struct DeclTuSlice {
    uint32_t type_base, type_cap;         // 0..7
    uint32_t field_base, field_cap;       // 8..15
    uint32_t param_base, param_cap;       // 16..23
    uint32_t sym_base, sym_cap;           // 24..31
    uint32_t synth_base, synth_cap;       // 32..39
    uint32_t rodata_base, rodata_cap;     // 40..47
    uint32_t data_base, data_cap;         // 48..55
    uint32_t bss_cap;                     // 56
    uint32_t drel_base, drel_cap;         // 60..67
    uint32_t job_base, job_cap;           // 68..75
    uint32_t hash_base, hash_cap;         // 76..83
    // GPU-written counts
    uint32_t num_types;                   // 84
    uint32_t num_fields;                  // 88
    uint32_t num_params;                  // 92
    uint32_t num_syms;                    // 96
    uint32_t synth_size;                  // 100
    uint32_t rodata_size;                 // 104
    uint32_t data_size;                   // 108
    uint32_t bss_size;                    // 112
    uint32_t num_data_relocs;             // 116
    uint32_t num_func_jobs;               // 120
    int32_t  error_code;                  // 124
    uint32_t error_tok;                   // 128
    uint32_t overflow_flags;              // 132
    uint32_t rodata_max_align;            // 136
    uint32_t data_max_align;              // 140
    uint32_t bss_max_align;               // 144
    uint32_t opts_flags;                  // 148 (bit0 = -funsigned-char)
};
static_assert(sizeof(DeclTuSlice) == 152, "DeclTuSlice layout mismatch");

// Per-TU device scratch stride (bytes). Internal layout lives in
// gpu_decl_pass.metal and is checked by static_assert there.
static constexpr uint32_t DECL_TU_SCRATCH_BYTES = 65536u;
static constexpr uint32_t DECL_MAX_WORKERS = 512u;
