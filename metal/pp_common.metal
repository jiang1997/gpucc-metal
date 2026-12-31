#ifndef PP_COMMON_METAL
#define PP_COMMON_METAL

// Shared C++/MSL Preprocessor Pass 0 definitions.
// Included after metal_common.metal; uses metal_stdlib types.

constant uint PP_MAX_IF_DEPTH_M = 128u;
constant uint PP_MAX_PARAMS_M   = 64u;
constant uint PP_GBLOOM_WORDS_M = 16384u;
constant uint PP_UBLOOM_WORDS_M = 4096u;
constant uint PP_GBLOOM_MASK_M  = (PP_GBLOOM_WORDS_M * 32u) - 1u;
constant uint PP_UBLOOM_MASK_M  = (PP_UBLOOM_WORDS_M * 32u) - 1u;
constant uint PP_U32_MAX        = 0xFFFFFFFFu;
constant int  PP_INCLUDE_COMPUTED = -2;

struct VfsFileEntry {
    uint path_off;
    uint path_len;
    uint dir_off;
    uint dir_len;
    uint data_off;
    uint data_len;
    ulong path_hash;
    int include_dir_id;
    uint _pad0;
    ulong guard_hash;
    uint guard_off;
    uint guard_len;
};

static_assert(sizeof(VfsFileEntry) == 56, "VfsFileEntry layout mismatch with C++");

struct VfsLookupSlot {
    ulong key_hash;
    uint key_off;
    uint key_len;
    int file_id;
    uint _pad;
};

static_assert(sizeof(VfsLookupSlot) == 24, "VfsLookupSlot layout mismatch with C++");

enum DirKind : uint {
    DIR_OTHER        = 0,
    DIR_DEFINE       = 1,
    DIR_UNDEF        = 2,
    DIR_INCLUDE      = 3,
    DIR_INCLUDE_NEXT = 4,
    DIR_IFDEF        = 5,
    DIR_IFNDEF       = 6,
    DIR_IF           = 7,
    DIR_IF_0         = 8,
    DIR_IF_1         = 9,
    DIR_ELIF         = 10,
    DIR_ELSE         = 11,
    DIR_ENDIF        = 12,
    DIR_PRAGMA_ONCE  = 13,
    DIR_ELIF_0       = 14,
    DIR_ELIF_1       = 15,
    DIR_PRAGMA_PACK  = 16
};

enum VmdFlags : uint {
    VMD_EMPTY        = 1u << 0,
    VMD_SIMPLE_LIT   = 1u << 1,
    VMD_HAS_HASH     = 1u << 2,
    VMD_SIMPLE_INT   = 1u << 3,
    VMD_INT_UNSIGNED = 1u << 4
};

struct VfsDirEntry {
    uint file_id;
    uint line_no;
    uint off;
    uint end_off;
    uint arg_off;
    uint arg_len;
    uchar kind;
    uchar flags;
    ushort _pad0;
    int resolved_fid;
    uint def_id;
    uint jump_false;
    uint jump_end;
    uint _pad1;
    ulong arg_hash;
};

static_assert(sizeof(VfsDirEntry) == 56, "VfsDirEntry layout mismatch with C++");

struct VfsMacroDef {
    ulong name_hash;
    long simple_int_val;
    uint name_off;
    uint name_len;
    uint body_off;
    uint body_len;
    uint param_start;
    short num_params;
    uchar is_variadic;
    uchar has_named_va;
    uchar flags;
    uchar _pad[7];
};

static_assert(sizeof(VfsMacroDef) == 48, "VfsMacroDef layout mismatch with C++");

struct VfsMacroParam {
    ulong hash;
    uint off;
    uint len;
};

static_assert(sizeof(VfsMacroParam) == 16, "VfsMacroParam layout mismatch with C++");

struct VfsFileIndex {
    uint dir_start;
    uint dir_count;
    uint guard_dir_idx;
    uchar is_pragma_once;
    uchar _pad[3];
    ulong guard_hash;
};

static_assert(sizeof(VfsFileIndex) == 24, "VfsFileIndex layout mismatch with C++");

struct MetalVfsParams {
    uint data_size;
    uint num_files;
    uint hash_cap;
    uint num_inc_dirs;
    uint predefs_len;
    uint num_force_inc;
    ulong off_paths;
    ulong off_files;
    ulong off_hash;
    ulong off_inc_off;
    ulong off_inc_len;
    ulong off_predefs;
    int force_inc_fids[8];
    uint _pad[2];
};

static_assert(sizeof(MetalVfsParams) == 112, "MetalVfsParams layout mismatch with C++");

// ============================================================
// Shared small device helpers
// ============================================================
inline bool pp_is_ident_start(uchar c) {
    return ((uint)((c | 32u) - 'a') <= 25u) | (c == '_') | (c == '$');
}
inline bool pp_is_ident_cont(uchar c) {
    return pp_is_ident_start(c) | ((uint)(c - '0') <= 9u);
}
inline bool pp_is_digit(uchar c) { return (uint)(c - '0') <= 9u; }
inline bool pp_is_xdigit(uchar c) {
    return ((uint)(c - '0') <= 9u) | ((uint)((c | 32u) - 'a') <= 5u);
}
inline bool pp_is_space(uchar c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

inline ulong pp_fnva_hash_ptr(device const char* s, uint len) {
    ulong h = 14695981039346656037UL;
    for (uint i = 0; i < len; i++) {
        h ^= (ulong)(uchar)s[i];
        h *= 1099511628211UL;
    }
    return h ? h : 1UL;
}

inline void pp_bloom_set_atomic(device atomic_uint* bloom, uint mask, ulong h) {
    uint b1 = (uint)h & mask;
    uint b2 = (uint)(h >> 32) & mask;
    atomic_fetch_or_explicit(bloom + (b1 >> 5), 1u << (b1 & 31), memory_order_relaxed);
    atomic_fetch_or_explicit(bloom + (b2 >> 5), 1u << (b2 & 31), memory_order_relaxed);
}

#endif // PP_COMMON_METAL
