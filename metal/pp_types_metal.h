#pragma once

#include "vfs_metal.h"

#include <stdint.h>

// ============================================================
// Shared C++/MSL Preprocessor Pass 0 Types
// ============================================================
// Layout is mirrored byte-for-byte in pp_common.metal; keep the two
// definitions in sync. All padding is explicit so C++ and MSL agree.

static constexpr uint32_t PP_MAX_IF_DEPTH_M = 128;
static constexpr uint32_t PP_MAX_PARAMS_M   = 64;
static constexpr int32_t  PP_INCLUDE_COMPUTED = -2;

enum DirKind : uint8_t {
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

enum VmdFlags : uint8_t {
    VMD_EMPTY        = 1u << 0, // body_len == 0
    VMD_SIMPLE_LIT   = 1u << 1, // object-like, no #, no identifiers (literal-only)
    VMD_HAS_HASH     = 1u << 2, // body contains # or ## outside strings/chars
    VMD_SIMPLE_INT   = 1u << 3, // object-like simple integer literal body
    VMD_INT_UNSIGNED = 1u << 4  // simple_int_val is unsigned
};

static constexpr uint32_t PP_GBLOOM_WORDS_M = 16384; // 64 KB
static constexpr uint32_t PP_UBLOOM_WORDS_M = 4096;  // 16 KB
static constexpr uint32_t PP_GBLOOM_MASK_M  = PP_GBLOOM_WORDS_M * 32u - 1u;
static constexpr uint32_t PP_UBLOOM_MASK_M  = PP_UBLOOM_WORDS_M * 32u - 1u;

struct VfsDirEntry {
    uint32_t file_id;
    uint32_t line_no;        // 1-based line number within file
    uint32_t off;            // '#' position in slab data
    uint32_t end_off;        // exclusive end after logical line (incl. newline if any)
    uint32_t arg_off;        // offset in slab data (macro name / expr start)
    uint32_t arg_len;
    uint8_t  kind;           // DirKind
    uint8_t  flags;          // reserved (0)
    uint16_t _pad0;
    int32_t  resolved_fid;   // >=0 resolved, -1 unresolved literal/not include, -2 computed
    uint32_t def_id;         // index into vmd_defs, UINT32_MAX if not #define
    uint32_t jump_false;     // next #elif/#else/#endif at same depth, UINT32_MAX if none
    uint32_t jump_end;       // matching #endif, UINT32_MAX if none
    uint32_t _pad1;
    uint64_t arg_hash;       // FNV-1a for ifdef/ifndef/undef/define names
};

static_assert(sizeof(VfsDirEntry) == 56, "VfsDirEntry layout");
static_assert(offsetof(VfsDirEntry, arg_hash) == 48, "VfsDirEntry arg_hash offset");

struct VfsMacroDef {
    uint64_t name_hash;
    int64_t  simple_int_val;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t body_off;
    uint32_t body_len;
    uint32_t param_start;
    int16_t  num_params;     // -1 = object-like, >=0 = fixed function-like params
    uint8_t  is_variadic;
    uint8_t  has_named_va;
    uint8_t  flags;          // VmdFlags
    uint8_t  _pad[7];
};

static_assert(sizeof(VfsMacroDef) == 48, "VfsMacroDef layout");
static_assert(offsetof(VfsMacroDef, flags) == 40, "VfsMacroDef flags offset");

struct VfsMacroParam {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
};

static_assert(sizeof(VfsMacroParam) == 16, "VfsMacroParam layout");

struct VfsFileIndex {
    uint32_t dir_start;
    uint32_t dir_count;
    uint32_t guard_dir_idx;   // index of guarding #ifndef, UINT32_MAX if none
    uint8_t  is_pragma_once;
    uint8_t  _pad[3];
    uint64_t guard_hash;
};

static_assert(sizeof(VfsFileIndex) == 24, "VfsFileIndex layout");

#ifdef __OBJC__
// Need MetalBuffer declaration: common_metal.h includes it under __OBJC__.
struct MetalPpPass0 {
    MetalBuffer dirs;
    MetalBuffer file_idx;
    MetalBuffer vmd_defs;
    MetalBuffer vmd_params;
    MetalBuffer vmd_text;
    MetalBuffer global_bloom;
    MetalBuffer undef_bloom;
    MetalBuffer predef_defs;
    // Phase 2B helpers: kept live for exact line-number queries on arbitrary offsets.
    MetalBuffer vnl_pre;
    MetalBuffer file_base_nl;

    uint32_t num_chunks = 0;
    uint32_t num_dirs = 0;
    uint32_t num_vmd_defs = 0;
    uint32_t num_vmd_params = 0;
    uint32_t vmd_text_len = 0;
    uint32_t num_predef_defs = 0;
    uint32_t predef_def_start = 0;

    MetalPpPass0() = default;
    MetalPpPass0(const MetalPpPass0&) = delete;
    MetalPpPass0& operator=(const MetalPpPass0&) = delete;
    ~MetalPpPass0() { release(); }

    // Resets observable counts while keeping all MTLBuffers alive so the next
    // run reuses the existing unified-memory allocations via ensure().
    void reset_for_reuse() {
        num_chunks = 0;
        num_dirs = 0;
        num_vmd_defs = 0;
        num_vmd_params = 0;
        vmd_text_len = 0;
        num_predef_defs = 0;
        predef_def_start = 0;
    }

    void release() {
        dirs.release();
        file_idx.release();
        vmd_defs.release();
        vmd_params.release();
        vmd_text.release();
        global_bloom.release();
        undef_bloom.release();
        predef_defs.release();
        vnl_pre.release();
        file_base_nl.release();
        num_chunks = 0;
        num_dirs = 0;
        num_vmd_defs = 0;
        num_vmd_params = 0;
        vmd_text_len = 0;
        num_predef_defs = 0;
        predef_def_start = 0;
    }
};
#endif
