#pragma once

#include "vfs_metal.h"
#include "pp_types_metal.h"

#include <stdint.h>
#include <stddef.h>

// ============================================================
// Shared C++/MSL Preprocessor Pass 1 & Pass 2 Execution Types
// ============================================================
// Layouts are mirrored byte-for-byte in pp_exec_common.metal (static_asserts
// on both sides). Keep both files in sync.

static constexpr uint32_t PP_HASH_EMPTY_M      = 0xFFFFu;
static constexpr uint32_t PP1_MAX_INC_DEPTH    = 32;
static constexpr uint32_t PP1_HTAB_CAP         = 8192;   // uint16 buckets per TU (4x)
static constexpr uint32_t PP1_BLOOM_WORDS      = 2048;   // 8 KB per TU (65536 bits)
static constexpr uint32_t PP1_BLOOM_MASK       = PP1_BLOOM_WORDS * 32u - 1u;
static constexpr uint32_t PP_GAP_SPLIT_MAX     = 4096;

// Overflow flag bits in TuPpState.overflow_flags.
static constexpr uint32_t PP_OVF_VERS          = 1u << 0;
static constexpr uint32_t PP_OVF_CHUNKS        = 1u << 1;
static constexpr uint32_t PP_OVF_INC_DEPTH     = 1u << 2;
static constexpr uint32_t PP_OVF_P1_SCRATCH    = 1u << 8;

// Pass 2 retry overflow flags (PpExecControl.overflow_flags).
static constexpr uint32_t PP_EXEC_OVF_SCRATCH  = 1u << 0;
static constexpr uint32_t PP_EXEC_OVF_STAGE    = 1u << 1;
static constexpr uint32_t PP_EXEC_OVF_ERR      = 1u << 2;
static constexpr uint32_t PP2_OUT_RETRY        = 0xFFFFFFFFu;

// Chunk flags (PpChunk.flags).
static constexpr uint32_t CHK_NORMAL           = 0u;
static constexpr uint32_t CHK_RAW_COPY_SAFE    = 1u << 0;
static constexpr uint32_t CHK_TU_END           = 1u << 1;
static constexpr uint32_t CHK_PRAGMA_RAW       = 1u << 2;
static constexpr uint32_t CHK_STITCHED         = 1u << 3;

// Pass 2 same-wave deduplication dependency recording (mirrored in MSL).
static constexpr uint32_t PP2_DEP_HASH_SLOTS    = 1024u; // per-worker open-addressed dedup table (16 KB)
static constexpr uint32_t PP2_MAX_DEPS_PER_CHUNK = 512u;
static constexpr uint32_t PP2_REP_NONE          = 0xFFFFFFFFu;

struct PpDepRec {
    uint64_t name_hash;
    int32_t  def_id;     // >= 0: active VfsMacroDef index; -1: negative dependency (not active)
    uint32_t pad;        // 1 = occupied in worker scratch table, 0 = empty
};
static_assert(sizeof(PpDepRec) == 16, "PpDepRec layout");

struct PpRepMeta {
    uint32_t dep_off;      // start index in global d_dep_pool
    uint32_t dep_count;    // number of recorded PpDepRec entries
    uint32_t uncacheable;  // 1 if volatile builtin (__COUNTER__), >512 deps, hash full, or pool full
    uint32_t _pad;
};
static_assert(sizeof(PpRepMeta) == 16, "PpRepMeta layout");

struct PpFollowerDesc {
    uint32_t fcid;     // follower chunk index in d_chunks
    uint32_t rcid;     // representative chunk index in d_chunks
    uint32_t rep_slot; // index in d_rep_meta
    uint32_t _pad;
};
static_assert(sizeof(PpFollowerDesc) == 16, "PpFollowerDesc layout");

// Compact 16-byte per-TU epoch-stamped macro version entry.
struct PpMacroVer {
    uint32_t def_id;       // index into pass0 vmd_defs
    uint32_t def_epoch;    // version active for epochs >= def_epoch
    uint32_t undef_epoch;  // version active for epochs < undef_epoch (UINT32_MAX while active)
    uint16_t next;         // next entry in hash bucket (0xFFFF = end)
    uint16_t tag16;        // (uint16_t)(name_hash >> 32)
};
static_assert(sizeof(PpMacroVer) == 16, "PpMacroVer layout");
static_assert(offsetof(PpMacroVer, next) == 12, "PpMacroVer next offset");
static_assert(offsetof(PpMacroVer, tag16) == 14, "PpMacroVer tag16 offset");

// 32-byte Live source chunk descriptor fed to Pass 2.
struct PpChunk {
    uint32_t tu_id;
    int32_t  file_id;
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t epoch;
    uint32_t flags;
    uint32_t _pad;
};
static_assert(sizeof(PpChunk) == 32, "PpChunk layout");

// Per-TU Pass 1 output state (one per TU).
struct TuPpState {
    uint32_t num_vers;
    uint32_t num_chunks;
    uint32_t cur_epoch;
    uint32_t counter_val;
    uint32_t overflow_flags;
};
static_assert(sizeof(TuPpState) == 20, "TuPpState layout");

// End-to-end frontend timing/profile record.
struct MetalFrontendProfile {
    double vfs_ms;
    double pp_pass0_ms;
    double pp_pass1_ms;
    double pp_pass2_ms;
    double lex_dfa_ms;
    double lex_tok_ms;
    double struct_idx_ms;
    double total_gpu_ms;
    double total_wall_ms;
    uint32_t total_tus;
    uint32_t total_pp_bytes;
    uint32_t total_tokens;
    uint32_t total_chunks;
    uint32_t p2_workers;
    uint64_t peak_p2_scratch_bytes;
    uint32_t p2_reps;
    uint32_t p2_followers;
    uint32_t p2_cache_hits;
};

// ============================================================
// Pass 2 worker scratch types (mirrored in pp_exec_common.metal)
// ============================================================

static constexpr uint32_t PP_HIDE_EMPTY_M = 0xFFFFu;

enum PpTokKind : uint8_t {
    PT_IDENT = 1,
    PT_NUM   = 2,
    PT_STR   = 3,
    PT_CHR   = 4,
    PT_PUNCT = 5,
    PT_OTHER = 6
};

static constexpr uint8_t PT_META_SPACE_BEFORE = 1u << 0;
static constexpr uint8_t PT_META_SRC_SHIFT    = 1u;
static constexpr uint8_t PT_META_SRC_MASK     = 3u << 1;
// src_kind values stored in meta bits 1..2: 0=vfs data, 1=vmd text, 2=scratch arena
static constexpr uint8_t PT_SRC_VFS   = 0u;
static constexpr uint8_t PT_SRC_VMD   = 1u;
static constexpr uint8_t PT_SRC_ARENA = 2u;

struct PpTok {
    uint32_t off;
    uint32_t len;
    uint64_t hash;       // FNV-1a for identifiers, 0 otherwise
    uint32_t line;       // physical source line of token
    uint16_t hide_head;  // index into hide pool (PP_HIDE_EMPTY_M = none)
    uint8_t  kind;       // PpTokKind
    uint8_t  meta;       // bit0 space_before, bits1..2 src_kind
};
static_assert(sizeof(PpTok) == 24, "PpTok layout");
static_assert(offsetof(PpTok, line) == 16, "PpTok line offset");
static_assert(offsetof(PpTok, hide_head) == 20, "PpTok hide_head offset");

struct PpHideNode {
    uint32_t h32;        // low 32 bits of macro name hash
    uint16_t parent;     // parent node index (0xFFFF = end)
    uint16_t _pad;
};
static_assert(sizeof(PpHideNode) == 8, "PpHideNode layout");

enum PpFrameKind : uint8_t {
    PF_SRC  = 0,   // scan raw text region
    PF_TOK  = 1,   // replay token slice in tok pool
    PF_CONT = 2    // continuation sentinel
};

enum PpContOp : uint32_t {
    OP_EXPAND_ARGS = 1,
    OP_ARG_DONE    = 2
};

struct PpFrame {
    uint32_t pos;        // SRC: byte pos in base; TOK: current index
    uint32_t end;        // SRC: end byte offset; TOK: end index
    uint32_t line;       // SRC: current physical line
    uint32_t aux;        // CONT: extra payload (param index)
    uint32_t op;         // CONT: PpContOp
    uint32_t sel;        // CONT: invocation index
    uint16_t hide_head;  // frame base hideset
    uint8_t  kind;       // PpFrameKind
    uint8_t  base;       // SRC: 0=vfs data, 1=vmd text
};
static_assert(sizeof(PpFrame) == 28, "PpFrame layout");

struct PpInv {
    uint32_t def_id;
    uint32_t arg_base;
    uint32_t total_args;
    uint32_t num_named;
    uint32_t inv_line;
    uint32_t next_arg;
    uint32_t body_start;
    uint32_t body_cnt;
    uint16_t inv_hide;
    uint8_t  flags;
    uint8_t  _pad;
    uint64_t need_mask;
    uint64_t done_mask;
};
static_assert(sizeof(PpInv) == 56, "PpInv layout");

struct PpArg {
    uint32_t raw_start;
    uint32_t raw_cnt;
    uint32_t exp_start;
    uint32_t exp_cnt;
};
static_assert(sizeof(PpArg) == 16, "PpArg layout");

struct PpScratchLayout {
    uint32_t stride;
    uint32_t off_tok;    uint32_t cap_tok;
    uint32_t off_cap;    uint32_t cap_cap;
    uint32_t off_arena;  uint32_t cap_arena;
    uint32_t off_hide;   uint32_t cap_hide;
    uint32_t off_frames; uint32_t cap_frames;
    uint32_t off_inv;    uint32_t cap_inv;
    uint32_t off_args;   uint32_t cap_args;
    uint32_t off_out;    uint32_t cap_out;
    uint32_t off_caps;   uint32_t cap_caps;
    uint32_t off_path;   uint32_t cap_path;
    uint32_t off_dep_tab; // fixed PP2_DEP_HASH_SLOTS entries (0 for Pass 1)
    uint32_t off_dep_idx; // fixed PP2_MAX_DEPS_PER_CHUNK entries (0 for Pass 1)
};
static_assert(sizeof(PpScratchLayout) == 92, "PpScratchLayout layout");

// Control block for Pass 2 expansion retries (shared/unified memory).
struct PpExecControl {
    uint32_t stage_bump;     // atomic aligned bump in d_stage
    uint32_t overflow_flags; // bit0 = scratch overflow, bit1 = stage overflow
    uint32_t next_chunk;     // atomic work-stealing chunk cursor
    uint32_t dep_bump;       // atomic bump in d_dep_pool
};
static_assert(sizeof(PpExecControl) == 16, "PpExecControl layout");

// Parameters passed by value to Pass 1 / Pass 2 kernels.
struct PpPassParams {
    uint32_t num_tus;
    uint32_t max_vers_per_tu;
    uint32_t max_chunks_per_tu;
    uint32_t visited_words;
    uint32_t num_chunks;
    uint32_t num_predef_defs;
    uint32_t stage_cap;
    uint32_t work_count;
    uint32_t p2_workers;
    uint32_t dep_pool_cap;   // max PpDepRec entries in d_dep_pool
    uint32_t num_followers;  // validator follower count (0 = cache inactive)
};
static_assert(sizeof(PpPassParams) == 44, "PpPassParams layout");
