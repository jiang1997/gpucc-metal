#pragma once

#include <stdint.h>
#include <stddef.h>

// ============================================================
// Shared C++/MSL Phase 3C Function Codegen Schema
// ============================================================
// Mirrored byte-for-byte in codegen_common.metal. All padding is
// explicit so C++ (Apple Silicon arm64) and MSL agree.

// Tagged symbol references embedded in Arm64IrOp::aux for BL_SYM,
// ADDR_SYM and ADDR_GOT. Host rewrites them to final GpuArm64Builder
// symbol indices right before Phase 3A lowering.
enum CgSymTag : uint32_t {
    CG_SYM_TAG_SHIFT   = 30,
    CG_SYM_TAG_MASK    = 0xC0000000u,
    CG_SYM_INDEX_MASK  = 0x3FFFFFFFu,
    CG_SYM_DECL_BASE   = 0x00000000u, // aux = TU-local Phase 3B decl sym idx
    CG_SYM_RO_TAG      = 0x40000000u, // aux | local ro sym idx (CgLocalRoSym)
    CG_SYM_STATIC_TAG  = 0x80000000u, // aux | local static var idx (CgStaticVar)
    CG_SYM_HELPER_TAG  = 0xC0000000u  // aux | helper id (libc memcpy/memset/memmove/memcmp)
};

enum CgHelperId : uint32_t {
    CG_HELPER_MEMCPY = 0,
    CG_HELPER_MEMSET = 1,
    CG_HELPER_MEMMOVE = 2,
    CG_HELPER_MEMCMP = 3,
    CG_HELPER_STRLEN = 4,
    CG_HELPER_COUNT = 5
};

// Local type / field / param arena tags (job-local extensions to the
// read-only Phase 3B TU arenas).
enum CgLocalArenaTag : uint32_t {
    CG_LOCAL_TAG       = 0x80000000u,
    CG_LOCAL_INDEX_MASK = 0x7FFFFFFFu
};

// Error codes in CgJobSlice::error_code
enum CgErrorCode : int32_t {
    CG_OK = 0,
    CG_ERR_SYNTAX = 1,
    CG_ERR_UNKNOWN_IDENT = 2,
    CG_ERR_BAD_TYPE = 3,
    CG_ERR_UNSUPPORTED = 4,
    CG_ERR_TOO_DEEP = 5,
    CG_ERR_NOMEM = 6
};

// Overflow flag bits in CgJobSlice::overflow_flags
enum CgOverflowBits : uint32_t {
    CG_OVF_OPS      = 1u << 0,
    CG_OVF_RO       = 1u << 1,
    CG_OVF_STATIC   = 1u << 2,
    CG_OVF_SINIT    = 1u << 3,
    CG_OVF_SREL     = 1u << 4,
    CG_OVF_LTYPE    = 1u << 5,
    CG_OVF_LFIELD   = 1u << 6,
    CG_OVF_LPARAM   = 1u << 7,
    CG_OVF_ROSYM    = 1u << 8,
    CG_OVF_EXTSYM   = 1u << 9,
    CG_OVF_SCRATCH  = 1u << 10,
    CG_OVF_FRAME    = 1u << 11,
    CG_OVF_LABELS   = 1u << 12,
    CG_OVF_ARGS     = 1u << 13
};

// Per-FuncJob descriptor + disjoint output slices.
struct CgJobSlice {
    // Inputs: func job description (copied from Phase 3B FuncJob)
    uint32_t tu_id;           // 0
    uint32_t job_idx_in_tu;   // 4
    uint32_t sym_idx;         // 8  TU-local decl sym idx of function
    uint32_t func_type_id;    // 12 TU-local type idx
    uint32_t body_start;      // 16 token idx of '{'
    uint32_t body_end;        // 20 token idx of matching '}'
    uint32_t params_start;    // 24 global param index (already includes TU base)
    uint32_t params_count;    // 28
    uint32_t is_variadic;     // 32

    // Disjoint arenas (global element/byte indices)
    uint32_t op_base, op_cap;         // 36..43  Arm64IrOp
    uint32_t ro_base, ro_cap;         // 44..51  bytes
    uint32_t static_base, static_cap; // 52..59  CgStaticVar
    uint32_t sinit_base, sinit_cap;   // 60..67  bytes
    uint32_t srel_base, srel_cap;     // 68..75  CgSReloc
    uint32_t ltype_base, ltype_cap;   // 76..83  TypeRec
    uint32_t lfield_base, lfield_cap; // 84..91  FieldRec
    uint32_t lparam_base, lparam_cap; // 92..99  FuncParamRec
    uint32_t rosym_base, rosym_cap;   // 100..107 CgLocalRoSym
    uint32_t extsym_base, extsym_cap; // 108..115 CgExtSym
    uint32_t scratch_base;            // 116 byte index into scratch buffer

    // GPU-written outputs
    uint32_t num_ops;         // 120
    uint32_t num_labels;      // 124
    uint32_t ro_size;         // 128
    uint32_t num_ro_syms;     // 132
    uint32_t num_static_vars; // 136
    uint32_t sinit_size;      // 140
    uint32_t num_srelocs;     // 144
    uint32_t num_ext_syms;    // 148
    int32_t  error_code;      // 152
    uint32_t error_tok;       // 156
    uint32_t overflow_flags;  // 160
    uint32_t has_vla;         // 164
    uint32_t opts_flags;      // 168 (bit0=unsigned-char bit1=elf64 bit2=pic bit3=general-regs-only bit4=auto-var-init=zero)
};
static_assert(sizeof(CgJobSlice) == 172, "CgJobSlice layout mismatch");

// Local string / __func__ symbol emitted into TU's __const.
struct CgLocalRoSym {
    uint32_t ro_off;  // offset relative to job's ro slice
    uint32_t ro_len;  // byte length (including NUL)
};
static_assert(sizeof(CgLocalRoSym) == 8, "CgLocalRoSym layout mismatch");

// Static local variable allocated in TU's __data or __bss by host.
struct CgStaticVar {
    uint32_t init_off;  // offset into job's sinit blob (valid when has_init)
    uint32_t init_len;
    uint32_t size;
    uint32_t align;
    uint32_t is_bss;
    uint32_t has_init;
};
static_assert(sizeof(CgStaticVar) == 24, "CgStaticVar layout mismatch");

// Static initializer pointer relocation (within a static local's storage).
struct CgSReloc {
    uint32_t static_idx; // local static var index
    uint32_t slot_off;   // byte offset inside static var storage
    uint32_t sym_aux;    // tagged symbol reference
    int32_t  addend;
};
static_assert(sizeof(CgSReloc) == 16, "CgSReloc layout mismatch");

// Implicit extern function reference name (slice of source bytes).
// When name_off == CG_EXTSYM_ASM_TAG, name_len is the byte offset of a CgAsmSite
// record inside the job's sinit buffer.
struct CgExtSym {
    uint32_t name_off;
    uint32_t name_len;
};
static_assert(sizeof(CgExtSym) == 8, "CgExtSym layout mismatch");

static constexpr uint32_t CG_EXTSYM_ASM_TAG = 0xFFFFFFFFu;
static constexpr uint32_t CG_MAX_ASM_OPS = 16u;

struct CgAsmSite {
    uint32_t tok_start;
    uint32_t tok_end;
    uint32_t tpl_start;
    uint32_t tpl_end;
    uint32_t clob_start;
    uint32_t clob_end;
    uint32_t goto_start;
    uint32_t goto_end;
    uint32_t num_ops;
    uint32_t num_args;
    uint32_t num_gotos;
    uint32_t flags;       // bit 0: is_goto, bit 1: is_volatile
};
static_assert(sizeof(CgAsmSite) == 48, "CgAsmSite layout mismatch");

struct CgAsmOp {
    uint64_t imm_val;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t sym_off;
    uint16_t sym_len;
    uint8_t  dir;          // 0=out (=), 1=inout (+), 2=in
    uint8_t  kind;         // 0=reg, 1=mem, 2=imm, 3=tied, 4=sym_imm
    uint8_t  width;        // 1, 2, 4, or 8 bytes
    uint8_t  tied_to;      // output operand index for kind==3
    uint8_t  earlyclobber; // 1 if '&'
    uint8_t  arg_slot;     // slot in asm_args[] or 0xFF
    int8_t   fixed_reg;    // -1 if unconstrained, else 0..28 (register ... asm("xN"))
    uint8_t  _pad0;
    uint16_t _pad1;
};
static_assert(sizeof(CgAsmOp) == 32, "CgAsmOp layout mismatch");

static constexpr uint32_t CG_JOB_SCRATCH_BYTES = 131072u;
static constexpr uint32_t CG_MAX_WORKERS = 512u;

// Per-FuncJob descriptor for the GPU-side in-place symbol remap pass.
struct CgRemapJobDesc {
    uint32_t op_base;
    uint32_t num_ops;
    uint32_t decl_map_off;
    uint32_t decl_map_len;
    uint32_t ro_map_off;
    uint32_t ro_map_len;
    uint32_t static_map_off;
    uint32_t static_map_len;
    uint32_t helper_map_off;
    uint32_t ext_map_off;
    uint32_t ext_map_len;
    uint32_t _pad;
};
static_assert(sizeof(CgRemapJobDesc) == 48, "CgRemapJobDesc layout mismatch");
