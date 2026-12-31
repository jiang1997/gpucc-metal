#ifndef CODEGEN_COMMON_METAL
#define CODEGEN_COMMON_METAL

#include "arm64_common.metal"
#include "decl_common.metal"

// ============================================================
// Shared Phase 3C Function Codegen Schema (mirrors codegen_types_metal.h)
// ============================================================

constant uint CG_SYM_TAG_MASK   = 0xC0000000u;
constant uint CG_SYM_INDEX_MASK = 0x3FFFFFFFu;
constant uint CG_SYM_DECL_BASE  = 0x00000000u;
constant uint CG_SYM_RO_TAG     = 0x40000000u;
constant uint CG_SYM_STATIC_TAG = 0x80000000u;
constant uint CG_SYM_HELPER_TAG = 0xC0000000u;

constant uint CG_HELPER_MEMCPY  = 0u;
constant uint CG_HELPER_MEMSET  = 1u;
constant uint CG_HELPER_MEMMOVE = 2u;
constant uint CG_HELPER_MEMCMP  = 3u;
constant uint CG_HELPER_STRLEN  = 4u;
constant uint CG_HELPER_COUNT   = 5u;

constant uint CG_LOCAL_TAG        = 0x80000000u;
constant uint CG_LOCAL_INDEX_MASK = 0x7FFFFFFFu;

constant int CG_OK = 0;
constant int CG_ERR_SYNTAX = 1;
constant int CG_ERR_UNKNOWN_IDENT = 2;
constant int CG_ERR_BAD_TYPE = 3;
constant int CG_ERR_UNSUPPORTED = 4;
constant int CG_ERR_TOO_DEEP = 5;
constant int CG_ERR_NOMEM = 6;

constant uint CG_OVF_OPS     = 1u << 0;
constant uint CG_OVF_RO      = 1u << 1;
constant uint CG_OVF_STATIC  = 1u << 2;
constant uint CG_OVF_SINIT   = 1u << 3;
constant uint CG_OVF_SREL    = 1u << 4;
constant uint CG_OVF_LTYPE   = 1u << 5;
constant uint CG_OVF_LFIELD  = 1u << 6;
constant uint CG_OVF_LPARAM  = 1u << 7;
constant uint CG_OVF_ROSYM   = 1u << 8;
constant uint CG_OVF_EXTSYM  = 1u << 9;
constant uint CG_OVF_SCRATCH = 1u << 10;
constant uint CG_OVF_FRAME   = 1u << 11;
constant uint CG_OVF_LABELS  = 1u << 12;
constant uint CG_OVF_ARGS    = 1u << 13;

struct CgJobSlice {
    uint tu_id;
    uint job_idx_in_tu;
    uint sym_idx;
    uint func_type_id;
    uint body_start;
    uint body_end;
    uint params_start;
    uint params_count;
    uint is_variadic;

    uint op_base, op_cap;
    uint ro_base, ro_cap;
    uint static_base, static_cap;
    uint sinit_base, sinit_cap;
    uint srel_base, srel_cap;
    uint ltype_base, ltype_cap;
    uint lfield_base, lfield_cap;
    uint lparam_base, lparam_cap;
    uint rosym_base, rosym_cap;
    uint extsym_base, extsym_cap;
    uint scratch_base;

    uint num_ops;
    uint num_labels;
    uint ro_size;
    uint num_ro_syms;
    uint num_static_vars;
    uint sinit_size;
    uint num_srelocs;
    uint num_ext_syms;
    int  error_code;
    uint error_tok;
    uint overflow_flags;
    uint has_vla;
    uint opts_flags;
};
static_assert(sizeof(CgJobSlice) == 172, "CgJobSlice layout mismatch");

struct CgLocalRoSym {
    uint ro_off;
    uint ro_len;
};
static_assert(sizeof(CgLocalRoSym) == 8, "CgLocalRoSym layout mismatch");

struct CgStaticVar {
    uint init_off;
    uint init_len;
    uint size;
    uint align;
    uint is_bss;
    uint has_init;
};
static_assert(sizeof(CgStaticVar) == 24, "CgStaticVar layout mismatch");

struct CgSReloc {
    uint static_idx;
    uint slot_off;
    uint sym_aux;
    int  addend;
};
static_assert(sizeof(CgSReloc) == 16, "CgSReloc layout mismatch");

struct CgExtSym {
    uint name_off;
    uint name_len;
};
static_assert(sizeof(CgExtSym) == 8, "CgExtSym layout mismatch");

constant uint CG_EXTSYM_ASM_TAG = 0xFFFFFFFFu;
constant uint CG_MAX_ASM_OPS = 16u;

struct CgAsmSite {
    uint tok_start;
    uint tok_end;
    uint tpl_start;
    uint tpl_end;
    uint clob_start;
    uint clob_end;
    uint goto_start;
    uint goto_end;
    uint num_ops;
    uint num_args;
    uint num_gotos;
    uint flags;
};
static_assert(sizeof(CgAsmSite) == 48, "CgAsmSite layout mismatch");

struct CgAsmOp {
    ulong  imm_val;
    uint   name_off;
    uint   name_len;
    uint   sym_off;
    ushort sym_len;
    uchar  dir;
    uchar  kind;
    uchar  width;
    uchar  tied_to;
    uchar  earlyclobber;
    uchar  arg_slot;
    char   fixed_reg;
    uchar  _pad0;
    ushort _pad1;
};
static_assert(sizeof(CgAsmOp) == 32, "CgAsmOp layout mismatch");

constant uint CG_JOB_SCRATCH_BYTES = 131072u;

struct CgRemapJobDesc {
    uint op_base;
    uint num_ops;
    uint decl_map_off;
    uint decl_map_len;
    uint ro_map_off;
    uint ro_map_len;
    uint static_map_off;
    uint static_map_len;
    uint helper_map_off;
    uint ext_map_off;
    uint ext_map_len;
    uint _pad;
};
static_assert(sizeof(CgRemapJobDesc) == 48, "CgRemapJobDesc layout mismatch");

#endif // CODEGEN_COMMON_METAL
