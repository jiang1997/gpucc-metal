#include <metal_stdlib>
#include "codegen_common.metal"

using namespace metal;

constant uint CG_MAX_WORKERS = 512u;

// ============================================================
// Phase 3C: iterative GPU C99 function parser + ARM64 codegen
// ============================================================
// ZERO recursion anywhere: all parsing/codegen uses explicit stacks
// in per-job device scratch memory. NO double type in MSL: float/double
// literals are handled as IEEE-754 bit patterns.

struct CgEnv;
struct CgScratch;

constant int CG_MAX_LOCALS = 256;
constant int CG_MAX_FRAMES = 256;
constant int CG_MAX_ARGS = 192;
constant int CG_MAX_PFX = 128;
constant int CG_MAX_GOTOS = 96;
constant int CG_MAX_LOOPS = 16;
constant int CG_MAX_SWITCH = 8;
constant int CG_MAX_SWITCH_CASES = 1024;
constant int CG_MAX_TASKS = 64;
constant int CG_MAX_TMPSTR = 2048;

// CgVal flags
constant uint CG_VF_BF_UNSIGNED = 1u << 0;
constant uint CG_VF_HAS_SYM     = 1u << 1;
constant uint CG_VF_FUNC_DESIG  = 1u << 2;
constant uint CG_VF_VLA_BASE    = 1u << 3;

// CgVal kinds
constant uint CG_VK_SCALAR = 0u;  // slot holds scalar value bytes of tid
constant uint CG_VK_LVALUE = 1u;  // slot holds 8-byte address of object of tid
constant uint CG_VK_AGG = 2u;     // slot holds 8-byte address of aggregate rvalue

struct CgVal {
    uint tid;
    int  slot;
    uint kind;
    uint flags;
    uint sym_aux;
    ushort bf_off;
    ushort bf_width;
};
static_assert(sizeof(CgVal) == 24, "CgVal layout");

struct CgLocal {
    uint name_off;
    uint name_len;
    ulong name_hash;
    uint tid;
    int  off;
    uint flags;       // bit0 static, bit1 vla, bit2 typedef, bit3 param
    uint static_idx;
    uint vla_size_off;
    uint cleanup_sym; // 0xFFFFFFFFu if none, else shared E->syms index
    int  fixed_reg;   // -1 if none, else 0..28 (register ... asm("xN"))
    ulong const_val;
    uint const_ok;
    uint _pad2;
};
static_assert(sizeof(CgLocal) == 64, "CgLocal layout");

constant uint CG_LF_STATIC = 1u << 0;
constant uint CG_LF_VLA    = 1u << 1;
constant uint CG_LF_TYPEDEF = 1u << 2;
constant uint CG_LF_PARAM  = 1u << 3;
constant uint CG_LF_EXTERN = 1u << 4;
constant uint CG_LF_TAG    = 1u << 5;
constant uint CG_LF_ENUMVAL = 1u << 6;
constant uint CG_LF_LABEL   = 1u << 7;

struct CgLabelInfo {
    ulong hash;
    uint off;
    uint len;
    uint label_id;
    uint defined;
    uint pad;
};
static_assert(sizeof(CgLabelInfo) == 32, "CgLabelInfo layout");

struct CgPfx {
    ushort kind;
    ushort pad;
    uint tid;
    uint extra;
};
static_assert(sizeof(CgPfx) == 12, "CgPfx layout");

struct CgCaseEntry {
    long value;
    long end_value;   // high bound for GNU case low ... high (== value otherwise)
    uint label_id;
    uint is_range;
};
static_assert(sizeof(CgCaseEntry) == 24, "CgCaseEntry layout");

struct CgSwitchCtx {
    uint active;
    int  cond_slot;
    uint default_label;
    uint break_label;
    uint dispatch_label;
    uint case_base;
    uint num_cases;
    uint pad;
};
static_assert(sizeof(CgSwitchCtx) == 32, "CgSwitchCtx layout");

struct CgLoopCtx {
    uint break_label;
    uint continue_label;
    uint is_switch;
    uint num_locals;
};
static_assert(sizeof(CgLoopCtx) == 16, "CgLoopCtx layout");

struct CgArgPlan {
    uint kind;      // 0 GPR, 1 FPR, 2 stack scalar 8B, 3 stack struct copy, 4 stack ptr
    uint reg;       // register index or stack byte offset
    int  val_slot;  // scalar value slot / ptr slot (or addr slot for agg)
    uint tid;       // argument type
    uint size;      // bytes
    uint flags;     // bit0 is_indirect_ptr, bit1 is_agg
    uint pad;
};
static_assert(sizeof(CgArgPlan) == 28, "CgArgPlan layout");

enum CgFrameKind : uchar {
    FR_BLOCK = 1,
    SF_STMT,
    SF_IF,
    SF_WHILE,
    SF_DO,
    SF_FOR,
    SF_SWITCH,
    SF_RETURN,
    FR_DECL,
    FR_EXPR,
    FR_ASSIGN,
    FR_COND,
    FR_BIN,
    FR_UNARY,
    FR_PRIMARY,
    FR_INIT,
    FR_STMT_EXPR,
    FR_ASM
};

struct CgFrame {
    uchar kind;
    uchar state;
    ushort flags;
    uint a, b, c, d;
    uint e, f, g, h;
    long l0, l1;
    CgVal v0, v1;
    uint k0, k1, k2, k3;
};
static_assert(sizeof(CgFrame) == 120, "CgFrame size");

struct CgParamTask {
    uint start;
    uint end;
    uint out_idx;
    uint pad;
};
static_assert(sizeof(CgParamTask) == 16, "CgParamTask layout");

struct CgCVal {
    ulong u;
    uint width;       // bytes 4 or 8
    uint is_unsigned;
    uint is_float;
    uint ok;
};
static_assert(sizeof(CgCVal) == 24, "CgCVal layout");

struct CgCOp {
    uchar kind;
    uchar unary;
    ushort pad;
    int  prec;
    uint width;
    uint is_unsigned;
    CgCVal a;
    CgCVal b;
};
static_assert(sizeof(CgCOp) == 64, "CgCOp layout");

struct CgDeclChunk {
    uchar op;    // 0 ptr, 1 array, 2 func
    uchar flag;  // array: vla bit0; ptr: const
    ushort pad;
    uint a;      // array len / func local param base
    uint b;      // func count | variadic<<31
    uint vstart; // VLA bound start token
    uint vend;   // VLA bound end token (before ']')
};
static_assert(sizeof(CgDeclChunk) == 20, "CgDeclChunk layout");

struct CgDeclLevel {
    uchar ptr_count;
    uchar state;
    ushort pad;
    uint ptr_quals[8];
};
static_assert(sizeof(CgDeclLevel) == 36, "CgDeclLevel layout");

struct CgDeclRes {
    uint tid;
    uint end_pos;
    uint name_off;
    uint name_len;
    ulong name_hash;
    uint have_name;
    uint is_vla;
    uint vla_start;
    uint vla_end;
    uint elem_tid;
};
static_assert(sizeof(CgDeclRes) == 48, "CgDeclRes layout");

struct CgEnv {
    // token stream
    device const uchar* tok_kind;
    device const uint*  tok_off;
    device const uint*  tok_len;
    device const ulong* tok_val;
    device const ushort* tok_flags;
    device const uint*  tok_match;
    device const uchar* src;
    // Phase 3B shared read-only arenas (TU-local base pointers)
    device const TypeRec* types;
    device const FieldRec* fields;
    device const FuncParamRec* params;
    device const SymRec* syms;
    device const uchar* synth;
    device const int32_t* sym_hash;
    device const int32_t* tag_hash;
    device const Arm64AggClass* agg;
    uint num_shared_types;
    uint num_shared_fields;
    uint num_shared_params;
    uint num_shared_syms;
    uint hash_cap;
    uint type_base;
    uint field_base;
    uint param_base;
    uint sym_base;
    uint ro_sym_base_unused;
    // job outputs
    device Arm64IrOp* ops;
    uint op_cap;
    uint cur_ops;
    device uchar* ro;
    uint ro_cap;
    uint ro_size;
    device uchar* sinit;
    uint sinit_cap;
    uint sinit_size;
    device CgStaticVar* static_vars;
    uint static_cap;
    uint num_static_vars;
    device CgSReloc* srel;
    uint srel_cap;
    uint num_srelocs;
    device CgLocalRoSym* rosyms;
    uint rosym_cap;
    uint num_rosyms;
    device CgExtSym* extsyms;
    uint extsym_cap;
    uint num_extsyms;
    // local arenas
    device TypeRec* ltypes;
    uint ltype_cap;
    uint num_ltypes;
    device FieldRec* lfields;
    uint lfield_cap;
    uint num_lfields;
    device FuncParamRec* lparams;
    uint lparam_cap;
    uint num_lparams;
    // state
    uint pos;
    uint body_end;
    uint tu_id;
    uint func_sym_idx;
    uint func_type_id;
    uint ret_tid;
    uint is_variadic;
    uint fixed_stack_bytes;
    int  va_gr_top;
    int  va_vr_top;
    int  va_gr_offs;
    int  va_vr_offs;
    uint num_labels;
    uint frame_top;
    uint frame_max;
    uint perm_frame_top;
    uint has_setjmp;
    uint opts_flags;
    uint stmt_expr_depth;
    uint last_stmt_returned;
    int  sret_slot;
    int  num_locals;
    uint has_vla;
    int  error_code;
    uint error_tok;
    uint overflow_flags;
    uint fatal;
    uint arg_top;
    uint pfx_top;
    uint goto_count;
    uint loop_count;
    uint switch_count;
    uint sw_case_top;
    uint task_head;
    uint task_tail;
    uint nchunks;
    int  lsp; // unused
    uint pending_decl_align;
    uint pending_decl_cleanup;
    CgDeclRes dres;
    CgDeclChunk dchunks[16];
    CgDeclLevel dlevels[8];
    CgParamTask tasks[CG_MAX_TASKS];
    CgPfx pfx[CG_MAX_PFX];
    CgLoopCtx loops[CG_MAX_LOOPS];
    CgSwitchCtx switches[CG_MAX_SWITCH];
    CgCaseEntry sw_cases[CG_MAX_SWITCH_CASES];
    CgLabelInfo gotos[CG_MAX_GOTOS];
    CgArgPlan plan[CG_MAX_ARGS];
    CgVal ret_val;
    uint cur_frame_depth;
    CgCVal sv[48];
    CgCOp sop[48];
    CgCVal fv[48];
    CgCOp fop[48];
};

struct CgScratch {
    CgEnv E;
    CgLocal locals[CG_MAX_LOCALS];
    CgFrame frames[CG_MAX_FRAMES];
    CgVal args[CG_MAX_ARGS];
    uchar tmpstr[CG_MAX_TMPSTR];
    uint sp;
    uint pad;
};

static_assert(sizeof(CgScratch) <= CG_JOB_SCRATCH_BYTES, "CgScratch exceeds scratch stride");

// ============================================================
// Token helpers
// ============================================================
inline uchar cgk(device CgEnv* E, uint i) {
    if (i >= E->body_end + 1u) return (uchar)TK_EOF;
    return E->tok_kind[i];
}
inline uint cg_tok_int128_unsigned(device CgEnv* E, uint pos) {
    if (pos > E->body_end || E->tok_kind[pos] != (uchar)TK_INT128) return 0u;
    if (E->tok_len[pos] >= 3u && E->src[E->tok_off[pos] + 2u] == (uchar)'u') return 1u;
    return 0u;
}
inline uint cg_off(device CgEnv* E, uint i) { return E->tok_off[i]; }
inline uint cg_len(device CgEnv* E, uint i) { return E->tok_len[i]; }
inline ulong cg_hash_tok(device CgEnv* E, uint i) {
    return decl_hash_src(E->src, E->tok_off[i], E->tok_len[i]);
}
inline uint cg_find_match(device CgEnv* E, uint open_pos) {
    uchar k0 = cgk(E, open_pos);
    if (k0 == (uchar)TK_LBRACE) {
        uint m = E->tok_match[open_pos];
        if (m != 0xFFFFFFFFu && m > open_pos && m <= E->body_end) return m;
    }
    int depth = 1;
    uint i = open_pos + 1u;
    while (i <= E->body_end) {
        uchar k = E->tok_kind[i];
        if (k == (uchar)TK_LPAREN || k == (uchar)TK_LBRACK || k == (uchar)TK_LBRACE) depth++;
        else if (k == (uchar)TK_RPAREN || k == (uchar)TK_RBRACK || k == (uchar)TK_RBRACE) {
            depth--;
            if (depth == 0) return i;
        }
        i++;
    }
    return open_pos;
}

inline void cg_set_error(device CgEnv* E, int code, uint tok) {
    if (E->error_code == CG_OK) {
        E->error_code = code;
        E->error_tok = tok;
    }
    E->fatal = 1u;
}
inline void cg_set_overflow(device CgEnv* E, uint bit) {
    E->overflow_flags |= bit;
    if (E->error_code == CG_OK) {
        E->error_code = CG_ERR_NOMEM;
        E->error_tok = E->pos;
    }
    E->fatal = 1u;
}

// ============================================================
// IR emission primitives
// ============================================================
inline void cg_op(device CgEnv* E, uchar op, uchar r1, uchar r2, uchar r3,
                  uint aux, ulong imm)
{
    if (E->fatal) return;
    if (E->cur_ops >= E->op_cap) { cg_set_overflow(E, CG_OVF_OPS); return; }
    Arm64IrOp o;
    o.op = op; o.r1 = r1; o.r2 = r2; o.r3 = r3; o.aux = aux; o.imm = imm;
    E->ops[E->cur_ops++] = o;
}

inline void cg_mov_imm64(device CgEnv* E, uchar r, ulong v) {
    cg_op(E, (uchar)A64_IR_MOV_IMM64, r, 0, 0, 0, v);
}
inline void cg_mov_imm32(device CgEnv* E, uchar r, uint v) {
    cg_op(E, (uchar)A64_IR_MOV_IMM32, r, 0, 0, 0, (ulong)v);
}
inline void cg_lea(device CgEnv* E, uchar r, long off) {
    cg_op(E, (uchar)A64_IR_LEA_FP, r, 0, 0, 0, (ulong)off);
}
inline void cg_add_imm64(device CgEnv* E, uchar rd, uchar rn, long v) {
    cg_op(E, (uchar)A64_IR_ADD_IMM64, rd, rn, 0, 0, (ulong)v);
}
inline void cg_sub_imm64(device CgEnv* E, uchar rd, uchar rn, long v) {
    cg_op(E, (uchar)A64_IR_SUB_IMM64, rd, rn, 0, 0, (ulong)v);
}
inline void cg_add_imm32(device CgEnv* E, uchar rd, uchar rn, long v) {
    cg_op(E, (uchar)A64_IR_ADD_IMM32, rd, rn, 0, 0, (ulong)v);
}
inline void cg_sub_imm32(device CgEnv* E, uchar rd, uchar rn, long v) {
    cg_op(E, (uchar)A64_IR_SUB_IMM32, rd, rn, 0, 0, (ulong)v);
}
inline void cg_alu(device CgEnv* E, uchar op, uchar rd, uchar rn, uchar rm) {
    cg_op(E, op, rd, rn, rm, 0, 0);
}
inline void cg_cmp64(device CgEnv* E, uchar rn, uchar rm) {
    cg_op(E, (uchar)A64_IR_CMP64, 0, rn, rm, 0, 0);
}
inline void cg_cmp32(device CgEnv* E, uchar rn, uchar rm) {
    cg_op(E, (uchar)A64_IR_CMP32, 0, rn, rm, 0, 0);
}
inline void cg_cmp_imm64(device CgEnv* E, uchar rn, long v) {
    cg_op(E, (uchar)A64_IR_CMP_IMM64, 0, rn, 0, 0, (ulong)v);
}
inline void cg_cset(device CgEnv* E, uchar rd, uchar cc) {
    cg_op(E, (uchar)A64_IR_CSET, rd, cc, 0, 0, 0);
}
inline void cg_branch(device CgEnv* E, uint label) {
    cg_op(E, (uchar)A64_IR_B, 0, 0, 0, label, 0);
}
inline void cg_bcond(device CgEnv* E, uchar cc, uint label) {
    cg_op(E, (uchar)A64_IR_B_COND, cc, 0, 0, label, 0);
}
inline void cg_cbz32(device CgEnv* E, uchar r, uint label) {
    cg_op(E, (uchar)A64_IR_CBZ32, r, 0, 0, label, 0);
}
inline void cg_cbnz32(device CgEnv* E, uchar r, uint label) {
    cg_op(E, (uchar)A64_IR_CBNZ32, r, 0, 0, label, 0);
}
inline void cg_label_op(device CgEnv* E, uint label) {
    cg_op(E, (uchar)A64_IR_LABEL, 0, 0, 0, label, 0);
}
inline uint cg_new_label(device CgEnv* E) {
    if (E->num_labels >= 131072u) { cg_set_overflow(E, CG_OVF_LABELS); return 0u; }
    return E->num_labels++;
}
inline void cg_load_x(device CgEnv* E, uchar rd, int slot, uint tid);
inline void cg_store_x(device CgEnv* E, uchar rs, int slot, uint tid);
inline void cg_load_fp(device CgEnv* E, uchar vd, int slot, uint tid);
inline void cg_store_fp(device CgEnv* E, uchar vs, int slot, uint tid);

// ============================================================
// Frame allocator (single monotonic x29-negative arena)
// ============================================================
inline int cg_alloc_frame(device CgEnv* E, uint size, uint align) {
    if (size == 0u) size = 1u;
    if (align == 0u) align = 1u;
    if (align > 16u) align = 16u;
    // align is a power of two for all C object types
    uint top = E->frame_top;
    uint rem = (top + size) % align;
    uint newtop = top + size;
    if (rem != 0u) newtop += (align - rem);
    if (newtop > 0x7FFFF000u) { cg_set_overflow(E, CG_OVF_FRAME); return 0; }
    E->frame_top = newtop;
    if (newtop > E->frame_max) E->frame_max = newtop;
    if (E->has_setjmp != 0u && newtop > E->perm_frame_top) E->perm_frame_top = newtop;
    return -(int)newtop;
}

inline int cg_alloc_perm_frame(device CgEnv* E, uint size, uint align) {
    int off = cg_alloc_frame(E, size, align);
    if (E->frame_top > E->perm_frame_top) E->perm_frame_top = E->frame_top;
    return off;
}

// ============================================================
// Type helpers (shared TU arenas + job-local tagged arenas)
// ============================================================
inline TypeRec cg_trec(device CgEnv* E, uint tid) {
    if ((tid & CG_LOCAL_TAG) != 0u) {
        uint idx = tid & CG_LOCAL_INDEX_MASK;
        if (idx < E->num_ltypes) return E->ltypes[idx];
    } else if (tid < E->num_shared_types) {
        return E->types[tid];
    }
    return E->types[TID_I32];
}
inline uint cg_tid_valid(device CgEnv* E, uint tid) {
    if ((tid & CG_LOCAL_TAG) != 0u) return ((tid & CG_LOCAL_INDEX_MASK) < E->num_ltypes) ? 1u : 0u;
    return (tid < E->num_shared_types) ? 1u : 0u;
}
inline uint cg_tsize(device CgEnv* E, uint tid) {
    TypeRec t = cg_trec(E, tid);
    return t.size;
}
inline uint cg_talign(device CgEnv* E, uint tid) {
    TypeRec t = cg_trec(E, tid);
    return (t.align == 0u) ? 1u : (uint)t.align;
}
inline uint cg_kind(device CgEnv* E, uint tid) {
    return (uint)cg_trec(E, tid).kind;
}
inline uint cg_is_unsigned_tid(device CgEnv* E, uint tid) {
    TypeRec t = cg_trec(E, tid);
    if (t.kind == TY_BOOL) return 1u;
    if (t.kind == TY_PTR || t.kind == TY_VA_LIST || t.kind == TY_FUNC || t.kind == TY_ARRAY) return 1u;
    return (t.is_unsigned != 0u) ? 1u : 0u;
}
inline uint cg_is_float_tid(device CgEnv* E, uint tid) {
    uchar k = cg_trec(E, tid).kind;
    return (k == TY_F32 || k == TY_F64 || k == TY_F80) ? 1u : 0u;
}
inline uint cg_is_int_tid(device CgEnv* E, uint tid) {
    uchar k = cg_trec(E, tid).kind;
    if (k == TY_BOOL || (k >= TY_I8 && k <= TY_U64) || k == TY_ENUM ||
        k == TY_I128 || k == TY_U128) return 1u;
    return 0u;
}
inline uint cg_is_i128_tid(device CgEnv* E, uint tid) {
    uchar k = cg_trec(E, tid).kind;
    return (k == TY_I128 || k == TY_U128) ? 1u : 0u;
}
inline uint cg_is_ptr_tid(device CgEnv* E, uint tid) {
    return (cg_trec(E, tid).kind == TY_PTR) ? 1u : 0u;
}
inline uint cg_is_valist_agg(device CgEnv* E, uint tid) {
    TypeRec t = cg_trec(E, tid);
    return (t.kind == TY_VA_LIST && t.size > 8u) ? 1u : 0u;
}
inline uint cg_is_scalar_tid(device CgEnv* E, uint tid) {
    if (cg_is_int_tid(E, tid) || cg_is_float_tid(E, tid)) return 1u;
    TypeRec t = cg_trec(E, tid);
    return (t.kind == TY_PTR || (t.kind == TY_VA_LIST && t.size <= 8u)) ? 1u : 0u;
}
inline uint cg_is_agg_tid(device CgEnv* E, uint tid) {
    TypeRec t = cg_trec(E, tid);
    return (t.kind == TY_STRUCT || t.kind == TY_UNION || (t.kind == TY_VA_LIST && t.size > 8u)) ? 1u : 0u;
}
inline uint cg_is_array_tid(device CgEnv* E, uint tid) {
    return (cg_trec(E, tid).kind == TY_ARRAY) ? 1u : 0u;
}
inline uint cg_is_func_tid(device CgEnv* E, uint tid) {
    return (cg_trec(E, tid).kind == TY_FUNC) ? 1u : 0u;
}

inline uint cg_alloc_ltype(device CgEnv* E, uchar kind) {
    if (E->num_ltypes >= E->ltype_cap) { cg_set_overflow(E, CG_OVF_LTYPE); return TID_I32; }
    TypeRec t;
    t.align = 1u; t._pad0 = 0u; t.size = 0u; t.base = 0u; t.array_len = 0u;
    t.members_start = 0u; t.members_count = 0u; t.ptr_tid = 0xFFFFFFFFu;
    t.kind = kind; t.is_unsigned = 0u; t.is_variadic = 0u; t.is_complete = 1u;
    t.is_packed = 0u; t.is_const = 0u; t.is_transparent = 0u; t._pad1 = 0u;
    uint idx = E->num_ltypes++;
    E->ltypes[idx] = t;
    return CG_LOCAL_TAG | idx;
}

inline uint cg_make_ptr(device CgEnv* E, uint base_tid) {
    if (base_tid == TID_VOID) return TID_PTR;
    if ((base_tid & CG_LOCAL_TAG) == 0u && base_tid < E->num_shared_types) {
        uint cached = E->types[base_tid].ptr_tid;
        if (cached != 0xFFFFFFFFu && cached < E->num_shared_types) return cached;
    }
    // dedupe inside local arena
    for (uint i = 0u; i < E->num_ltypes; i++) {
        TypeRec t = E->ltypes[i];
        if (t.kind == TY_PTR && t.base == base_tid && t.ptr_tid == 0xFFFFFFFFu) {
            return CG_LOCAL_TAG | i;
        }
    }
    uint id = cg_alloc_ltype(E, (uchar)TY_PTR);
    if ((id & CG_LOCAL_TAG) == 0u) return id;
    TypeRec t = E->ltypes[id & CG_LOCAL_INDEX_MASK];
    t.size = 8u; t.align = 8u; t.base = base_tid; t.is_complete = 1u;
    E->ltypes[id & CG_LOCAL_INDEX_MASK] = t;
    return id;
}

inline uint cg_make_array(device CgEnv* E, uint elem_tid, uint len) {
    uint id = cg_alloc_ltype(E, (uchar)TY_ARRAY);
    if ((id & CG_LOCAL_TAG) == 0u) return id;
    TypeRec et = cg_trec(E, elem_tid);
    TypeRec t = E->ltypes[id & CG_LOCAL_INDEX_MASK];
    t.base = elem_tid;
    t.array_len = len;
    t.align = (et.align == 0u) ? 1u : et.align;
    ulong sz = (ulong)et.size * (ulong)len;
    if (sz > 0xFFFFFFFFUL) { cg_set_overflow(E, CG_OVF_LTYPE); sz = 0xFFFFFFFFUL; }
    t.size = (uint)sz;
    t.is_complete = (len != 0u) ? 1u : 0u;
    E->ltypes[id & CG_LOCAL_INDEX_MASK] = t;
    return id;
}

inline uint cg_alloc_lparam(device CgEnv* E, uint count) {
    if (E->num_lparams + count > E->lparam_cap) { cg_set_overflow(E, CG_OVF_LPARAM); return 0u; }
    uint base = E->num_lparams;
    for (uint i = 0u; i < count; i++) {
        FuncParamRec pr;
        pr.name_hash = 0UL; pr.name_off = 0u; pr.name_len = 0u;
        pr.type_id = TID_I32; pr._pad = 0u;
        E->lparams[base + i] = pr;
    }
    E->num_lparams = base + count;
    return base;
}

inline uint cg_make_func(device CgEnv* E, uint ret_tid, uint lparam_base,
                         uint count, uint is_variadic)
{
    uint id = cg_alloc_ltype(E, (uchar)TY_FUNC);
    if ((id & CG_LOCAL_TAG) == 0u) return id;
    TypeRec t = E->ltypes[id & CG_LOCAL_INDEX_MASK];
    t.base = ret_tid;
    t.members_start = CG_LOCAL_TAG | lparam_base;
    t.members_count = count;
    t.is_variadic = (uchar)(is_variadic ? 1u : 0u);
    t.size = 0u; t.align = 1u; t.is_complete = 1u;
    E->ltypes[id & CG_LOCAL_INDEX_MASK] = t;
    return id;
}

inline FieldRec cg_get_field(device CgEnv* E, uint fi_ref) {
    if ((fi_ref & CG_LOCAL_TAG) != 0u) {
        uint idx = fi_ref & CG_LOCAL_INDEX_MASK;
        if (idx < E->num_lfields) return E->lfields[idx];
    } else if (fi_ref < E->num_shared_fields) {
        return E->fields[fi_ref];
    }
    FieldRec f;
    f.name_hash = 0UL; f.name_off = 0u; f.name_len = 0u; f.type_id = TID_I32;
    f.offset = 0u; f.bit_offset = 0u; f.bit_width = 0u; f.is_anon = 0u; f._pad = 0u;
    return f;
}
inline FuncParamRec cg_get_param(device CgEnv* E, uint pi_ref) {
    if ((pi_ref & CG_LOCAL_TAG) != 0u) {
        uint idx = pi_ref & CG_LOCAL_INDEX_MASK;
        if (idx < E->num_lparams) return E->lparams[idx];
    } else if (pi_ref < E->num_shared_params) {
        return E->params[pi_ref];
    }
    FuncParamRec p;
    p.name_hash = 0UL; p.name_off = 0u; p.name_len = 0u; p.type_id = TID_I32; p._pad = 0u;
    return p;
}

// Find a field (including anonymous member traversal). Returns 1 if found.
// out_off: accumulated byte offset from root; out_field: FieldRec copy (leaf).
inline uint cg_find_field(device CgEnv* E, uint root_tid, ulong nhash,
                          uint name_off, uint name_len,
                          thread uint* out_off, thread FieldRec* out_field)
{
    uint st_tid[16];
    uint st_base[16];
    uint st_pos[16];
    uint st_end[16];
    int sp = 1;
    if (!cg_tid_valid(E, root_tid)) return 0u;
    TypeRec rt = cg_trec(E, root_tid);
    if (rt.kind != TY_STRUCT && rt.kind != TY_UNION) return 0u;
    uint ms = rt.members_start;
    uint mc = rt.members_count;
    uint fi_base = ms & CG_LOCAL_INDEX_MASK;
    uint fi_tag = ms & CG_LOCAL_TAG;
    st_tid[0] = root_tid; st_base[0] = 0u; st_pos[0] = fi_base; st_end[0] = fi_base + mc;
    while (sp > 0) {
        int lv = sp - 1;
        if (st_pos[lv] >= st_end[lv]) { sp--; continue; }
        uint fi = st_pos[lv];
        st_pos[lv] = fi + 1u;
        // Recompute field ref for this level (local vs shared)
        uint lv_tid = st_tid[lv];
        TypeRec lt = cg_trec(E, lv_tid);
        uint lv_ms = lt.members_start;
        uint lv_tag = (lv_ms & CG_LOCAL_TAG);
        uint lv_base = lv_ms & CG_LOCAL_INDEX_MASK;
        uint fi_ref = lv_tag ? (CG_LOCAL_TAG | (lv_base + (fi - lv_base))) : fi;
        (void)fi_tag; (void)fi_base;
        FieldRec f = cg_get_field(E, fi_ref);
        if (f.name_len != 0u && f.name_hash == nhash && f.name_len == name_len) {
            uint ok = 1u;
            for (uint k = 0u; k < name_len; k++) {
                if (E->src[f.name_off + k] != E->src[name_off + k]) { ok = 0u; break; }
            }
            if (ok != 0u) {
                if (out_off) *out_off = st_base[lv] + f.offset;
                if (out_field) *out_field = f;
                return 1u;
            }
        }
        if (f.is_anon != 0u) {
            TypeRec ft = cg_trec(E, f.type_id);
            if ((ft.kind == TY_STRUCT || ft.kind == TY_UNION) && sp < 16) {
                uint cms = ft.members_start;
                uint ctag = cms & CG_LOCAL_TAG;
                uint cbase = cms & CG_LOCAL_INDEX_MASK;
                st_tid[sp] = f.type_id;
                st_base[sp] = st_base[lv] + f.offset;
                st_pos[sp] = cbase;
                st_end[sp] = cbase + ft.members_count;
                (void)ctag;
                sp++;
            }
        }
    }
    return 0u;
}

// Integer promotions / usual arithmetic conversions using tagged types.
inline uint cg_int_promote(device CgEnv* E, uint tid) {
    if (!cg_tid_valid(E, tid)) return TID_I32;
    TypeRec t = cg_trec(E, tid);
    switch (t.kind) {
        case TY_BOOL:
        case TY_I8: case TY_U8:
        case TY_I16: case TY_U16:
            return TID_I32;
        case TY_ENUM:
            if (t.size >= 8u) return t.is_unsigned ? TID_U64 : TID_I64;
            return t.is_unsigned ? TID_U32 : TID_I32;
        case TY_I32: return TID_I32;
        case TY_U32: return TID_U32;
        case TY_I64: return TID_I64;
        case TY_U64: return TID_U64;
        case TY_I128: return TID_I128;
        case TY_U128: return TID_U128;
        default: return tid;
    }
}
inline int cg_int_rank(uchar k) {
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
inline uint cg_kind_to_builtin(uchar k, uint is_unsigned) {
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
        case TY_I128: return TID_I128;
        case TY_U128: return TID_U128;
        case TY_F32: return TID_F32;
        case TY_F64: return TID_F64;
        case TY_F80: return TID_F64;
        default: return is_unsigned ? TID_U64 : TID_I64;
    }
}
inline uint cg_usual_arith(device CgEnv* E, uint a, uint b) {
    if (!cg_tid_valid(E, a)) return TID_I32;
    if (!cg_tid_valid(E, b)) return TID_I32;
    TypeRec ta = cg_trec(E, a);
    TypeRec tb = cg_trec(E, b);
    uint fa = cg_is_float_tid(E, a);
    uint fb = cg_is_float_tid(E, b);
    if (fa != 0u || fb != 0u) {
        if ((fa && ta.kind == TY_F80) || (fb && tb.kind == TY_F80)) return TID_F64;
        if ((fa && ta.kind == TY_F64) || (fb && tb.kind == TY_F64)) return TID_F64;
        if ((fa && ta.kind == TY_F32) || (fb && tb.kind == TY_F32)) return TID_F32;
    }
    uint pa = cg_int_promote(E, a);
    uint pb = cg_int_promote(E, b);
    if (pa == pb) return pa;
    TypeRec tpa = cg_trec(E, pa);
    TypeRec tpb = cg_trec(E, pb);
    int ra = cg_int_rank(tpa.kind);
    int rb = cg_int_rank(tpb.kind);
    uint ua = tpa.is_unsigned ? 1u : 0u;
    uint ub = tpb.is_unsigned ? 1u : 0u;
    if (ua == ub) return (ra >= rb) ? pa : pb;
    uint uu = ua ? pa : pb;
    uint ss = ua ? pb : pa;
    int ru = ua ? ra : rb;
    int rs = ua ? rb : ra;
    if (ru >= rs) return uu;
    TypeRec tu = ua ? tpa : tpb;
    TypeRec ts = ua ? tpb : tpa;
    if (ts.size > tu.size) return ss;
    return cg_kind_to_builtin(ts.kind, 1u);
}

// ============================================================
// Load / store by type (slot is x29-relative negative offset)
// ============================================================
inline uchar cg_mem_load_op_kind(device CgEnv* E, uint tid) {
    TypeRec t = cg_trec(E, tid);
    uint sz = t.size;
    uint uns = t.is_unsigned;
    if (t.kind == TY_BOOL) return (uchar)A64_IR_LDRB;
    if (t.kind == TY_PTR || t.kind == TY_VA_LIST || t.kind == TY_ARRAY || t.kind == TY_FUNC) return (uchar)A64_IR_LDR64;
    if (t.kind == TY_F32 || t.kind == TY_F64 || t.kind == TY_F80) return (uchar)A64_IR_LDR64;
    if (sz == 1u) return uns ? (uchar)A64_IR_LDRB : (uchar)A64_IR_LDRSB;
    if (sz == 2u) return uns ? (uchar)A64_IR_LDRH : (uchar)A64_IR_LDRSH;
    if (sz == 4u) return uns ? (uchar)A64_IR_LDR32 : (uchar)A64_IR_LDRSW;
    return (uchar)A64_IR_LDR64;
}

inline void cg_load_x(device CgEnv* E, uchar rd, int slot, uint tid) {
    TypeRec t = cg_trec(E, tid);
    if (t.kind == TY_PTR || t.kind == TY_VA_LIST || t.kind == TY_ARRAY || t.kind == TY_FUNC) {
        cg_op(E, (uchar)A64_IR_LDR64, rd, (uchar)A64_X29, 0, 0, (ulong)(long)slot);
        return;
    }
    uchar op = cg_mem_load_op_kind(E, tid);
    cg_op(E, op, rd, (uchar)A64_X29, 0, 0, (ulong)(long)slot);
}
inline void cg_store_x(device CgEnv* E, uchar rs, int slot, uint tid) {
    uint sz = cg_trec(E, tid).size;
    uchar op;
    if (sz == 1u) op = (uchar)A64_IR_STRB;
    else if (sz == 2u) op = (uchar)A64_IR_STRH;
    else if (sz == 4u) op = (uchar)A64_IR_STR32;
    else op = (uchar)A64_IR_STR64;
    cg_op(E, op, rs, (uchar)A64_X29, 0, 0, (ulong)(long)slot);
}
inline void cg_load_fp(device CgEnv* E, uchar vd, int slot, uint tid) {
    uchar op = (cg_trec(E, tid).size <= 4u) ? (uchar)A64_IR_FLDR32 : (uchar)A64_IR_FLDR64;
    cg_op(E, op, vd, (uchar)A64_X29, 0, 0, (ulong)(long)slot);
}
inline void cg_store_fp(device CgEnv* E, uchar vs, int slot, uint tid) {
    uchar op = (cg_trec(E, tid).size <= 4u) ? (uchar)A64_IR_FSTR32 : (uchar)A64_IR_FSTR64;
    cg_op(E, op, vs, (uchar)A64_X29, 0, 0, (ulong)(long)slot);
}

// Load/store through arbitrary GP base register
inline void cg_load_x_base(device CgEnv* E, uchar rd, uchar base, long off, uint tid) {
    TypeRec t = cg_trec(E, tid);
    uchar op = cg_mem_load_op_kind(E, tid);
    if (t.kind == TY_PTR || t.kind == TY_VA_LIST || t.kind == TY_ARRAY || t.kind == TY_FUNC)
        op = (uchar)A64_IR_LDR64;
    cg_op(E, op, rd, base, 0, 0, (ulong)off);
}
inline void cg_store_x_base(device CgEnv* E, uchar rs, uchar base, long off, uint tid) {
    uint sz = cg_trec(E, tid).size;
    uchar op;
    if (sz == 1u) op = (uchar)A64_IR_STRB;
    else if (sz == 2u) op = (uchar)A64_IR_STRH;
    else if (sz == 4u) op = (uchar)A64_IR_STR32;
    else op = (uchar)A64_IR_STR64;
    cg_op(E, op, rs, base, 0, 0, (ulong)off);
}
inline void cg_load_fp_base(device CgEnv* E, uchar vd, uchar base, long off, uint tid) {
    uchar op = (cg_trec(E, tid).size <= 4u) ? (uchar)A64_IR_FLDR32 : (uchar)A64_IR_FLDR64;
    cg_op(E, op, vd, base, 0, 0, (ulong)off);
}
inline void cg_store_fp_base(device CgEnv* E, uchar vs, uchar base, long off, uint tid) {
    uchar op = (cg_trec(E, tid).size <= 4u) ? (uchar)A64_IR_FSTR32 : (uchar)A64_IR_FSTR64;
    cg_op(E, op, vs, base, 0, 0, (ulong)off);
}
// 128-bit scalar (16-byte, little-endian: lo at +0, hi at +8)
inline void cg_load128_slot(device CgEnv* E, uchar rlo, uchar rhi, int slot) {
    cg_op(E, (uchar)A64_IR_LDR64, rlo, (uchar)A64_X29, 0, 0, (ulong)(long)slot);
    cg_op(E, (uchar)A64_IR_LDR64, rhi, (uchar)A64_X29, 0, 0, (ulong)(long)(slot + 8));
}
inline void cg_store128_slot(device CgEnv* E, uchar rlo, uchar rhi, int slot) {
    cg_op(E, (uchar)A64_IR_STR64, rlo, (uchar)A64_X29, 0, 0, (ulong)(long)slot);
    cg_op(E, (uchar)A64_IR_STR64, rhi, (uchar)A64_X29, 0, 0, (ulong)(long)(slot + 8));
}
inline void cg_load128_base(device CgEnv* E, uchar rlo, uchar rhi, uchar base, long off) {
    cg_op(E, (uchar)A64_IR_LDR64, rlo, base, 0, 0, (ulong)off);
    cg_op(E, (uchar)A64_IR_LDR64, rhi, base, 0, 0, (ulong)(off + 8L));
}
inline void cg_store128_base(device CgEnv* E, uchar rlo, uchar rhi, uchar base, long off) {
    cg_op(E, (uchar)A64_IR_STR64, rlo, base, 0, 0, (ulong)off);
    cg_op(E, (uchar)A64_IR_STR64, rhi, base, 0, 0, (ulong)(off + 8L));
}

inline CgVal cg_make_void_val() {
    CgVal v;
    v.tid = TID_VOID; v.slot = 0; v.kind = CG_VK_SCALAR; v.flags = 0u;
    v.sym_aux = 0u; v.bf_off = 0u; v.bf_width = 0u;
    return v;
}

inline CgVal cg_new_scalar_val(device CgEnv* E, uint tid) {
    uint sz = cg_tsize(E, tid);
    if (sz == 0u) sz = 1u;
    uint al = cg_talign(E, tid);
    if (cg_is_i128_tid(E, tid) != 0u) { if (sz < 16u) sz = 16u; if (al < 16u) al = 16u; }
    int slot = cg_alloc_frame(E, sz, al);
    CgVal v;
    v.tid = tid; v.slot = slot; v.kind = CG_VK_SCALAR; v.flags = 0u;
    v.sym_aux = 0u; v.bf_off = 0u; v.bf_width = 0u;
    return v;
}

// Emit address of local slot into a fresh 8-byte address slot.
inline int cg_addr_of_local_slot(device CgEnv* E, int obj_off) {
    int as = cg_alloc_frame(E, 8u, 8u);
    cg_lea(E, (uchar)A64_X0, (long)obj_off);
    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)as);
    return as;
}

// ============================================================
// Forward declarations (strict DAG, no recursion)
// ============================================================
inline CgVal cg_to_rvalue(device CgEnv* E, CgVal v);
inline CgVal cg_cast_scalar(device CgEnv* E, CgVal rv, uint dst_tid);
inline CgVal cg_convert(device CgEnv* E, CgVal v, uint dst_tid);
inline CgVal cg_bool_truth(device CgEnv* E, CgVal v);
inline CgVal cg_bitfield_read(device CgEnv* E, CgVal lv);
inline void cg_bitfield_write(device CgEnv* E, CgVal lv, CgVal rv);
inline void cg_emit_copy_bytes(device CgEnv* E, int dst_addr_slot, int src_addr_slot, uint size);
inline void cg_emit_zero_bytes(device CgEnv* E, int addr_slot, uint size);
inline CgVal cg_emit_binary(device CgEnv* E, uchar tok, CgVal lhs, CgVal rhs);
inline CgVal cg_emit_incdec(device CgEnv* E, CgVal lv, int delta, uint is_post);
inline CgVal cg_emit_call(device CgEnv* E, uint fn_tid, uint callee_has_sym,
                          uint sym_aux, int callee_slot, CgVal* args, uint nargs);
inline CgVal cg_init_eval_scalar(device CgEnv* E, uint tid);
inline uint cg_looks_like_type_start(device CgEnv* E, uint pos);
inline uint cg_parse_decl_leaf(device CgEnv* E, uint start, uint limit, uint base_tid,
                               uint allow_name, uint is_param);
inline void cg_drain_param_tasks(device CgEnv* E);
inline CgCVal cg_eval_const_cval(device CgEnv* E, uint start, uint end);
inline void cg_eval_const_range(device CgEnv* E, uint start, uint end,
                                thread ulong* out_val, thread uint* out_ok);
inline uint cg_parse_type_name_leaf(device CgEnv* E, uint pos, uint limit, thread uint* out_end);
inline uint cg_specs_leaf(device CgEnv* E, uint pos, uint limit, thread uint* out_pos);
inline uint cg_typeof_expr_leaf(device CgEnv* E, uint s, uint e);
inline ulong cg_eval_object_size(device CgEnv* E, uint arg0_s, uint arg0_e, ulong mode_t);
inline uint cg_is_dyn_obj_size_tok(device CgEnv* E, uint pos);
inline void cg_obj_const_u64_leaf(device CgEnv* E, uint s, uint e,
                                  thread ulong* out_v, thread uint* out_ok);

// ============================================================
// Constant expression evaluators (iterative shunting-yard, leaf)
// ============================================================
inline int cg_tok_bin_prec(uchar k) {
    switch (k) {
        case TK_COMMA: return 1;
        case TK_QUEST: case TK_COLON: return 2;
        case TK_LOR: return 3;
        case TK_LAND: return 4;
        case TK_PIPE: return 5;
        case TK_CARET: return 6;
        case TK_AMP: return 7;
        case TK_EQ: case TK_NE: return 8;
        case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 9;
        case TK_SHL: case TK_SHR: return 10;
        case TK_PLUS: case TK_MINUS: return 11;
        case TK_STAR: case TK_SLASH: case TK_PERCENT: return 12;
        default: return 0;
    }
}
constant uchar CGO_LPAREN = 250u;
constant uchar CGO_QUESTION = 251u;
constant uchar CGO_COLON = 252u;
constant uchar CGO_CAST = 253u;

inline CgCVal cg_cval_int(ulong v, uint width, uint uns) {
    CgCVal r;
    r.u = v; r.width = width; r.is_unsigned = uns; r.is_float = 0u; r.ok = 1u;
    if (width == 4u) r.u &= 0xFFFFFFFFUL;
    return r;
}
inline CgCVal cg_cval_bad() {
    CgCVal r; r.u = 0UL; r.width = 4u; r.is_unsigned = 0u; r.is_float = 0u; r.ok = 0u;
    return r;
}
inline long cg_cval_signed(CgCVal v) {
    if (v.width == 4u) return (long)(int)(uint)(v.u & 0xFFFFFFFFUL);
    return (long)v.u;
}
inline ulong cg_cval_bits(CgCVal v) {
    if (v.width == 4u) return v.u & 0xFFFFFFFFUL;
    return v.u;
}
inline void cg_cval_truth(CgCVal v, thread CgCVal* out) {
    if (!v.ok) { *out = v; return; }
    uint t = 0u;
    if (v.is_float) t = ((v.u & 0x7FFFFFFFFFFFFFFFUL) != 0UL) ? 1u : 0u;
    else t = (cg_cval_bits(v) != 0UL) ? 1u : 0u;
    *out = cg_cval_int((ulong)t, 4u, 0u);
}

inline CgCVal cg_cval_unary(uchar kind, CgCVal v) {
    if (!v.ok) return v;
    if (kind == (uchar)TK_PLUS) return v;
    if (kind == (uchar)TK_BANG) {
        CgCVal t; cg_cval_truth(v, &t);
        return cg_cval_int((t.u == 0UL) ? 1UL : 0UL, 4u, 0u);
    }
    if (kind == (uchar)TK_MINUS) {
        if (v.is_float) {
            CgCVal r = v;
            r.u ^= (v.width <= 4u) ? 0x80000000UL : 0x8000000000000000UL;
            return r;
        }
        ulong b = cg_cval_bits(v);
        ulong r = (~b + 1UL);
        if (v.width == 4u) r &= 0xFFFFFFFFUL;
        return cg_cval_int(r, v.width, v.is_unsigned);
    }
    if (kind == (uchar)TK_TILDE) {
        if (v.is_float) return cg_cval_bad();
        ulong b = cg_cval_bits(v);
        ulong r = ~b;
        if (v.width == 4u) r &= 0xFFFFFFFFUL;
        return cg_cval_int(r, v.width, v.is_unsigned);
    }
    return cg_cval_bad();
}

inline ulong cg_cval_to_f64_bits(CgCVal v) {
    if (v.is_float) {
        return (v.width <= 4u) ? f32_bits_to_f64_bits((uint)(v.u & 0xFFFFFFFFUL)) : v.u;
    }
    if (v.is_unsigned) return u64_to_f64_bits(cg_cval_bits(v));
    return i64_to_f64_bits(cg_cval_signed(v));
}

inline CgCVal cg_cval_make_f64(ulong bits) {
    CgCVal r;
    r.u = bits; r.width = 8u; r.is_unsigned = 0u; r.is_float = 1u; r.ok = 1u;
    return r;
}

inline CgCVal cg_cval_binary(uchar kind, CgCVal a, CgCVal b) {
    if (!a.ok || !b.ok) return cg_cval_bad();
    if (a.is_float || b.is_float) {
        ulong fa = cg_cval_to_f64_bits(a);
        ulong fb = cg_cval_to_f64_bits(b);
        if (kind == (uchar)TK_PLUS)  return cg_cval_make_f64(f64_bits_add(fa, fb));
        if (kind == (uchar)TK_MINUS) return cg_cval_make_f64(f64_bits_sub(fa, fb));
        if (kind == (uchar)TK_STAR)  return cg_cval_make_f64(f64_bits_mul(fa, fb));
        if (kind == (uchar)TK_SLASH) return cg_cval_make_f64(f64_bits_div(fa, fb));
        if (kind == (uchar)TK_COMMA) return b;
        return cg_cval_bad();
    }
    uint w, uns;
    if (a.width != b.width) {
        w = (a.width > b.width) ? a.width : b.width;
        if (w > 16u) w = 16u;
        uns = (a.width >= b.width) ? a.is_unsigned : b.is_unsigned;
    } else {
        w = a.width;
        uns = (a.is_unsigned || b.is_unsigned) ? 1u : 0u;
    }
    ulong ua = cg_cval_bits(a), ub = cg_cval_bits(b);
    if (w == 4u) { ua &= 0xFFFFFFFFUL; ub &= 0xFFFFFFFFUL; }
    long sa = (w == 4u) ? (long)(int)(uint)ua : (long)ua;
    long sb = (w == 4u) ? (long)(int)(uint)ub : (long)ub;
    ulong r = 0UL;
    switch (kind) {
        case TK_PLUS: r = ua + ub; break;
        case TK_MINUS: r = ua - ub; break;
        case TK_STAR: r = ua * ub; break;
        case TK_SLASH:
            if (ub == 0UL) return cg_cval_bad();
            if (uns) r = ua / ub; else r = (ulong)(sa / sb);
            break;
        case TK_PERCENT:
            if (ub == 0UL) return cg_cval_bad();
            if (uns) r = ua % ub; else r = (ulong)(sa % sb);
            break;
        case TK_SHL:
            if (ub >= (ulong)(w * 8u)) return cg_cval_bad();
            r = ua << (uint)ub; break;
        case TK_SHR:
            if (ub >= (ulong)(w * 8u)) return cg_cval_bad();
            if (uns) r = ua >> (uint)ub; else r = (ulong)(sa >> (uint)ub);
            break;
        case TK_AMP: r = ua & ub; break;
        case TK_PIPE: r = ua | ub; break;
        case TK_CARET: r = ua ^ ub; break;
        case TK_EQ: return cg_cval_int((ua == ub) ? 1UL : 0UL, 4u, 0u);
        case TK_NE: return cg_cval_int((ua != ub) ? 1UL : 0UL, 4u, 0u);
        case TK_LT: return cg_cval_int((uns ? (ua < ub) : (sa < sb)) ? 1UL : 0UL, 4u, 0u);
        case TK_LE: return cg_cval_int((uns ? (ua <= ub) : (sa <= sb)) ? 1UL : 0UL, 4u, 0u);
        case TK_GT: return cg_cval_int((uns ? (ua > ub) : (sa > sb)) ? 1UL : 0UL, 4u, 0u);
        case TK_GE: return cg_cval_int((uns ? (ua >= ub) : (sa >= sb)) ? 1UL : 0UL, 4u, 0u);
        case TK_LAND: return cg_cval_int((ua && ub) ? 1UL : 0UL, 4u, 0u);
        case TK_LOR: return cg_cval_int((ua || ub) ? 1UL : 0UL, 4u, 0u);
        case TK_COMMA: return b;
        default: return cg_cval_bad();
    }
    if (w == 4u) r &= 0xFFFFFFFFUL;
    return cg_cval_int(r, w, uns);
}

inline uint cg_classify_int_literal(device CgEnv* E, uint pos, ulong v,
                                    thread uint* out_width, thread uint* out_uns)
{
    ushort fl = E->tok_flags[pos];
    uint has_u = ((fl & (ushort)TF_UNSIGNED) != 0u) ? 1u : 0u;
    uint has_l = ((fl & ((ushort)TF_LONG | (ushort)TF_LLONG)) != 0u) ? 1u : 0u;
    uint is_hex = ((fl & (ushort)TF_HEX) != 0u) ? 1u : 0u;
    if (!is_hex) {
        uint off = E->tok_off[pos], len = E->tok_len[pos];
        if (len >= 2u && E->src[off] == (uchar)'0') {
            uchar c2 = E->src[off + 1u];
            if ((c2 >= (uchar)'0' && c2 <= (uchar)'9') || c2 == (uchar)'b' || c2 == (uchar)'B') is_hex = 1u;
        }
    }
    if (has_u != 0u) {
        if (has_l == 0u && v <= 0xFFFFFFFFUL) { *out_width = 4u; *out_uns = 1u; }
        else { *out_width = 8u; *out_uns = 1u; }
        return 0u;
    }
    if (has_l != 0u) {
        *out_width = 8u;
        *out_uns = (v > 0x7FFFFFFFFFFFFFFFUL) ? 1u : 0u;
        return 0u;
    }
    if (is_hex == 0u) {
        if (v <= 0x7FFFFFFFUL) { *out_width = 4u; *out_uns = 0u; }
        else if (v <= 0x7FFFFFFFFFFFFFFFUL) { *out_width = 8u; *out_uns = 0u; }
        else { *out_width = 8u; *out_uns = 1u; }
    } else {
        if (v <= 0x7FFFFFFFUL) { *out_width = 4u; *out_uns = 0u; }
        else if (v <= 0xFFFFFFFFUL) { *out_width = 4u; *out_uns = 1u; }
        else if (v <= 0x7FFFFFFFFFFFFFFFUL) { *out_width = 8u; *out_uns = 0u; }
        else { *out_width = 8u; *out_uns = 1u; }
    }
    return 0u;
}

// Simple constant evaluator: literals, enum constants, unary/binary/ternary,
// parentheses. Uses E->sv/sop scratch. Does NOT parse type names, so it can
// be called from the declarator parser without creating a call-graph cycle.
inline device CgLocal* cg_locals(device CgEnv* E);
inline int cg_find_local_name(device CgEnv* E, uint off, uint len);
inline int cg_find_local_tag(device CgEnv* E, uint off, uint len);
inline int cg_find_local_typedef(device CgEnv* E, uint off, uint len);
inline ulong cg_sizeof_const_expr_range(device CgEnv* E, uint s, uint e, uint is_align, thread uint* out_ok);
inline uint cg_types_compatible(device CgEnv* E, uint t1, uint t2);
inline CgCVal cg_cval_cast_to_type(device CgEnv* E, CgCVal v, uint tid);

inline uint cg_lookup_simple_type_leaf(device CgEnv* E, uint pos, uint limit, thread uint* out_end) {
    uint p = pos;
    uint seen = 0u, is_uns = 0u, is_sig = 0u, n_long = 0u, is_short = 0u;
    uint is_char = 0u, is_int = 0u, is_void = 0u, is_float = 0u, is_double = 0u, is_bool = 0u;
    uint is_i128 = 0u;
    uint base_tid = 0xFFFFFFFFu;
    while (p < limit) {
        uchar k = E->tok_kind[p];
        if (k == (uchar)TK_CONST || k == (uchar)TK_VOLATILE || k == (uchar)TK_RESTRICT) { p++; continue; }
        if (k == (uchar)TK_VOID) { is_void = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_BOOL) { is_bool = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_CHAR_KW) { is_char = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_SHORT) { is_short = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_INT_KW) { is_int = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_LONG) { n_long++; seen = 1u; p++; continue; }
        if (k == (uchar)TK_SIGNED) { is_sig = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_UNSIGNED) { is_uns = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_FLOAT_KW) { is_float = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_DOUBLE) { is_double = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_INT128) {
            is_i128 = 1u; seen = 1u;
            if (cg_tok_int128_unsigned(E, p) != 0u) is_uns = 1u;
            p++; continue;
        }
        if ((k == (uchar)TK_STRUCT || k == (uchar)TK_UNION || k == (uchar)TK_ENUM) &&
            seen == 0u && base_tid == 0xFFFFFFFFu && p + 1u < limit && E->tok_kind[p + 1u] == (uchar)TK_IDENT) {
            uint no = E->tok_off[p + 1u], nl = E->tok_len[p + 1u];
            int li = cg_find_local_tag(E, no, nl);
            if (li >= 0) base_tid = cg_locals(E)[li].tid;
            else {
                ulong h = decl_hash_src(E->src, no, nl);
                base_tid = tu_find_tag_tid(E->syms, E->tag_hash, E->hash_cap, h, E->src, no, nl);
            }
            if (base_tid == 0xFFFFFFFFu) return 0xFFFFFFFFu;
            seen = 1u; p += 2u; continue;
        }
        if (k == (uchar)TK_IDENT && seen == 0u && base_tid == 0xFFFFFFFFu) {
            uint no = E->tok_off[p], nl = E->tok_len[p];
            int li = cg_find_local_typedef(E, no, nl);
            if (li >= 0) base_tid = cg_locals(E)[li].tid;
            else {
                ulong h = decl_hash_src(E->src, no, nl);
                base_tid = tu_find_typedef_tid(E->syms, E->sym_hash, E->hash_cap, h, E->src, no, nl);
            }
            if (base_tid == 0xFFFFFFFFu) break;
            seen = 1u; p++; continue;
        }
        break;
    }
    if (seen == 0u) return 0xFFFFFFFFu;
    uint tid = base_tid;
    if (tid == 0xFFFFFFFFu) {
        if (is_void) tid = TID_VOID;
        else if (is_bool) tid = TID_BOOL;
        else if (is_i128) tid = is_uns ? TID_U128 : TID_I128;
        else if (is_float) tid = TID_F32;
        else if (is_double) tid = TID_F64;
        else if (is_char) {
            if (is_uns) tid = TID_U8;
            else if (is_sig) tid = TID_I8;
            else tid = ((E->opts_flags & 1u) != 0u) ? TID_U8 : TID_I8;
        }
        else if (is_short) tid = is_uns ? TID_U16 : TID_I16;
        else if (n_long >= 1u) tid = is_uns ? TID_U64 : TID_I64;
        else if (is_int || is_uns || is_sig) tid = is_uns ? TID_U32 : TID_I32;
        else return 0xFFFFFFFFu;
    }
    while (p < limit) {
        uchar k = E->tok_kind[p];
        if (k == (uchar)TK_STAR) {
            tid = cg_make_ptr(E, tid);
            p++;
            while (p < limit && (E->tok_kind[p] == (uchar)TK_CONST || E->tok_kind[p] == (uchar)TK_VOLATILE || E->tok_kind[p] == (uchar)TK_RESTRICT)) p++;
            continue;
        }
        break;
    }
    *out_end = p;
    return tid;
}

inline uint cg_simple_type_ext_leaf(device CgEnv* E, uint pos, uint limit, thread uint* out_end) {
    uint p = pos;
    uint guard = 0u;
    while (p < limit && guard < 8u) {
        guard++;
        uchar k = E->tok_kind[p];
        if (k == (uchar)TK_CONST || k == (uchar)TK_VOLATILE || k == (uchar)TK_RESTRICT) { p++; continue; }
        break;
    }
    if (p < limit && E->tok_kind[p] == (uchar)TK_TYPEOF) {
        p++;
        if (p >= limit || E->tok_kind[p] != (uchar)TK_LPAREN) { *out_end = p; return 0xFFFFFFFFu; }
        uint m = cg_find_match(E, p);
        if (m <= p || m >= limit) { *out_end = p; return 0xFFFFFFFFu; }
        uint inner = p + 1u;
        uint tid = 0xFFFFFFFFu;
        if (cg_looks_like_type_start(E, inner) != 0u) {
            uint ep = inner;
            tid = cg_lookup_simple_type_leaf(E, inner, m, &ep);
            if (tid == 0xFFFFFFFFu || ep != m) tid = 0xFFFFFFFFu;
        }
        if (tid == 0xFFFFFFFFu) tid = cg_typeof_expr_leaf(E, inner, m);
        if (tid == 0xFFFFFFFFu) { *out_end = p; return 0xFFFFFFFFu; }
        p = m + 1u;
        uint g2 = 0u;
        while (p < limit && g2 < 8u) {
            g2++;
            uchar k2 = E->tok_kind[p];
            if (k2 == (uchar)TK_STAR) {
                tid = cg_make_ptr(E, tid);
                p++;
                while (p < limit && (E->tok_kind[p] == (uchar)TK_CONST ||
                                     E->tok_kind[p] == (uchar)TK_VOLATILE ||
                                     E->tok_kind[p] == (uchar)TK_RESTRICT)) p++;
                continue;
            }
            if (k2 == (uchar)TK_CONST || k2 == (uchar)TK_VOLATILE || k2 == (uchar)TK_RESTRICT) { p++; continue; }
            break;
        }
        *out_end = p;
        return tid;
    }
    return cg_lookup_simple_type_leaf(E, pos, limit, out_end);
}

// Lightweight type-name parser that does not touch the declarator rewrite
// scratch (dchunks/dres/dlevels), safe while cg_parse_decl_leaf is active.
inline uint cg_type_name_noclobber(device CgEnv* E, uint s, uint e, thread uint* out_end) {
    uint p = s;
    uint tid = cg_specs_leaf(E, s, e, &p);
    if (E->fatal || tid == 0xFFFFFFFFu) { *out_end = p; return 0xFFFFFFFFu; }
    uint guard = 0u;
    while (p < e && guard < 16u) {
        guard++;
        uchar k = E->tok_kind[p];
        if (k == (uchar)TK_STAR) {
            tid = cg_make_ptr(E, tid);
            p++;
            while (p < e && (E->tok_kind[p] == (uchar)TK_CONST || E->tok_kind[p] == (uchar)TK_VOLATILE ||
                             E->tok_kind[p] == (uchar)TK_RESTRICT)) p++;
            continue;
        }
        if (k == (uchar)TK_CONST || k == (uchar)TK_VOLATILE || k == (uchar)TK_RESTRICT) { p++; continue; }
        break;
    }
    *out_end = p;
    return tid;
}

inline uint cg_is_dyn_obj_size_tok(device CgEnv* E, uint pos) {
    if (pos > E->body_end || cgk(E, pos) != (uchar)TK_IDENT) return 0u;
    if (E->tok_len[pos] != 29u) return 0u;
    uint o = E->tok_off[pos];
    uint eq = 1u;
    for (uint i = 0u; i < 29u; i++) {
        if (E->src[o + i] != (uchar)"__builtin_dynamic_object_size"[i]) { eq = 0u; break; }
    }
    return eq;
}
inline void cg_simple_const_range(device CgEnv* E, uint start, uint end,
                                  thread ulong* out_val, thread uint* out_ok)
{
    int vsp = 0, osp = 0;
    uint pos = start;
    if (end > E->body_end + 1u) end = E->body_end + 1u;
    uint expect_operand = 1u;
    uint failed = 0u;
    uint guard = 0u;
    CgCVal zero = cg_cval_bad();
    uint range_base_osp = 0u;
    int fsp = 0;
    uint f_base_vsp[16], f_base_osp[16], f_saved_rbase[16];
    uint f_resume[16], f_end[16], f_c1[16], f_c2[16], f_rp[16];
    uchar f_stage[16];
    for (;;) {
    while (pos < end && guard < 2048u && !failed) {
        guard++;
        uchar k = E->tok_kind[pos];
        if (expect_operand) {
            if (k == (uchar)TK_INT) {
                ulong val = E->tok_val[pos];
                uint lw = 4u, lu = 0u;
                cg_classify_int_literal(E, pos, val, &lw, &lu);
                if (vsp >= 48) { failed = 1u; break; }
                E->sv[vsp++] = cg_cval_int(val, lw, lu);
                pos++; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_CHAR) {
                if (vsp >= 48) { failed = 1u; break; }
                E->sv[vsp++] = cg_cval_int(E->tok_val[pos], 4u, 0u);
                pos++; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_BUILTIN_OBJ_SIZE ||
                (k == (uchar)TK_IDENT && cg_is_dyn_obj_size_tok(E, pos) != 0u)) {
                uint p = pos + 1u;
                if (p >= end || E->tok_kind[p] != (uchar)TK_LPAREN) { failed = 1u; break; }
                uint rp = cg_find_match(E, p);
                if (rp <= p || rp >= end) { failed = 1u; break; }
                uint comma = rp;
                int dp2 = 0, db2 = 0, dc2 = 0;
                for (uint q = p + 1u; q < rp; q++) {
                    uchar qk = E->tok_kind[q];
                    if (qk == (uchar)TK_LPAREN) dp2++;
                    else if (qk == (uchar)TK_RPAREN && dp2 > 0) dp2--;
                    else if (qk == (uchar)TK_LBRACK) db2++;
                    else if (qk == (uchar)TK_RBRACK && db2 > 0) db2--;
                    else if (qk == (uchar)TK_LBRACE) dc2++;
                    else if (qk == (uchar)TK_RBRACE && dc2 > 0) dc2--;
                    else if (qk == (uchar)TK_COMMA && dp2 == 0 && db2 == 0 && dc2 == 0) { comma = q; break; }
                }
                if (comma >= rp) { failed = 1u; break; }
                ulong mode_v = 0UL;
                uint mode_ok = 0u;
                cg_obj_const_u64_leaf(E, comma + 1u, rp, &mode_v, &mode_ok);
                if (mode_ok == 0u) mode_v = 0UL;
                ulong osz = cg_eval_object_size(E, p + 1u, comma, mode_v);
                if (vsp >= 48) { failed = 1u; break; }
                E->sv[vsp++] = cg_cval_int(osz, 8u, 1u);
                pos = rp + 1u; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_IDENT) {
                uint off = E->tok_off[pos], len = E->tok_len[pos];
                int li = cg_find_local_name(E, off, len);
                if (li >= 0 && (cg_locals(E)[li].flags & CG_LF_ENUMVAL) != 0u) {
                    if (vsp >= 48) { failed = 1u; break; }
                    E->sv[vsp++] = cg_cval_int((ulong)(long)cg_locals(E)[li].off, 4u, 0u);
                    pos++; expect_operand = 0u; continue;
                }
                if (li >= 0 && cg_locals(E)[li].const_ok == 1u) {
                    if (vsp >= 48) { failed = 1u; break; }
                    uint ctid = cg_locals(E)[li].tid;
                    uint cw = (cg_tsize(E, ctid) <= 4u) ? 4u : 8u;
                    E->sv[vsp++] = cg_cval_int(cg_locals(E)[li].const_val, cw,
                                               cg_is_unsigned_tid(E, ctid));
                    pos++; expect_operand = 0u; continue;
                }
                ulong h = decl_hash_src(E->src, off, len);
                int si = tu_find_sym(E->syms, E->sym_hash, E->hash_cap, h, E->src, off, len);
                if (si >= 0 && E->syms[si].kind == (uchar)SYM_ENUMVAL) {
                    uint ew = 4u, eu = 0u;
                    uint etid = E->syms[si].type_id;
                    if (etid < E->num_shared_types) {
                        TypeRec et = E->types[etid];
                        if (et.size == 8u) ew = 8u;
                        eu = et.is_unsigned;
                    }
                    if (vsp >= 48) { failed = 1u; break; }
                    E->sv[vsp++] = cg_cval_int((ulong)E->syms[si].val, ew, eu);
                    pos++; expect_operand = 0u; continue;
                }
                failed = 1u; break;
            }
            if (k == (uchar)TK_LPAREN) {
                uint ep = pos + 1u;
                uint ctid = cg_simple_type_ext_leaf(E, pos + 1u, end, &ep);
                if (ctid != 0xFFFFFFFFu && ep < end && E->tok_kind[ep] == (uchar)TK_RPAREN) {
                    if (osp >= 48) { failed = 1u; break; }
                    CgCOp op; op.kind = CGO_CAST; op.unary = 1u; op.pad = 0u;
                    op.prec = 13; op.width = ctid; op.is_unsigned = 0u; op.a = zero; op.b = zero;
                    E->sop[osp++] = op;
                    pos = ep + 1u; expect_operand = 1u; continue;
                }
                if (osp >= 48) { failed = 1u; break; }
                CgCOp op; op.kind = CGO_LPAREN; op.unary = 0u; op.pad = 0u;
                op.prec = 0; op.width = 0u; op.is_unsigned = 0u; op.a = zero; op.b = zero;
                E->sop[osp++] = op;
                pos++; expect_operand = 1u; continue;
            }
            if (k == (uchar)TK_SIZEOF || k == (uchar)TK_ALIGNOF) {
                uint is_align = (k == (uchar)TK_ALIGNOF) ? 1u : 0u;
                uint p = pos + 1u;
                ulong result = 0UL;
                if (p < end && E->tok_kind[p] == (uchar)TK_LPAREN) {
                    uint ep = p + 1u;
                    uint tid = cg_simple_type_ext_leaf(E, p + 1u, end, &ep);
                    if (tid != 0xFFFFFFFFu && ep < end && E->tok_kind[ep] == (uchar)TK_RPAREN) {
                        result = is_align ? (ulong)cg_talign(E, tid) : (ulong)cg_tsize(E, tid);
                        p = ep + 1u;
                    } else {
                        uint m = cg_find_match(E, p);
                        if (m <= p || m >= end) { failed = 1u; break; }
                        uint ok_sz = 0u;
                        result = cg_sizeof_const_expr_range(E, p + 1u, m, is_align, &ok_sz);
                        if (ok_sz == 0u) {
                            uint etid = cg_typeof_expr_leaf(E, p + 1u, m);
                            if (etid != 0xFFFFFFFFu && cg_tid_valid(E, etid)) {
                                result = is_align ? (ulong)cg_talign(E, etid) : (ulong)cg_tsize(E, etid);
                                ok_sz = 1u;
                            }
                        }
                        if (ok_sz == 0u) { failed = 1u; break; }
                        p = m + 1u;
                    }
                } else {
                    uint q = p;
                    while (q < end && E->tok_kind[q] == (uchar)TK_STAR) q++;
                    if (q < end) q++;
                    while (q < end && (E->tok_kind[q] == (uchar)TK_LBRACK || E->tok_kind[q] == (uchar)TK_DOT || E->tok_kind[q] == (uchar)TK_ARROW)) {
                        if (E->tok_kind[q] == (uchar)TK_LBRACK) {
                            uint m = cg_find_match(E, q);
                            if (m <= q || m >= end) break;
                            q = m + 1u;
                        } else {
                            q += 2u;
                        }
                    }
                    uint ok_sz = 0u;
                    result = cg_sizeof_const_expr_range(E, p, q, is_align, &ok_sz);
                    if (ok_sz == 0u) {
                        uint etid = cg_typeof_expr_leaf(E, p, q);
                        if (etid != 0xFFFFFFFFu && cg_tid_valid(E, etid)) {
                            result = is_align ? (ulong)cg_talign(E, etid) : (ulong)cg_tsize(E, etid);
                            ok_sz = 1u;
                        }
                    }
                    if (ok_sz == 0u) { failed = 1u; break; }
                    p = q;
                }
                if (vsp >= 48) { failed = 1u; break; }
                E->sv[vsp++] = cg_cval_int(result, 8u, 1u);
                pos = p; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_BUILTIN_CHOOSE_EXPR) {
                uint p = pos + 1u;
                if (p >= end || E->tok_kind[p] != (uchar)TK_LPAREN) { failed = 1u; break; }
                uint rp = cg_find_match(E, p);
                if (rp <= p || rp >= end) { failed = 1u; break; }
                uint c1 = rp, c2 = rp;
                int dp2 = 0, db2 = 0, dc2 = 0;
                for (uint q = p + 1u; q < rp; q++) {
                    uchar qk = E->tok_kind[q];
                    if (qk == (uchar)TK_LPAREN) dp2++;
                    else if (qk == (uchar)TK_RPAREN && dp2 > 0) dp2--;
                    else if (qk == (uchar)TK_LBRACK) db2++;
                    else if (qk == (uchar)TK_RBRACK && db2 > 0) db2--;
                    else if (qk == (uchar)TK_LBRACE) dc2++;
                    else if (qk == (uchar)TK_RBRACE && dc2 > 0) dc2--;
                    else if (qk == (uchar)TK_COMMA && dp2 == 0 && db2 == 0 && dc2 == 0) {
                        if (c1 == rp) c1 = q;
                        else if (c2 == rp) { c2 = q; break; }
                    }
                }
                if (c1 >= rp || c2 >= rp || fsp >= 16) { failed = 1u; break; }
                f_base_vsp[fsp] = (uint)vsp;
                f_base_osp[fsp] = (uint)osp;
                f_saved_rbase[fsp] = range_base_osp;
                f_resume[fsp] = rp + 1u;
                f_end[fsp] = end;
                f_c1[fsp] = c1; f_c2[fsp] = c2; f_rp[fsp] = rp;
                f_stage[fsp] = 1u;
                fsp++;
                pos = p + 1u;
                end = c1;
                expect_operand = 1u;
                range_base_osp = (uint)osp;
                guard = 0u;
                continue;
            }
            if (k == (uchar)TK_BUILTIN_CONSTANT_P) {
                uint p = pos + 1u;
                if (p >= end || E->tok_kind[p] != (uchar)TK_LPAREN) { failed = 1u; break; }
                uint m = cg_find_match(E, p);
                if (m <= p || m >= end) { failed = 1u; break; }
                ulong dummy = 0UL; uint okc = 0u;
                if (p + 1u < m && E->tok_kind[p + 1u] == (uchar)TK_STR && p + 2u == m) okc = 1u;
                else cg_simple_const_range(E, p + 1u, m, &dummy, &okc);
                if (vsp >= 48) { failed = 1u; break; }
                E->sv[vsp++] = cg_cval_int(okc ? 1UL : 0UL, 4u, 0u);
                pos = m + 1u; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_BUILTIN_TYPES_COMPAT) {
                uint p = pos + 1u;
                if (p >= end || E->tok_kind[p] != (uchar)TK_LPAREN) { failed = 1u; break; }
                uint m = cg_find_match(E, p);
                if (m <= p || m >= end) { failed = 1u; break; }
                uint comma = m;
                int dp = 0, db = 0;
                for (uint q = p + 1u; q < m; q++) {
                    uchar qk = E->tok_kind[q];
                    if (qk == (uchar)TK_LPAREN) dp++;
                    else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
                    else if (qk == (uchar)TK_LBRACK) db++;
                    else if (qk == (uchar)TK_RBRACK && db > 0) db--;
                    else if (qk == (uchar)TK_COMMA && dp == 0 && db == 0) { comma = q; break; }
                }
                if (comma >= m) { failed = 1u; break; }
                uint ep1 = p + 1u, ep2 = comma + 1u;
                uint t1 = cg_type_name_noclobber(E, p + 1u, comma, &ep1);
                uint t2 = cg_type_name_noclobber(E, comma + 1u, m, &ep2);
                if (E->fatal || t1 == 0xFFFFFFFFu || t2 == 0xFFFFFFFFu) { failed = 1u; break; }
                uint eq = cg_types_compatible(E, t1, t2);
                if (vsp >= 48) { failed = 1u; break; }
                E->sv[vsp++] = cg_cval_int((ulong)eq, 4u, 0u);
                pos = m + 1u; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_BUILTIN_OFFSETOF) {
                uint p = pos + 1u;
                if (p >= end || E->tok_kind[p] != (uchar)TK_LPAREN) { failed = 1u; break; }
                uint ep = p + 1u;
                uint tid = cg_simple_type_ext_leaf(E, p + 1u, end, &ep);
                if (tid == 0xFFFFFFFFu || ep >= end || E->tok_kind[ep] != (uchar)TK_COMMA) { failed = 1u; break; }
                uint q = ep + 1u;
                uint cur_tid = tid;
                ulong off_total = 0UL;
                uint okof = 1u;
                while (q < end) {
                    uchar qk = E->tok_kind[q];
                    if (qk == (uchar)TK_RPAREN) { q++; break; }
                    if (qk == (uchar)TK_DOT || qk == (uchar)TK_IDENT) {
                        if (qk == (uchar)TK_DOT) {
                            q++;
                            if (q >= end || E->tok_kind[q] != (uchar)TK_IDENT) { okof = 0u; break; }
                        }
                        uint no = E->tok_off[q], nl = E->tok_len[q];
                        ulong nh = decl_hash_src(E->src, no, nl);
                        uint foff = 0u; FieldRec fr;
                        if (cg_find_field(E, cur_tid, nh, no, nl, &foff, &fr) == 0u) { okof = 0u; break; }
                        off_total += (ulong)foff;
                        cur_tid = fr.type_id;
                        q++;
                    } else { okof = 0u; break; }
                }
                if (okof == 0u || vsp >= 48) { failed = 1u; break; }
                E->sv[vsp++] = cg_cval_int(off_total, 8u, 1u);
                pos = q; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_PLUS || k == (uchar)TK_MINUS ||
                k == (uchar)TK_TILDE || k == (uchar)TK_BANG) {
                if (osp >= 48) { failed = 1u; break; }
                CgCOp op; op.kind = k; op.unary = 1u; op.pad = 0u;
                op.prec = 13; op.width = 0u; op.is_unsigned = 0u; op.a = zero; op.b = zero;
                E->sop[osp++] = op;
                pos++; expect_operand = 1u; continue;
            }
            failed = 1u; break;
        } else {
            if (k == (uchar)TK_RPAREN) {
                bool found = false;
                for (int i = osp - 1; i >= 0; i--) {
                    if (E->sop[i].kind == CGO_LPAREN) { found = true; break; }
                    if (E->sop[i].kind == CGO_QUESTION) break;
                }
                if (!found) break;
                while (osp > 0 && E->sop[osp - 1].kind != CGO_LPAREN) {
                    CgCOp op = E->sop[--osp];
                    if (vsp < 1) { failed = 1u; break; }
                    CgCVal v = E->sv[--vsp];
                    if (op.kind == CGO_QUESTION) { failed = 1u; break; }
                    if (op.kind == CGO_CAST) E->sv[vsp++] = cg_cval_cast_to_type(E, v, op.width);
                    else if (op.unary) E->sv[vsp++] = cg_cval_unary(op.kind, v);
                    else {
                        if (vsp < 1) { failed = 1u; break; }
                        CgCVal a = E->sv[--vsp];
                        E->sv[vsp++] = cg_cval_binary(op.kind, a, v);
                    }
                }
                if (failed) break;
                if (osp > 0 && E->sop[osp - 1].kind == CGO_LPAREN) osp--;
                pos++; continue;
            }
            if (k == (uchar)TK_RBRACK || k == (uchar)TK_RBRACE || k == (uchar)TK_SEMI ||
                k == (uchar)TK_COMMA || k == (uchar)TK_ASSIGN || k == (uchar)TK_EOF) break;
            if (k == (uchar)TK_QUEST) {
                while (osp > 0) {
                    uchar top = E->sop[osp - 1].kind;
                    if (top == CGO_LPAREN || top == CGO_QUESTION) break;
                    if (E->sop[osp - 1].prec > 2) {
                        CgCOp op = E->sop[--osp];
                        if (vsp < 1) { failed = 1u; break; }
                        CgCVal v = E->sv[--vsp];
                        if (op.kind == CGO_CAST) E->sv[vsp++] = cg_cval_cast_to_type(E, v, op.width);
                    else if (op.unary) E->sv[vsp++] = cg_cval_unary(op.kind, v);
                        else {
                            if (vsp < 1) { failed = 1u; break; }
                            CgCVal a = E->sv[--vsp];
                            E->sv[vsp++] = cg_cval_binary(op.kind, a, v);
                        }
                    } else break;
                }
                if (failed) break;
                if (vsp < 1) { failed = 1u; break; }
                CgCVal cond = E->sv[--vsp];
                if (osp >= 48) { failed = 1u; break; }
                CgCOp op; op.kind = CGO_QUESTION; op.unary = 0u; op.pad = 0u;
                op.prec = 2; op.width = 0u; op.is_unsigned = 0u; op.a = cond; op.b = zero;
                E->sop[osp++] = op;
                pos++; expect_operand = 1u; continue;
            }
            if (k == (uchar)TK_COLON) {
                int qidx = -1;
                for (int i = osp - 1; i >= 0; i--) {
                    if (E->sop[i].kind == CGO_LPAREN) break;
                    if (E->sop[i].kind == CGO_QUESTION) { qidx = i; break; }
                }
                if (qidx < 0) break;
                while (osp - 1 > qidx) {
                    CgCOp op = E->sop[--osp];
                    if (vsp < 1) { failed = 1u; break; }
                    CgCVal v = E->sv[--vsp];
                    if (op.kind == CGO_CAST) E->sv[vsp++] = cg_cval_cast_to_type(E, v, op.width);
                    else if (op.unary) E->sv[vsp++] = cg_cval_unary(op.kind, v);
                    else {
                        CgCVal a = E->sv[--vsp];
                        E->sv[vsp++] = cg_cval_binary(op.kind, a, v);
                    }
                }
                if (failed) break;
                if (vsp < 1) { failed = 1u; break; }
                CgCVal thenv = E->sv[--vsp];
                if (E->sop[qidx].kind == CGO_QUESTION) {
                    E->sop[qidx].b = thenv;
                    E->sop[qidx].kind = CGO_COLON;
                }
                pos++; expect_operand = 1u; continue;
            }
            int prec = cg_tok_bin_prec(k);
            if (prec <= 0 || k == (uchar)TK_COMMA) break;
            while (osp > 0) {
                uchar top = E->sop[osp - 1].kind;
                if (top == CGO_LPAREN) break;
                int tp = E->sop[osp - 1].prec;
                if (tp >= prec) {
                    CgCOp op = E->sop[--osp];
                    if (vsp < 1) { failed = 1u; break; }
                    CgCVal v = E->sv[--vsp];
                    if (op.kind == CGO_CAST) E->sv[vsp++] = cg_cval_cast_to_type(E, v, op.width);
                    else if (op.unary) E->sv[vsp++] = cg_cval_unary(op.kind, v);
                    else {
                        if (vsp < 1) { failed = 1u; break; }
                        CgCVal a = E->sv[--vsp];
                        E->sv[vsp++] = cg_cval_binary(op.kind, a, v);
                    }
                } else break;
            }
            if (failed) break;
            if (osp >= 48) { failed = 1u; break; }
            CgCOp op; op.kind = k; op.unary = 0u; op.pad = 0u;
            op.prec = prec; op.width = 0u; op.is_unsigned = 0u; op.a = zero; op.b = zero;
            E->sop[osp++] = op;
            pos++; expect_operand = 1u; continue;
        }
    }
    if (!failed) {
        while ((uint)osp > range_base_osp) {
            uchar top = E->sop[osp - 1].kind;
            if (top == CGO_LPAREN || top == CGO_QUESTION) { failed = 1u; break; }
            CgCOp op = E->sop[--osp];
            if (op.kind == CGO_COLON) {
                if (vsp < 1) { failed = 1u; break; }
                CgCVal ev = E->sv[--vsp];
                CgCVal cond = op.a;
                CgCVal thenv = op.b;
                CgCVal c; cg_cval_truth(cond, &c);
                E->sv[vsp++] = (c.u != 0UL) ? thenv : ev;
                continue;
            }
            if (vsp < 1) { failed = 1u; break; }
            CgCVal v = E->sv[--vsp];
            if (op.unary) E->sv[vsp++] = cg_cval_unary(op.kind, v);
            else {
                if (vsp < 1) { failed = 1u; break; }
                CgCVal a = E->sv[--vsp];
                E->sv[vsp++] = cg_cval_binary(op.kind, a, v);
            }
        }
    }
    if (failed) break;
    if (fsp > 0) {
        int fi = fsp - 1;
        if (f_stage[fi] == 1u) {
            if (vsp < (int)f_base_vsp[fi] + 1) { failed = 1u; break; }
            CgCVal cond = E->sv[--vsp];
            CgCVal c; cg_cval_truth(cond, &c);
            uint truth = (c.u != 0UL) ? 1u : 0u;
            vsp = (int)f_base_vsp[fi];
            osp = (int)f_base_osp[fi];
            uint bs = truth ? (f_c1[fi] + 1u) : (f_c2[fi] + 1u);
            uint be = truth ? f_c2[fi] : f_rp[fi];
            f_stage[fi] = 2u;
            pos = bs; end = be; expect_operand = 1u;
            range_base_osp = (uint)osp;
            guard = 0u;
            continue;
        } else {
            if (vsp < (int)f_base_vsp[fi] + 1) { failed = 1u; break; }
            pos = f_resume[fi];
            end = f_end[fi];
            expect_operand = 0u;
            range_base_osp = f_saved_rbase[fi];
            fsp--;
            guard = 0u;
            continue;
        }
    }
    break;
    }
    if (failed || vsp <= 0 || !E->sv[vsp - 1].ok) {
        *out_ok = 0u; *out_val = 0UL; return;
    }
    *out_ok = 1u;
    *out_val = cg_cval_bits(E->sv[vsp - 1]);
}

// ============================================================
// Local lookup / typedef helpers
// ============================================================
inline device CgLocal* cg_locals(device CgEnv* E) {
    return ((device CgScratch*)E)->locals;
}
inline device CgFrame* cg_frames(device CgEnv* E) {
    return ((device CgScratch*)E)->frames;
}
inline device CgVal* cg_arg_arena(device CgEnv* E) {
    return ((device CgScratch*)E)->args;
}

inline int cg_find_local_name(device CgEnv* E, uint off, uint len) {
    device CgLocal* L = cg_locals(E);
    for (int i = E->num_locals - 1; i >= 0; i--) {
        if ((L[i].flags & (CG_LF_TAG | CG_LF_LABEL)) != 0u) continue;
        if (L[i].name_len != len) continue;
        uint ok = 1u;
        for (uint k = 0u; k < len; k++) {
            if (E->src[L[i].name_off + k] != E->src[off + k]) { ok = 0u; break; }
        }
        if (ok != 0u) return i;
    }
    return -1;
}
inline int cg_find_local_tag(device CgEnv* E, uint off, uint len) {
    device CgLocal* L = cg_locals(E);
    for (int i = E->num_locals - 1; i >= 0; i--) {
        if ((L[i].flags & CG_LF_TAG) == 0u) continue;
        if (L[i].name_len != len) continue;
        uint ok = 1u;
        for (uint k = 0u; k < len; k++) {
            if (E->src[L[i].name_off + k] != E->src[off + k]) { ok = 0u; break; }
        }
        if (ok != 0u) return i;
    }
    return -1;
}
inline int cg_find_local_typedef(device CgEnv* E, uint off, uint len) {
    device CgLocal* L = cg_locals(E);
    for (int i = E->num_locals - 1; i >= 0; i--) {
        if ((L[i].flags & CG_LF_TYPEDEF) == 0u) continue;
        if (L[i].name_len != len) continue;
        uint ok = 1u;
        for (uint k = 0u; k < len; k++) {
            if (E->src[L[i].name_off + k] != E->src[off + k]) { ok = 0u; break; }
        }
        if (ok != 0u) return i;
    }
    return -1;
}
inline int cg_add_local(device CgEnv* E, uint name_off, uint name_len, ulong hash,
                        uint tid, int off, uint flags, uint static_idx, uint vla_size_off)
{
    if (E->num_locals >= CG_MAX_LOCALS) { cg_set_overflow(E, CG_OVF_SCRATCH); return -1; }
    device CgLocal* L = cg_locals(E);
    int idx = E->num_locals++;
    CgLocal l;
    l.name_off = name_off;
    l.name_len = name_len;
    l.name_hash = hash;
    l.tid = tid;
    l.off = off;
    l.flags = flags;
    l.static_idx = static_idx;
    l.vla_size_off = vla_size_off;
    l.cleanup_sym = 0xFFFFFFFFu;
    l.fixed_reg = -1;
    l.const_val = 0UL;
    l.const_ok = 0u;
    l._pad2 = 0u;
    L[idx] = l;
    return idx;
}
inline uint cg_lookup_typedef_tid(device CgEnv* E, uint off, uint len, ulong h) {
    int li = cg_find_local_typedef(E, off, len);
    if (li >= 0) return cg_locals(E)[li].tid;
    return tu_find_typedef_tid(E->syms, E->sym_hash, E->hash_cap, h, E->src, off, len);
}
inline uint cg_lookup_tag_tid(device CgEnv* E, uint off, uint len, ulong h) {
    int li = cg_find_local_tag(E, off, len);
    if (li >= 0) return cg_locals(E)[li].tid;
    return tu_find_tag_tid(E->syms, E->tag_hash, E->hash_cap, h, E->src, off, len);
}
inline uint cg_is_pragma_ident(device CgEnv* E, uint pos) {
    if (pos > E->body_end || cgk(E, pos) != (uchar)TK_IDENT) return 0u;
    if (E->tok_len[pos] != 7u) return 0u;
    uint o = E->tok_off[pos];
    return (E->src[o] == '_' && E->src[o+1] == 'P' && E->src[o+2] == 'r' &&
            E->src[o+3] == 'a' && E->src[o+4] == 'g' && E->src[o+5] == 'm' &&
            E->src[o+6] == 'a') ? 1u : 0u;
}
inline uint cg_skip_pragma_stmt(device CgEnv* E, uint pos) {
    uint q = pos + 1u;
    if (q <= E->body_end && cgk(E, q) == (uchar)TK_LPAREN) {
        uint m = cg_find_match(E, q);
        q = (m > q && m <= E->body_end) ? (m + 1u) : (q + 1u);
    }
    if (q <= E->body_end && cgk(E, q) == (uchar)TK_SEMI) q++;
    return q;
}
inline void cg_skip_attrs_full(device CgEnv* E, thread uint* io_pos,
                               thread uint* io_align, thread uint* io_cleanup) {
    uint p = *io_pos;
    uint guard = 0u;
    while (p < E->body_end && guard < 64u) {
        guard++;
        if (cg_is_pragma_ident(E, p) != 0u) { p = cg_skip_pragma_stmt(E, p); continue; }
        uchar k = cgk(E, p);
        if (k == (uchar)TK_ATTRIBUTE || k == (uchar)TK_ALIGNAS) {
            uint start = p;
            p++;
            if (cgk(E, p) == (uchar)TK_LPAREN) {
                uint m = cg_find_match(E, p);
                if (io_align != nullptr || io_cleanup != nullptr) {
                    if (k == (uchar)TK_ALIGNAS && p + 1u < m) {
                        if (io_align != nullptr) {
                            ulong av = 0UL; uint ok = 0u;
                            cg_simple_const_range(E, p + 1u, m, &av, &ok);
                            if (ok != 0u && av > (ulong)(*io_align) && av <= 4096UL) *io_align = (uint)av;
                        }
                    } else if (k == (uchar)TK_ATTRIBUTE) {
                        for (uint q = p + 1u; q + 2u < m; q++) {
                            if (cgk(E, q) == (uchar)TK_IDENT) {
                                uint no = E->tok_off[q], nl = E->tok_len[q];
                                uint is_al = 0u;
                                if (nl == 7u && E->src[no]=='a' && E->src[no+1]=='l' && E->src[no+2]=='i' &&
                                    E->src[no+3]=='g' && E->src[no+4]=='n' && E->src[no+5]=='e' && E->src[no+6]=='d') is_al = 1u;
                                else if (nl == 11u && E->src[no]=='_' && E->src[no+1]=='_' && E->src[no+2]=='a' &&
                                         E->src[no+3]=='l' && E->src[no+4]=='i' && E->src[no+5]=='g' &&
                                         E->src[no+6]=='n' && E->src[no+7]=='e' && E->src[no+8]=='d' &&
                                         E->src[no+9]=='_' && E->src[no+10]=='_') is_al = 1u;
                                if (is_al != 0u && io_align != nullptr) {
                                    if (cgk(E, q + 1u) == (uchar)TK_LPAREN) {
                                        uint am = cg_find_match(E, q + 1u);
                                        if (am < m && q + 2u < am) {
                                            ulong av = 0UL; uint ok = 0u;
                                            cg_simple_const_range(E, q + 2u, am, &av, &ok);
                                            if (ok != 0u && av > (ulong)(*io_align) && av <= 4096UL) *io_align = (uint)av;
                                        }
                                    }
                                }
                                uint is_cl = 0u;
                                if (nl == 7u && E->src[no]=='c' && E->src[no+1]=='l' && E->src[no+2]=='e' &&
                                    E->src[no+3]=='a' && E->src[no+4]=='n' && E->src[no+5]=='u' && E->src[no+6]=='p') is_cl = 1u;
                                else if (nl == 11u && E->src[no]=='_' && E->src[no+1]=='_' && E->src[no+2]=='c' &&
                                         E->src[no+3]=='l' && E->src[no+4]=='e' && E->src[no+5]=='a' &&
                                         E->src[no+6]=='n' && E->src[no+7]=='u' && E->src[no+8]=='p' &&
                                         E->src[no+9]=='_' && E->src[no+10]=='_') is_cl = 1u;
                                if (is_cl != 0u && io_cleanup != nullptr) {
                                    if (cgk(E, q + 1u) == (uchar)TK_LPAREN) {
                                        uint cm = cg_find_match(E, q + 1u);
                                        if (cm < m && q + 2u < cm && cgk(E, q + 2u) == (uchar)TK_IDENT) {
                                            uint fo = E->tok_off[q + 2u], fl = E->tok_len[q + 2u];
                                            ulong fh = decl_hash_src(E->src, fo, fl);
                                            int si = tu_find_sym(E->syms, E->sym_hash, E->hash_cap, fh, E->src, fo, fl);
                                            if (si >= 0) *io_cleanup = (uint)si;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                (void)start;
                p = (m + 1u <= E->body_end) ? m + 1u : p + 1u;
            }
            continue;
        }
        break;
    }
    *io_pos = p;
}
inline void cg_skip_attrs_align(device CgEnv* E, thread uint* io_pos, thread uint* io_align) {
    cg_skip_attrs_full(E, io_pos, io_align, nullptr);
}
inline int cg_parse_reg_name(device const uchar* src, uint off, uint len) {
    if (len < 4u) return -1; // at least "x0"
    uint s = off + 1u;
    uint e = off + len - 1u;
    if (s < e && src[s] == '%') s++;
    if (e <= s + 1u) return -1;
    uchar c0 = src[s];
    if (c0 != 'x' && c0 != 'w' && c0 != 'r') return -1;
    uint val = 0u;
    for (uint i = s + 1u; i < e; i++) {
        uchar ch = src[i];
        if (ch < '0' || ch > '9') return -1;
        val = val * 10u + (uint)(ch - '0');
        if (val > 28u) return -1;
    }
    return (int)val;
}
inline void cg_emit_cleanups(device CgEnv* E, int target_num_locals) {
    if (E->fatal) return;
    device CgLocal* L = cg_locals(E);
    for (int i = E->num_locals - 1; i >= target_num_locals; i--) {
        uint csym = L[i].cleanup_sym;
        if (csym == 0xFFFFFFFFu || csym >= E->num_shared_syms) continue;
        if ((L[i].flags & (CG_LF_STATIC | CG_LF_TYPEDEF | CG_LF_EXTERN | CG_LF_TAG | CG_LF_ENUMVAL)) != 0u) continue;
        cg_lea(E, (uchar)A64_X0, (long)L[i].off);
        cg_op(E, (uchar)A64_IR_BL_SYM, 0, 0, 0, csym, 0);
    }
}
inline void cg_skip_attrs(device CgEnv* E, thread uint* io_pos) {
    cg_skip_attrs_align(E, io_pos, nullptr);
}
inline uint cg_resolve_spec_flags(uint spec, uint opts_flags) {
    const uint S_VOID = 1u << 0, S_BOOL = 1u << 1, S_CHAR = 1u << 2,
               S_SHORT = 1u << 3, S_INT = 1u << 4, S_LONG = 1u << 5,
               S_LLONG = 1u << 6, S_FLOAT = 1u << 7, S_DOUBLE = 1u << 8,
               S_SIGNED = 1u << 9, S_UNSIGNED = 1u << 10, S_I128 = 1u << 11,
               S_VALIST = 1u << 12;
    uint uns = (spec & S_UNSIGNED) ? 1u : 0u;
    if (spec & S_VALIST) return TID_VA_LIST;
    if (spec & S_VOID) return TID_VOID;
    if (spec & S_BOOL) return TID_BOOL;
    if (spec & S_FLOAT) return TID_F32;
    if (spec & S_DOUBLE) return TID_F64;
    if (spec & S_CHAR) {
        if (spec & S_UNSIGNED) return TID_U8;
        if (spec & S_SIGNED) return TID_I8;
        return ((opts_flags & 1u) != 0u) ? TID_U8 : TID_I8;
    }
    if (spec & S_I128) return uns ? TID_U128 : TID_I128;
    if (spec & (S_LLONG | S_LONG)) return uns ? TID_U64 : TID_I64;
    if (spec & S_SHORT) return uns ? TID_U16 : TID_I16;
    if (spec & (S_INT | S_SIGNED | S_UNSIGNED)) return uns ? TID_U32 : TID_I32;
    if (spec == 0u) return 0xFFFFFFFFu;
    return TID_I32;
}
inline uint cg_looks_like_type_start(device CgEnv* E, uint pos) {
    uchar k = cgk(E, pos);
    if (k == (uchar)TK_VOID || k == (uchar)TK_BOOL || k == (uchar)TK_CHAR_KW ||
        k == (uchar)TK_SHORT || k == (uchar)TK_INT_KW || k == (uchar)TK_LONG ||
        k == (uchar)TK_FLOAT_KW || k == (uchar)TK_DOUBLE || k == (uchar)TK_SIGNED ||
        k == (uchar)TK_UNSIGNED || k == (uchar)TK_STRUCT || k == (uchar)TK_UNION ||
        k == (uchar)TK_ENUM || k == (uchar)TK_BUILTIN_VA_LIST || k == (uchar)TK_INT128 ||
        k == (uchar)TK_FLOAT32 || k == (uchar)TK_FLOAT64 || k == (uchar)TK_FLOAT32X ||
        k == (uchar)TK_FLOAT64X || k == (uchar)TK_TYPEOF) return 1u;
    if (k == (uchar)TK_CONST || k == (uchar)TK_VOLATILE || k == (uchar)TK_RESTRICT ||
        k == (uchar)TK_EXTENSION || k == (uchar)TK_ATTRIBUTE || k == (uchar)TK_ALIGNAS) {
        uint q = pos + 1u;
        uint guard = 0u;
        while (q <= E->body_end && guard < 8u) {
            uchar qk = cgk(E, q);
            if (qk == (uchar)TK_CONST || qk == (uchar)TK_VOLATILE ||
                qk == (uchar)TK_RESTRICT || qk == (uchar)TK_EXTENSION) { q++; guard++; continue; }
            if (qk == (uchar)TK_ATTRIBUTE || qk == (uchar)TK_ALIGNAS) {
                cg_skip_attrs(E, &q); guard++; continue;
            }
            break;
        }
        return cg_looks_like_type_start(E, q);
    }
    if (k == (uchar)TK_IDENT) {
        uint off = E->tok_off[pos], len = E->tok_len[pos];
        int lni = cg_find_local_name(E, off, len);
        if (lni >= 0 && (cg_locals(E)[lni].flags & CG_LF_TYPEDEF) == 0u) return 0u;
        ulong h = decl_hash_src(E->src, off, len);
        uint tid = cg_lookup_typedef_tid(E, off, len, h);
        return (tid != 0xFFFFFFFFu) ? 1u : 0u;
    }
    return 0u;
}
inline uint cg_looks_like_decl_start(device CgEnv* E, uint pos) {
    uchar k = cgk(E, pos);
    if (k == (uchar)TK_STATIC || k == (uchar)TK_TYPEDEF || k == (uchar)TK_EXTERN ||
        k == (uchar)TK_REGISTER || k == (uchar)TK_AUTO || k == (uchar)TK_INLINE ||
        k == (uchar)TK_ALIGNAS || k == (uchar)TK_ATTRIBUTE || k == (uchar)TK_NORETURN ||
        k == (uchar)TK_AUTO_TYPE)
        return 1u;
    if (k == (uchar)TK_CONST || k == (uchar)TK_VOLATILE || k == (uchar)TK_RESTRICT) {
        if (cgk(E, pos + 1u) == (uchar)TK_AUTO_TYPE) return 1u;
    }
    return cg_looks_like_type_start(E, pos);
}

inline uint cg_typeof_expr_leaf(device CgEnv* E, uint s, uint e);
inline uint cg_types_compatible(device CgEnv* E, uint ta, uint tb);

struct CgLocalAggFrame {
    uint tid;
    uint is_union;
    uint cur_off;
    uint max_al;
    uint max_sz;
    uint p;
    uint end_b;
    uint fcnt;
    FieldRec flds[24];
};

// Strictly acyclic, iterative function-local struct/union/enum parser.
inline uint cg_parse_local_agg_def(device CgEnv* E, uchar kw_kind,
                                   uint tag_off, uint tag_len, uint lbrace,
                                   thread uint* out_pos)
{
    uint rb = cg_find_match(E, lbrace);
    if (rb <= lbrace || rb > E->body_end) {
        cg_set_error(E, CG_ERR_SYNTAX, lbrace);
        return 0xFFFFFFFFu;
    }
    if (kw_kind == (uchar)TK_ENUM) {
        uint etid = cg_alloc_ltype(E, (uchar)TY_ENUM);
        uint existing_fwd = 0u;
        if (tag_len > 0u) {
            int ti = cg_find_local_tag(E, tag_off, tag_len);
            if (ti >= 0) {
                uint cand = cg_locals(E)[ti].tid;
                if ((cand & CG_LOCAL_TAG) != 0u && cg_trec(E, cand).kind == TY_ENUM) {
                    etid = cand;
                    existing_fwd = 1u;
                }
            }
        }
        if ((etid & CG_LOCAL_TAG) != 0u) {
            uint li = etid & CG_LOCAL_INDEX_MASK;
            E->ltypes[li].kind = (uchar)TY_ENUM;
            E->ltypes[li].size = 4u;
            E->ltypes[li].align = 4u;
            E->ltypes[li].is_unsigned = 0u;
            E->ltypes[li].ptr_tid = 0xFFFFFFFFu;
            E->ltypes[li].is_complete = 1u;
        }
        if (tag_len > 0u && existing_fwd == 0u) {
            ulong th = decl_hash_src(E->src, tag_off, tag_len);
            cg_add_local(E, tag_off, tag_len, th, etid, 0, CG_LF_TAG, 0u, 0u);
        }
        long next_val = 0L;
        long min_s = 0L, max_s = 0L;
        ulong max_u = 0UL;
        uint has_neg = 0u, any_val = 0u;
        uint p = lbrace + 1u;
        while (p < rb && !E->fatal) {
            if (cgk(E, p) != (uchar)TK_IDENT) { p++; continue; }
            uint no = E->tok_off[p], nl = E->tok_len[p];
            ulong nh = decl_hash_src(E->src, no, nl);
            p++;
            if (p < rb && cgk(E, p) == (uchar)TK_ASSIGN) {
                p++;
                uint vs = p;
                int dp = 0, db = 0, dc = 0;
                while (p < rb) {
                    uchar ck = cgk(E, p);
                    if (ck == (uchar)TK_LPAREN) dp++;
                    else if (ck == (uchar)TK_RPAREN && dp > 0) dp--;
                    else if (ck == (uchar)TK_LBRACK) db++;
                    else if (ck == (uchar)TK_RBRACK && db > 0) db--;
                    else if (ck == (uchar)TK_LBRACE) dc++;
                    else if (ck == (uchar)TK_RBRACE && dc > 0) dc--;
                    else if (ck == (uchar)TK_COMMA && dp == 0 && db == 0 && dc == 0) break;
                    p++;
                }
                ulong cv = 0UL; uint ok = 0u;
                cg_simple_const_range(E, vs, p, &cv, &ok);
                if (ok != 0u) next_val = (long)cv;
            }
            long val = next_val;
            if (!any_val) { min_s = val; max_s = val; any_val = 1u; }
            else { if (val < min_s) min_s = val; if (val > max_s) max_s = val; }
            if (val < 0L) has_neg = 1u;
            else if ((ulong)val > max_u) max_u = (ulong)val;
            cg_add_local(E, no, nl, nh, TID_I32, (int)next_val, CG_LF_ENUMVAL, 0u, 0u);
            next_val++;
            if (p < rb && cgk(E, p) == (uchar)TK_COMMA) p++;
        }
        if ((etid & CG_LOCAL_TAG) != 0u) {
            uint li = etid & CG_LOCAL_INDEX_MASK;
            uint esz = 4u, euns = 0u;
            if (has_neg == 0u) {
                euns = 1u;
                esz = (max_u > 0xFFFFFFFFUL) ? 8u : 4u;
            } else {
                euns = 0u;
                esz = (min_s < -2147483648LL || max_s > 2147483647LL) ? 8u : 4u;
            }
            E->ltypes[li].size = esz;
            E->ltypes[li].align = (ushort)esz;
            E->ltypes[li].is_unsigned = (uchar)euns;
        }
        *out_pos = rb + 1u;
        return etid;
    }

    CgLocalAggFrame stk[6];
    uint sp = 0u;
    uint root_tid = cg_alloc_ltype(E, (kw_kind == (uchar)TK_UNION) ? (uchar)TY_UNION : (uchar)TY_STRUCT);
    if (E->fatal) return 0xFFFFFFFFu;
    if (tag_len > 0u) {
        ulong th = decl_hash_src(E->src, tag_off, tag_len);
        cg_add_local(E, tag_off, tag_len, th, root_tid, 0, CG_LF_TAG, 0u, 0u);
    }
    stk[0].tid = root_tid;
    stk[0].is_union = (kw_kind == (uchar)TK_UNION) ? 1u : 0u;
    stk[0].cur_off = 0u;
    stk[0].max_al = 1u;
    stk[0].max_sz = 0u;
    stk[0].p = lbrace + 1u;
    stk[0].end_b = rb;
    stk[0].fcnt = 0u;
    sp = 1u;

    uint pending_child_tid = 0xFFFFFFFFu;
    uint guard = 0u;
    while (sp > 0u && !E->fatal && guard < 4096u) {
        guard++;
        thread CgLocalAggFrame& F = stk[sp - 1u];
        if (pending_child_tid == 0xFFFFFFFFu) {
            while (F.p < F.end_b && cgk(E, F.p) == (uchar)TK_SEMI) F.p++;
            if (F.p >= F.end_b) {
                uint fbase = E->num_lfields;
                if (fbase + F.fcnt > E->lfield_cap) {
                    cg_set_overflow(E, CG_OVF_LFIELD);
                    return 0xFFFFFFFFu;
                }
                for (uint i = 0u; i < F.fcnt; i++) E->lfields[fbase + i] = F.flds[i];
                E->num_lfields = fbase + F.fcnt;
                uint sz = F.is_union ? F.max_sz : F.cur_off;
                uint al = F.max_al ? F.max_al : 1u;
                sz = (sz + al - 1u) & ~(al - 1u);
                if ((F.tid & CG_LOCAL_TAG) != 0u) {
                    uint li = F.tid & CG_LOCAL_INDEX_MASK;
                    E->ltypes[li].size = sz;
                    E->ltypes[li].align = (ushort)al;
                    E->ltypes[li].members_start = CG_LOCAL_TAG | fbase;
                    E->ltypes[li].members_count = F.fcnt;
                    E->ltypes[li].is_complete = 1u;
                }
                uint finished_tid = F.tid;
                uint next_p = F.end_b + 1u;
                sp--;
                if (sp == 0u) {
                    *out_pos = next_p;
                    return finished_tid;
                }
                stk[sp - 1u].p = next_p;
                pending_child_tid = finished_tid;
                continue;
            }
        }

        uint fbase_tid = 0xFFFFFFFFu;
        if (pending_child_tid != 0xFFFFFFFFu) {
            fbase_tid = pending_child_tid;
            pending_child_tid = 0xFFFFFFFFu;
        } else {
            uint spec = 0u;
            uint p = F.p;
            uint sguard = 0u;
            uint pushed_child = 0u;
            while (p < F.end_b && sguard < 64u) {
                sguard++;
                uchar ck = cgk(E, p);
                if (ck == (uchar)TK_CONST || ck == (uchar)TK_VOLATILE || ck == (uchar)TK_RESTRICT ||
                    ck == (uchar)TK_EXTENSION) { p++; continue; }
                if (ck == (uchar)TK_ATTRIBUTE || ck == (uchar)TK_ALIGNAS) { cg_skip_attrs(E, &p); continue; }
                if (ck == (uchar)TK_VOID) { spec |= 1u << 0; p++; continue; }
                if (ck == (uchar)TK_BOOL) { spec |= 1u << 1; p++; continue; }
                if (ck == (uchar)TK_CHAR_KW) { spec |= 1u << 2; p++; continue; }
                if (ck == (uchar)TK_SHORT) { spec |= 1u << 3; p++; continue; }
                if (ck == (uchar)TK_INT_KW) { spec |= 1u << 4; p++; continue; }
                if (ck == (uchar)TK_LONG) {
                    if ((spec & (1u << 5)) != 0u) spec |= 1u << 6; else spec |= 1u << 5;
                    p++; continue;
                }
                if (ck == (uchar)TK_FLOAT_KW || ck == (uchar)TK_FLOAT32 || ck == (uchar)TK_FLOAT32X) { spec |= 1u << 7; p++; continue; }
                if (ck == (uchar)TK_DOUBLE || ck == (uchar)TK_FLOAT64 || ck == (uchar)TK_FLOAT64X) { spec |= 1u << 8; p++; continue; }
                if (ck == (uchar)TK_SIGNED) { spec |= 1u << 9; p++; continue; }
                if (ck == (uchar)TK_UNSIGNED) { spec |= 1u << 10; p++; continue; }
                if (ck == (uchar)TK_INT128) {
                    spec |= 1u << 11;
                    if (cg_tok_int128_unsigned(E, p) != 0u) spec |= 1u << 10;
                    p++; continue;
                }
                if (ck == (uchar)TK_BUILTIN_VA_LIST) { spec |= 1u << 12; p++; continue; }
                if (ck == (uchar)TK_TYPEOF) {
                    p++;
                    if (p < F.end_b && cgk(E, p) == (uchar)TK_LPAREN) {
                        uint m = cg_find_match(E, p);
                        if (m > p && m < F.end_b) {
                            if (cg_looks_like_type_start(E, p + 1u)) {
                                uint ep = p + 1u;
                                uint tt = cg_lookup_simple_type_leaf(E, p + 1u, m, &ep);
                                if (tt != 0xFFFFFFFFu) fbase_tid = tt;
                            } else {
                                fbase_tid = cg_typeof_expr_leaf(E, p + 1u, m);
                            }
                            p = m + 1u;
                        }
                    }
                    continue;
                }
                if (ck == (uchar)TK_STRUCT || ck == (uchar)TK_UNION) {
                    uchar subk = ck;
                    p++;
                    uint sto = 0u, stl = 0u;
                    if (p < F.end_b && cgk(E, p) == (uchar)TK_IDENT) {
                        sto = E->tok_off[p]; stl = E->tok_len[p];
                        ulong sh = decl_hash_src(E->src, sto, stl);
                        uint found = cg_lookup_tag_tid(E, sto, stl, sh);
                        if (found != 0xFFFFFFFFu) fbase_tid = found;
                        p++;
                    }
                    if (p < F.end_b && cgk(E, p) == (uchar)TK_LBRACE) {
                        if (sp >= 6u) { cg_set_error(E, CG_ERR_TOO_DEEP, p); return 0xFFFFFFFFu; }
                        uint sub_rb = cg_find_match(E, p);
                        if (sub_rb <= p || sub_rb >= F.end_b) { cg_set_error(E, CG_ERR_SYNTAX, p); return 0xFFFFFFFFu; }
                        uint ctid = cg_alloc_ltype(E, (subk == (uchar)TK_UNION) ? (uchar)TY_UNION : (uchar)TY_STRUCT);
                        if (E->fatal) return 0xFFFFFFFFu;
                        if (stl > 0u) {
                            ulong sh = decl_hash_src(E->src, sto, stl);
                            cg_add_local(E, sto, stl, sh, ctid, 0, CG_LF_TAG, 0u, 0u);
                        }
                        stk[sp].tid = ctid;
                        stk[sp].is_union = (subk == (uchar)TK_UNION) ? 1u : 0u;
                        stk[sp].cur_off = 0u;
                        stk[sp].max_al = 1u;
                        stk[sp].max_sz = 0u;
                        stk[sp].p = p + 1u;
                        stk[sp].end_b = sub_rb;
                        stk[sp].fcnt = 0u;
                        sp++;
                        pushed_child = 1u;
                        break;
                    }
                    continue;
                }
                if (ck == (uchar)TK_ENUM) {
                    p++;
                    uint e_tag_off = 0u, e_tag_len = 0u;
                    if (p < F.end_b && cgk(E, p) == (uchar)TK_IDENT) {
                        e_tag_off = E->tok_off[p]; e_tag_len = E->tok_len[p];
                        ulong eh = decl_hash_src(E->src, e_tag_off, e_tag_len);
                        uint found = cg_lookup_tag_tid(E, e_tag_off, e_tag_len, eh);
                        if (found != 0xFFFFFFFFu) fbase_tid = found;
                        p++;
                    }
                    if (p < F.end_b && cgk(E, p) == (uchar)TK_LBRACE) {
                        uint nextp = p;
                        uint etid2 = cg_parse_local_agg_def(E, (uchar)TK_ENUM, e_tag_off, e_tag_len, p, &nextp);
                        if (E->fatal || etid2 == 0xFFFFFFFFu) return 0xFFFFFFFFu;
                        fbase_tid = etid2;
                        p = nextp;
                        continue;
                    }
                    if (fbase_tid == 0xFFFFFFFFu) {
                        uint ftid_new = cg_alloc_ltype(E, (uchar)TY_ENUM);
                        if ((ftid_new & CG_LOCAL_TAG) != 0u) {
                            uint li2 = ftid_new & CG_LOCAL_INDEX_MASK;
                            E->ltypes[li2].size = 4u; E->ltypes[li2].align = 4u;
                            E->ltypes[li2].is_unsigned = 0u; E->ltypes[li2].is_complete = 0u;
                        }
                        if (e_tag_len > 0u) {
                            ulong eh2 = decl_hash_src(E->src, e_tag_off, e_tag_len);
                            cg_add_local(E, e_tag_off, e_tag_len, eh2, ftid_new, 0, CG_LF_TAG, 0u, 0u);
                        }
                        fbase_tid = ftid_new;
                    }
                    continue;
                }
                if (ck == (uchar)TK_IDENT && fbase_tid == 0xFFFFFFFFu && spec == 0u) {
                    uint no = E->tok_off[p], nl = E->tok_len[p];
                    ulong nh = decl_hash_src(E->src, no, nl);
                    uint td = cg_lookup_typedef_tid(E, no, nl, nh);
                    if (td != 0xFFFFFFFFu) { fbase_tid = td; p++; continue; }
                }
                break;
            }
            if (pushed_child != 0u) continue;
            if (fbase_tid == 0xFFFFFFFFu) fbase_tid = cg_resolve_spec_flags(spec, E->opts_flags);
            if (fbase_tid == 0xFFFFFFFFu) { cg_set_error(E, CG_ERR_BAD_TYPE, F.p); return 0xFFFFFFFFu; }
            F.p = p;
        }

        if (F.p < F.end_b && cgk(E, F.p) == (uchar)TK_SEMI) {
            uint fsz = cg_tsize(E, fbase_tid);
            uint fal = cg_talign(E, fbase_tid); if (fal == 0u) fal = 1u;
            uint foff = F.is_union ? 0u : ((F.cur_off + fal - 1u) & ~(fal - 1u));
            if (F.fcnt < 24u) {
                FieldRec fr;
                fr.name_hash = 0UL; fr.name_off = 0u; fr.name_len = 0u;
                fr.type_id = fbase_tid; fr.offset = foff;
                fr.bit_offset = 0u; fr.bit_width = 0u; fr.is_anon = 1u; fr._pad = 0u;
                F.flds[F.fcnt++] = fr;
            }
            if (fal > F.max_al) F.max_al = fal;
            if (F.is_union) { if (fsz > F.max_sz) F.max_sz = fsz; }
            else F.cur_off = foff + fsz;
            F.p++;
            continue;
        }
        // Simple acyclic declarator loop: *qualifiers, (*fn)(...), name, [N], comma/semi
        while (F.p < F.end_b && !E->fatal) {
            uint ftid = fbase_tid;
            uint fno = 0u, fnl = 0u;
            ulong fnh = 0UL;
            while (F.p < F.end_b && cgk(E, F.p) == (uchar)TK_STAR) {
                ftid = cg_make_ptr(E, ftid);
                F.p++;
                while (F.p < F.end_b && (cgk(E, F.p) == (uchar)TK_CONST ||
                       cgk(E, F.p) == (uchar)TK_VOLATILE || cgk(E, F.p) == (uchar)TK_RESTRICT)) F.p++;
            }
            if (F.p < F.end_b && cgk(E, F.p) == (uchar)TK_LPAREN) {
                // Function pointer field: T (*name)(...)
                uint m = cg_find_match(E, F.p);
                uint q = F.p + 1u;
                while (q < m && cgk(E, q) == (uchar)TK_STAR) q++;
                if (q < m && cgk(E, q) == (uchar)TK_IDENT) {
                    fno = E->tok_off[q]; fnl = E->tok_len[q];
                    fnh = decl_hash_src(E->src, fno, fnl);
                }
                ftid = TID_PTR;
                F.p = (m + 1u <= F.end_b) ? (m + 1u) : F.end_b;
                if (F.p < F.end_b && cgk(E, F.p) == (uchar)TK_LPAREN) {
                    uint pm = cg_find_match(E, F.p);
                    F.p = (pm + 1u <= F.end_b) ? (pm + 1u) : F.end_b;
                }
            } else if (F.p < F.end_b && cgk(E, F.p) == (uchar)TK_IDENT) {
                fno = E->tok_off[F.p]; fnl = E->tok_len[F.p];
                fnh = decl_hash_src(E->src, fno, fnl);
                F.p++;
            }
            uint dims[4]; uint ndims = 0u;
            while (F.p < F.end_b && cgk(E, F.p) == (uchar)TK_LBRACK) {
                uint bm = cg_find_match(E, F.p);
                ulong alen = 0UL; uint ok = 0u;
                if (bm > F.p + 1u) cg_simple_const_range(E, F.p + 1u, bm, &alen, &ok);
                if (ndims < 4u) dims[ndims++] = (ok != 0u) ? (uint)alen : 0u;
                F.p = (bm + 1u <= F.end_b) ? (bm + 1u) : F.end_b;
            }
            for (int di = (int)ndims - 1; di >= 0; di--) ftid = cg_make_array(E, ftid, dims[di]);
            while (F.p < F.end_b && (cgk(E, F.p) == (uchar)TK_ATTRIBUTE || cgk(E, F.p) == (uchar)TK_ALIGNAS)) {
                uint mal = 0u, mcl = 0xFFFFFFFFu;
                cg_skip_attrs_full(E, &F.p, &mal, &mcl);
            }
            uint is_bf = 0u;
            if (F.p < F.end_b && cgk(E, F.p) == (uchar)TK_COLON) {
                is_bf = 1u;
                F.p++;
                int bdp = 0, bdb = 0, bdc = 0;
                while (F.p < F.end_b) {
                    uchar bk = cgk(E, F.p);
                    if (bk == (uchar)TK_LPAREN) bdp++;
                    else if (bk == (uchar)TK_RPAREN && bdp > 0) bdp--;
                    else if (bk == (uchar)TK_LBRACK) bdb++;
                    else if (bk == (uchar)TK_RBRACK && bdb > 0) bdb--;
                    else if (bk == (uchar)TK_LBRACE) bdc++;
                    else if (bk == (uchar)TK_RBRACE && bdc > 0) bdc--;
                    else if (bdp == 0 && bdb == 0 && bdc == 0 && (bk == (uchar)TK_COMMA || bk == (uchar)TK_SEMI)) break;
                    F.p++;
                }
            }
            uint fsz = cg_tsize(E, ftid);
            uint fal = cg_talign(E, ftid); if (fal == 0u) fal = 1u;
            if (is_bf != 0u && fnl == 0u) { fsz = 0u; fal = 1u; }
            uint foff = F.is_union ? 0u : ((F.cur_off + fal - 1u) & ~(fal - 1u));
            if (F.fcnt < 24u) {
                FieldRec fr;
                fr.name_hash = fnh; fr.name_off = fno; fr.name_len = fnl;
                fr.type_id = ftid; fr.offset = foff;
                fr.bit_offset = 0u; fr.bit_width = 0u;
                fr.is_anon = (fnl == 0u) ? 1u : 0u; fr._pad = 0u;
                F.flds[F.fcnt++] = fr;
            }
            if (fal > F.max_al) F.max_al = fal;
            if (F.is_union) { if (fsz > F.max_sz) F.max_sz = fsz; }
            else F.cur_off = foff + fsz;
            if (F.p < F.end_b && cgk(E, F.p) == (uchar)TK_COMMA) { F.p++; continue; }
            if (F.p < F.end_b && cgk(E, F.p) == (uchar)TK_SEMI) { F.p++; break; }
            break;
        }
    }
    cg_set_error(E, CG_ERR_SYNTAX, lbrace);
    return 0xFFFFFFFFu;
}

// Parse declaration specifiers (type part only; storage/qualifiers skipped).
inline uint cg_typeof_stmt_expr_last(device CgEnv* E, uint lbrace, thread uint* out_s, thread uint* out_e) {
    uint m = cg_find_match(E, lbrace);
    if (m <= lbrace || m > E->body_end) return 0u;
    uint last_s = lbrace + 1u, last_e = m, cur_s = lbrace + 1u;
    int dp = 0, db = 0, dc = 0;
    for (uint q = lbrace + 1u; q < m; q++) {
        uchar qk = E->tok_kind[q];
        if (qk == (uchar)TK_LPAREN) dp++;
        else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
        else if (qk == (uchar)TK_LBRACK) db++;
        else if (qk == (uchar)TK_RBRACK && db > 0) db--;
        else if (qk == (uchar)TK_LBRACE) dc++;
        else if (qk == (uchar)TK_RBRACE && dc > 0) dc--;
        else if (qk == (uchar)TK_SEMI && dp == 0 && db == 0 && dc == 0) {
            if (q > cur_s) { last_s = cur_s; last_e = q; }
            cur_s = q + 1u;
        }
    }
    if (m > cur_s) { last_s = cur_s; last_e = m; }
    *out_s = last_s; *out_e = last_e;
    return (last_s < last_e) ? 1u : 0u;
}

inline uint cg_typeof_expr_core(device CgEnv* E, uint s, uint e) {
    uint p = s;
    uint deref = 0u, addr = 0u;
    uint extra_ptrs = 0u;
    uint iter = 0u;
    while (p < e && iter < 16u) {
        iter++;
        uchar k = E->tok_kind[p];
        if (k == (uchar)TK_LPAREN) {
            uint m = cg_find_match(E, p);
            if (m == e - 1u) {
                if (p + 1u < m && E->tok_kind[p + 1u] == (uchar)TK_LBRACE) {
                    // GNU statement expression inside typeof(({ ...; last_expr; }))
                    uint bm = cg_find_match(E, p + 1u);
                    if (bm > p + 1u && bm < m) {
                        uint last_s = p + 2u, last_e = bm;
                        uint cur_s = p + 2u;
                        int dp = 0, db = 0, dc = 0;
                        for (uint q = p + 2u; q < bm; q++) {
                            uchar qk = E->tok_kind[q];
                            if (qk == (uchar)TK_LPAREN) dp++;
                            else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
                            else if (qk == (uchar)TK_LBRACK) db++;
                            else if (qk == (uchar)TK_RBRACK && db > 0) db--;
                            else if (qk == (uchar)TK_LBRACE) dc++;
                            else if (qk == (uchar)TK_RBRACE && dc > 0) dc--;
                            else if (qk == (uchar)TK_SEMI && dp == 0 && db == 0 && dc == 0) {
                                if (q > cur_s) { last_s = cur_s; last_e = q; }
                                cur_s = q + 1u;
                            }
                        }
                        if (bm > cur_s) { last_s = cur_s; last_e = bm; }
                        p = last_s;
                        e = last_e;
                        continue;
                    }
                }
                p++; e--; continue;
            }
            if (m < e - 1u && cg_looks_like_type_start(E, p + 1u)) {
                // Check for (typeof(inner) *...) expr -> unwrap iteratively!
                uint tp = p + 1u;
                while (tp < m && (E->tok_kind[tp] == (uchar)TK_CONST || E->tok_kind[tp] == (uchar)TK_VOLATILE ||
                                  E->tok_kind[tp] == (uchar)TK_RESTRICT || E->tok_kind[tp] == (uchar)TK_EXTENSION)) tp++;
                if (tp < m && E->tok_kind[tp] == (uchar)TK_TYPEOF && tp + 1u < m && E->tok_kind[tp + 1u] == (uchar)TK_LPAREN) {
                    uint tm = cg_find_match(E, tp + 1u);
                    if (tm > tp + 1u && tm < m) {
                        uint stars = 0u;
                        for (uint sp = tm + 1u; sp < m; sp++) {
                            if (E->tok_kind[sp] == (uchar)TK_STAR) stars++;
                        }
                        if (deref > 0u && stars > 0u) {
                            uint cancel = (deref < stars) ? deref : stars;
                            deref -= cancel;
                            stars -= cancel;
                        }
                        extra_ptrs += stars;
                        p = tp + 2u;
                        e = tm;
                        continue;
                    }
                }
                uint ep = p + 1u;
                uint ctid = cg_lookup_simple_type_leaf(E, p + 1u, m, &ep);
                if (ctid != 0xFFFFFFFFu && ep == m) {
                    uint tid = ctid;
                    for (uint sp = 0u; sp < extra_ptrs; sp++) tid = cg_make_ptr(E, tid);
                    while (deref > 0u) { TypeRec tr = cg_trec(E, tid); if (tr.kind == TY_PTR || tr.kind == TY_ARRAY) tid = tr.base; deref--; }
                    if (addr > 0u) tid = cg_make_ptr(E, tid);
                    return tid;
                }
            }
            if (m < e - 1u && (E->tok_kind[m + 1u] == (uchar)TK_PLUS || E->tok_kind[m + 1u] == (uchar)TK_MINUS)) {
                // Pointer arithmetic like typeof((&x->f) + 1) or typeof((ptr) + 0): type comes from LHS.
                p = p + 1u;
                e = m;
                continue;
            }
            break;
        }
        if (k == (uchar)TK_STAR) { deref++; p++; continue; }
        if (k == (uchar)TK_AMP) { addr++; p++; continue; }
        break;
    }
    if (p >= e) return TID_I32;
    uint base_end = e, post = e;
    uint tid = 0xFFFFFFFFu;
    if (E->tok_kind[p] == (uchar)TK_LPAREN) {
        uint m = cg_find_match(E, p);
        if (m > p && m < e) {
            // GNU statement expression as primary: ({ ...; last_expr; })...
            if (p + 1u < m && E->tok_kind[p + 1u] == (uchar)TK_LBRACE) {
                uint ss = 0u, se = 0u;
                if (cg_typeof_stmt_expr_last(E, p + 1u, &ss, &se) != 0u) {
                    p = ss; base_end = se; post = m + 1u;
                }
            }
            if (p < e && E->tok_kind[p] == (uchar)TK_LPAREN) {
                // Check for ((Type*)0)->member
                uint ip = p + 1u;
                if (ip < m && E->tok_kind[ip] == (uchar)TK_LPAREN && cg_looks_like_type_start(E, ip + 1u)) {
                    uint cm = cg_find_match(E, ip);
                    if (cm > ip && cm < m) {
                        uint ep = ip + 1u;
                        uint ctid = cg_lookup_simple_type_leaf(E, ip + 1u, cm, &ep);
                        if (ctid != 0xFFFFFFFFu) { tid = ctid; post = m + 1u; }
                    }
                }
                if (tid == 0xFFFFFFFFu) {
                    p++; base_end = m; post = m + 1u;
                    while (p < base_end && E->tok_kind[p] == (uchar)TK_LPAREN && cg_find_match(E, p) == base_end - 1u) { p++; base_end--; }
                }
            }
        }
    }
    uint inner_deref = 0u, inner_addr = 0u;
    if (tid == 0xFFFFFFFFu && p < base_end) {
        // Iterative chain walk with descent into parenthesized primaries, e.g.
        // (&(wq)->pwqs)->next from READ_ONCE()/list_for_each_entry_rcu()
        // expansions: typeof(((&(wq)->pwqs)->next)). Without descent, '&' followed
        // by '(' falls through, the whole chain mistypes as int, and member loads
        // through the resulting pointer emit 32-bit ldrsw (workqueue boot hang).
        uint st_deref[8]; uint st_addr[8]; uint st_end[8]; uint st_resume[8];
        uint st_kind[8]; uint st_stars[8];
        int st_sp = 0;
        uint cur_end = base_end;
        uint witer = 0u;
        while (witer < 96u) {
            witer++;
            if (p >= cur_end) {
                // End of current level: ')' of a descended group, or end of range.
                // Nested levels apply their pending * / & and pop to the parent;
                // the base level's pending ops are applied below after the loop.
                if (p > cur_end || tid == 0xFFFFFFFFu) break;
                if (st_sp <= 0) break;
                if (inner_deref > 0u && inner_addr > 0u) {
                    uint cancel = (inner_deref < inner_addr) ? inner_deref : inner_addr;
                    inner_deref -= cancel;
                    inner_addr -= cancel;
                }
                while (inner_deref > 0u) {
                    TypeRec tr = cg_trec(E, tid);
                    if (tr.kind == TY_PTR || tr.kind == TY_ARRAY) tid = tr.base;
                    inner_deref--;
                }
                if (inner_addr > 0u) tid = cg_make_ptr(E, tid);
                st_sp--;
                uint popped_kind = st_kind[st_sp];
                uint popped_stars = st_stars[st_sp];
                inner_deref = st_deref[st_sp];
                inner_addr = st_addr[st_sp];
                cur_end = st_end[st_sp];
                if (popped_kind == 2u) {
                    for (uint cs = 0u; cs < popped_stars; cs++) tid = cg_make_ptr(E, tid);
                    p = cur_end;
                } else {
                    p = st_resume[st_sp];
                }
                continue;
            }
            uchar pk = E->tok_kind[p];
            if (pk == (uchar)TK_STAR) { inner_deref++; p++; continue; }
            if (pk == (uchar)TK_AMP) { inner_addr++; p++; continue; }
            if (pk == (uchar)TK_RPAREN) { p++; continue; }
            if (pk == (uchar)TK_LPAREN) {
                uint m = cg_find_match(E, p);
                if (m <= p || m >= cur_end) break;
                if (tid != 0xFFFFFFFFu) {
                    // Call postfix on a resolved function / function pointer.
                    TypeRec tr = cg_trec(E, tid);
                    if (tr.kind == TY_PTR) tr = cg_trec(E, tr.base);
                    if (tr.kind == TY_FUNC) tid = tr.base;
                    p = m + 1u; continue;
                }
                // GNU statement expression inside a chain, e.g.
                // (*( { ...; last_expr; } ))->field from per_cpu_ptr()/RELOC_HIDE.
                if (p + 1u < m && E->tok_kind[p + 1u] == (uchar)TK_LBRACE) {
                    uint ss = 0u, se = 0u;
                    if (cg_typeof_stmt_expr_last(E, p + 1u, &ss, &se) == 0u) break;
                    if (st_sp >= 8) break;
                    st_deref[st_sp] = inner_deref; st_addr[st_sp] = inner_addr;
                    st_end[st_sp] = cur_end; st_resume[st_sp] = m + 1u;
                    st_kind[st_sp] = 1u; st_stars[st_sp] = 0u;
                    st_sp++;
                    inner_deref = 0u; inner_addr = 0u;
                    cur_end = se; p = ss;
                    continue;
                }
                // Cast expressions: (typeof(inner) stars) operand, and plain
                // (Type) operand / ((Type*)0)->field.  Resolve the cast type;
                // the cast expression's type is independent of the operand.
                if (cg_looks_like_type_start(E, p + 1u)) {
                    uint tp = p + 1u;
                    while (tp < m && (E->tok_kind[tp] == (uchar)TK_CONST ||
                                      E->tok_kind[tp] == (uchar)TK_VOLATILE ||
                                      E->tok_kind[tp] == (uchar)TK_RESTRICT ||
                                      E->tok_kind[tp] == (uchar)TK_EXTENSION)) tp++;
                    if (tp < m && E->tok_kind[tp] == (uchar)TK_TYPEOF &&
                        tp + 1u < m && E->tok_kind[tp + 1u] == (uchar)TK_LPAREN) {
                        uint tm = cg_find_match(E, tp + 1u);
                        if (tm > tp + 1u && tm < m) {
                            uint stars = 0u;
                            for (uint sp = tm + 1u; sp < m; sp++) {
                                if (E->tok_kind[sp] == (uchar)TK_STAR) stars++;
                            }
                            uint args = tp + 2u, arge = tm;
                            if (cg_looks_like_type_start(E, args)) {
                                uint tep = args;
                                uint ttid = cg_lookup_simple_type_leaf(E, args, arge, &tep);
                                if (ttid != 0xFFFFFFFFu && tep == arge) {
                                    for (uint cs = 0u; cs < stars; cs++) ttid = cg_make_ptr(E, ttid);
                                    tid = ttid; p = cur_end;
                                    continue;
                                }
                            }
                            if (st_sp >= 8) break;
                            st_deref[st_sp] = inner_deref; st_addr[st_sp] = inner_addr;
                            st_end[st_sp] = cur_end; st_resume[st_sp] = m + 1u;
                            st_kind[st_sp] = 2u; st_stars[st_sp] = stars;
                            st_sp++;
                            inner_deref = 0u; inner_addr = 0u;
                            cur_end = arge; p = args;
                            continue;
                        }
                    }
                    uint tep = p + 1u;
                    uint ctid = cg_lookup_simple_type_leaf(E, p + 1u, m, &tep);
                    if (ctid != 0xFFFFFFFFu && tep == m) {
                        tid = ctid; p = cur_end;
                        continue;
                    }
                    break;
                }
                if (st_sp >= 8) break;
                st_deref[st_sp] = inner_deref; st_addr[st_sp] = inner_addr;
                st_end[st_sp] = cur_end; st_resume[st_sp] = m + 1u;
                st_kind[st_sp] = 0u; st_stars[st_sp] = 0u;
                st_sp++;
                inner_deref = 0u; inner_addr = 0u;
                cur_end = m; p++;
                continue;
            }
            if (tid == 0xFFFFFFFFu) {
                if (pk == (uchar)TK_IDENT) {
                    uint off = E->tok_off[p], len = E->tok_len[p];
                    int li = cg_find_local_name(E, off, len);
                    if (li >= 0) tid = cg_locals(E)[li].tid;
                    else {
                        ulong h = decl_hash_src(E->src, off, len);
                        int si = tu_find_sym(E->syms, E->sym_hash, E->hash_cap, h, E->src, off, len);
                        if (si >= 0) tid = E->syms[si].type_id;
                    }
                    p++;
                } else if (pk == (uchar)TK_INT) {
                    uint lw = 4u, lu = 0u;
                    cg_classify_int_literal(E, p, E->tok_val[p], &lw, &lu);
                    tid = (lw == 8u) ? (lu ? TID_U64 : TID_I64) : (lu ? TID_U32 : TID_I32);
                    p++;
                } else if (pk == (uchar)TK_CHAR) {
                    tid = TID_I32;
                    p++;
                } else if (pk == (uchar)TK_FLOAT) {
                    tid = ((E->tok_flags[p] & (ushort)TF_FLOAT32) != 0u) ? TID_F32 : TID_F64;
                    p++;
                } else if (pk == (uchar)TK_STR) {
                    tid = cg_make_ptr(E, ((E->opts_flags & 1u) != 0u) ? TID_U8 : TID_I8);
                    p++;
                } else break;
                if (tid == 0xFFFFFFFFu) break;
                if (post == e) post = p;
                // Flat chain (no peeled paren group): leave postfix ops for the
                // q-walk below, matching the previous behavior.
                if (base_end >= e) break;
                continue;
            }
            if (pk == (uchar)TK_LBRACK) {
                uint m = cg_find_match(E, p);
                if (m <= p || m >= cur_end) break;
                TypeRec tr = cg_trec(E, tid);
                if (tr.kind == TY_ARRAY || tr.kind == TY_PTR) tid = tr.base;
                p = m + 1u; continue;
            }
            if (pk == (uchar)TK_DOT || pk == (uchar)TK_ARROW) {
                if (pk == (uchar)TK_ARROW) {
                    TypeRec tr = cg_trec(E, tid);
                    if (tr.kind == TY_PTR || tr.kind == TY_ARRAY) tid = tr.base;
                }
                p++;
                if (p >= cur_end || E->tok_kind[p] != (uchar)TK_IDENT) break;
                uint mo = E->tok_off[p], ml = E->tok_len[p];
                ulong mh = decl_hash_src(E->src, mo, ml);
                uint foff = 0u; FieldRec fr;
                if (cg_find_field(E, tid, mh, mo, ml, &foff, &fr) == 0u) break;
                tid = fr.type_id;
                p++; continue;
            }
            break;
        }
        if (tid != 0xFFFFFFFFu) {
            if (inner_deref > 0u && inner_addr > 0u) {
                uint cancel = (inner_deref < inner_addr) ? inner_deref : inner_addr;
                inner_deref -= cancel;
                inner_addr -= cancel;
            }
            while (inner_deref > 0u) {
                TypeRec tr = cg_trec(E, tid);
                if (tr.kind == TY_PTR || tr.kind == TY_ARRAY) tid = tr.base;
                inner_deref--;
            }
            if (inner_addr > 0u) tid = cg_make_ptr(E, tid);
        }
    }
    if (tid == 0xFFFFFFFFu) return TID_I32;
    uint q = post;
    while (q < e) {
        uchar qk = E->tok_kind[q];
        if (qk == (uchar)TK_LBRACK) {
            uint m = cg_find_match(E, q);
            if (m <= q || m >= e) break;
            TypeRec tr = cg_trec(E, tid);
            if (tr.kind == TY_ARRAY || tr.kind == TY_PTR) tid = tr.base;
            q = m + 1u; continue;
        }
        if (qk == (uchar)TK_DOT || qk == (uchar)TK_ARROW) {
            if (qk == (uchar)TK_ARROW) {
                TypeRec tr = cg_trec(E, tid);
                if (tr.kind == TY_PTR || tr.kind == TY_ARRAY) tid = tr.base;
            }
            q++;
            if (q >= e || E->tok_kind[q] != (uchar)TK_IDENT) break;
            uint mo = E->tok_off[q], ml = E->tok_len[q];
            ulong mh = decl_hash_src(E->src, mo, ml);
            uint foff = 0u; FieldRec fr;
            if (cg_find_field(E, tid, mh, mo, ml, &foff, &fr) == 0u) break;
            tid = fr.type_id;
            q++; continue;
        }
        if (qk == (uchar)TK_LPAREN) {
            uint m = cg_find_match(E, q);
            if (m <= q || m >= e) break;
            TypeRec tr = cg_trec(E, tid);
            if (tr.kind == TY_PTR) tr = cg_trec(E, tr.base);
            if (tr.kind == TY_FUNC) tid = tr.base;
            q = m + 1u; continue;
        }
        break;
    }
    for (uint sp = 0u; sp < extra_ptrs; sp++) tid = cg_make_ptr(E, tid);
    if (deref > 0u && addr > 0u) {
        uint cancel = (deref < addr) ? deref : addr;
        deref -= cancel;
        addr -= cancel;
    }
    while (deref > 0u) {
        TypeRec tr = cg_trec(E, tid);
        if (tr.kind == TY_PTR || tr.kind == TY_ARRAY) tid = tr.base;
        deref--;
    }
    if (addr > 0u) tid = cg_make_ptr(E, tid);
    return tid;
}

inline uint cg_typeof_is_ptrlike(device CgEnv* E, uint tid) {
    uchar k = cg_trec(E, tid).kind;
    return (k == TY_PTR || k == TY_ARRAY) ? 1u : 0u;
}
inline uint cg_typeof_decay_ptr(device CgEnv* E, uint tid) {
    TypeRec tr = cg_trec(E, tid);
    if (tr.kind == TY_ARRAY) return cg_make_ptr(E, tr.base);
    return tid;
}
inline uint cg_typeof_is_void_ptr(device CgEnv* E, uint tid) {
    TypeRec tr = cg_trec(E, tid);
    return (tr.kind == TY_PTR && tr.base == TID_VOID) ? 1u : 0u;
}
inline uint cg_typeof_is_nonvoid_ptr(device CgEnv* E, uint tid) {
    TypeRec tr = cg_trec(E, tid);
    if (tr.kind == TY_ARRAY) return (tr.base != TID_VOID) ? 1u : 0u;
    return (tr.kind == TY_PTR && tr.base != TID_VOID) ? 1u : 0u;
}
inline uint cg_typeof_expr_is_null_const(device CgEnv* E, uint s, uint e) {
    uint guard = 0u;
    while (guard < 8u && s < e) {
        guard++;
        if (E->tok_kind[s] == (uchar)TK_LPAREN && cg_find_match(E, s) == e - 1u) { s++; e--; continue; }
        if (E->tok_kind[s] == (uchar)TK_LPAREN) {
            uint m = cg_find_match(E, s);
            if (m + 1u < e) {
                uint ep = s + 1u;
                uint ctid = cg_lookup_simple_type_leaf(E, s + 1u, m, &ep);
                if (ctid != 0xFFFFFFFFu && ep == m) { s = m + 1u; continue; }
            }
        }
        break;
    }
    if (s + 1u == e) {
        uchar k = E->tok_kind[s];
        if (k == (uchar)TK_INT && E->tok_val[s] == 0UL) return 1u;
        if (k == (uchar)TK_CHAR && (E->tok_val[s] & 0xFFUL) == 0UL) return 1u;
    }
    return 0u;
}

inline uint cg_typeof_is_assign_tok(uchar k) {
    return (k >= (uchar)TK_ASSIGN && k <= (uchar)TK_OR_ASSIGN) ? 1u : 0u;
}

__attribute__((noinline)) inline uint cg_typeof_expr_leaf(device CgEnv* E, uint s, uint e) {
    if (s >= e) return TID_I32;
    // Explicit work + result stacks: strictly iterative, zero recursion.
    uint t_kind[96]; uint t_s[96]; uint t_e[96]; uint t_op[96];
    uint rv[96]; uchar rn[96];
    int sp = 0, rsp = 0;
    uint orig_s = s, orig_e = e;
    t_kind[sp] = 0u; t_s[sp] = orig_s; t_e[sp] = orig_e; t_op[sp] = 0u; sp++;
    uint guard = 0u;
    while (sp > 0 && guard < 4096u && !E->fatal) {
        guard++;
        sp--;
        uint kind = t_kind[sp];
        uint a = t_s[sp], b = t_e[sp], op = t_op[sp];
        if (kind == 0u) {
            // Analyze range [a,b) -> push one result type (unless sub-tasks were scheduled).
            uint rnull = cg_typeof_expr_is_null_const(E, a, b);
            uint resolved = 0u;
            uint pushed_task = 0u;
            uint res_tid = TID_I32;
            uint inner_guard = 0u;
            while (!resolved && inner_guard < 128u) {
                inner_guard++;
                if (a >= b) { res_tid = TID_I32; rnull = 0u; break; }
                // Unwrap outer matching parens, statement expressions, and comma.
                uint unwrapped = 0u;
                while (a < b && E->tok_kind[a] == (uchar)TK_LPAREN && cg_find_match(E, a) == b - 1u) {
                    if (a + 1u < b - 1u && E->tok_kind[a + 1u] == (uchar)TK_LBRACE) {
                        uint bm = cg_find_match(E, a + 1u);
                        if (bm > a + 1u && bm < b - 1u) {
                            // GNU statement expression: analyze its last expression.
                            uint last_s = a + 2u, last_e = bm;
                            uint cur_s = a + 2u;
                            int dp = 0, db = 0, dc = 0;
                            for (uint q = a + 2u; q < bm; q++) {
                                uchar qk = E->tok_kind[q];
                                if (qk == (uchar)TK_LPAREN) dp++;
                                else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
                                else if (qk == (uchar)TK_LBRACK) db++;
                                else if (qk == (uchar)TK_RBRACK && db > 0) db--;
                                else if (qk == (uchar)TK_LBRACE) dc++;
                                else if (qk == (uchar)TK_RBRACE && dc > 0) dc--;
                                else if (qk == (uchar)TK_SEMI && dp == 0 && db == 0 && dc == 0) {
                                    if (q > cur_s) { last_s = cur_s; last_e = q; }
                                    cur_s = q + 1u;
                                }
                            }
                            if (bm > cur_s) { last_s = cur_s; last_e = bm; }
                            a = last_s; b = last_e;
                            unwrapped = 1u;
                            continue;
                        }
                    }
                    a++; b--;
                    unwrapped = 1u;
                }
                if (unwrapped != 0u) continue;
                // Top-level operator scan.
                uint comma_pos = b;
                uint assign_pos = b;
                uint qpos = b, colon_pos = b;
                uint bin_pos = b, bin_tok = 0u;
                int bin_prec = 100;
                uint expect = 1u;
                int qdepth = 0;
                uint scan = a;
                uint sguard = 0u;
                while (scan < b && sguard < 512u) {
                    sguard++;
                    uchar k = E->tok_kind[scan];
                    if (k == (uchar)TK_SIZEOF || k == (uchar)TK_ALIGNOF) {
                        scan++;
                        if (scan < b && E->tok_kind[scan] == (uchar)TK_LPAREN) {
                            uint sm = cg_find_match(E, scan);
                            scan = (sm > scan && sm < b) ? (sm + 1u) : (scan + 1u);
                        } else if (scan < b) {
                            scan++;
                        }
                        expect = 0u;
                        continue;
                    }
                    if (k == (uchar)TK_LPAREN || k == (uchar)TK_LBRACK || k == (uchar)TK_LBRACE) {
                        uint m = cg_find_match(E, scan);
                        if (m <= scan || m >= b) { scan++; continue; }
                        if (k == (uchar)TK_LPAREN) {
                            uint is_cast = 0u;
                            uint ep = scan + 1u;
                            uint ctid = cg_lookup_simple_type_leaf(E, scan + 1u, m, &ep);
                            if (ctid != 0xFFFFFFFFu && ep == m) is_cast = 1u;
                            scan = m + 1u;
                            expect = is_cast ? 1u : 0u;
                            continue;
                        }
                        scan = m + 1u;
                        expect = 0u;
                        continue;
                    }
                    if (k == (uchar)TK_COMMA) {
                        if (expect == 0u) comma_pos = scan;
                        // comma as binary op resets operand expectation
                        expect = 1u;
                        scan++; continue;
                    }
                    if (cg_typeof_is_assign_tok(k) != 0u) {
                        if (expect == 0u && assign_pos == b) assign_pos = scan;
                        expect = 1u; scan++; continue;
                    }
                    if (k == (uchar)TK_QUEST) {
                        if (qpos == b) { qpos = scan; qdepth = 1; }
                        else if (qdepth > 0) qdepth++;
                        expect = 1u; scan++; continue;
                    }
                    if (k == (uchar)TK_COLON) {
                        if (qpos < b && colon_pos == b && qdepth > 0) {
                            qdepth--;
                            if (qdepth == 0) colon_pos = scan;
                        }
                        expect = 1u; scan++; continue;
                    }
                    int prec = cg_tok_bin_prec(k);
                    if (prec > 0 && k != (uchar)TK_COMMA && expect == 0u && !cg_typeof_is_assign_tok(k)) {
                        if (prec < bin_prec || (prec == bin_prec && bin_pos < b)) {
                            // rightmost among equal minimal precedence
                            bin_prec = prec; bin_pos = scan; bin_tok = k;
                        }
                        if (prec < bin_prec) { bin_prec = prec; bin_pos = scan; bin_tok = k; }
                        expect = 1u; scan++; continue;
                    }
                    if ((k == (uchar)TK_PLUS || k == (uchar)TK_MINUS || k == (uchar)TK_AMP ||
                         k == (uchar)TK_STAR || k == (uchar)TK_TILDE || k == (uchar)TK_BANG ||
                         k == (uchar)TK_INC || k == (uchar)TK_DEC) && expect != 0u) {
                        // prefix unary operator
                        scan++; continue;
                    }
                    if (k == (uchar)TK_INC || k == (uchar)TK_DEC) { scan++; continue; }
                    if (k == (uchar)TK_DOT || k == (uchar)TK_ARROW) {
                        expect = 1u; scan++; continue;
                    }
                    if (k == (uchar)TK_SIZEOF || k == (uchar)TK_ALIGNOF) {
                        // unary operator followed by operand
                        expect = 1u; scan++; continue;
                    }
                    expect = 0u;
                    scan++;
                }
                if (comma_pos < b) {
                    a = comma_pos + 1u; rnull = cg_typeof_expr_is_null_const(E, a, b);
                    if (a >= b) { res_tid = TID_I32; resolved = 1u; }
                    continue;
                }
                if (assign_pos < b) {
                    b = assign_pos; rnull = 0u;
                    continue;
                }
                if (qpos < b && colon_pos < b) {
                    // Push ternary combine + true/false branch analyses.
                    if (sp + 2 >= 96) { res_tid = TID_I32; resolved = 1u; break; }
                    t_kind[sp] = 3u; t_s[sp] = 0u; t_e[sp] = 0u; t_op[sp] = 0u; sp++;
                    t_kind[sp] = 0u; t_s[sp] = colon_pos + 1u; t_e[sp] = b; t_op[sp] = 0u; sp++;
                    t_kind[sp] = 0u; t_s[sp] = qpos + 1u; t_e[sp] = colon_pos; t_op[sp] = 0u; sp++;
                    resolved = 1u; pushed_task = 1u;
                    break;
                }
                if (bin_pos < b) {
                    if (sp + 2 >= 96) { res_tid = TID_I32; resolved = 1u; break; }
                    t_kind[sp] = 1u; t_s[sp] = 0u; t_e[sp] = 0u; t_op[sp] = bin_tok; sp++;
                    t_kind[sp] = 0u; t_s[sp] = bin_pos + 1u; t_e[sp] = b; t_op[sp] = 0u; sp++;
                    t_kind[sp] = 0u; t_s[sp] = a; t_e[sp] = bin_pos; t_op[sp] = 0u; sp++;
                    resolved = 1u; pushed_task = 1u;
                    break;
                }
                // _Generic(...)
                if (E->tok_kind[a] == (uchar)TK_GENERIC && a + 1u < b &&
                    E->tok_kind[a + 1u] == (uchar)TK_LPAREN && cg_find_match(E, a + 1u) == b - 1u) {
                    uint lp = a + 1u;
                    uint gm = b - 1u;
                    uint c1 = gm;
                    int dp = 0, db = 0, dc = 0;
                    for (uint q = lp + 1u; q < gm; q++) {
                        uchar qk = E->tok_kind[q];
                        if (qk == (uchar)TK_LPAREN) dp++;
                        else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
                        else if (qk == (uchar)TK_LBRACK) db++;
                        else if (qk == (uchar)TK_RBRACK && db > 0) db--;
                        else if (qk == (uchar)TK_LBRACE) dc++;
                        else if (qk == (uchar)TK_RBRACE && dc > 0) dc--;
                        else if (qk == (uchar)TK_COMMA && dp == 0 && db == 0 && dc == 0) { c1 = q; break; }
                    }
                    if (c1 < gm) {
                        uint ctrl_tid = cg_typeof_expr_core(E, lp + 1u, c1);
                        if (cg_trec(E, ctrl_tid).kind == TY_ARRAY)
                            ctrl_tid = cg_make_ptr(E, cg_trec(E, ctrl_tid).base);
                        uint q = c1 + 1u;
                        uint def_s = 0u, def_e = 0u;
                        uint found_s = 0u, found_e = 0u, have_found = 0u;
                        uint g2 = 0u;
                        while (q < gm && g2 < 64u) {
                            g2++;
                            uint col = gm, aend = gm;
                            dp = 0; db = 0; dc = 0;
                            for (uint r = q; r < gm; r++) {
                                uchar rk = E->tok_kind[r];
                                if (rk == (uchar)TK_LPAREN) dp++;
                                else if (rk == (uchar)TK_RPAREN && dp > 0) dp--;
                                else if (rk == (uchar)TK_LBRACK) db++;
                                else if (rk == (uchar)TK_RBRACK && db > 0) db--;
                                else if (rk == (uchar)TK_LBRACE) dc++;
                                else if (rk == (uchar)TK_RBRACE && dc > 0) dc--;
                                else if (dp == 0 && db == 0 && dc == 0) {
                                    if (rk == (uchar)TK_COLON && col == gm) col = r;
                                    else if (rk == (uchar)TK_COMMA) { aend = r; break; }
                                }
                            }
                            if (col < aend) {
                                if (E->tok_kind[q] == (uchar)TK_DEFAULT) { def_s = col + 1u; def_e = aend; }
                                else if (have_found == 0u) {
                                    uint ep = q;
                                    uint atid = cg_lookup_simple_type_leaf(E, q, col, &ep);
                                    if (atid != 0xFFFFFFFFu && cg_types_compatible(E, ctrl_tid, atid) != 0u) {
                                        found_s = col + 1u; found_e = aend; have_found = 1u;
                                    }
                                }
                            }
                            q = (aend < gm) ? (aend + 1u) : gm;
                        }
                        if (have_found != 0u) { a = found_s; b = found_e; rnull = 0u; continue; }
                        if (def_s < def_e) { a = def_s; b = def_e; rnull = 0u; continue; }
                        res_tid = ctrl_tid; resolved = 1u; break;
                    }
                }
                // __builtin_choose_expr(c, a, b)
                if (E->tok_kind[a] == (uchar)TK_BUILTIN_CHOOSE_EXPR && a + 1u < b &&
                    E->tok_kind[a + 1u] == (uchar)TK_LPAREN && cg_find_match(E, a + 1u) == b - 1u) {
                    uint lp = a + 1u;
                    uint gm = b - 1u;
                    uint c1 = gm, c2 = gm;
                    int dp = 0, db = 0, dc = 0;
                    for (uint q = lp + 1u; q < gm; q++) {
                        uchar qk = E->tok_kind[q];
                        if (qk == (uchar)TK_LPAREN) dp++;
                        else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
                        else if (qk == (uchar)TK_LBRACK) db++;
                        else if (qk == (uchar)TK_RBRACK && db > 0) db--;
                        else if (qk == (uchar)TK_LBRACE) dc++;
                        else if (qk == (uchar)TK_RBRACE && dc > 0) dc--;
                        else if (qk == (uchar)TK_COMMA && dp == 0 && db == 0 && dc == 0) {
                            if (c1 == gm) c1 = q; else if (c2 == gm) { c2 = q; break; }
                        }
                    }
                    if (c1 < gm && c2 < gm) {
                        ulong cv = 0UL; uint cok = 0u;
                        cg_obj_const_u64_leaf(E, lp + 1u, c1, &cv, &cok);
                        uint cs = (cok != 0u && cv != 0UL) ? (c1 + 1u) : (c2 + 1u);
                        uint ce = (cok != 0u && cv != 0UL) ? c2 : gm;
                        a = cs; b = ce; rnull = 0u; continue;
                    }
                }
                // Prefix cast: (Type)expr -> Type
                if (E->tok_kind[a] == (uchar)TK_LPAREN) {
                    uint m = cg_find_match(E, a);
                    if (m > a && m + 1u < b) {
                        uint ep = a + 1u;
                        uint ctid = cg_lookup_simple_type_leaf(E, a + 1u, m, &ep);
                        if (ctid != 0xFFFFFFFFu && ep == m) {
                            res_tid = ctid; resolved = 1u; break;
                        }
                    }
                }
                // Prefix unary operators
                uchar ak = E->tok_kind[a];
                if (ak == (uchar)TK_BANG) { res_tid = TID_I32; rnull = 0u; resolved = 1u; break; }
                if (ak == (uchar)TK_SIZEOF || ak == (uchar)TK_ALIGNOF) { res_tid = TID_U64; rnull = 0u; resolved = 1u; break; }
                if (ak == (uchar)TK_TILDE || ak == (uchar)TK_PLUS || ak == (uchar)TK_MINUS ||
                    ak == (uchar)TK_STAR || ak == (uchar)TK_AMP || ak == (uchar)TK_INC || ak == (uchar)TK_DEC) {
                    if (a + 1u < b) {
                        if (sp + 1 >= 96) { res_tid = TID_I32; resolved = 1u; break; }
                        t_kind[sp] = 2u; t_s[sp] = 0u; t_e[sp] = 0u;
                        t_op[sp] = (ak == (uchar)TK_INC) ? (uint)TK_PLUS :
                                   (ak == (uchar)TK_DEC) ? (uint)TK_PLUS : (uint)ak;
                        sp++;
                        t_kind[sp] = 0u; t_s[sp] = a + 1u; t_e[sp] = b; t_op[sp] = 0u; sp++;
                        resolved = 1u; pushed_task = 1u; break;
                    }
                }
                // Postfix ++/--
                if (b > a + 1u && (E->tok_kind[b - 1u] == (uchar)TK_INC ||
                                   E->tok_kind[b - 1u] == (uchar)TK_DEC)) {
                    // Check token is at top level: fall back to core otherwise.
                    b--;
                    rnull = 0u;
                    continue;
                }
                // Fallback: non-recursive core term analyzer.
                res_tid = cg_typeof_expr_core(E, a, b);
                resolved = 1u;
                break;
            }
            if (pushed_task != 0u) continue;
            if (rsp >= 96) return TID_I32;
            rv[rsp] = res_tid; rn[rsp] = (uchar)(rnull ? 1u : 0u); rsp++;
            continue;
        }
        if (kind == 1u) {
            if (rsp < 2) return TID_I32;
            uint tb = rv[--rsp]; uchar nb = rn[rsp];
            uint ta = rv[--rsp]; uchar na = rn[rsp];
            uint rt = TID_I32;
            if (op == (uint)TK_LOR || op == (uint)TK_LAND ||
                op == (uint)TK_EQ || op == (uint)TK_NE ||
                op == (uint)TK_LT || op == (uint)TK_LE ||
                op == (uint)TK_GT || op == (uint)TK_GE) {
                rt = TID_I32;
            } else if (op == (uint)TK_SHL || op == (uint)TK_SHR) {
                rt = cg_int_promote(E, ta);
            } else if (op == (uint)TK_PLUS || op == (uint)TK_MINUS) {
                uint pa = cg_typeof_is_ptrlike(E, ta);
                uint pb = cg_typeof_is_ptrlike(E, tb);
                if (op == (uint)TK_MINUS && pa != 0u && pb != 0u) {
                    rt = TID_I64;
                } else if (pa != 0u) {
                    rt = cg_typeof_decay_ptr(E, ta);
                } else if (op == (uint)TK_PLUS && pb != 0u) {
                    rt = cg_typeof_decay_ptr(E, tb);
                } else {
                    rt = cg_usual_arith(E, ta, tb);
                }
            } else {
                rt = cg_usual_arith(E, ta, tb);
            }
            if (rsp >= 96) return TID_I32;
            rv[rsp] = rt; rn[rsp] = 0u; rsp++;
            (void)na; (void)nb;
            continue;
        }
        if (kind == 2u) {
            if (rsp < 1) return TID_I32;
            uint t = rv[rsp - 1];
            uint rt = t;
            if (op == (uint)TK_TILDE || op == (uint)TK_PLUS || op == (uint)TK_MINUS) {
                rt = cg_int_promote(E, t);
            } else if (op == (uint)TK_STAR) {
                TypeRec tr = cg_trec(E, t);
                if (tr.kind == TY_PTR || tr.kind == TY_ARRAY) rt = tr.base;
                else if (tr.kind == TY_FUNC) rt = t;
                else rt = TID_I32;
                rn[rsp - 1] = 0u;
            } else if (op == (uint)TK_AMP) {
                rt = cg_make_ptr(E, t);
                rn[rsp - 1] = 0u;
            }
            rv[rsp - 1] = rt;
            continue;
        }
        if (kind == 3u) {
            if (rsp < 2) return TID_I32;
            uint tb = rv[--rsp]; uchar nb = rn[rsp];
            uint ta = rv[--rsp]; uchar na = rn[rsp];
            uint rt = TID_I32;
            if (ta == TID_VOID || tb == TID_VOID) {
                rt = TID_VOID;
            } else {
                uint pa = cg_typeof_is_ptrlike(E, ta);
                uint pb = cg_typeof_is_ptrlike(E, tb);
                if (pa != 0u && pb != 0u) {
                    if (cg_typeof_is_nonvoid_ptr(E, ta) != 0u && cg_typeof_is_void_ptr(E, tb) != 0u) {
                        rt = cg_typeof_decay_ptr(E, ta);
                    } else if (cg_typeof_is_nonvoid_ptr(E, tb) != 0u && cg_typeof_is_void_ptr(E, ta) != 0u) {
                        rt = cg_typeof_decay_ptr(E, tb);
                    } else {
                        rt = cg_typeof_decay_ptr(E, ta);
                    }
                } else if (pa != 0u) {
                    if (nb != 0u || cg_typeof_is_void_ptr(E, tb) != 0u || cg_is_int_tid(E, tb) != 0u) {
                        rt = (cg_typeof_is_nonvoid_ptr(E, ta) != 0u || nb != 0u)
                           ? cg_typeof_decay_ptr(E, ta) : cg_typeof_decay_ptr(E, ta);
                    } else if (pa != 0u) {
                        rt = cg_typeof_decay_ptr(E, ta);
                    } else rt = cg_usual_arith(E, ta, tb);
                } else if (pb != 0u) {
                    if (na != 0u || cg_typeof_is_void_ptr(E, ta) != 0u || cg_is_int_tid(E, ta) != 0u) {
                        rt = cg_typeof_decay_ptr(E, tb);
                    } else rt = cg_typeof_decay_ptr(E, tb);
                } else if ((cg_is_int_tid(E, ta) != 0u || cg_is_float_tid(E, ta) != 0u) &&
                           (cg_is_int_tid(E, tb) != 0u || cg_is_float_tid(E, tb) != 0u)) {
                    rt = cg_usual_arith(E, ta, tb);
                } else if (ta == tb) {
                    rt = ta;
                } else {
                    rt = cg_usual_arith(E, ta, tb);
                }
            }
            if (rsp >= 96) return TID_I32;
            rv[rsp] = rt; rn[rsp] = 0u; rsp++;
            (void)na; (void)nb;
            continue;
        }
        return TID_I32;
    }
    if (rsp < 1) return TID_I32;
    return rv[rsp - 1];
}

// ============================================================
// __builtin_object_size helpers (all strict leaves, no recursion)
// ============================================================
inline void cg_obj_apply_top_op(uchar op, uchar is_un, CgCVal* vs, int* vsp)
{
    if (*vsp < 1) return;
    CgCVal b = vs[--(*vsp)];
    if (is_un != 0u) {
        vs[(*vsp)++] = cg_cval_unary(op, b);
        return;
    }
    if (*vsp < 1) return;
    CgCVal a = vs[--(*vsp)];
    vs[(*vsp)++] = cg_cval_binary(op, a, b);
}

inline void cg_obj_reduce_slot(uchar* ops, uchar* uns, CgCVal* opa, CgCVal* opb,
                               CgCVal* vs, int* vsp, int idx)
{
    uchar op = ops[idx];
    if (op == (uchar)TK_COLON) {
        if (*vsp < 1) return;
        CgCVal ev = vs[--(*vsp)];
        CgCVal c; cg_cval_truth(opa[idx], &c);
        vs[(*vsp)++] = (c.u != 0UL) ? opb[idx] : ev;
        return;
    }
    cg_obj_apply_top_op(op, uns[idx], vs, vsp);
}

__attribute__((noinline)) inline void cg_obj_const_u64_leaf(device CgEnv* E, uint s, uint e,
                                  thread ulong* out_v, thread uint* out_ok)
{
    *out_v = 0UL; *out_ok = 0u;
    if (s >= e) return;
    if (e > E->body_end + 1u) e = E->body_end + 1u;
    CgCVal vs[24];
    CgCVal opa[24];
    CgCVal opb[24];
    uchar ops[24];
    uchar uns[24];
    uchar prs[24];
    int vsp = 0, osp = 0;
    uint pos = s;
    uint expect = 1u;
    uint failed = 0u;
    uint guard = 0u;
    while (pos < e && !failed && guard < 256u) {
        guard++;
        uchar k = E->tok_kind[pos];
        if (expect != 0u) {
            if (k == (uchar)TK_INT) {
                if (vsp >= 24) { failed = 1u; break; }
                vs[vsp++] = cg_cval_int(E->tok_val[pos], 8u, 1u);
                pos++; expect = 0u; continue;
            }
            if (k == (uchar)TK_CHAR) {
                if (vsp >= 24) { failed = 1u; break; }
                vs[vsp++] = cg_cval_int(E->tok_val[pos], 8u, 1u);
                pos++; expect = 0u; continue;
            }
            if (k == (uchar)TK_IDENT) {
                uint off = E->tok_off[pos], len = E->tok_len[pos];
                int li = cg_find_local_name(E, off, len);
                if (li >= 0 && (cg_locals(E)[li].flags & CG_LF_ENUMVAL) != 0u) {
                    if (vsp >= 24) { failed = 1u; break; }
                    vs[vsp++] = cg_cval_int((ulong)(long)cg_locals(E)[li].off, 8u, 1u);
                    pos++; expect = 0u; continue;
                }
                ulong h = decl_hash_src(E->src, off, len);
                int si = tu_find_sym(E->syms, E->sym_hash, E->hash_cap, h, E->src, off, len);
                if (si >= 0 && E->syms[si].kind == (uchar)SYM_ENUMVAL) {
                    if (vsp >= 24) { failed = 1u; break; }
                    vs[vsp++] = cg_cval_int((ulong)E->syms[si].val, 8u, 1u);
                    pos++; expect = 0u; continue;
                }
                failed = 1u; break;
            }
            if (k == (uchar)TK_LPAREN) {
                uint ep = pos + 1u;
                uint ctid = cg_simple_type_ext_leaf(E, pos + 1u, e, &ep);
                if (ctid != 0xFFFFFFFFu && ep < e && E->tok_kind[ep] == (uchar)TK_RPAREN &&
                    (ep > pos + 1u)) {
                    pos = ep + 1u; expect = 1u; continue;
                }
                if (osp >= 24) { failed = 1u; break; }
                ops[osp] = (uchar)TK_LPAREN; uns[osp] = 0u; prs[osp] = 0u;
                opa[osp] = cg_cval_bad(); opb[osp] = cg_cval_bad(); osp++;
                pos++; expect = 1u; continue;
            }
            if (k == (uchar)TK_SIZEOF || k == (uchar)TK_ALIGNOF) {
                uint is_al = (k == (uchar)TK_ALIGNOF) ? 1u : 0u;
                uint p = pos + 1u;
                if (p >= e || E->tok_kind[p] != (uchar)TK_LPAREN) { failed = 1u; break; }
                uint m = cg_find_match(E, p);
                if (m <= p || m >= e) { failed = 1u; break; }
                uint ep = p + 1u;
                uint tid = cg_simple_type_ext_leaf(E, p + 1u, m, &ep);
                ulong rv = 0UL;
                if (tid != 0xFFFFFFFFu && ep == m) {
                    rv = is_al ? (ulong)cg_talign(E, tid) : (ulong)cg_tsize(E, tid);
                } else {
                    uint ok_sz = 0u;
                    rv = cg_sizeof_const_expr_range(E, p + 1u, m, is_al, &ok_sz);
                    if (ok_sz == 0u) {
                        uint et = cg_typeof_expr_leaf(E, p + 1u, m);
                        if (et != 0xFFFFFFFFu && cg_tid_valid(E, et)) {
                            rv = is_al ? (ulong)cg_talign(E, et) : (ulong)cg_tsize(E, et);
                            ok_sz = 1u;
                        }
                    }
                    if (ok_sz == 0u) { failed = 1u; break; }
                }
                if (vsp >= 24) { failed = 1u; break; }
                vs[vsp++] = cg_cval_int(rv, 8u, 1u);
                pos = m + 1u; expect = 0u; continue;
            }
            if (k == (uchar)TK_PLUS || k == (uchar)TK_MINUS ||
                k == (uchar)TK_TILDE || k == (uchar)TK_BANG) {
                if (osp >= 24) { failed = 1u; break; }
                ops[osp] = k; uns[osp] = 1u; prs[osp] = 13u; osp++;
                pos++; expect = 1u; continue;
            }
            failed = 1u; break;
        } else {
            if (k == (uchar)TK_RPAREN) {
                uint found = 0u;
                while (osp > 0 && ops[osp - 1u] != (uchar)TK_LPAREN) {
                    osp--;
                    cg_obj_reduce_slot(ops, uns, opa, opb, vs, &vsp, osp);
                    if (vsp < 1) { failed = 1u; break; }
                }
                if (failed != 0u || osp <= 0) { failed = 1u; break; }
                if (ops[osp - 1u] == (uchar)TK_LPAREN) { osp--; found = 1u; }
                if (found == 0u) { failed = 1u; break; }
                pos++; continue;
            }
            if (k == (uchar)TK_QUEST) {
                while (osp > 0 && ops[osp - 1u] != (uchar)TK_LPAREN && (int)prs[osp - 1u] > 2) {
                    osp--;
                    cg_obj_reduce_slot(ops, uns, opa, opb, vs, &vsp, osp);
                    if (vsp < 1) { failed = 1u; break; }
                }
                if (failed != 0u || vsp < 1 || osp >= 24) { failed = 1u; break; }
                CgCVal cond = vs[--vsp];
                ops[osp] = (uchar)TK_QUEST; uns[osp] = 0u; prs[osp] = 2u;
                opa[osp] = cond; opb[osp] = cg_cval_bad(); osp++;
                pos++; expect = 1u; continue;
            }
            if (k == (uchar)TK_COLON) {
                int qidx = -1;
                for (int i = osp - 1; i >= 0; i--) {
                    if (ops[i] == (uchar)TK_LPAREN) break;
                    if (ops[i] == (uchar)TK_QUEST) { qidx = i; break; }
                    if (ops[i] == (uchar)TK_COLON) { qidx = i; break; }
                }
                if (qidx < 0) { failed = 1u; break; }
                while (osp - 1 > qidx) {
                    osp--;
                    cg_obj_reduce_slot(ops, uns, opa, opb, vs, &vsp, osp);
                    if (vsp < 1) { failed = 1u; break; }
                }
                if (failed != 0u || vsp < 1) { failed = 1u; break; }
                CgCVal thenv = vs[--vsp];
                opb[qidx] = thenv;
                ops[qidx] = (uchar)TK_COLON;
                pos++; expect = 1u; continue;
            }
            int prec = cg_tok_bin_prec(k);
            if (prec <= 0) { failed = 1u; break; }
            while (osp > 0 && ops[osp - 1u] != (uchar)TK_LPAREN &&
                   ops[osp - 1u] != (uchar)TK_QUEST && ops[osp - 1u] != (uchar)TK_COLON &&
                   (int)prs[osp - 1u] >= prec) {
                osp--;
                cg_obj_reduce_slot(ops, uns, opa, opb, vs, &vsp, osp);
                if (vsp < 1) { failed = 1u; break; }
            }
            if (failed != 0u || osp >= 24) { failed = 1u; break; }
            ops[osp] = k; uns[osp] = 0u; prs[osp] = (uchar)prec;
            opa[osp] = cg_cval_bad(); opb[osp] = cg_cval_bad(); osp++;
            pos++; expect = 1u; continue;
        }
    }
    if (!failed) {
        while (osp > 0) {
            if (ops[osp - 1u] == (uchar)TK_LPAREN) { failed = 1u; break; }
            osp--;
            cg_obj_reduce_slot(ops, uns, opa, opb, vs, &vsp, osp);
            if (vsp < 1) { failed = 1u; break; }
        }
    }
    if (failed != 0u || expect != 0u || vsp != 1 || !vs[0].ok) return;
    *out_v = cg_cval_bits(vs[0]);
    *out_ok = 1u;
}

inline void cg_obj_unwrap_arg(device CgEnv* E, thread uint* io_s, thread uint* io_e) {
    uint s = *io_s, e = *io_e;
    uint guard = 0u;
    while (guard < 16u && s < e) {
        guard++;
        if (E->tok_kind[s] == (uchar)TK_LPAREN && cg_find_match(E, s) == e - 1u) {
            s++; e--; continue;
        }
        if (E->tok_kind[s] == (uchar)TK_LPAREN) {
            uint m = cg_find_match(E, s);
            if (m + 1u < e) {
                uint ep = s + 1u;
                uint ctid = cg_lookup_simple_type_leaf(E, s + 1u, m, &ep);
                if (ctid != 0xFFFFFFFFu && ep == m && cg_kind(E, ctid) == (uint)TY_PTR) {
                    s = m + 1u; continue;
                }
            }
        }
        break;
    }
    *io_s = s; *io_e = e;
}

__attribute__((noinline)) inline uint cg_obj_chain(device CgEnv* E, uint s, uint e,
                         thread uint* out_tid, thread ulong* out_off,
                         thread uint* out_root_tid, thread uint* out_has_member,
                         thread uint* out_base_tid, thread uint* out_base_off,
                         thread uint* out_last_index)
{
    cg_obj_unwrap_arg(E, &s, &e);
    if (s >= e || E->tok_kind[s] != (uchar)TK_IDENT) return 0u;
    uint off0 = E->tok_off[s], len0 = E->tok_len[s];
    uint cur = 0xFFFFFFFFu;
    int lni = cg_find_local_name(E, off0, len0);
    if (lni >= 0) cur = cg_locals(E)[lni].tid;
    else {
        ulong h = decl_hash_src(E->src, off0, len0);
        int si = tu_find_sym(E->syms, E->sym_hash, E->hash_cap, h, E->src, off0, len0);
        if (si >= 0) cur = E->syms[si].type_id;
    }
    if (cur == 0xFFFFFFFFu) return 0u;
    uint root_tid = cur;
    uint base_tid = cur;
    ulong base_off = 0UL;
    ulong total = 0UL;
    uint has_mem = 0u;
    uint last_index = 0u;
    uint pos = s + 1u;
    uint guard = 0u;
    while (pos < e && guard < 32u) {
        guard++;
        uchar k = E->tok_kind[pos];
        if (k == (uchar)TK_DOT || k == (uchar)TK_ARROW) {
            if (k == (uchar)TK_ARROW) {
                TypeRec tr = cg_trec(E, cur);
                if (tr.kind != TY_PTR && tr.kind != TY_ARRAY) return 0u;
                cur = tr.base;
            }
            if (pos + 1u >= e || E->tok_kind[pos + 1u] != (uchar)TK_IDENT) return 0u;
            if (has_mem == 0u) { root_tid = cur; base_tid = cur; base_off = total; }
            uint fo = E->tok_off[pos + 1u], fl = E->tok_len[pos + 1u];
            ulong fh = decl_hash_src(E->src, fo, fl);
            uint foff = 0u;
            FieldRec fr;
            if (cg_find_field(E, cur, fh, fo, fl, &foff, &fr) == 0u) return 0u;
            base_tid = cur; base_off = total;
            total += (ulong)foff;
            cur = fr.type_id;
            has_mem = 1u;
            last_index = 0u;
            pos += 2u;
            continue;
        }
        if (k == (uchar)TK_LBRACK) {
            uint m = cg_find_match(E, pos);
            if (m <= pos || m >= e) return 0u;
            ulong idx = 0UL; uint iok = 0u;
            cg_obj_const_u64_leaf(E, pos + 1u, m, &idx, &iok);
            if (iok == 0u) return 0u;
            TypeRec tr = cg_trec(E, cur);
            if (tr.kind != TY_ARRAY && tr.kind != TY_PTR) return 0u;
            uint elem = tr.base;
            uint esz = cg_tsize(E, elem);
            base_tid = cur; base_off = total;
            total += idx * (ulong)esz;
            cur = elem;
            last_index = 1u;
            pos = m + 1u;
            continue;
        }
        return 0u;
    }
    if (pos != e) return 0u;
    *out_tid = cur; *out_off = total; *out_root_tid = root_tid;
    *out_has_member = has_mem;
    *out_base_tid = base_tid; *out_base_off = base_off;
    *out_last_index = last_index;
    return 1u;
}

__attribute__((noinline)) inline ulong cg_eval_object_size(device CgEnv* E, uint arg0_s, uint arg0_e, ulong mode_t)
{
    uint s = arg0_s, e = arg0_e;
    ulong byte_off = 0UL;
    uint is_addr = 0u;
    uint guard = 0u;
    while (guard < 16u && s < e) {
        guard++;
        cg_obj_unwrap_arg(E, &s, &e);
        if (s >= e) break;
        uchar k = E->tok_kind[s];
        if (k == (uchar)TK_IDENT && s + 1u == e && is_addr == 0u && (mode_t & 1UL) == 0UL) {
            int mli = cg_find_local_name(E, E->tok_off[s], E->tok_len[s]);
            if (mli >= 0 && cg_locals(E)[mli].const_ok == 2u)
                return cg_locals(E)[mli].const_val;
        }
        if (k == (uchar)TK_STR) {
            uint q = s;
            uint total = 0u;
            while (q < e && E->tok_kind[q] == (uchar)TK_STR) {
                uint wn = 0u;
                decl_decode_str_token(E->src, E->tok_off[q], E->tok_len[q],
                                      (device uchar*)0, 0xFFFFFFFFu, &wn);
                total += wn;
                q++;
            }
            if (q == e) return (ulong)total + 1UL;
            break;
        }
        if (k == (uchar)TK_AMP) {
            is_addr = 1u;
            s++;
            continue;
        }
        int dp = 0, db = 0, dc = 0;
        uint plus_pos = e;
        for (uint q = s; q < e; q++) {
            uchar qk = E->tok_kind[q];
            if (qk == (uchar)TK_LPAREN) dp++;
            else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
            else if (qk == (uchar)TK_LBRACK) db++;
            else if (qk == (uchar)TK_RBRACK && db > 0) db--;
            else if (qk == (uchar)TK_LBRACE) dc++;
            else if (qk == (uchar)TK_RBRACE && dc > 0) dc--;
            else if (dp == 0 && db == 0 && dc == 0 && qk == (uchar)TK_PLUS && q > s) {
                plus_pos = q; break;
            }
        }
        if (plus_pos < e) {
            ulong addv = 0UL; uint aok = 0u;
            cg_obj_const_u64_leaf(E, plus_pos + 1u, e, &addv, &aok);
            if (aok != 0u) {
                uint bt = cg_typeof_expr_leaf(E, s, plus_pos);
                uint esz = 1u;
                TypeRec btr = cg_trec(E, bt);
                if (btr.kind == TY_PTR || btr.kind == TY_ARRAY) {
                    esz = cg_tsize(E, btr.base);
                    if (esz == 0u) esz = 1u;
                } else if (btr.kind == TY_I8 || btr.kind == TY_U8) esz = 1u;
                byte_off += addv * (ulong)esz;
                e = plus_pos;
                continue;
            }
        }
        break;
    }
    if (s >= e) return ((mode_t & 2UL) != 0UL) ? 0UL : 0xFFFFFFFFFFFFFFFFUL;

    uint c_tid = 0xFFFFFFFFu, c_root = 0xFFFFFFFFu, c_has_mem = 0u;
    uint c_base_tid = 0xFFFFFFFFu, c_base_off = 0u, c_last_idx = 0u;
    ulong c_off = 0UL;
    uint got_chain = cg_obj_chain(E, s, e, &c_tid, &c_off, &c_root, &c_has_mem,
                                  &c_base_tid, &c_base_off, &c_last_idx);

    if (is_addr != 0u) {
        if (got_chain != 0u) {
            if (c_has_mem != 0u) {
                if ((mode_t & 1UL) != 0UL) {
                    if (c_last_idx != 0u) {
                        uint bsz = (c_base_tid != 0xFFFFFFFFu) ? cg_tsize(E, c_base_tid) : 0u;
                        ulong rel = c_off - (ulong)c_base_off + byte_off;
                        if (bsz == 0u) {
                            bsz = cg_tsize(E, c_tid);
                            rel = byte_off;
                        }
                        if (rel >= (ulong)bsz) return 0UL;
                        return (ulong)bsz - rel;
                    }
                    uint sz = cg_tsize(E, c_tid);
                    if (sz != 0u) return (ulong)sz;
                    return ((mode_t & 2UL) != 0UL) ? 0UL : 0xFFFFFFFFFFFFFFFFUL;
                } else {
                    uint rsz = cg_tsize(E, c_root);
                    if (rsz != 0u) {
                        ulong rel = c_off + byte_off;
                        if (rel >= (ulong)rsz) return 0UL;
                        return (ulong)rsz - rel;
                    }
                }
                return ((mode_t & 2UL) != 0UL) ? 0UL : 0xFFFFFFFFFFFFFFFFUL;
            }
            if (c_off > 0UL && c_base_tid != 0xFFFFFFFFu) {
                uint bsz = cg_tsize(E, c_base_tid);
                if (bsz != 0u) {
                    ulong rel = c_off + byte_off;
                    if (rel >= (ulong)bsz) return 0UL;
                    return (ulong)bsz - rel;
                }
            }
            uint tsz = cg_tsize(E, c_root);
            if (tsz != 0u) {
                ulong rel = c_off + byte_off;
                if (rel >= (ulong)tsz) return 0UL;
                return (ulong)tsz - rel;
            }
        }
        return ((mode_t & 2UL) != 0UL) ? 0UL : 0xFFFFFFFFFFFFFFFFUL;
    }

    uint tid = cg_typeof_expr_leaf(E, s, e);
    TypeRec tr = cg_trec(E, tid);
    if (tr.kind == (uchar)TY_ARRAY) {
        uint asz = cg_tsize(E, tid);
        if (asz > 0u) {
            if ((mode_t & 1UL) != 0UL) {
                if (byte_off >= (ulong)asz) return 0UL;
                return (ulong)asz - byte_off;
            }
            if (got_chain != 0u && c_has_mem != 0u) {
                uint rsz = cg_tsize(E, c_root);
                if (rsz != 0u) {
                    ulong rel = c_off + byte_off;
                    if (rel >= (ulong)rsz) return 0UL;
                    return (ulong)rsz - rel;
                }
            }
            if (byte_off >= (ulong)asz) return 0UL;
            return (ulong)asz - byte_off;
        }
    }
    return ((mode_t & 2UL) != 0UL) ? 0UL : 0xFFFFFFFFFFFFFFFFUL;
}

inline uint cg_types_compatible(device CgEnv* E, uint t1, uint t2) {
    uint a = t1, b = t2;
    for (uint d = 0u; d < 16u; d++) {
        if (a == b) return 1u;
        if (!cg_tid_valid(E, a) || !cg_tid_valid(E, b)) return 0u;
        TypeRec ra = cg_trec(E, a);
        TypeRec rb = cg_trec(E, b);
        if (ra.kind != rb.kind) return 0u;
        if (ra.kind == TY_PTR) { a = ra.base; b = rb.base; continue; }
        if (ra.kind == TY_ARRAY) {
            if (ra.array_len != 0u && rb.array_len != 0u && ra.array_len != rb.array_len) return 0u;
            a = ra.base; b = rb.base; continue;
        }
        if (ra.kind == TY_STRUCT || ra.kind == TY_UNION) {
            return (a == b) ? 1u : 0u;
        }
        if (ra.kind == TY_FUNC) {
            if (ra.members_count != rb.members_count || ra.is_variadic != rb.is_variadic) return 0u;
            a = ra.base; b = rb.base; continue;
        }
        return (ra.size == rb.size && ra.is_unsigned == rb.is_unsigned) ? 1u : 0u;
    }
    return 0u;
}

inline uint cg_specs_leaf(device CgEnv* E, uint pos, uint limit, thread uint* out_pos) {
    uint spec = 0u;
    uint base = 0xFFFFFFFFu;
    uint p = pos;
    uint guard = 0u;
    while (p < limit && guard < 128u) {
        guard++;
        if (cg_is_pragma_ident(E, p) != 0u) { p = cg_skip_pragma_stmt(E, p); continue; }
        uchar k = cgk(E, p);
        if (k == (uchar)TK_CONST || k == (uchar)TK_VOLATILE || k == (uchar)TK_RESTRICT ||
            k == (uchar)TK_EXTENSION || k == (uchar)TK_NORETURN || k == (uchar)TK_REGISTER ||
            k == (uchar)TK_AUTO || k == (uchar)TK_INLINE || k == (uchar)TK_THREAD ||
            k == (uchar)TK_STATIC || k == (uchar)TK_TYPEDEF || k == (uchar)TK_EXTERN) {
            p++; continue;
        }
        if (k == (uchar)TK_ATTRIBUTE || k == (uchar)TK_ALIGNAS) {
            uint al = E->pending_decl_align;
            uint cl = E->pending_decl_cleanup;
            cg_skip_attrs_full(E, &p, &al, &cl);
            E->pending_decl_align = al;
            E->pending_decl_cleanup = cl;
            continue;
        }
        if (k == (uchar)TK_VOID) { spec |= 1u << 0; p++; continue; }
        if (k == (uchar)TK_BOOL) { spec |= 1u << 1; p++; continue; }
        if (k == (uchar)TK_CHAR_KW) { spec |= 1u << 2; p++; continue; }
        if (k == (uchar)TK_SHORT) { spec |= 1u << 3; p++; continue; }
        if (k == (uchar)TK_INT_KW) { spec |= 1u << 4; p++; continue; }
        if (k == (uchar)TK_LONG) {
            if ((spec & (1u << 5)) != 0u) spec |= 1u << 6; else spec |= 1u << 5;
            p++; continue;
        }
        if (k == (uchar)TK_FLOAT_KW) { spec |= 1u << 7; p++; continue; }
        if (k == (uchar)TK_DOUBLE) { spec |= 1u << 8; p++; continue; }
        if (k == (uchar)TK_SIGNED) { spec |= 1u << 9; p++; continue; }
        if (k == (uchar)TK_UNSIGNED) { spec |= 1u << 10; p++; continue; }
        if (k == (uchar)TK_INT128) {
            spec |= 1u << 11;
            if (cg_tok_int128_unsigned(E, p) != 0u) spec |= 1u << 10;
            p++; continue;
        }
        if (k == (uchar)TK_BUILTIN_VA_LIST) { spec |= 1u << 12; p++; continue; }
        if (k == (uchar)TK_FLOAT32) { spec |= 1u << 7; p++; continue; }
        if (k == (uchar)TK_FLOAT64 || k == (uchar)TK_FLOAT64X) { spec |= 1u << 8; p++; continue; }
        if (k == (uchar)TK_FLOAT32X) { spec |= 1u << 7; p++; continue; }
        if (k == (uchar)TK_STRUCT || k == (uchar)TK_UNION || k == (uchar)TK_ENUM) {
            uchar kw = k;
            p++;
            uint tag_off = 0u, tag_len = 0u;
            if (cgk(E, p) == (uchar)TK_IDENT) {
                tag_off = E->tok_off[p]; tag_len = E->tok_len[p];
                ulong h = decl_hash_src(E->src, tag_off, tag_len);
                uint tid = cg_lookup_tag_tid(E, tag_off, tag_len, h);
                if (tid != 0xFFFFFFFFu) base = tid;
                p++;
            }
            if (cgk(E, p) == (uchar)TK_LBRACE) {
                uint nextp = p;
                uint dtid = cg_parse_local_agg_def(E, kw, tag_off, tag_len, p, &nextp);
                if (E->fatal || dtid == 0xFFFFFFFFu) {
                    *out_pos = p;
                    return 0xFFFFFFFFu;
                }
                base = dtid;
                p = nextp;
                continue;
            }
            if (base == 0xFFFFFFFFu && kw == (uchar)TK_ENUM && tag_len > 0u) {
                uint fwd = cg_alloc_ltype(E, (uchar)TY_ENUM);
                if ((fwd & CG_LOCAL_TAG) != 0u) {
                    uint li = fwd & CG_LOCAL_INDEX_MASK;
                    E->ltypes[li].size = 4u; E->ltypes[li].align = 4u;
                    E->ltypes[li].is_unsigned = 0u; E->ltypes[li].is_complete = 0u;
                    E->ltypes[li].ptr_tid = 0xFFFFFFFFu;
                }
                ulong th = decl_hash_src(E->src, tag_off, tag_len);
                cg_add_local(E, tag_off, tag_len, th, fwd, 0, CG_LF_TAG, 0u, 0u);
                base = fwd;
                continue;
            }
            if (base == 0xFFFFFFFFu) {
                cg_set_error(E, CG_ERR_BAD_TYPE, p);
                *out_pos = p;
                return 0xFFFFFFFFu;
            }
            continue;
        }
        if (k == (uchar)TK_TYPEOF) {
            p++;
            if (cgk(E, p) == (uchar)TK_LPAREN) {
                uint m = cg_find_match(E, p);
                uint inner = p + 1u;
                if (cg_looks_like_type_start(E, inner)) {
                    uint ep = inner;
                    uint ty = cg_lookup_simple_type_leaf(E, inner, m, &ep);
                    if (ty != 0xFFFFFFFFu && ep == m) base = ty;
                    else {
                        ep = inner;
                        ty = cg_parse_type_name_leaf(E, inner, m, &ep);
                        if (ty != 0xFFFFFFFFu) base = ty;
                    }
                } else {
                    base = cg_typeof_expr_leaf(E, inner, m);
                }
                p = (m + 1u <= E->body_end) ? m + 1u : p + 1u;
            }
            continue;
        }
        if (k == (uchar)TK_IDENT && base == 0xFFFFFFFFu && spec == 0u) {
            uint noff = E->tok_off[p], nlen = E->tok_len[p];
            ulong h = decl_hash_src(E->src, noff, nlen);
            uint tid = cg_lookup_typedef_tid(E, noff, nlen, h);
            if (tid != 0xFFFFFFFFu) { base = tid; p++; continue; }
            break;
        }
        break;
    }
    if (base == 0xFFFFFFFFu) base = cg_resolve_spec_flags(spec, E->opts_flags);
    *out_pos = p;
    return base;
}

// ============================================================
// Iterative declarator parser (leaf, no calls to itself)
// ============================================================
inline void cg_chunk_push(device CgEnv* E, uchar op, uchar flag,
                          uint a, uint b, uint vstart, uint vend)
{
    if (E->nchunks >= 16u) { cg_set_overflow(E, CG_OVF_SCRATCH); return; }
    CgDeclChunk c;
    c.op = op; c.flag = flag; c.pad = 0u; c.a = a; c.b = b;
    c.vstart = vstart; c.vend = vend;
    E->dchunks[E->nchunks++] = c;
}
inline void cg_param_task_push(device CgEnv* E, uint start, uint end, uint out_idx) {
    if (E->task_tail >= CG_MAX_TASKS) { cg_set_overflow(E, CG_OVF_SCRATCH); return; }
    CgParamTask t;
    t.start = start; t.end = end; t.out_idx = out_idx; t.pad = 0u;
    E->tasks[E->task_tail++] = t;
}
inline void cg_parse_array_suffix(device CgEnv* E, uint bracket_pos, thread uint* out_next) {
    uint m = cg_find_match(E, bracket_pos);
    uint inner = bracket_pos + 1u;
    uint guard = 0u;
    while (inner < m && guard < 8u) {
        uchar k = cgk(E, inner);
        if (k == (uchar)TK_STATIC || k == (uchar)TK_CONST || k == (uchar)TK_VOLATILE ||
            k == (uchar)TK_RESTRICT) { inner++; guard++; continue; }
        break;
    }
    if (inner >= m || cgk(E, inner) == (uchar)TK_RBRACK) {
        cg_chunk_push(E, 1u, 0u, 0u, 0u, 0u, 0u);
        *out_next = (m + 1u <= E->body_end) ? m + 1u : m;
        return;
    }
    if (cgk(E, inner) == (uchar)TK_STAR) {
        cg_chunk_push(E, 1u, 1u, 0u, 0u, inner, inner);
        *out_next = (m + 1u <= E->body_end) ? m + 1u : m;
        return;
    }
    ulong cv = 0UL;
    uint ok = 0u;
    cg_simple_const_range(E, inner, m, &cv, &ok);
    if (ok != 0u && cv <= 0x7FFFFFFFUL) {
        cg_chunk_push(E, 1u, 0u, (uint)cv, 0u, 0u, 0u);
    } else {
        cg_chunk_push(E, 1u, 1u, 0u, 0u, inner, m);
    }
    *out_next = (m + 1u <= E->body_end) ? m + 1u : m;
}
inline void cg_parse_func_suffix(device CgEnv* E, uint lparen_pos, thread uint* out_next) {
    uint m = cg_find_match(E, lparen_pos);
    uint p = lparen_pos + 1u;
    uint is_variadic = 0u;
    uint nparams = 0u;
    uint pstarts[24];
    uint pends[24];
    uint i = p;
    uint guard = 0u;
    while (i < m && guard < 64u) {
        guard++;
        uchar k = cgk(E, i);
        if (k == (uchar)TK_ELLIPSIS) {
            is_variadic = 1u;
            i++;
            if (i < m && cgk(E, i) == (uchar)TK_COMMA) i++;
            continue;
        }
        uint pstart = i;
        uint j = i;
        uint g2 = 0u;
        while (j < m && g2 < 256u) {
            g2++;
            uchar jk = cgk(E, j);
            if (jk == (uchar)TK_LPAREN || jk == (uchar)TK_LBRACK || jk == (uchar)TK_LBRACE) {
                uint mm = cg_find_match(E, j);
                if (mm <= j) break;
                j = mm + 1u;
                continue;
            }
            if (jk == (uchar)TK_COMMA) break;
            j++;
        }
        if (j > pstart) {
            if (nparams < 24u) { pstarts[nparams] = pstart; pends[nparams] = j; }
            nparams++;
        }
        if (j < m && cgk(E, j) == (uchar)TK_COMMA) i = j + 1u;
        else i = j;
        if (i == pstart) break;
    }
    uint count = (nparams > 24u) ? 24u : nparams;
    if (count == 1u) {
        uint a = pstarts[0], b = pends[0];
        uint q = a;
        uint saw_void = 0u, other = 0u;
        while (q < b) {
            uchar qk = cgk(E, q);
            if (qk == (uchar)TK_VOID) { saw_void = 1u; q++; continue; }
            if (qk == (uchar)TK_CONST || qk == (uchar)TK_VOLATILE || qk == (uchar)TK_RESTRICT) { q++; continue; }
            other = 1u; break;
        }
        if (saw_void != 0u && other == 0u) count = 0u;
    }
    uint pbase = cg_alloc_lparam(E, count);
    for (uint r = 0u; r < count; r++)
        cg_param_task_push(E, pstarts[r], pends[r], CG_LOCAL_TAG | (pbase + r));
    uint bval = count | (is_variadic ? 0x80000000u : 0u);
    cg_chunk_push(E, 2u, 0u, pbase, bval, 0u, 0u);
    *out_next = (m + 1u <= E->body_end) ? m + 1u : m;
}
inline uint cg_parse_decl_leaf(device CgEnv* E, uint start, uint limit, uint base_tid,
                               uint allow_name, uint is_param)
{
    E->nchunks = 0u;
    E->dres.tid = base_tid;
    E->dres.end_pos = start;
    E->dres.name_off = 0u;
    E->dres.name_len = 0u;
    E->dres.name_hash = 0UL;
    E->dres.have_name = 0u;
    E->dres.is_vla = 0u;
    E->dres.vla_start = 0u;
    E->dres.vla_end = 0u;
    E->dres.elem_tid = base_tid;
    for (int i = 0; i < 8; i++) {
        E->dlevels[i].ptr_count = 0u;
        E->dlevels[i].state = 0u;
        E->dlevels[i].pad = 0u;
    }
    uint pos = start;
    int level = 0;
    uint guard = 0u;
    while (guard < 512u && !E->fatal) {
        guard++;
        if (level < 0 || level >= 8) { cg_set_error(E, CG_ERR_TOO_DEEP, pos); break; }
        CgDeclLevel* L = &E->dlevels[level];
        if (L->state == 0u) {
            while (pos < limit && (cgk(E, pos) == (uchar)TK_STAR ||
                   cgk(E, pos) == (uchar)TK_ATTRIBUTE || cgk(E, pos) == (uchar)TK_ALIGNAS)) {
                if (cgk(E, pos) == (uchar)TK_ATTRIBUTE || cgk(E, pos) == (uchar)TK_ALIGNAS) {
                    uint al = E->pending_decl_align;
                    uint cl = E->pending_decl_cleanup;
                    cg_skip_attrs_full(E, &pos, &al, &cl);
                    E->pending_decl_align = al;
                    E->pending_decl_cleanup = cl;
                    continue;
                }
                pos++;
                uchar q = 0u;
                while (pos < limit && (cgk(E, pos) == (uchar)TK_CONST ||
                       cgk(E, pos) == (uchar)TK_VOLATILE || cgk(E, pos) == (uchar)TK_RESTRICT ||
                       cgk(E, pos) == (uchar)TK_ATTRIBUTE || cgk(E, pos) == (uchar)TK_ALIGNAS)) {
                    if (cgk(E, pos) == (uchar)TK_ATTRIBUTE || cgk(E, pos) == (uchar)TK_ALIGNAS) {
                        uint al = E->pending_decl_align;
                        uint cl = E->pending_decl_cleanup;
                        cg_skip_attrs_full(E, &pos, &al, &cl);
                        E->pending_decl_align = al;
                        E->pending_decl_cleanup = cl;
                        continue;
                    }
                    if (cgk(E, pos) == (uchar)TK_CONST) q |= 1u;
                    pos++;
                }
                if (L->ptr_count < 8u) {
                    L->ptr_quals[L->ptr_count] = q;
                    L->ptr_count++;
                }
            }
            if (pos < limit && cgk(E, pos) == (uchar)TK_IDENT) {
                if (E->dres.have_name == 0u) {
                    E->dres.name_off = E->tok_off[pos];
                    E->dres.name_len = E->tok_len[pos];
                    E->dres.name_hash = decl_hash_src(E->src, E->dres.name_off, E->dres.name_len);
                    E->dres.have_name = 1u;
                }
                pos++;
                L->state = 1u;
                continue;
            }
            if (pos < limit && cgk(E, pos) == (uchar)TK_LPAREN) {
                uchar nextk = (pos + 1u < limit) ? cgk(E, pos + 1u) : (uchar)TK_EOF;
                bool treat_as_suffix = false;
                if (E->dres.have_name == 0u && level == 0 && L->ptr_count == 0u) {
                    if (nextk == (uchar)TK_RPAREN || nextk == (uchar)TK_ELLIPSIS ||
                        cg_looks_like_type_start(E, pos + 1u) != 0u) {
                        treat_as_suffix = true;
                    }
                }
                if (treat_as_suffix) { L->state = 1u; continue; }
                if (level + 1 >= 8) { cg_set_error(E, CG_ERR_TOO_DEEP, pos); break; }
                L->state = 1u;
                level++;
                E->dlevels[level].ptr_count = 0u;
                E->dlevels[level].state = 0u;
                E->dlevels[level].pad = 0u;
                pos++;
                continue;
            }
            L->state = 1u;
            continue;
        }
        if (pos < limit && cgk(E, pos) == (uchar)TK_LBRACK) {
            uint next = pos;
            cg_parse_array_suffix(E, pos, &next);
            pos = next;
            while (pos < limit && (cgk(E, pos) == (uchar)TK_ATTRIBUTE || cgk(E, pos) == (uchar)TK_ALIGNAS)) {
                uint aal = E->pending_decl_align;
                uint acl = E->pending_decl_cleanup;
                cg_skip_attrs_full(E, &pos, &aal, &acl);
                E->pending_decl_align = aal;
                E->pending_decl_cleanup = acl;
            }
            continue;
        }
        if (pos < limit && cgk(E, pos) == (uchar)TK_LPAREN) {
            uint next = pos;
            cg_parse_func_suffix(E, pos, &next);
            pos = next;
            continue;
        }
        for (int k = (int)L->ptr_count - 1; k >= 0; k--) {
            cg_chunk_push(E, 0u, (uchar)(L->ptr_quals[k] & 1u), 0u, 0u, 0u, 0u);
        }
        L->ptr_count = 0u;
        if (level > 0) {
            if (pos < limit && cgk(E, pos) == (uchar)TK_RPAREN) {
                pos++;
                level--;
                E->dlevels[level].state = 1u;
                continue;
            } else {
                cg_set_error(E, CG_ERR_SYNTAX, pos);
                break;
            }
        }
        break;
    }
    int vla_idx = -1;
    uint vla_count = 0u;
    for (uint ci = 0u; ci < E->nchunks; ci++) {
        if (E->dchunks[ci].op == 1u && (E->dchunks[ci].flag & 1u) != 0u) {
            vla_idx = (int)ci;
            vla_count++;
        }
    }
    uint tid = base_tid;
    if (vla_idx >= 0 && (uint)vla_idx == 0u && vla_count == 1u) {
        for (int ci = (int)E->nchunks - 1; ci >= 1; ci--) {
            CgDeclChunk c = E->dchunks[ci];
            if (c.op == 0u) tid = cg_make_ptr(E, tid);
            else if (c.op == 1u) tid = cg_make_array(E, tid, c.a);
            else if (c.op == 2u) {
                uint pc = c.b & 0x7FFFFFFFu;
                uint var = (c.b >> 31) & 1u;
                tid = cg_make_func(E, tid, c.a, pc, var);
            }
        }
        E->dres.elem_tid = tid;
        E->dres.is_vla = 1u;
        E->dres.vla_start = E->dchunks[0].vstart;
        E->dres.vla_end = E->dchunks[0].vend;
        tid = cg_make_ptr(E, tid);
    } else {
        for (int ci = (int)E->nchunks - 1; ci >= 0; ci--) {
            CgDeclChunk c = E->dchunks[ci];
            if (c.op == 0u) {
                tid = cg_make_ptr(E, tid);
            } else if (c.op == 1u) {
                tid = cg_make_array(E, tid, c.a);
            } else if (c.op == 2u) {
                uint pc = c.b & 0x7FFFFFFFu;
                uint var = (c.b >> 31) & 1u;
                tid = cg_make_func(E, tid, c.a, pc, var);
            }
        }
        if (is_param != 0u) {
            uint kk = cg_kind(E, tid);
            if (kk == TY_ARRAY) tid = cg_make_ptr(E, cg_trec(E, tid).base);
            else if (kk == TY_FUNC) tid = cg_make_ptr(E, tid);
        }
    }
    E->dres.tid = tid;
    E->dres.end_pos = pos;
    return tid;
}
inline void cg_drain_param_tasks(device CgEnv* E) {
    uint guard = 0u;
    while (E->task_head < E->task_tail && guard < 256u && !E->fatal) {
        guard++;
        CgParamTask t = E->tasks[E->task_head++];
        uint pos = t.start;
        uint base = cg_specs_leaf(E, t.start, t.end, &pos);
        if (E->fatal) break;
        if (base == 0xFFFFFFFFu) base = TID_I32;
        uint ptid = base;
        uint pnoff = 0u, pnlen = 0u;
        ulong pnh = 0UL;
        if (pos < t.end && (cgk(E, pos) == (uchar)TK_IDENT || cgk(E, pos) == (uchar)TK_STAR ||
                            cgk(E, pos) == (uchar)TK_LPAREN || cgk(E, pos) == (uchar)TK_LBRACK)) {
            cg_parse_decl_leaf(E, pos, t.end, base, 1u, 1u);
            ptid = E->dres.tid;
            if (E->dres.have_name != 0u) {
                pnoff = E->dres.name_off; pnlen = E->dres.name_len; pnh = E->dres.name_hash;
            }
        }
        if ((t.out_idx & CG_LOCAL_TAG) != 0u) {
            uint li = t.out_idx & CG_LOCAL_INDEX_MASK;
            if (li < E->num_lparams) {
                FuncParamRec pr = E->lparams[li];
                pr.name_off = pnoff; pr.name_len = pnlen; pr.name_hash = pnh;
                pr.type_id = ptid; pr._pad = 0u;
                E->lparams[li] = pr;
            }
        }
    }
    if (E->task_head >= E->task_tail) { E->task_head = 0u; E->task_tail = 0u; }
}
inline uint cg_parse_type_name_leaf(device CgEnv* E, uint pos, uint limit, thread uint* out_end) {
    uint p = pos;
    uint base = cg_specs_leaf(E, p, limit, &p);
    if (E->fatal || base == 0xFFFFFFFFu) { *out_end = p; return 0xFFFFFFFFu; }
    cg_parse_decl_leaf(E, p, limit, base, 0u, 0u);
    CgDeclRes saved = E->dres;
    cg_drain_param_tasks(E);
    *out_end = saved.end_pos;
    return saved.tid;
}

// ============================================================
// Memory copy / zero helpers (byte loops, no recursion)
// ============================================================
inline void cg_emit_copy_bytes(device CgEnv* E, int dst_addr_slot, int src_addr_slot, uint size) {
    if (size == 0u || E->fatal) return;
    uint l_loop = cg_new_label(E);
    uint l_done = cg_new_label(E);
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)dst_addr_slot);
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X10, (uchar)A64_X29, 0, 0, (ulong)(long)src_addr_slot);
    cg_mov_imm64(E, (uchar)A64_X11, (ulong)size);
    cg_label_op(E, l_loop);
    cg_op(E, (uchar)A64_IR_CBZ64, (uchar)A64_X11, 0, 0, l_done, 0);
    cg_op(E, (uchar)A64_IR_LDRB, (uchar)A64_X12, (uchar)A64_X10, 0, 0, 0);
    cg_op(E, (uchar)A64_IR_STRB, (uchar)A64_X12, (uchar)A64_X9, 0, 0, 0);
    cg_add_imm64(E, (uchar)A64_X9, (uchar)A64_X9, 1);
    cg_add_imm64(E, (uchar)A64_X10, (uchar)A64_X10, 1);
    cg_sub_imm64(E, (uchar)A64_X11, (uchar)A64_X11, 1);
    cg_branch(E, l_loop);
    cg_label_op(E, l_done);
}
inline void cg_emit_zero_bytes(device CgEnv* E, int addr_slot, uint size) {
    if (size == 0u || E->fatal) return;
    uint l_loop = cg_new_label(E);
    uint l_done = cg_new_label(E);
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)addr_slot);
    cg_mov_imm64(E, (uchar)A64_X11, (ulong)size);
    cg_label_op(E, l_loop);
    cg_op(E, (uchar)A64_IR_CBZ64, (uchar)A64_X11, 0, 0, l_done, 0);
    cg_op(E, (uchar)A64_IR_STRB, (uchar)A64_XZR, (uchar)A64_X9, 0, 0, 0);
    cg_add_imm64(E, (uchar)A64_X9, (uchar)A64_X9, 1);
    cg_sub_imm64(E, (uchar)A64_X11, (uchar)A64_X11, 1);
    cg_branch(E, l_loop);
    cg_label_op(E, l_done);
}
// Copy object bytes from address in src_ptr_slot to dst_ptr_slot already present.
inline void cg_emit_copy_bytes_to_dst(device CgEnv* E, int dst_addr_slot,
                                      int src_addr_slot, uint size)
{
    cg_emit_copy_bytes(E, dst_addr_slot, src_addr_slot, size);
}

// ============================================================
// Little-endian unaligned byte load/store helpers (1..8 bytes)
// ============================================================
inline void cg_load_le_bytes(device CgEnv* E, uchar rd, uchar addr_reg, uint nb) {
    if (nb >= 8u) {
        cg_op(E, (uchar)A64_IR_LDR64, rd, addr_reg, 0, 0, 0);
        return;
    }
    if (nb == 4u) { cg_op(E, (uchar)A64_IR_LDR32, rd, addr_reg, 0, 0, 0); return; }
    if (nb == 2u) { cg_op(E, (uchar)A64_IR_LDRH, rd, addr_reg, 0, 0, 0); return; }
    if (nb == 1u) { cg_op(E, (uchar)A64_IR_LDRB, rd, addr_reg, 0, 0, 0); return; }
    // Compose from smaller naturally-sized loads.
    if (nb == 3u) {
        cg_op(E, (uchar)A64_IR_LDRH, rd, addr_reg, 0, 0, 0);
        cg_op(E, (uchar)A64_IR_LDRB, (uchar)A64_X13, addr_reg, 0, 0, 2);
        cg_op(E, (uchar)A64_IR_LSL_IMM64, (uchar)A64_X13, (uchar)A64_X13, 0, 0, 16);
        cg_op(E, (uchar)A64_IR_ORR64, rd, rd, (uchar)A64_X13, 0, 0);
        return;
    }
    if (nb == 5u) {
        cg_op(E, (uchar)A64_IR_LDR32, rd, addr_reg, 0, 0, 0);
        cg_op(E, (uchar)A64_IR_LDRB, (uchar)A64_X13, addr_reg, 0, 0, 4);
        cg_op(E, (uchar)A64_IR_LSL_IMM64, (uchar)A64_X13, (uchar)A64_X13, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_ORR64, rd, rd, (uchar)A64_X13, 0, 0);
        return;
    }
    if (nb == 6u) {
        cg_op(E, (uchar)A64_IR_LDR32, rd, addr_reg, 0, 0, 0);
        cg_op(E, (uchar)A64_IR_LDRH, (uchar)A64_X13, addr_reg, 0, 0, 4);
        cg_op(E, (uchar)A64_IR_LSL_IMM64, (uchar)A64_X13, (uchar)A64_X13, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_ORR64, rd, rd, (uchar)A64_X13, 0, 0);
        return;
    }
    // nb == 7
    cg_op(E, (uchar)A64_IR_LDR32, rd, addr_reg, 0, 0, 0);
    cg_op(E, (uchar)A64_IR_LDRH, (uchar)A64_X13, addr_reg, 0, 0, 4);
    cg_op(E, (uchar)A64_IR_LSL_IMM64, (uchar)A64_X13, (uchar)A64_X13, 0, 0, 32);
    cg_op(E, (uchar)A64_IR_ORR64, rd, rd, (uchar)A64_X13, 0, 0);
    cg_op(E, (uchar)A64_IR_LDRB, (uchar)A64_X13, addr_reg, 0, 0, 6);
    cg_op(E, (uchar)A64_IR_LSL_IMM64, (uchar)A64_X13, (uchar)A64_X13, 0, 0, 48);
    cg_op(E, (uchar)A64_IR_ORR64, rd, rd, (uchar)A64_X13, 0, 0);
}
inline void cg_store_le_bytes(device CgEnv* E, uchar rs, uchar addr_reg, uint nb) {
    if (nb >= 8u) { cg_op(E, (uchar)A64_IR_STR64, rs, addr_reg, 0, 0, 0); return; }
    if (nb == 4u) { cg_op(E, (uchar)A64_IR_STR32, rs, addr_reg, 0, 0, 0); return; }
    if (nb == 2u) { cg_op(E, (uchar)A64_IR_STRH, rs, addr_reg, 0, 0, 0); return; }
    if (nb == 1u) { cg_op(E, (uchar)A64_IR_STRB, rs, addr_reg, 0, 0, 0); return; }
    if (nb == 3u) {
        cg_op(E, (uchar)A64_IR_STRH, rs, addr_reg, 0, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X12, rs, 0, 0, 16);
        cg_op(E, (uchar)A64_IR_STRB, (uchar)A64_X12, addr_reg, 0, 0, 2);
        return;
    }
    if (nb == 5u) {
        cg_op(E, (uchar)A64_IR_STR32, rs, addr_reg, 0, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X12, rs, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_STRB, (uchar)A64_X12, addr_reg, 0, 0, 4);
        return;
    }
    if (nb == 6u) {
        cg_op(E, (uchar)A64_IR_STR32, rs, addr_reg, 0, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X12, rs, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_STRH, (uchar)A64_X12, addr_reg, 0, 0, 4);
        return;
    }
    cg_op(E, (uchar)A64_IR_STR32, rs, addr_reg, 0, 0, 0);
    cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X12, rs, 0, 0, 32);
    cg_op(E, (uchar)A64_IR_STRH, (uchar)A64_X12, addr_reg, 0, 0, 4);
    cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X12, rs, 0, 0, 48);
    cg_op(E, (uchar)A64_IR_STRB, (uchar)A64_X12, addr_reg, 0, 0, 6);
}

// ============================================================
// Bitfield read / write
// ============================================================
inline CgVal cg_bitfield_read(device CgEnv* E, CgVal lv) {
    uint bf_off = (uint)lv.bf_off;
    uint width = (uint)lv.bf_width;
    if (width == 0u) width = 32u;
    uint nb = (bf_off + width + 7u) / 8u;
    if (nb < 1u) nb = 1u;
    if (nb > 8u) nb = 8u;
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)lv.slot);
    cg_load_le_bytes(E, (uchar)A64_X0, (uchar)A64_X9, nb);
    if (bf_off != 0u) {
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X0, (uchar)A64_X0, 0, 0, bf_off);
    }
    if (width < 64u) {
        ulong mask = (1UL << width) - 1UL;
        cg_mov_imm64(E, (uchar)A64_X1, mask);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
    }
    uint is_uns = (lv.flags & CG_VF_BF_UNSIGNED) ? 1u : 0u;
    if (is_uns == 0u && width < 64u) {
        cg_op(E, (uchar)A64_IR_LSL_IMM64, (uchar)A64_X0, (uchar)A64_X0, 0, 0, 64u - width);
        cg_op(E, (uchar)A64_IR_ASR_IMM64, (uchar)A64_X0, (uchar)A64_X0, 0, 0, 64u - width);
    }
    CgVal res = cg_new_scalar_val(E, lv.tid);
    cg_store_x(E, (uchar)A64_X0, res.slot, lv.tid);
    return res;
}
inline void cg_bitfield_write(device CgEnv* E, CgVal lv, CgVal rv) {
    uint bf_off = (uint)lv.bf_off;
    uint width = (uint)lv.bf_width;
    if (width == 0u) width = 32u;
    uint nb = (bf_off + width + 7u) / 8u;
    if (nb < 1u) nb = 1u;
    if (nb > 8u) nb = 8u;
    CgVal cv = cg_convert(E, rv, lv.tid);
    cg_load_x(E, (uchar)A64_X0, cv.slot, lv.tid);
    ulong mask = (width >= 64u) ? 0xFFFFFFFFFFFFFFFFUL : ((1UL << width) - 1UL);
    cg_mov_imm64(E, (uchar)A64_X1, mask);
    cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
    if (bf_off != 0u) {
        cg_op(E, (uchar)A64_IR_LSL_IMM64, (uchar)A64_X0, (uchar)A64_X0, 0, 0, bf_off);
    }
    // mask_shifted in x1
    cg_mov_imm64(E, (uchar)A64_X1, mask);
    if (bf_off != 0u) {
        cg_op(E, (uchar)A64_IR_LSL_IMM64, (uchar)A64_X1, (uchar)A64_X1, 0, 0, bf_off);
    }
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)lv.slot);
    cg_load_le_bytes(E, (uchar)A64_X2, (uchar)A64_X9, nb);
    cg_op(E, (uchar)A64_IR_MVN64, (uchar)A64_X3, (uchar)A64_X1, 0, 0, 0);
    cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X2, (uchar)A64_X2, (uchar)A64_X3, 0, 0);
    cg_op(E, (uchar)A64_IR_ORR64, (uchar)A64_X2, (uchar)A64_X2, (uchar)A64_X0, 0, 0);
    cg_store_le_bytes(E, (uchar)A64_X2, (uchar)A64_X9, nb);
}

// ============================================================
// Value conversion / lvalue handling
// ============================================================
inline CgVal cg_to_rvalue(device CgEnv* E, CgVal v) {
    if (E->fatal) return cg_make_void_val();
    if (v.kind == CG_VK_SCALAR || v.kind == CG_VK_AGG) return v;
    TypeRec t = cg_trec(E, v.tid);
    if ((v.flags & CG_VF_BF_UNSIGNED) || v.bf_width != 0u) {
        return cg_bitfield_read(E, v);
    }
    if (t.kind == TY_ARRAY) {
        uint pt = cg_make_ptr(E, t.base);
        CgVal r = cg_new_scalar_val(E, pt);
        cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)v.slot);
        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)r.slot);
        return r;
    }
    if (t.kind == TY_FUNC) {
        uint pt = cg_make_ptr(E, v.tid);
        CgVal r = cg_new_scalar_val(E, pt);
        cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)v.slot);
        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)r.slot);
        r.flags = v.flags & CG_VF_HAS_SYM;
        r.sym_aux = v.sym_aux;
        return r;
    }
    if (t.kind == TY_STRUCT || t.kind == TY_UNION || (t.kind == TY_VA_LIST && t.size > 8u)) {
        v.kind = CG_VK_AGG;
        return v;
    }
    // scalar lvalue read
    CgVal r = cg_new_scalar_val(E, v.tid);
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)v.slot);
    if (cg_is_float_tid(E, v.tid) != 0u) {
        cg_load_fp_base(E, (uchar)A64_V0, (uchar)A64_X9, 0, v.tid);
        cg_store_fp(E, (uchar)A64_V0, r.slot, v.tid);
    } else if (cg_is_i128_tid(E, v.tid) != 0u) {
        cg_load128_base(E, (uchar)A64_X0, (uchar)A64_X1, (uchar)A64_X9, 0);
        cg_store128_slot(E, (uchar)A64_X0, (uchar)A64_X1, r.slot);
    } else {
        cg_load_x_base(E, (uchar)A64_X0, (uchar)A64_X9, 0, v.tid);
        cg_store_x(E, (uchar)A64_X0, r.slot, v.tid);
    }
    return r;
}

inline CgVal cg_cast_scalar(device CgEnv* E, CgVal rv, uint dst_tid) {
    if (E->fatal) return cg_make_void_val();
    if (dst_tid == rv.tid) return rv;
    uint sk = cg_kind(E, rv.tid);
    if (sk == TY_VOID) return cg_make_void_val();
    if (dst_tid == TID_VOID) return cg_make_void_val();
    uint dk = cg_kind(E, dst_tid);
    if (dk == TY_STRUCT || dk == TY_UNION || dk == TY_ARRAY || dk == TY_FUNC || cg_is_valist_agg(E, dst_tid) != 0u) {
        return rv; // aggregate conversion handled by caller
    }
    uint sf = cg_is_float_tid(E, rv.tid);
    uint df = cg_is_float_tid(E, dst_tid);
    uint s_i128 = cg_is_i128_tid(E, rv.tid);
    uint d_i128 = cg_is_i128_tid(E, dst_tid);
    CgVal res = cg_new_scalar_val(E, dst_tid);
    uint ssize = cg_trec(E, rv.tid).size;
    uint dsize = cg_tsize(E, dst_tid);
    uint d_is_bool = (dk == TY_BOOL) ? 1u : 0u;
    if (s_i128 != 0u || d_i128 != 0u) {
        if (s_i128 != 0u && d_i128 != 0u) {
            cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, rv.slot);
            cg_store128_slot(E, (uchar)A64_X0, (uchar)A64_X1, res.slot);
            return res;
        }
        if (s_i128 != 0u) {
            if (d_is_bool != 0u) {
                cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, rv.slot);
                cg_op(E, (uchar)A64_IR_ORR64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
                cg_cmp_imm64(E, (uchar)A64_X0, 0);
                cg_cset(E, (uchar)A64_X0, (uchar)A64_CC_NE);
                cg_store_x(E, (uchar)A64_X0, res.slot, TID_BOOL);
                return res;
            }
            if (df != 0u) {
                cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, rv.slot);
                uint s_uns = cg_is_unsigned_tid(E, rv.tid);
                if (dsize <= 4u) {
                    cg_op(E, (uchar)(s_uns ? A64_IR_UCVTF32 : A64_IR_SCVTF32),
                          (uchar)A64_V0, (uchar)A64_X0, 0, 0, 0);
                } else {
                    cg_op(E, (uchar)(s_uns ? A64_IR_UCVTF64 : A64_IR_SCVTF64),
                          (uchar)A64_V0, (uchar)A64_X0, 0, 0, 0);
                }
                cg_store_fp(E, (uchar)A64_V0, res.slot, dst_tid);
                return res;
            }
            cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, rv.slot);
            cg_store_x(E, (uchar)A64_X0, res.slot, dst_tid);
            return res;
        }
        // d_i128 != 0
        if (sf != 0u) {
            cg_load_fp(E, (uchar)A64_V0, rv.slot, rv.tid);
            uint d_uns = cg_is_unsigned_tid(E, dst_tid);
            if (ssize <= 4u) {
                cg_op(E, (uchar)(d_uns ? A64_IR_FCVTZU_S2X : A64_IR_FCVTZS_S2X),
                      (uchar)A64_X0, (uchar)A64_V0, 0, 0, 0);
            } else {
                cg_op(E, (uchar)(d_uns ? A64_IR_FCVTZU64 : A64_IR_FCVTZS64),
                      (uchar)A64_X0, (uchar)A64_V0, 0, 0, 0);
            }
            if (d_uns != 0u) cg_mov_imm64(E, (uchar)A64_X1, 0UL);
            else cg_op(E, (uchar)A64_IR_ASR_IMM64, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 63);
            cg_store128_slot(E, (uchar)A64_X0, (uchar)A64_X1, res.slot);
            return res;
        }
        cg_load_x(E, (uchar)A64_X0, rv.slot, rv.tid);
        uint s_uns_i = cg_is_unsigned_tid(E, rv.tid);
        if (rv.tid == TID_U64 || rv.tid == TID_PTR) s_uns_i = 1u;
        if (s_uns_i != 0u) cg_mov_imm64(E, (uchar)A64_X1, 0UL);
        else cg_op(E, (uchar)A64_IR_ASR_IMM64, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 63);
        cg_store128_slot(E, (uchar)A64_X0, (uchar)A64_X1, res.slot);
        return res;
    }
    if (sf != 0u && df != 0u) {
        cg_load_fp(E, (uchar)A64_V0, rv.slot, rv.tid);
        if (ssize <= 4u && dsize > 4u) {
            cg_op(E, (uchar)A64_IR_FCVT_S2D, (uchar)A64_V0, (uchar)A64_V0, 0, 0, 0);
        } else if (ssize > 4u && dsize <= 4u) {
            cg_op(E, (uchar)A64_IR_FCVT_D2S, (uchar)A64_V0, (uchar)A64_V0, 0, 0, 0);
        }
        cg_store_fp(E, (uchar)A64_V0, res.slot, dst_tid);
        return res;
    }
    if (sf == 0u && df != 0u) {
        cg_load_x(E, (uchar)A64_X0, rv.slot, rv.tid);
        uint s_uns = cg_is_unsigned_tid(E, rv.tid);
        if (dsize <= 4u) {
            if (ssize <= 4u) {
                cg_op(E, (uchar)(s_uns ? A64_IR_UCVTF32 : A64_IR_SCVTF32),
                      (uchar)A64_V0, (uchar)A64_X0, 0, 0, 0);
            } else {
                cg_op(E, (uchar)(s_uns ? A64_IR_UCVTF_X2S : A64_IR_SCVTF_X2S),
                      (uchar)A64_V0, (uchar)A64_X0, 0, 0, 0);
            }
        } else {
            if (ssize <= 4u) {
                cg_op(E, (uchar)(s_uns ? A64_IR_UCVTF_W2D : A64_IR_SCVTF_W2D),
                      (uchar)A64_V0, (uchar)A64_X0, 0, 0, 0);
            } else {
                cg_op(E, (uchar)(s_uns ? A64_IR_UCVTF64 : A64_IR_SCVTF64),
                      (uchar)A64_V0, (uchar)A64_X0, 0, 0, 0);
            }
        }
        cg_store_fp(E, (uchar)A64_V0, res.slot, dst_tid);
        return res;
    }
    if (sf != 0u && df == 0u) {
        cg_load_fp(E, (uchar)A64_V0, rv.slot, rv.tid);
        uint d_uns = cg_is_unsigned_tid(E, dst_tid);
        if (d_is_bool != 0u) {
            if (ssize <= 4u) {
                cg_mov_imm32(E, (uchar)A64_X1, 0u);
                cg_op(E, (uchar)A64_IR_FMOV_G2F32, (uchar)A64_V1, (uchar)A64_X1, 0, 0, 0);
                cg_op(E, (uchar)A64_IR_FCMP32, 0, (uchar)A64_V0, (uchar)A64_V1, 0, 0);
            } else {
                cg_mov_imm64(E, (uchar)A64_X1, 0UL);
                cg_op(E, (uchar)A64_IR_FMOV_G2F64, (uchar)A64_V1, (uchar)A64_X1, 0, 0, 0);
                cg_op(E, (uchar)A64_IR_FCMP64, 0, (uchar)A64_V0, (uchar)A64_V1, 0, 0);
            }
            cg_cset(E, (uchar)A64_X0, (uchar)A64_CC_NE);
            cg_store_x(E, (uchar)A64_X0, res.slot, dst_tid);
            return res;
        }
        if (ssize <= 4u) {
            if (dsize <= 4u) {
                cg_op(E, (uchar)(d_uns ? A64_IR_FCVTZU32 : A64_IR_FCVTZS32),
                      (uchar)A64_X0, (uchar)A64_V0, 0, 0, 0);
            } else {
                cg_op(E, (uchar)(d_uns ? A64_IR_FCVTZU_S2X : A64_IR_FCVTZS_S2X),
                      (uchar)A64_X0, (uchar)A64_V0, 0, 0, 0);
            }
        } else {
            if (dsize <= 4u) {
                cg_op(E, (uchar)(d_uns ? A64_IR_FCVTZU_D2W : A64_IR_FCVTZS_D2W),
                      (uchar)A64_X0, (uchar)A64_V0, 0, 0, 0);
            } else {
                cg_op(E, (uchar)(d_uns ? A64_IR_FCVTZU64 : A64_IR_FCVTZS64),
                      (uchar)A64_X0, (uchar)A64_V0, 0, 0, 0);
            }
        }
        cg_store_x(E, (uchar)A64_X0, res.slot, dst_tid);
        return res;
    }
    // int / pointer / enum <-> int / pointer / bool
    cg_load_x(E, (uchar)A64_X0, rv.slot, rv.tid);
    if (d_is_bool != 0u) {
        cg_cmp_imm64(E, (uchar)A64_X0, 0);
        cg_cset(E, (uchar)A64_X0, (uchar)A64_CC_NE);
        cg_store_x(E, (uchar)A64_X0, res.slot, dst_tid);
        return res;
    }
    cg_store_x(E, (uchar)A64_X0, res.slot, dst_tid);
    return res;
}

inline CgVal cg_convert(device CgEnv* E, CgVal v, uint dst_tid) {
    if (E->fatal) return cg_make_void_val();
    if (dst_tid == TID_VOID) {
        // still evaluate side effects already emitted; just materialize if needed
        if (v.kind == CG_VK_LVALUE || v.kind == CG_VK_AGG) {
            // reading an lvalue for void context is fine, no code needed
        }
        return cg_make_void_val();
    }
    CgVal rv = cg_to_rvalue(E, v);
    if (rv.tid == dst_tid) return rv;
    uint dk = cg_kind(E, dst_tid);
    if (dk == TY_STRUCT || dk == TY_UNION || cg_is_valist_agg(E, dst_tid) != 0u) return rv;
    if (dk == TY_ARRAY || dk == TY_FUNC) return rv;
    return cg_cast_scalar(E, rv, dst_tid);
}

inline CgVal cg_bool_truth(device CgEnv* E, CgVal v) {
    CgVal rv = cg_to_rvalue(E, v);
    CgVal res = cg_new_scalar_val(E, TID_I32);
    if (cg_is_float_tid(E, rv.tid) != 0u) {
        uint sz = cg_trec(E, rv.tid).size;
        cg_load_fp(E, (uchar)A64_V0, rv.slot, rv.tid);
        if (sz <= 4u) {
            cg_mov_imm32(E, (uchar)A64_X1, 0u);
            cg_op(E, (uchar)A64_IR_FMOV_G2F32, (uchar)A64_V1, (uchar)A64_X1, 0, 0, 0);
            cg_op(E, (uchar)A64_IR_FCMP32, 0, (uchar)A64_V0, (uchar)A64_V1, 0, 0);
        } else {
            cg_mov_imm64(E, (uchar)A64_X1, 0UL);
            cg_op(E, (uchar)A64_IR_FMOV_G2F64, (uchar)A64_V1, (uchar)A64_X1, 0, 0, 0);
            cg_op(E, (uchar)A64_IR_FCMP64, 0, (uchar)A64_V0, (uchar)A64_V1, 0, 0);
        }
        cg_cset(E, (uchar)A64_X0, (uchar)A64_CC_NE);
        cg_store_x(E, (uchar)A64_X0, res.slot, TID_I32);
        return res;
    }
    if (cg_is_agg_tid(E, rv.tid) != 0u) {
        cg_mov_imm32(E, (uchar)A64_X0, 1u);
        cg_store_x(E, (uchar)A64_X0, res.slot, TID_I32);
        return res;
    }
    if (cg_is_i128_tid(E, rv.tid) != 0u) {
        cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, rv.slot);
        cg_op(E, (uchar)A64_IR_ORR64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_cmp_imm64(E, (uchar)A64_X0, 0);
        cg_cset(E, (uchar)A64_X0, (uchar)A64_CC_NE);
        cg_store_x(E, (uchar)A64_X0, res.slot, TID_I32);
        return res;
    }
    cg_load_x(E, (uchar)A64_X0, rv.slot, rv.tid);
    cg_cmp_imm64(E, (uchar)A64_X0, 0);
    cg_cset(E, (uchar)A64_X0, (uchar)A64_CC_NE);
    cg_store_x(E, (uchar)A64_X0, res.slot, TID_I32);
    return res;
}

inline void cg_branch_if_false(device CgEnv* E, CgVal v, uint label_id) {
    CgVal t = cg_bool_truth(E, v);
    cg_load_x(E, (uchar)A64_X0, t.slot, TID_I32);
    cg_cbz32(E, (uchar)A64_X0, label_id);
}
inline void cg_branch_if_true(device CgEnv* E, CgVal v, uint label_id) {
    CgVal t = cg_bool_truth(E, v);
    cg_load_x(E, (uchar)A64_X0, t.slot, TID_I32);
    cg_cbnz32(E, (uchar)A64_X0, label_id);
}

inline CgVal cg_store_lvalue(device CgEnv* E, CgVal lhs, CgVal rhs) {
    if (E->fatal) return cg_make_void_val();
    if (lhs.kind != CG_VK_LVALUE) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return cg_make_void_val(); }
    if (lhs.bf_width != 0u || (lhs.flags & CG_VF_BF_UNSIGNED) != 0u) {
        // Re-check: bitfield only when width != 0
        if (lhs.bf_width != 0u) {
            cg_bitfield_write(E, lhs, rhs);
            CgVal back = lhs;
            back.bf_width = 0u;
            // read back exact truncated bitfield value
            CgVal bf = lhs;
            CgVal rv = cg_bitfield_read(E, bf);
            return rv;
        }
    }
    uint lk = cg_kind(E, lhs.tid);
    if (lk == TY_STRUCT || lk == TY_UNION || lk == TY_ARRAY || cg_is_valist_agg(E, lhs.tid) != 0u) {
        CgVal rv = cg_to_rvalue(E, rhs);
        // rhs is aggregate address slot; lhs.slot is address slot
        uint sz = cg_tsize(E, lhs.tid);
        cg_emit_copy_bytes(E, lhs.slot, rv.slot, sz);
        CgVal res = lhs;
        res.kind = CG_VK_AGG;
        return res;
    }
    CgVal cv = cg_convert(E, rhs, lhs.tid);
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)lhs.slot);
    if (cg_is_float_tid(E, lhs.tid) != 0u) {
        cg_load_fp(E, (uchar)A64_V0, cv.slot, lhs.tid);
        cg_store_fp_base(E, (uchar)A64_V0, (uchar)A64_X9, 0, lhs.tid);
    } else if (cg_is_i128_tid(E, lhs.tid) != 0u) {
        cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, cv.slot);
        cg_store128_base(E, (uchar)A64_X0, (uchar)A64_X1, (uchar)A64_X9, 0);
    } else {
        cg_load_x(E, (uchar)A64_X0, cv.slot, lhs.tid);
        cg_store_x_base(E, (uchar)A64_X0, (uchar)A64_X9, 0, lhs.tid);
    }
    return cv;
}

// ============================================================
// Binary operators
// ============================================================
inline uint cg_ptr_elem_size(device CgEnv* E, uint ptr_tid) {
    TypeRec t = cg_trec(E, ptr_tid);
    if (t.kind != TY_PTR) return 1u;
    uint es = cg_tsize(E, t.base);
    if (es == 0u) es = 1u;
    return es;
}
inline uint cg_is_cmp_tok(uchar tok) {
    return (tok == (uchar)TK_EQ || tok == (uchar)TK_NE || tok == (uchar)TK_LT ||
            tok == (uchar)TK_LE || tok == (uchar)TK_GT || tok == (uchar)TK_GE) ? 1u : 0u;
}
inline uchar cg_int_cmp_cc(uchar tok, uint is_uns) {
    switch (tok) {
        case TK_EQ: return (uchar)A64_CC_EQ;
        case TK_NE: return (uchar)A64_CC_NE;
        case TK_LT: return is_uns ? (uchar)A64_CC_CC : (uchar)A64_CC_LT;
        case TK_LE: return is_uns ? (uchar)A64_CC_LS : (uchar)A64_CC_LE;
        case TK_GT: return is_uns ? (uchar)A64_CC_HI : (uchar)A64_CC_GT;
        case TK_GE: return is_uns ? (uchar)A64_CC_CS : (uchar)A64_CC_GE;
        default: return (uchar)A64_CC_EQ;
    }
}
inline uchar cg_fp_cmp_cc(uchar tok) {
    switch (tok) {
        case TK_EQ: return (uchar)A64_CC_EQ;
        case TK_NE: return (uchar)A64_CC_NE;
        case TK_LT: return (uchar)A64_CC_MI;
        case TK_LE: return (uchar)A64_CC_LS;
        case TK_GT: return (uchar)A64_CC_GT;
        case TK_GE: return (uchar)A64_CC_GE;
        default: return (uchar)A64_CC_EQ;
    }
}

inline CgVal cg_emit_ptr_add(device CgEnv* E, CgVal ptrv, CgVal intv, uint is_sub) {
    // ptrv: scalar rvalue pointer slot; intv: integer/array value
    uint ptid = ptrv.tid;
    uint es = cg_ptr_elem_size(E, ptid);
    CgVal iv = cg_convert(E, intv, TID_I64);
    cg_load_x(E, (uchar)A64_X0, ptrv.slot, ptid);
    cg_load_x(E, (uchar)A64_X1, iv.slot, TID_I64);
    if (es != 1u) {
        cg_mov_imm64(E, (uchar)A64_X2, (ulong)es);
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X2, 0, 0);
    }
    if (is_sub) cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
    else cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
    CgVal res = cg_new_scalar_val(E, ptid);
    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)res.slot);
    return res;
}
inline CgVal cg_emit_ptr_diff(device CgEnv* E, CgVal l, CgVal r) {
    uint ptid = l.tid;
    uint es = cg_ptr_elem_size(E, ptid);
    cg_load_x(E, (uchar)A64_X0, l.slot, ptid);
    cg_load_x(E, (uchar)A64_X1, r.slot, r.tid);
    cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
    if (es != 1u) {
        cg_mov_imm64(E, (uchar)A64_X1, (ulong)es);
        cg_op(E, (uchar)A64_IR_SDIV64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
    }
    CgVal res = cg_new_scalar_val(E, TID_I64);
    cg_store_x(E, (uchar)A64_X0, res.slot, TID_I64);
    return res;
}

__attribute__((noinline)) inline CgVal cg_emit_i128_shift(device CgEnv* E, uint tid,
                                                          uchar tok, CgVal a, CgVal sh)
{
    CgVal res = cg_new_scalar_val(E, tid);
    cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, a.slot);
    cg_load_x(E, (uchar)A64_X2, sh.slot, TID_U64);
    uint uns = cg_is_unsigned_tid(E, tid);
    uint l_zero = cg_new_label(E);
    uint l_ge = cg_new_label(E);
    uint l_done = cg_new_label(E);
    cg_cmp_imm64(E, (uchar)A64_X2, 0);
    cg_bcond(E, (uchar)A64_CC_EQ, l_zero);
    cg_cmp_imm64(E, (uchar)A64_X2, 64);
    cg_bcond(E, (uchar)A64_CC_CS, l_ge);
    // 0 < s < 64
    cg_mov_imm64(E, (uchar)A64_X4, 64UL);
    cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X3, (uchar)A64_X4, (uchar)A64_X2, 0, 0);
    if (tok == (uchar)TK_SHL) {
        cg_op(E, (uchar)A64_IR_LSR64, (uchar)A64_X4, (uchar)A64_X0, (uchar)A64_X3, 0, 0);
        cg_op(E, (uchar)A64_IR_LSL64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X2, 0, 0);
        cg_op(E, (uchar)A64_IR_ORR64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X4, 0, 0);
        cg_op(E, (uchar)A64_IR_LSL64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
    } else {
        cg_op(E, (uchar)A64_IR_LSR64, (uchar)A64_X4, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
        cg_op(E, (uchar)A64_IR_LSL64, (uchar)A64_X5, (uchar)A64_X1, (uchar)A64_X3, 0, 0);
        cg_op(E, (uchar)A64_IR_ORR64, (uchar)A64_X4, (uchar)A64_X4, (uchar)A64_X5, 0, 0);
        if (uns != 0u) cg_op(E, (uchar)A64_IR_LSR64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X2, 0, 0);
        else cg_op(E, (uchar)A64_IR_ASR64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X2, 0, 0);
        cg_op(E, (uchar)A64_IR_MOV_RR64, (uchar)A64_X0, (uchar)A64_X4, 0, 0, 0);
    }
    cg_branch(E, l_done);
    cg_label_op(E, l_ge);
    // s >= 64
    cg_mov_imm64(E, (uchar)A64_X4, 64UL);
    cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X2, (uchar)A64_X2, (uchar)A64_X4, 0, 0);
    if (tok == (uchar)TK_SHL) {
        cg_op(E, (uchar)A64_IR_LSL64, (uchar)A64_X1, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
        cg_mov_imm64(E, (uchar)A64_X0, 0UL);
    } else {
        if (uns != 0u) cg_op(E, (uchar)A64_IR_LSR64, (uchar)A64_X0, (uchar)A64_X1, (uchar)A64_X2, 0, 0);
        else cg_op(E, (uchar)A64_IR_ASR64, (uchar)A64_X0, (uchar)A64_X1, (uchar)A64_X2, 0, 0);
        if (uns != 0u) cg_mov_imm64(E, (uchar)A64_X1, 0UL);
        else cg_op(E, (uchar)A64_IR_ASR_IMM64, (uchar)A64_X1, (uchar)A64_X1, 0, 0, 63);
    }
    cg_label_op(E, l_zero);
    cg_label_op(E, l_done);
    cg_store128_slot(E, (uchar)A64_X0, (uchar)A64_X1, res.slot);
    return res;
}

__attribute__((noinline)) inline CgVal cg_emit_i128_binary(device CgEnv* E, uchar tok,
                                                           uint ct, CgVal lv, CgVal rv)
{
    uint uns = cg_is_unsigned_tid(E, ct);
    if (cg_is_cmp_tok(tok) != 0u) {
        cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, lv.slot);
        cg_load128_slot(E, (uchar)A64_X2, (uchar)A64_X3, rv.slot);
        CgVal res = cg_new_scalar_val(E, TID_I32);
        if (tok == (uchar)TK_EQ || tok == (uchar)TK_NE) {
            cg_op(E, (uchar)A64_IR_EOR64, (uchar)A64_X4, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
            cg_op(E, (uchar)A64_IR_EOR64, (uchar)A64_X5, (uchar)A64_X1, (uchar)A64_X3, 0, 0);
            cg_op(E, (uchar)A64_IR_ORR64, (uchar)A64_X4, (uchar)A64_X4, (uchar)A64_X5, 0, 0);
            cg_cmp_imm64(E, (uchar)A64_X4, 0);
            cg_cset(E, (uchar)A64_X4, (tok == (uchar)TK_EQ) ? (uchar)A64_CC_EQ : (uchar)A64_CC_NE);
            cg_store_x(E, (uchar)A64_X4, res.slot, TID_I32);
            return res;
        }
        uchar hi_cc;
        if (tok == (uchar)TK_LT || tok == (uchar)TK_LE) hi_cc = (uns != 0u) ? (uchar)A64_CC_CC : (uchar)A64_CC_LT;
        else hi_cc = (uns != 0u) ? (uchar)A64_CC_HI : (uchar)A64_CC_GT;
        uchar lo_cc = (tok == (uchar)TK_LT) ? (uchar)A64_CC_CC :
                      (tok == (uchar)TK_LE) ? (uchar)A64_CC_LS :
                      (tok == (uchar)TK_GT) ? (uchar)A64_CC_HI : (uchar)A64_CC_CS;
        cg_cmp64(E, (uchar)A64_X1, (uchar)A64_X3);
        cg_cset(E, (uchar)A64_X4, hi_cc);
        cg_cset(E, (uchar)A64_X5, (uchar)A64_CC_EQ);
        cg_cmp64(E, (uchar)A64_X0, (uchar)A64_X2);
        cg_cset(E, (uchar)A64_X6, lo_cc);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X5, (uchar)A64_X5, (uchar)A64_X6, 0, 0);
        cg_op(E, (uchar)A64_IR_ORR64, (uchar)A64_X4, (uchar)A64_X4, (uchar)A64_X5, 0, 0);
        cg_store_x(E, (uchar)A64_X4, res.slot, TID_I32);
        return res;
    }
    CgVal res = cg_new_scalar_val(E, ct);
    if (tok == (uchar)TK_AMP || tok == (uchar)TK_PIPE || tok == (uchar)TK_CARET) {
        cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, lv.slot);
        cg_load128_slot(E, (uchar)A64_X2, (uchar)A64_X3, rv.slot);
        uchar op = (tok == (uchar)TK_AMP) ? (uchar)A64_IR_AND64 :
                   (tok == (uchar)TK_PIPE) ? (uchar)A64_IR_ORR64 : (uchar)A64_IR_EOR64;
        cg_op(E, op, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
        cg_op(E, op, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X3, 0, 0);
        cg_store128_slot(E, (uchar)A64_X0, (uchar)A64_X1, res.slot);
        return res;
    }
    if (tok == (uchar)TK_PLUS) {
        cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, lv.slot);
        cg_load128_slot(E, (uchar)A64_X2, (uchar)A64_X3, rv.slot);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X4, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
        cg_cmp64(E, (uchar)A64_X4, (uchar)A64_X0);
        cg_cset(E, (uchar)A64_X5, (uchar)A64_CC_CC);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X3, 0, 0);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X5, 0, 0);
        cg_store128_slot(E, (uchar)A64_X4, (uchar)A64_X1, res.slot);
        return res;
    }
    if (tok == (uchar)TK_MINUS) {
        cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, lv.slot);
        cg_load128_slot(E, (uchar)A64_X2, (uchar)A64_X3, rv.slot);
        cg_cmp64(E, (uchar)A64_X0, (uchar)A64_X2);
        cg_cset(E, (uchar)A64_X5, (uchar)A64_CC_CC);
        cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X4, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
        cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X3, 0, 0);
        cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X5, 0, 0);
        cg_store128_slot(E, (uchar)A64_X4, (uchar)A64_X1, res.slot);
        return res;
    }
    if (tok == (uchar)TK_STAR) {
        cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, lv.slot);
        cg_load128_slot(E, (uchar)A64_X2, (uchar)A64_X3, rv.slot);
        // r_lo = a_lo * b_lo
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X4, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
        // umulh(a_lo, b_lo) via 32x32 partial products
        cg_mov_imm64(E, (uchar)A64_X8, 0xFFFFFFFFUL);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X6, (uchar)A64_X0, (uchar)A64_X8, 0, 0);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X7, (uchar)A64_X2, (uchar)A64_X8, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X9, (uchar)A64_X0, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X10, (uchar)A64_X2, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X11, (uchar)A64_X6, (uchar)A64_X7, 0, 0);   // p00
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X12, (uchar)A64_X6, (uchar)A64_X10, 0, 0);  // p01
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X13, (uchar)A64_X9, (uchar)A64_X7, 0, 0);   // p10
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X5, (uchar)A64_X9, (uchar)A64_X10, 0, 0);   // p11
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X6, (uchar)A64_X12, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X5, (uchar)A64_X5, (uchar)A64_X6, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X6, (uchar)A64_X13, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X5, (uchar)A64_X5, (uchar)A64_X6, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X6, (uchar)A64_X11, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X7, (uchar)A64_X12, (uchar)A64_X8, 0, 0);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X6, (uchar)A64_X6, (uchar)A64_X7, 0, 0);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X7, (uchar)A64_X13, (uchar)A64_X8, 0, 0);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X6, (uchar)A64_X6, (uchar)A64_X7, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X6, (uchar)A64_X6, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X5, (uchar)A64_X5, (uchar)A64_X6, 0, 0);
        // + a_lo*b_hi + a_hi*b_lo
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X6, (uchar)A64_X0, (uchar)A64_X3, 0, 0);
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X7, (uchar)A64_X1, (uchar)A64_X2, 0, 0);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X5, (uchar)A64_X5, (uchar)A64_X6, 0, 0);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X5, (uchar)A64_X5, (uchar)A64_X7, 0, 0);
        cg_store128_slot(E, (uchar)A64_X4, (uchar)A64_X5, res.slot);
        return res;
    }
    cg_set_error(E, CG_ERR_UNSUPPORTED, E->pos);
    return cg_make_void_val();
}

inline CgVal cg_emit_binary(device CgEnv* E, uchar tok, CgVal lhs, CgVal rhs) {
    if (E->fatal) return cg_make_void_val();
    // Materialize rvalues (decays arrays; reads scalar lvalues)
    CgVal l = cg_to_rvalue(E, lhs);
    CgVal r = cg_to_rvalue(E, rhs);
    uint lt = l.tid, rt = r.tid;
    uint lp = (cg_trec(E, lt).kind == TY_PTR) ? 1u : 0u;
    uint rp = (cg_trec(E, rt).kind == TY_PTR) ? 1u : 0u;

    if (tok == (uchar)TK_COMMA) return r;

    // Pointer arithmetic
    if (tok == (uchar)TK_PLUS) {
        if (lp != 0u && rp == 0u) return cg_emit_ptr_add(E, l, r, 0u);
        if (rp != 0u && lp == 0u) return cg_emit_ptr_add(E, r, l, 0u);
    }
    if (tok == (uchar)TK_MINUS) {
        if (lp != 0u && rp != 0u) return cg_emit_ptr_diff(E, l, r);
        if (lp != 0u && rp == 0u) return cg_emit_ptr_add(E, l, r, 1u);
    }
    if (cg_is_cmp_tok(tok) != 0u && (lp != 0u || rp != 0u)) {
        // Pointer comparison: compare as unsigned 64-bit
        CgVal lv = cg_convert(E, l, TID_U64);
        CgVal rv = cg_convert(E, r, TID_U64);
        cg_load_x(E, (uchar)A64_X0, lv.slot, TID_U64);
        cg_load_x(E, (uchar)A64_X1, rv.slot, TID_U64);
        cg_cmp64(E, (uchar)A64_X0, (uchar)A64_X1);
        cg_cset(E, (uchar)A64_X0, cg_int_cmp_cc(tok, 1u));
        CgVal res = cg_new_scalar_val(E, TID_I32);
        cg_store_x(E, (uchar)A64_X0, res.slot, TID_I32);
        return res;
    }

    uint lf = cg_is_float_tid(E, lt);
    uint rf = cg_is_float_tid(E, rt);
    if (lf != 0u || rf != 0u) {
        uint ct = cg_usual_arith(E, lt, rt);
        CgVal lv = cg_convert(E, l, ct);
        CgVal rv = cg_convert(E, r, ct);
        uint is64 = (cg_trec(E, ct).size > 4u) ? 1u : 0u;
        if (cg_is_cmp_tok(tok) != 0u) {
            cg_load_fp(E, (uchar)A64_V0, lv.slot, ct);
            cg_load_fp(E, (uchar)A64_V1, rv.slot, ct);
            cg_op(E, (uchar)(is64 ? A64_IR_FCMP64 : A64_IR_FCMP32), 0,
                  (uchar)A64_V0, (uchar)A64_V1, 0, 0);
            cg_cset(E, (uchar)A64_X0, cg_fp_cmp_cc(tok));
            CgVal res = cg_new_scalar_val(E, TID_I32);
            cg_store_x(E, (uchar)A64_X0, res.slot, TID_I32);
            return res;
        }
        cg_load_fp(E, (uchar)A64_V0, lv.slot, ct);
        cg_load_fp(E, (uchar)A64_V1, rv.slot, ct);
        uchar op = 0;
        if (tok == (uchar)TK_PLUS) op = is64 ? (uchar)A64_IR_FADD64 : (uchar)A64_IR_FADD32;
        else if (tok == (uchar)TK_MINUS) op = is64 ? (uchar)A64_IR_FSUB64 : (uchar)A64_IR_FSUB32;
        else if (tok == (uchar)TK_STAR) op = is64 ? (uchar)A64_IR_FMUL64 : (uchar)A64_IR_FMUL32;
        else if (tok == (uchar)TK_SLASH) op = is64 ? (uchar)A64_IR_FDIV64 : (uchar)A64_IR_FDIV32;
        else { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return cg_make_void_val(); }
        cg_op(E, op, (uchar)A64_V0, (uchar)A64_V0, (uchar)A64_V1, 0, 0);
        CgVal res = cg_new_scalar_val(E, ct);
        cg_store_fp(E, (uchar)A64_V0, res.slot, ct);
        return res;
    }

    // Shifts: result type is promoted lhs; RHS promoted separately.
    if (tok == (uchar)TK_SHL || tok == (uchar)TK_SHR) {
        uint pt = cg_int_promote(E, lt);
        if (cg_is_i128_tid(E, pt) != 0u) {
            CgVal lv = cg_convert(E, l, pt);
            CgVal rv = cg_convert(E, r, TID_U64);
            return cg_emit_i128_shift(E, pt, tok, lv, rv);
        }
        CgVal lv = cg_convert(E, l, pt);
        uint rtp = cg_int_promote(E, rt);
        CgVal rv = cg_convert(E, r, rtp);
        uint w64 = (cg_trec(E, pt).size > 4u) ? 1u : 0u;
        uint uns = cg_is_unsigned_tid(E, pt);
        cg_load_x(E, (uchar)A64_X0, lv.slot, pt);
        cg_load_x(E, (uchar)A64_X1, rv.slot, rtp);
        uchar op;
        if (tok == (uchar)TK_SHL) op = w64 ? (uchar)A64_IR_LSL64 : (uchar)A64_IR_LSL32;
        else if (uns != 0u) op = w64 ? (uchar)A64_IR_LSR64 : (uchar)A64_IR_LSR32;
        else op = w64 ? (uchar)A64_IR_ASR64 : (uchar)A64_IR_ASR32;
        cg_op(E, op, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        CgVal res = cg_new_scalar_val(E, pt);
        cg_store_x(E, (uchar)A64_X0, res.slot, pt);
        return res;
    }

    // Integer usual arithmetic conversions
    uint ct = cg_usual_arith(E, lt, rt);
    CgVal lv = cg_convert(E, l, ct);
    CgVal rv = cg_convert(E, r, ct);
    if (cg_is_i128_tid(E, ct) != 0u) {
        return cg_emit_i128_binary(E, tok, ct, lv, rv);
    }
    uint w64 = (cg_trec(E, ct).size > 4u) ? 1u : 0u;
    uint uns = cg_is_unsigned_tid(E, ct);
    cg_load_x(E, (uchar)A64_X0, lv.slot, ct);
    cg_load_x(E, (uchar)A64_X1, rv.slot, ct);
    if (cg_is_cmp_tok(tok) != 0u) {
        if (w64) cg_cmp64(E, (uchar)A64_X0, (uchar)A64_X1);
        else cg_cmp32(E, (uchar)A64_X0, (uchar)A64_X1);
        cg_cset(E, (uchar)A64_X0, cg_int_cmp_cc(tok, uns));
        CgVal res = cg_new_scalar_val(E, TID_I32);
        cg_store_x(E, (uchar)A64_X0, res.slot, TID_I32);
        return res;
    }
    uchar op = 0;
    switch (tok) {
        case TK_PLUS: op = w64 ? (uchar)A64_IR_ADD64 : (uchar)A64_IR_ADD32; break;
        case TK_MINUS: op = w64 ? (uchar)A64_IR_SUB64 : (uchar)A64_IR_SUB32; break;
        case TK_STAR: op = w64 ? (uchar)A64_IR_MUL64 : (uchar)A64_IR_MUL32; break;
        case TK_SLASH: op = uns ? (w64 ? (uchar)A64_IR_UDIV64 : (uchar)A64_IR_UDIV32)
                                : (w64 ? (uchar)A64_IR_SDIV64 : (uchar)A64_IR_SDIV32); break;
        case TK_PERCENT: op = uns ? (w64 ? (uchar)A64_IR_UREM64 : (uchar)A64_IR_UREM32)
                                  : (w64 ? (uchar)A64_IR_SREM64 : (uchar)A64_IR_SREM32); break;
        case TK_AMP: op = w64 ? (uchar)A64_IR_AND64 : (uchar)A64_IR_AND32; break;
        case TK_PIPE: op = w64 ? (uchar)A64_IR_ORR64 : (uchar)A64_IR_ORR32; break;
        case TK_CARET: op = w64 ? (uchar)A64_IR_EOR64 : (uchar)A64_IR_EOR32; break;
        default: cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return cg_make_void_val();
    }
    cg_op(E, op, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
    CgVal res = cg_new_scalar_val(E, ct);
    cg_store_x(E, (uchar)A64_X0, res.slot, ct);
    return res;
}

// ============================================================
// Unary helpers: inc/dec, subscript, field
// ============================================================
inline CgVal cg_emit_incdec(device CgEnv* E, CgVal lv, int delta, uint is_post) {
    if (E->fatal) return cg_make_void_val();
    if (lv.kind != CG_VK_LVALUE) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return cg_make_void_val(); }
    uint tid = lv.tid;
    CgVal oldv = cg_to_rvalue(E, lv);
    uint k = cg_kind(E, tid);
    CgVal newv;
    if (k == TY_PTR) {
        uint es = cg_ptr_elem_size(E, tid);
        cg_load_x(E, (uchar)A64_X0, oldv.slot, tid);
        if (es != 1u) {
            cg_mov_imm64(E, (uchar)A64_X1, (ulong)es);
            if (delta > 0) cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
            else cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        } else {
            if (delta > 0) cg_add_imm64(E, (uchar)A64_X0, (uchar)A64_X0, 1);
            else cg_sub_imm64(E, (uchar)A64_X0, (uchar)A64_X0, 1);
        }
        newv = cg_new_scalar_val(E, tid);
        cg_store_x(E, (uchar)A64_X0, newv.slot, tid);
    } else if (cg_is_float_tid(E, tid) != 0u) {
        cg_load_fp(E, (uchar)A64_V0, oldv.slot, tid);
        uint is64 = (cg_trec(E, tid).size > 4u) ? 1u : 0u;
        if (is64) {
            cg_mov_imm64(E, (uchar)A64_X1, 0x3FF0000000000000UL);
            cg_op(E, (uchar)A64_IR_FMOV_G2F64, (uchar)A64_V1, (uchar)A64_X1, 0, 0, 0);
            cg_op(E, (uchar)(delta > 0 ? A64_IR_FADD64 : A64_IR_FSUB64),
                  (uchar)A64_V0, (uchar)A64_V0, (uchar)A64_V1, 0, 0);
        } else {
            cg_mov_imm32(E, (uchar)A64_X1, 0x3F800000u);
            cg_op(E, (uchar)A64_IR_FMOV_G2F32, (uchar)A64_V1, (uchar)A64_X1, 0, 0, 0);
            cg_op(E, (uchar)(delta > 0 ? A64_IR_FADD32 : A64_IR_FSUB32),
                  (uchar)A64_V0, (uchar)A64_V0, (uchar)A64_V1, 0, 0);
        }
        newv = cg_new_scalar_val(E, tid);
        cg_store_fp(E, (uchar)A64_V0, newv.slot, tid);
    } else if (cg_is_i128_tid(E, tid) != 0u) {
        newv = cg_new_scalar_val(E, tid);
        cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, oldv.slot);
        cg_mov_imm64(E, (uchar)A64_X2, 1UL);
        if (delta > 0) {
            cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X4, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
            cg_cmp64(E, (uchar)A64_X4, (uchar)A64_X0);
            cg_cset(E, (uchar)A64_X5, (uchar)A64_CC_CC);
            cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X5, 0, 0);
            cg_store128_slot(E, (uchar)A64_X4, (uchar)A64_X1, newv.slot);
        } else {
            cg_cmp64(E, (uchar)A64_X0, (uchar)A64_X2);
            cg_cset(E, (uchar)A64_X5, (uchar)A64_CC_CC);
            cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X4, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
            cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X5, 0, 0);
            cg_store128_slot(E, (uchar)A64_X4, (uchar)A64_X1, newv.slot);
        }
    } else {
        cg_load_x(E, (uchar)A64_X0, oldv.slot, tid);
        if (delta > 0) cg_add_imm64(E, (uchar)A64_X0, (uchar)A64_X0, 1);
        else cg_sub_imm64(E, (uchar)A64_X0, (uchar)A64_X0, 1);
        newv = cg_new_scalar_val(E, tid);
        cg_store_x(E, (uchar)A64_X0, newv.slot, tid);
    }
    // Store back to lvalue
    CgVal sv;
    sv.tid = newv.tid; sv.slot = newv.slot; sv.kind = CG_VK_SCALAR; sv.flags = 0u;
    sv.sym_aux = 0u; sv.bf_off = 0u; sv.bf_width = 0u;
    if (lv.bf_width != 0u) {
        cg_bitfield_write(E, lv, sv);
        if (is_post != 0u) return oldv;
        return cg_bitfield_read(E, lv);
    }
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)lv.slot);
    if (cg_is_float_tid(E, tid) != 0u) {
        cg_load_fp(E, (uchar)A64_V0, newv.slot, tid);
        cg_store_fp_base(E, (uchar)A64_V0, (uchar)A64_X9, 0, tid);
    } else if (cg_is_i128_tid(E, tid) != 0u) {
        cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, newv.slot);
        cg_store128_base(E, (uchar)A64_X0, (uchar)A64_X1, (uchar)A64_X9, 0);
    } else {
        cg_load_x(E, (uchar)A64_X0, newv.slot, tid);
        cg_store_x_base(E, (uchar)A64_X0, (uchar)A64_X9, 0, tid);
    }
    return (is_post != 0u) ? oldv : newv;
}

// Subscript: a[b] -> lvalue
inline CgVal cg_emit_subscript(device CgEnv* E, CgVal base, CgVal index) {
    if (E->fatal) return cg_make_void_val();
    CgVal b = cg_to_rvalue(E, base);
    CgVal ix = cg_to_rvalue(E, index);
    uint ptid;
    CgVal iv;
    if (cg_trec(E, b.tid).kind == TY_PTR) {
        ptid = b.tid; iv = ix;
    } else if (cg_trec(E, ix.tid).kind == TY_PTR) {
        ptid = ix.tid; iv = b;
    } else {
        cg_set_error(E, CG_ERR_BAD_TYPE, E->pos);
        return cg_make_void_val();
    }
    uint es = cg_ptr_elem_size(E, ptid);
    CgVal iv64 = cg_convert(E, iv, TID_I64);
    cg_load_x(E, (uchar)A64_X0, b.tid == ptid ? b.slot : ix.slot, ptid);
    cg_load_x(E, (uchar)A64_X1, iv64.slot, TID_I64);
    if (es != 1u) {
        cg_mov_imm64(E, (uchar)A64_X2, (ulong)es);
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X2, 0, 0);
    }
    cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
    int as = cg_alloc_frame(E, 8u, 8u);
    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)as);
    CgVal res;
    res.tid = cg_trec(E, ptid).base;
    res.slot = as; res.kind = CG_VK_LVALUE; res.flags = 0u;
    res.sym_aux = 0u; res.bf_off = 0u; res.bf_width = 0u;
    return res;
}

// Field access: base.field or base->field -> lvalue
inline CgVal cg_emit_field(device CgEnv* E, CgVal base, uint is_arrow, uint name_off, uint name_len) {
    if (E->fatal) return cg_make_void_val();
    int addr_slot = 0;
    uint root_tid = 0u;
    if (is_arrow != 0u) {
        CgVal b = cg_to_rvalue(E, base);
        TypeRec bt = cg_trec(E, b.tid);
        if (bt.kind != TY_PTR) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return cg_make_void_val(); }
        root_tid = bt.base;
        // b.slot already holds the pointer value == object address
        addr_slot = b.slot;
    } else {
        // base must be lvalue or aggregate rvalue whose slot holds its address
        if (base.kind != CG_VK_LVALUE && base.kind != CG_VK_AGG) {
            base = cg_to_rvalue(E, base);
            if (base.kind != CG_VK_AGG) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return cg_make_void_val(); }
        }
        root_tid = base.tid;
        addr_slot = base.slot;
    }
    ulong nh = decl_hash_src(E->src, name_off, name_len);
    uint off = 0u;
    FieldRec fr;
    if (cg_find_field(E, root_tid, nh, name_off, name_len, &off, &fr) == 0u) {
        cg_set_error(E, CG_ERR_UNKNOWN_IDENT, E->pos);
        return cg_make_void_val();
    }
    int as = cg_alloc_frame(E, 8u, 8u);
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)addr_slot);
    if (off != 0u) cg_add_imm64(E, (uchar)A64_X9, (uchar)A64_X9, (long)off);
    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)as);
    CgVal res;
    res.tid = fr.type_id;
    res.slot = as;
    res.kind = CG_VK_LVALUE;
    res.flags = 0u;
    res.sym_aux = 0u;
    res.bf_off = 0u;
    res.bf_width = 0u;
    if (fr.bit_width != 0u) {
        res.bf_off = (ushort)fr.bit_offset;
        res.bf_width = (ushort)fr.bit_width;
        if (cg_is_unsigned_tid(E, fr.type_id) != 0u) res.flags |= CG_VF_BF_UNSIGNED;
    }
    return res;
}

// ============================================================
// Aggregate ABI classification (shared Phase 3B table)
// ============================================================
inline Arm64AggClass cg_agg_class(device CgEnv* E, uint tid) {
    Arm64AggClass c;
    c.kind = (uchar)A64_AGG_NONE; c.count = 0u; c._pad0 = 0u;
    if (cg_is_valist_agg(E, tid) != 0u) {
        c.kind = (uchar)A64_AGG_INDIRECT;
        c.count = 0u;
        return c;
    }
    if ((tid & CG_LOCAL_TAG) == 0u && tid < E->num_shared_types) {
        Arm64AggClass s = E->agg[tid];
        if (s.kind != (uchar)A64_AGG_NONE || cg_trec(E, tid).size == 0u) return s;
    }
    uint sz = cg_tsize(E, tid);
    if (sz == 0u) return c;
    if (sz <= 16u) {
        c.kind = (uchar)A64_AGG_GPR;
        c.count = (sz > 8u) ? 2u : 1u;
    } else {
        c.kind = (uchar)A64_AGG_INDIRECT;
        c.count = 0u;
    }
    return c;
}

// ============================================================
// Function call emission (exact Darwin ARM64 ABI)
// ============================================================
inline CgVal cg_emit_call(device CgEnv* E, uint fn_tid, uint callee_has_sym,
                          uint sym_aux, int callee_slot, CgVal* args, uint nargs)
{
    if (E->fatal) return cg_make_void_val();
    TypeRec ft = cg_trec(E, fn_tid);
    if (ft.kind != TY_FUNC) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return cg_make_void_val(); }
    uint ret_tid = ft.base;
    uint np = ft.members_count;
    uint is_var = (ft.is_variadic != 0u) ? 1u : 0u;

    if (nargs > CG_MAX_ARGS) { cg_set_overflow(E, CG_OVF_ARGS); return cg_make_void_val(); }

    // ---- Phase 1: convert / promote every argument to its ABI type ----
    for (uint i = 0u; i < nargs; i++) {
        CgVal av = args[i];
        if (i < np) {
            FuncParamRec pr = cg_get_param(E, ft.members_start + i);
            uint ptid = pr.type_id;
            if (cg_is_agg_tid(E, ptid) != 0u) {
                TypeRec pty = cg_trec(E, ptid);
                // GNU transparent_union: an argument of another (member) type is
                // converted to the first member type and passed as the union
                // value. Materialize it into a union temporary so the normal
                // aggregate ABI path reads the value, not through the pointer.
                if (pty.kind == (uchar)TY_UNION && pty.is_transparent != 0u &&
                    av.tid != ptid && cg_is_agg_tid(E, av.tid) == 0u &&
                    pty.members_count > 0u) {
                    FieldRec ff = cg_get_field(E, pty.members_start);
                    CgVal cv = cg_convert(E, av, ff.type_id);
                    uint usz = pty.size;
                    if (usz == 0u) usz = 1u;
                    uint ual = (uint)pty.align;
                    if (ual < 8u) ual = 8u;
                    int tmp_obj = cg_alloc_frame(E, (usz + 7u) & ~7u, ual);
                    int tmp_ptr = cg_addr_of_local_slot(E, tmp_obj);
                    cg_emit_zero_bytes(E, tmp_ptr, usz);
                    if (cg_is_agg_tid(E, cv.tid) != 0u) {
                        cg_emit_copy_bytes(E, tmp_ptr, cv.slot, cg_tsize(E, cv.tid));
                    } else {
                        cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9,
                              (uchar)A64_X29, 0, 0, (ulong)(long)tmp_ptr);
                        if (cg_is_float_tid(E, cv.tid) != 0u) {
                            cg_load_fp(E, (uchar)A64_V0, cv.slot, cv.tid);
                            cg_store_fp_base(E, (uchar)A64_V0, (uchar)A64_X9, 0L, cv.tid);
                        } else if (cg_is_i128_tid(E, cv.tid) != 0u) {
                            cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, cv.slot);
                            cg_store128_base(E, (uchar)A64_X0, (uchar)A64_X1, (uchar)A64_X9, 0L);
                        } else {
                            cg_load_x(E, (uchar)A64_X0, cv.slot, cv.tid);
                            cg_store_x_base(E, (uchar)A64_X0, (uchar)A64_X9, 0L, cv.tid);
                        }
                    }
                    CgVal rv;
                    rv.tid = ptid; rv.slot = tmp_ptr; rv.kind = CG_VK_AGG;
                    rv.flags = 0u; rv.sym_aux = 0u;
                    rv.bf_off = 0u; rv.bf_width = 0u;
                    args[i] = rv;
                } else {
                    CgVal rv = cg_to_rvalue(E, av);
                    rv.tid = ptid;
                    args[i] = rv;
                }
            } else {
                CgVal cv = cg_convert(E, av, ptid);
                args[i] = cv;
            }
        } else if (is_var != 0u) {
            // default argument promotions
            CgVal rv = cg_to_rvalue(E, av);
            if (cg_is_float_tid(E, rv.tid) != 0u) {
                if (cg_trec(E, rv.tid).size <= 4u) rv = cg_convert(E, rv, TID_F64);
            } else if (cg_is_agg_tid(E, rv.tid) != 0u) {
                // aggregate passed per ABI (Darwin: stack; ELF64 AAPCS64: regs/indirect/stack)
            } else if (cg_is_int_tid(E, rv.tid) != 0u) {
                uint pt = cg_int_promote(E, rv.tid);
                if (cg_trec(E, rv.tid).size < 4u) pt = TID_I32;
                rv = cg_convert(E, rv, pt);
            }
            args[i] = rv;
        } else {
            // Extra args to non-variadic function: ignore conversion, pass as-is
            args[i] = cg_to_rvalue(E, av);
        }
    }

    // ---- Phase 2: layout arguments ----
    // flags bit0 = indirect aggregate pointer, bit1 = aggregate,
    // bit2 = Darwin variadic (... argument; always 8-byte promoted stack slot).
    // On ELF64 (AAPCS64), unnamed variadic arguments use x0..x7 / v0..v7 first!
    uint gpr = 0u, fpr = 0u, stack_off = 0u;
    uint nplan = 0u;
    uint is_elf_call = ((E->opts_flags & 2u) != 0u) ? 1u : 0u;
    for (uint i = 0u; i < nargs; i++) {
        CgVal av = args[i];
        CgArgPlan pl;
        pl.kind = 0u; pl.reg = 0u; pl.val_slot = av.slot; pl.tid = av.tid;
        pl.size = cg_tsize(E, av.tid); pl.flags = 0u; pl.pad = 0u;
        uint is_vararg = (i >= np && is_var != 0u && is_elf_call == 0u) ? 1u : 0u;
        if (is_vararg != 0u) pl.flags |= 4u;
        if (cg_is_agg_tid(E, av.tid) != 0u) {
            uint sz = pl.size;
            if (sz == 0u) sz = 1u;
            pl.flags |= 2u; // aggregate
            Arm64AggClass ac = cg_agg_class(E, av.tid);
            if (is_vararg != 0u) {
                uint va_al = 8u;
                if (cg_talign(E, av.tid) > 8u) va_al = 16u;
                stack_off = (stack_off + va_al - 1u) & ~(va_al - 1u);
                pl.kind = 3u;
                pl.reg = stack_off;
                stack_off += (sz + 7u) & ~7u;
            } else if (ac.kind == (uchar)A64_AGG_INDIRECT) {
                // AAPCS64 B.4: caller allocates a copy so callee may mutate *ptr safely (e.g. va_list!)
                uint csz = (sz + 7u) & ~7u;
                uint cal = cg_talign(E, av.tid); if (cal < 8u) cal = 8u;
                int tmp_obj = cg_alloc_frame(E, csz, cal);
                int tmp_ptr = cg_addr_of_local_slot(E, tmp_obj);
                cg_emit_copy_bytes(E, tmp_ptr, av.slot, sz);
                pl.val_slot = tmp_ptr;
                pl.flags |= 1u;
                if (gpr < 8u) { pl.kind = 0u; pl.reg = gpr++; }
                else {
                    stack_off = (stack_off + 7u) & ~7u;
                    pl.kind = 4u; pl.reg = stack_off; stack_off += 8u;
                }
            } else if ((ac.kind == (uchar)A64_AGG_HFA_F32 || ac.kind == (uchar)A64_AGG_HFA_F64) && ac.count > 0u) {
                if (fpr + (uint)ac.count <= 8u) {
                    pl.kind = 1u; pl.reg = fpr; fpr += (uint)ac.count;
                } else {
                    fpr = 8u;
                    uint al = cg_talign(E, av.tid); if (al < 1u) al = 1u;
                    if (is_elf_call != 0u) { if (al < 8u) al = 8u; sz = (sz + 7u) & ~7u; }
                    stack_off = (stack_off + al - 1u) & ~(al - 1u);
                    pl.kind = 3u; pl.reg = stack_off;
                    stack_off += sz;
                }
            } else {
                uint need = (sz > 8u) ? 2u : 1u;
                if (gpr + need <= 8u) { pl.kind = 0u; pl.reg = gpr; gpr += need; }
                else {
                    gpr = 8u;
                    uint al = cg_talign(E, av.tid); if (al < 8u) al = 8u;
                    stack_off = (stack_off + al - 1u) & ~(al - 1u);
                    pl.kind = 3u; pl.reg = stack_off;
                    stack_off += (sz + 7u) & ~7u;
                }
            }
        } else if (cg_is_float_tid(E, av.tid) != 0u) {
            if (is_vararg != 0u) {
                stack_off = (stack_off + 7u) & ~7u;
                pl.kind = 2u; pl.reg = stack_off; stack_off += 8u; pl.size = 8u;
            } else if (fpr < 8u) {
                pl.kind = 1u; pl.reg = fpr++;
            } else {
                uint al = cg_talign(E, av.tid); if (al < 1u) al = 1u;
                uint sz = cg_tsize(E, av.tid); if (sz < 1u) sz = 1u;
                if (is_elf_call != 0u) { if (al < 8u) al = 8u; sz = (sz + 7u) & ~7u; }
                stack_off = (stack_off + al - 1u) & ~(al - 1u);
                pl.kind = 2u; pl.reg = stack_off; pl.size = cg_tsize(E, av.tid); if (pl.size < 1u) pl.size = 1u;
                stack_off += sz;
            }
        } else if (cg_is_i128_tid(E, av.tid) != 0u) {
            pl.flags |= 8u;
            if (is_vararg != 0u) {
                stack_off = (stack_off + 15u) & ~15u;
                pl.kind = 2u; pl.reg = stack_off; stack_off += 16u; pl.size = 16u;
            } else {
                if ((gpr & 1u) != 0u) gpr++;
                if (gpr + 2u <= 8u) {
                    pl.kind = 0u; pl.reg = gpr; gpr += 2u;
                } else {
                    gpr = 8u;
                    stack_off = (stack_off + 15u) & ~15u;
                    pl.kind = 2u; pl.reg = stack_off; stack_off += 16u; pl.size = 16u;
                }
            }
        } else {
            // int / pointer / enum / Darwin va_list / array (decayed already)
            if (is_vararg != 0u) {
                stack_off = (stack_off + 7u) & ~7u;
                pl.kind = 2u; pl.reg = stack_off; stack_off += 8u; pl.size = 8u;
            } else if (gpr < 8u) {
                pl.kind = 0u; pl.reg = gpr++;
            } else {
                uint al = cg_talign(E, av.tid); if (al < 1u) al = 1u;
                uint sz = cg_tsize(E, av.tid); if (sz < 1u) sz = 1u;
                if (is_elf_call != 0u) { if (al < 8u) al = 8u; sz = (sz + 7u) & ~7u; }
                stack_off = (stack_off + al - 1u) & ~(al - 1u);
                pl.kind = 2u; pl.reg = stack_off; pl.size = cg_tsize(E, av.tid); if (pl.size < 1u) pl.size = 1u;
                stack_off += sz;
            }
        }
        if (nplan >= CG_MAX_ARGS) { cg_set_overflow(E, CG_OVF_ARGS); return cg_make_void_val(); }
        E->plan[nplan++] = pl;
    }

    // ---- Phase 3: return aggregate temp setup ----
    uint ret_is_agg = cg_is_agg_tid(E, ret_tid);
    uint ret_agg_kind = 0u;
    int ret_obj_slot = 0;
    int ret_ptr_slot = 0;
    if (ret_is_agg != 0u) {
        Arm64AggClass rc = cg_agg_class(E, ret_tid);
        ret_agg_kind = (uint)rc.kind;
        uint rsz = cg_tsize(E, ret_tid);
        if (rsz == 0u) rsz = 1u;
        ret_obj_slot = cg_alloc_frame(E, (rsz + 7u) & ~7u, 8u);
        ret_ptr_slot = cg_alloc_frame(E, 8u, 8u);
        if (ret_agg_kind == (uint)A64_AGG_INDIRECT) {
            cg_lea(E, (uchar)A64_X8, (long)ret_obj_slot);
        }
    }

    // ---- Phase 4: outgoing stack argument area ----
    uint aligned_stack = (stack_off + 15u) & ~15u;
    if (aligned_stack > 0u) {
        cg_sub_imm64(E, (uchar)A64_SP, (uchar)A64_SP, (long)aligned_stack);
    }
    for (uint i = 0u; i < nplan; i++) {
        CgArgPlan pl = E->plan[i];
        if (pl.kind == 2u) {
            if ((pl.flags & 4u) != 0u) {
                // variadic ... argument: 8-byte promoted stack slot
                if (cg_is_float_tid(E, pl.tid) != 0u) {
                    cg_load_fp(E, (uchar)A64_V16, pl.val_slot, pl.tid);
                    cg_op(E, (uchar)A64_IR_FSTR64, (uchar)A64_V16, (uchar)A64_SP, 0, 0, (ulong)(long)pl.reg);
                } else if ((pl.flags & 8u) != 0u) {
                    cg_load128_slot(E, (uchar)A64_X9, (uchar)A64_X10, pl.val_slot);
                    cg_store128_base(E, (uchar)A64_X9, (uchar)A64_X10, (uchar)A64_SP, (long)pl.reg);
                } else {
                    cg_load_x(E, (uchar)A64_X9, pl.val_slot, pl.tid);
                    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X9, (uchar)A64_SP, 0, 0, (ulong)(long)pl.reg);
                }
            } else {
                // fixed scalar stack arg: store with exact width
                if (cg_is_float_tid(E, pl.tid) != 0u) {
                    cg_load_fp(E, (uchar)A64_V16, pl.val_slot, pl.tid);
                    cg_store_fp_base(E, (uchar)A64_V16, (uchar)A64_SP, (long)pl.reg, pl.tid);
                } else if ((pl.flags & 8u) != 0u) {
                    cg_load128_slot(E, (uchar)A64_X9, (uchar)A64_X10, pl.val_slot);
                    cg_store128_base(E, (uchar)A64_X9, (uchar)A64_X10, (uchar)A64_SP, (long)pl.reg);
                } else {
                    cg_load_x(E, (uchar)A64_X9, pl.val_slot, pl.tid);
                    cg_store_x_base(E, (uchar)A64_X9, (uchar)A64_SP, (long)pl.reg, pl.tid);
                }
            }
        } else if (pl.kind == 3u) {
            // stack aggregate copy
            int dst_slot = cg_alloc_frame(E, 8u, 8u);
            cg_add_imm64(E, (uchar)A64_X10, (uchar)A64_SP, (long)pl.reg);
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X10, (uchar)A64_X29, 0, 0, (ulong)(long)dst_slot);
            cg_emit_copy_bytes(E, dst_slot, pl.val_slot, pl.size);
        } else if (pl.kind == 4u) {
            cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0,
                  (ulong)(long)pl.val_slot);
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X9, (uchar)A64_SP, 0, 0, (ulong)(long)pl.reg);
        }
    }

    // ---- Phase 5: register arguments ----
    for (uint i = 0u; i < nplan; i++) {
        CgArgPlan pl = E->plan[i];
        if (pl.kind == 0u) {
            uchar reg = (uchar)(A64_X0 + pl.reg);
            if ((pl.flags & 8u) != 0u) {
                cg_load128_slot(E, reg, (uchar)(reg + 1u), pl.val_slot);
            } else if ((pl.flags & 1u) != 0u) {
                // indirect aggregate pointer
                cg_op(E, (uchar)A64_IR_LDR64, reg, (uchar)A64_X29, 0, 0, (ulong)(long)pl.val_slot);
            } else if ((pl.flags & 2u) != 0u) {
                // struct passed in 1 or 2 GPRs
                uint need = (pl.size > 8u) ? 2u : 1u;
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)pl.val_slot);
                cg_op(E, (uchar)A64_IR_LDR64, reg, (uchar)A64_X9, 0, 0, 0);
                if (need == 2u) {
                    cg_op(E, (uchar)A64_IR_LDR64, (uchar)(reg + 1u), (uchar)A64_X9, 0, 0, 8);
                }
            } else {
                cg_load_x(E, reg, pl.val_slot, pl.tid);
            }
        } else if (pl.kind == 1u) {
            uchar vreg = (uchar)(A64_V0 + pl.reg);
            uint k = cg_kind(E, pl.tid);
            if (k == TY_STRUCT || k == TY_UNION) {
                Arm64AggClass ac = cg_agg_class(E, pl.tid);
                uint elem = (ac.kind == (uchar)A64_AGG_HFA_F32) ? 4u : 8u;
                uint etid = (ac.kind == (uchar)A64_AGG_HFA_F32) ? TID_F32 : TID_F64;
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)pl.val_slot);
                for (uint j = 0u; j < (uint)ac.count; j++) {
                    cg_load_fp_base(E, (uchar)(vreg + j), (uchar)A64_X9, (long)(j * elem), etid);
                }
            } else {
                cg_load_fp(E, vreg, pl.val_slot, pl.tid);
            }
        }
    }

    // ---- Phase 6: call ----
    if (callee_has_sym != 0u) {
        if ((sym_aux & CG_SYM_TAG_MASK) == 0u && sym_aux < E->num_shared_syms) {
            uint no = E->syms[sym_aux].name_off;
            uint nl = E->syms[sym_aux].name_len;
            bool rt = false;
            if (nl == 6u && E->src[no+0]=='s' && E->src[no+1]=='e' && E->src[no+2]=='t' &&
                E->src[no+3]=='j' && E->src[no+4]=='m' && E->src[no+5]=='p') rt = true;
            else if (nl == 7u && E->src[no+0]=='_' && E->src[no+1]=='s' && E->src[no+2]=='e' &&
                E->src[no+3]=='t' && E->src[no+4]=='j' && E->src[no+5]=='m' && E->src[no+6]=='p') rt = true;
            else if (nl == 9u && E->src[no+0]=='s' && E->src[no+1]=='i' && E->src[no+2]=='g' &&
                E->src[no+3]=='s' && E->src[no+4]=='e' && E->src[no+5]=='t' &&
                E->src[no+6]=='j' && E->src[no+7]=='m' && E->src[no+8]=='p') rt = true;
            else if (nl == 5u && E->src[no+0]=='v' && E->src[no+1]=='f' && E->src[no+2]=='o' &&
                E->src[no+3]=='r' && E->src[no+4]=='k') rt = true;
            if (rt) {
                E->has_setjmp = 1u;
                if (E->frame_top > E->perm_frame_top) E->perm_frame_top = E->frame_top;
            }
        }
        cg_op(E, (uchar)A64_IR_BL_SYM, 0, 0, 0, sym_aux, 0);
    } else {
        cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X10, (uchar)A64_X29, 0, 0, (ulong)(long)callee_slot);
        cg_op(E, (uchar)A64_IR_BLR, (uchar)A64_X10, 0, 0, 0, 0);
    }
    if (aligned_stack > 0u) {
        cg_add_imm64(E, (uchar)A64_SP, (uchar)A64_SP, (long)aligned_stack);
    }

    // ---- Phase 7: result extraction ----
    if (ret_tid == TID_VOID) return cg_make_void_val();
    if (ret_is_agg != 0u) {
        uint rsz = cg_tsize(E, ret_tid);
        if (ret_agg_kind == (uint)A64_AGG_INDIRECT) {
            cg_lea(E, (uchar)A64_X0, (long)ret_obj_slot);
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)ret_ptr_slot);
        } else if (ret_agg_kind == (uint)A64_AGG_HFA_F32 || ret_agg_kind == (uint)A64_AGG_HFA_F64) {
            Arm64AggClass rc = cg_agg_class(E, ret_tid);
            uint elem = (ret_agg_kind == (uint)A64_AGG_HFA_F32) ? 4u : 8u;
            uint etid = (ret_agg_kind == (uint)A64_AGG_HFA_F32) ? TID_F32 : TID_F64;
            for (uint j = 0u; j < (uint)rc.count; j++) {
                cg_store_fp_base(E, (uchar)(A64_V0 + j), (uchar)A64_X29,
                                 (long)ret_obj_slot + (long)(j * elem), etid);
            }
            cg_lea(E, (uchar)A64_X0, (long)ret_obj_slot);
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)ret_ptr_slot);
        } else {
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)ret_obj_slot);
            if (rsz > 8u) {
                cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X1, (uchar)A64_X29, 0, 0,
                      (ulong)(long)(ret_obj_slot + 8));
            }
            cg_lea(E, (uchar)A64_X0, (long)ret_obj_slot);
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)ret_ptr_slot);
        }
        CgVal r;
        r.tid = ret_tid; r.slot = ret_ptr_slot; r.kind = CG_VK_AGG; r.flags = 0u;
        r.sym_aux = 0u; r.bf_off = 0u; r.bf_width = 0u;
        return r;
    }
    if (cg_is_float_tid(E, ret_tid) != 0u) {
        CgVal r = cg_new_scalar_val(E, ret_tid);
        cg_store_fp(E, (uchar)A64_V0, r.slot, ret_tid);
        return r;
    }
    CgVal r = cg_new_scalar_val(E, ret_tid);
    if (cg_is_i128_tid(E, ret_tid) != 0u) {
        cg_store128_slot(E, (uchar)A64_X0, (uchar)A64_X1, r.slot);
        return r;
    }
    cg_store_x(E, (uchar)A64_X0, r.slot, ret_tid);
    return r;
}

// ============================================================
// Full constant expression evaluator (case labels / static inits)
// Supports casts to scalar types and sizeof/_Alignof(type).
// ============================================================
inline CgCVal cg_cval_cast_to_type(device CgEnv* E, CgCVal v, uint tid) {
    if (!v.ok) return v;
    TypeRec t = cg_trec(E, tid);
    if (t.kind == TY_BOOL) {
        CgCVal tv; cg_cval_truth(v, &tv);
        return tv;
    }
    if (t.kind == TY_F32 || t.kind == TY_F64 || t.kind == TY_F80) {
        if (v.is_float) {
            if (t.kind == TY_F32) {
                uint f32 = f64_bits_to_f32_bits(v.u);
                CgCVal r; r.u = ((ulong)f32) & 0xFFFFFFFFUL; r.width = 4u;
                r.is_unsigned = 0u; r.is_float = 1u; r.ok = 1u; return r;
            }
            CgCVal r = v; r.width = 8u; r.is_float = 1u; return r;
        }
        ulong bits;
        if (v.is_unsigned) bits = u64_to_f64_bits(cg_cval_bits(v));
        else bits = i64_to_f64_bits(cg_cval_signed(v));
        CgCVal r = v;
        if (t.kind == TY_F32) { r.u = (ulong)f64_bits_to_f32_bits(bits); r.width = 4u; }
        else { r.u = bits; r.width = 8u; }
        r.is_float = 1u; r.is_unsigned = 0u; r.ok = 1u;
        return r;
    }
    // to integer / pointer
    uint dsz = (t.kind == TY_PTR || t.kind == TY_VA_LIST) ? 8u :
               (t.kind == TY_I128 || t.kind == TY_U128) ? 16u :
               (t.size == 0u ? 4u : (uint)t.size);
    uint duns = (t.is_unsigned != 0u || t.kind == TY_PTR || t.kind == TY_VA_LIST) ? 1u : 0u;
    ulong src_rep = 0UL;
    if (v.is_float) {
        if (v.width <= 4u) {
            ulong b64 = f32_bits_to_f64_bits((uint)(v.u & 0xFFFFFFFFUL));
            src_rep = duns ? f64_bits_to_u64(b64) : (ulong)f64_bits_to_i64(b64);
        } else {
            src_rep = duns ? f64_bits_to_u64(v.u) : (ulong)f64_bits_to_i64(v.u);
        }
    } else if (v.is_unsigned) {
        src_rep = cg_cval_bits(v);
    } else {
        // Sign-extend source signed value to 64 bits before truncating.
        long sv = (v.width <= 4u) ? (long)(int)(uint)(v.u & 0xFFFFFFFFUL) : (long)v.u;
        src_rep = (ulong)sv;
    }
    if (dsz >= 16u) return cg_cval_int(src_rep, 16u, duns);
    ulong mask = (dsz >= 8u) ? 0xFFFFFFFFFFFFFFFFUL :
                 (dsz == 4u) ? 0xFFFFFFFFUL :
                 (dsz == 2u) ? 0xFFFFUL : 0xFFUL;
    src_rep &= mask;
    if (duns == 0u) {
        if (dsz == 1u) src_rep = (ulong)(long)(signed char)(uchar)src_rep;
        else if (dsz == 2u) src_rep = (ulong)(long)(short)(ushort)src_rep;
        else if (dsz == 4u) src_rep = (ulong)(long)(int)(uint)src_rep;
    }
    uint w = (dsz >= 8u) ? 8u : 4u;
    if (w == 4u) src_rep &= 0xFFFFFFFFUL;
    return cg_cval_int(src_rep, w, duns);
}

inline ulong cg_sizeof_const_expr_range(device CgEnv* E, uint s, uint e, uint is_align, thread uint* out_ok) {
    *out_ok = 0u;
    uint p = s;
    uint deref = 0u;
    // Strip leading '*' and outer '(' ... ')'
    while (p < e) {
        if (E->tok_kind[p] == (uchar)TK_LPAREN) {
            uint m = cg_find_match(E, p);
            if (m == e - 1u) { p++; e--; continue; }
            break;
        }
        if (E->tok_kind[p] == (uchar)TK_STAR) { deref++; p++; continue; }
        break;
    }
    if (p >= e) return 0UL;
    // anonymous struct/union with a bitfield initializer, e.g. Linux
    // BUILD_BUG_ON_ZERO/__must_be_array: sizeof(struct { int : -!!(...); })
    if (E->tok_kind[p] == (uchar)TK_STRUCT || E->tok_kind[p] == (uchar)TK_UNION) {
        uint q = p + 1u;
        if (q < e && E->tok_kind[q] == (uchar)TK_IDENT) q++;
        if (q < e && E->tok_kind[q] == (uchar)TK_LBRACE) {
            uint bm = cg_find_match(E, q);
            if (bm > q && bm <= e) {
                uint colon = e, semi = e;
                int depth = 0;
                for (uint r = q + 1u; r < bm; r++) {
                    uchar rk = E->tok_kind[r];
                    if (rk == (uchar)TK_LPAREN || rk == (uchar)TK_LBRACK || rk == (uchar)TK_LBRACE) depth++;
                    else if (rk == (uchar)TK_RPAREN || rk == (uchar)TK_RBRACK || rk == (uchar)TK_RBRACE) { if (depth > 0) depth--; }
                    else if (depth == 0 && rk == (uchar)TK_COLON && colon == e) colon = r;
                    else if (depth == 0 && rk == (uchar)TK_SEMI && colon < e) { semi = r; break; }
                }
                if (colon < bm && semi <= bm) {
                    // Zero-width bitfield idiom (BUILD_BUG_ON_ZERO /
                    // __must_be_array): sizeof the anonymous struct is 0.
                    *out_ok = 1u;
                    return 0UL;
                }
            }
        }
    }
    // Linux __is_constexpr(x): sizeof(*(8 ? ((void *)((long)(x) * 0l)) : (int *)8))
    // If x is an integer constant expression, (void *)((long)(x)*0l) is a null pointer constant
    // so the ternary has type int* (deref size 4); otherwise void* (GNU sizeof(void) == 1).
    if (deref == 1u && is_align == 0u && p < e) {
        uint qm = e, col = e;
        int dp = 0, db = 0, dc = 0;
        for (uint t = p; t < e; t++) {
            uchar tk = E->tok_kind[t];
            if (tk == (uchar)TK_LPAREN) dp++;
            else if (tk == (uchar)TK_RPAREN && dp > 0) dp--;
            else if (tk == (uchar)TK_LBRACK) db++;
            else if (tk == (uchar)TK_RBRACK && db > 0) db--;
            else if (tk == (uchar)TK_LBRACE) dc++;
            else if (tk == (uchar)TK_RBRACE && dc > 0) dc--;
            else if (dp == 0 && db == 0 && dc == 0) {
                if (tk == (uchar)TK_QUEST && qm == e) qm = t;
                else if (tk == (uchar)TK_COLON && qm < e && col == e) { col = t; break; }
            }
        }
        if (qm < e && col < e) {
            // Check true arm ((void *)((long)(x) * 0l))
            uint ts = qm + 1u, te = col;
            while (ts < te && E->tok_kind[ts] == (uchar)TK_LPAREN && cg_find_match(E, ts) == te - 1u) { ts++; te--; }
            if (ts + 3u < te && E->tok_kind[ts] == (uchar)TK_LPAREN &&
                E->tok_kind[ts + 1u] == (uchar)TK_VOID && E->tok_kind[ts + 2u] == (uchar)TK_STAR &&
                E->tok_kind[ts + 3u] == (uchar)TK_RPAREN) {
                uint xs = ts + 4u, xe = te;
                ulong dummy = 0UL; uint okc = 0u;
                cg_obj_const_u64_leaf(E, xs, xe, &dummy, &okc);
                *out_ok = 1u;
                return okc ? 4UL : 1UL;
            }
        }
    }
    if (E->tok_kind[p] == (uchar)TK_STR && deref == 0u) {
        uint total = 0u;
        uint q = p;
        while (q < e && E->tok_kind[q] == (uchar)TK_STR) {
            uint wn = 0u;
            decl_decode_str_token(E->src, E->tok_off[q], E->tok_len[q], (device uchar*)0, 0xFFFFFFFFu, &wn);
            total += wn;
            q++;
        }
        *out_ok = 1u;
        return is_align ? 1UL : (ulong)(total + 1u);
    }
    // Peel nested '(' around primary identifier: e.g. (FOLD_MAP_1)[0]
    uint base_end = e;
    uint post = e;
    if (E->tok_kind[p] == (uchar)TK_LPAREN) {
        uint m = cg_find_match(E, p);
        if (m > p && m < e) {
            p++;
            base_end = m;
            post = m + 1u;
            while (p < base_end && E->tok_kind[p] == (uchar)TK_LPAREN && cg_find_match(E, p) == base_end - 1u) {
                p++; base_end--;
            }
        }
    }
    uint tid = 0xFFFFFFFFu;
    if (p < base_end && E->tok_kind[p] == (uchar)TK_IDENT) {
        uint off = E->tok_off[p], len = E->tok_len[p];
        ulong h = decl_hash_src(E->src, off, len);
        int li = cg_find_local_name(E, off, len);
        if (li >= 0) {
            tid = cg_locals(E)[li].tid;
        } else {
            int si = tu_find_sym(E->syms, E->sym_hash, E->hash_cap, h, E->src, off, len);
            if (si >= 0) tid = E->syms[si].type_id;
        }
        if (post == e) post = p + 1u;
    } else if (p < base_end && E->tok_kind[p] == (uchar)TK_INT) {
        ushort fl = E->tok_flags[p];
        tid = ((fl & ((ushort)TF_LONG | (ushort)TF_LLONG)) != 0u) ? TID_I64 : TID_I32;
        if (post == e) post = p + 1u;
    } else if (p < base_end && E->tok_kind[p] == (uchar)TK_CHAR) {
        tid = TID_I32;
        if (post == e) post = p + 1u;
    } else if (p < base_end && E->tok_kind[p] == (uchar)TK_FLOAT) {
        ushort fl = E->tok_flags[p];
        tid = ((fl & (ushort)TF_FLOAT32) != 0u) ? TID_F32 : TID_F64;
        if (post == e) post = p + 1u;
    }
    if (tid == 0xFFFFFFFFu) return 0UL;
    // If we peeled a parenthesized postfix expression, the leading
    // identifier's own type is NOT the type of the parenthesized group when
    // the inner range carries member/index operators: '(p->arr)[i]' has type
    // element-of-arr, not element-of-p. Walk the inner chain first so the
    // trailing '[...]' indexes the expression's real type. Without this,
    // sizeof((pool->busy_hash)[0]) folded to sizeof(*pool) (the pointer's
    // base), making kernel ARRAY_SIZE(HASH_BITS(pool->busy_hash)) fold to 0
    // and hash_min() emit an unmasked 64-bit bucket index that crashed
    // find_worker_executing_work() at QEMU boot.
    if (base_end < e && E->tok_kind[p] == (uchar)TK_IDENT) {
        uint w = p + 1u;
        while (w < base_end) {
            uchar wk = E->tok_kind[w];
            if (wk == (uchar)TK_DOT || wk == (uchar)TK_ARROW) {
                if (wk == (uchar)TK_ARROW) {
                    TypeRec tr2 = cg_trec(E, tid);
                    if (tr2.kind != TY_PTR && tr2.kind != TY_ARRAY) return 0UL;
                    tid = tr2.base;
                }
                w++;
                if (w >= base_end || E->tok_kind[w] != (uchar)TK_IDENT) return 0UL;
                uint mo2 = E->tok_off[w], ml2 = E->tok_len[w];
                ulong mh2 = decl_hash_src(E->src, mo2, ml2);
                uint foff2 = 0u;
                FieldRec fr2;
                if (cg_find_field(E, tid, mh2, mo2, ml2, &foff2, &fr2) == 0u) return 0UL;
                tid = fr2.type_id;
                w++;
                continue;
            }
            if (wk == (uchar)TK_LBRACK) {
                uint bm2 = cg_find_match(E, w);
                if (bm2 <= w || bm2 >= base_end) return 0UL;
                TypeRec tr2 = cg_trec(E, tid);
                if (tr2.kind != TY_ARRAY && tr2.kind != TY_PTR) return 0UL;
                tid = tr2.base;
                w = bm2 + 1u;
                continue;
            }
            // Unmodeled token inside the peeled parens (arith, casts, calls,
            // nested parens...): abandon the fast path; the callers fall back
            // to runtime codegen, which computes sizeof correctly.
            return 0UL;
        }
    }
    uint q = post;
    while (q < e) {
        uchar qk = E->tok_kind[q];
        if (qk == (uchar)TK_LBRACK) {
            uint m = cg_find_match(E, q);
            if (m <= q || m >= e) return 0UL;
            TypeRec tr = cg_trec(E, tid);
            if (tr.kind != TY_ARRAY && tr.kind != TY_PTR) return 0UL;
            tid = tr.base;
            q = m + 1u;
            continue;
        }
        if (qk == (uchar)TK_DOT || qk == (uchar)TK_ARROW) {
            if (qk == (uchar)TK_ARROW) {
                TypeRec tr = cg_trec(E, tid);
                if (tr.kind != TY_PTR && tr.kind != TY_ARRAY) return 0UL;
                tid = tr.base;
            }
            q++;
            if (q >= e || E->tok_kind[q] != (uchar)TK_IDENT) return 0UL;
            uint mo = E->tok_off[q], ml = E->tok_len[q];
            ulong mh = decl_hash_src(E->src, mo, ml);
            uint foff = 0u;
            FieldRec fr;
            if (cg_find_field(E, tid, mh, mo, ml, &foff, &fr) == 0u) return 0UL;
            tid = fr.type_id;
            q++;
            continue;
        }
        break;
    }
    while (deref > 0u) {
        TypeRec tr = cg_trec(E, tid);
        if (tr.kind != TY_PTR && tr.kind != TY_ARRAY) return 0UL;
        tid = tr.base;
        deref--;
    }
    *out_ok = 1u;
    return is_align ? (ulong)cg_talign(E, tid) : (ulong)cg_tsize(E, tid);
}

inline CgCVal cg_eval_const_cval(device CgEnv* E, uint start, uint end) {
    int vsp = 0, osp = 0;
    uint pos = start;
    if (end > E->body_end + 1u) end = E->body_end + 1u;
    uint expect_operand = 1u;
    uint failed = 0u;
    uint guard = 0u;
    CgCVal zero = cg_cval_bad();
    while (pos < end && guard < 2048u && !failed) {
        guard++;
        uchar k = E->tok_kind[pos];
        if (expect_operand) {
            if (k == (uchar)TK_INT) {
                ulong val = E->tok_val[pos];
                uint lw = 4u, lu = 0u;
                cg_classify_int_literal(E, pos, val, &lw, &lu);
                if (vsp >= 48) { failed = 1u; break; }
                E->fv[vsp++] = cg_cval_int(val, lw, lu);
                pos++; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_CHAR) {
                if (vsp >= 48) { failed = 1u; break; }
                E->fv[vsp++] = cg_cval_int(E->tok_val[pos], 4u, 0u);
                pos++; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_FLOAT) {
                ulong bits = E->tok_val[pos];
                ushort fl = E->tok_flags[pos];
                CgCVal cv;
                cv.is_float = 1u; cv.is_unsigned = 0u; cv.ok = 1u;
                if ((fl & (ushort)TF_FLOAT32) != 0u) {
                    cv.u = (ulong)f64_bits_to_f32_bits(bits);
                    cv.width = 4u;
                } else {
                    cv.u = bits;
                    cv.width = 8u;
                }
                if (vsp >= 48) { failed = 1u; break; }
                E->fv[vsp++] = cv;
                pos++; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_BUILTIN_OBJ_SIZE ||
                (k == (uchar)TK_IDENT && cg_is_dyn_obj_size_tok(E, pos) != 0u)) {
                uint p = pos + 1u;
                if (p >= end || E->tok_kind[p] != (uchar)TK_LPAREN) { failed = 1u; break; }
                uint rp = cg_find_match(E, p);
                if (rp <= p || rp >= end) { failed = 1u; break; }
                uint comma = rp;
                int dp2 = 0, db2 = 0, dc2 = 0;
                for (uint q = p + 1u; q < rp; q++) {
                    uchar qk = E->tok_kind[q];
                    if (qk == (uchar)TK_LPAREN) dp2++;
                    else if (qk == (uchar)TK_RPAREN && dp2 > 0) dp2--;
                    else if (qk == (uchar)TK_LBRACK) db2++;
                    else if (qk == (uchar)TK_RBRACK && db2 > 0) db2--;
                    else if (qk == (uchar)TK_LBRACE) dc2++;
                    else if (qk == (uchar)TK_RBRACE && dc2 > 0) dc2--;
                    else if (qk == (uchar)TK_COMMA && dp2 == 0 && db2 == 0 && dc2 == 0) { comma = q; break; }
                }
                if (comma >= rp) { failed = 1u; break; }
                ulong mode_v = 0UL;
                uint mode_ok = 0u;
                cg_obj_const_u64_leaf(E, comma + 1u, rp, &mode_v, &mode_ok);
                if (mode_ok == 0u) mode_v = 0UL;
                ulong osz = cg_eval_object_size(E, p + 1u, comma, mode_v);
                if (vsp >= 48) { failed = 1u; break; }
                E->fv[vsp++] = cg_cval_int(osz, 8u, 1u);
                pos = rp + 1u; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_IDENT) {
                uint off = E->tok_off[pos], len = E->tok_len[pos];
                int li = cg_find_local_name(E, off, len);
                if (li >= 0 && (cg_locals(E)[li].flags & CG_LF_ENUMVAL) != 0u) {
                    if (vsp >= 48) { failed = 1u; break; }
                    E->fv[vsp++] = cg_cval_int((ulong)(long)cg_locals(E)[li].off, 4u, 0u);
                    pos++; expect_operand = 0u; continue;
                }
                if (li >= 0 && cg_locals(E)[li].const_ok == 1u) {
                    if (vsp >= 48) { failed = 1u; break; }
                    uint ctid = cg_locals(E)[li].tid;
                    uint cw = (cg_tsize(E, ctid) <= 4u) ? 4u : 8u;
                    E->fv[vsp++] = cg_cval_int(cg_locals(E)[li].const_val, cw,
                                               cg_is_unsigned_tid(E, ctid));
                    pos++; expect_operand = 0u; continue;
                }
                ulong h = decl_hash_src(E->src, off, len);
                int si = tu_find_sym(E->syms, E->sym_hash, E->hash_cap, h, E->src, off, len);
                if (si >= 0 && E->syms[si].kind == (uchar)SYM_ENUMVAL) {
                    uint ew = 4u, eu = 0u;
                    uint etid = E->syms[si].type_id;
                    if (etid < E->num_shared_types) {
                        TypeRec et = E->types[etid];
                        if (et.size == 8u) ew = 8u;
                        eu = et.is_unsigned;
                    }
                    if (vsp >= 48) { failed = 1u; break; }
                    E->fv[vsp++] = cg_cval_int((ulong)E->syms[si].val, ew, eu);
                    pos++; expect_operand = 0u; continue;
                }
                failed = 1u; break;
            }
            if (k == (uchar)TK_LPAREN) {
                if (cg_looks_like_type_start(E, pos + 1u) != 0u) {
                    uint ep = pos + 1u;
                    uint tid = cg_parse_type_name_leaf(E, pos + 1u, end, &ep);
                    if (E->fatal || tid == 0xFFFFFFFFu) { failed = 1u; break; }
                    if (ep < end && E->tok_kind[ep] == (uchar)TK_RPAREN) ep++;
                    if (osp >= 48) { failed = 1u; break; }
                    CgCOp op; op.kind = CGO_CAST; op.unary = 1u; op.pad = 0u;
                    op.prec = 13; op.width = tid; op.is_unsigned = 0u; op.a = zero; op.b = zero;
                    E->fop[osp++] = op;
                    pos = ep; expect_operand = 1u; continue;
                }
                if (osp >= 48) { failed = 1u; break; }
                CgCOp op; op.kind = CGO_LPAREN; op.unary = 0u; op.pad = 0u;
                op.prec = 0; op.width = 0u; op.is_unsigned = 0u; op.a = zero; op.b = zero;
                E->fop[osp++] = op;
                pos++; expect_operand = 1u; continue;
            }
            if (k == (uchar)TK_PLUS || k == (uchar)TK_MINUS ||
                k == (uchar)TK_TILDE || k == (uchar)TK_BANG) {
                if (osp >= 48) { failed = 1u; break; }
                CgCOp op; op.kind = k; op.unary = 1u; op.pad = 0u;
                op.prec = 13; op.width = 0u; op.is_unsigned = 0u; op.a = zero; op.b = zero;
                E->fop[osp++] = op;
                pos++; expect_operand = 1u; continue;
            }
            if (k == (uchar)TK_SIZEOF || k == (uchar)TK_ALIGNOF) {
                uint is_align = (k == (uchar)TK_ALIGNOF) ? 1u : 0u;
                uint p = pos + 1u;
                ulong result = 0UL;
                if (E->tok_kind[p] == (uchar)TK_LPAREN && cg_looks_like_type_start(E, p + 1u) != 0u) {
                    uint ep = p + 1u;
                    uint tid = cg_parse_type_name_leaf(E, p + 1u, end, &ep);
                    if (E->fatal || tid == 0xFFFFFFFFu) { failed = 1u; break; }
                    if (ep < end && E->tok_kind[ep] == (uchar)TK_RPAREN) ep++;
                    p = ep;
                    result = is_align ? (ulong)cg_talign(E, tid) : (ulong)cg_tsize(E, tid);
                } else if (E->tok_kind[p] == (uchar)TK_LPAREN) {
                    uint m = cg_find_match(E, p);
                    if (m <= p || m >= end) { failed = 1u; break; }
                    uint ok_sz = 0u;
                    result = cg_sizeof_const_expr_range(E, p + 1u, m, is_align, &ok_sz);
                    if (ok_sz == 0u) {
                        uint etid = cg_typeof_expr_leaf(E, p + 1u, m);
                        if (etid != 0xFFFFFFFFu && cg_tid_valid(E, etid)) {
                            result = is_align ? (ulong)cg_talign(E, etid) : (ulong)cg_tsize(E, etid);
                            ok_sz = 1u;
                        }
                    }
                    if (ok_sz == 0u) { failed = 1u; break; }
                    p = m + 1u;
                } else {
                    uint q = p;
                    while (q < end && E->tok_kind[q] == (uchar)TK_STAR) q++;
                    if (q < end) q++;
                    while (q < end && (E->tok_kind[q] == (uchar)TK_LBRACK || E->tok_kind[q] == (uchar)TK_DOT || E->tok_kind[q] == (uchar)TK_ARROW)) {
                        if (E->tok_kind[q] == (uchar)TK_LBRACK) {
                            uint m = cg_find_match(E, q);
                            if (m <= q || m >= end) break;
                            q = m + 1u;
                        } else {
                            q += 2u;
                        }
                    }
                    uint ok_sz = 0u;
                    result = cg_sizeof_const_expr_range(E, p, q, is_align, &ok_sz);
                    if (ok_sz == 0u) {
                        uint etid = cg_typeof_expr_leaf(E, p, q);
                        if (etid != 0xFFFFFFFFu && cg_tid_valid(E, etid)) {
                            result = is_align ? (ulong)cg_talign(E, etid) : (ulong)cg_tsize(E, etid);
                            ok_sz = 1u;
                        }
                    }
                    if (ok_sz == 0u) { failed = 1u; break; }
                    p = q;
                }
                if (vsp >= 48) { failed = 1u; break; }
                E->fv[vsp++] = cg_cval_int(result, 8u, 1u);
                pos = p; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_BUILTIN_CONSTANT_P) {
                uint p = pos + 1u;
                if (p >= end || E->tok_kind[p] != (uchar)TK_LPAREN) { failed = 1u; break; }
                uint m = cg_find_match(E, p);
                if (m <= p || m >= end) { failed = 1u; break; }
                ulong dummy = 0UL; uint okc = 0u;
                if (p + 1u < m && E->tok_kind[p + 1u] == (uchar)TK_STR && p + 2u == m) okc = 1u;
                else cg_simple_const_range(E, p + 1u, m, &dummy, &okc);
                if (vsp >= 48) { failed = 1u; break; }
                E->fv[vsp++] = cg_cval_int(okc ? 1UL : 0UL, 4u, 0u);
                pos = m + 1u; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_BUILTIN_TYPES_COMPAT) {
                uint p = pos + 1u;
                if (p >= end || E->tok_kind[p] != (uchar)TK_LPAREN) { failed = 1u; break; }
                uint m = cg_find_match(E, p);
                if (m <= p || m >= end) { failed = 1u; break; }
                uint comma = m;
                int dp = 0, db = 0;
                for (uint q = p + 1u; q < m; q++) {
                    uchar qk = E->tok_kind[q];
                    if (qk == (uchar)TK_LPAREN) dp++;
                    else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
                    else if (qk == (uchar)TK_LBRACK) db++;
                    else if (qk == (uchar)TK_RBRACK && db > 0) db--;
                    else if (qk == (uchar)TK_COMMA && dp == 0 && db == 0) { comma = q; break; }
                }
                if (comma >= m) { failed = 1u; break; }
                uint ep1 = p + 1u, ep2 = comma + 1u;
                uint t1 = cg_parse_type_name_leaf(E, p + 1u, comma, &ep1);
                uint t2 = cg_parse_type_name_leaf(E, comma + 1u, m, &ep2);
                if (E->fatal || t1 == 0xFFFFFFFFu || t2 == 0xFFFFFFFFu) { failed = 1u; break; }
                uint eq = cg_types_compatible(E, t1, t2);
                if (vsp >= 48) { failed = 1u; break; }
                E->fv[vsp++] = cg_cval_int((ulong)eq, 4u, 0u);
                pos = m + 1u; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_BUILTIN_CLZ || k == (uchar)TK_BUILTIN_CLZLL ||
                k == (uchar)TK_BUILTIN_CTZ || k == (uchar)TK_BUILTIN_CTZLL ||
                k == (uchar)TK_BUILTIN_POPCOUNT || k == (uchar)TK_BUILTIN_POPCOUNTLL ||
                k == (uchar)TK_BUILTIN_FFS || k == (uchar)TK_BUILTIN_FFSLL) {
                uint p = pos + 1u;
                if (p >= end || E->tok_kind[p] != (uchar)TK_LPAREN) { failed = 1u; break; }
                uint m = cg_find_match(E, p);
                if (m <= p || m >= end) { failed = 1u; break; }
                ulong arg = 0UL; uint aok = 0u;
                cg_simple_const_range(E, p + 1u, m, &arg, &aok);
                if (aok == 0u) { failed = 1u; break; }
                int is64 = (k == (uchar)TK_BUILTIN_CLZLL || k == (uchar)TK_BUILTIN_CTZLL ||
                            k == (uchar)TK_BUILTIN_POPCOUNTLL || k == (uchar)TK_BUILTIN_FFSLL) ? 1 : 0;
                uint x32 = (uint)(arg & 0xFFFFFFFFUL);
                ulong x64 = arg;
                uint bits = is64 ? 64u : 32u;
                ulong res = 0UL;
                if (k == (uchar)TK_BUILTIN_CLZ || k == (uchar)TK_BUILTIN_CLZLL) {
                    if (is64) res = (x64 == 0UL) ? 64UL : (ulong)clz(x64);
                    else res = (x32 == 0u) ? 32UL : (ulong)clz(x32);
                } else if (k == (uchar)TK_BUILTIN_CTZ || k == (uchar)TK_BUILTIN_CTZLL) {
                    if (is64) res = (x64 == 0UL) ? 64UL : (ulong)ctz(x64);
                    else res = (x32 == 0u) ? 32UL : (ulong)ctz(x32);
                } else if (k == (uchar)TK_BUILTIN_POPCOUNT || k == (uchar)TK_BUILTIN_POPCOUNTLL) {
                    res = is64 ? (ulong)popcount(x64) : (ulong)popcount(x32);
                } else {
                    if (is64) res = (x64 == 0UL) ? 0UL : ((ulong)ctz(x64) + 1UL);
                    else res = (x32 == 0u) ? 0UL : ((ulong)ctz(x32) + 1UL);
                }
                (void)bits;
                if (vsp >= 48) { failed = 1u; break; }
                E->fv[vsp++] = cg_cval_int(res, 4u, 0u);
                pos = m + 1u; expect_operand = 0u; continue;
            }
            if (k == (uchar)TK_BUILTIN_OFFSETOF) {
                uint p = pos + 1u;
                if (E->tok_kind[p] != (uchar)TK_LPAREN) { failed = 1u; break; }
                uint ep = p + 1u;
                uint tid = cg_parse_type_name_leaf(E, p + 1u, end, &ep);
                if (E->fatal || tid == 0xFFFFFFFFu) { failed = 1u; break; }
                if (ep >= end || E->tok_kind[ep] != (uchar)TK_COMMA) { failed = 1u; break; }
                uint q = ep + 1u;
                uint cur_tid = tid;
                ulong off_total = 0UL;
                uint okof = 1u;
                while (q < end) {
                    uchar qk = E->tok_kind[q];
                    if (qk == (uchar)TK_RPAREN) { q++; break; }
                    if (qk == (uchar)TK_DOT || qk == (uchar)TK_IDENT) {
                        if (qk == (uchar)TK_DOT) {
                            q++;
                            if (q >= end || E->tok_kind[q] != (uchar)TK_IDENT) { okof = 0u; break; }
                        }
                        uint no = E->tok_off[q], nl = E->tok_len[q];
                        ulong nh = decl_hash_src(E->src, no, nl);
                        uint foff = 0u;
                        FieldRec fr;
                        if (cg_find_field(E, cur_tid, nh, no, nl, &foff, &fr) == 0u) { okof = 0u; break; }
                        off_total += (ulong)foff;
                        cur_tid = fr.type_id;
                        q++; continue;
                    }
                    if (qk == (uchar)TK_LBRACK) {
                        q++;
                        uint bstart = q;
                        while (q < end && E->tok_kind[q] != (uchar)TK_RBRACK) q++;
                        ulong idx = 0UL; uint iok = 0u;
                        cg_simple_const_range(E, bstart, q, &idx, &iok);
                        if (iok == 0u) { okof = 0u; break; }
                        if (q < end) q++;
                        TypeRec ct = cg_trec(E, cur_tid);
                        if (ct.kind == TY_ARRAY || ct.kind == TY_PTR) {
                            off_total += idx * (ulong)cg_tsize(E, ct.base);
                            cur_tid = ct.base;
                        }
                        continue;
                    }
                    okof = 0u; break;
                }
                if (okof == 0u) { failed = 1u; break; }
                if (vsp >= 48) { failed = 1u; break; }
                E->fv[vsp++] = cg_cval_int(off_total, 8u, 1u);
                pos = q; expect_operand = 0u; continue;
            }
            failed = 1u; break;
        } else {
            if (k == (uchar)TK_RPAREN) {
                bool found = false;
                for (int i = osp - 1; i >= 0; i--) {
                    if (E->fop[i].kind == CGO_LPAREN) { found = true; break; }
                    if (E->fop[i].kind == CGO_QUESTION) break;
                }
                if (!found) break;
                while (osp > 0 && E->fop[osp - 1].kind != CGO_LPAREN) {
                    CgCOp op = E->fop[--osp];
                    if (vsp < 1) { failed = 1u; break; }
                    CgCVal v = E->fv[--vsp];
                    if (op.kind == CGO_CAST) E->fv[vsp++] = cg_cval_cast_to_type(E, v, op.width);
                    else if (op.unary) E->fv[vsp++] = cg_cval_unary(op.kind, v);
                    else {
                        if (vsp < 1) { failed = 1u; break; }
                        CgCVal a = E->fv[--vsp];
                        E->fv[vsp++] = cg_cval_binary(op.kind, a, v);
                    }
                }
                if (failed) break;
                if (osp > 0 && E->fop[osp - 1].kind == CGO_LPAREN) osp--;
                pos++; continue;
            }
            if (k == (uchar)TK_COLON) {
                // Only handle ':' if there is a matching CGO_QUESTION above any CGO_LPAREN.
                int has_q = 0;
                for (int oi = osp - 1; oi >= 0; oi--) {
                    if (E->fop[oi].kind == CGO_LPAREN) break;
                    if (E->fop[oi].kind == CGO_QUESTION) { has_q = 1; break; }
                }
                if (!has_q) break;
                while (osp > 0) {
                    uchar top = E->fop[osp - 1].kind;
                    if (top == CGO_LPAREN || top == CGO_QUESTION) break;
                    CgCOp op = E->fop[--osp];
                    if (vsp < 1) { failed = 1u; break; }
                    CgCVal v = E->fv[--vsp];
                    if (op.kind == CGO_CAST) E->fv[vsp++] = cg_cval_cast_to_type(E, v, op.width);
                    else if (op.unary) E->fv[vsp++] = cg_cval_unary(op.kind, v);
                    else {
                        if (vsp < 1) { failed = 1u; break; }
                        CgCVal a = E->fv[--vsp];
                        E->fv[vsp++] = cg_cval_binary(op.kind, a, v);
                    }
                }
                if (failed || osp <= 0 || E->fop[osp - 1].kind != CGO_QUESTION) { failed = 1u; break; }
                osp--; // pop CGO_QUESTION; true-branch value stays on top of E->fv
                // Short-circuit: skip untaken false branch to end of conditional-expression.
                pos++;
                int dp = 0, db = 0, dc = 0, dq = 0;
                while (pos < end) {
                    uchar sk = E->tok_kind[pos];
                    if (sk == (uchar)TK_LPAREN) dp++;
                    else if (sk == (uchar)TK_RPAREN) { if (dp > 0) dp--; else break; }
                    else if (sk == (uchar)TK_LBRACK) db++;
                    else if (sk == (uchar)TK_RBRACK) { if (db > 0) db--; else break; }
                    else if (sk == (uchar)TK_LBRACE) dc++;
                    else if (sk == (uchar)TK_RBRACE) { if (dc > 0) dc--; else break; }
                    else if (dp == 0 && db == 0 && dc == 0) {
                        if (sk == (uchar)TK_QUEST) dq++;
                        else if (sk == (uchar)TK_COLON) { if (dq > 0) dq--; else break; }
                        else if (sk == (uchar)TK_SEMI || sk == (uchar)TK_COMMA ||
                                 sk == (uchar)TK_ASSIGN || sk == (uchar)TK_EOF) break;
                    }
                    pos++;
                }
                expect_operand = 0u;
                continue;
            }
            if (k == (uchar)TK_RBRACK || k == (uchar)TK_RBRACE || k == (uchar)TK_SEMI ||
                k == (uchar)TK_COMMA || k == (uchar)TK_ASSIGN ||
                k == (uchar)TK_EOF) break;
            if (k == (uchar)TK_QUEST) {
                while (osp > 0) {
                    uchar top = E->fop[osp - 1].kind;
                    if (top == CGO_LPAREN || top == CGO_QUESTION) break;
                    if (E->fop[osp - 1].prec > 2) {
                        CgCOp op = E->fop[--osp];
                        if (vsp < 1) { failed = 1u; break; }
                        CgCVal v = E->fv[--vsp];
                        if (op.kind == CGO_CAST) E->fv[vsp++] = cg_cval_cast_to_type(E, v, op.width);
                        else if (op.unary) E->fv[vsp++] = cg_cval_unary(op.kind, v);
                        else {
                            if (vsp < 1) { failed = 1u; break; }
                            CgCVal a = E->fv[--vsp];
                            E->fv[vsp++] = cg_cval_binary(op.kind, a, v);
                        }
                    } else break;
                }
                if (failed) break;
                if (vsp < 1) { failed = 1u; break; }
                CgCVal cond = E->fv[--vsp];
                bool cond_true = cond.is_float ? ((cond.u & 0x7FFFFFFFFFFFFFFFUL) != 0UL)
                                               : (cg_cval_bits(cond) != 0UL);
                if (!cond_true) {
                    // Short-circuit: skip untaken true branch to its matching ':'.
                    pos++;
                    int dp = 0, db = 0, dc = 0, dq = 0;
                    while (pos < end) {
                        uchar sk = E->tok_kind[pos];
                        if (sk == (uchar)TK_LPAREN) dp++;
                        else if (sk == (uchar)TK_RPAREN && dp > 0) dp--;
                        else if (sk == (uchar)TK_LBRACK) db++;
                        else if (sk == (uchar)TK_RBRACK && db > 0) db--;
                        else if (sk == (uchar)TK_LBRACE) dc++;
                        else if (sk == (uchar)TK_RBRACE && dc > 0) dc--;
                        else if (dp == 0 && db == 0 && dc == 0) {
                            if (sk == (uchar)TK_QUEST) dq++;
                            else if (sk == (uchar)TK_COLON) { if (dq > 0) dq--; else break; }
                        }
                        pos++;
                    }
                    if (pos >= end || E->tok_kind[pos] != (uchar)TK_COLON) { failed = 1u; break; }
                    pos++; // past ':'
                    expect_operand = 1u;
                    continue;
                }
                if (osp >= 48) { failed = 1u; break; }
                CgCOp op; op.kind = CGO_QUESTION; op.unary = 0u; op.pad = 0u;
                op.prec = 2; op.width = 0u; op.is_unsigned = 0u; op.a = cond; op.b = zero;
                E->fop[osp++] = op;
                pos++; expect_operand = 1u; continue;
            }
            int prec = cg_tok_bin_prec(k);
            if (prec <= 0 || k == (uchar)TK_COMMA) break;
            while (osp > 0) {
                uchar top = E->fop[osp - 1].kind;
                if (top == CGO_LPAREN) break;
                int tp = E->fop[osp - 1].prec;
                if (tp >= prec) {
                    CgCOp op = E->fop[--osp];
                    if (vsp < 1) { failed = 1u; break; }
                    CgCVal v = E->fv[--vsp];
                    if (op.kind == CGO_CAST) E->fv[vsp++] = cg_cval_cast_to_type(E, v, op.width);
                    else if (op.unary) E->fv[vsp++] = cg_cval_unary(op.kind, v);
                    else {
                        if (vsp < 1) { failed = 1u; break; }
                        CgCVal a = E->fv[--vsp];
                        E->fv[vsp++] = cg_cval_binary(op.kind, a, v);
                    }
                } else break;
            }
            if (failed) break;
            if (osp >= 48) { failed = 1u; break; }
            CgCOp op; op.kind = k; op.unary = 0u; op.pad = 0u;
            op.prec = prec; op.width = 0u; op.is_unsigned = 0u; op.a = zero; op.b = zero;
            E->fop[osp++] = op;
            pos++; expect_operand = 1u; continue;
        }
    }
    if (!failed) {
        while (osp > 0) {
            uchar top = E->fop[osp - 1].kind;
            if (top == CGO_LPAREN || top == CGO_QUESTION) { failed = 1u; break; }
            CgCOp op = E->fop[--osp];
            if (op.kind == CGO_QUESTION) { failed = 1u; break; }
            if (vsp < 1) { failed = 1u; break; }
            CgCVal v = E->fv[--vsp];
            if (op.kind == CGO_CAST) E->fv[vsp++] = cg_cval_cast_to_type(E, v, op.width);
            else if (op.unary) E->fv[vsp++] = cg_cval_unary(op.kind, v);
            else {
                if (vsp < 1) { failed = 1u; break; }
                CgCVal a = E->fv[--vsp];
                E->fv[vsp++] = cg_cval_binary(op.kind, a, v);
            }
        }
    }
    if (failed || vsp <= 0 || !E->fv[vsp - 1].ok) {
        return cg_cval_bad();
    }
    return E->fv[vsp - 1];
}

inline void cg_eval_const_range(device CgEnv* E, uint start, uint end,
                                thread ulong* out_val, thread uint* out_ok)
{
    CgCVal r = cg_eval_const_cval(E, start, end);
    if (!r.ok) { *out_ok = 0u; *out_val = 0UL; return; }
    if (r.is_float) {
        if (r.width <= 4u) *out_val = f32_bits_to_f64_bits((uint)(r.u & 0xFFFFFFFFUL));
        else *out_val = r.u;
    } else {
        *out_val = cg_cval_bits(r);
    }
    *out_ok = 1u;
}

// ============================================================
// Frame stack push/pop
// ============================================================
inline uint cg_sp_get(device CgEnv* E) { return ((device CgScratch*)E)->sp; }
inline void cg_sp_set(device CgEnv* E, uint v) { ((device CgScratch*)E)->sp = v; }
inline device CgFrame* cg_top(device CgEnv* E) {
    device CgScratch* S = (device CgScratch*)E;
    return &S->frames[S->sp - 1u];
}
inline uint cg_push(device CgEnv* E, uchar kind) {
    device CgScratch* S = (device CgScratch*)E;
    if (S->sp >= (uint)CG_MAX_FRAMES) { cg_set_overflow(E, CG_OVF_SCRATCH); return 0xFFFFFFFFu; }
    uint idx = S->sp++;
    CgFrame* F = &S->frames[idx];
    F->kind = kind; F->state = 0u; F->flags = 0u;
    F->a = 0u; F->b = 0u; F->c = 0u; F->d = 0u;
    F->e = 0u; F->f = 0u; F->g = 0u; F->h = 0u;
    F->l0 = 0; F->l1 = 0;
    F->v0 = cg_make_void_val();
    F->v1 = cg_make_void_val();
    F->k0 = 0u; F->k1 = 0u; F->k2 = 0u; F->k3 = 0u;
    return idx;
}
inline void cg_pop(device CgEnv* E) {
    device CgScratch* S = (device CgScratch*)E;
    if (S->sp > 0u) S->sp--;
}
inline void cg_return_val(device CgEnv* E, CgVal v) {
    E->ret_val = v;
    cg_pop(E);
}

// ============================================================
// Builtin emission helpers (leaf, non-recursive)
// ============================================================
inline CgVal cg_emit_bswap(device CgEnv* E, uchar tok, CgVal v) {
    if (tok == (uchar)TK_BUILTIN_BSWAP16) {
        CgVal rv = cg_convert(E, v, TID_U32);
        cg_load_x(E, (uchar)A64_X0, rv.slot, TID_U32);
        cg_op(E, (uchar)A64_IR_REV16_32, (uchar)A64_X0, (uchar)A64_X0, 0, 0, 0);
        cg_op(E, (uchar)A64_IR_UXTH32, (uchar)A64_X0, (uchar)A64_X0, 0, 0, 0);
        CgVal res = cg_new_scalar_val(E, TID_U16);
        cg_store_x(E, (uchar)A64_X0, res.slot, TID_U16);
        return res;
    }
    if (tok == (uchar)TK_BUILTIN_BSWAP32) {
        CgVal rv = cg_convert(E, v, TID_U32);
        cg_load_x(E, (uchar)A64_X0, rv.slot, TID_U32);
        cg_op(E, (uchar)A64_IR_REV32, (uchar)A64_X0, (uchar)A64_X0, 0, 0, 0);
        CgVal res = cg_new_scalar_val(E, TID_U32);
        cg_store_x(E, (uchar)A64_X0, res.slot, TID_U32);
        return res;
    }
    CgVal rv = cg_convert(E, v, TID_U64);
    cg_load_x(E, (uchar)A64_X0, rv.slot, TID_U64);
    cg_op(E, (uchar)A64_IR_REV64, (uchar)A64_X0, (uchar)A64_X0, 0, 0, 0);
    CgVal res = cg_new_scalar_val(E, TID_U64);
    cg_store_x(E, (uchar)A64_X0, res.slot, TID_U64);
    return res;
}
inline CgVal cg_emit_clzctz(device CgEnv* E, uchar tok, CgVal v) {
    uint is_ffs = (tok == (uchar)TK_BUILTIN_FFS || tok == (uchar)TK_BUILTIN_FFSLL) ? 1u : 0u;
    uint is64 = (tok == (uchar)TK_BUILTIN_CLZLL || tok == (uchar)TK_BUILTIN_CTZLL ||
                 tok == (uchar)TK_BUILTIN_FFSLL) ? 1u : 0u;
    uint is_ctz = (tok == (uchar)TK_BUILTIN_CTZ || tok == (uchar)TK_BUILTIN_CTZLL || is_ffs != 0u) ? 1u : 0u;
    uint t = is64 ? TID_U64 : TID_U32;
    CgVal rv = cg_convert(E, v, t);
    cg_load_x(E, (uchar)A64_X0, rv.slot, t);
    if (is_ffs != 0u) {
        uint l_zero = cg_new_label(E);
        uint l_done = cg_new_label(E);
        cg_op(E, (uchar)(is64 ? A64_IR_CBZ64 : A64_IR_CBZ32), (uchar)A64_X0, 0, 0, l_zero, 0);
        cg_op(E, (uchar)(is64 ? A64_IR_RBIT64 : A64_IR_RBIT32), (uchar)A64_X0, (uchar)A64_X0, 0, 0, 0);
        cg_op(E, (uchar)(is64 ? A64_IR_CLZ64 : A64_IR_CLZ32), (uchar)A64_X0, (uchar)A64_X0, 0, 0, 0);
        cg_add_imm32(E, (uchar)A64_X0, (uchar)A64_X0, 1);
        cg_branch(E, l_done);
        cg_label_op(E, l_zero);
        cg_mov_imm32(E, (uchar)A64_X0, 0u);
        cg_label_op(E, l_done);
        CgVal res = cg_new_scalar_val(E, TID_I32);
        cg_store_x(E, (uchar)A64_X0, res.slot, TID_I32);
        return res;
    }
    if (is_ctz != 0u) {
        cg_op(E, (uchar)(is64 ? A64_IR_RBIT64 : A64_IR_RBIT32),
              (uchar)A64_X0, (uchar)A64_X0, 0, 0, 0);
    }
    cg_op(E, (uchar)(is64 ? A64_IR_CLZ64 : A64_IR_CLZ32),
          (uchar)A64_X0, (uchar)A64_X0, 0, 0, 0);
    CgVal res = cg_new_scalar_val(E, TID_I32);
    cg_store_x(E, (uchar)A64_X0, res.slot, TID_I32);
    return res;
}

inline CgVal cg_emit_arith_overflow(device CgEnv* E, uchar tok, CgVal a, CgVal b, CgVal ptr_arg) {
    CgVal pv = cg_to_rvalue(E, ptr_arg);
    if (cg_kind(E, pv.tid) != TY_PTR) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return cg_make_void_val(); }
    uint dtid = cg_trec(E, pv.tid).base;
    uint dsz = cg_tsize(E, dtid);
    uint duns = cg_is_unsigned_tid(E, dtid);
    CgVal av0 = cg_to_rvalue(E, a);
    CgVal bv0 = cg_to_rvalue(E, b);
    uint a_uns = cg_is_unsigned_tid(E, av0.tid);
    uint b_uns = cg_is_unsigned_tid(E, bv0.tid);
    uint a64t = a_uns ? TID_U64 : TID_I64;
    uint b64t = b_uns ? TID_U64 : TID_I64;
    CgVal av = cg_convert(E, av0, a64t);
    CgVal bv = cg_convert(E, bv0, b64t);
    // Exact 128-bit operands (lo, hi) in X0/X2 and X1/X3.
    cg_load_x(E, (uchar)A64_X0, av.slot, a64t);
    cg_load_x(E, (uchar)A64_X1, bv.slot, b64t);
    if (a_uns != 0u) cg_mov_imm64(E, (uchar)A64_X2, 0UL);
    else cg_op(E, (uchar)A64_IR_ASR_IMM64, (uchar)A64_X2, (uchar)A64_X0, 0, 0, 63);
    if (b_uns != 0u) cg_mov_imm64(E, (uchar)A64_X3, 0UL);
    else cg_op(E, (uchar)A64_IR_ASR_IMM64, (uchar)A64_X3, (uchar)A64_X1, 0, 0, 63);
    if (tok == (uchar)TK_BUILTIN_ADD_OVF) {
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X4, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_cmp64(E, (uchar)A64_X4, (uchar)A64_X0);
        cg_cset(E, (uchar)A64_X5, (uchar)A64_CC_CC);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X6, (uchar)A64_X2, (uchar)A64_X3, 0, 0);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X5, (uchar)A64_X6, (uchar)A64_X5, 0, 0);
    } else if (tok == (uchar)TK_BUILTIN_SUB_OVF) {
        cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X4, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_cmp64(E, (uchar)A64_X0, (uchar)A64_X1);
        cg_cset(E, (uchar)A64_X5, (uchar)A64_CC_CC);
        cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X6, (uchar)A64_X2, (uchar)A64_X3, 0, 0);
        cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X5, (uchar)A64_X6, (uchar)A64_X5, 0, 0);
    } else {
        // r_lo = a_lo * b_lo
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X4, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        // umulh(a_lo, b_lo) into X5 via 32x32 partial products
        cg_mov_imm64(E, (uchar)A64_X8, 0xFFFFFFFFUL);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X6, (uchar)A64_X0, (uchar)A64_X8, 0, 0);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X7, (uchar)A64_X1, (uchar)A64_X8, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X9, (uchar)A64_X0, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X10, (uchar)A64_X1, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X11, (uchar)A64_X6, (uchar)A64_X7, 0, 0);
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X12, (uchar)A64_X6, (uchar)A64_X10, 0, 0);
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X13, (uchar)A64_X9, (uchar)A64_X7, 0, 0);
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X5, (uchar)A64_X9, (uchar)A64_X10, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X6, (uchar)A64_X12, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X5, (uchar)A64_X5, (uchar)A64_X6, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X6, (uchar)A64_X13, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X5, (uchar)A64_X5, (uchar)A64_X6, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X6, (uchar)A64_X11, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X7, (uchar)A64_X12, (uchar)A64_X8, 0, 0);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X6, (uchar)A64_X6, (uchar)A64_X7, 0, 0);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X7, (uchar)A64_X13, (uchar)A64_X8, 0, 0);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X6, (uchar)A64_X6, (uchar)A64_X7, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X6, (uchar)A64_X6, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X5, (uchar)A64_X5, (uchar)A64_X6, 0, 0);
        // add a_lo*b_hi and a_hi*b_lo (low 64 bits)
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X6, (uchar)A64_X0, (uchar)A64_X3, 0, 0);
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X7, (uchar)A64_X2, (uchar)A64_X1, 0, 0);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X5, (uchar)A64_X5, (uchar)A64_X6, 0, 0);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X5, (uchar)A64_X5, (uchar)A64_X7, 0, 0);
    }
    // Reload destination pointer (X9 may have been clobbered by mulh).
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)pv.slot);
    if (dtid == TID_BOOL) {
        cg_cmp_imm64(E, (uchar)A64_X4, 0L);
        cg_cset(E, (uchar)A64_X6, (uchar)A64_CC_NE);
        cg_store_x_base(E, (uchar)A64_X6, (uchar)A64_X9, 0L, dtid);
    } else {
        cg_store_x_base(E, (uchar)A64_X4, (uchar)A64_X9, 0L, dtid);
    }
    cg_load_x_base(E, (uchar)A64_X3, (uchar)A64_X9, 0L, dtid);
    if (dsz == 4u) {
        if (duns != 0u) cg_op(E, (uchar)A64_IR_MOV_RR32, (uchar)A64_X3, (uchar)A64_X3, 0, 0, 0);
        else cg_op(E, (uchar)A64_IR_SXTW64, (uchar)A64_X3, (uchar)A64_X3, 0, 0, 0);
    } else if (dsz == 2u) {
        if (duns != 0u) cg_op(E, (uchar)A64_IR_UXTH32, (uchar)A64_X3, (uchar)A64_X3, 0, 0, 0);
        else cg_op(E, (uchar)A64_IR_SXTH64, (uchar)A64_X3, (uchar)A64_X3, 0, 0, 0);
    } else if (dsz == 1u) {
        if (duns != 0u) cg_op(E, (uchar)A64_IR_UXTB32, (uchar)A64_X3, (uchar)A64_X3, 0, 0, 0);
        else cg_op(E, (uchar)A64_IR_SXTB64, (uchar)A64_X3, (uchar)A64_X3, 0, 0, 0);
    }
    if (duns != 0u) cg_mov_imm64(E, (uchar)A64_X6, 0UL);
    else cg_op(E, (uchar)A64_IR_ASR_IMM64, (uchar)A64_X6, (uchar)A64_X3, 0, 0, 63);
    cg_op(E, (uchar)A64_IR_EOR64, (uchar)A64_X7, (uchar)A64_X4, (uchar)A64_X3, 0, 0);
    cg_op(E, (uchar)A64_IR_EOR64, (uchar)A64_X8, (uchar)A64_X5, (uchar)A64_X6, 0, 0);
    cg_op(E, (uchar)A64_IR_ORR64, (uchar)A64_X7, (uchar)A64_X7, (uchar)A64_X8, 0, 0);
    cg_cmp_imm64(E, (uchar)A64_X7, 0L);
    cg_cset(E, (uchar)A64_X0, (uchar)A64_CC_NE);
    CgVal res = cg_new_scalar_val(E, TID_BOOL);
    cg_store_x(E, (uchar)A64_X0, res.slot, TID_BOOL);
    return res;
}
inline CgVal cg_emit_popcount(device CgEnv* E, uchar tok, CgVal v) {
    uint is64 = (tok == (uchar)TK_BUILTIN_POPCOUNTLL) ? 1u : 0u;
    uint t = is64 ? TID_U64 : TID_U32;
    CgVal rv = cg_convert(E, v, t);
    cg_load_x(E, (uchar)A64_X0, rv.slot, t);
    if (is64 == 0u) {
        cg_op(E, (uchar)A64_IR_LSR_IMM32, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 1);
        cg_mov_imm32(E, (uchar)A64_X2, 0x55555555u);
        cg_op(E, (uchar)A64_IR_AND32, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X2, 0, 0);
        cg_op(E, (uchar)A64_IR_SUB32, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM32, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 2);
        cg_mov_imm32(E, (uchar)A64_X2, 0x33333333u);
        cg_op(E, (uchar)A64_IR_AND32, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X2, 0, 0);
        cg_op(E, (uchar)A64_IR_AND32, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
        cg_op(E, (uchar)A64_IR_ADD32, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM32, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 4);
        cg_op(E, (uchar)A64_IR_ADD32, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_mov_imm32(E, (uchar)A64_X2, 0x0F0F0F0Fu);
        cg_op(E, (uchar)A64_IR_AND32, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM32, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 8);
        cg_op(E, (uchar)A64_IR_ADD32, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM32, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 16);
        cg_op(E, (uchar)A64_IR_ADD32, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_mov_imm32(E, (uchar)A64_X2, 0x3Fu);
        cg_op(E, (uchar)A64_IR_AND32, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
    } else {
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 1);
        cg_mov_imm64(E, (uchar)A64_X2, 0x5555555555555555UL);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X2, 0, 0);
        cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 2);
        cg_mov_imm64(E, (uchar)A64_X2, 0x3333333333333333UL);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X2, 0, 0);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 4);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_mov_imm64(E, (uchar)A64_X2, 0x0F0F0F0F0F0F0F0FUL);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 8);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 16);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_op(E, (uchar)A64_IR_LSR_IMM64, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 32);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_mov_imm64(E, (uchar)A64_X2, 0x7FUL);
        cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
    }
    CgVal res = cg_new_scalar_val(E, TID_I32);
    cg_store_x(E, (uchar)A64_X0, res.slot, TID_I32);
    return res;
}

inline void cg_emit_va_start(device CgEnv* E, CgVal ap) {
    if (ap.kind != CG_VK_LVALUE) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return; }
    if ((E->opts_flags & 2u) != 0u) {
        // AAPCS64 (ELF64) 32-byte struct __va_list:
        //   +0: void *__stack
        //   +8: void *__gr_top
        //  +16: void *__vr_top
        //  +24: int   __gr_offs
        //  +28: int   __vr_offs
        cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)ap.slot);
        cg_lea(E, (uchar)A64_X0, 16L + (long)E->fixed_stack_bytes);
        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X9, 0, 0, 0);
        if (E->va_gr_offs < 0) cg_lea(E, (uchar)A64_X0, (long)E->va_gr_top);
        else cg_mov_imm64(E, (uchar)A64_X0, 0UL);
        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X9, 0, 0, 8);
        if (E->va_vr_offs < 0) cg_lea(E, (uchar)A64_X0, (long)E->va_vr_top);
        else cg_mov_imm64(E, (uchar)A64_X0, 0UL);
        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X9, 0, 0, 16);
        cg_mov_imm32(E, (uchar)A64_X0, (uint)E->va_gr_offs);
        cg_op(E, (uchar)A64_IR_STR32, (uchar)A64_X0, (uchar)A64_X9, 0, 0, 24);
        cg_mov_imm32(E, (uchar)A64_X0, (uint)E->va_vr_offs);
        cg_op(E, (uchar)A64_IR_STR32, (uchar)A64_X0, (uchar)A64_X9, 0, 0, 28);
        return;
    }
    long off = 16L + (long)E->fixed_stack_bytes;
    cg_lea(E, (uchar)A64_X0, off);
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)ap.slot);
    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X9, 0, 0, 0);
}
inline void cg_emit_va_copy(device CgEnv* E, CgVal dst, CgVal src) {
    if (dst.kind != CG_VK_LVALUE) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return; }
    CgVal sv = cg_to_rvalue(E, src);
    if ((E->opts_flags & 2u) != 0u) {
        cg_emit_copy_bytes(E, dst.slot, sv.slot, 32u);
        return;
    }
    cg_load_x(E, (uchar)A64_X0, sv.slot, sv.tid);
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)dst.slot);
    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X9, 0, 0, 0);
}
inline CgVal cg_emit_va_arg(device CgEnv* E, CgVal ap, uint tid) {
    if (ap.kind != CG_VK_LVALUE) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return cg_make_void_val(); }
    uint sz = cg_tsize(E, tid);
    uint al = cg_talign(E, tid);
    if (al < 8u) al = 8u;
    if (al > 16u) al = 16u;
    ulong adv = (ulong)((sz + 7u) & ~7u);
    if (adv == 0UL) adv = 8UL;
    uint is_agg = cg_is_agg_tid(E, tid);
    if ((E->opts_flags & 2u) != 0u) {
        // AAPCS64 (ELF64) va_arg
        if (is_agg != 0u) {
            uint rsz = (sz == 0u) ? 1u : sz;
            Arm64AggClass ac = cg_agg_class(E, tid);
            int obj_slot = cg_alloc_frame(E, (rsz + 7u) & ~7u, al);
            int out_ptr = cg_alloc_frame(E, 8u, 8u);
            if ((ac.kind == (uchar)A64_AGG_HFA_F32 || ac.kind == (uchar)A64_AGG_HFA_F64) && ac.count > 0u) {
                uint cnt = (uint)ac.count;
                uint elem = (ac.kind == (uchar)A64_AGG_HFA_F32) ? 4u : 8u;
                uint etid = (ac.kind == (uchar)A64_AGG_HFA_F32) ? TID_F32 : TID_F64;
                uint l_exhaust = cg_new_label(E);
                uint l_stack = cg_new_label(E);
                uint l_done = cg_new_label(E);
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)ap.slot);
                cg_op(E, (uchar)A64_IR_LDRSW, (uchar)A64_X1, (uchar)A64_X9, 0, 0, 28);
                cg_cmp_imm64(E, (uchar)A64_X1, 0L);
                cg_bcond(E, (uchar)A64_CC_GE, l_stack);
                cg_add_imm64(E, (uchar)A64_X2, (uchar)A64_X1, (long)(cnt * 16u));
                cg_cmp_imm64(E, (uchar)A64_X2, 0L);
                cg_bcond(E, (uchar)A64_CC_GT, l_exhaust);
                cg_op(E, (uchar)A64_IR_STR32, (uchar)A64_X2, (uchar)A64_X9, 0, 0, 28);
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X3, (uchar)A64_X9, 0, 0, 16);
                cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X2, (uchar)A64_X3, (uchar)A64_X1, 0, 0);
                for (uint j = 0u; j < cnt; j++) {
                    cg_load_fp_base(E, (uchar)A64_V0, (uchar)A64_X2, (long)(j * 16u), etid);
                    cg_store_fp_base(E, (uchar)A64_V0, (uchar)A64_X29, (long)obj_slot + (long)(j * elem), etid);
                }
                cg_branch(E, l_done);
                cg_label_op(E, l_exhaust);
                cg_mov_imm32(E, (uchar)A64_X10, 0u);
                cg_op(E, (uchar)A64_IR_STR32, (uchar)A64_X10, (uchar)A64_X9, 0, 0, 28);
                cg_label_op(E, l_stack);
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)ap.slot);
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X2, (uchar)A64_X9, 0, 0, 0);
                cg_add_imm64(E, (uchar)A64_X10, (uchar)A64_X2, (long)adv);
                cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X10, (uchar)A64_X9, 0, 0, 0);
                int src_ptr = cg_alloc_frame(E, 8u, 8u);
                int dst_ptr = cg_addr_of_local_slot(E, obj_slot);
                cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X2, (uchar)A64_X29, 0, 0, (ulong)(long)src_ptr);
                cg_emit_copy_bytes(E, dst_ptr, src_ptr, rsz);
                cg_label_op(E, l_done);
            } else {
                // Indirect (>16B, incl. va_list) or GPR composite (<=16B)
                uint is_ind = (ac.kind == (uchar)A64_AGG_INDIRECT) ? 1u : 0u;
                uint nbytes = is_ind ? 8u : ((rsz > 8u) ? 16u : 8u);
                uint stk_adv = is_ind ? 8u : (uint)adv;
                uint l_exhaust = cg_new_label(E);
                uint l_stack = cg_new_label(E);
                uint l_copy = cg_new_label(E);
                int src_ptr = cg_alloc_frame(E, 8u, 8u);
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)ap.slot);
                cg_op(E, (uchar)A64_IR_LDRSW, (uchar)A64_X1, (uchar)A64_X9, 0, 0, 24);
                cg_cmp_imm64(E, (uchar)A64_X1, 0L);
                cg_bcond(E, (uchar)A64_CC_GE, l_stack);
                if (is_ind == 0u && al > 8u) {
                    cg_add_imm64(E, (uchar)A64_X1, (uchar)A64_X1, 15L);
                    cg_mov_imm64(E, (uchar)A64_X3, ~15UL);
                    cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X3, 0, 0);
                }
                cg_add_imm64(E, (uchar)A64_X2, (uchar)A64_X1, (long)nbytes);
                cg_cmp_imm64(E, (uchar)A64_X2, 0L);
                cg_bcond(E, (uchar)A64_CC_GT, l_exhaust);
                cg_op(E, (uchar)A64_IR_STR32, (uchar)A64_X2, (uchar)A64_X9, 0, 0, 24);
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X3, (uchar)A64_X9, 0, 0, 8);
                cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X2, (uchar)A64_X3, (uchar)A64_X1, 0, 0);
                if (is_ind != 0u) cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X2, (uchar)A64_X2, 0, 0, 0);
                cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X2, (uchar)A64_X29, 0, 0, (ulong)(long)src_ptr);
                cg_branch(E, l_copy);
                cg_label_op(E, l_exhaust);
                cg_mov_imm32(E, (uchar)A64_X10, 0u);
                cg_op(E, (uchar)A64_IR_STR32, (uchar)A64_X10, (uchar)A64_X9, 0, 0, 24);
                cg_label_op(E, l_stack);
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)ap.slot);
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X2, (uchar)A64_X9, 0, 0, 0);
                if (is_ind == 0u && al > 8u) {
                    cg_add_imm64(E, (uchar)A64_X2, (uchar)A64_X2, (long)(al - 1u));
                    cg_mov_imm64(E, (uchar)A64_X3, ~(ulong)(al - 1u));
                    cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X2, (uchar)A64_X2, (uchar)A64_X3, 0, 0);
                }
                cg_add_imm64(E, (uchar)A64_X10, (uchar)A64_X2, (long)stk_adv);
                cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X10, (uchar)A64_X9, 0, 0, 0);
                if (is_ind != 0u) cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X2, (uchar)A64_X2, 0, 0, 0);
                cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X2, (uchar)A64_X29, 0, 0, (ulong)(long)src_ptr);
                cg_label_op(E, l_copy);
                int dst_ptr = cg_addr_of_local_slot(E, obj_slot);
                cg_emit_copy_bytes(E, dst_ptr, src_ptr, rsz);
            }
            cg_lea(E, (uchar)A64_X4, (long)obj_slot);
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X4, (uchar)A64_X29, 0, 0, (ulong)(long)out_ptr);
            CgVal res;
            res.tid = tid; res.slot = out_ptr; res.kind = CG_VK_AGG; res.flags = 0u;
            res.sym_aux = 0u; res.bf_off = 0u; res.bf_width = 0u;
            return res;
        }
        // Scalar int/ptr/float on AAPCS64
        uint is_fp = cg_is_float_tid(E, tid);
        uint offs_off = is_fp ? 28u : 24u;
        uint top_off  = is_fp ? 16u : 8u;
        uint reg_step = is_fp ? 16u : 8u;
        uint l_stack = cg_new_label(E);
        uint l_done  = cg_new_label(E);
        int addr_slot = cg_alloc_frame(E, 8u, 8u);
        cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)ap.slot);
        cg_op(E, (uchar)A64_IR_LDRSW, (uchar)A64_X1, (uchar)A64_X9, 0, 0, (ulong)offs_off);
        cg_cmp_imm64(E, (uchar)A64_X1, 0L);
        cg_bcond(E, (uchar)A64_CC_GE, l_stack);
        cg_add_imm64(E, (uchar)A64_X2, (uchar)A64_X1, (long)reg_step);
        cg_op(E, (uchar)A64_IR_STR32, (uchar)A64_X2, (uchar)A64_X9, 0, 0, (ulong)offs_off);
        cg_cmp_imm64(E, (uchar)A64_X2, 0L);
        cg_bcond(E, (uchar)A64_CC_GT, l_stack);
        cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X3, (uchar)A64_X9, 0, 0, (ulong)top_off);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X2, (uchar)A64_X3, (uchar)A64_X1, 0, 0);
        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X2, (uchar)A64_X29, 0, 0, (ulong)(long)addr_slot);
        cg_branch(E, l_done);
        cg_label_op(E, l_stack);
        cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)ap.slot);
        cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X2, (uchar)A64_X9, 0, 0, 0);
        cg_add_imm64(E, (uchar)A64_X10, (uchar)A64_X2, 8L);
        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X10, (uchar)A64_X9, 0, 0, 0);
        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X2, (uchar)A64_X29, 0, 0, (ulong)(long)addr_slot);
        cg_label_op(E, l_done);
        cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X2, (uchar)A64_X29, 0, 0, (ulong)(long)addr_slot);
        CgVal res = cg_new_scalar_val(E, tid);
        if (is_fp != 0u) {
            cg_load_fp_base(E, (uchar)A64_V0, (uchar)A64_X2, 0, tid);
            cg_store_fp(E, (uchar)A64_V0, res.slot, tid);
        } else {
            cg_load_x_base(E, (uchar)A64_X3, (uchar)A64_X2, 0, tid);
            cg_store_x(E, (uchar)A64_X3, res.slot, tid);
        }
        return res;
    }
    // Darwin ARM64 va_arg (stack-only char* ap)
    // x0 = &ap, x1 = ap value
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)ap.slot);
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X1, (uchar)A64_X0, 0, 0, 0);
    cg_add_imm64(E, (uchar)A64_X2, (uchar)A64_X1, (long)(al - 1u));
    cg_mov_imm64(E, (uchar)A64_X3, ~(ulong)(al - 1u));
    cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X2, (uchar)A64_X2, (uchar)A64_X3, 0, 0); // aligned ap in x2
    cg_add_imm64(E, (uchar)A64_X10, (uchar)A64_X2, (long)adv);
    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X10, (uchar)A64_X0, 0, 0, 0); // store new ap
    if (is_agg != 0u) {
        uint rsz = sz;
        if (rsz == 0u) rsz = 1u;
        int obj_slot = cg_alloc_frame(E, (rsz + 7u) & ~7u, 8u);
        int out_ptr = cg_alloc_frame(E, 8u, 8u);
        int src_ptr = cg_alloc_frame(E, 8u, 8u);
        int dst_ptr = cg_alloc_frame(E, 8u, 8u);
        if (rsz > 16u) {
            // stack slot holds a pointer to the struct
            cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X3, (uchar)A64_X2, 0, 0, 0);
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X3, (uchar)A64_X29, 0, 0, (ulong)(long)src_ptr);
        } else {
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X2, (uchar)A64_X29, 0, 0, (ulong)(long)src_ptr);
        }
        cg_lea(E, (uchar)A64_X4, (long)obj_slot);
        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X4, (uchar)A64_X29, 0, 0, (ulong)(long)dst_ptr);
        cg_emit_copy_bytes(E, dst_ptr, src_ptr, rsz);
        cg_lea(E, (uchar)A64_X4, (long)obj_slot);
        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X4, (uchar)A64_X29, 0, 0, (ulong)(long)out_ptr);
        CgVal res;
        res.tid = tid; res.slot = out_ptr; res.kind = CG_VK_AGG; res.flags = 0u;
        res.sym_aux = 0u; res.bf_off = 0u; res.bf_width = 0u;
        return res;
    }
    CgVal res = cg_new_scalar_val(E, tid);
    if (cg_is_float_tid(E, tid) != 0u) {
        cg_load_fp_base(E, (uchar)A64_V0, (uchar)A64_X2, 0, tid);
        cg_store_fp(E, (uchar)A64_V0, res.slot, tid);
    } else {
        cg_load_x_base(E, (uchar)A64_X3, (uchar)A64_X2, 0, tid);
        cg_store_x(E, (uchar)A64_X3, res.slot, tid);
    }
    return res;
}

// ============================================================
// Static initializer byte writing
// ============================================================
inline void cg_sinit_write_bytes(device CgEnv* E, uint off, uchar v) {
    if (off >= E->sinit_size && off >= E->sinit_cap) { cg_set_overflow(E, CG_OVF_SINIT); return; }
    if (off >= E->sinit_cap) { cg_set_overflow(E, CG_OVF_SINIT); return; }
    E->sinit[off] = v;
}
inline void cg_sinit_write_scalar(device CgEnv* E, uint off, uint tid, ulong val,
                                  uint val_is_float, uint val_float_width)
{
    TypeRec t = cg_trec(E, tid);
    if (t.kind == TY_I128 || t.kind == TY_U128) {
        for (uint i = 0u; i < 8u; i++) cg_sinit_write_bytes(E, off + i, (uchar)((val >> (8u * i)) & 0xFFUL));
        uchar hb = (t.kind == TY_I128 && ((long)val < 0L)) ? (uchar)0xFFu : (uchar)0u;
        for (uint i = 8u; i < 16u; i++) cg_sinit_write_bytes(E, off + i, hb);
        return;
    }
    if (t.kind == TY_F32) {
        uint bits;
        if (val_is_float != 0u && val_float_width <= 4u) bits = (uint)(val & 0xFFFFFFFFUL);
        else if (val_is_float != 0u) bits = f64_bits_to_f32_bits(val);
        else bits = (val_float_width != 0u) ? u64_to_f32_bits(val) : i64_to_f32_bits((long)val);
        for (uint i = 0u; i < 4u; i++) cg_sinit_write_bytes(E, off + i, (uchar)((bits >> (8u * i)) & 0xFFu));
        return;
    }
    if (t.kind == TY_F64 || t.kind == TY_F80) {
        ulong bits;
        if (val_is_float != 0u && val_float_width <= 4u) bits = f32_bits_to_f64_bits((uint)val);
        else if (val_is_float != 0u) bits = val;
        else bits = (val_float_width != 0u) ? u64_to_f64_bits(val) : i64_to_f64_bits((long)val);
        for (uint i = 0u; i < 8u; i++) cg_sinit_write_bytes(E, off + i, (uchar)((bits >> (8u * i)) & 0xFFUL));
        return;
    }
    uint sz = t.size;
    if (sz > 8u) sz = 8u;
    if (t.kind == TY_BOOL) val = (val != 0UL) ? 1UL : 0UL;
    for (uint i = 0u; i < sz; i++) cg_sinit_write_bytes(E, off + i, (uchar)((val >> (8u * i)) & 0xFFUL));
}

// ============================================================
// Additional leaf helpers for initializer / statements
// ============================================================
inline uint cg_find_top_idx(device CgEnv* E, uint root_tid, uint name_off, uint name_len, ulong nh) {
    TypeRec rt = cg_trec(E, root_tid);
    if (rt.kind != TY_STRUCT && rt.kind != TY_UNION) return 0u;
    uint ms = rt.members_start;
    uint mc = rt.members_count;
    uint ctag = ms & CG_LOCAL_TAG;
    uint cbase = ms & CG_LOCAL_INDEX_MASK;
    for (uint i = 0u; i < mc; i++) {
        uint fi_ref = ctag ? (CG_LOCAL_TAG | (cbase + i)) : (ms + i);
        FieldRec f = cg_get_field(E, fi_ref);
        if (f.name_len != 0u && f.name_hash == nh && f.name_len == name_len) {
            uint ok = 1u;
            for (uint k = 0u; k < name_len; k++) {
                if (E->src[f.name_off + k] != E->src[name_off + k]) { ok = 0u; break; }
            }
            if (ok != 0u) return i;
        }
        if (f.is_anon != 0u) {
            uint ao = 0u; FieldRec af;
            if (cg_find_field(E, f.type_id, nh, name_off, name_len, &ao, &af) != 0u) return i;
        }
    }
    return 0u;
}
inline uint cg_designator_const_u64(device CgEnv* E, uint s, uint e, thread ulong* out_v) {
    *out_v = 0UL;
    if (s >= e) return 0u;
    CgCVal cv = cg_eval_const_cval(E, s, e);
    if (E->fatal) return 0u;
    if (cv.ok != 0u && cv.is_float == 0u) {
        *out_v = cg_cval_bits(cv);
        return 1u;
    }
    ulong v = 0UL; uint ok = 0u;
    cg_simple_const_range(E, s, e, &v, &ok);
    if (ok != 0u) { *out_v = v; return 1u; }
    return 0u;
}

inline uint cg_find_top_ellipsis(device CgEnv* E, uint s, uint e) {
    int depth = 0;
    for (uint q = s; q < e; q++) {
        uchar k = cgk(E, q);
        if (k == (uchar)TK_LPAREN || k == (uchar)TK_LBRACK || k == (uchar)TK_LBRACE) depth++;
        else if (k == (uchar)TK_RPAREN || k == (uchar)TK_RBRACK || k == (uchar)TK_RBRACE) { if (depth > 0) depth--; }
        else if (depth == 0 && k == (uchar)TK_ELLIPSIS) return q;
    }
    return e;
}

// Returns 1 on success; sets out_end/off/tid/bf info/cursor.
inline uint cg_parse_designator(device CgEnv* E, uint start, uint root_tid, uint* out_end,
                                thread uint* out_off, thread uint* out_tid,
                                thread uint* out_bf_off, thread uint* out_bf_width,
                                thread uint* out_bf_uns, thread uint* out_cursor,
                                thread uint* out_range_count, thread uint* out_has_range)
{
    uint q = start;
    uint cur_tid = root_tid;
    uint off = 0u;
    uint bf_off = 0u, bf_width = 0u, bf_uns = 0u;
    uint first = 1u;
    uint cursor = 0u;
    uint range_count = 0u;
    uint has_range = 0u;
    uint guard = 0u;
    while (q <= E->body_end && guard < 32u) {
        guard++;
        uchar k = cgk(E, q);
        if (k == (uchar)TK_DOT) {
            q++;
            if (cgk(E, q) != (uchar)TK_IDENT) { cg_set_error(E, CG_ERR_SYNTAX, q); return 0u; }
            uint no = E->tok_off[q], nl = E->tok_len[q];
            ulong nh = decl_hash_src(E->src, no, nl);
            if (first != 0u) {
                cursor = cg_find_top_idx(E, root_tid, no, nl, nh) + 1u;
                first = 0u;
            }
            uint accum = 0u; FieldRec fr;
            if (cg_find_field(E, cur_tid, nh, no, nl, &accum, &fr) == 0u) { cg_set_error(E, CG_ERR_SYNTAX, q); return 0u; }
            off += accum;
            cur_tid = fr.type_id;
            if (fr.bit_width != 0u) {
                bf_off = fr.bit_offset; bf_width = fr.bit_width;
                bf_uns = cg_is_unsigned_tid(E, fr.type_id);
            } else { bf_off = 0u; bf_width = 0u; bf_uns = 0u; }
            q++;
            continue;
        }
        if (k == (uchar)TK_LBRACK) {
            uint m = cg_find_match(E, q);
            if (m <= q) { cg_set_error(E, CG_ERR_SYNTAX, q); return 0u; }
            ulong idx = 0UL;
            uint ell = cg_find_top_ellipsis(E, q + 1u, m);
            ulong hi = 0UL;
            if (ell < m) {
                if (cg_designator_const_u64(E, q + 1u, ell, &idx) == 0u) { cg_set_error(E, CG_ERR_SYNTAX, q); return 0u; }
                if (cg_designator_const_u64(E, ell + 1u, m, &hi) == 0u) { cg_set_error(E, CG_ERR_SYNTAX, q); return 0u; }
                if (hi < idx) { cg_set_error(E, CG_ERR_SYNTAX, q); return 0u; }
                has_range = 1u;
            } else {
                if (cg_designator_const_u64(E, q + 1u, m, &idx) == 0u) { cg_set_error(E, CG_ERR_SYNTAX, q); return 0u; }
                hi = idx;
            }
            uint top_idx = (ell < m) ? (uint)hi : (uint)idx;
            if (first != 0u) { cursor = top_idx + 1u; first = 0u; }
            TypeRec ct = cg_trec(E, cur_tid);
            uint elem = ct.base;
            if (ct.kind != TY_ARRAY && ct.kind != TY_PTR) return 0u;
            uint esz = cg_tsize(E, elem);
            off += (uint)idx * esz;
            cur_tid = elem;
            bf_off = 0u; bf_width = 0u; bf_uns = 0u;
            q = m + 1u;
            if (ell < m) {
                range_count = (uint)(hi - idx);
                break;
            }
            continue;
        }
        break;
    }
    if (first != 0u) return 0u;
    *out_end = q; *out_off = off; *out_tid = cur_tid;
    *out_bf_off = bf_off; *out_bf_width = bf_width; *out_bf_uns = bf_uns;
    *out_cursor = cursor;
    *out_range_count = range_count;
    *out_has_range = has_range;
    return 1u;
}

inline void cg_move_scalar_slot(device CgEnv* E, int dst_slot, int src_slot, uint tid) {
    if (cg_is_float_tid(E, tid) != 0u) {
        cg_load_fp(E, (uchar)A64_V0, src_slot, tid);
        cg_store_fp(E, (uchar)A64_V0, dst_slot, tid);
    } else if (cg_is_i128_tid(E, tid) != 0u) {
        cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, src_slot);
        cg_store128_slot(E, (uchar)A64_X0, (uchar)A64_X1, dst_slot);
    } else {
        cg_load_x(E, (uchar)A64_X0, src_slot, tid);
        cg_store_x(E, (uchar)A64_X0, dst_slot, tid);
    }
}

inline CgVal cg_make_u64_const(device CgEnv* E, ulong v) {
    CgVal r = cg_new_scalar_val(E, TID_U64);
    cg_mov_imm64(E, (uchar)A64_X0, v);
    cg_store_x(E, (uchar)A64_X0, r.slot, TID_U64);
    return r;
}

inline void cg_sinit_replicate_range(device CgEnv* E, uint lo_off, uint elem_size,
                                       uint stride, uint count) {
    if (count == 0u || stride == 0u) return;
    for (uint k = 1u; k <= count; k++) {
        ulong d64 = (ulong)lo_off + (ulong)k * (ulong)stride;
        if (d64 + elem_size > (ulong)E->sinit_cap) { cg_set_overflow(E, CG_OVF_SINIT); break; }
        uint dest = (uint)d64;
        for (uint j = 0u; j < elem_size; j++) {
            E->sinit[dest + j] = E->sinit[lo_off + j];
        }
    }
}

inline void cg_sinit_write_bf(device CgEnv* E, uint byte_off, uint bf_off,
                              uint width, uint tid, ulong val)
{
    uint nb = (bf_off + width + 7u) / 8u;
    if (nb < 1u) nb = 1u;
    if (nb > 8u) nb = 8u;
    ulong cur = 0UL;
    for (uint i = 0u; i < nb; i++) {
        uint off = byte_off + i;
        if (off < E->sinit_cap) cur |= ((ulong)E->sinit[off]) << (8u * i);
    }
    ulong mask = (width >= 64u) ? 0xFFFFFFFFFFFFFFFFUL : ((1UL << width) - 1UL);
    ulong bits = (val & mask) << bf_off;
    cur &= ~(mask << bf_off);
    cur |= bits;
    for (uint i = 0u; i < nb; i++) {
        cg_sinit_write_bytes(E, byte_off + i, (uchar)((cur >> (8u * i)) & 0xFFUL));
    }
    (void)tid;
}

// String literal initializer for a char array.
inline void cg_do_string_init(device CgEnv* E, uint is_static, int addr_slot,
                              uint sinit_off, uint cap)
{
    uint total = 0u;
    uint p = E->pos;
    // decode each adjacent TK_STR token, writing bytes
    uchar bytebuf[CG_MAX_TMPSTR];
    uint wrote = 0u;
    while (cgk(E, p) == (uchar)TK_STR) {
        uint wn = 0u;
        decl_decode_str_token(E->src, E->tok_off[p], E->tok_len[p],
                              (device uchar*)0, 0xFFFFFFFFu, &wn); // count only
        // decode into scratch tmpstr via helper that returns count
        // use local buffer capped
        uint take = (wn > (uint)CG_MAX_TMPSTR) ? (uint)CG_MAX_TMPSTR : wn;
        // re-decode into scratch tmpstr
        device CgScratch* S = (device CgScratch*)E;
        uint got = 0u;
        decl_decode_str_token(E->src, E->tok_off[p], E->tok_len[p],
                              S->tmpstr, take, &got);
        for (uint i = 0u; i < got && wrote < cap; i++) {
            bytebuf[wrote++] = S->tmpstr[i];
        }
        p++;
    }
    uint term = (wrote < cap) ? 1u : 0u;
    if (is_static != 0u) {
        for (uint i = 0u; i < wrote; i++) cg_sinit_write_bytes(E, sinit_off + i, bytebuf[i]);
        if (term != 0u) cg_sinit_write_bytes(E, sinit_off + wrote, 0u);
    } else {
        cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)addr_slot);
        for (uint i = 0u; i < wrote; i++) {
            cg_mov_imm32(E, (uchar)A64_X1, (uint)bytebuf[i]);
            cg_op(E, (uchar)A64_IR_STRB, (uchar)A64_X1, (uchar)A64_X9, 0, 0, (long)i);
        }
        if (term != 0u) {
            cg_mov_imm32(E, (uchar)A64_X1, 0u);
            cg_op(E, (uchar)A64_IR_STRB, (uchar)A64_X1, (uchar)A64_X9, 0, 0, (long)wrote);
        }
    }
    E->pos = p;
    (void)total;
}

// Scan one static initializer item extent (stops at top-level , } ; )).
inline uint cg_scan_item_end(device CgEnv* E, uint start) {
    uint p = start;
    int depth = 0;
    uint guard = 0u;
    while (p <= E->body_end && guard < 4096u) {
        guard++;
        uchar k = cgk(E, p);
        if (k == (uchar)TK_LPAREN || k == (uchar)TK_LBRACK || k == (uchar)TK_LBRACE) depth++;
        else if (k == (uchar)TK_RPAREN || k == (uchar)TK_RBRACK || k == (uchar)TK_RBRACE) {
            if (depth == 0) break;
            depth--;
        } else if (depth == 0 && (k == (uchar)TK_COMMA || k == (uchar)TK_SEMI)) {
            break;
        }
        p++;
    }
    return p;
}

inline CgVal cg_make_string_val(device CgEnv* E, uint* io_pos) {
    uint p = *io_pos;
    uint total = 0u;
    uint q = p;
    while (cgk(E, q) == (uchar)TK_STR) {
        uint wn = 0u;
        decl_decode_str_token(E->src, E->tok_off[q], E->tok_len[q], 0, 0xFFFFFFFFu, &wn);
        total += wn;
        q++;
    }
    uint len = total + 1u;
    if (E->ro_size + len > E->ro_cap) { cg_set_overflow(E, CG_OVF_RO); return cg_make_void_val(); }
    if (E->num_rosyms >= E->rosym_cap) { cg_set_overflow(E, CG_OVF_ROSYM); return cg_make_void_val(); }
    uint ro_off = E->ro_size;
    uint idx = E->num_rosyms++;
    CgLocalRoSym rs;
    rs.ro_off = ro_off; rs.ro_len = len;
    E->rosyms[idx] = rs;
    device CgScratch* S = (device CgScratch*)E;
    uint cur = 0u;
    uint q2 = p;
    while (cgk(E, q2) == (uchar)TK_STR) {
        uint got = 0u;
        uint cap = len - 1u - cur + 1u;
        decl_decode_str_token(E->src, E->tok_off[q2], E->tok_len[q2],
                              E->ro + ro_off + cur, cap, &got);
        cur += got;
        q2++;
    }
    E->ro[ro_off + total] = 0u;
    E->ro_size += len;
    uint atid = cg_make_array(E, TID_I8, len);
    int as = cg_alloc_frame(E, 8u, 8u);
    cg_op(E, (uchar)A64_IR_ADDR_SYM, (uchar)A64_X0, 0, 0, CG_SYM_RO_TAG | idx, 0);
    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)as);
    *io_pos = q;
    CgVal v;
    v.tid = atid; v.slot = as; v.kind = CG_VK_LVALUE; v.flags = 0u;
    v.sym_aux = 0u; v.bf_off = 0u; v.bf_width = 0u;
    (void)S;
    return v;
}

inline uint cg_make_helper_fntype(device CgEnv* E, uint hid) {
    uint nparams = (hid == CG_HELPER_STRLEN) ? 1u : 3u;
    uint pbase = cg_alloc_lparam(E, nparams);
    E->lparams[pbase].type_id = TID_PTR;
    E->lparams[pbase]._pad = 0u;
    if (nparams >= 3u) {
        E->lparams[pbase + 1u].type_id = (hid == CG_HELPER_MEMSET) ? TID_I32 : TID_PTR;
        E->lparams[pbase + 1u]._pad = 0u;
        E->lparams[pbase + 2u].type_id = TID_U64;
        E->lparams[pbase + 2u]._pad = 0u;
    }
    uint ret = (hid == CG_HELPER_MEMCMP) ? TID_I32 : ((hid == CG_HELPER_STRLEN) ? TID_U64 : TID_PTR);
    return cg_make_func(E, ret, pbase, nparams, 0u);
}

inline void cg_emit_return_value(device CgEnv* E, CgVal v, uint has_val) {
    if (E->fatal) return;
    uint rt = E->ret_tid;
    if (rt == TID_VOID) {
        cg_op(E, (uchar)A64_IR_EPILOGUE_RET, 0, 0, 0, 0, 0);
        return;
    }
    if (cg_is_agg_tid(E, rt) != 0u) {
        CgVal rv = has_val ? cg_to_rvalue(E, v) : cg_make_void_val();
        uint sz = cg_tsize(E, rt);
        if (sz == 0u) sz = 1u;
        Arm64AggClass rc = cg_agg_class(E, rt);
        if (rc.kind == (uchar)A64_AGG_INDIRECT) {
            int dst_slot = cg_alloc_frame(E, 8u, 8u);
            cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)E->sret_slot);
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)dst_slot);
            if (has_val) cg_emit_copy_bytes(E, dst_slot, rv.slot, sz);
            cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)E->sret_slot);
            cg_op(E, (uchar)A64_IR_EPILOGUE_RET, 0, 0, 0, 0, 0);
            return;
        }
        if (has_val) {
            if (rc.kind == (uchar)A64_AGG_HFA_F32 || rc.kind == (uchar)A64_AGG_HFA_F64) {
                uint elem = (rc.kind == (uchar)A64_AGG_HFA_F32) ? 4u : 8u;
                uint etid = (rc.kind == (uchar)A64_AGG_HFA_F32) ? TID_F32 : TID_F64;
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)rv.slot);
                for (uint j = 0u; j < (uint)rc.count; j++) {
                    cg_load_fp_base(E, (uchar)(A64_V0 + j), (uchar)A64_X9, (long)(j * elem), etid);
                }
            } else {
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)rv.slot);
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X9, 0, 0, 0);
                if (sz > 8u) cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X1, (uchar)A64_X9, 0, 0, 8);
            }
        } else {
            cg_mov_imm64(E, (uchar)A64_X0, 0UL);
        }
        cg_op(E, (uchar)A64_IR_EPILOGUE_RET, 0, 0, 0, 0, 0);
        return;
    }
    if (has_val) {
        CgVal cv = cg_convert(E, v, rt);
        if (cg_is_float_tid(E, rt) != 0u) {
            cg_load_fp(E, (uchar)A64_V0, cv.slot, rt);
        } else if (cg_is_i128_tid(E, rt) != 0u) {
            cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, cv.slot);
        } else {
            cg_load_x(E, (uchar)A64_X0, cv.slot, rt);
        }
    } else {
        if (cg_is_float_tid(E, rt) != 0u) {
            cg_mov_imm64(E, (uchar)A64_X1, 0UL);
            cg_op(E, (uchar)(cg_trec(E, rt).size <= 4u ? A64_IR_FMOV_G2F32 : A64_IR_FMOV_G2F64),
                  (uchar)A64_V0, (uchar)A64_X1, 0, 0, 0);
        } else if (cg_is_i128_tid(E, rt) != 0u) {
            cg_mov_imm64(E, (uchar)A64_X0, 0UL);
            cg_mov_imm64(E, (uchar)A64_X1, 0UL);
        } else {
            cg_mov_imm64(E, (uchar)A64_X0, 0UL);
        }
    }
    cg_op(E, (uchar)A64_IR_EPILOGUE_RET, 0, 0, 0, 0, 0);
}

// ============================================================
// Statement step handlers
// ============================================================
inline int cg_find_goto(device CgEnv* E, uint off, uint len, ulong h) {
    for (uint i = 0u; i < E->goto_count; i++) {
        if (E->gotos[i].hash == h && E->gotos[i].len == len) {
            uint ok = 1u;
            for (uint k = 0u; k < len; k++) {
                if (E->src[E->gotos[i].off + k] != E->src[off + k]) { ok = 0u; break; }
            }
            if (ok != 0u) return (int)i;
        }
    }
    return -1;
}
inline int cg_find_local_label(device CgEnv* E, uint off, uint len, ulong h) {
    (void)h;
    device CgLocal* locs = cg_locals(E);
    for (int i = E->num_locals - 1; i >= 0; i--) {
        if ((locs[i].flags & CG_LF_LABEL) == 0u) continue;
        if (locs[i].name_len == len) {
            uint ok = 1u;
            for (uint k = 0u; k < len; k++) {
                if (E->src[locs[i].name_off + k] != E->src[off + k]) { ok = 0u; break; }
            }
            if (ok != 0u) return i;
        }
    }
    return -1;
}
inline uint cg_get_goto_label(device CgEnv* E, uint off, uint len, ulong h, thread uint* out_new) {
    int lli = cg_find_local_label(E, off, len, h);
    if (lli >= 0) {
        if (out_new) *out_new = 0u;
        return (uint)cg_locals(E)[lli].off;
    }
    int i = cg_find_goto(E, off, len, h);
    if (i >= 0) { if (out_new) *out_new = 0u; return E->gotos[i].label_id; }
    if (E->goto_count >= CG_MAX_GOTOS) { cg_set_overflow(E, CG_OVF_SCRATCH); return 0u; }
    uint idx = E->goto_count++;
    uint lid = cg_new_label(E);
    CgLabelInfo li;
    li.hash = h; li.off = off; li.len = len; li.label_id = lid; li.defined = 0u; li.pad = 0u;
    E->gotos[idx] = li;
    if (out_new) *out_new = 1u;
    return lid;
}

inline uint cg_skip_stmt(device CgEnv* E, uint p) {
    uint guard = 0u;
    uint pending_elses = 0u;
    while (p <= E->body_end && guard < 4096u) {
        guard++;
        if (cg_is_pragma_ident(E, p) != 0u) { p = cg_skip_pragma_stmt(E, p); continue; }
        uchar k = cgk(E, p);
        if (k == (uchar)TK_EOF) return p;
        if (k == (uchar)TK_SEMI) {
            p++;
            if (pending_elses > 0u && cgk(E, p) == (uchar)TK_ELSE) { pending_elses--; p++; continue; }
            return p;
        }
        if (k == (uchar)TK_LBRACE) {
            uint m = cg_find_match(E, p);
            p = (m > p && m <= E->body_end) ? (m + 1u) : (p + 1u);
            if (pending_elses > 0u && cgk(E, p) == (uchar)TK_ELSE) { pending_elses--; p++; continue; }
            return p;
        }
        if (k == (uchar)TK_IF) {
            p++;
            if (cgk(E, p) == (uchar)TK_LPAREN) p = cg_find_match(E, p) + 1u;
            pending_elses++;
            continue;
        }
        if (k == (uchar)TK_WHILE || k == (uchar)TK_FOR || k == (uchar)TK_SWITCH) {
            p++;
            if (cgk(E, p) == (uchar)TK_LPAREN) p = cg_find_match(E, p) + 1u;
            continue;
        }
        if (k == (uchar)TK_DO) {
            p++;
            if (cgk(E, p) == (uchar)TK_LBRACE) p = cg_find_match(E, p) + 1u;
            else {
                while (p <= E->body_end && cgk(E, p) != (uchar)TK_SEMI && cgk(E, p) != (uchar)TK_EOF) p++;
                if (cgk(E, p) == (uchar)TK_SEMI) p++;
            }
            if (cgk(E, p) == (uchar)TK_WHILE) {
                p++;
                if (cgk(E, p) == (uchar)TK_LPAREN) p = cg_find_match(E, p) + 1u;
                if (cgk(E, p) == (uchar)TK_SEMI) p++;
            }
            if (pending_elses > 0u && cgk(E, p) == (uchar)TK_ELSE) { pending_elses--; p++; continue; }
            return p;
        }
        if (k == (uchar)TK_IDENT && cgk(E, p + 1u) == (uchar)TK_COLON) { p += 2u; continue; }
        // Simple statement: scan to ';' skipping balanced (), [], {}
        while (p <= E->body_end) {
            uchar sk = cgk(E, p);
            if (sk == (uchar)TK_SEMI) { p++; break; }
            if (sk == (uchar)TK_RBRACE || sk == (uchar)TK_EOF) return p;
            if (sk == (uchar)TK_LPAREN || sk == (uchar)TK_LBRACK || sk == (uchar)TK_LBRACE) {
                uint m = cg_find_match(E, p);
                p = (m > p && m <= E->body_end) ? (m + 1u) : (p + 1u);
                continue;
            }
            p++;
        }
        if (pending_elses > 0u && cgk(E, p) == (uchar)TK_ELSE) { pending_elses--; p++; continue; }
        return p;
    }
    return p;
}

inline uint cg_range_has_label(device CgEnv* E, uint s, uint e);

inline void cg_step_block(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (E->stmt_expr_depth == 0u) E->frame_top = E->perm_frame_top;
    if (F->state == 1u && E->last_stmt_returned != 0u) {
        // Dead-code elimination after unconditional `return` in this block up to
        // the next label / case / default / '}' (skipping only label-free stmts).
        uint guard_u = 0u;
        while (E->pos <= E->body_end && guard_u < 256u) {
            guard_u++;
            uchar uk = cgk(E, E->pos);
            if (uk == (uchar)TK_RBRACE || uk == (uchar)TK_EOF ||
                uk == (uchar)TK_CASE || uk == (uchar)TK_DEFAULT) {
                break;
            }
            if (uk == (uchar)TK_IDENT && cgk(E, E->pos + 1u) == (uchar)TK_COLON) {
                break;
            }
            uint next_p = cg_skip_stmt(E, E->pos);
            if (next_p <= E->pos || cg_range_has_label(E, E->pos, next_p) != 0u) {
                E->last_stmt_returned = 0u;
                break;
            }
            E->pos = next_p;
        }
    }
    uint p = E->pos;
    if (p > E->body_end || cgk(E, p) == (uchar)TK_RBRACE) {
        if (p <= E->body_end && cgk(E, p) == (uchar)TK_RBRACE) E->pos = p + 1u;
        cg_emit_cleanups(E, (int)F->a);
        E->num_locals = (int)F->a;
        cg_pop(E);
        return;
    }
    E->last_stmt_returned = 0u;
    F->state = 1u;
    uint idx = cg_push(E, (uchar)SF_STMT);
    if (idx == 0xFFFFFFFFu) return;
    (void)idx;
}

inline void cg_step_stmt(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 1u) { // child statement done
        cg_pop(E);
        return;
    }
    if (F->state == 2u) { // expression statement done, expect ';'
        if (E->stmt_expr_depth == 0u) E->frame_top = E->perm_frame_top;
        if (cgk(E, E->pos) != (uchar)TK_SEMI) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_pop(E);
        return;
    }
    if (E->stmt_expr_depth == 0u) E->frame_top = E->perm_frame_top;
    uint p = E->pos;
    if (p > E->body_end) { cg_pop(E); return; }
    uchar k = cgk(E, p);
    if (k == (uchar)TK_RBRACE) { cg_pop(E); return; }
    if (k == (uchar)TK_SEMI) { E->pos = p + 1u; cg_pop(E); return; }
    if (cg_is_pragma_ident(E, p) != 0u) { E->pos = cg_skip_pragma_stmt(E, p); cg_pop(E); return; }
    if (k == (uchar)TK_LBRACE) {
        E->pos = p + 1u;
        uint idx = cg_push(E, (uchar)FR_BLOCK);
        if (idx == 0xFFFFFFFFu) return;
        cg_frames(E)[idx].a = (uint)E->num_locals;
        F->state = 1u;
        return;
    }
    if (k == (uchar)TK_CASE || k == (uchar)TK_DEFAULT) {
        if (E->switch_count == 0u) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        CgSwitchCtx* sw = &E->switches[E->switch_count - 1u];
        if (sw->active == 0u) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        if (k == (uchar)TK_DEFAULT) {
            if (sw->default_label != 0xFFFFFFFFu) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
            uint q = p + 1u;
            if (cgk(E, q) != (uchar)TK_COLON) { cg_set_error(E, CG_ERR_SYNTAX, q); return; }
            uint lid = cg_new_label(E);
            sw->default_label = lid;
            cg_label_op(E, lid);
            E->pos = q + 1u;
            return;
        }
        // case expr :
        uint q = p + 1u;
        int depth = 0;
        int qdepth = 0;
        uint colon = 0u;
        uint found = 0u;
        uint ell = 0xFFFFFFFFu;
        uint guard = 0u;
        while (q <= E->body_end && guard < 512u) {
            guard++;
            uchar qk = cgk(E, q);
            if (qk == (uchar)TK_LPAREN || qk == (uchar)TK_LBRACK) depth++;
            else if (qk == (uchar)TK_RPAREN || qk == (uchar)TK_RBRACK) { if (depth > 0) depth--; }
            else if (depth == 0 && qk == (uchar)TK_QUEST) qdepth++;
            else if (depth == 0 && qk == (uchar)TK_ELLIPSIS && ell == 0xFFFFFFFFu) ell = q;
            else if (depth == 0 && qk == (uchar)TK_COLON) {
                if (qdepth > 0) qdepth--;
                else { colon = q; found = 1u; break; }
            }
            else if (depth == 0 && (qk == (uchar)TK_SEMI || qk == (uchar)TK_RBRACE)) break;
            q++;
        }
        if (found == 0u) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        ulong cval = 0UL; uint ok = 0u;
        ulong hval = 0UL; uint hok = 0u;
        uint is_range = (ell != 0xFFFFFFFFu && ell > p + 1u && ell + 1u < colon) ? 1u : 0u;
        if (is_range != 0u) {
            cg_eval_const_range(E, p + 1u, ell, &cval, &ok);
            if (E->fatal) return;
            cg_eval_const_range(E, ell + 1u, colon, &hval, &hok);
            if (E->fatal) return;
            if (ok == 0u || hok == 0u) { cg_set_error(E, CG_ERR_SYNTAX, p + 1u); return; }
            hval = (ulong)(long)hval;
        } else {
            cg_eval_const_range(E, p + 1u, colon, &cval, &ok);
            if (E->fatal) return;
            if (ok == 0u) { cg_set_error(E, CG_ERR_SYNTAX, p + 1u); return; }
            hval = cval;
        }
        if (E->sw_case_top >= (uint)CG_MAX_SWITCH_CASES) { cg_set_overflow(E, CG_OVF_SCRATCH); return; }
        uint ctid = sw->pad;
        // extend case value according to promoted controlling type
        if (cg_tsize(E, ctid) <= 4u) {
            if (cg_is_unsigned_tid(E, ctid) != 0u) {
                cval &= 0xFFFFFFFFUL;
                hval &= 0xFFFFFFFFUL;
            } else {
                cval = (ulong)(long)(int)(uint)(cval & 0xFFFFFFFFUL);
                hval = (ulong)(long)(int)(uint)(hval & 0xFFFFFFFFUL);
            }
        }
        uint lid = cg_new_label(E);
        uint cidx = E->sw_case_top++;
        sw->num_cases++;
        E->sw_cases[cidx].value = (long)cval;
        E->sw_cases[cidx].end_value = (long)hval;
        E->sw_cases[cidx].label_id = lid;
        E->sw_cases[cidx].is_range = is_range;
        cg_label_op(E, lid);
        E->pos = colon + 1u;
        return;
    }
    if (k == (uchar)TK_IDENT && E->tok_len[p] == 9u) {
        uint lo = E->tok_off[p];
        if (E->src[lo]=='_' && E->src[lo+1]=='_' && E->src[lo+2]=='l' && E->src[lo+3]=='a' &&
            E->src[lo+4]=='b' && E->src[lo+5]=='e' && E->src[lo+6]=='l' && E->src[lo+7]=='_' && E->src[lo+8]=='_') {
            uint q = p + 1u;
            while (q <= E->body_end && cgk(E, q) != (uchar)TK_SEMI && cgk(E, q) != (uchar)TK_EOF) {
                if (cgk(E, q) == (uchar)TK_IDENT) {
                    uint no = E->tok_off[q], nl = E->tok_len[q];
                    ulong nh = decl_hash_src(E->src, no, nl);
                    uint lid = cg_new_label(E);
                    cg_add_local(E, no, nl, nh, TID_VOID, (int)lid, CG_LF_LABEL, 0u, 0u);
                }
                q++;
            }
            if (cgk(E, q) == (uchar)TK_SEMI) q++;
            E->pos = q;
            cg_pop(E);
            return;
        }
    }
    if (k == (uchar)TK_IDENT && cgk(E, p + 1u) == (uchar)TK_COLON) {
        uint off = E->tok_off[p], len = E->tok_len[p];
        ulong h = decl_hash_src(E->src, off, len);
        int lli = cg_find_local_label(E, off, len, h);
        if (lli >= 0) {
            uint lid = (uint)cg_locals(E)[lli].off;
            cg_locals(E)[lli].static_idx = 1u;
            cg_label_op(E, lid);
            E->pos = p + 2u;
            return;
        }
        uint is_new = 0u;
        uint lid = cg_get_goto_label(E, off, len, h, &is_new);
        if (E->fatal) return;
        if (is_new == 0u) {
            // already declared: check duplicate definition
            int gi = cg_find_goto(E, off, len, h);
            if (gi >= 0 && E->gotos[gi].defined != 0u) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
            if (gi >= 0) E->gotos[gi].defined = 1u;
        } else {
            int gi = cg_find_goto(E, off, len, h);
            if (gi >= 0) E->gotos[gi].defined = 1u;
        }
        cg_label_op(E, lid);
        E->pos = p + 2u;
        return;
    }
    if (k == (uchar)TK_IF) {
        E->pos = p + 1u;
        uint idx = cg_push(E, (uchar)SF_IF);
        if (idx == 0xFFFFFFFFu) return;
        F->state = 1u;
        return;
    }
    if (k == (uchar)TK_STATIC_ASSERT) {
        uint q = p + 1u;
        if (cgk(E, q) == (uchar)TK_LPAREN) {
            uint m = cg_find_match(E, q);
            q = (m > q && m <= E->body_end) ? (m + 1u) : (q + 1u);
        }
        if (cgk(E, q) == (uchar)TK_SEMI) q++;
        E->pos = q;
        cg_pop(E);
        return;
    }
    if (k == (uchar)TK_ASM) {
        uint idx = cg_push(E, (uchar)FR_ASM);
        if (idx == 0xFFFFFFFFu) return;
        F->state = 1u;
        return;
    }
    if (k == (uchar)TK_WHILE) {
        E->pos = p + 1u;
        uint idx = cg_push(E, (uchar)SF_WHILE);
        if (idx == 0xFFFFFFFFu) return;
        F->state = 1u;
        return;
    }
    if (k == (uchar)TK_DO) {
        E->pos = p + 1u;
        uint idx = cg_push(E, (uchar)SF_DO);
        if (idx == 0xFFFFFFFFu) return;
        F->state = 1u;
        return;
    }
    if (k == (uchar)TK_FOR) {
        E->pos = p + 1u;
        uint idx = cg_push(E, (uchar)SF_FOR);
        if (idx == 0xFFFFFFFFu) return;
        F->state = 1u;
        return;
    }
    if (k == (uchar)TK_SWITCH) {
        E->pos = p + 1u;
        uint idx = cg_push(E, (uchar)SF_SWITCH);
        if (idx == 0xFFFFFFFFu) return;
        F->state = 1u;
        return;
    }
    if (k == (uchar)TK_RETURN) {
        E->pos = p + 1u;
        uint idx = cg_push(E, (uchar)SF_RETURN);
        if (idx == 0xFFFFFFFFu) return;
        F->state = 1u;
        return;
    }
    if (k == (uchar)TK_BREAK) {
        E->pos = p + 1u;
        if (cgk(E, E->pos) != (uchar)TK_SEMI) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        if (E->loop_count == 0u) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        uint bl = E->loops[E->loop_count - 1u].break_label;
        cg_emit_cleanups(E, (int)E->loops[E->loop_count - 1u].num_locals);
        cg_branch(E, bl);
        cg_pop(E);
        return;
    }
    if (k == (uchar)TK_CONTINUE) {
        E->pos = p + 1u;
        if (cgk(E, E->pos) != (uchar)TK_SEMI) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        int found = -1;
        for (int i = (int)E->loop_count - 1; i >= 0; i--) {
            if (E->loops[i].is_switch == 0u) { found = i; break; }
        }
        if (found < 0) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        cg_emit_cleanups(E, (int)E->loops[found].num_locals);
        cg_branch(E, E->loops[found].continue_label);
        cg_pop(E);
        return;
    }
    if (k == (uchar)TK_GOTO) {
        E->pos = p + 1u;
        if (cgk(E, E->pos) != (uchar)TK_IDENT) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        uint off = E->tok_off[E->pos], len = E->tok_len[E->pos];
        ulong h = decl_hash_src(E->src, off, len);
        uint lid = cg_get_goto_label(E, off, len, h, 0);
        if (E->fatal) return;
        E->pos++;
        if (cgk(E, E->pos) != (uchar)TK_SEMI) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_branch(E, lid);
        cg_pop(E);
        return;
    }
    if (cg_looks_like_decl_start(E, p)) {
        uint idx = cg_push(E, (uchar)FR_DECL);
        if (idx == 0xFFFFFFFFu) return;
        F->state = 1u;
        return;
    }
    uint idx = cg_push(E, (uchar)FR_EXPR);
    if (idx == 0xFFFFFFFFu) return;
    F->state = 2u;
}

inline uint cg_range_has_label(device CgEnv* E, uint s, uint e) {
    int dp = 0, db = 0;
    for (uint q = s; q < e; q++) {
        uchar k = cgk(E, q);
        if (k == (uchar)TK_LPAREN) dp++;
        else if (k == (uchar)TK_RPAREN && dp > 0) dp--;
        else if (k == (uchar)TK_LBRACK) db++;
        else if (k == (uchar)TK_RBRACK && db > 0) db--;
        else if (dp == 0 && db == 0) {
            if (k == (uchar)TK_CASE || k == (uchar)TK_DEFAULT) return 1u;
            if (k == (uchar)TK_IDENT && q + 1u < e && cgk(E, q + 1u) == (uchar)TK_COLON) return 1u;
        }
    }
    return 0u;
}

inline uint cg_cond_is_const_zero(device CgEnv* E, uint s, uint e) {
    uint guard = 0u;
    while (s < e && guard < 8u && E->tok_kind[s] == (uchar)TK_LPAREN && cg_find_match(E, s) == e - 1u) {
        s++; e--; guard++;
    }
    if (s >= e) return 0u;
    uint seg_s = s;
    int dp = 0, db = 0, dc = 0;
    for (uint q = s; q <= e; q++) {
        uchar k = (q < e) ? E->tok_kind[q] : (uchar)TK_EOF;
        if (q < e) {
            if (k == (uchar)TK_LPAREN) { dp++; continue; }
            if (k == (uchar)TK_RPAREN && dp > 0) { dp--; continue; }
            if (k == (uchar)TK_LBRACK) { db++; continue; }
            if (k == (uchar)TK_RBRACK && db > 0) { db--; continue; }
            if (k == (uchar)TK_LBRACE) { dc++; continue; }
            if (k == (uchar)TK_RBRACE && dc > 0) { dc--; continue; }
            if (dp != 0 || db != 0 || dc != 0) continue;
            if (k == (uchar)TK_LOR || k == (uchar)TK_QUEST || k == (uchar)TK_COMMA) return 0u;
            if (k != (uchar)TK_LAND) continue;
        }
        // Check segment [seg_s .. q)
        if (q > seg_s) {
            CgCVal cv = cg_eval_const_cval(E, seg_s, q);
            if (!E->fatal && cv.ok != 0u && !cv.is_float && cg_cval_bits(cv) == 0UL) {
                return 1u;
            }
            // Only keep scanning past this segment if it has no side effects.
            for (uint r = seg_s; r < q; r++) {
                uchar rk = E->tok_kind[r];
                if (rk == (uchar)TK_ASSIGN || rk == (uchar)TK_INC || rk == (uchar)TK_DEC ||
                    rk == (uchar)TK_LBRACE ||
                    (rk >= (uchar)TK_MUL_ASSIGN && rk <= (uchar)TK_OR_ASSIGN) ||
                    (rk == (uchar)TK_IDENT && r + 1u < q && E->tok_kind[r + 1u] == (uchar)TK_LPAREN)) {
                    return 0u;
                }
            }
        }
        seg_s = q + 1u;
    }
    return 0u;
}

inline void cg_step_if(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 0u) {
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        uint lp = E->pos;
        uint rp = cg_find_match(E, lp);
        if (rp > lp && rp <= E->body_end) {
            CgCVal cv = cg_eval_const_cval(E, lp + 1u, rp);
            uint forced_zero = (!E->fatal && cv.ok == 0u) ? cg_cond_is_const_zero(E, lp + 1u, rp) : 0u;
            if (!E->fatal && (cv.ok != 0u || forced_zero != 0u)) {
                uint truth = 0u;
                if (forced_zero == 0u) {
                    if (cv.is_float) truth = ((cv.u & 0x7FFFFFFFFFFFFFFFUL) != 0UL) ? 1u : 0u;
                    else truth = (cg_cval_bits(cv) != 0UL) ? 1u : 0u;
                }
                uint body_start = rp + 1u;
                if (truth == 0u) {
                    uint body_end = cg_skip_stmt(E, body_start);
                    if (cg_range_has_label(E, body_start, body_end) == 0u) {
                        E->pos = body_end;
                        if (cgk(E, E->pos) == (uchar)TK_ELSE) {
                            E->pos++;
                            cg_push(E, (uchar)SF_STMT);
                            F->state = 4u;
                            return;
                        }
                        E->last_stmt_returned = 0u;
                        cg_pop(E);
                        return;
                    }
                } else {
                    uint then_end = cg_skip_stmt(E, body_start);
                    uint else_has_lbl = 0u;
                    if (cgk(E, then_end) == (uchar)TK_ELSE) {
                        uint else_end = cg_skip_stmt(E, then_end + 1u);
                        else_has_lbl = cg_range_has_label(E, then_end + 1u, else_end);
                    }
                    if (else_has_lbl == 0u) {
                        E->pos = body_start;
                        cg_push(E, (uchar)SF_STMT);
                        F->state = 5u;
                        return;
                    }
                }
            }
        }
        E->last_stmt_returned = 0u;
        E->pos = lp + 1u;
        cg_push(E, (uchar)FR_EXPR);
        F->state = 1u;
        return;
    }
    if (F->state == 4u) { cg_pop(E); return; }
    if (F->state == 5u) {
        if (cgk(E, E->pos) == (uchar)TK_ELSE) {
            E->pos = cg_skip_stmt(E, E->pos + 1u);
        }
        cg_pop(E);
        return;
    }
    if (F->state == 1u) {
        CgVal cond = E->ret_val;
        if (cgk(E, E->pos) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        uint else_l = cg_new_label(E);
        uint end_l = cg_new_label(E);
        F->a = else_l; F->b = end_l;
        cg_branch_if_false(E, cond, else_l);
        uint idx = cg_push(E, (uchar)SF_STMT);
        if (idx == 0xFFFFFFFFu) return;
        F->state = 2u;
        return;
    }
    if (F->state == 2u) {
        if (cgk(E, E->pos) == (uchar)TK_ELSE) {
            E->pos++;
            cg_branch(E, F->b);
            cg_label_op(E, F->a);
            E->last_stmt_returned = 0u;
            cg_push(E, (uchar)SF_STMT);
            F->state = 3u;
            return;
        }
        cg_label_op(E, F->a);
        E->last_stmt_returned = 0u;
        cg_pop(E);
        return;
    }
    // state 3: else body done
    cg_label_op(E, F->b);
    E->last_stmt_returned = 0u;
    cg_pop(E);
}

inline void cg_step_while(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 0u) {
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        uint start = cg_new_label(E);
        uint end = cg_new_label(E);
        F->a = start; F->b = end;
        if (E->loop_count >= (uint)CG_MAX_LOOPS) { cg_set_overflow(E, CG_OVF_SCRATCH); return; }
        E->loops[E->loop_count].break_label = end;
        E->loops[E->loop_count].continue_label = start;
        E->loops[E->loop_count].is_switch = 0u;
        E->loops[E->loop_count].num_locals = (uint)E->num_locals;
        E->loop_count++;
        cg_label_op(E, start);
        cg_push(E, (uchar)FR_EXPR);
        F->state = 1u;
        return;
    }
    if (F->state == 1u) {
        CgVal cond = E->ret_val;
        if (cgk(E, E->pos) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_branch_if_false(E, cond, F->b);
        cg_push(E, (uchar)SF_STMT);
        F->state = 2u;
        return;
    }
    cg_branch(E, F->a);
    cg_label_op(E, F->b);
    if (E->loop_count > 0u) E->loop_count--;
    E->last_stmt_returned = 0u;
    cg_pop(E);
}

inline void cg_step_do(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 0u) {
        uint start = cg_new_label(E);
        uint condl = cg_new_label(E);
        uint end = cg_new_label(E);
        F->a = start; F->b = condl; F->c = end;
        if (E->loop_count >= (uint)CG_MAX_LOOPS) { cg_set_overflow(E, CG_OVF_SCRATCH); return; }
        E->loops[E->loop_count].break_label = end;
        E->loops[E->loop_count].continue_label = condl;
        E->loops[E->loop_count].is_switch = 0u;
        E->loops[E->loop_count].num_locals = (uint)E->num_locals;
        E->loop_count++;
        cg_label_op(E, start);
        cg_push(E, (uchar)SF_STMT);
        F->state = 1u;
        return;
    }
    if (F->state == 1u) {
        if (cgk(E, E->pos) != (uchar)TK_WHILE) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        uint lp = E->pos;
        uint rp = cg_find_match(E, lp);
        if (rp > lp && rp <= E->body_end && cg_cond_is_const_zero(E, lp + 1u, rp) != 0u) {
            E->pos = rp + 1u;
            if (cgk(E, E->pos) != (uchar)TK_SEMI) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
            E->pos++;
            cg_label_op(E, F->b);
            cg_label_op(E, F->c);
            if (E->loop_count > 0u) E->loop_count--;
            E->last_stmt_returned = 0u;
            cg_pop(E);
            return;
        }
        E->pos++;
        cg_label_op(E, F->b);
        cg_push(E, (uchar)FR_EXPR);
        F->state = 2u;
        return;
    }
    CgVal cond = E->ret_val;
    if (cgk(E, E->pos) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
    E->pos++;
    if (cgk(E, E->pos) != (uchar)TK_SEMI) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
    E->pos++;
    cg_branch_if_true(E, cond, F->a);
    cg_label_op(E, F->c);
    if (E->loop_count > 0u) E->loop_count--;
    E->last_stmt_returned = 0u;
    cg_pop(E);
}

inline void cg_step_for(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 0u) {
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        uint lparen = E->pos;
        uint close = cg_find_match(E, lparen);
        if (close <= lparen) { cg_set_error(E, CG_ERR_SYNTAX, lparen); return; }
        // find top-level semicolons
        uint semi1 = 0xFFFFFFFFu, semi2 = 0xFFFFFFFFu;
        int depth = 0;
        for (uint q = lparen + 1u; q < close; q++) {
            uchar qk = cgk(E, q);
            if (qk == (uchar)TK_LPAREN || qk == (uchar)TK_LBRACK || qk == (uchar)TK_LBRACE) depth++;
            else if (qk == (uchar)TK_RPAREN || qk == (uchar)TK_RBRACK || qk == (uchar)TK_RBRACE) { if (depth > 0) depth--; }
            else if (depth == 0 && qk == (uchar)TK_SEMI) {
                if (semi1 == 0xFFFFFFFFu) semi1 = q;
                else { semi2 = q; break; }
            }
        }
        if (semi1 == 0xFFFFFFFFu || semi2 == 0xFFFFFFFFu) { cg_set_error(E, CG_ERR_SYNTAX, lparen); return; }
        F->a = lparen + 1u; // init start
        F->b = semi1;
        F->c = semi2;
        F->d = close;
        F->l0 = (long)E->num_locals;
        E->pos = lparen + 1u;
        if (lparen + 1u >= semi1) {
            E->pos = semi1 + 1u;
            F->state = 3u;
            return;
        }
        if (cg_looks_like_decl_start(E, lparen + 1u)) {
            cg_push(E, (uchar)FR_DECL);
            F->state = 1u;
        } else {
            cg_push(E, (uchar)FR_EXPR);
            F->state = 2u;
        }
        return;
    }
    if (F->state == 1u) { // init decl done
        F->state = 3u;
        return;
    }
    if (F->state == 2u) { // init expr done
        if (cgk(E, E->pos) != (uchar)TK_SEMI) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        F->state = 3u;
        return;
    }
    if (F->state == 3u) {
        uint start = cg_new_label(E);
        uint cont = cg_new_label(E);
        uint end = cg_new_label(E);
        F->e = start; F->f = cont; F->g = end;
        cg_label_op(E, start);
        if (F->b + 1u < F->c) {
            E->pos = F->b + 1u;
            cg_push(E, (uchar)FR_EXPR);
            F->state = 4u;
            return;
        }
        E->pos = F->c + 1u;
        F->state = 5u;
        return;
    }
    if (F->state == 4u) { // cond parsed
        CgVal cond = E->ret_val;
        if (cgk(E, E->pos) != (uchar)TK_SEMI) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_branch_if_false(E, cond, F->g);
        F->state = 5u;
        return;
    }
    if (F->state == 5u) {
        // F->a init_start no longer needed; use F->a=step_start, F->b=step_end? We need keep semis:
        // store step_start/step_end in F->h and F->k0, header close in F->d
        F->h = F->c + 1u;
        F->k0 = F->d;
        E->pos = F->d + 1u;
        if (E->loop_count >= (uint)CG_MAX_LOOPS) { cg_set_overflow(E, CG_OVF_SCRATCH); return; }
        E->loops[E->loop_count].break_label = F->g;
        E->loops[E->loop_count].continue_label = F->f;
        E->loops[E->loop_count].is_switch = 0u;
        E->loops[E->loop_count].num_locals = (uint)E->num_locals;
        E->loop_count++;
        cg_push(E, (uchar)SF_STMT);
        F->state = 6u;
        return;
    }
    if (F->state == 6u) { // body done
        F->l1 = (long)E->pos; // resume after body
        cg_label_op(E, F->f);
        if (F->h < F->k0) {
            E->pos = F->h;
            cg_push(E, (uchar)FR_EXPR);
            F->state = 7u;
            return;
        }
        cg_branch(E, F->e);
        cg_label_op(E, F->g);
        if (E->loop_count > 0u) E->loop_count--;
        cg_emit_cleanups(E, (int)F->l0);
        E->num_locals = (int)F->l0;
        E->last_stmt_returned = 0u;
        cg_pop(E);
        return;
    }
    // state 7: step expr done
    E->pos = (uint)F->l1;
    cg_branch(E, F->e);
    cg_label_op(E, F->g);
    if (E->loop_count > 0u) E->loop_count--;
    cg_emit_cleanups(E, (int)F->l0);
    E->num_locals = (int)F->l0;
    E->last_stmt_returned = 0u;
    cg_pop(E);
}

inline void cg_step_switch(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 0u) {
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        uint lp = E->pos;
        uint rp = cg_find_match(E, lp);
        // Constant-switch dead-arm pruning (e.g. Linux switch(sizeof(*p)) { case 1..8: ... default: __bad_size_call_parameter(); })
        if (rp > lp && rp <= E->body_end && cgk(E, rp + 1u) == (uchar)TK_LBRACE) {
            CgCVal scv = cg_eval_const_cval(E, lp + 1u, rp);
            if (!E->fatal && scv.ok != 0u && !scv.is_float) {
                uint lb = rp + 1u;
                uint rb = cg_find_match(E, lb);
                if (rb > lb && rb <= E->body_end) {
                    bool has_goto_lbl = false;
                    {
                        int dp = 0, db = 0;
                        for (uint q = lb + 1u; q < rb; q++) {
                            uchar qk = cgk(E, q);
                            if (qk == (uchar)TK_LPAREN) dp++;
                            else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
                            else if (qk == (uchar)TK_LBRACK) db++;
                            else if (qk == (uchar)TK_RBRACK && db > 0) db--;
                            else if (dp == 0 && db == 0 && qk == (uchar)TK_IDENT &&
                                     q + 1u < rb && cgk(E, q + 1u) == (uchar)TK_COLON) {
                                has_goto_lbl = true; break;
                            }
                        }
                    }
                    if (!has_goto_lbl) {
                        long target = cg_cval_signed(scv);
                        uint matched_pos = 0xFFFFFFFFu;
                        uint default_pos = 0xFFFFFFFFu;
                        bool parse_ok = true;
                        int dp = 0, db = 0, dc = 0;
                        for (uint q = lb + 1u; q < rb; q++) {
                            uchar qk = cgk(E, q);
                            if (qk == (uchar)TK_LPAREN) { dp++; continue; }
                            if (qk == (uchar)TK_RPAREN && dp > 0) { dp--; continue; }
                            if (qk == (uchar)TK_LBRACK) { db++; continue; }
                            if (qk == (uchar)TK_RBRACK && db > 0) { db--; continue; }
                            if (qk == (uchar)TK_LBRACE) { dc++; continue; }
                            if (qk == (uchar)TK_RBRACE && dc > 0) { dc--; continue; }
                            if (dp != 0 || db != 0 || dc != 0) continue;
                            if (qk == (uchar)TK_DEFAULT && q + 1u < rb && cgk(E, q + 1u) == (uchar)TK_COLON) {
                                default_pos = q + 2u;
                                q++;
                            } else if (qk == (uchar)TK_CASE) {
                                uint col = q + 1u;
                                int cdp = 0, cdb = 0, cqd = 0;
                                while (col < rb) {
                                    uchar ck = cgk(E, col);
                                    if (ck == (uchar)TK_LPAREN) cdp++;
                                    else if (ck == (uchar)TK_RPAREN && cdp > 0) cdp--;
                                    else if (ck == (uchar)TK_LBRACK) cdb++;
                                    else if (ck == (uchar)TK_RBRACK && cdb > 0) cdb--;
                                    else if (cdp == 0 && cdb == 0 && ck == (uchar)TK_QUEST) cqd++;
                                    else if (cdp == 0 && cdb == 0 && ck == (uchar)TK_COLON) {
                                        if (cqd > 0) cqd--;
                                        else break;
                                    }
                                    col++;
                                }
                                if (col >= rb) { parse_ok = false; break; }
                                uint cell = 0xFFFFFFFFu;
                                {
                                    int edp = 0, edb = 0;
                                    for (uint eq = q + 1u; eq < col; eq++) {
                                        uchar ek = cgk(E, eq);
                                        if (ek == (uchar)TK_LPAREN) edp++;
                                        else if (ek == (uchar)TK_RPAREN && edp > 0) edp--;
                                        else if (ek == (uchar)TK_LBRACK) edb++;
                                        else if (ek == (uchar)TK_RBRACK && edb > 0) edb--;
                                        else if (edp == 0 && edb == 0 && ek == (uchar)TK_ELLIPSIS) {
                                            cell = eq; break;
                                        }
                                    }
                                }
                                if (cell != 0xFFFFFFFFu) {
                                    CgCVal kvlo = cg_eval_const_cval(E, q + 1u, cell);
                                    CgCVal kvhi = cg_eval_const_cval(E, cell + 1u, col);
                                    if (E->fatal || kvlo.ok == 0u || kvhi.ok == 0u ||
                                        kvlo.is_float || kvhi.is_float) { parse_ok = false; break; }
                                    long lo = cg_cval_signed(kvlo);
                                    long hi = cg_cval_signed(kvhi);
                                    if (lo <= target && target <= hi && matched_pos == 0xFFFFFFFFu) {
                                        matched_pos = col + 1u;
                                    }
                                } else {
                                    CgCVal kv = cg_eval_const_cval(E, q + 1u, col);
                                    if (E->fatal || kv.ok == 0u || kv.is_float) { parse_ok = false; break; }
                                    if (cg_cval_signed(kv) == target && matched_pos == 0xFFFFFFFFu) {
                                        matched_pos = col + 1u;
                                    }
                                }
                                q = col;
                            }
                        }
                        if (parse_ok) {
                            uint arm_s = (matched_pos != 0xFFFFFFFFu) ? matched_pos : default_pos;
                            if (arm_s == 0xFFFFFFFFu) {
                                E->pos = rb + 1u;
                                E->last_stmt_returned = 0u;
                                cg_pop(E);
                                return;
                            }
                            if (E->loop_count >= (uint)CG_MAX_LOOPS) { cg_set_overflow(E, CG_OVF_SCRATCH); return; }
                            uint brk_l = cg_new_label(E);
                            E->loops[E->loop_count].break_label = brk_l;
                            E->loops[E->loop_count].continue_label = 0xFFFFFFFFu;
                            E->loops[E->loop_count].is_switch = 1u;
                            E->loops[E->loop_count].num_locals = (uint)E->num_locals;
                            E->loop_count++;
                            F->a = brk_l;
                            F->b = rb;
                            F->c = (uint)E->num_locals;
                            E->pos = arm_s;
                            F->state = 3u;
                            return;
                        }
                    }
                }
            }
        }
        E->pos++;
        cg_push(E, (uchar)FR_EXPR);
        F->state = 1u;
        return;
    }
    if (F->state == 3u) {
        uint rb = F->b;
        while (E->pos < rb) {
            uchar pk = cgk(E, E->pos);
            if (pk == (uchar)TK_DEFAULT && E->pos + 1u < rb && cgk(E, E->pos + 1u) == (uchar)TK_COLON) {
                E->pos += 2u; continue;
            }
            if (pk == (uchar)TK_CASE) {
                uint col = E->pos + 1u;
                int cdp = 0, cdb = 0, cqd = 0;
                while (col < rb) {
                    uchar ck = cgk(E, col);
                    if (ck == (uchar)TK_LPAREN) cdp++;
                    else if (ck == (uchar)TK_RPAREN && cdp > 0) cdp--;
                    else if (ck == (uchar)TK_LBRACK) cdb++;
                    else if (ck == (uchar)TK_RBRACK && cdb > 0) cdb--;
                    else if (cdp == 0 && cdb == 0 && ck == (uchar)TK_QUEST) cqd++;
                    else if (cdp == 0 && cdb == 0 && ck == (uchar)TK_COLON) {
                        if (cqd > 0) cqd--;
                        else break;
                    }
                    col++;
                }
                if (col < rb) { E->pos = col + 1u; continue; }
            }
            break;
        }
        if (E->pos >= rb || cgk(E, E->pos) == (uchar)TK_RBRACE || cgk(E, E->pos) == (uchar)TK_BREAK) {
            cg_emit_cleanups(E, (int)F->c);
            E->num_locals = (int)F->c;
            cg_label_op(E, F->a);
            if (E->loop_count > 0u) E->loop_count--;
            E->pos = rb + 1u;
            E->last_stmt_returned = 0u;
            cg_pop(E);
            return;
        }
        E->last_stmt_returned = 0u;
        cg_push(E, (uchar)SF_STMT);
        return;
    }
    if (F->state == 1u) {
        CgVal cond = E->ret_val;
        if (cgk(E, E->pos) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        uint pt = cg_int_promote(E, cond.tid);
        CgVal cv = cg_convert(E, cond, pt);
        int cond_slot = cg_alloc_perm_frame(E, 8u, 8u);
        cg_load_x(E, (uchar)A64_X0, cv.slot, pt);
        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)cond_slot);
        if (E->switch_count >= (uint)CG_MAX_SWITCH) { cg_set_overflow(E, CG_OVF_SCRATCH); return; }
        if (E->loop_count >= (uint)CG_MAX_LOOPS) { cg_set_overflow(E, CG_OVF_SCRATCH); return; }
        uint si = E->switch_count++;
        CgSwitchCtx* sw = &E->switches[si];
        sw->active = 1u;
        sw->cond_slot = cond_slot;
        sw->default_label = 0xFFFFFFFFu;
        sw->break_label = cg_new_label(E);
        sw->dispatch_label = cg_new_label(E);
        sw->case_base = E->sw_case_top;
        sw->num_cases = 0u;
        sw->pad = pt;
        F->a = si;
        cg_branch(E, sw->dispatch_label);
        E->loops[E->loop_count].break_label = sw->break_label;
        E->loops[E->loop_count].continue_label = 0xFFFFFFFFu;
        E->loops[E->loop_count].is_switch = 1u;
        E->loops[E->loop_count].num_locals = (uint)E->num_locals;
        E->loop_count++;
        cg_push(E, (uchar)SF_STMT);
        F->state = 2u;
        return;
    }
    // state 2: body done
    uint si = F->a;
    CgSwitchCtx* sw = &E->switches[si];
    cg_branch(E, sw->break_label);
    cg_label_op(E, sw->dispatch_label);
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)sw->cond_slot);
    {
        uint sw_uns = cg_is_unsigned_tid(E, sw->pad);
        uchar cc_lt = (sw_uns != 0u) ? (uchar)A64_CC_CC : (uchar)A64_CC_LT;
        uchar cc_le = (sw_uns != 0u) ? (uchar)A64_CC_LS : (uchar)A64_CC_LE;
        for (uint i = 0u; i < sw->num_cases; i++) {
            uint cidx = sw->case_base + i;
            if (E->sw_cases[cidx].is_range != 0u) {
                uint skip_l = cg_new_label(E);
                cg_mov_imm64(E, (uchar)A64_X1, (ulong)E->sw_cases[cidx].value);
                cg_cmp64(E, (uchar)A64_X0, (uchar)A64_X1);
                cg_bcond(E, cc_lt, skip_l);
                cg_mov_imm64(E, (uchar)A64_X1, (ulong)E->sw_cases[cidx].end_value);
                cg_cmp64(E, (uchar)A64_X0, (uchar)A64_X1);
                cg_bcond(E, cc_le, E->sw_cases[cidx].label_id);
                cg_label_op(E, skip_l);
            } else {
                cg_mov_imm64(E, (uchar)A64_X1, (ulong)E->sw_cases[cidx].value);
                cg_cmp64(E, (uchar)A64_X0, (uchar)A64_X1);
                cg_bcond(E, (uchar)A64_CC_EQ, E->sw_cases[cidx].label_id);
            }
        }
    }
    if (sw->default_label != 0xFFFFFFFFu) cg_branch(E, sw->default_label);
    else cg_branch(E, sw->break_label);
    cg_label_op(E, sw->break_label);
    if (E->loop_count > 0u) E->loop_count--;
    E->sw_case_top = sw->case_base;
    sw->active = 0u;
    E->switch_count--;
    E->last_stmt_returned = 0u;
    cg_pop(E);
}

inline void cg_step_return(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 0u) {
        if (cgk(E, E->pos) == (uchar)TK_SEMI) {
            E->pos++;
            cg_emit_cleanups(E, 0);
            cg_emit_return_value(E, cg_make_void_val(), 0u);
            E->last_stmt_returned = 1u;
            cg_pop(E);
            return;
        }
        cg_push(E, (uchar)FR_EXPR);
        F->state = 1u;
        return;
    }
    CgVal v = E->ret_val;
    if (cgk(E, E->pos) != (uchar)TK_SEMI) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
    E->pos++;
    // Materialize return value BEFORE running cleanups so a cleanup mutating the
    // returned local cannot corrupt the return value.
    uint has_any_cleanup = 0u;
    device CgLocal* L = cg_locals(E);
    for (int i = E->num_locals - 1; i >= 0; i--) {
        if (L[i].cleanup_sym != 0xFFFFFFFFu) { has_any_cleanup = 1u; break; }
    }
    if (has_any_cleanup != 0u) {
        CgVal rv = cg_to_rvalue(E, v);
        if (rv.tid != TID_VOID && cg_is_agg_tid(E, rv.tid) != 0u) {
            uint sz = cg_tsize(E, rv.tid); if (sz == 0u) sz = 1u;
            int tmp_obj = cg_alloc_frame(E, (sz + 7u) & ~7u, cg_talign(E, rv.tid));
            int tmp_ptr = cg_addr_of_local_slot(E, tmp_obj);
            cg_emit_copy_bytes(E, tmp_ptr, rv.slot, sz);
            rv.slot = tmp_ptr;
            rv.kind = CG_VK_AGG;
        }
        cg_emit_cleanups(E, 0);
        cg_emit_return_value(E, rv, 1u);
    } else {
        cg_emit_return_value(E, v, 1u);
    }
    E->last_stmt_returned = 1u;
    cg_pop(E);
}

// ============================================================
// Deduce length of unsized local array (T a[] = "..." or { ... })
// ============================================================
inline uint cg_deduce_unsized_array_tid(device CgEnv* E, uint tid, uint init_pos) {
    TypeRec tr = cg_trec(E, tid);
    if (tr.kind != TY_ARRAY || tr.is_complete != 0u) return tid;
    uint et = tr.base;
    uchar ek = cg_kind(E, et);
    uint p = init_pos;
    // String literal initializer for char/unsigned char array: char s[] = "abc" or {"abc"}
    if ((ek == TY_I8 || ek == TY_U8) &&
        (cgk(E, p) == (uchar)TK_STR || (cgk(E, p) == (uchar)TK_LBRACE && cgk(E, p + 1u) == (uchar)TK_STR))) {
        if (cgk(E, p) == (uchar)TK_LBRACE) p++;
        uint total = 0u;
        while (p <= E->body_end && cgk(E, p) == (uchar)TK_STR) {
            uint wn = 0u;
            decl_decode_str_token(E->src, E->tok_off[p], E->tok_len[p],
                                  (device uchar*)0, 0xFFFFFFFFu, &wn);
            total += wn;
            p++;
        }
        return cg_make_array(E, et, total + 1u);
    }
    if (cgk(E, p) == (uchar)TK_LBRACE) {
        uint end_b = cg_find_match(E, p);
        if (end_b <= p) return tid;
        uint q = p + 1u;
        uint cur = 0u;
        uint max_len = 0u;
        uint guard = 0u;
        while (q < end_b && guard < 16384u) {
            guard++;
            if (cgk(E, q) == (uchar)TK_LBRACK) {
                uint m = cg_find_match(E, q);
                if (m > q && m < end_b) {
                    uint ell = cg_find_top_ellipsis(E, q + 1u, m);
                    ulong idx = 0UL;
                    if (ell < m) {
                        ulong hi = 0UL;
                        if (cg_designator_const_u64(E, q + 1u, ell, &idx) != 0u &&
                            cg_designator_const_u64(E, ell + 1u, m, &hi) != 0u &&
                            hi < 0x1000000UL) cur = (uint)hi;
                    } else {
                        if (cg_designator_const_u64(E, q + 1u, m, &idx) != 0u && idx < 0x1000000UL)
                            cur = (uint)idx;
                    }
                    q = m + 1u;
                    if (q < end_b && cgk(E, q) == (uchar)TK_ASSIGN) q++;
                }
            }
            if (cur + 1u > max_len) max_len = cur + 1u;
            cur++;
            // Skip to next top-level comma or end_b
            int dp = 0, db = 0, dc = 0;
            while (q < end_b) {
                uchar k = cgk(E, q);
                if (k == (uchar)TK_LPAREN) dp++;
                else if (k == (uchar)TK_RPAREN && dp > 0) dp--;
                else if (k == (uchar)TK_LBRACK) db++;
                else if (k == (uchar)TK_RBRACK && db > 0) db--;
                else if (k == (uchar)TK_LBRACE) dc++;
                else if (k == (uchar)TK_RBRACE && dc > 0) dc--;
                else if (k == (uchar)TK_COMMA && dp == 0 && db == 0 && dc == 0) { q++; break; }
                q++;
            }
        }
        if (max_len == 0u) max_len = 1u;
        return cg_make_array(E, et, max_len);
    }
    return tid;
}

// Conservative lexical check: does the identifier occur later in the function body in an
// assigning / address-taken / increment context that could change its runtime value?
inline uint cg_local_may_be_mutated(device CgEnv* E, uint name_off, uint name_len, uint from_pos) {
    for (uint q = from_pos; q <= E->body_end; q++) {
        if (cgk(E, q) != (uchar)TK_IDENT) continue;
        if (E->tok_len[q] != name_len) continue;
        uint to = E->tok_off[q];
        uint eq = 1u;
        for (uint i = 0u; i < name_len; i++) {
            if (E->src[to + i] != E->src[name_off + i]) { eq = 0u; break; }
        }
        if (eq == 0u) continue;
        uchar prv = (q > 0u) ? cgk(E, q - 1u) : (uchar)TK_EOF;
        uchar nxt = (q < E->body_end) ? cgk(E, q + 1u) : (uchar)TK_EOF;
        if (prv == (uchar)TK_AMP || prv == (uchar)TK_INC || prv == (uchar)TK_DEC) return 1u;
        if (nxt == (uchar)TK_ASSIGN || nxt == (uchar)TK_INC || nxt == (uchar)TK_DEC) return 1u;
        if (nxt >= (uchar)TK_MUL_ASSIGN && nxt <= (uchar)TK_OR_ASSIGN) return 1u;
    }
    return 0u;
}

// ============================================================
// Local declaration frame
// ============================================================
inline void cg_step_decl(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 0u) {
        uint p = E->pos;
        uint flags = 0u;
        uint guard = 0u;
        uint decl_align = 0u;
        uint decl_cleanup = 0xFFFFFFFFu;
        E->pending_decl_align = 0u;
        E->pending_decl_cleanup = 0xFFFFFFFFu;
        while (p <= E->body_end && guard < 64u) {
            guard++;
            if (cg_is_pragma_ident(E, p) != 0u) { p = cg_skip_pragma_stmt(E, p); continue; }
            uchar k = cgk(E, p);
            if (k == (uchar)TK_STATIC) { flags |= 1u; p++; continue; }
            if (k == (uchar)TK_TYPEDEF) { flags |= 2u; p++; continue; }
            if (k == (uchar)TK_EXTERN) { flags |= 4u; p++; continue; }
            if (k == (uchar)TK_CONST) { flags |= 0x100u; p++; continue; }
            if (k == (uchar)TK_VOLATILE) { flags |= 0x200u; p++; continue; }
            if (k == (uchar)TK_REGISTER || k == (uchar)TK_AUTO || k == (uchar)TK_INLINE ||
                k == (uchar)TK_NORETURN || k == (uchar)TK_EXTENSION || k == (uchar)TK_THREAD ||
                k == (uchar)TK_RESTRICT) {
                p++; continue;
            }
            if (k == (uchar)TK_ATTRIBUTE || k == (uchar)TK_ALIGNAS) {
                cg_skip_attrs_full(E, &p, &decl_align, &decl_cleanup);
                continue;
            }
            break;
        }
        if (cgk(E, p) == (uchar)TK_AUTO_TYPE) {
            p++;
            while (p <= E->body_end && (cgk(E, p) == (uchar)TK_CONST || cgk(E, p) == (uchar)TK_VOLATILE ||
                                        cgk(E, p) == (uchar)TK_RESTRICT || cgk(E, p) == (uchar)TK_ATTRIBUTE)) {
                if (cgk(E, p) == (uchar)TK_ATTRIBUTE) { cg_skip_attrs_full(E, &p, &decl_align, &decl_cleanup); continue; }
                p++;
            }
            if (cgk(E, p) != (uchar)TK_IDENT) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
            uint no = E->tok_off[p], nl = E->tok_len[p];
            ulong nh = decl_hash_src(E->src, no, nl);
            p++;
            cg_skip_attrs_full(E, &p, &decl_align, &decl_cleanup);
            if (cgk(E, p) != (uchar)TK_ASSIGN) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
            E->pos = p + 1u;
            F->b = flags;
            F->d = no; F->e = nl; F->l0 = (long)nh;
            F->l1 = (long)((ulong)decl_align | ((ulong)decl_cleanup << 32));
            cg_push(E, (uchar)FR_ASSIGN);
            F->state = 5u;
            return;
        }
        E->pending_decl_align = decl_align;
        E->pending_decl_cleanup = decl_cleanup;
        uint outp = p;
        uint base = cg_specs_leaf(E, p, E->body_end + 1u, &outp);
        if (E->fatal) return;
        if (base == 0xFFFFFFFFu || !cg_tid_valid(E, base)) { cg_set_error(E, CG_ERR_BAD_TYPE, p); return; }
        E->pos = outp;
        F->a = base;
        F->b = flags;
        F->l1 = (long)((ulong)E->pending_decl_align | ((ulong)E->pending_decl_cleanup << 32));
        F->state = 1u;
        return;
    }
    if (F->state == 1u) {
        uint p = E->pos;
        if (p > E->body_end) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        if (cgk(E, p) == (uchar)TK_SEMI) { E->pos = p + 1u; cg_pop(E); return; }
        uint base = F->a;
        uint attr_align = (uint)((ulong)F->l1 & 0xFFFFFFFFUL);
        uint attr_cleanup = (uint)(((ulong)F->l1 >> 32) & 0xFFFFFFFFUL);
        E->pending_decl_align = attr_align;
        E->pending_decl_cleanup = attr_cleanup;
        cg_parse_decl_leaf(E, p, E->body_end + 1u, base, 1u, 0u);
        if (E->fatal) return;
        attr_align = E->pending_decl_align;
        attr_cleanup = E->pending_decl_cleanup;
        CgDeclRes saved = E->dres;
        E->pos = saved.end_pos;
        { uint ap = E->pos; cg_skip_attrs_full(E, &ap, &attr_align, &attr_cleanup); E->pos = ap; }
        int fixed_reg = -1;
        if (cgk(E, E->pos) == (uchar)TK_ASM) {
            uint ap = E->pos + 1u;
            if (cgk(E, ap) == (uchar)TK_LPAREN) {
                uint am = cg_find_match(E, ap);
                if (am > ap && am <= E->body_end) {
                    if (cgk(E, ap + 1u) == (uchar)TK_STR) {
                        fixed_reg = cg_parse_reg_name(E->src, E->tok_off[ap + 1u], E->tok_len[ap + 1u]);
                    }
                    E->pos = am + 1u;
                    uint ap2 = E->pos;
                    cg_skip_attrs_full(E, &ap2, &attr_align, &attr_cleanup);
                    E->pos = ap2;
                }
            }
        }
        cg_drain_param_tasks(E);
        if (E->fatal) return;
        if (saved.have_name == 0u) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        F->c = saved.tid;
        F->d = saved.name_off;
        F->e = saved.name_len;
        F->l0 = (long)saved.name_hash;
        F->f = saved.is_vla;
        F->g = saved.vla_start;
        F->h = saved.vla_end;
        F->k0 = saved.elem_tid;
        uint tid = saved.tid;
        uint stor = F->b;
        if ((stor & 2u) != 0u) {
            cg_add_local(E, F->d, F->e, (ulong)F->l0, tid, 0, CG_LF_TYPEDEF, 0u, 0u);
            F->state = 2u;
            return;
        }
        if ((stor & 4u) != 0u) {
            // block-scope extern declaration: synthesize an ext symbol entry
            if (E->num_extsyms >= E->extsym_cap) { cg_set_overflow(E, CG_OVF_EXTSYM); return; }
            uint exi = E->num_extsyms++;
            CgExtSym ex;
            ex.name_off = F->d; ex.name_len = F->e;
            E->extsyms[exi] = ex;
            cg_add_local(E, F->d, F->e, (ulong)F->l0, tid, 0, CG_LF_EXTERN, exi, 0u);
            if (cgk(E, E->pos) == (uchar)TK_ASSIGN) { cg_set_error(E, CG_ERR_UNSUPPORTED, E->pos); return; }
            F->state = 2u;
            return;
        }
        if ((stor & 1u) != 0u) {
            if (E->num_static_vars >= E->static_cap) { cg_set_overflow(E, CG_OVF_STATIC); return; }
            if (cgk(E, E->pos) == (uchar)TK_ASSIGN) {
                tid = cg_deduce_unsized_array_tid(E, tid, E->pos + 1u);
                if (E->fatal) return;
                F->c = tid;
            }
            uint idx = E->num_static_vars++;
            uint sz = cg_tsize(E, tid); if (sz == 0u) sz = 1u;
            uint al = cg_talign(E, tid);
            if (attr_align > al) al = attr_align;
            CgStaticVar sv;
            sv.init_off = 0u; sv.init_len = 0u; sv.size = sz; sv.align = al;
            sv.is_bss = 1u; sv.has_init = 0u;
            E->static_vars[idx] = sv;
            cg_add_local(E, F->d, F->e, (ulong)F->l0, tid, 0, CG_LF_STATIC, idx, 0u);
            F->k3 = idx;
            if (cgk(E, E->pos) == (uchar)TK_ASSIGN) {
                E->pos++;
                if (E->sinit_size + sz > E->sinit_cap) { cg_set_overflow(E, CG_OVF_SINIT); return; }
                uint init_off = E->sinit_size;
                for (uint i = 0u; i < sz; i++) E->sinit[init_off + i] = 0u;
                E->sinit_size += sz;
                E->static_vars[idx].init_off = init_off;
                E->static_vars[idx].init_len = sz;
                E->static_vars[idx].has_init = 1u;
                E->static_vars[idx].is_bss = 0u;
                uint fi = cg_push(E, (uchar)FR_INIT);
                if (fi == 0xFFFFFFFFu) return;
                CgFrame* IF = &cg_frames(E)[fi];
                IF->a = tid;
                IF->b = init_off;
                IF->c = 1u; // static mode
                IF->d = idx;
                IF->e = 0u;
                F->state = 3u;
                return;
            }
            F->state = 2u;
            return;
        }
        // automatic storage
        uint tidk = cg_kind(E, tid);
        if (tidk == TY_FUNC) { F->state = 2u; return; }
        if (F->f != 0u) {
            F->k1 = E->pos; // resume position after declarator
            E->pos = F->g;  // VLA bound expression start
            cg_push(E, (uchar)FR_EXPR);
            F->state = 4u;
            return;
        }
        if (cgk(E, E->pos) == (uchar)TK_ASSIGN) {
            tid = cg_deduce_unsized_array_tid(E, tid, E->pos + 1u);
            if (E->fatal) return;
            F->c = tid;
            tidk = cg_kind(E, tid);
        }
        uint sz = cg_tsize(E, tid); if (sz == 0u) sz = 1u;
        if (tidk == TY_STRUCT || tidk == TY_UNION || tidk == TY_ARRAY || cg_is_valist_agg(E, tid) != 0u) sz = (sz + 7u) & ~7u;
        uint al = cg_talign(E, tid);
        if (attr_align > al) al = attr_align;
        int off = cg_alloc_perm_frame(E, sz, al);
        int li = cg_add_local(E, F->d, F->e, (ulong)F->l0, tid, off, 0u, 0u, 0u);
        if (li >= 0) {
            cg_locals(E)[li].cleanup_sym = attr_cleanup;
            cg_locals(E)[li].fixed_reg = fixed_reg;
        }
        F->k2 = (uint)off;
        if ((E->opts_flags & 16u) != 0u) {
            // -ftrivial-auto-var-init=zero: zero the entire automatic object
            // (including uninitialized scalars and aggregate padding holes)
            // before any initializer is evaluated/stored.
            uint zsz = cg_tsize(E, tid);
            if (zsz != 0u) {
                int zas = cg_addr_of_local_slot(E, off);
                cg_emit_zero_bytes(E, zas, zsz);
            }
        }
        if (cgk(E, E->pos) == (uchar)TK_ASSIGN) {
            if ((stor & 0x100u) != 0u && (stor & 0x200u) == 0u && li >= 0 &&
                cg_is_scalar_tid(E, tid) != 0u && cg_kind(E, tid) != TY_PTR &&
                cg_local_may_be_mutated(E, F->d, F->e, E->pos) == 0u) {
                uint cend = cg_scan_item_end(E, E->pos + 1u);
                ulong cval = 0UL; uint cok = 0u;
                cg_eval_const_range(E, E->pos + 1u, cend, &cval, &cok);
                if (!E->fatal && cok != 0u) {
                    cg_locals(E)[li].const_val = cval;
                    cg_locals(E)[li].const_ok = 1u;
                }
            }
            if ((stor & 0x200u) == 0u && li >= 0 && cg_kind(E, tid) == TY_PTR &&
                cg_local_may_be_mutated(E, F->d, F->e, E->pos) == 0u) {
                uint cend = cg_scan_item_end(E, E->pos + 1u);
                ulong osz0 = cg_eval_object_size(E, E->pos + 1u, cend, 0UL);
                if (!E->fatal && osz0 != 0xFFFFFFFFFFFFFFFFUL && osz0 != 0UL) {
                    cg_locals(E)[li].const_val = osz0;
                    cg_locals(E)[li].const_ok = 2u;
                }
            }
            E->pos++;
            int as = cg_addr_of_local_slot(E, off);
            uint fi = cg_push(E, (uchar)FR_INIT);
            if (fi == 0xFFFFFFFFu) return;
            CgFrame* IF = &cg_frames(E)[fi];
            IF->a = tid;
            IF->b = (uint)as;
            IF->c = 0u; // runtime mode
            IF->d = 0u;
            IF->e = 0u;
            F->state = 3u;
            return;
        }
        F->state = 2u;
        return;
    }
    if (F->state == 2u) {
        if (E->stmt_expr_depth == 0u) E->frame_top = E->perm_frame_top;
        uchar k = cgk(E, E->pos);
        if (k == (uchar)TK_COMMA) { E->pos++; F->state = 1u; return; }
        if (k == (uchar)TK_SEMI) { E->pos++; cg_pop(E); return; }
        cg_set_error(E, CG_ERR_SYNTAX, E->pos);
        return;
    }
    if (F->state == 3u) { // initializer done
        F->state = 2u;
        return;
    }
    if (F->state == 5u) { // __auto_type initializer done
        CgVal rv = cg_to_rvalue(E, E->ret_val);
        uint tid = rv.tid;
        uint tk = cg_kind(E, tid);
        uint sz = cg_tsize(E, tid); if (sz == 0u) sz = 1u;
        if (tk == TY_STRUCT || tk == TY_UNION || tk == TY_ARRAY || cg_is_valist_agg(E, tid) != 0u) sz = (sz + 7u) & ~7u;
        uint al = cg_talign(E, tid);
        uint decl_al = (uint)((ulong)F->l1 & 0xFFFFFFFFUL);
        uint decl_cl = (uint)(((ulong)F->l1 >> 32) & 0xFFFFFFFFUL);
        if (decl_al > al) al = decl_al;
        int off = cg_alloc_perm_frame(E, sz, al);
        int li = cg_add_local(E, F->d, F->e, (ulong)F->l0, tid, off, 0u, 0u, 0u);
        if (li >= 0) cg_locals(E)[li].cleanup_sym = decl_cl;
        if ((E->opts_flags & 16u) != 0u) {
            uint zsz = cg_tsize(E, tid);
            if (zsz != 0u) {
                int zas = cg_addr_of_local_slot(E, off);
                cg_emit_zero_bytes(E, zas, zsz);
            }
        }
        if (cg_is_agg_tid(E, tid) != 0u) {
            int dst_as = cg_addr_of_local_slot(E, off);
            cg_emit_copy_bytes(E, dst_as, rv.slot, cg_tsize(E, tid));
        } else {
            cg_move_scalar_slot(E, off, rv.slot, tid);
        }
        F->state = 2u;
        return;
    }
    // state 4: VLA bound expression result in E->ret_val
    CgVal bound = E->ret_val;
    E->pos = F->k1;
    uint tid = F->c;
    uint elem_tid = F->k0;
    uint es = cg_tsize(E, elem_tid); if (es == 0u) es = 1u;
    CgVal b64 = cg_convert(E, bound, TID_I64);
    cg_load_x(E, (uchar)A64_X0, b64.slot, TID_I64);
    cg_mov_imm64(E, (uchar)A64_X1, (ulong)es);
    cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
    int ptr_off = cg_alloc_perm_frame(E, 8u, 8u);
    int sz_off = cg_alloc_perm_frame(E, 8u, 8u);
    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)sz_off);
    cg_add_imm64(E, (uchar)A64_X2, (uchar)A64_X0, 15);
    cg_mov_imm64(E, (uchar)A64_X1, ~15UL);
    cg_op(E, (uchar)A64_IR_AND64, (uchar)A64_X0, (uchar)A64_X2, (uchar)A64_X1, 0, 0);
    cg_op(E, (uchar)A64_IR_SUB64, (uchar)A64_SP, (uchar)A64_SP, (uchar)A64_X0, 0, 0);
    cg_op(E, (uchar)A64_IR_MOV_RR64, (uchar)A64_X0, (uchar)A64_SP, 0, 0, 0);
    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)ptr_off);
    cg_add_local(E, F->d, F->e, (ulong)F->l0, tid, ptr_off, CG_LF_VLA, 0u, (uint)sz_off);
    E->has_vla = 1u;
    F->state = 2u;
}

// ============================================================
// Static local pointer / address constant initializers
// ============================================================
inline uint cg_static_ro_string(device CgEnv* E, uint start, thread uint* out_end) {
    uint total = 0u;
    uint q = start;
    while (cgk(E, q) == (uchar)TK_STR) {
        uint wn = 0u;
        decl_decode_str_token(E->src, E->tok_off[q], E->tok_len[q], 0, 0xFFFFFFFFu, &wn);
        total += wn;
        q++;
    }
    uint len = total + 1u;
    if (E->ro_size + len > E->ro_cap) { cg_set_overflow(E, CG_OVF_RO); return 0xFFFFFFFFu; }
    if (E->num_rosyms >= E->rosym_cap) { cg_set_overflow(E, CG_OVF_ROSYM); return 0xFFFFFFFFu; }
    uint ro_off = E->ro_size;
    uint idx = E->num_rosyms++;
    CgLocalRoSym rs;
    rs.ro_off = ro_off; rs.ro_len = len;
    E->rosyms[idx] = rs;
    uint cur = 0u;
    uint q2 = start;
    while (cgk(E, q2) == (uchar)TK_STR) {
        uint got = 0u;
        uint cap = (total + 1u) - cur;
        decl_decode_str_token(E->src, E->tok_off[q2], E->tok_len[q2],
                              E->ro + ro_off + cur, cap, &got);
        cur += got;
        q2++;
    }
    E->ro[ro_off + total] = 0u;
    E->ro_size += len;
    *out_end = q;
    return idx;
}

inline uint cg_static_sym_ref(device CgEnv* E, uint off, uint len,
                              thread uint* out_tid, thread uint* out_ok) {
    *out_ok = 0u; *out_tid = 0u;
    int li = cg_find_local_name(E, off, len);
    if (li >= 0) {
        CgLocal l = cg_locals(E)[li];
        if ((l.flags & CG_LF_TYPEDEF) != 0u) return 0u;
        if ((l.flags & CG_LF_STATIC) != 0u) {
            *out_tid = l.tid; *out_ok = 1u;
            return CG_SYM_STATIC_TAG | l.static_idx;
        }
        if ((l.flags & CG_LF_EXTERN) != 0u) {
            *out_tid = l.tid; *out_ok = 1u;
            return CG_SYM_HELPER_TAG | (CG_HELPER_COUNT + l.static_idx);
        }
        return 0u;
    }
    ulong h = decl_hash_src(E->src, off, len);
    int si = tu_find_sym(E->syms, E->sym_hash, E->hash_cap, h, E->src, off, len);
    if (si < 0) return 0u;
    SymRec sr = E->syms[si];
    if (sr.kind != (uchar)SYM_VAR && sr.kind != (uchar)SYM_FUNC) return 0u;
    *out_tid = sr.type_id; *out_ok = 1u;
    return (uint)si;
}

// Resolve a constant pointer/address initializer (symbol + optional
// [const_idx] / .field / +/- const byte addend, or string literal).
inline uint cg_try_static_addr_const(device CgEnv* E, uint start, uint end,
                                     thread uint* out_aux, thread int* out_addend) {
    uint p = start;
    uint guard = 0u;
    while (p < end && cgk(E, p) == (uchar)TK_LPAREN && guard < 16u) {
        uint q = p + 1u;
        int depth = 1;
        while (q < end) {
            uchar kk = cgk(E, q);
            if (kk == (uchar)TK_LPAREN) depth++;
            else if (kk == (uchar)TK_RPAREN) { depth--; if (depth == 0) break; }
            q++;
        }
        if (q == end - 1u) { p++; end = q; guard++; continue; }
        if (q < end - 1u && cg_looks_like_type_start(E, p + 1u) != 0u) {
            p = q + 1u;
            guard++;
            continue;
        }
        break;
    }
    if (p >= end) return 0u;
    uint aux = 0u;
    int addend = 0;
    uint cur_tid = 0u;
    uint scale = 1u;
    uchar k = cgk(E, p);
    if (k == (uchar)TK_STR) {
        uint e2 = 0u;
        uint ridx = cg_static_ro_string(E, p, &e2);
        if (E->fatal) return 0u;
        if (ridx == 0xFFFFFFFFu) return 0u;
        aux = CG_SYM_RO_TAG | ridx;
        scale = 1u;
        p = e2;
    } else {
        uint is_addr = 0u;
        if (k == (uchar)TK_AMP) { is_addr = 1u; p++; }
        while (p < end && cgk(E, p) == (uchar)TK_LPAREN) p++;
        if (p >= end || cgk(E, p) != (uchar)TK_IDENT) return 0u;
        uint off = E->tok_off[p], len = E->tok_len[p];
        uint ok = 0u;
        aux = cg_static_sym_ref(E, off, len, &cur_tid, &ok);
        if (ok == 0u) return 0u;
        p++;
        while (p < end) {
            uchar pk = cgk(E, p);
            if (pk == (uchar)TK_LPAREN || pk == (uchar)TK_RPAREN) { p++; continue; }
            if (pk == (uchar)TK_LBRACK) {
                uint q = p + 1u;
                int depth = 1;
                while (q < end) {
                    uchar qk = cgk(E, q);
                    if (qk == (uchar)TK_LBRACK) depth++;
                    else if (qk == (uchar)TK_RBRACK) { depth--; if (depth == 0) break; }
                    q++;
                }
                if (q >= end) return 0u;
                ulong idx = 0UL; uint iok = 0u;
                cg_simple_const_range(E, p + 1u, q, &idx, &iok);
                if (iok == 0u) return 0u;
                TypeRec ct = cg_trec(E, cur_tid);
                if (ct.kind != TY_ARRAY && ct.kind != TY_PTR) return 0u;
                uint elem = ct.base;
                uint es = cg_tsize(E, elem); if (es == 0u) es = 1u;
                addend += (int)((long)idx * (long)es);
                cur_tid = elem;
                p = q + 1u;
                continue;
            }
            if (pk == (uchar)TK_DOT) {
                p++;
                if (p >= end || cgk(E, p) != (uchar)TK_IDENT) return 0u;
                uint no = E->tok_off[p], nl = E->tok_len[p];
                ulong nh = decl_hash_src(E->src, no, nl);
                uint foff = 0u; FieldRec fr;
                if (cg_find_field(E, cur_tid, nh, no, nl, &foff, &fr) == 0u) return 0u;
                addend += (int)foff;
                cur_tid = fr.type_id;
                p++;
                continue;
            }
            break;
        }
        if (is_addr != 0u) {
            scale = cg_tsize(E, cur_tid); if (scale == 0u) scale = 1u;
        } else {
            TypeRec ct = cg_trec(E, cur_tid);
            if (ct.kind == TY_ARRAY) { scale = cg_tsize(E, ct.base); if (scale == 0u) scale = 1u; }
            else if (ct.kind == TY_FUNC) scale = 1u;
            else return 0u;
        }
    }
    while (p < end) {
        uchar pk = cgk(E, p);
        if (pk != (uchar)TK_PLUS && pk != (uchar)TK_MINUS) return 0u;
        int sign = (pk == (uchar)TK_PLUS) ? 1 : -1;
        p++;
        if (p >= end) return 0u;
        ulong val = 0UL; uint ok = 0u;
        cg_simple_const_range(E, p, end, &val, &ok);
        if (ok == 0u) return 0u;
        addend += (int)(sign * (long)val * (long)scale);
        p = end;
    }
    *out_aux = aux;
    *out_addend = addend;
    return 1u;
}

// sinit_off is the destination byte offset into E->sinit; convert it
// to an offset within the owning static variable's storage.
inline uint cg_emit_sreloc(device CgEnv* E, uint static_idx, uint sinit_off,
                           uint aux, int addend) {
    if (E->num_srelocs >= E->srel_cap) { cg_set_overflow(E, CG_OVF_SREL); return 0u; }
    if (static_idx >= E->static_cap) { cg_set_overflow(E, CG_OVF_SREL); return 0u; }
    uint base = E->static_vars[static_idx].init_off;
    uint slot_off = (sinit_off >= base) ? (sinit_off - base) : 0u;
    uint idx = E->num_srelocs++;
    CgSReloc sr;
    sr.static_idx = static_idx;
    sr.slot_off = slot_off;
    sr.sym_aux = aux;
    sr.addend = addend;
    E->srel[idx] = sr;
    return 1u;
}

// Brace-elision support: descend an aggregate type to its first scalar leaf.
inline uint cg_agg_first_scalar_leaf(device CgEnv* E, uint tid,
                                    thread uint* out_off, thread uint* out_bfo,
                                    thread uint* out_bfw, thread uint* out_bfu) {
    uint off = 0u, bfo = 0u, bfw = 0u, bfu = 0u;
    uint cur = tid;
    for (uint g = 0u; g < 16u; g++) {
        uint k = cg_kind(E, cur);
        if (k == TY_ARRAY) {
            TypeRec t = cg_trec(E, cur);
            cur = t.base;
            continue;
        }
        if (k == TY_STRUCT || k == TY_UNION) {
            TypeRec t = cg_trec(E, cur);
            uint ms = t.members_start;
            uint mc = t.members_count;
            uint ctag = ms & CG_LOCAL_TAG;
            uint cbase = ms & CG_LOCAL_INDEX_MASK;
            uint idx = 0u, found = 0u;
            FieldRec chosen;
            chosen.name_hash = 0UL; chosen.name_off = 0u; chosen.name_len = 0u;
            chosen.type_id = TID_I32; chosen.offset = 0u;
            chosen.bit_offset = 0u; chosen.bit_width = 0u; chosen.is_anon = 0u; chosen._pad = 0u;
            while (idx < mc) {
                uint fi_ref = ctag ? (CG_LOCAL_TAG | (cbase + idx)) : (ms + idx);
                FieldRec f = cg_get_field(E, fi_ref);
                if (f.name_len == 0u && f.is_anon == 0u) { idx++; continue; }
                chosen = f; found = 1u; break;
            }
            if (found == 0u) break;
            off += chosen.offset;
            bfo = chosen.bit_offset;
            bfw = chosen.bit_width;
            bfu = (bfw != 0u && cg_is_unsigned_tid(E, chosen.type_id) != 0u) ? 1u : 0u;
            cur = chosen.type_id;
            continue;
        }
        break;
    }
    *out_off = off; *out_bfo = bfo; *out_bfw = bfw; *out_bfu = bfu;
    return cur;
}

// Brace elision (C11 6.7.9p20): a scalar initializer for an aggregate target
// initializes the first scalar subobject; the remainder stays zero (callers
// zero-fill the whole aggregate before walking elements).
inline void cg_init_agg_scalar_leaf(device CgEnv* E, uint agg_tid, int addr_slot, CgVal rv) {
    uint off = 0u, bfo = 0u, bfw = 0u, bfu = 0u;
    uint leaf = cg_agg_first_scalar_leaf(E, agg_tid, &off, &bfo, &bfw, &bfu);
    int dst_slot = addr_slot;
    if (off != 0u) {
        dst_slot = cg_alloc_frame(E, 8u, 8u);
        cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)addr_slot);
        cg_add_imm64(E, (uchar)A64_X9, (uchar)A64_X9, (long)off);
        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)dst_slot);
    }
    if (bfw != 0u) {
        CgVal target;
        target.tid = leaf; target.slot = dst_slot; target.kind = CG_VK_LVALUE;
        target.flags = (bfu != 0u) ? CG_VF_BF_UNSIGNED : 0u;
        target.sym_aux = 0u; target.bf_off = (ushort)bfo; target.bf_width = (ushort)bfw;
        cg_bitfield_write(E, target, rv);
        return;
    }
    CgVal cv = cg_convert(E, rv, leaf);
    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)dst_slot);
    if (cg_is_float_tid(E, leaf) != 0u) {
        cg_load_fp(E, (uchar)A64_V0, cv.slot, leaf);
        cg_store_fp_base(E, (uchar)A64_V0, (uchar)A64_X9, 0, leaf);
    } else if (cg_is_i128_tid(E, leaf) != 0u) {
        cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, cv.slot);
        cg_store128_base(E, (uchar)A64_X0, (uchar)A64_X1, (uchar)A64_X9, 0);
    } else {
        cg_load_x(E, (uchar)A64_X0, cv.slot, leaf);
        cg_store_x_base(E, (uchar)A64_X0, (uchar)A64_X9, 0, leaf);
    }
}

// ============================================================
// Initializer frame (runtime + static, braced/designated/nested)
// ============================================================
inline void cg_step_init(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 0u) {
        uint tid = F->a;
        TypeRec tr = cg_trec(E, tid);
        uint k = tr.kind;
        uint is_agg = (k == TY_ARRAY || cg_is_agg_tid(E, tid) != 0u) ? 1u : 0u;
        uint is_static = F->c & 1u;
        if (is_static == 0u && is_agg != 0u) {
            cg_emit_zero_bytes(E, (int)F->b, cg_tsize(E, tid));
        }
        uint p = E->pos;
        if (is_agg != 0u && cgk(E, p) == (uchar)TK_LPAREN && cg_looks_like_type_start(E, p + 1u) != 0u) {
            uint rp = cg_find_match(E, p);
            if (rp > p && rp + 1u <= E->body_end && cgk(E, rp + 1u) == (uchar)TK_LBRACE) {
                p = rp + 1u;
                E->pos = p;
            }
        }
        if (cgk(E, p) == (uchar)TK_LBRACE) {
            E->pos = p + 1u;
            F->c |= 2u;
            F->state = 1u;
            return;
        }
        if (is_agg != 0u) {
            if (k == TY_ARRAY) {
                uint et = tr.base;
                uchar ek = cg_kind(E, et);
                if ((ek == TY_I8 || ek == TY_U8) && cgk(E, p) == (uchar)TK_STR) {
                    uint cap = cg_tsize(E, tid);
                    cg_do_string_init(E, is_static, is_static ? 0 : (int)F->b,
                                      is_static ? F->b : 0u, cap);
                    F->state = 4u;
                    return;
                }
            }
            cg_push(E, (uchar)FR_ASSIGN);
            F->state = 40u;
            return;
        }
        // scalar
        if (is_static != 0u) {
            uint en = cg_scan_item_end(E, p);
            uint s_aux = 0u; int s_add = 0;
            if (cg_try_static_addr_const(E, p, en, &s_aux, &s_add) != 0u) {
                if (E->fatal) return;
                if (cg_emit_sreloc(E, F->d, F->b, s_aux, s_add) == 0u) return;
                E->pos = en;
                F->state = 4u;
                return;
            }
            if (E->fatal) return;
            CgCVal cv = cg_eval_const_cval(E, p, en);
            if (E->fatal) return;
            if (!cv.ok) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
            ulong val = cv.is_float ? cv.u : (cv.is_unsigned ? cg_cval_bits(cv) : (ulong)cg_cval_signed(cv));
            cg_sinit_write_scalar(E, F->b, tid, val, cv.is_float, cv.is_float ? cv.width : cv.is_unsigned);
            E->pos = en;
            F->state = 4u;
            return;
        }
        F->v0.tid = tid;
        F->v0.slot = 0; F->v0.kind = 0u; F->v0.flags = 0u; F->v0.sym_aux = 0u;
        F->v0.bf_off = 0u; F->v0.bf_width = 0u;
        F->k0 = 0u;
        F->state = 2u;
        return;
    }
    if (F->state == 1u) {
        uint p = E->pos;
        if (cgk(E, p) == (uchar)TK_RBRACE) { E->pos = p + 1u; cg_pop(E); return; }
        if (cgk(E, p) == (uchar)TK_COMMA) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        uint tid = F->a;
        uint k = cg_kind(E, tid);
        if (k != TY_ARRAY && k != TY_STRUCT && k != TY_UNION) {
            F->v0.tid = tid; F->v0.slot = 0; F->v0.kind = 0u; F->v0.flags = 0u;
            F->v0.sym_aux = 0u; F->v0.bf_off = 0u; F->v0.bf_width = 0u;
            F->k0 = 0u;
            F->state = 2u;
            return;
        }
        if (cgk(E, p) == (uchar)TK_DOT || cgk(E, p) == (uchar)TK_LBRACK) {
            uint endq = 0u, off = 0u, ttid = 0u, bfo = 0u, bfw = 0u, bfu = 0u, cur = 0u;
            uint drange_count = 0u, drange_has = 0u;
            if (cg_parse_designator(E, p, tid, &endq, &off, &ttid, &bfo, &bfw, &bfu, &cur,
                                    &drange_count, &drange_has) == 0u) {
                cg_set_error(E, CG_ERR_SYNTAX, p);
                return;
            }
            E->pos = endq;
            if (cgk(E, E->pos) != (uchar)TK_ASSIGN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
            E->pos++;
            F->k0 = off;
            F->e = cur;
            if (drange_has != 0u) {
                F->c |= 4u;
                F->g = drange_count;
                F->h = cg_tsize(E, ttid);
            } else {
                F->c &= ~4u;
                F->g = 0u; F->h = 0u;
            }
            F->v0.tid = ttid; F->v0.slot = 0; F->v0.kind = 0u;
            F->v0.flags = (bfu != 0u) ? CG_VF_BF_UNSIGNED : 0u;
            F->v0.sym_aux = 0u;
            F->v0.bf_off = (ushort)bfo;
            F->v0.bf_width = (ushort)bfw;
            F->state = 2u;
            return;
        }
        TypeRec rt = cg_trec(E, tid);
        if (rt.kind == TY_ARRAY) {
            if (F->e >= rt.array_len && rt.array_len != 0u) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
            uint et = rt.base;
            F->k0 = F->e * cg_tsize(E, et);
            F->e = F->e + 1u;
            F->v0.tid = et; F->v0.slot = 0; F->v0.kind = 0u; F->v0.flags = 0u;
            F->v0.sym_aux = 0u; F->v0.bf_off = 0u; F->v0.bf_width = 0u;
            F->state = 2u;
            return;
        }
        // struct / union positional
        uint ms = rt.members_start;
        uint mc = rt.members_count;
        uint ctag = ms & CG_LOCAL_TAG;
        uint cbase = ms & CG_LOCAL_INDEX_MASK;
        if (rt.kind == TY_UNION && F->e > 0u) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        uint idx = F->e;
        uint found = 0u;
        FieldRec chosen;
        chosen.name_hash = 0UL; chosen.name_off = 0u; chosen.name_len = 0u;
        chosen.type_id = TID_I32; chosen.offset = 0u;
        chosen.bit_offset = 0u; chosen.bit_width = 0u; chosen.is_anon = 0u; chosen._pad = 0u;
        while (idx < mc) {
            uint fi_ref = ctag ? (CG_LOCAL_TAG | (cbase + idx)) : (ms + idx);
            FieldRec f = cg_get_field(E, fi_ref);
            if (f.name_len == 0u && f.is_anon == 0u) { idx++; continue; }
            chosen = f;
            F->k0 = f.offset;
            F->e = idx + 1u;
            found = 1u;
            break;
        }
        if (found == 0u) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        F->v0.tid = chosen.type_id; F->v0.slot = 0; F->v0.kind = 0u;
        F->v0.flags = 0u; F->v0.sym_aux = 0u;
        F->v0.bf_off = (ushort)chosen.bit_offset;
        F->v0.bf_width = (ushort)chosen.bit_width;
        if (chosen.bit_width != 0u && cg_is_unsigned_tid(E, chosen.type_id) != 0u) F->v0.flags |= CG_VF_BF_UNSIGNED;
        F->state = 2u;
        return;
    }
    if (F->state == 2u) {
        uint ttid = F->v0.tid;
        uint off = F->k0;
        uint bf_off = F->v0.bf_off;
        uint bf_width = F->v0.bf_width;
        uint bf_uns = (F->v0.flags & CG_VF_BF_UNSIGNED) ? 1u : 0u;
        uint tk = cg_kind(E, ttid);
        uint t_agg = (tk == TY_ARRAY || cg_is_agg_tid(E, ttid) != 0u) ? 1u : 0u;
        uint is_static = F->c & 1u;
        if (is_static != 0u) {
            uint dest_off = F->b + off;
            if (t_agg != 0u) {
                if (cgk(E, E->pos) == (uchar)TK_LPAREN && cg_looks_like_type_start(E, E->pos + 1u) != 0u) {
                    uint rp = cg_find_match(E, E->pos);
                    if (rp > E->pos && rp + 1u <= E->body_end && cgk(E, rp + 1u) == (uchar)TK_LBRACE) {
                        E->pos = rp + 1u;
                    }
                }
                if (cgk(E, E->pos) == (uchar)TK_LBRACE) {
                    uint fi = cg_push(E, (uchar)FR_INIT);
                    if (fi == 0xFFFFFFFFu) return;
                    CgFrame* IF = &cg_frames(E)[fi];
                    IF->a = ttid; IF->b = dest_off; IF->c = 1u; IF->d = F->d; IF->e = 0u;
                    F->state = 3u;
                    return;
                }
                if (tk == TY_ARRAY) {
                    uchar ek = cg_kind(E, cg_trec(E, ttid).base);
                    if ((ek == TY_I8 || ek == TY_U8) && cgk(E, E->pos) == (uchar)TK_STR) {
                        cg_do_string_init(E, 1u, 0, dest_off, cg_tsize(E, ttid));
                        if ((F->c & 4u) != 0u) cg_sinit_replicate_range(E, dest_off, cg_tsize(E, ttid), F->h, F->g);
                        F->state = 4u;
                        return;
                    }
                }
                cg_set_error(E, CG_ERR_UNSUPPORTED, E->pos);
                return;
            }
            uint st = E->pos;
            uint en = cg_scan_item_end(E, st);
            if (bf_width == 0u) {
                uint s_aux = 0u; int s_add = 0;
                if (cg_try_static_addr_const(E, st, en, &s_aux, &s_add) != 0u) {
                    if (E->fatal) return;
                    if (cg_emit_sreloc(E, F->d, dest_off, s_aux, s_add) == 0u) return;
                    E->pos = en;
                    F->state = 4u;
                    return;
                }
                if (E->fatal) return;
            }
            CgCVal cv = cg_eval_const_cval(E, st, en);
            if (E->fatal) return;
            if (!cv.ok) { cg_set_error(E, CG_ERR_SYNTAX, st); return; }
            ulong val = cv.is_float ? cv.u : (cv.is_unsigned ? cg_cval_bits(cv) : (ulong)cg_cval_signed(cv));
            E->pos = en;
            if (bf_width != 0u) cg_sinit_write_bf(E, dest_off, bf_off, bf_width, ttid, val);
            else cg_sinit_write_scalar(E, dest_off, ttid, val, cv.is_float, cv.is_float ? cv.width : cv.is_unsigned);
            if ((F->c & 4u) != 0u) {
                uint esz = cg_tsize(E, ttid); if (esz == 0u) esz = 1u;
                cg_sinit_replicate_range(E, dest_off, esz, F->h, F->g);
            }
            F->state = 4u;
            return;
        }
        // runtime
        int tslot;
        if (off == 0u) tslot = (int)F->b;
        else {
            tslot = cg_alloc_frame(E, 8u, 8u);
            cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)(int)F->b);
            cg_add_imm64(E, (uchar)A64_X9, (uchar)A64_X9, (long)off);
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)tslot);
        }
        F->k1 = (uint)tslot;
        if (t_agg != 0u) {
            if (cgk(E, E->pos) == (uchar)TK_LBRACE) {
                uint fi = cg_push(E, (uchar)FR_INIT);
                if (fi == 0xFFFFFFFFu) return;
                CgFrame* IF = &cg_frames(E)[fi];
                IF->a = ttid; IF->b = (uint)tslot; IF->c = 0u; IF->d = 0u; IF->e = 0u;
                F->state = 3u;
                return;
            }
            if (tk == TY_ARRAY) {
                uchar ek = cg_kind(E, cg_trec(E, ttid).base);
                if ((ek == TY_I8 || ek == TY_U8) && cgk(E, E->pos) == (uchar)TK_STR) {
                    cg_do_string_init(E, 0u, tslot, 0u, cg_tsize(E, ttid));
                    F->state = 4u;
                    return;
                }
            }
            cg_push(E, (uchar)FR_ASSIGN);
            F->state = 31u;
            return;
        }
        (void)bf_uns;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 30u;
        return;
    }
    if (F->state == 3u) { F->state = 4u; return; }
    if (F->state == 30u) {
        CgVal target;
        target.tid = F->v0.tid;
        target.slot = (int)F->k1;
        target.kind = CG_VK_LVALUE;
        target.flags = (F->v0.flags & CG_VF_BF_UNSIGNED);
        target.sym_aux = 0u;
        target.bf_off = F->v0.bf_off;
        target.bf_width = F->v0.bf_width;
        if (F->v0.bf_width != 0u) {
            cg_bitfield_write(E, target, E->ret_val);
        } else {
            CgVal cv = cg_convert(E, E->ret_val, target.tid);
            cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X9, (uchar)A64_X29, 0, 0, (ulong)(long)(int)F->k1);
            if (cg_is_float_tid(E, target.tid) != 0u) {
                cg_load_fp(E, (uchar)A64_V0, cv.slot, target.tid);
                cg_store_fp_base(E, (uchar)A64_V0, (uchar)A64_X9, 0, target.tid);
            } else if (cg_is_i128_tid(E, target.tid) != 0u) {
                cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, cv.slot);
                cg_store128_base(E, (uchar)A64_X0, (uchar)A64_X1, (uchar)A64_X9, 0);
            } else {
                cg_load_x(E, (uchar)A64_X0, cv.slot, target.tid);
                cg_store_x_base(E, (uchar)A64_X0, (uchar)A64_X9, 0, target.tid);
            }
        }
        F->state = 4u;
        return;
    }
    if (F->state == 31u) {
        CgVal rv = cg_to_rvalue(E, E->ret_val);
        uint rtk = cg_kind(E, rv.tid);
        if (rtk != TY_STRUCT && rtk != TY_UNION && rtk != TY_ARRAY) {
            cg_init_agg_scalar_leaf(E, F->v0.tid, (int)F->k1, rv);
        } else {
            cg_emit_copy_bytes(E, (int)F->k1, rv.slot, cg_tsize(E, F->v0.tid));
        }
        F->state = 4u;
        return;
    }
    if (F->state == 40u) {
        CgVal rv = cg_to_rvalue(E, E->ret_val);
        uint rtk = cg_kind(E, rv.tid);
        if (rtk != TY_STRUCT && rtk != TY_UNION && rtk != TY_ARRAY) {
            cg_init_agg_scalar_leaf(E, F->a, (int)F->b, rv);
        } else {
            cg_emit_copy_bytes(E, (int)F->b, rv.slot, cg_tsize(E, F->a));
        }
        F->state = 4u;
        return;
    }
    // state 4: after element
    if ((F->c & 4u) != 0u) F->c &= ~4u;
    if ((F->c & 2u) == 0u) { cg_pop(E); return; }
    uint p = E->pos;
    uchar k = cgk(E, p);
    if (k == (uchar)TK_COMMA) { E->pos = p + 1u; F->state = 1u; return; }
    if (k == (uchar)TK_RBRACE) { E->pos = p + 1u; cg_pop(E); return; }
    cg_set_error(E, CG_ERR_SYNTAX, p);
}

// ============================================================
// Expression frames
// ============================================================
inline void cg_step_expr(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 0u) {
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 1u;
        return;
    }
    CgVal v = E->ret_val;
    if (cgk(E, E->pos) == (uchar)TK_COMMA) {
        E->pos++;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 1u;
        return;
    }
    cg_return_val(E, v);
}

inline uchar cg_assign_base_tok(uchar k) {
    switch (k) {
        case TK_MUL_ASSIGN: return (uchar)TK_STAR;
        case TK_DIV_ASSIGN: return (uchar)TK_SLASH;
        case TK_MOD_ASSIGN: return (uchar)TK_PERCENT;
        case TK_ADD_ASSIGN: return (uchar)TK_PLUS;
        case TK_SUB_ASSIGN: return (uchar)TK_MINUS;
        case TK_SHL_ASSIGN: return (uchar)TK_SHL;
        case TK_SHR_ASSIGN: return (uchar)TK_SHR;
        case TK_AND_ASSIGN: return (uchar)TK_AMP;
        case TK_XOR_ASSIGN: return (uchar)TK_CARET;
        case TK_OR_ASSIGN: return (uchar)TK_PIPE;
        default: return 0u;
    }
}
inline uint cg_is_assign_tok(uchar k) {
    return (k == (uchar)TK_ASSIGN || (k >= (uchar)TK_MUL_ASSIGN && k <= (uchar)TK_OR_ASSIGN)) ? 1u : 0u;
}
inline void cg_step_assign(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 0u) {
        cg_push(E, (uchar)FR_COND);
        F->state = 1u;
        return;
    }
    if (F->state == 1u) {
        CgVal lhs = E->ret_val;
        uchar k = cgk(E, E->pos);
        if (!cg_is_assign_tok(k)) { cg_return_val(E, lhs); return; }
        if (lhs.kind != CG_VK_LVALUE) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return; }
        F->v0 = lhs;
        F->a = k;
        E->pos++;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 2u;
        return;
    }
    CgVal rhs = E->ret_val;
    CgVal lhs = F->v0;
    uchar op = (uchar)F->a;
    if (op == (uchar)TK_ASSIGN) {
        CgVal res = cg_store_lvalue(E, lhs, rhs);
        cg_return_val(E, res);
        return;
    }
    uchar btok = cg_assign_base_tok(op);
    CgVal oldv = cg_to_rvalue(E, lhs);
    CgVal newv = cg_emit_binary(E, btok, oldv, rhs);
    CgVal res = cg_store_lvalue(E, lhs, newv);
    cg_return_val(E, res);
}

inline void cg_step_cond(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 10u) {
        CgVal v = E->ret_val;
        E->pos = F->b;
        cg_return_val(E, v);
        return;
    }
    if (F->state == 11u) {
        cg_return_val(E, E->ret_val);
        return;
    }
    if (F->state == 0u) {
        // Check for compile-time constant ternary condition (for BUILD_BUG_ON / __builtin_constant_p)
        uint qpos = 0xFFFFFFFFu;
        {
            uint q = E->pos;
            int dp = 0, db = 0, dc = 0;
            uint g = 0u;
            while (q <= E->body_end && g < 1024u) {
                g++;
                uchar qk = cgk(E, q);
                if (qk == (uchar)TK_LPAREN) dp++;
                else if (qk == (uchar)TK_RPAREN) { if (dp == 0) break; dp--; }
                else if (qk == (uchar)TK_LBRACK) db++;
                else if (qk == (uchar)TK_RBRACK) { if (db == 0) break; db--; }
                else if (qk == (uchar)TK_LBRACE) dc++;
                else if (qk == (uchar)TK_RBRACE) { if (dc == 0) break; dc--; }
                else if (dp == 0 && db == 0 && dc == 0) {
                    if (qk == (uchar)TK_QUEST) { qpos = q; break; }
                    if (qk == (uchar)TK_COMMA || qk == (uchar)TK_SEMI || qk == (uchar)TK_COLON ||
                        qk == (uchar)TK_ASSIGN || qk == (uchar)TK_ADD_ASSIGN || qk == (uchar)TK_SUB_ASSIGN ||
                        qk == (uchar)TK_MUL_ASSIGN || qk == (uchar)TK_DIV_ASSIGN || qk == (uchar)TK_MOD_ASSIGN ||
                        qk == (uchar)TK_AND_ASSIGN || qk == (uchar)TK_OR_ASSIGN || qk == (uchar)TK_XOR_ASSIGN ||
                        qk == (uchar)TK_SHL_ASSIGN || qk == (uchar)TK_SHR_ASSIGN) break;
                }
                q++;
            }
        }
        if (qpos != 0xFFFFFFFFu && qpos > E->pos) {
            CgCVal cv = cg_eval_const_cval(E, E->pos, qpos);
            if (!E->fatal && cv.ok != 0u) {
                // Find matching ':' for this '?'
                uint cpos = 0xFFFFFFFFu;
                int dp = 0, db = 0, dc = 0, qd = 0;
                for (uint q = qpos + 1u; q <= E->body_end; q++) {
                    uchar qk = cgk(E, q);
                    if (qk == (uchar)TK_LPAREN) dp++;
                    else if (qk == (uchar)TK_RPAREN) { if (dp == 0) break; dp--; }
                    else if (qk == (uchar)TK_LBRACK) db++;
                    else if (qk == (uchar)TK_RBRACK) { if (db == 0) break; db--; }
                    else if (qk == (uchar)TK_LBRACE) dc++;
                    else if (qk == (uchar)TK_RBRACE) { if (dc == 0) break; dc--; }
                    else if (dp == 0 && db == 0 && dc == 0) {
                        if (qk == (uchar)TK_QUEST) qd++;
                        else if (qk == (uchar)TK_COLON) {
                            if (qd == 0) { cpos = q; break; }
                            qd--;
                        } else if (qk == (uchar)TK_SEMI) break;
                    }
                }
                if (cpos != 0xFFFFFFFFu) {
                    uint truth = cv.is_float ? (((cv.u & 0x7FFFFFFFFFFFFFFFUL) != 0UL) ? 1u : 0u)
                                             : ((cg_cval_bits(cv) != 0UL) ? 1u : 0u);
                    if (truth != 0u) {
                        // Find end of else conditional-expression to skip it
                        uint epos = cpos + 1u;
                        dp = 0; db = 0; dc = 0; qd = 0;
                        while (epos <= E->body_end) {
                            uchar ek = cgk(E, epos);
                            if (ek == (uchar)TK_LPAREN) dp++;
                            else if (ek == (uchar)TK_RPAREN) { if (dp == 0) break; dp--; }
                            else if (ek == (uchar)TK_LBRACK) db++;
                            else if (ek == (uchar)TK_RBRACK) { if (db == 0) break; db--; }
                            else if (ek == (uchar)TK_LBRACE) dc++;
                            else if (ek == (uchar)TK_RBRACE) { if (dc == 0) break; dc--; }
                            else if (dp == 0 && db == 0 && dc == 0) {
                                if (ek == (uchar)TK_QUEST) qd++;
                                else if (ek == (uchar)TK_COLON) { if (qd == 0) break; qd--; }
                                else if (ek == (uchar)TK_COMMA || ek == (uchar)TK_SEMI) break;
                            }
                            epos++;
                        }
                        E->pos = qpos + 1u;
                        F->b = epos;
                        cg_push(E, (uchar)FR_EXPR);
                        F->state = 10u;
                        return;
                    } else {
                        E->pos = cpos + 1u;
                        cg_push(E, (uchar)FR_COND);
                        F->state = 11u;
                        return;
                    }
                }
            }
        }
        uint idx = cg_push(E, (uchar)FR_BIN);
        if (idx == 0xFFFFFFFFu) return;
        cg_frames(E)[idx].a = 3u; // logical-or precedence
        F->state = 1u;
        return;
    }
    if (F->state == 1u) {
        CgVal cond = E->ret_val;
        if (cgk(E, E->pos) != (uchar)TK_QUEST) { cg_return_val(E, cond); return; }
        E->pos++;
        uint else_l = cg_new_label(E);
        uint end_l = cg_new_label(E);
        F->b = else_l; F->c = end_l;
        F->d = (uint)cg_alloc_frame(E, 16u, 16u);
        F->e = (uint)cg_alloc_frame(E, 8u, 8u);
        if (cgk(E, E->pos) == (uchar)TK_COLON) {
            CgVal cr = cg_to_rvalue(E, cond);
            cg_branch_if_false(E, cr, else_l);
            if (cr.tid != TID_VOID) {
                if (cg_is_agg_tid(E, cr.tid) != 0u) {
                    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)cr.slot);
                    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)(int)F->d);
                } else {
                    cg_move_scalar_slot(E, (int)F->d, cr.slot, cr.tid);
                }
            }
            cg_mov_imm32(E, (uchar)A64_X0, 1u);
            cg_op(E, (uchar)A64_IR_STR32, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)(int)F->e);
            F->f = cr.tid;
            cg_branch(E, end_l);
            cg_label_op(E, else_l);
            E->pos++;
            cg_push(E, (uchar)FR_COND);
            F->state = 3u;
            return;
        }
        cg_branch_if_false(E, cond, else_l);
        cg_push(E, (uchar)FR_EXPR);
        F->state = 2u;
        return;
    }
    if (F->state == 2u) {
        CgVal thenv = cg_to_rvalue(E, E->ret_val);
        if (thenv.tid != TID_VOID) {
            if (cg_is_agg_tid(E, thenv.tid) != 0u) {
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)thenv.slot);
                cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)(int)F->d);
            } else {
                cg_move_scalar_slot(E, (int)F->d, thenv.slot, thenv.tid);
            }
        }
        cg_mov_imm32(E, (uchar)A64_X0, 1u);
        cg_op(E, (uchar)A64_IR_STR32, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)(int)F->e);
        F->f = thenv.tid;
        cg_branch(E, F->c);
        cg_label_op(E, F->b);
        if (cgk(E, E->pos) != (uchar)TK_COLON) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_push(E, (uchar)FR_COND);
        F->state = 3u;
        return;
    }
    // state 3: else branch parsed
    CgVal elsev = cg_to_rvalue(E, E->ret_val);
    if (elsev.tid != TID_VOID) {
        if (cg_is_agg_tid(E, elsev.tid) != 0u) {
            cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)elsev.slot);
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)(int)F->d);
        } else {
            cg_move_scalar_slot(E, (int)F->d, elsev.slot, elsev.tid);
        }
    }
    cg_mov_imm32(E, (uchar)A64_X0, 0u);
    cg_op(E, (uchar)A64_IR_STR32, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)(int)F->e);
    cg_label_op(E, F->c);
    uint tt = F->f;
    uint et = elsev.tid;
    if (tt == TID_VOID || et == TID_VOID) {
        cg_return_val(E, cg_make_void_val());
        return;
    }
    if (cg_is_agg_tid(E, tt) != 0u) {
        CgVal res;
        res.tid = tt; res.slot = (int)F->d; res.kind = CG_VK_AGG; res.flags = 0u;
        res.sym_aux = 0u; res.bf_off = 0u; res.bf_width = 0u;
        cg_return_val(E, res);
        return;
    }
    uint ct;
    if (tt == et) ct = tt;
    else if (cg_is_float_tid(E, tt) || cg_is_float_tid(E, et)) ct = cg_usual_arith(E, tt, et);
    else if (cg_is_int_tid(E, tt) && cg_is_int_tid(E, et)) ct = cg_usual_arith(E, tt, et);
    else if (cg_trec(E, tt).kind == TY_PTR) ct = tt;
    else if (cg_trec(E, et).kind == TY_PTR) ct = et;
    else { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return; }
    int out_slot = (cg_is_i128_tid(E, ct) != 0u) ? cg_alloc_frame(E, 16u, 16u)
                                                  : cg_alloc_frame(E, 8u, 8u);
    uint conv_else = cg_new_label(E);
    uint after_l = cg_new_label(E);
    cg_op(E, (uchar)A64_IR_LDR32, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)(int)F->e);
    cg_cbz32(E, (uchar)A64_X0, conv_else);
    // then path
    CgVal rt;
    rt.tid = tt; rt.slot = (int)F->d; rt.kind = CG_VK_SCALAR; rt.flags = 0u;
    rt.sym_aux = 0u; rt.bf_off = 0u; rt.bf_width = 0u;
    CgVal cvt = cg_convert(E, rt, ct);
    cg_move_scalar_slot(E, out_slot, cvt.slot, ct);
    cg_branch(E, after_l);
    cg_label_op(E, conv_else);
    CgVal re;
    re.tid = et; re.slot = (int)F->d; re.kind = CG_VK_SCALAR; re.flags = 0u;
    re.sym_aux = 0u; re.bf_off = 0u; re.bf_width = 0u;
    CgVal cve = cg_convert(E, re, ct);
    cg_move_scalar_slot(E, out_slot, cve.slot, ct);
    cg_label_op(E, after_l);
    CgVal res;
    res.tid = ct; res.slot = out_slot; res.kind = CG_VK_SCALAR; res.flags = 0u;
    res.sym_aux = 0u; res.bf_off = 0u; res.bf_width = 0u;
    cg_return_val(E, res);
}

inline int cg_bin_op_prec(uchar k) {
    switch (k) {
        case TK_LOR: return 3;
        case TK_LAND: return 4;
        case TK_PIPE: return 5;
        case TK_CARET: return 6;
        case TK_AMP: return 7;
        case TK_EQ: case TK_NE: return 8;
        case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 9;
        case TK_SHL: case TK_SHR: return 10;
        case TK_PLUS: case TK_MINUS: return 11;
        case TK_STAR: case TK_SLASH: case TK_PERCENT: return 12;
        default: return 0;
    }
}
inline void cg_step_bin(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 0u) {
        cg_push(E, (uchar)FR_UNARY);
        F->state = 10u;
        return;
    }
    if (F->state == 10u) {
        F->v0 = E->ret_val;
        F->state = 11u;
        return;
    }
    if (F->state == 12u) { // logical rhs done
        CgVal rhs = E->ret_val;
        CgVal truth = cg_bool_truth(E, rhs);
        cg_load_x(E, (uchar)A64_X0, truth.slot, TID_I32);
        cg_op(E, (uchar)A64_IR_STR32, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)(int)F->k0);
        cg_label_op(E, F->b);
        F->v0.tid = TID_I32; F->v0.slot = (int)F->k0; F->v0.kind = CG_VK_SCALAR;
        F->v0.flags = 0u; F->v0.sym_aux = 0u; F->v0.bf_off = 0u; F->v0.bf_width = 0u;
        F->state = 11u;
        return;
    }
    if (F->state == 13u) { // normal rhs done
        CgVal rhs = E->ret_val;
        F->v0 = cg_emit_binary(E, (uchar)F->b, F->v0, rhs);
        F->state = 11u;
        return;
    }
    // state 11: look for next binary op
    uchar k = cgk(E, E->pos);
    int prec = cg_bin_op_prec(k);
    if (prec == 0 || prec < (int)F->a) { cg_return_val(E, F->v0); return; }
    if (k == (uchar)TK_LAND || k == (uchar)TK_LOR) {
        CgVal lhs = F->v0;
        CgVal truth = cg_bool_truth(E, lhs);
        int res_slot = cg_alloc_frame(E, 4u, 4u);
        cg_load_x(E, (uchar)A64_X0, truth.slot, TID_I32);
        cg_op(E, (uchar)A64_IR_STR32, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)res_slot);
        uint end_l = cg_new_label(E);
        cg_load_x(E, (uchar)A64_X0, res_slot, TID_I32);
        if (k == (uchar)TK_LAND) cg_cbz32(E, (uchar)A64_X0, end_l);
        else cg_cbnz32(E, (uchar)A64_X0, end_l);
        F->b = end_l;
        F->k0 = (uint)res_slot;
        F->k1 = (uint)prec;
        E->pos++;
        uint idx = cg_push(E, (uchar)FR_BIN);
        if (idx == 0xFFFFFFFFu) return;
        cg_frames(E)[idx].a = (uint)(prec + 1);
        F->state = 12u;
        return;
    }
    F->b = (uint)k;
    E->pos++;
    uint idx = cg_push(E, (uchar)FR_BIN);
    if (idx == 0xFFFFFFFFu) return;
    cg_frames(E)[idx].a = (uint)(prec + 1);
    F->state = 13u;
}

inline void cg_push_pfx(device CgEnv* E, ushort kind, uint tid) {
    if (E->pfx_top >= (uint)CG_MAX_PFX) { cg_set_overflow(E, CG_OVF_SCRATCH); return; }
    CgPfx p;
    p.kind = kind; p.pad = 0u; p.tid = tid; p.extra = 0u;
    E->pfx[E->pfx_top++] = p;
}

inline void cg_step_unary(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 0u) {
        if (F->flags == 0u) { F->a = E->pfx_top; F->flags = 1u; }
        uint p = E->pos;
        if (p > E->body_end) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        uchar k = cgk(E, p);
        if (k == (uchar)TK_PLUS || k == (uchar)TK_MINUS || k == (uchar)TK_TILDE ||
            k == (uchar)TK_BANG || k == (uchar)TK_AMP || k == (uchar)TK_STAR ||
            k == (uchar)TK_INC || k == (uchar)TK_DEC) {
            cg_push_pfx(E, (ushort)k, 0u);
            E->pos = p + 1u;
            return;
        }
        if (k == (uchar)TK_LAND && p + 1u <= E->body_end && cgk(E, p + 1u) == (uchar)TK_IDENT) {
            // GNU label-as-value: &&label (e.g. Linux _THIS_IP_)
            uint loff = E->tok_off[p + 1u], llen = E->tok_len[p + 1u];
            ulong lh = decl_hash_src(E->src, loff, llen);
            uint is_new = 0u;
            uint lid = cg_get_goto_label(E, loff, llen, lh, &is_new);
            if (E->fatal) return;
            CgVal r = cg_new_scalar_val(E, TID_PTR);
            cg_op(E, (uchar)A64_IR_ADR_LBL, (uchar)A64_X0, 0, 0, lid, 0);
            cg_store_x(E, (uchar)A64_X0, r.slot, TID_PTR);
            E->pos = p + 2u;
            F->v0 = r;
            F->state = 5u;
            return;
        }
        if (k == (uchar)TK_SIZEOF || k == (uchar)TK_ALIGNOF) {
            uint is_align = (k == (uchar)TK_ALIGNOF) ? 1u : 0u;
            uint q = p + 1u;
            if (cgk(E, q) == (uchar)TK_LPAREN) {
                if (cg_looks_like_type_start(E, q + 1u) != 0u) {
                    uint ep = q + 1u;
                    uint tid = cg_parse_type_name_leaf(E, q + 1u, E->body_end + 1u, &ep);
                    if (E->fatal) return;
                    cg_drain_param_tasks(E);
                    if (E->fatal) return;
                    if (ep > E->body_end || cgk(E, ep) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, ep); return; }
                    E->pos = ep + 1u;
                    if (tid == 0xFFFFFFFFu) { cg_set_error(E, CG_ERR_BAD_TYPE, p); return; }
                    ulong sz = is_align ? (ulong)cg_talign(E, tid) : (ulong)cg_tsize(E, tid);
                    F->v0 = cg_make_u64_const(E, sz);
                    F->state = 5u;
                    return;
                }
                // sizeof VLA identifier (runtime byte size)
                if (is_align == 0u && cgk(E, q + 1u) == (uchar)TK_IDENT &&
                    cgk(E, q + 2u) == (uchar)TK_RPAREN) {
                    uint no = E->tok_off[q + 1u], nl = E->tok_len[q + 1u];
                    int li = cg_find_local_name(E, no, nl);
                    if (li >= 0) {
                        CgLocal l = cg_locals(E)[li];
                        if ((l.flags & CG_LF_VLA) != 0u) {
                            E->pos = q + 3u;
                            CgVal r = cg_new_scalar_val(E, TID_U64);
                            cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0,
                                  (ulong)(long)(int)l.vla_size_off);
                            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0,
                                  (ulong)(long)r.slot);
                            F->v0 = r;
                            F->state = 5u;
                            return;
                        }
                    }
                }
                if (is_align == 0u && q + 2u <= E->body_end &&
                    cgk(E, q + 1u) == (uchar)TK_STAR &&
                    cgk(E, q + 2u) == (uchar)TK_LPAREN) {
                    uint sm = cg_find_match(E, q);
                    if (sm > q && sm <= E->body_end) {
                        uint ok_sz = 0u;
                        ulong sz_c = cg_sizeof_const_expr_range(E, q + 1u, sm, 0u, &ok_sz);
                        if (!E->fatal && ok_sz != 0u) {
                            E->pos = sm + 1u;
                            F->v0 = cg_make_u64_const(E, sz_c);
                            F->state = 5u;
                            return;
                        }
                    }
                }
                E->pos = q + 1u;
                F->b = E->cur_ops;
                F->k0 = is_align;
                cg_push(E, (uchar)FR_EXPR);
                F->state = 21u;
                return;
            }
            // sizeof [*...] ident [postfix...] without parentheses
            uint derefs = 0u;
            while (q <= E->body_end && cgk(E, q) == (uchar)TK_STAR) { derefs++; q++; }
            if (cgk(E, q) == (uchar)TK_IDENT) {
                uint off = E->tok_off[q], len = E->tok_len[q];
                ulong h = decl_hash_src(E->src, off, len);
                uint tid = 0xFFFFFFFFu;
                int li = cg_find_local_name(E, off, len);
                if (li >= 0) {
                    CgLocal l = cg_locals(E)[li];
                    if (derefs == 0u && is_align == 0u && (l.flags & CG_LF_VLA) != 0u) {
                        E->pos = q + 1u;
                        CgVal r = cg_new_scalar_val(E, TID_U64);
                        cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0,
                              (ulong)(long)(int)l.vla_size_off);
                        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0,
                              (ulong)(long)r.slot);
                        F->v0 = r;
                        F->state = 5u;
                        return;
                    }
                    tid = l.tid;
                }
                else {
                    int si = tu_find_sym(E->syms, E->sym_hash, E->hash_cap, h, E->src, off, len);
                    if (si >= 0) tid = E->syms[si].type_id;
                }
                if (tid == 0xFFFFFFFFu) { cg_set_error(E, CG_ERR_UNKNOWN_IDENT, q); return; }
                uint pq = q + 1u;
                uint pg = 0u;
                while (pq <= E->body_end && pg < 16u) {
                    pg++;
                    uchar pk = cgk(E, pq);
                    if (pk == (uchar)TK_DOT || pk == (uchar)TK_ARROW) {
                        if (pk == (uchar)TK_ARROW) {
                            TypeRec tr = cg_trec(E, tid);
                            if (tr.kind == TY_PTR || tr.kind == TY_ARRAY) tid = tr.base;
                        }
                        pq++;
                        if (pq > E->body_end || cgk(E, pq) != (uchar)TK_IDENT) break;
                        uint mo = E->tok_off[pq], ml = E->tok_len[pq];
                        ulong mh = decl_hash_src(E->src, mo, ml);
                        uint foff = 0u; FieldRec fr;
                        if (cg_find_field(E, tid, mh, mo, ml, &foff, &fr) == 0u) break;
                        tid = fr.type_id;
                        pq++;
                        continue;
                    }
                    if (pk == (uchar)TK_LBRACK) {
                        uint bm = cg_find_match(E, pq);
                        if (bm <= pq || bm > E->body_end) break;
                        TypeRec tr = cg_trec(E, tid);
                        if (tr.kind == TY_ARRAY || tr.kind == TY_PTR) tid = tr.base;
                        pq = bm + 1u;
                        continue;
                    }
                    break;
                }
                while (derefs > 0u) {
                    TypeRec tr = cg_trec(E, tid);
                    if (tr.kind == TY_PTR || tr.kind == TY_ARRAY) tid = tr.base;
                    derefs--;
                }
                E->pos = pq;
                ulong sz = is_align ? (ulong)cg_talign(E, tid) : (ulong)cg_tsize(E, tid);
                F->v0 = cg_make_u64_const(E, sz);
                F->state = 5u;
                return;
            }
            cg_set_error(E, CG_ERR_UNSUPPORTED, p);
            return;
        }
        if (k == (uchar)TK_LPAREN && cg_looks_like_type_start(E, p + 1u) != 0u) {
            uint ep = p + 1u;
            uint tid = cg_parse_type_name_leaf(E, p + 1u, E->body_end + 1u, &ep);
            if (E->fatal) return;
            cg_drain_param_tasks(E);
            if (E->fatal) return;
            if (ep > E->body_end || cgk(E, ep) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, ep); return; }
            ep++;
            if (tid == 0xFFFFFFFFu) { cg_set_error(E, CG_ERR_BAD_TYPE, p); return; }
            if (ep <= E->body_end && cgk(E, ep) == (uchar)TK_LBRACE) {
                // compound literal
                E->pos = ep;
                uint tsz = cg_tsize(E, tid); if (tsz == 0u) tsz = 1u;
                uint tk = cg_kind(E, tid);
                if (tk == TY_STRUCT || tk == TY_UNION || tk == TY_ARRAY) tsz = (tsz + 7u) & ~7u;
                uint tal = cg_talign(E, tid);
                int obj = cg_alloc_perm_frame(E, tsz, tal);
                int as = cg_addr_of_local_slot(E, obj);
                F->c = tid;
                F->k0 = (uint)as;
                uint fi = cg_push(E, (uchar)FR_INIT);
                if (fi == 0xFFFFFFFFu) return;
                CgFrame* IF = &cg_frames(E)[fi];
                IF->a = tid; IF->b = (uint)as; IF->c = 0u; IF->d = 0u; IF->e = 0u;
                F->state = 22u;
                return;
            }
            cg_push_pfx(E, (ushort)CGO_CAST, tid);
            E->pos = ep;
            return;
        }
        cg_push(E, (uchar)FR_PRIMARY);
        F->state = 1u;
        return;
    }
    if (F->state == 1u) { F->v0 = E->ret_val; F->state = 5u; return; }
    if (F->state == 21u) {
        CgVal ret = E->ret_val;
        E->cur_ops = F->b;
        ulong sz = 0UL;
        if (cg_tid_valid(E, ret.tid)) {
            sz = (F->k0 != 0u) ? (ulong)cg_talign(E, ret.tid) : (ulong)cg_tsize(E, ret.tid);
        }
        if (cgk(E, E->pos) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        F->v0 = cg_make_u64_const(E, sz);
        F->state = 5u;
        return;
    }
    if (F->state == 22u) {
        CgVal v;
        v.tid = F->c; v.slot = (int)F->k0; v.kind = CG_VK_LVALUE; v.flags = 0u;
        v.sym_aux = 0u; v.bf_off = 0u; v.bf_width = 0u;
        F->v0 = v;
        F->state = 5u;
        return;
    }
    if (F->state == 5u) { // postfix loop
        uint p = E->pos;
        uchar k = cgk(E, p);
        if (k == (uchar)TK_LBRACK) {
            E->pos = p + 1u;
            cg_push(E, (uchar)FR_EXPR);
            F->state = 6u;
            return;
        }
        if (k == (uchar)TK_LPAREN) {
            CgVal base = F->v0;
            TypeRec btr = cg_trec(E, base.tid);
            uint fn_tid = 0xFFFFFFFFu;
            if (btr.kind == TY_FUNC) fn_tid = base.tid;
            else if (btr.kind == TY_PTR && cg_kind(E, btr.base) == TY_FUNC) fn_tid = btr.base;
            if (fn_tid == 0xFFFFFFFFu) { cg_set_error(E, CG_ERR_BAD_TYPE, p); return; }
            uint callee_has_sym = 0u;
            uint sym_aux = 0u;
            int callee_slot = 0;
            if (btr.kind == TY_FUNC && (base.flags & CG_VF_HAS_SYM) != 0u) {
                callee_has_sym = 1u;
                sym_aux = base.sym_aux;
            } else {
                CgVal rv = cg_to_rvalue(E, base);
                if (rv.tid != base.tid && cg_trec(E, rv.tid).kind == TY_PTR && (rv.flags & CG_VF_HAS_SYM) != 0u &&
                    cg_kind(E, cg_trec(E, rv.tid).base) == TY_FUNC) {
                    callee_has_sym = 1u; sym_aux = rv.sym_aux;
                } else {
                    callee_slot = rv.slot;
                }
            }
            F->c = fn_tid;
            F->f = callee_has_sym;
            F->h = sym_aux;
            F->g = (uint)callee_slot;
            E->pos = p + 1u;
            if (cgk(E, E->pos) == (uchar)TK_RPAREN) {
                E->pos++;
                F->d = E->arg_top;
                F->e = 0u;
                F->state = 10u;
                return;
            }
            if (E->arg_top >= (uint)CG_MAX_ARGS) { cg_set_overflow(E, CG_OVF_ARGS); return; }
            F->d = E->arg_top;
            F->e = 0u;
            cg_push(E, (uchar)FR_ASSIGN);
            F->state = 7u;
            return;
        }
        if (k == (uchar)TK_INC || k == (uchar)TK_DEC) {
            E->pos = p + 1u;
            F->v0 = cg_emit_incdec(E, F->v0, (k == (uchar)TK_INC) ? 1 : -1, 1u);
            return;
        }
        if (k == (uchar)TK_DOT || k == (uchar)TK_ARROW) {
            if (cgk(E, p + 1u) != (uchar)TK_IDENT) { cg_set_error(E, CG_ERR_SYNTAX, p + 1u); return; }
            uint no = E->tok_off[p + 1u], nl = E->tok_len[p + 1u];
            F->v0 = cg_emit_field(E, F->v0, (k == (uchar)TK_ARROW) ? 1u : 0u, no, nl);
            E->pos = p + 2u;
            return;
        }
        F->state = 9u;
        return;
    }
    if (F->state == 6u) {
        CgVal idxv = E->ret_val;
        if (cgk(E, E->pos) != (uchar)TK_RBRACK) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        F->v0 = cg_emit_subscript(E, F->v0, idxv);
        F->state = 5u;
        return;
    }
    if (F->state == 7u) { // call arg parsed
        CgVal arg = E->ret_val;
        if (E->arg_top >= (uint)CG_MAX_ARGS) { cg_set_overflow(E, CG_OVF_ARGS); return; }
        cg_arg_arena(E)[E->arg_top++] = arg;
        F->e++;
        uchar k = cgk(E, E->pos);
        if (k == (uchar)TK_COMMA) {
            E->pos++;
            cg_push(E, (uchar)FR_ASSIGN);
            F->state = 7u;
            return;
        }
        if (k == (uchar)TK_RPAREN) {
            E->pos++;
            F->state = 10u;
            return;
        }
        cg_set_error(E, CG_ERR_SYNTAX, E->pos);
        return;
    }
    if (F->state == 10u) {
        CgVal res = cg_emit_call(E, F->c, F->f, F->h, (int)F->g,
                                 cg_arg_arena(E) + F->d, F->e);
        E->arg_top = F->d;
        F->v0 = res;
        F->state = 5u;
        return;
    }
    if (F->state == 9u) { // apply prefixes
        if (E->pfx_top > F->a) {
            E->pfx_top--;
            CgPfx pf = E->pfx[E->pfx_top];
            CgVal v = F->v0;
            ushort kind = pf.kind;
            if (kind == (ushort)CGO_CAST) {
                F->v0 = cg_convert(E, v, pf.tid);
                return;
            }
            if (kind == (ushort)TK_PLUS) {
                if (cg_is_float_tid(E, v.tid) != 0u) F->v0 = cg_to_rvalue(E, v);
                else { uint pt = cg_int_promote(E, v.tid); F->v0 = cg_convert(E, v, pt); }
                return;
            }
            if (kind == (ushort)TK_MINUS) {
                if (cg_is_float_tid(E, v.tid) != 0u) {
                    CgVal rv = cg_to_rvalue(E, v);
                    uint sz = cg_trec(E, rv.tid).size;
                    cg_load_fp(E, (uchar)A64_V0, rv.slot, rv.tid);
                    cg_op(E, (uchar)(sz <= 4u ? A64_IR_FNEG32 : A64_IR_FNEG64),
                          (uchar)A64_V0, (uchar)A64_V0, 0, 0, 0);
                    CgVal r = cg_new_scalar_val(E, rv.tid);
                    cg_store_fp(E, (uchar)A64_V0, r.slot, rv.tid);
                    F->v0 = r;
                } else {
                    uint pt = cg_int_promote(E, v.tid);
                    CgVal rv = cg_convert(E, v, pt);
                    if (cg_is_i128_tid(E, pt) != 0u) {
                        CgVal r = cg_new_scalar_val(E, pt);
                        cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, rv.slot);
                        cg_op(E, (uchar)A64_IR_NEG64, (uchar)A64_X2, (uchar)A64_X0, 0, 0, 0);
                        cg_cmp_imm64(E, (uchar)A64_X0, 0);
                        cg_cset(E, (uchar)A64_X3, (uchar)A64_CC_EQ);
                        cg_op(E, (uchar)A64_IR_MVN64, (uchar)A64_X1, (uchar)A64_X1, 0, 0, 0);
                        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X1, (uchar)A64_X1, (uchar)A64_X3, 0, 0);
                        cg_store128_slot(E, (uchar)A64_X2, (uchar)A64_X1, r.slot);
                        F->v0 = r;
                        return;
                    }
                    uint sz = cg_trec(E, pt).size;
                    cg_load_x(E, (uchar)A64_X0, rv.slot, pt);
                    cg_op(E, (uchar)(sz <= 4u ? A64_IR_NEG32 : A64_IR_NEG64),
                          (uchar)A64_X0, (uchar)A64_X0, 0, 0, 0);
                    CgVal r = cg_new_scalar_val(E, pt);
                    cg_store_x(E, (uchar)A64_X0, r.slot, pt);
                    F->v0 = r;
                }
                return;
            }
            if (kind == (ushort)TK_BANG) {
                CgVal t = cg_bool_truth(E, v);
                cg_load_x(E, (uchar)A64_X0, t.slot, TID_I32);
                cg_mov_imm32(E, (uchar)A64_X1, 1u);
                cg_op(E, (uchar)A64_IR_EOR32, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
                cg_store_x(E, (uchar)A64_X0, t.slot, TID_I32);
                F->v0 = t;
                return;
            }
            if (kind == (ushort)TK_TILDE) {
                uint pt = cg_int_promote(E, v.tid);
                CgVal rv = cg_convert(E, v, pt);
                CgVal r = cg_new_scalar_val(E, pt);
                if (cg_is_i128_tid(E, pt) != 0u) {
                    cg_load128_slot(E, (uchar)A64_X0, (uchar)A64_X1, rv.slot);
                    cg_op(E, (uchar)A64_IR_MVN64, (uchar)A64_X0, (uchar)A64_X0, 0, 0, 0);
                    cg_op(E, (uchar)A64_IR_MVN64, (uchar)A64_X1, (uchar)A64_X1, 0, 0, 0);
                    cg_store128_slot(E, (uchar)A64_X0, (uchar)A64_X1, r.slot);
                    F->v0 = r;
                    return;
                }
                uint sz = cg_trec(E, pt).size;
                cg_load_x(E, (uchar)A64_X0, rv.slot, pt);
                cg_op(E, (uchar)(sz <= 4u ? A64_IR_MVN32 : A64_IR_MVN64),
                      (uchar)A64_X0, (uchar)A64_X0, 0, 0, 0);
                cg_store_x(E, (uchar)A64_X0, r.slot, pt);
                F->v0 = r;
                return;
            }
            if (kind == (ushort)TK_AMP) {
                if (v.kind == CG_VK_SCALAR && (v.flags & CG_VF_VLA_BASE) != 0u) {
                    CgVal r = cg_new_scalar_val(E, v.tid);
                    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)v.slot);
                    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)r.slot);
                    F->v0 = r;
                    return;
                }
                if (v.kind != CG_VK_LVALUE) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return; }
                uint ptid = cg_make_ptr(E, v.tid);
                CgVal r = cg_new_scalar_val(E, ptid);
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)v.slot);
                cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)r.slot);
                F->v0 = r;
                return;
            }
            if (kind == (ushort)TK_STAR) {
                CgVal rv = cg_to_rvalue(E, v);
                if (cg_trec(E, rv.tid).kind != TY_PTR) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return; }
                CgVal r;
                r.tid = cg_trec(E, rv.tid).base;
                r.slot = rv.slot;
                r.kind = CG_VK_LVALUE;
                r.flags = 0u; r.sym_aux = 0u; r.bf_off = 0u; r.bf_width = 0u;
                F->v0 = r;
                return;
            }
            if (kind == (ushort)TK_INC || kind == (ushort)TK_DEC) {
                F->v0 = cg_emit_incdec(E, v, (kind == (ushort)TK_INC) ? 1 : -1, 0u);
                return;
            }
            cg_set_error(E, CG_ERR_UNSUPPORTED, E->pos);
            return;
        }
        cg_return_val(E, F->v0);
        return;
    }
}

// Scan an __builtin_offsetof designator chain, folding constant field/index
// offsets into *io_off. Stops at the first runtime index expression.
inline uint cg_offsetof_scan(device CgEnv* E, uint q, uint rp, uint cur_tid,
                             thread uint* io_off, thread uint* out_es, thread uint* out_ee,
                             thread uint* out_nextq, thread uint* out_tid,
                             thread uint* out_esize) {
    *out_es = 0u; *out_ee = 0u; *out_nextq = rp + 1u; *out_tid = cur_tid; *out_esize = 0u;
    while (q < rp) {
        uchar qk = cgk(E, q);
        if (qk == (uchar)TK_RPAREN) { *out_nextq = q + 1u; return 0u; }
        if (qk == (uchar)TK_DOT || qk == (uchar)TK_IDENT) {
            if (qk == (uchar)TK_DOT) {
                q++;
                if (q >= rp || cgk(E, q) != (uchar)TK_IDENT) { cg_set_error(E, CG_ERR_SYNTAX, q); return 0u; }
            }
            uint no = E->tok_off[q], nl = E->tok_len[q];
            ulong nh = decl_hash_src(E->src, no, nl);
            uint foff = 0u; FieldRec fr;
            if (cg_find_field(E, cur_tid, nh, no, nl, &foff, &fr) == 0u) {
                cg_set_error(E, CG_ERR_SYNTAX, q);
                return 0u;
            }
            *io_off += foff;
            cur_tid = fr.type_id;
            q++;
            continue;
        }
        if (qk == (uchar)TK_LBRACK) {
            uint rb = cg_find_match(E, q);
            if (rb <= q || rb > rp) { cg_set_error(E, CG_ERR_SYNTAX, q); return 0u; }
            ulong idx = 0UL; uint cok = 0u;
            uint sv_err = 0u;
            (void)sv_err;
            CgCVal cv = cg_eval_const_cval(E, q + 1u, rb);
            if (E->fatal) return 0u;
            if (cv.ok != 0u && cv.is_float == 0u) {
                idx = cg_cval_bits(cv);
                cok = 1u;
            } else {
                cg_simple_const_range(E, q + 1u, rb, &idx, &cok);
                if (E->fatal) return 0u;
            }
            TypeRec ct = cg_trec(E, cur_tid);
            if (ct.kind != TY_ARRAY && ct.kind != TY_PTR) {
                cg_set_error(E, CG_ERR_BAD_TYPE, q);
                return 0u;
            }
            uint esz = cg_tsize(E, ct.base);
            if (cok != 0u) {
                *io_off += (uint)idx * esz;
                cur_tid = ct.base;
                q = rb + 1u;
                continue;
            }
            *out_es = q + 1u;
            *out_ee = rb;
            *out_nextq = rb + 1u;
            *out_tid = ct.base;
            *out_esize = esz;
            return 1u;
        }
        cg_set_error(E, CG_ERR_SYNTAX, q);
        return 0u;
    }
    *out_nextq = q + 1u;
    return 0u;
}

inline void cg_step_primary(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 50u) { // __builtin_offsetof runtime index expression evaluated
        CgVal idxv = cg_convert(E, E->ret_val, TID_U64);
        cg_load_x(E, (uchar)A64_X0, idxv.slot, TID_U64);
        cg_mov_imm64(E, (uchar)A64_X1, (ulong)F->g);
        cg_op(E, (uchar)A64_IR_MUL64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X1, 0, 0);
        cg_load_x(E, (uchar)A64_X2, (int)F->a, TID_U64);
        cg_op(E, (uchar)A64_IR_ADD64, (uchar)A64_X0, (uchar)A64_X0, (uchar)A64_X2, 0, 0);
        cg_store_x(E, (uchar)A64_X0, (int)F->a, TID_U64);
        uint static_off = 0u, es = 0u, ee = 0u, nextq = 0u, ntid = 0u, esz = 0u;
        uint found = cg_offsetof_scan(E, F->b, F->d, F->c, &static_off, &es, &ee,
                                      &nextq, &ntid, &esz);
        if (E->fatal) return;
        if (static_off != 0u) {
            cg_load_x(E, (uchar)A64_X0, (int)F->a, TID_U64);
            cg_add_imm64(E, (uchar)A64_X0, (uchar)A64_X0, (long)static_off);
            cg_store_x(E, (uchar)A64_X0, (int)F->a, TID_U64);
        }
        if (found != 0u) {
            F->b = nextq;
            F->c = ntid;
            F->g = esz;
            E->pos = es;
            cg_push(E, (uchar)FR_ASSIGN);
            F->state = 50u;
            return;
        }
        E->pos = nextq;
        CgVal res;
        res.tid = TID_U64; res.slot = (int)F->a; res.kind = CG_VK_SCALAR; res.flags = 0u;
        res.sym_aux = 0u; res.bf_off = 0u; res.bf_width = 0u;
        cg_return_val(E, res);
        return;
    }
    if (F->state == 1u) { // parenthesized expr
        if (cgk(E, E->pos) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        CgVal v = E->ret_val;
        cg_return_val(E, v);
        return;
    }
    if (F->state == 10u) { // expect: first arg done
        F->v0 = E->ret_val;
        if (cgk(E, E->pos) != (uchar)TK_COMMA) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 11u;
        return;
    }
    if (F->state == 11u) {
        if (cgk(E, E->pos) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        CgVal v = cg_convert(E, F->v0, TID_I64);
        cg_return_val(E, v);
        return;
    }
    if (F->state == 12u) { // bit builtin arg done
        if (cgk(E, E->pos) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        uchar tok = (uchar)F->a;
        CgVal v = E->ret_val;
        CgVal res;
        if (tok == (uchar)TK_BUILTIN_BSWAP16 || tok == (uchar)TK_BUILTIN_BSWAP32 ||
            tok == (uchar)TK_BUILTIN_BSWAP64) res = cg_emit_bswap(E, tok, v);
        else if (tok == (uchar)TK_BUILTIN_POPCOUNT || tok == (uchar)TK_BUILTIN_POPCOUNTLL)
            res = cg_emit_popcount(E, tok, v);
        else res = cg_emit_clzctz(E, tok, v);
        cg_return_val(E, res);
        return;
    }
    if (F->state == 13u) { // va_start ap parsed
        F->v0 = E->ret_val;
        if (cgk(E, E->pos) != (uchar)TK_COMMA) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        // skip last parameter token(s) until ')'
        uint guard = 0u;
        while (E->pos <= E->body_end && cgk(E, E->pos) != (uchar)TK_RPAREN &&
               cgk(E, E->pos) != (uchar)TK_EOF && guard < 16u) {
            guard++; E->pos++;
        }
        if (cgk(E, E->pos) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_emit_va_start(E, F->v0);
        cg_return_val(E, cg_make_void_val());
        return;
    }
    if (F->state == 14u) { // va_end
        if (cgk(E, E->pos) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_return_val(E, cg_make_void_val());
        return;
    }
    if (F->state == 15u) { // va_copy dst parsed
        F->v0 = E->ret_val;
        if (cgk(E, E->pos) != (uchar)TK_COMMA) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 16u;
        return;
    }
    if (F->state == 16u) {
        CgVal src = E->ret_val;
        if (cgk(E, E->pos) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_emit_va_copy(E, F->v0, src);
        cg_return_val(E, cg_make_void_val());
        return;
    }
    if (F->state == 17u) { // va_arg ap parsed
        F->v0 = E->ret_val;
        if (cgk(E, E->pos) != (uchar)TK_COMMA) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        uint ep = E->pos;
        uint tid = cg_parse_type_name_leaf(E, E->pos, E->body_end + 1u, &ep);
        if (E->fatal) return;
        cg_drain_param_tasks(E);
        if (E->fatal) return;
        if (tid == 0xFFFFFFFFu) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return; }
        E->pos = ep;
        if (cgk(E, E->pos) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        CgVal res = cg_emit_va_arg(E, F->v0, tid);
        cg_return_val(E, res);
        return;
    }
    if (F->state == 30u) { // mem/str builtin: emit call
        uchar tok = (uchar)F->a;
        uint hid = CG_HELPER_MEMCPY;
        if (tok == (uchar)TK_BUILTIN_MEMSET) hid = CG_HELPER_MEMSET;
        else if (tok == (uchar)TK_BUILTIN_MEMMOVE) hid = CG_HELPER_MEMMOVE;
        else if (tok == (uchar)TK_BUILTIN_MEMCMP) hid = CG_HELPER_MEMCMP;
        else if (tok == (uchar)TK_BUILTIN_STRLEN) hid = CG_HELPER_STRLEN;
        CgVal res = cg_emit_call(E, F->c, 1u, CG_SYM_HELPER_TAG | hid, 0,
                                 cg_arg_arena(E) + F->b, F->e);
        E->arg_top = F->b;
        cg_return_val(E, res);
        return;
    }
    if (F->state == 31u) { // mem/str builtin arg parsed
        CgVal arg = E->ret_val;
        if (E->arg_top >= (uint)CG_MAX_ARGS) { cg_set_overflow(E, CG_OVF_ARGS); return; }
        cg_arg_arena(E)[E->arg_top++] = arg;
        F->e++;
        uchar k = cgk(E, E->pos);
        if (k == (uchar)TK_COMMA) {
            E->pos++;
            cg_push(E, (uchar)FR_ASSIGN);
            F->state = 31u;
            return;
        }
        if (k == (uchar)TK_RPAREN) {
            E->pos++;
            F->state = 30u;
            return;
        }
        cg_set_error(E, CG_ERR_SYNTAX, E->pos);
        return;
    }
    if (F->state == 35u) { // overflow builtin arg parsed
        CgVal arg = E->ret_val;
        if (E->arg_top >= (uint)CG_MAX_ARGS) { cg_set_overflow(E, CG_OVF_ARGS); return; }
        cg_arg_arena(E)[E->arg_top++] = arg;
        F->e++;
        uchar k = cgk(E, E->pos);
        if (k == (uchar)TK_COMMA) {
            E->pos++;
            cg_push(E, (uchar)FR_ASSIGN);
            F->state = 35u;
            return;
        }
        if (k == (uchar)TK_RPAREN) {
            E->pos++;
            if (F->e != 3u) { E->arg_top = F->b; cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
            CgVal a0 = cg_arg_arena(E)[F->b + 0u];
            CgVal a1 = cg_arg_arena(E)[F->b + 1u];
            CgVal a2 = cg_arg_arena(E)[F->b + 2u];
            E->arg_top = F->b;
            CgVal res = cg_emit_arith_overflow(E, (uchar)F->a, a0, a1, a2);
            cg_return_val(E, res);
            return;
        }
        cg_set_error(E, CG_ERR_SYNTAX, E->pos);
        return;
    }
    if (F->state == 40u) { // _Generic controlling expression done
        CgVal ctrl = E->ret_val;
        E->cur_ops = F->b;
        E->frame_top = F->c;
        uint ctrl_tid = ctrl.tid;
        if (cg_tid_valid(E, ctrl_tid)) {
            TypeRec ctr = cg_trec(E, ctrl_tid);
            if (ctr.kind == TY_ARRAY) ctrl_tid = cg_make_ptr(E, ctr.base);
            else if (ctr.kind == TY_FUNC) ctrl_tid = cg_make_ptr(E, ctrl_tid);
        }
        uint close_m = F->d - 1u;
        uint chosen_start = 0xFFFFFFFFu;
        uint def_start = 0xFFFFFFFFu;
        uint q = E->pos;
        if (cgk(E, q) == (uchar)TK_COMMA) q++;
        uint guard = 0u;
        while (q < close_m && guard < 128u) {
            guard++;
            uint is_def = 0u;
            uint atid = 0xFFFFFFFFu;
            if (cgk(E, q) == (uchar)TK_DEFAULT) {
                is_def = 1u; q++;
            } else {
                // Find ':' at depth 0
                uint col = q;
                int dp = 0, db = 0;
                while (col < close_m) {
                    uchar ck = cgk(E, col);
                    if (ck == (uchar)TK_LPAREN) dp++;
                    else if (ck == (uchar)TK_RPAREN && dp > 0) dp--;
                    else if (ck == (uchar)TK_LBRACK) db++;
                    else if (ck == (uchar)TK_RBRACK && db > 0) db--;
                    else if (ck == (uchar)TK_COLON && dp == 0 && db == 0) break;
                    col++;
                }
                uint ep = q;
                atid = cg_parse_type_name_leaf(E, q, col, &ep);
                if (E->fatal) return;
                q = col;
            }
            if (cgk(E, q) != (uchar)TK_COLON) { cg_set_error(E, CG_ERR_SYNTAX, q); return; }
            q++;
            uint expr_s = q;
            // Scan to next top-level ',' or close_m
            int dp = 0, db = 0, dc = 0;
            while (q < close_m) {
                uchar ek = cgk(E, q);
                if (ek == (uchar)TK_LPAREN) dp++;
                else if (ek == (uchar)TK_RPAREN && dp > 0) dp--;
                else if (ek == (uchar)TK_LBRACK) db++;
                else if (ek == (uchar)TK_RBRACK && db > 0) db--;
                else if (ek == (uchar)TK_LBRACE) dc++;
                else if (ek == (uchar)TK_RBRACE && dc > 0) dc--;
                else if (ek == (uchar)TK_COMMA && dp == 0 && db == 0 && dc == 0) break;
                q++;
            }
            if (is_def != 0u) def_start = expr_s;
            else if (chosen_start == 0xFFFFFFFFu && atid != 0xFFFFFFFFu &&
                     cg_types_compatible(E, ctrl_tid, atid) != 0u) {
                chosen_start = expr_s;
            }
            if (q < close_m && cgk(E, q) == (uchar)TK_COMMA) q++;
        }
        if (chosen_start == 0xFFFFFFFFu) chosen_start = def_start;
        if (chosen_start == 0xFFFFFFFFu) { cg_set_error(E, CG_ERR_BAD_TYPE, E->pos); return; }
        E->pos = chosen_start;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 41u;
        return;
    }
    if (F->state == 41u) { // _Generic / __builtin_choose_expr result done
        CgVal res = E->ret_val;
        E->pos = F->d;
        cg_return_val(E, res);
        return;
    }
    if (F->state == 42u) { // GNU statement expression ({ ... }) done
        cg_return_val(E, E->ret_val);
        return;
    }

    // state 0: dispatch on token
    uint p = E->pos;
    if (p > E->body_end) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
    uchar k = cgk(E, p);
    if (k == (uchar)TK_INT) {
        ulong val = E->tok_val[p];
        uint lw = 4u, lu = 0u;
        cg_classify_int_literal(E, p, val, &lw, &lu);
        uint tid = (lw == 8u) ? (lu ? TID_U64 : TID_I64) : (lu ? TID_U32 : TID_I32);
        CgVal r = cg_new_scalar_val(E, tid);
        cg_mov_imm64(E, (uchar)A64_X0, val);
        cg_store_x(E, (uchar)A64_X0, r.slot, tid);
        E->pos = p + 1u;
        cg_return_val(E, r);
        return;
    }
    if (k == (uchar)TK_CHAR) {
        ulong val = E->tok_val[p];
        CgVal r = cg_new_scalar_val(E, TID_I32);
        cg_mov_imm32(E, (uchar)A64_X0, (uint)val);
        cg_store_x(E, (uchar)A64_X0, r.slot, TID_I32);
        E->pos = p + 1u;
        cg_return_val(E, r);
        return;
    }
    if (k == (uchar)TK_FLOAT) {
        ulong bits = E->tok_val[p];
        ushort fl = E->tok_flags[p];
        CgVal r;
        if ((fl & (ushort)TF_FLOAT32) != 0u) {
            uint fb = f64_bits_to_f32_bits(bits);
            r = cg_new_scalar_val(E, TID_F32);
            cg_mov_imm32(E, (uchar)A64_X0, fb);
            cg_op(E, (uchar)A64_IR_FMOV_G2F32, (uchar)A64_V0, (uchar)A64_X0, 0, 0, 0);
            cg_store_fp(E, (uchar)A64_V0, r.slot, TID_F32);
        } else {
            r = cg_new_scalar_val(E, TID_F64);
            cg_mov_imm64(E, (uchar)A64_X0, bits);
            cg_op(E, (uchar)A64_IR_FMOV_G2F64, (uchar)A64_V0, (uchar)A64_X0, 0, 0, 0);
            cg_store_fp(E, (uchar)A64_V0, r.slot, TID_F64);
        }
        E->pos = p + 1u;
        cg_return_val(E, r);
        return;
    }
    if (k == (uchar)TK_STR) {
        uint q = p;
        CgVal v = cg_make_string_val(E, &q);
        E->pos = q;
        cg_return_val(E, v);
        return;
    }
    if (k == (uchar)TK_IDENT) {
        uint off = E->tok_off[p], len = E->tok_len[p];
        // __func__
        if (len == 8u) {
            uint eq = (E->src[off + 0u] == (uchar)'_' && E->src[off + 1u] == (uchar)'_' &&
                       E->src[off + 2u] == (uchar)'f' && E->src[off + 3u] == (uchar)'u' &&
                       E->src[off + 4u] == (uchar)'n' && E->src[off + 5u] == (uchar)'c' &&
                       E->src[off + 6u] == (uchar)'_' && E->src[off + 7u] == (uchar)'_') ? 1u : 0u;
            if (eq != 0u) {
                SymRec fs = E->syms[E->func_sym_idx];
                device const uchar* np = (fs.is_synth_name != 0u) ? (E->synth + fs.name_off)
                                                                  : (E->src + fs.name_off);
                uint nl = fs.name_len;
                if (E->ro_size + nl + 1u > E->ro_cap) { cg_set_overflow(E, CG_OVF_RO); return; }
                if (E->num_rosyms >= E->rosym_cap) { cg_set_overflow(E, CG_OVF_ROSYM); return; }
                uint ro_off = E->ro_size;
                uint idx = E->num_rosyms++;
                CgLocalRoSym rs; rs.ro_off = ro_off; rs.ro_len = nl + 1u;
                E->rosyms[idx] = rs;
                for (uint i = 0u; i < nl; i++) E->ro[ro_off + i] = np[i];
                E->ro[ro_off + nl] = 0u;
                E->ro_size += nl + 1u;
                uint atid = cg_make_array(E, TID_I8, nl + 1u);
                int as = cg_alloc_frame(E, 8u, 8u);
                cg_op(E, (uchar)A64_IR_ADDR_SYM, (uchar)A64_X0, 0, 0, CG_SYM_RO_TAG | idx, 0);
                cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)as);
                CgVal v;
                v.tid = atid; v.slot = as; v.kind = CG_VK_LVALUE; v.flags = 0u;
                v.sym_aux = 0u; v.bf_off = 0u; v.bf_width = 0u;
                E->pos = p + 1u;
                cg_return_val(E, v);
                return;
            }
        }
        // __builtin_dynamic_object_size(ptr, type) (not a dedicated lexer token)
        if (len == 29u && cgk(E, p + 1u) == (uchar)TK_LPAREN &&
            E->src[off]=='_' && E->src[off+1]=='_' && E->src[off+2]=='b' && E->src[off+3]=='u' &&
            E->src[off+10]=='d' && E->src[off+11]=='y' && E->src[off+12]=='n' &&
            E->src[off+25]=='s' && E->src[off+26]=='i' && E->src[off+27]=='z' && E->src[off+28]=='e') {
            uint lp = p + 1u;
            uint rp = cg_find_match(E, lp);
            ulong tval = 0UL; uint tok_ok = 0u;
            int dp = 0, db = 0, dc = 0;
            for (uint q = lp + 1u; q < rp; q++) {
                uchar qk = cgk(E, q);
                if (qk == (uchar)TK_LPAREN) dp++;
                else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
                else if (qk == (uchar)TK_LBRACK) db++;
                else if (qk == (uchar)TK_RBRACK && db > 0) db--;
                else if (qk == (uchar)TK_LBRACE) dc++;
                else if (qk == (uchar)TK_RBRACE && dc > 0) dc--;
                else if (qk == (uchar)TK_COMMA && dp == 0 && db == 0 && dc == 0) {
                    cg_eval_const_range(E, q + 1u, rp, &tval, &tok_ok);
                    break;
                }
            }
            uint comma2 = rp;
            int dp2 = 0, db2 = 0, dc2 = 0;
            for (uint q = lp + 1u; q < rp; q++) {
                uchar qk = cgk(E, q);
                if (qk == (uchar)TK_LPAREN) dp2++;
                else if (qk == (uchar)TK_RPAREN && dp2 > 0) dp2--;
                else if (qk == (uchar)TK_LBRACK) db2++;
                else if (qk == (uchar)TK_RBRACK && db2 > 0) db2--;
                else if (qk == (uchar)TK_LBRACE) dc2++;
                else if (qk == (uchar)TK_RBRACE && dc2 > 0) dc2--;
                else if (qk == (uchar)TK_COMMA && dp2 == 0 && db2 == 0 && dc2 == 0) { comma2 = q; break; }
            }
            ulong mode_v = 0UL; uint mode_ok = 0u;
            if (comma2 < rp) cg_obj_const_u64_leaf(E, comma2 + 1u, rp, &mode_v, &mode_ok);
            if (mode_ok == 0u) mode_v = 0UL;
            ulong res_u = (comma2 < rp) ? cg_eval_object_size(E, lp + 1u, comma2, mode_v)
                                        : (((mode_v & 2UL) != 0UL) ? 0UL : 0xFFFFFFFFFFFFFFFFUL);
            CgVal r = cg_new_scalar_val(E, TID_U64);
            cg_mov_imm64(E, (uchar)A64_X0, res_u);
            cg_store_x(E, (uchar)A64_X0, r.slot, TID_U64);
            E->pos = rp + 1u;
            cg_return_val(E, r);
            return;
        }
        int li = cg_find_local_name(E, off, len);
        if (li >= 0) {
            CgLocal l = cg_locals(E)[li];
            E->pos = p + 1u;
            if ((l.flags & CG_LF_TYPEDEF) != 0u) { cg_set_error(E, CG_ERR_UNKNOWN_IDENT, p); return; }
            if ((l.flags & CG_LF_ENUMVAL) != 0u) {
                CgVal r = cg_new_scalar_val(E, TID_I32);
                cg_mov_imm64(E, (uchar)A64_X0, (ulong)(long)l.off);
                cg_store_x(E, (uchar)A64_X0, r.slot, TID_I32);
                cg_return_val(E, r);
                return;
            }
            if ((l.flags & CG_LF_STATIC) != 0u) {
                int as = cg_alloc_frame(E, 8u, 8u);
                cg_op(E, (uchar)A64_IR_ADDR_SYM, (uchar)A64_X0, 0, 0,
                      CG_SYM_STATIC_TAG | l.static_idx, 0);
                cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)as);
                CgVal v;
                v.tid = l.tid; v.slot = as; v.kind = CG_VK_LVALUE; v.flags = 0u;
                v.sym_aux = 0u; v.bf_off = 0u; v.bf_width = 0u;
                cg_return_val(E, v);
                return;
            }
            if ((l.flags & CG_LF_EXTERN) != 0u) {
                uint tag_aux = CG_SYM_HELPER_TAG | (CG_HELPER_COUNT + l.static_idx);
                int as = cg_alloc_frame(E, 8u, 8u);
                uint is_elf_x = ((E->opts_flags & 2u) != 0u) ? 1u : 0u;
                uint is_pic_x = ((E->opts_flags & 4u) != 0u) ? 1u : 0u;
                uchar addr_opc = (is_elf_x == 0u || is_pic_x != 0u) ? (uchar)A64_IR_ADDR_GOT : (uchar)A64_IR_ADDR_SYM;
                cg_op(E, addr_opc, (uchar)A64_X0, 0, 0, tag_aux, 0);
                cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)as);
                CgVal v;
                v.tid = l.tid; v.slot = as; v.kind = CG_VK_LVALUE;
                v.flags = (cg_kind(E, l.tid) == TY_FUNC) ? CG_VF_HAS_SYM : 0u;
                v.sym_aux = tag_aux;
                v.bf_off = 0u; v.bf_width = 0u;
                cg_return_val(E, v);
                return;
            }
            if ((l.flags & CG_LF_VLA) != 0u) {
                CgVal v;
                v.tid = l.tid; v.slot = l.off; v.kind = CG_VK_SCALAR; v.flags = CG_VF_VLA_BASE;
                v.sym_aux = 0u; v.bf_off = 0u; v.bf_width = 0u;
                cg_return_val(E, v);
                return;
            }
            int as = cg_addr_of_local_slot(E, l.off);
            CgVal v;
            v.tid = l.tid; v.slot = as; v.kind = CG_VK_LVALUE; v.flags = 0u;
            v.sym_aux = 0u; v.bf_off = 0u; v.bf_width = 0u;
            cg_return_val(E, v);
            return;
        }
        ulong h = decl_hash_src(E->src, off, len);
        int si = tu_find_sym(E->syms, E->sym_hash, E->hash_cap, h, E->src, off, len);
        if (si < 0) { cg_set_error(E, CG_ERR_UNKNOWN_IDENT, p); return; }
        SymRec sr = E->syms[si];
        E->pos = p + 1u;
        if (sr.kind == (uchar)SYM_ENUMVAL) {
            CgVal r = cg_new_scalar_val(E, sr.type_id);
            cg_mov_imm64(E, (uchar)A64_X0, (ulong)sr.val);
            cg_store_x(E, (uchar)A64_X0, r.slot, sr.type_id);
            cg_return_val(E, r);
            return;
        }
        if (sr.kind == (uchar)SYM_VAR || sr.kind == (uchar)SYM_FUNC) {
            // Global explicit register variable (e.g. register unsigned long sp asm("sp");)
            if (sr.kind == (uchar)SYM_VAR && sr.linkage == (uchar)LINK_LOCAL &&
                sr.section == (uchar)SEC_UNDEF && sr.is_defined == 0u && sr.asm_name_len != 0u) {
                CgVal r = cg_new_scalar_val(E, sr.type_id);
                uint ao = sr.asm_name_off, al = sr.asm_name_len;
                if (al == 2u && E->src[ao] == 's' && E->src[ao + 1u] == 'p') {
                    cg_add_imm64(E, (uchar)A64_X0, (uchar)A64_SP, 0);
                } else {
                    uint reg = 0u;
                    if (al >= 2u && (E->src[ao] == 'x' || E->src[ao] == 'w' || E->src[ao] == 'r')) {
                        for (uint ri = 1u; ri < al; ri++) {
                            uchar ch = E->src[ao + ri];
                            if (ch >= '0' && ch <= '9') reg = reg * 10u + (uint)(ch - '0');
                        }
                    }
                    if (reg <= 30u) {
                        cg_op(E, (uchar)A64_IR_MOV_RR64, (uchar)A64_X0, (uchar)reg, 0, 0, 0);
                    } else {
                        cg_mov_imm64(E, (uchar)A64_X0, 0UL);
                    }
                }
                cg_store_x(E, (uchar)A64_X0, r.slot, sr.type_id);
                cg_return_val(E, r);
                return;
            }
            int as = cg_alloc_frame(E, 8u, 8u);
            uint is_elf_y = ((E->opts_flags & 2u) != 0u) ? 1u : 0u;
            uint is_pic_y = ((E->opts_flags & 4u) != 0u) ? 1u : 0u;
            uint use_got = (sr.section == (uchar)SEC_UNDEF) &&
                           (is_elf_y == 0u || is_pic_y != 0u || sr.is_weak != 0u);
            if (use_got != 0u) {
                cg_op(E, (uchar)A64_IR_ADDR_GOT, (uchar)A64_X0, 0, 0, (uint)si, 0);
            } else {
                cg_op(E, (uchar)A64_IR_ADDR_SYM, (uchar)A64_X0, 0, 0, (uint)si, 0);
            }
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)as);
            CgVal v;
            v.tid = sr.type_id; v.slot = as; v.kind = CG_VK_LVALUE;
            v.flags = (sr.kind == (uchar)SYM_FUNC) ? CG_VF_HAS_SYM : 0u;
            v.sym_aux = (uint)si;
            v.bf_off = 0u; v.bf_width = 0u;
            cg_return_val(E, v);
            return;
        }
        cg_set_error(E, CG_ERR_UNKNOWN_IDENT, p);
        return;
    }
    if (k == (uchar)TK_LPAREN) {
        if (cgk(E, p + 1u) == (uchar)TK_LBRACE) {
            // GNU statement expression: ({ stmt1; stmt2; expr; })
            E->pos = p + 2u;
            uint idx = cg_push(E, (uchar)FR_STMT_EXPR);
            if (idx == 0xFFFFFFFFu) return;
            device CgFrame* SF = &cg_frames(E)[idx];
            SF->a = (uint)E->num_locals;
            SF->v0 = cg_make_void_val();
            E->stmt_expr_depth++;
            F->state = 42u;
            return;
        }
        E->pos = p + 1u;
        cg_push(E, (uchar)FR_EXPR);
        F->state = 1u;
        return;
    }
    if (k == (uchar)TK_BUILTIN_CONSTANT_P) {
        if (cgk(E, p + 1u) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        uint m = cg_find_match(E, p + 1u);
        ulong val = 0UL; uint ok = 0u;
        cg_eval_const_range(E, p, m + 1u, &val, &ok);
        E->pos = m + 1u;
        CgVal r = cg_new_scalar_val(E, TID_I32);
        cg_mov_imm32(E, (uchar)A64_X0, (ok != 0u && val != 0UL) ? 1u : 0u);
        cg_store_x(E, (uchar)A64_X0, r.slot, TID_I32);
        cg_return_val(E, r);
        return;
    }
    if (k == (uchar)TK_BUILTIN_TYPES_COMPAT) {
        if (cgk(E, p + 1u) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        uint m = cg_find_match(E, p + 1u);
        ulong val = 0UL; uint ok = 0u;
        cg_eval_const_range(E, p, m + 1u, &val, &ok);
        if (E->fatal) return;
        if (ok == 0u) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        E->pos = m + 1u;
        CgVal r = cg_new_scalar_val(E, TID_I32);
        cg_mov_imm32(E, (uchar)A64_X0, (val != 0UL) ? 1u : 0u);
        cg_store_x(E, (uchar)A64_X0, r.slot, TID_I32);
        cg_return_val(E, r);
        return;
    }
    if (k == (uchar)TK_BUILTIN_CHOOSE_EXPR) {
        if (cgk(E, p + 1u) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        uint lp = p + 1u;
        uint m = cg_find_match(E, lp);
        uint c1 = m, c2 = m;
        int dp = 0, db = 0, dc = 0;
        for (uint q = lp + 1u; q < m; q++) {
            uchar qk = cgk(E, q);
            if (qk == (uchar)TK_LPAREN) dp++;
            else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
            else if (qk == (uchar)TK_LBRACK) db++;
            else if (qk == (uchar)TK_RBRACK && db > 0) db--;
            else if (qk == (uchar)TK_LBRACE) dc++;
            else if (qk == (uchar)TK_RBRACE && dc > 0) dc--;
            else if (qk == (uchar)TK_COMMA && dp == 0 && db == 0 && dc == 0) {
                if (c1 == m) c1 = q;
                else { c2 = q; break; }
            }
        }
        if (c1 >= m || c2 >= m) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        CgCVal cv = cg_eval_const_cval(E, lp + 1u, c1);
        if (E->fatal || !cv.ok) { cg_set_error(E, CG_ERR_SYNTAX, lp + 1u); return; }
        uint truth = cv.is_float ? (((cv.u & 0x7FFFFFFFFFFFFFFFUL) != 0UL) ? 1u : 0u)
                                 : ((cg_cval_bits(cv) != 0UL) ? 1u : 0u);
        F->d = m + 1u;
        E->pos = truth ? (c1 + 1u) : (c2 + 1u);
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 41u;
        return;
    }
    if (k == (uchar)TK_GENERIC) {
        if (cgk(E, p + 1u) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        uint lp = p + 1u;
        uint m = cg_find_match(E, lp);
        F->b = E->cur_ops;
        F->c = E->frame_top;
        F->d = m + 1u;
        E->pos = lp + 1u;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 40u;
        return;
    }
    if (k == (uchar)TK_BUILTIN_PREFETCH) {
        E->pos = p + 1u;
        if (cgk(E, E->pos) == (uchar)TK_LPAREN) {
            uint m = cg_find_match(E, E->pos);
            E->pos = m + 1u;
        }
        cg_return_val(E, cg_make_void_val());
        return;
    }
    if (k == (uchar)TK_BUILTIN_OFFSETOF) {
        if (cgk(E, p + 1u) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        uint lp = p + 1u;
        uint m = cg_find_match(E, lp);
        ulong val = 0UL; uint ok = 0u;
        cg_eval_const_range(E, p, m + 1u, &val, &ok);
        if (E->fatal) return;
        if (ok != 0u) {
            E->pos = m + 1u;
            CgVal r = cg_make_u64_const(E, val);
            cg_return_val(E, r);
            return;
        }
        // Runtime designator index path (e.g. offsetof(struct S, arr[i])).
        uint comma = m;
        int dp = 0, db = 0, dc = 0;
        for (uint q = lp + 1u; q < m; q++) {
            uchar qk = cgk(E, q);
            if (qk == (uchar)TK_LPAREN) dp++;
            else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
            else if (qk == (uchar)TK_LBRACK) db++;
            else if (qk == (uchar)TK_RBRACK && db > 0) db--;
            else if (qk == (uchar)TK_LBRACE) dc++;
            else if (qk == (uchar)TK_RBRACE && dc > 0) dc--;
            else if (qk == (uchar)TK_COMMA && dp == 0 && db == 0 && dc == 0) { comma = q; break; }
        }
        if (comma >= m) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        uint ep = lp + 1u;
        uint tid = cg_parse_type_name_leaf(E, lp + 1u, comma, &ep);
        if (E->fatal) return;
        if (tid == 0xFFFFFFFFu) { cg_set_error(E, CG_ERR_SYNTAX, lp + 1u); return; }
        uint static_off = 0u, es = 0u, ee = 0u, nextq = 0u, ntid = 0u, esz = 0u;
        uint found = cg_offsetof_scan(E, comma + 1u, m, tid, &static_off, &es, &ee,
                                      &nextq, &ntid, &esz);
        if (E->fatal) return;
        if (found == 0u) {
            E->pos = nextq;
            CgVal r = cg_make_u64_const(E, (ulong)static_off);
            cg_return_val(E, r);
            return;
        }
        int acc = cg_alloc_frame(E, 8u, 8u);
        cg_mov_imm64(E, (uchar)A64_X0, (ulong)static_off);
        cg_store_x(E, (uchar)A64_X0, acc, TID_U64);
        F->a = (uint)acc;
        F->b = nextq;
        F->c = ntid;
        F->d = m;
        F->g = esz;
        E->pos = es;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 50u;
        return;
    }
    if (k == (uchar)TK_BUILTIN_EXPECT) {
        E->pos = p + 1u;
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 10u;
        return;
    }
    if (k == (uchar)TK_BUILTIN_UNREACHABLE || k == (uchar)TK_BUILTIN_TRAP) {
        E->pos = p + 1u;
        if (cgk(E, E->pos) == (uchar)TK_LPAREN) {
            uint m = cg_find_match(E, E->pos);
            E->pos = m + 1u;
        }
        cg_return_val(E, cg_make_void_val());
        return;
    }
    if (k == (uchar)TK_BUILTIN_INF || k == (uchar)TK_BUILTIN_NAN) {
        E->pos = p + 1u;
        if (cgk(E, E->pos) == (uchar)TK_LPAREN) {
            uint m = cg_find_match(E, E->pos);
            E->pos = m + 1u;
        }
        ulong bits = (k == (uchar)TK_BUILTIN_INF) ? 0x7FF0000000000000UL : 0x7FF8000000000000UL;
        CgVal res = cg_new_scalar_val(E, TID_F64);
        cg_mov_imm64(E, (uchar)A64_X0, bits);
        cg_op(E, (uchar)A64_IR_FMOV_G2F64, (uchar)A64_V0, (uchar)A64_X0, 0, 0, 0);
        cg_store_fp(E, (uchar)A64_V0, res.slot, TID_F64);
        cg_return_val(E, res);
        return;
    }
    if (k == (uchar)TK_BUILTIN_BSWAP16 || k == (uchar)TK_BUILTIN_BSWAP32 ||
        k == (uchar)TK_BUILTIN_BSWAP64 || k == (uchar)TK_BUILTIN_CLZ ||
        k == (uchar)TK_BUILTIN_CLZLL || k == (uchar)TK_BUILTIN_CTZ ||
        k == (uchar)TK_BUILTIN_CTZLL || k == (uchar)TK_BUILTIN_POPCOUNT ||
        k == (uchar)TK_BUILTIN_POPCOUNTLL || k == (uchar)TK_BUILTIN_FFS ||
        k == (uchar)TK_BUILTIN_FFSLL) {
        F->a = (uint)k;
        E->pos = p + 1u;
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 12u;
        return;
    }
    if (k == (uchar)TK_BUILTIN_VA_START) {
        E->pos = p + 1u;
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 13u;
        return;
    }
    if (k == (uchar)TK_BUILTIN_VA_END) {
        E->pos = p + 1u;
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 14u;
        return;
    }
    if (k == (uchar)TK_BUILTIN_VA_COPY) {
        E->pos = p + 1u;
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 15u;
        return;
    }
    if (k == (uchar)TK_BUILTIN_VA_ARG) {
        E->pos = p + 1u;
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 17u;
        return;
    }
    if (k == (uchar)TK_BUILTIN_ADD_OVF || k == (uchar)TK_BUILTIN_SUB_OVF ||
        k == (uchar)TK_BUILTIN_MUL_OVF) {
        F->a = (uint)k;
        E->pos = p + 1u;
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        if (E->arg_top >= (uint)CG_MAX_ARGS) { cg_set_overflow(E, CG_OVF_ARGS); return; }
        F->b = E->arg_top;
        F->e = 0u;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 35u;
        return;
    }
    if (k == (uchar)TK_BUILTIN_MEMCPY || k == (uchar)TK_BUILTIN_MEMSET ||
        k == (uchar)TK_BUILTIN_MEMMOVE || k == (uchar)TK_BUILTIN_MEMCMP ||
        k == (uchar)TK_BUILTIN_STRLEN) {
        F->a = (uint)k;
        E->pos = p + 1u;
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        uint hid = CG_HELPER_MEMCPY;
        if (k == (uchar)TK_BUILTIN_MEMSET) hid = CG_HELPER_MEMSET;
        else if (k == (uchar)TK_BUILTIN_MEMMOVE) hid = CG_HELPER_MEMMOVE;
        else if (k == (uchar)TK_BUILTIN_MEMCMP) hid = CG_HELPER_MEMCMP;
        else if (k == (uchar)TK_BUILTIN_STRLEN) hid = CG_HELPER_STRLEN;
        F->c = cg_make_helper_fntype(E, hid);
        if (E->arg_top >= (uint)CG_MAX_ARGS) { cg_set_overflow(E, CG_OVF_ARGS); return; }
        F->b = E->arg_top;
        F->e = 0u;
        if (cgk(E, E->pos) == (uchar)TK_RPAREN) {
            E->pos++;
            F->state = 30u;
            return;
        }
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 31u;
        return;
    }
    if (k == (uchar)TK_BUILTIN_RET_ADDR || k == (uchar)TK_BUILTIN_FRAME_ADDR) {
        uint lp = p + 1u;
        if (cgk(E, lp) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, lp); return; }
        uint rp = cg_find_match(E, lp);
        ulong lvl = 0UL; uint lvl_ok = 0u;
        cg_eval_const_range(E, lp + 1u, rp, &lvl, &lvl_ok);
        CgVal r = cg_new_scalar_val(E, TID_PTR);
        cg_op(E, (uchar)A64_IR_MOV_RR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, 0);
        uint steps = (lvl < 8UL) ? (uint)lvl : 8u;
        for (uint s = 0u; s < steps; s++) {
            cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X0, 0, 0, 0);
        }
        if (k == (uchar)TK_BUILTIN_RET_ADDR) {
            cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X0, 0, 0, 8UL);
        }
        cg_store_x(E, (uchar)A64_X0, r.slot, TID_PTR);
        E->pos = rp + 1u;
        cg_return_val(E, r);
        return;
    }
    if (k == (uchar)TK_BUILTIN_OBJ_SIZE) {
        uint lp = p + 1u;
        if (cgk(E, lp) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, lp); return; }
        uint rp = cg_find_match(E, lp);
        ulong tval = 0UL; uint tok_ok = 0u;
        int dp = 0, db = 0, dc = 0;
        for (uint q = lp + 1u; q < rp; q++) {
            uchar qk = cgk(E, q);
            if (qk == (uchar)TK_LPAREN) dp++;
            else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
            else if (qk == (uchar)TK_LBRACK) db++;
            else if (qk == (uchar)TK_RBRACK && db > 0) db--;
            else if (qk == (uchar)TK_LBRACE) dc++;
            else if (qk == (uchar)TK_RBRACE && dc > 0) dc--;
            else if (qk == (uchar)TK_COMMA && dp == 0 && db == 0 && dc == 0) {
                cg_eval_const_range(E, q + 1u, rp, &tval, &tok_ok);
                break;
            }
        }
        uint comma2 = rp;
        int dp2 = 0, db2 = 0, dc2 = 0;
        for (uint q = lp + 1u; q < rp; q++) {
            uchar qk = cgk(E, q);
            if (qk == (uchar)TK_LPAREN) dp2++;
            else if (qk == (uchar)TK_RPAREN && dp2 > 0) dp2--;
            else if (qk == (uchar)TK_LBRACK) db2++;
            else if (qk == (uchar)TK_RBRACK && db2 > 0) db2--;
            else if (qk == (uchar)TK_LBRACE) dc2++;
            else if (qk == (uchar)TK_RBRACE && dc2 > 0) dc2--;
            else if (qk == (uchar)TK_COMMA && dp2 == 0 && db2 == 0 && dc2 == 0) { comma2 = q; break; }
        }
        ulong mode_v = 0UL; uint mode_ok = 0u;
        if (comma2 < rp) cg_obj_const_u64_leaf(E, comma2 + 1u, rp, &mode_v, &mode_ok);
        if (mode_ok == 0u) mode_v = 0UL;
        ulong res_u = (comma2 < rp) ? cg_eval_object_size(E, lp + 1u, comma2, mode_v)
                                    : (((mode_v & 2UL) != 0UL) ? 0UL : 0xFFFFFFFFFFFFFFFFUL);
        CgVal r = cg_new_scalar_val(E, TID_U64);
        cg_mov_imm64(E, (uchar)A64_X0, res_u);
        cg_store_x(E, (uchar)A64_X0, r.slot, TID_U64);
        E->pos = rp + 1u;
        cg_return_val(E, r);
        return;
    }
    if (k == (uchar)TK_BUILTIN_EXTRACT_RET) {
        E->pos = p + 1u;
        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        E->pos++;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 1u; // evaluate arg, expect ')', and return it
        return;
    }
    cg_set_error(E, CG_ERR_UNSUPPORTED, p);
}

inline void cg_step_stmt_expr(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;
    if (F->state == 1u) {
        // expression statement inside ({ ... }) completed; capture its value
        F->v0 = E->ret_val;
        if (cgk(E, E->pos) == (uchar)TK_SEMI) E->pos++;
        F->state = 0u;
        return;
    }
    if (F->state == 2u) {
        // non-expression statement completed
        F->v0 = cg_make_void_val();
        F->state = 0u;
        return;
    }
    uint p = E->pos;
    if (p > E->body_end || cgk(E, p) == (uchar)TK_RBRACE) {
        if (cgk(E, p) == (uchar)TK_RBRACE) p++;
        if (cgk(E, p) != (uchar)TK_RPAREN) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        E->pos = p + 1u;
        CgVal res = F->v0;
        uint has_cl = 0u;
        device CgLocal* L = cg_locals(E);
        for (int i = E->num_locals - 1; i >= (int)F->a; i--) {
            if (L[i].cleanup_sym != 0xFFFFFFFFu) { has_cl = 1u; break; }
        }
        if (has_cl != 0u) {
            if (res.tid != TID_VOID) {
                res = cg_to_rvalue(E, res);
                if (cg_is_agg_tid(E, res.tid) != 0u) {
                    uint sz = cg_tsize(E, res.tid); if (sz == 0u) sz = 1u;
                    int tmp_obj = cg_alloc_frame(E, (sz + 7u) & ~7u, cg_talign(E, res.tid));
                    int tmp_ptr = cg_addr_of_local_slot(E, tmp_obj);
                    cg_emit_copy_bytes(E, tmp_ptr, res.slot, sz);
                    res.slot = tmp_ptr;
                    res.kind = CG_VK_AGG;
                }
            }
            cg_emit_cleanups(E, (int)F->a);
        }
        E->num_locals = (int)F->a;
        if (E->stmt_expr_depth > 0u) E->stmt_expr_depth--;
        cg_return_val(E, res);
        return;
    }
    uchar k = cgk(E, p);
    if (k == (uchar)TK_SEMI) { E->pos = p + 1u; return; }
    // Emit labels directly so `({ ... out: expr; })` preserves `expr` as the value!
    if (k == (uchar)TK_IDENT && cgk(E, p + 1u) == (uchar)TK_COLON) {
        uint off = E->tok_off[p], len = E->tok_len[p];
        ulong h = decl_hash_src(E->src, off, len);
        int lli = cg_find_local_label(E, off, len, h);
        if (lli >= 0) {
            uint lid = (uint)cg_locals(E)[lli].off;
            cg_locals(E)[lli].static_idx = 1u;
            cg_label_op(E, lid);
            E->pos = p + 2u;
            return;
        }
        uint is_new = 0u;
        uint lid = cg_get_goto_label(E, off, len, h, &is_new);
        if (E->fatal) return;
        int gi = cg_find_goto(E, off, len, h);
        if (is_new == 0u && gi >= 0 && E->gotos[gi].defined != 0u) {
            cg_set_error(E, CG_ERR_SYNTAX, p);
            return;
        }
        if (gi >= 0) E->gotos[gi].defined = 1u;
        cg_label_op(E, lid);
        E->pos = p + 2u;
        return;
    }
    bool is_ctrl = (k == (uchar)TK_LBRACE || k == (uchar)TK_IF || k == (uchar)TK_WHILE ||
                    k == (uchar)TK_DO || k == (uchar)TK_FOR || k == (uchar)TK_SWITCH ||
                    k == (uchar)TK_RETURN || k == (uchar)TK_BREAK || k == (uchar)TK_CONTINUE ||
                    k == (uchar)TK_GOTO || k == (uchar)TK_CASE || k == (uchar)TK_DEFAULT ||
                    k == (uchar)TK_ASM || k == (uchar)TK_STATIC_ASSERT ||
                    (k == (uchar)TK_IDENT && E->tok_len[p] == 9u &&
                     E->src[E->tok_off[p]]=='_' && E->src[E->tok_off[p]+1]=='_' &&
                     E->src[E->tok_off[p]+2]=='l' && E->src[E->tok_off[p]+3]=='a' &&
                     E->src[E->tok_off[p]+4]=='b' && E->src[E->tok_off[p]+5]=='e' &&
                     E->src[E->tok_off[p]+6]=='l' && E->src[E->tok_off[p]+7]=='_' &&
                     E->src[E->tok_off[p]+8]=='_') ||
                    cg_looks_like_decl_start(E, p) != 0u);
    if (is_ctrl) {
        cg_push(E, (uchar)SF_STMT);
        F->state = 2u;
        return;
    }
    cg_push(E, (uchar)FR_EXPR);
    F->state = 1u;
}

inline void cg_sinit_w32(device CgEnv* E, uint off, uint v) {
    E->sinit[off + 0u] = (uchar)(v & 0xFFu);
    E->sinit[off + 1u] = (uchar)((v >> 8) & 0xFFu);
    E->sinit[off + 2u] = (uchar)((v >> 16) & 0xFFu);
    E->sinit[off + 3u] = (uchar)((v >> 24) & 0xFFu);
}
inline void cg_sinit_w64(device CgEnv* E, uint off, ulong v) {
    cg_sinit_w32(E, off, (uint)(v & 0xFFFFFFFFUL));
    cg_sinit_w32(E, off + 4u, (uint)((v >> 32) & 0xFFFFFFFFUL));
}
inline uint cg_sinit_r32(device CgEnv* E, uint off) {
    return (uint)E->sinit[off + 0u] |
           ((uint)E->sinit[off + 1u] << 8) |
           ((uint)E->sinit[off + 2u] << 16) |
           ((uint)E->sinit[off + 3u] << 24);
}

// ============================================================
// GNU Extended Inline Assembly (FR_ASM)
// ============================================================
inline void cg_step_asm(device CgEnv* E, device CgFrame* F) {
    if (E->fatal) return;

    if (F->state == 0u) {
        uint asm_tok = E->pos;
        uint p = asm_tok + 1u;
        uint flags = 0u;
        uint qguard = 0u;
        while (p <= E->body_end && qguard < 8u) {
            qguard++;
            uchar qk = cgk(E, p);
            if (qk == (uchar)TK_VOLATILE) { flags |= 2u; p++; continue; }
            if (qk == (uchar)TK_INLINE) { p++; continue; }
            if (qk == (uchar)TK_GOTO) { flags |= 1u; p++; continue; }
            break;
        }
        if (cgk(E, p) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, p); return; }
        uint lp = p;
        uint rp = cg_find_match(E, lp);
        if (rp <= lp || rp > E->body_end) { cg_set_error(E, CG_ERR_SYNTAX, lp); return; }

        p = lp + 1u;
        uint tpl_start = p;
        while (p < rp && cgk(E, p) == (uchar)TK_STR) p++;
        uint tpl_end = p;

        // Scan up to 4 top-level ':' separators inside (lp+1 .. rp)
        uint colons[4];
        uint ncol = 0u;
        int dp = 0, db = 0;
        for (uint q = tpl_end; q < rp; q++) {
            uchar ck = cgk(E, q);
            if (ck == (uchar)TK_LPAREN) dp++;
            else if (ck == (uchar)TK_RPAREN && dp > 0) dp--;
            else if (ck == (uchar)TK_LBRACK) db++;
            else if (ck == (uchar)TK_RBRACK && db > 0) db--;
            else if (ck == (uchar)TK_COLON && dp == 0 && db == 0 && ncol < 4u) {
                colons[ncol++] = q;
            }
        }

        uint out_s = rp, out_e = rp;
        uint in_s = rp, in_e = rp;
        uint clob_s = 0u, clob_e = 0u;
        uint goto_s = 0u, goto_e = 0u;
        if (ncol >= 1u) {
            out_s = colons[0] + 1u;
            out_e = (ncol >= 2u) ? colons[1] : rp;
        }
        if (ncol >= 2u) {
            in_s = colons[1] + 1u;
            in_e = (ncol >= 3u) ? colons[2] : rp;
        }
        if (ncol >= 3u) {
            clob_s = colons[2] + 1u;
            clob_e = (ncol >= 4u) ? colons[3] : rp;
        }
        if (ncol >= 4u) {
            goto_s = colons[3] + 1u;
            goto_e = rp;
        }

        uint num_gotos = 0u;
        if ((flags & 1u) != 0u && goto_s < goto_e) {
            for (uint q = goto_s; q < goto_e; q++) {
                if (cgk(E, q) == (uchar)TK_IDENT) num_gotos++;
            }
        }

        uint est_ops = 0u;
        dp = 0; db = 0;
        for (uint q = out_s; q < out_e; q++) {
            uchar ck = cgk(E, q);
            if (ck == (uchar)TK_LPAREN) dp++;
            else if (ck == (uchar)TK_RPAREN && dp > 0) dp--;
            else if (ck == (uchar)TK_LBRACK) db++;
            else if (ck == (uchar)TK_RBRACK && db > 0) db--;
            else if (ck == (uchar)TK_STR && dp == 0 && db == 0) est_ops++;
        }
        dp = 0; db = 0;
        for (uint q = in_s; q < in_e; q++) {
            uchar ck = cgk(E, q);
            if (ck == (uchar)TK_LPAREN) dp++;
            else if (ck == (uchar)TK_RPAREN && dp > 0) dp--;
            else if (ck == (uchar)TK_LBRACK) db++;
            else if (ck == (uchar)TK_RBRACK && db > 0) db--;
            else if (ck == (uchar)TK_STR && dp == 0 && db == 0) est_ops++;
        }
        if (est_ops > CG_MAX_ASM_OPS) { cg_set_overflow(E, CG_OVF_ARGS); return; }

        uint site_off = (E->sinit_size + 7u) & ~7u;
        uint need = 48u + est_ops * 32u;
        if (site_off + need > E->sinit_cap) { cg_set_overflow(E, CG_OVF_SINIT); return; }
        for (uint i = E->sinit_size; i < site_off + need; i++) E->sinit[i] = 0u;
        E->sinit_size = site_off + need;

        cg_sinit_w32(E, site_off + 0u,  asm_tok);
        cg_sinit_w32(E, site_off + 4u,  rp);
        cg_sinit_w32(E, site_off + 8u,  tpl_start);
        cg_sinit_w32(E, site_off + 12u, tpl_end);
        cg_sinit_w32(E, site_off + 16u, clob_s);
        cg_sinit_w32(E, site_off + 20u, clob_e);
        cg_sinit_w32(E, site_off + 24u, goto_s);
        cg_sinit_w32(E, site_off + 28u, goto_e);
        cg_sinit_w32(E, site_off + 32u, 0u);
        cg_sinit_w32(E, site_off + 36u, 0u);
        cg_sinit_w32(E, site_off + 40u, num_gotos);
        cg_sinit_w32(E, site_off + 44u, flags);

        int args_off = cg_alloc_frame(E, (est_ops > 0u ? est_ops * 8u : 8u), 8u);

        F->a = site_off;
        F->b = E->arg_top;
        F->c = (uint)args_off;
        F->d = 0u;
        F->e = 0u;
        F->f = 0u;
        F->g = rp;
        F->h = in_s;
        F->k0 = in_e;
        F->k1 = out_e;
        F->l0 = (long)est_ops;
        E->pos = out_s;
        F->state = 1u;
        return;
    }

    if (F->state == 1u) {
        uint sec_end = (F->d == 0u) ? F->k1 : F->k0;
        while (E->pos < sec_end && cgk(E, E->pos) == (uchar)TK_COMMA) E->pos++;
        if (E->pos >= sec_end) {
            if (F->d == 0u) {
                F->d = 1u;
                E->pos = F->h;
                return;
            }
            F->state = 3u;
            return;
        }
        if (F->e >= (uint)F->l0 || F->e >= CG_MAX_ASM_OPS) { cg_set_overflow(E, CG_OVF_ARGS); return; }

        uint name_off = 0u, name_len = 0u;
        if (cgk(E, E->pos) == (uchar)TK_LBRACK) {
            E->pos++;
            if (cgk(E, E->pos) != (uchar)TK_IDENT) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
            name_off = E->tok_off[E->pos];
            name_len = E->tok_len[E->pos];
            E->pos++;
            if (cgk(E, E->pos) != (uchar)TK_RBRACK) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
            E->pos++;
        }
        if (cgk(E, E->pos) != (uchar)TK_STR) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }

        uchar dir = (F->d == 0u) ? 0u : 2u;
        uchar kind = 0u;
        uchar tied_to = 0u;
        uchar earlyclob = 0u;
        uint has_r = 0u, has_m = 0u, has_i = 0u, has_dig = 0u;
        while (E->pos < sec_end && cgk(E, E->pos) == (uchar)TK_STR) {
            uint cso = E->tok_off[E->pos], csl = E->tok_len[E->pos];
            E->pos++;
            for (uint ci = 1u; ci + 1u < csl; ci++) {
                uchar ch = E->src[cso + ci];
                if (ch == '+') dir = 1u;
                else if (ch == '=') dir = 0u;
                else if (ch == '&') earlyclob = 1u;
                else if (ch == 'r' || ch == 'w' || ch == 'x') has_r = 1u;
                else if (ch == 'm' || ch == 'Q') has_m = 1u;
                else if (ch == 'i' || ch == 'I' || ch == 'n' || ch == 'N' || ch == 'K' || ch == 'L' || ch == 'J') has_i = 1u;
                else if (ch >= '0' && ch <= '9' && F->d == 1u) { has_dig = 1u; tied_to = (uchar)(ch - '0'); }
            }
        }
        if (has_dig != 0u) kind = 3u;
        else if (has_m != 0u && has_r == 0u) kind = 1u;
        else if (has_i != 0u && has_r == 0u) kind = 2u;
        else kind = 0u;

        if (cgk(E, E->pos) != (uchar)TK_LPAREN) { cg_set_error(E, CG_ERR_SYNTAX, E->pos); return; }
        uint op_lp = E->pos;
        uint op_rp = cg_find_match(E, op_lp);
        if (op_rp <= op_lp || op_rp > sec_end) { cg_set_error(E, CG_ERR_SYNTAX, op_lp); return; }

        uint op_idx = F->e;
        uint op_off = F->a + 48u + op_idx * 32u;
        cg_sinit_w32(E, op_off + 8u,  name_off);
        cg_sinit_w32(E, op_off + 12u, name_len);
        E->sinit[op_off + 22u] = dir;
        E->sinit[op_off + 25u] = tied_to;
        E->sinit[op_off + 26u] = earlyclob;
        E->sinit[op_off + 28u] = 0xFFu; // fixed_reg = -1 (unconstrained)

        if (E->arg_top >= (uint)CG_MAX_ARGS) { cg_set_overflow(E, CG_OVF_ARGS); return; }
        cg_arg_arena(E)[E->arg_top++] = cg_make_void_val();

        if (F->d == 1u && has_i != 0u) {
            ulong ival = 0UL; uint iok = 0u;
            cg_eval_const_range(E, op_lp + 1u, op_rp, &ival, &iok);
            if (iok != 0u && E->fatal == 0u && (has_r == 0u || ival <= 4095UL)) {
                cg_sinit_w64(E, op_off + 0u, ival);
                E->sinit[op_off + 23u] = 2u;
                E->sinit[op_off + 24u] = 8u;
                E->sinit[op_off + 27u] = 0xFFu;
                F->e++;
                E->pos = op_rp + 1u;
                return;
            }
            E->fatal = 0u;
            if (kind == 2u && op_rp == op_lp + 2u && cgk(E, op_lp + 1u) == (uchar)TK_IDENT) {
                uint so = E->tok_off[op_lp + 1u], sl = E->tok_len[op_lp + 1u];
                cg_sinit_w32(E, op_off + 16u, so);
                E->sinit[op_off + 20u] = (uchar)(sl & 0xFFu);
                E->sinit[op_off + 21u] = (uchar)((sl >> 8) & 0xFFu);
                E->sinit[op_off + 23u] = 4u;
                E->sinit[op_off + 24u] = 8u;
                E->sinit[op_off + 27u] = 0xFFu;
                F->e++;
                E->pos = op_rp + 1u;
                return;
            }
            if (kind == 2u && op_rp == op_lp + 3u &&
                cgk(E, op_lp + 1u) == (uchar)TK_AMP &&
                cgk(E, op_lp + 2u) == (uchar)TK_IDENT) {
                uint so = E->tok_off[op_lp + 2u], sl = E->tok_len[op_lp + 2u];
                cg_sinit_w32(E, op_off + 16u, so);
                E->sinit[op_off + 20u] = (uchar)(sl & 0xFFu);
                E->sinit[op_off + 21u] = (uchar)((sl >> 8) & 0xFFu);
                E->sinit[op_off + 23u] = 4u;
                E->sinit[op_off + 24u] = 8u;
                E->sinit[op_off + 27u] = 0xFFu;
                F->e++;
                E->pos = op_rp + 1u;
                return;
            }
        }
        if (kind == 2u || kind == 4u) kind = 0u;

        uchar slot = (uchar)(F->f++);
        E->sinit[op_off + 23u] = kind;
        E->sinit[op_off + 27u] = slot;
        if (kind == 0u) {
            uint es = op_lp + 1u, ee = op_rp;
            while (es < ee && cgk(E, es) == (uchar)TK_LPAREN && cg_find_match(E, es) == ee - 1u) {
                es++; ee--;
            }
            if (ee == es + 1u && cgk(E, es) == (uchar)TK_IDENT) {
                int li = cg_find_local_name(E, E->tok_off[es], E->tok_len[es]);
                if (li >= 0 && cg_locals(E)[li].fixed_reg >= 0 && cg_locals(E)[li].fixed_reg <= 28) {
                    E->sinit[op_off + 28u] = (uchar)cg_locals(E)[li].fixed_reg;
                }
            }
        }
        F->k2 = op_off;
        F->k3 = op_rp;
        E->pos = op_lp + 1u;
        cg_push(E, (uchar)FR_ASSIGN);
        F->state = 2u;
        return;
    }

    if (F->state == 2u) {
        CgVal v = E->ret_val;
        uint op_idx = F->e;
        uint op_off = F->k2;
        uchar dir = E->sinit[op_off + 22u];
        uchar kind = E->sinit[op_off + 23u];
        uchar slot = E->sinit[op_off + 27u];
        uint tsz = cg_tsize(E, v.tid);
        if (tsz != 1u && tsz != 2u && tsz != 4u) tsz = 8u;
        E->sinit[op_off + 24u] = (uchar)tsz;

        if (dir == 0u || dir == 1u) {
            cg_arg_arena(E)[F->b + op_idx] = v;
        }

        long aoff = (long)(int)F->c + (long)((uint)slot * 8u);
        if (kind == 1u) {
            if (v.kind == CG_VK_LVALUE) {
                cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)v.slot);
                cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)aoff);
            } else {
                CgVal rv = cg_to_rvalue(E, v);
                cg_lea(E, (uchar)A64_X0, (long)rv.slot);
                cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)aoff);
            }
        } else if (dir == 1u || dir == 2u) {
            CgVal rv = cg_to_rvalue(E, v);
            cg_load_x(E, (uchar)A64_X0, rv.slot, rv.tid);
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)aoff);
        }

        F->e++;
        E->pos = F->k3 + 1u;
        F->state = 1u;
        return;
    }

    uint site_off = F->a;
    uint num_ops = F->e;
    uint num_args = F->f;
    uint flags = cg_sinit_r32(E, site_off + 44u);
    cg_sinit_w32(E, site_off + 32u, num_ops);
    cg_sinit_w32(E, site_off + 36u, num_args);

    if (E->num_extsyms >= E->extsym_cap) { cg_set_overflow(E, CG_OVF_EXTSYM); return; }
    uint exi = E->num_extsyms++;
    CgExtSym ex;
    ex.name_off = CG_EXTSYM_ASM_TAG;
    ex.name_len = site_off;
    E->extsyms[exi] = ex;

    cg_lea(E, (uchar)A64_X0, (long)(int)F->c);
    cg_op(E, (uchar)A64_IR_BL_SYM, 0, 0, 0, CG_SYM_HELPER_TAG | (CG_HELPER_COUNT + exi), 0);

    int goto_ret_slot = 0;
    if ((flags & 1u) != 0u) {
        goto_ret_slot = cg_alloc_frame(E, 8u, 8u);
        cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)goto_ret_slot);
    }

    for (uint i = 0u; i < num_ops && !E->fatal; i++) {
        uint op_off = site_off + 48u + i * 32u;
        uchar dir = E->sinit[op_off + 22u];
        uchar kind = E->sinit[op_off + 23u];
        uchar slot = E->sinit[op_off + 27u];
        if ((dir == 0u || dir == 1u) && kind == 0u && slot != 0xFFu) {
            CgVal lhs = cg_arg_arena(E)[F->b + i];
            long aoff = (long)(int)F->c + (long)((uint)slot * 8u);
            CgVal tmp = cg_new_scalar_val(E, lhs.tid);
            cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)aoff);
            cg_store_x(E, (uchar)A64_X0, tmp.slot, lhs.tid);
            cg_store_lvalue(E, lhs, tmp);
        }
    }

    if ((flags & 1u) != 0u) {
        uint goto_s = cg_sinit_r32(E, site_off + 24u);
        uint goto_e = cg_sinit_r32(E, site_off + 28u);
        uint gidx = 0u;
        for (uint q = goto_s; q < goto_e && !E->fatal; q++) {
            if (cgk(E, q) != (uchar)TK_IDENT) continue;
            uint lo = E->tok_off[q], ll = E->tok_len[q];
            ulong lh = decl_hash_src(E->src, lo, ll);
            uint is_new = 0u;
            uint lid = cg_get_goto_label(E, lo, ll, lh, &is_new);
            if (E->fatal) return;
            gidx++;
            cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)goto_ret_slot);
            cg_cmp_imm64(E, (uchar)A64_X0, (long)gidx);
            cg_bcond(E, (uchar)A64_CC_EQ, lid);
        }
    }

    E->arg_top = F->b;
    E->pos = F->g + 1u;
    if (cgk(E, E->pos) == (uchar)TK_SEMI) E->pos++;
    if (E->stmt_expr_depth == 0u) E->frame_top = E->perm_frame_top;
    cg_pop(E);
}

// ============================================================
// Main kernel: 1 GPU thread per FuncJob, zero recursion
// ============================================================
inline void cg_copy_param_from_stack(device CgEnv* E, int local_off, uint sz,
                                     int pos_x29_off)
{
    int src_slot = cg_alloc_frame(E, 8u, 8u);
    cg_lea(E, (uchar)A64_X0, (long)pos_x29_off);
    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)src_slot);
    int dst_slot = cg_addr_of_local_slot(E, local_off);
    cg_emit_copy_bytes(E, dst_slot, src_slot, sz);
}

kernel void k_func_codegen_metal(
    device const uchar* tok_kind [[buffer(0)]],
    device const uint* tok_off [[buffer(1)]],
    device const uint* tok_len [[buffer(2)]],
    device const ulong* tok_val [[buffer(3)]],
    device const ushort* tok_flags [[buffer(4)]],
    device const uint* tok_match [[buffer(5)]],
    device const uchar* src [[buffer(6)]],
    device const DeclTuSlice* decl_slices [[buffer(7)]],
    device const TypeRec* types_all [[buffer(8)]],
    device const FieldRec* fields_all [[buffer(9)]],
    device const FuncParamRec* params_all [[buffer(10)]],
    device const SymRec* syms_all [[buffer(11)]],
    device const uchar* synth_all [[buffer(12)]],
    device const int32_t* sym_hash_all [[buffer(13)]],
    device const int32_t* tag_hash_all [[buffer(14)]],
    device const Arm64AggClass* agg_all [[buffer(15)]],
    device CgJobSlice* jobs [[buffer(16)]],
    device Arm64IrOp* ops_all [[buffer(17)]],
    device uchar* ro_all [[buffer(18)]],
    device CgStaticVar* statics_all [[buffer(19)]],
    device uchar* sinit_all [[buffer(20)]],
    device CgSReloc* srel_all [[buffer(21)]],
    device TypeRec* ltypes_all [[buffer(22)]],
    device FieldRec* lfields_all [[buffer(23)]],
    device FuncParamRec* lparams_all [[buffer(24)]],
    device CgLocalRoSym* rosyms_all [[buffer(25)]],
    device CgExtSym* extsyms_all [[buffer(26)]],
    device uchar* scratch_all [[buffer(27)]],
    constant uint& num_jobs [[buffer(28)]],
    device const uint* job_order [[buffer(29)]],
    device atomic_uint* next_job [[buffer(30)]],
    uint gid [[thread_position_in_grid]])
{
    uint num_workers = min(num_jobs, CG_MAX_WORKERS);
    if (gid >= num_workers) return;
    device CgScratch* S = (device CgScratch*)(scratch_all + (ulong)gid * (ulong)CG_JOB_SCRATCH_BYTES);
    device CgEnv* E = &S->E;
    for (;;) {
    uint ord = atomic_fetch_add_explicit(next_job, 1u, memory_order_relaxed);
    if (ord >= num_jobs) break;
    uint job_id = job_order[ord];
    CgJobSlice J = jobs[job_id];
    DeclTuSlice ds = decl_slices[J.tu_id];
    S->sp = 0u;
    S->pad = 0u;

    E->tok_kind = tok_kind;
    E->tok_off = tok_off;
    E->tok_len = tok_len;
    E->tok_val = tok_val;
    E->tok_flags = tok_flags;
    E->tok_match = tok_match;
    E->src = src;
    E->types = types_all + ds.type_base;
    E->fields = fields_all + ds.field_base;
    E->params = params_all + ds.param_base;
    E->syms = syms_all + ds.sym_base;
    E->synth = synth_all + ds.synth_base;
    E->sym_hash = sym_hash_all + ds.hash_base;
    E->tag_hash = tag_hash_all + ds.hash_base;
    E->agg = agg_all + ds.type_base;
    E->num_shared_types = ds.num_types;
    E->num_shared_fields = ds.num_fields;
    E->num_shared_params = ds.num_params;
    E->num_shared_syms = ds.num_syms;
    E->hash_cap = ds.hash_cap;
    E->type_base = ds.type_base;
    E->field_base = ds.field_base;
    E->param_base = ds.param_base;
    E->sym_base = ds.sym_base;
    E->ro_sym_base_unused = 0u;

    E->ops = ops_all + J.op_base;
    E->op_cap = J.op_cap;
    E->cur_ops = 0u;
    E->ro = ro_all + J.ro_base;
    E->ro_cap = J.ro_cap;
    E->ro_size = 0u;
    E->sinit = sinit_all + J.sinit_base;
    E->sinit_cap = J.sinit_cap;
    E->sinit_size = 0u;
    E->static_vars = statics_all + J.static_base;
    E->static_cap = J.static_cap;
    E->num_static_vars = 0u;
    E->srel = srel_all + J.srel_base;
    E->srel_cap = J.srel_cap;
    E->num_srelocs = 0u;
    E->rosyms = rosyms_all + J.rosym_base;
    E->rosym_cap = J.rosym_cap;
    E->num_rosyms = 0u;
    E->extsyms = extsyms_all + J.extsym_base;
    E->extsym_cap = J.extsym_cap;
    E->num_extsyms = 0u;
    E->ltypes = ltypes_all + J.ltype_base;
    E->ltype_cap = J.ltype_cap;
    E->num_ltypes = 0u;
    E->lfields = lfields_all + J.lfield_base;
    E->lfield_cap = J.lfield_cap;
    E->num_lfields = 0u;
    E->lparams = lparams_all + J.lparam_base;
    E->lparam_cap = J.lparam_cap;
    E->num_lparams = 0u;

    E->pos = J.body_start + 1u;
    E->body_end = J.body_end;
    E->tu_id = J.tu_id;
    E->func_sym_idx = J.sym_idx;
    E->func_type_id = J.func_type_id;
    E->is_variadic = J.is_variadic;
    E->fixed_stack_bytes = 0u;
    E->va_gr_top = 0;
    E->va_vr_top = 0;
    E->va_gr_offs = 0;
    E->va_vr_offs = 0;
    E->num_labels = 0u;
    E->frame_top = 0u;
    E->frame_max = 0u;
    E->perm_frame_top = 0u;
    E->has_setjmp = 0u;
    E->opts_flags = J.opts_flags;
    E->stmt_expr_depth = 0u;
    E->last_stmt_returned = 0u;
    E->sret_slot = -1;
    E->num_locals = 0;
    E->has_vla = 0u;
    E->error_code = CG_OK;
    E->error_tok = 0u;
    E->overflow_flags = 0u;
    E->fatal = 0u;
    E->arg_top = 0u;
    E->pfx_top = 0u;
    E->goto_count = 0u;
    E->loop_count = 0u;
    E->switch_count = 0u;
    E->sw_case_top = 0u;
    E->task_head = 0u;
    E->task_tail = 0u;
    E->nchunks = 0u;
    E->lsp = 0;
    E->pending_decl_align = 0u;
    E->pending_decl_cleanup = 0xFFFFFFFFu;
    E->ret_val = cg_make_void_val();

    TypeRec ft = cg_trec(E, J.func_type_id);
    if (ft.kind != TY_FUNC) {
        cg_set_error(E, CG_ERR_BAD_TYPE, J.body_start);
    }
    E->ret_tid = ft.base;
    E->is_variadic = (uint)ft.is_variadic;

    // Emit PROLOGUE as op 0 (patched at end).
    cg_op(E, (uchar)A64_IR_PROLOGUE, 0, 0, 0, 0, 0);

    // Return aggregate INDIRECT: save incoming x8 (sret pointer).
    if (E->ret_tid != TID_VOID && cg_is_agg_tid(E, E->ret_tid) != 0u) {
        Arm64AggClass rc = cg_agg_class(E, E->ret_tid);
        if (rc.kind == (uchar)A64_AGG_INDIRECT) {
            E->sret_slot = cg_alloc_perm_frame(E, 8u, 8u);
            cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X8, (uchar)A64_X29, 0, 0,
                  (ulong)(long)E->sret_slot);
        }
    }

    // AAPCS64 (ELF64) variadic prologue: save untouched GP/VR arg registers BEFORE
    // any named-parameter memcpy can clobber x0..x7 / v0..v7.
    if (E->is_variadic != 0u && (E->opts_flags & 2u) != 0u && !E->fatal) {
        uint fgpr = 0u, ffpr = 0u;
        for (uint i = 0u; i < J.params_count; i++) {
            FuncParamRec pr = cg_get_param(E, J.params_start + i);
            uint tid = pr.type_id;
            uint sz = cg_tsize(E, tid);
            if (sz == 0u) sz = 1u;
            if (cg_is_agg_tid(E, tid) != 0u) {
                Arm64AggClass ac = cg_agg_class(E, tid);
                if (ac.kind == (uchar)A64_AGG_INDIRECT) {
                    if (fgpr < 8u) fgpr++;
                } else if ((ac.kind == (uchar)A64_AGG_HFA_F32 || ac.kind == (uchar)A64_AGG_HFA_F64) && ac.count > 0u) {
                    if (ffpr + (uint)ac.count <= 8u) ffpr += (uint)ac.count;
                    else ffpr = 8u;
                } else {
                    uint need = (sz > 8u) ? 2u : 1u;
                    if (fgpr + need <= 8u) fgpr += need;
                    else fgpr = 8u;
                }
            } else if (cg_is_float_tid(E, tid) != 0u) {
                if (ffpr < 8u) ffpr++;
            } else if (cg_is_i128_tid(E, tid) != 0u) {
                if ((fgpr & 1u) != 0u) fgpr++;
                if (fgpr + 2u <= 8u) fgpr += 2u;
                else fgpr = 8u;
            } else {
                if (fgpr < 8u) fgpr++;
            }
        }
        if (fgpr < 8u) {
            uint gp_bytes = (8u - fgpr) * 8u;
            int gp_base = cg_alloc_perm_frame(E, gp_bytes, 16u);
            int gp_top = gp_base + (int)gp_bytes;
            for (uint r = fgpr; r < 8u; r++) {
                int roff = gp_top - (int)((8u - r) * 8u);
                cg_op(E, (uchar)A64_IR_STR64, (uchar)(A64_X0 + r), (uchar)A64_X29, 0, 0, (ulong)(long)roff);
            }
            E->va_gr_top = gp_top;
            E->va_gr_offs = -(int)gp_bytes;
        }
        if (ffpr < 8u && (E->opts_flags & 8u) == 0u) {
            uint vr_bytes = (8u - ffpr) * 16u;
            int vr_base = cg_alloc_perm_frame(E, vr_bytes, 16u);
            int vr_top = vr_base + (int)vr_bytes;
            for (uint r = ffpr; r < 8u; r++) {
                int roff = vr_top - (int)((8u - r) * 16u);
                cg_op(E, (uchar)A64_IR_FSTR64, (uchar)(A64_V0 + r), (uchar)A64_X29, 0, 0, (ulong)(long)roff);
            }
            E->va_vr_top = vr_top;
            E->va_vr_offs = -(int)vr_bytes;
        }
    }

    // Incoming parameters per ARM64 ABI (Darwin / AAPCS64).
    uint gpr_idx = 0u, fpr_idx = 0u, stack_off = 0u;
    for (uint i = 0u; i < J.params_count && !E->fatal; i++) {
        FuncParamRec pr = cg_get_param(E, J.params_start + i);
        uint tid = pr.type_id;
        uint k = cg_kind(E, tid);
        uint sz = cg_tsize(E, tid);
        if (sz == 0u) sz = 1u;
        uint al = cg_talign(E, tid);
        uint allocsz = sz;
        if (k == TY_STRUCT || k == TY_UNION || k == TY_ARRAY || cg_is_valist_agg(E, tid) != 0u) allocsz = (sz + 7u) & ~7u;
        int local_off = cg_alloc_perm_frame(E, allocsz, al);
        if (pr.name_len != 0u) {
            cg_add_local(E, pr.name_off, pr.name_len, pr.name_hash, tid, local_off,
                         CG_LF_PARAM, 0u, 0u);
        }
        if (cg_is_agg_tid(E, tid) != 0u) {
            Arm64AggClass ac = cg_agg_class(E, tid);
            if (ac.kind == (uchar)A64_AGG_INDIRECT) {
                int src_ptr = cg_alloc_frame(E, 8u, 8u);
                if (gpr_idx < 8u) {
                    uchar reg = (uchar)(A64_X0 + gpr_idx);
                    cg_op(E, (uchar)A64_IR_STR64, reg, (uchar)A64_X29, 0, 0, (ulong)(long)src_ptr);
                    gpr_idx++;
                } else {
                    stack_off = (stack_off + 7u) & ~7u;
                    long soff = 16L + (long)stack_off;
                    cg_op(E, (uchar)A64_IR_LDR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)soff);
                    cg_op(E, (uchar)A64_IR_STR64, (uchar)A64_X0, (uchar)A64_X29, 0, 0, (ulong)(long)src_ptr);
                    stack_off += 8u;
                }
                int dst_ptr = cg_addr_of_local_slot(E, local_off);
                cg_emit_copy_bytes(E, dst_ptr, src_ptr, sz);
            } else if (ac.kind == (uchar)A64_AGG_HFA_F32 || ac.kind == (uchar)A64_AGG_HFA_F64) {
                uint cnt = (uint)ac.count;
                uint elem = (ac.kind == (uchar)A64_AGG_HFA_F32) ? 4u : 8u;
                uint etid = (ac.kind == (uchar)A64_AGG_HFA_F32) ? TID_F32 : TID_F64;
                if (fpr_idx + cnt <= 8u) {
                    for (uint j = 0u; j < cnt; j++) {
                        uchar vreg = (uchar)(A64_V0 + fpr_idx + j);
                        cg_store_fp_base(E, vreg, (uchar)A64_X29,
                                         (long)local_off + (long)(j * elem), etid);
                    }
                    fpr_idx += cnt;
                } else {
                    fpr_idx = 8u;
                    uint al2 = cg_talign(E, tid); if (al2 < 1u) al2 = 1u;
                    uint sz2 = cg_tsize(E, tid); if (sz2 < 1u) sz2 = 1u;
                    if ((E->opts_flags & 2u) != 0u) { if (al2 < 8u) al2 = 8u; sz2 = (sz2 + 7u) & ~7u; }
                    stack_off = (stack_off + al2 - 1u) & ~(al2 - 1u);
                    cg_copy_param_from_stack(E, local_off, sz, 16 + (int)stack_off);
                    stack_off += sz2;
                }
            } else { // GPR aggregate
                uint need = (sz > 8u) ? 2u : 1u;
                if (gpr_idx + need <= 8u) {
                    uchar r0 = (uchar)(A64_X0 + gpr_idx);
                    cg_op(E, (uchar)A64_IR_STR64, r0, (uchar)A64_X29, 0, 0, (ulong)(long)local_off);
                    if (need == 2u) {
                        uchar r1 = (uchar)(A64_X0 + gpr_idx + 1u);
                        cg_op(E, (uchar)A64_IR_STR64, r1, (uchar)A64_X29, 0, 0,
                              (ulong)(long)(local_off + 8));
                    }
                    gpr_idx += need;
                } else {
                    gpr_idx = 8u;
                    uint al2 = cg_talign(E, tid); if (al2 < 8u) al2 = 8u;
                    uint sz2 = cg_tsize(E, tid); if (sz2 < 1u) sz2 = 1u;
                    stack_off = (stack_off + al2 - 1u) & ~(al2 - 1u);
                    cg_copy_param_from_stack(E, local_off, sz, 16 + (int)stack_off);
                    stack_off += (sz2 + 7u) & ~7u;
                }
            }
        } else if (cg_is_float_tid(E, tid) != 0u) {
            if (fpr_idx < 8u) {
                uchar vreg = (uchar)(A64_V0 + fpr_idx);
                cg_store_fp_base(E, vreg, (uchar)A64_X29, (long)local_off, tid);
                fpr_idx++;
            } else {
                uint is_elf = ((E->opts_flags & 2u) != 0u) ? 1u : 0u;
                uint al2 = cg_talign(E, tid); if (al2 < 1u) al2 = 1u;
                uint sz2 = cg_tsize(E, tid); if (sz2 < 1u) sz2 = 1u;
                if (is_elf != 0u) { if (al2 < 8u) al2 = 8u; sz2 = (sz2 + 7u) & ~7u; }
                stack_off = (stack_off + al2 - 1u) & ~(al2 - 1u);
                cg_load_fp_base(E, (uchar)A64_V0, (uchar)A64_X29, 16L + (long)stack_off, tid);
                cg_store_fp(E, (uchar)A64_V0, local_off, tid);
                stack_off += sz2;
            }
        } else if (cg_is_i128_tid(E, tid) != 0u) {
            if ((gpr_idx & 1u) != 0u) gpr_idx++;
            if (gpr_idx + 2u <= 8u) {
                uchar r0 = (uchar)(A64_X0 + gpr_idx);
                cg_store128_base(E, r0, (uchar)(r0 + 1u), (uchar)A64_X29, (long)local_off);
                gpr_idx += 2u;
            } else {
                gpr_idx = 8u;
                stack_off = (stack_off + 15u) & ~15u;
                cg_copy_param_from_stack(E, local_off, sz, 16 + (int)stack_off);
                stack_off += 16u;
            }
        } else {
            if (gpr_idx < 8u) {
                uchar reg = (uchar)(A64_X0 + gpr_idx);
                cg_store_x_base(E, reg, (uchar)A64_X29, (long)local_off, tid);
                gpr_idx++;
            } else {
                uint is_elf = ((E->opts_flags & 2u) != 0u) ? 1u : 0u;
                uint al2 = cg_talign(E, tid); if (al2 < 1u) al2 = 1u;
                uint sz2 = cg_tsize(E, tid); if (sz2 < 1u) sz2 = 1u;
                if (is_elf != 0u) { if (al2 < 8u) al2 = 8u; sz2 = (sz2 + 7u) & ~7u; }
                stack_off = (stack_off + al2 - 1u) & ~(al2 - 1u);
                cg_load_x_base(E, (uchar)A64_X0, (uchar)A64_X29, 16L + (long)stack_off, tid);
                cg_store_x(E, (uchar)A64_X0, local_off, tid);
                stack_off += sz2;
            }
        }
    }
    E->fixed_stack_bytes = (stack_off + 7u) & ~7u;
    E->frame_top = E->perm_frame_top;

    // Push function body block frame.
    uint bidx = cg_push(E, (uchar)FR_BLOCK);
    if (bidx != 0xFFFFFFFFu) cg_frames(E)[bidx].a = (uint)E->num_locals;

    // Main iterative parsing/emission loop.
    uint guard = 0u;
    while (cg_sp_get(E) > 0u && E->fatal == 0u && guard < 4000000u) {
        guard++;
        device CgFrame* F = cg_top(E);
        switch ((CgFrameKind)F->kind) {
            case FR_BLOCK: cg_step_block(E, F); break;
            case SF_STMT: cg_step_stmt(E, F); break;
            case SF_IF: cg_step_if(E, F); break;
            case SF_WHILE: cg_step_while(E, F); break;
            case SF_DO: cg_step_do(E, F); break;
            case SF_FOR: cg_step_for(E, F); break;
            case SF_SWITCH: cg_step_switch(E, F); break;
            case SF_RETURN: cg_step_return(E, F); break;
            case FR_DECL: cg_step_decl(E, F); break;
            case FR_INIT: cg_step_init(E, F); break;
            case FR_EXPR: cg_step_expr(E, F); break;
            case FR_ASSIGN: cg_step_assign(E, F); break;
            case FR_COND: cg_step_cond(E, F); break;
            case FR_BIN: cg_step_bin(E, F); break;
            case FR_UNARY: cg_step_unary(E, F); break;
            case FR_PRIMARY: cg_step_primary(E, F); break;
            case FR_STMT_EXPR: cg_step_stmt_expr(E, F); break;
            case FR_ASM: cg_step_asm(E, F); break;
            default: cg_set_error(E, CG_ERR_SYNTAX, E->pos); break;
        }
    }
    if (guard >= 4000000u && E->fatal == 0u) cg_set_error(E, CG_ERR_TOO_DEEP, E->pos);

    if (E->fatal == 0u) {
        // All goto labels must be defined.
        for (uint i = 0u; i < E->goto_count; i++) {
            if (E->gotos[i].defined == 0u) {
                cg_set_error(E, CG_ERR_SYNTAX, E->body_end);
                break;
            }
        }
    }
    if (E->fatal == 0u) {
        // Fall-through return (main implicitly returns 0).
        cg_emit_return_value(E, cg_make_void_val(), 0u);
    }
    if (E->fatal != 0u && E->error_code == CG_OK) E->error_code = CG_ERR_SYNTAX;
    if (E->cur_ops > 0u) {
        uint frame_size = (E->frame_max + 15u) & ~15u;
        if (frame_size > 0x7FFFFF00u) {
            E->overflow_flags |= CG_OVF_FRAME;
            if (E->error_code == CG_OK) E->error_code = CG_ERR_NOMEM;
        }
        Arm64IrOp po = E->ops[0];
        po.imm = (ulong)frame_size;
        po.aux = 0u;
        E->ops[0] = po;
    }

    J.num_ops = E->cur_ops;
    J.num_labels = E->num_labels;
    J.ro_size = E->ro_size;
    J.num_ro_syms = E->num_rosyms;
    J.num_static_vars = E->num_static_vars;
    J.sinit_size = E->sinit_size;
    J.num_srelocs = E->num_srelocs;
    J.num_ext_syms = E->num_extsyms;
    J.error_code = E->error_code;
    J.error_tok = E->error_tok;
    J.overflow_flags = E->overflow_flags;
    J.has_vla = E->has_vla;
    jobs[job_id] = J;
    }
}

// ============================================================
// Phase 3C -> 3A in-place GPU symbol remap (1 thread per job)
// ============================================================
kernel void k_cg_remap_ops_metal(
    device const CgRemapJobDesc* remap_jobs [[buffer(0)]],
    device const uint* decl_map [[buffer(1)]],
    device const uint* ro_map [[buffer(2)]],
    device const uint* static_map [[buffer(3)]],
    device const uint* helper_map [[buffer(4)]],
    device const uint* ext_map [[buffer(5)]],
    device Arm64IrOp* ops [[buffer(6)]],
    device atomic_uint* err_flag [[buffer(7)]],
    constant uint& num_jobs [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= num_jobs) return;
    CgRemapJobDesc d = remap_jobs[gid];
    uint op_end = d.op_base + d.num_ops;
    for (uint i = d.op_base; i < op_end; i++) {
        Arm64IrOp o = ops[i];
        uint opc = (uint)o.op;
        if (opc != (uint)A64_IR_BL_SYM && opc != (uint)A64_IR_ADDR_SYM &&
            opc != (uint)A64_IR_ADDR_GOT) continue;
        uint aux = o.aux;
        uint tag = aux & CG_SYM_TAG_MASK;
        uint idx = aux & CG_SYM_INDEX_MASK;
        uint naux = 0xFFFFFFFFu;
        if (tag == CG_SYM_DECL_BASE) {
            if (idx < d.decl_map_len) naux = decl_map[d.decl_map_off + idx];
        } else if (tag == CG_SYM_RO_TAG) {
            if (idx < d.ro_map_len) naux = ro_map[d.ro_map_off + idx];
        } else if (tag == CG_SYM_STATIC_TAG) {
            if (idx < d.static_map_len) naux = static_map[d.static_map_off + idx];
        } else {
            if (idx < CG_HELPER_COUNT) {
                naux = helper_map[d.helper_map_off + idx];
            } else {
                uint exi = idx - CG_HELPER_COUNT;
                if (exi < d.ext_map_len) naux = ext_map[d.ext_map_off + exi];
            }
        }
        if (naux == 0xFFFFFFFFu) {
            atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);
        } else {
            o.aux = naux;
            ops[i] = o;
        }
    }
}

