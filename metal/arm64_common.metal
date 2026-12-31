#ifndef ARM64_COMMON_METAL
#define ARM64_COMMON_METAL

// Shared C++/MSL ARM64 backend types. Mirrors arm64_types_metal.h byte-for-byte.
// Included after <metal_stdlib> (types uchar/ushort/uint/ulong are built in).

enum A64Reg : uchar {
    A64_X0 = 0,  A64_X1 = 1,  A64_X2 = 2,  A64_X3 = 3,
    A64_X4 = 4,  A64_X5 = 5,  A64_X6 = 6,  A64_X7 = 7,
    A64_X8 = 8,  A64_X9 = 9,  A64_X10 = 10, A64_X11 = 11,
    A64_X12 = 12, A64_X13 = 13, A64_X14 = 14, A64_X15 = 15,
    A64_X16 = 16, A64_X17 = 17, A64_X18 = 18, A64_X19 = 19,
    A64_X20 = 20, A64_X21 = 21, A64_X22 = 22, A64_X23 = 23,
    A64_X24 = 24, A64_X25 = 25, A64_X26 = 26, A64_X27 = 27,
    A64_X28 = 28, A64_X29 = 29, A64_X30 = 30, A64_X31 = 31,
    A64_FP = 29,
    A64_LR = 30,
    A64_XZR = 31,
    A64_SP = 32,
    A64_V0 = 0,   A64_V1 = 1,   A64_V2 = 2,   A64_V3 = 3,
    A64_V4 = 4,   A64_V5 = 5,   A64_V6 = 6,   A64_V7 = 7,
    A64_V8 = 8,   A64_V9 = 9,   A64_V10 = 10, A64_V11 = 11,
    A64_V12 = 12, A64_V13 = 13, A64_V14 = 14, A64_V15 = 15,
    A64_V16 = 16, A64_V17 = 17, A64_V18 = 18, A64_V19 = 19,
    A64_V20 = 20, A64_V21 = 21, A64_V22 = 22, A64_V23 = 23,
    A64_V24 = 24, A64_V25 = 25, A64_V26 = 26, A64_V27 = 27,
    A64_V28 = 28, A64_V29 = 29, A64_V30 = 30, A64_V31 = 31,
    A64_SCRATCH0 = 16,
    A64_SCRATCH1 = 17
};

enum A64Cond : uchar {
    A64_CC_EQ = 0,
    A64_CC_NE = 1,
    A64_CC_CS = 2,
    A64_CC_CC = 3,
    A64_CC_MI = 4,
    A64_CC_PL = 5,
    A64_CC_VS = 6,
    A64_CC_VC = 7,
    A64_CC_HI = 8,
    A64_CC_LS = 9,
    A64_CC_GE = 10,
    A64_CC_LT = 11,
    A64_CC_GT = 12,
    A64_CC_LE = 13,
    A64_CC_AL = 14
};

enum A64IrOpcode : uchar {
    A64_IR_NOP = 0,
    A64_IR_PROLOGUE,
    A64_IR_EPILOGUE_RET,
    A64_IR_LABEL,
    A64_IR_B,
    A64_IR_B_COND,
    A64_IR_CBZ64,
    A64_IR_CBNZ64,
    A64_IR_CBZ32,
    A64_IR_CBNZ32,
    A64_IR_BL_SYM,
    A64_IR_BLR,
    A64_IR_MOV_RR64,
    A64_IR_MOV_RR32,
    A64_IR_MOV_IMM64,
    A64_IR_MOV_IMM32,
    A64_IR_ADDR_SYM,
    A64_IR_ADDR_GOT,
    A64_IR_LEA_FP,
    A64_IR_LDR64,
    A64_IR_LDR32,
    A64_IR_LDRSW,
    A64_IR_LDRH,
    A64_IR_LDRSH,
    A64_IR_LDRB,
    A64_IR_LDRSB,
    A64_IR_STR64,
    A64_IR_STR32,
    A64_IR_STRH,
    A64_IR_STRB,
    A64_IR_ADD64,
    A64_IR_ADD32,
    A64_IR_ADD_IMM64,
    A64_IR_ADD_IMM32,
    A64_IR_SUB64,
    A64_IR_SUB32,
    A64_IR_SUB_IMM64,
    A64_IR_SUB_IMM32,
    A64_IR_MUL64,
    A64_IR_MUL32,
    A64_IR_SDIV64,
    A64_IR_SDIV32,
    A64_IR_UDIV64,
    A64_IR_UDIV32,
    A64_IR_SREM64,
    A64_IR_SREM32,
    A64_IR_UREM64,
    A64_IR_UREM32,
    A64_IR_AND64,
    A64_IR_AND32,
    A64_IR_ORR64,
    A64_IR_ORR32,
    A64_IR_EOR64,
    A64_IR_EOR32,
    A64_IR_LSL64,
    A64_IR_LSL32,
    A64_IR_LSR64,
    A64_IR_LSR32,
    A64_IR_ASR64,
    A64_IR_ASR32,
    A64_IR_LSL_IMM64,
    A64_IR_LSL_IMM32,
    A64_IR_LSR_IMM64,
    A64_IR_LSR_IMM32,
    A64_IR_ASR_IMM64,
    A64_IR_ASR_IMM32,
    A64_IR_NEG64,
    A64_IR_NEG32,
    A64_IR_MVN64,
    A64_IR_MVN32,
    A64_IR_SXTB64,
    A64_IR_SXTH64,
    A64_IR_SXTW64,
    A64_IR_UXTB32,
    A64_IR_UXTH32,
    A64_IR_CMP64,
    A64_IR_CMP32,
    A64_IR_CMP_IMM64,
    A64_IR_CMP_IMM32,
    A64_IR_CSET,
    A64_IR_FLDR32,
    A64_IR_FLDR64,
    A64_IR_FSTR32,
    A64_IR_FSTR64,
    A64_IR_FMOV_G2F32,
    A64_IR_FMOV_F2G32,
    A64_IR_FMOV_G2F64,
    A64_IR_FMOV_F2G64,
    A64_IR_FMOV_RR32,
    A64_IR_FMOV_RR64,
    A64_IR_FADD32,
    A64_IR_FADD64,
    A64_IR_FSUB32,
    A64_IR_FSUB64,
    A64_IR_FMUL32,
    A64_IR_FMUL64,
    A64_IR_FDIV32,
    A64_IR_FDIV64,
    A64_IR_FNEG32,
    A64_IR_FNEG64,
    A64_IR_FCMP32,
    A64_IR_FCMP64,
    A64_IR_FCVT_S2D,
    A64_IR_FCVT_D2S,
    A64_IR_SCVTF32,
    A64_IR_SCVTF64,
    A64_IR_UCVTF32,
    A64_IR_UCVTF64,
    A64_IR_FCVTZS32,
    A64_IR_FCVTZS64,
    A64_IR_FCVTZU32,
    A64_IR_FCVTZU64,
    A64_IR_SCVTF_W2D,
    A64_IR_UCVTF_W2D,
    A64_IR_SCVTF_X2S,
    A64_IR_UCVTF_X2S,
    A64_IR_FCVTZS_D2W,
    A64_IR_FCVTZU_D2W,
    A64_IR_FCVTZS_S2X,
    A64_IR_FCVTZU_S2X,
    A64_IR_REV16_32,
    A64_IR_REV32,
    A64_IR_REV64,
    A64_IR_CLZ32,
    A64_IR_CLZ64,
    A64_IR_RBIT32,
    A64_IR_RBIT64,
    A64_IR_ADR_LBL,
    A64_IR_BR,
    A64_IR_COUNT
};

struct Arm64IrOp {
    uchar op;
    uchar r1;
    uchar r2;
    uchar r3;
    uint  aux;
    ulong imm;
};
static_assert(sizeof(Arm64IrOp) == 16, "Arm64IrOp layout mismatch");

enum ObjSection : uchar {
    OBJ_SEC_UNDEF = 0,
    OBJ_SEC_TEXT  = 1,
    OBJ_SEC_CONST = 2,
    OBJ_SEC_DATA  = 3,
    OBJ_SEC_BSS   = 4
};

enum ObjLinkage : uchar {
    OBJ_LINK_LOCAL  = 0,
    OBJ_LINK_GLOBAL = 1,
    OBJ_LINK_EXTERN = 2
};

enum Arm64RelocType : uint {
    ARM64_RELOC_UNSIGNED          = 0,
    ARM64_RELOC_BRANCH26          = 2,
    ARM64_RELOC_PAGE21            = 3,
    ARM64_RELOC_PAGEOFF12         = 4,
    ARM64_RELOC_GOT_LOAD_PAGE21   = 5,
    ARM64_RELOC_GOT_LOAD_PAGEOFF12 = 6,
    ARM64_RELOC_ADDEND            = 10
};

struct ObjSymInput {
    uint name_off;
    uint name_len;
    uint func_idx;
    uint value;
    uchar section;
    uchar linkage;
    uchar add_underscore;
    uchar is_weak;
};
static_assert(sizeof(ObjSymInput) == 20, "ObjSymInput layout mismatch");

struct ObjDataRelocInput {
    uint tu_id;
    uint data_off;
    uint sym_idx;
    int  addend;
};
static_assert(sizeof(ObjDataRelocInput) == 16, "ObjDataRelocInput layout mismatch");

struct ObjFuncInput {
    uint tu_id;
    uint sym_idx;
    uint ir_start;
    uint ir_count;
    uint num_labels;
};
static_assert(sizeof(ObjFuncInput) == 20, "ObjFuncInput layout mismatch");

struct ObjTuInput {
    uint sym_start;
    uint sym_count;
    uint func_start;
    uint func_count;
    uint const_off;
    uint const_len;
    uint data_off;
    uint data_len;
    uint bss_size;
    uint data_reloc_start;
    uint data_reloc_count;
    uchar const_align_p2;
    uchar data_align_p2;
    uchar bss_align_p2;
    uchar _pad;
};
static_assert(sizeof(ObjTuInput) == 48, "ObjTuInput layout mismatch");

struct ObjCodeReloc {
    uint func_idx;
    uint code_byte_off;
    uint sym_idx;
    uint reloc_type;
    int  addend;
};
static_assert(sizeof(ObjCodeReloc) == 20, "ObjCodeReloc layout mismatch");

struct MachoTuLayout {
    uint text_size;
    uint text_file_off;
    uint const_size;
    uint const_file_off;
    uint data_size;
    uint data_file_off;
    uint bss_size;
    uint text_vm;
    uint const_vm;
    uint data_vm;
    uint bss_vm;
    uint vmsize;
    uint text_reloff;
    uint text_nreloc;
    uint data_reloff;
    uint data_nreloc;
    uint symoff;
    uint nsyms;
    uint nlocal;
    uint nextdef;
    uint nundef;
    uint stroff;
    uint strsize;
    uint file_size;
    uint nsects;
    uint text_sect;
    uint const_sect;
    uint data_sect;
    uint bss_sect;
    uint _pad;
};
static_assert(sizeof(MachoTuLayout) == 120, "MachoTuLayout layout mismatch");

struct Elf64TuLayout {
    uint text_size;
    uint text_off;
    uint const_size;
    uint const_off;
    uint data_size;
    uint data_off;
    uint bss_size;
    uint symtab_off;
    uint strtab_off;
    uint strtab_size;
    uint shstrtab_off;
    uint rela_text_off;
    uint rela_text_count;
    uint rela_data_off;
    uint rela_data_count;
    uint shdr_off;
    uint file_size;
    uint nsyms;
    uint nlocal;
    uint nsects;
    uint sh_text;
    uint sh_const;
    uint sh_data;
    uint sh_bss;
    uint sh_symtab;
    uint sh_strtab;
    uint sh_shstrtab;
    uint sh_rela_text;
    uint sh_rela_data;
    uint _pad;
};
static_assert(sizeof(Elf64TuLayout) == 120, "Elf64TuLayout layout mismatch");

#endif // ARM64_COMMON_METAL
