#pragma once

#include <stdint.h>
#include <stddef.h>

// ============================================================
// Shared C++/MSL ARM64 (AArch64) Backend Types
// ============================================================
// Mirrored byte-for-byte in arm64_common.metal. All padding is
// explicit so C++ (Apple Silicon arm64-apple-darwin) and MSL agree.

// ---------------- Registers ----------------
enum A64Reg : uint8_t {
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
    // Scratch registers reserved by the lowerer for huge immediates/offsets.
    A64_SCRATCH0 = 16,
    A64_SCRATCH1 = 17
};

// ---------------- Condition codes ----------------
enum A64Cond : uint8_t {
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

// ---------------- Compact 16-byte ARM64 IR ----------------
enum A64IrOpcode : uint8_t {
    // Frame & control flow
    A64_IR_NOP = 0,
    A64_IR_PROLOGUE,     // imm = frame_size (16B aligned), aux = callee-save mask bits 0..9 (x19..x28)
    A64_IR_EPILOGUE_RET, // restores x19..x28, x29, x30, sp, RET (uses last PROLOGUE settings)
    A64_IR_LABEL,        // aux = label_id
    A64_IR_B,            // aux = label_id
    A64_IR_B_COND,       // r1 = cc, aux = label_id
    A64_IR_CBZ64,        // r1 = reg, aux = label_id
    A64_IR_CBNZ64,       // r1 = reg, aux = label_id
    A64_IR_CBZ32,        // r1 = reg, aux = label_id
    A64_IR_CBNZ32,       // r1 = reg, aux = label_id
    A64_IR_BL_SYM,       // aux = symbol input index
    A64_IR_BLR,          // r1 = reg

    // Moves, immediates & addresses
    A64_IR_MOV_RR64,     // r1 = dst, r2 = src
    A64_IR_MOV_RR32,
    A64_IR_MOV_IMM64,    // r1 = dst, imm = u64
    A64_IR_MOV_IMM32,    // r1 = dst, imm = u32
    A64_IR_ADDR_SYM,     // r1 = dst, aux = sym_idx, imm = signed addend
    A64_IR_ADDR_GOT,     // r1 = dst, aux = sym_idx
    A64_IR_LEA_FP,       // r1 = dst, imm = signed offset from x29

    // Loads & stores (r1 = data reg, r2 = base reg (A64_SP or GP, 29=FP), imm = signed byte offset)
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

    // Integer ALU (r1 = dst, r2 = lhs, r3 = rhs or imm)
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
    A64_IR_LSL64,        // unconditional register-register variable shift by r3 (incl. r3=X0)
    A64_IR_LSL32,
    A64_IR_LSR64,
    A64_IR_LSR32,
    A64_IR_ASR64,
    A64_IR_ASR32,
    A64_IR_LSL_IMM64,    // immediate shift amount imm & 63
    A64_IR_LSL_IMM32,    // immediate shift amount imm & 31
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
    A64_IR_CSET,         // r1 = dst, r2 = cc

    // Floating point (scalar S/D)
    A64_IR_FLDR32,       // r1 = fp dst, r2 = base xreg, imm = signed offset
    A64_IR_FLDR64,
    A64_IR_FSTR32,       // r1 = fp src, r2 = base xreg, imm = signed offset
    A64_IR_FSTR64,
    A64_IR_FMOV_G2F32,   // r1 = fp dst, r2 = gp src
    A64_IR_FMOV_F2G32,   // r1 = gp dst, r2 = fp src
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
    // Phase 3C: mixed-width int <-> FP conversions
    A64_IR_SCVTF_W2D,    // scvtf d_r1, w_r2
    A64_IR_UCVTF_W2D,    // ucvtf d_r1, w_r2
    A64_IR_SCVTF_X2S,    // scvtf s_r1, x_r2
    A64_IR_UCVTF_X2S,    // ucvtf s_r1, x_r2
    A64_IR_FCVTZS_D2W,   // fcvtzs w_r1, d_r2
    A64_IR_FCVTZU_D2W,   // fcvtzu w_r1, d_r2
    A64_IR_FCVTZS_S2X,   // fcvtzs x_r1, s_r2
    A64_IR_FCVTZU_S2X,   // fcvtzu x_r1, s_r2
    // Phase 3C: bit manipulation
    A64_IR_REV16_32,     // rev16 w_r1, w_r2
    A64_IR_REV32,        // rev w_r1, w_r2
    A64_IR_REV64,        // rev x_r1, x_r2
    A64_IR_CLZ32,        // clz w_r1, w_r2
    A64_IR_CLZ64,        // clz x_r1, x_r2
    A64_IR_RBIT32,       // rbit w_r1, w_r2
    A64_IR_RBIT64,       // rbit x_r1, x_r2
    A64_IR_ADR_LBL,      // adr x_r1, label (aux = label_id)
    A64_IR_BR,           // br x_r1
    A64_IR_COUNT
};

struct Arm64IrOp {
    uint8_t  op;
    uint8_t  r1;
    uint8_t  r2;
    uint8_t  r3;
    uint32_t aux;
    uint64_t imm;
};
static_assert(sizeof(Arm64IrOp) == 16, "Arm64IrOp must be 16 bytes");
static_assert(offsetof(Arm64IrOp, aux) == 4, "Arm64IrOp aux offset");
static_assert(offsetof(Arm64IrOp, imm) == 8, "Arm64IrOp imm offset");

// ---------------- Object emission descriptors ----------------
enum ObjSection : uint8_t {
    OBJ_SEC_UNDEF = 0,
    OBJ_SEC_TEXT  = 1,
    OBJ_SEC_CONST = 2,
    OBJ_SEC_DATA  = 3,
    OBJ_SEC_BSS   = 4
};

enum ObjLinkage : uint8_t {
    OBJ_LINK_LOCAL  = 0,
    OBJ_LINK_GLOBAL = 1,
    OBJ_LINK_EXTERN = 2
};

enum Arm64RelocType : uint32_t {
    ARM64_RELOC_UNSIGNED          = 0,
    ARM64_RELOC_BRANCH26          = 2,
    ARM64_RELOC_PAGE21            = 3,
    ARM64_RELOC_PAGEOFF12         = 4,
    ARM64_RELOC_GOT_LOAD_PAGE21   = 5,
    ARM64_RELOC_GOT_LOAD_PAGEOFF12 = 6,
    ARM64_RELOC_ADDEND            = 10
};

// Input symbol descriptor (lives in the global d_syms array).
// name_off/name_len index into the global symbol-name byte blob.
struct ObjSymInput {
    uint32_t name_off;
    uint32_t name_len;
    uint32_t func_idx;       // for TEXT symbols: owning function index (else UINT32_MAX)
    uint32_t value;          // offset within section for CONST/DATA/BSS (or text offset if func_idx == UINT32_MAX)
    uint8_t  section;        // ObjSection
    uint8_t  linkage;        // ObjLinkage
    uint8_t  add_underscore; // 1 => prepend '_' (Darwin C symbol)
    uint8_t  is_weak;        // 1 => weak symbol (Mach-O N_WEAK_DEF)
};
static_assert(sizeof(ObjSymInput) == 20, "ObjSymInput layout");

// 64-bit data pointer relocation (ARM64_RELOC_UNSIGNED); addend added to slot value.
struct ObjDataRelocInput {
    uint32_t tu_id;
    uint32_t data_off;       // offset within the TU's __data section
    uint32_t sym_idx;        // global input symbol index
    int32_t  addend;
};
static_assert(sizeof(ObjDataRelocInput) == 16, "ObjDataRelocInput layout");

// Function descriptor.
struct ObjFuncInput {
    uint32_t tu_id;
    uint32_t sym_idx;        // global input symbol index
    uint32_t ir_start;
    uint32_t ir_count;
    uint32_t num_labels;
};
static_assert(sizeof(ObjFuncInput) == 20, "ObjFuncInput layout");

// Translation unit descriptor.
struct ObjTuInput {
    uint32_t sym_start;
    uint32_t sym_count;
    uint32_t func_start;
    uint32_t func_count;
    uint32_t const_off;      // offset into global const blob
    uint32_t const_len;
    uint32_t data_off;       // offset into global data blob
    uint32_t data_len;
    uint32_t bss_size;
    uint32_t data_reloc_start;
    uint32_t data_reloc_count;
    uint8_t  const_align_p2; // power-of-two log2 alignment (0 => default 8B)
    uint8_t  data_align_p2;
    uint8_t  bss_align_p2;
    uint8_t  _pad;
};
static_assert(sizeof(ObjTuInput) == 48, "ObjTuInput layout");

// Code relocation produced by lowering (code_byte_off is relative to function start).
struct ObjCodeReloc {
    uint32_t func_idx;
    uint32_t code_byte_off;
    uint32_t sym_idx;
    uint32_t reloc_type;     // Arm64RelocType
    int32_t  addend;
};
static_assert(sizeof(ObjCodeReloc) == 20, "ObjCodeReloc layout");

// Per-TU Mach-O layout produced by k_macho_layout_tus (device-written).
struct MachoTuLayout {
    uint32_t text_size;
    uint32_t text_file_off;
    uint32_t const_size;
    uint32_t const_file_off;
    uint32_t data_size;
    uint32_t data_file_off;
    uint32_t bss_size;
    uint32_t text_vm;
    uint32_t const_vm;
    uint32_t data_vm;
    uint32_t bss_vm;
    uint32_t vmsize;
    uint32_t text_reloff;
    uint32_t text_nreloc;
    uint32_t data_reloff;
    uint32_t data_nreloc;
    uint32_t symoff;
    uint32_t nsyms;
    uint32_t nlocal;
    uint32_t nextdef;
    uint32_t nundef;
    uint32_t stroff;
    uint32_t strsize;
    uint32_t file_size;
    uint32_t nsects;
    uint32_t text_sect;
    uint32_t const_sect;
    uint32_t data_sect;
    uint32_t bss_sect;
    uint32_t _pad;
};
static_assert(sizeof(MachoTuLayout) == 120, "MachoTuLayout layout");

// Mach-O 64-bit constants.
static constexpr uint32_t MACHO_MAGIC_64       = 0xFEEDFACFu;
static constexpr uint32_t MACHO_CPU_TYPE_ARM64 = 0x0100000Cu;
static constexpr uint32_t MACHO_CPU_SUBTYPE_ARM64_ALL = 0u;
static constexpr uint32_t MACHO_FILE_TYPE_OBJECT = 1u;
static constexpr uint32_t MACHO_LC_SEGMENT_64  = 0x19u;
static constexpr uint32_t MACHO_LC_SYMTAB      = 0x2u;
static constexpr uint32_t MACHO_LC_DYSYMTAB    = 0xBu;
static constexpr uint32_t MACHO_LC_BUILD_VERSION = 0x32u;
static constexpr uint32_t MACHO_PLATFORM_MACOS = 1u;
static constexpr uint32_t MACHO_VERSION_14_0   = (14u << 16);
static constexpr uint32_t MACHO_SECTION_TYPE_REGULAR = 0x0u;
static constexpr uint32_t MACHO_SECTION_TYPE_ZEROFILL = 0x1u;
static constexpr uint32_t MACHO_SECTION_ATTR_PURE_INSTRUCTIONS = 0x80000000u;
static constexpr uint32_t MACHO_SECTION_ATTR_SOME_INSTRUCTIONS = 0x00000400u;
static constexpr uint32_t MACHO_TEXT_FLAGS = 0x80000400u;
static constexpr uint8_t  MACHO_N_UNDF = 0x0u;
static constexpr uint8_t  MACHO_N_SECT = 0xEu;
static constexpr uint8_t  MACHO_N_EXT  = 0x1u;

// Per-TU ELF64 layout produced by k_elf64_layout_tus (device-written, 120 bytes).
struct Elf64TuLayout {
    uint32_t text_size;
    uint32_t text_off;
    uint32_t const_size;
    uint32_t const_off;
    uint32_t data_size;
    uint32_t data_off;
    uint32_t bss_size;
    uint32_t symtab_off;
    uint32_t strtab_off;
    uint32_t strtab_size;
    uint32_t shstrtab_off;
    uint32_t rela_text_off;
    uint32_t rela_text_count;
    uint32_t rela_data_off;
    uint32_t rela_data_count;
    uint32_t shdr_off;
    uint32_t file_size;
    uint32_t nsyms;          // excluding STN_UNDEF
    uint32_t nlocal;         // number of local symbols (excluding STN_UNDEF)
    uint32_t nsects;         // total section headers including SHT_NULL
    uint32_t sh_text;
    uint32_t sh_const;
    uint32_t sh_data;
    uint32_t sh_bss;
    uint32_t sh_symtab;
    uint32_t sh_strtab;
    uint32_t sh_shstrtab;
    uint32_t sh_rela_text;
    uint32_t sh_rela_data;
    uint32_t _pad;
};
static_assert(sizeof(Elf64TuLayout) == 120, "Elf64TuLayout layout");
