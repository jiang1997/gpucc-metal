#include "gpu_arm64_macho_metal.h"
#include "metal_primitives.h"

#include <chrono>
#include <mutex>
#include <vector>
#include <cstdio>

struct GpuArm64CacheMetal {
    bool initialized = false;

    id<MTLComputePipelineState> p_lower_count = nil;
    id<MTLComputePipelineState> p_lower_emit = nil;
    id<MTLComputePipelineState> p_macho_layout = nil;
    id<MTLComputePipelineState> p_macho_emit = nil;
    id<MTLComputePipelineState> p_elf64_layout = nil;
    id<MTLComputePipelineState> p_elf64_emit = nil;
    bool elf64_initialized = false;

    MetalBuffer ops;
    MetalBuffer syms;
    MetalBuffer names;
    MetalBuffer funcs;
    MetalBuffer tus;
    MetalBuffer const_blob;
    MetalBuffer data_blob;
    MetalBuffer drelocs;

    MetalBuffer label_base;
    MetalBuffer word_counts;
    MetalBuffer reloc_counts;

    MetalBuffer func_tu_text_off;
    MetalBuffer sym_remap;
    MetalBuffer err_flags;

    void init() {
        if (initialized) return;
        id<MTLDevice> dev = metal_device();
        id<MTLLibrary> libEnc = metal_load_library(dev, "gpu_arm64_enc.metal");
        p_lower_count = metal_make_pipeline(dev, libEnc, "k_arm64_lower_count");
        p_lower_emit  = metal_make_pipeline(dev, libEnc, "k_arm64_lower_emit");
        [libEnc release];

        id<MTLLibrary> libMach = metal_load_library(dev, "gpu_macho.metal");
        p_macho_layout = metal_make_pipeline(dev, libMach, "k_macho_layout_tus");
        p_macho_emit   = metal_make_pipeline(dev, libMach, "k_macho_emit_tus");
        [libMach release];
        initialized = true;
    }

    void ensure_elf64() {
        if (elf64_initialized) return;
        id<MTLDevice> dev = metal_device();
        id<MTLLibrary> libElf = metal_load_library(dev, "gpu_elf64.metal");
        p_elf64_layout = metal_make_pipeline(dev, libElf, "k_elf64_layout_tus");
        p_elf64_emit   = metal_make_pipeline(dev, libElf, "k_elf64_emit_tus");
        [libElf release];
        elf64_initialized = true;
    }
};

static GpuArm64CacheMetal* g_a64_cache = nullptr;
static std::once_flag g_a64_cache_once;

static GpuArm64CacheMetal& a64_cache() {
    std::call_once(g_a64_cache_once, [] {
        g_a64_cache = new GpuArm64CacheMetal();
        g_a64_cache->init();
    });
    return *g_a64_cache;
}

static inline uint32_t a64_ceil_div_u32(uint32_t a, uint32_t b) {
    return (a == 0u) ? 0u : (uint32_t)(((uint64_t)a + b - 1u) / b);
}

static void a64_upload(MetalBuffer& b, id<MTLDevice> dev, const void* data, size_t bytes) {
    b.ensure(dev, bytes ? bytes : 1u);
    if (bytes && data) memcpy(b.raw(), data, bytes);
}

// ============================================================
// Host pre-dispatch validation (O(ops))
// ============================================================
static inline bool a64v_is_sp(uint8_t r) {
    return (uint32_t)r == (uint32_t)A64_SP;
}

static inline bool a64v_is_x16(uint8_t r) {
    return (uint32_t)r == (uint32_t)A64_SCRATCH0;
}

static bool a64v_off_scaled_ok(long off, uint32_t scale) {
    if (off < 0L) return false;
    if (scale > 1u && ((off & (long)(scale - 1u)) != 0L)) return false;
    return (off / (long)scale) <= 4095L;
}

static bool a64v_off_unscaled_ok(long off) {
    return off >= -256L && off <= 255L;
}

static bool a64v_validate_input(const GpuArm64Input& in, uint64_t num_ops,
                                 bool skip_ops, std::string& err) {
    auto fail = [&](const std::string& m) -> bool {
        err = m;
        return false;
    };

    const uint64_t num_tus   = (uint64_t)in.tus.size();
    const uint64_t num_funcs = (uint64_t)in.funcs.size();
    const uint64_t num_syms  = (uint64_t)in.syms.size();
    const uint64_t num_names = (uint64_t)in.sym_names.size();
    const uint64_t num_const = (uint64_t)in.const_blob.size();
    const uint64_t num_data  = (uint64_t)in.data_blob.size();
    const uint64_t num_drel  = (uint64_t)in.data_relocs.size();

    std::vector<uint8_t> cov_sym((size_t)num_syms, 0u);
    std::vector<uint8_t> cov_func((size_t)num_funcs, 0u);
    std::vector<uint8_t> cov_drel((size_t)num_drel, 0u);

    uint64_t total_labels64 = 0u;
    for (uint64_t ti = 0; ti < num_tus; ti++) {
        const ObjTuInput& tu = in.tus[(size_t)ti];
        uint64_t sym_end  = (uint64_t)tu.sym_start + tu.sym_count;
        uint64_t func_end = (uint64_t)tu.func_start + tu.func_count;
        uint64_t drel_end = (uint64_t)tu.data_reloc_start + tu.data_reloc_count;
        if (sym_end > num_syms) return fail("TU symbol slice out of bounds");
        if (func_end > num_funcs) return fail("TU function slice out of bounds");
        if ((uint64_t)tu.const_off + tu.const_len > num_const)
            return fail("TU const slice out of bounds");
        if ((uint64_t)tu.data_off + tu.data_len > num_data)
            return fail("TU data slice out of bounds");
        if (drel_end > num_drel) return fail("TU data reloc slice out of bounds");
        if (tu.const_align_p2 > 12u || tu.data_align_p2 > 12u || tu.bss_align_p2 > 12u)
            return fail("TU section alignment exceeds 4096 bytes");

        for (uint64_t s = tu.sym_start; s < sym_end; s++) {
            if (cov_sym[(size_t)s]) return fail("overlapping TU symbol ownership");
            cov_sym[(size_t)s] = 1u;
            const ObjSymInput& sym = in.syms[(size_t)s];
            if ((uint64_t)sym.name_off + sym.name_len > num_names)
                return fail("symbol name slice out of bounds");
            if (sym.section > OBJ_SEC_BSS) return fail("invalid symbol section");
            if (sym.linkage > OBJ_LINK_EXTERN) return fail("invalid symbol linkage");
            if (sym.section == OBJ_SEC_TEXT && sym.func_idx != UINT32_MAX) {
                if ((uint64_t)sym.func_idx < (uint64_t)tu.func_start ||
                    (uint64_t)sym.func_idx >= func_end)
                    return fail("TEXT symbol func_idx outside owning TU");
            }
            if (sym.section == OBJ_SEC_CONST) {
                if (tu.const_len == 0u || sym.value > tu.const_len)
                    return fail("CONST symbol in empty/out-of-range section");
            } else if (sym.section == OBJ_SEC_DATA) {
                if (tu.data_len == 0u || sym.value > tu.data_len)
                    return fail("DATA symbol in empty/out-of-range section");
            } else if (sym.section == OBJ_SEC_BSS) {
                if (tu.bss_size == 0u || sym.value > tu.bss_size)
                    return fail("BSS symbol in empty/out-of-range section");
            }
        }

        // Data relocations (bounds, ownership, alignment, symbol ownership).
        if (tu.data_reloc_count > 0u) {
            if (tu.data_len < 8u) return fail("data reloc with TU data_len < 8");
            for (uint64_t d = tu.data_reloc_start; d < drel_end; d++) {
                if (cov_drel[(size_t)d]) return fail("overlapping TU data reloc ownership");
                cov_drel[(size_t)d] = 1u;
                const ObjDataRelocInput& dr = in.data_relocs[(size_t)d];
                if (dr.tu_id != (uint32_t)ti) return fail("data reloc tu_id mismatch");
                if ((uint64_t)dr.sym_idx < (uint64_t)tu.sym_start ||
                    (uint64_t)dr.sym_idx >= sym_end)
                    return fail("data reloc sym_idx outside owning TU");
                if ((dr.data_off & 7u) != 0u) return fail("unaligned data reloc offset");
                if ((uint64_t)dr.data_off + 8u > (uint64_t)tu.data_len)
                    return fail("data reloc offset out of bounds");
            }
        }

        // Functions in this TU: structure, labels, ops, cross-TU refs.
        for (uint64_t f = tu.func_start; f < func_end; f++) {
            if (cov_func[(size_t)f]) return fail("overlapping TU function ownership");
            cov_func[(size_t)f] = 1u;
            const ObjFuncInput& fn = in.funcs[(size_t)f];
            if (fn.tu_id != (uint32_t)ti) return fail("function tu_id mismatch");
            if ((uint64_t)fn.ir_start + fn.ir_count > num_ops)
                return fail("function IR slice out of bounds");
            if ((uint64_t)fn.sym_idx < (uint64_t)tu.sym_start ||
                (uint64_t)fn.sym_idx >= sym_end)
                return fail("function sym_idx outside owning TU");
            total_labels64 += (uint64_t)fn.num_labels;
            if (total_labels64 > 0xFFFFFFFFULL)
                return fail("total label count exceeds 32-bit range");

            uint64_t ir_start = (uint64_t)fn.ir_start;
            uint64_t ir_end = ir_start + (uint64_t)fn.ir_count;
            if (skip_ops) continue;
            std::vector<uint8_t> defined((size_t)fn.num_labels, 0u);

            for (uint64_t i = ir_start; i < ir_end; i++) {
                const Arm64IrOp& o = in.ops[(size_t)i];
                if ((uint32_t)o.op >= (uint32_t)A64_IR_COUNT)
                    return fail("unknown ARM64 IR opcode");
                if (o.r1 > A64_SP || o.r2 > A64_SP || o.r3 > A64_SP)
                    return fail("ARM64 IR register out of range");

                switch ((A64IrOpcode)o.op) {
                    case A64_IR_NOP:
                    case A64_IR_EPILOGUE_RET:
                    case A64_IR_B:
                    case A64_IR_B_COND:
                        break;
                    case A64_IR_PROLOGUE: {
                        int64_t frame = (int64_t)o.imm;
                        if (frame < 0 || frame > 0x7FFFFF00LL)
                            return fail("PROLOGUE frame size out of range");
                        break;
                    }
                    case A64_IR_LABEL:
                        if (o.aux >= fn.num_labels)
                            return fail("LABEL id out of range");
                        if (defined[(size_t)o.aux])
                            return fail("duplicate LABEL id");
                        defined[(size_t)o.aux] = 1u;
                        break;
                    case A64_IR_CBZ64:
                    case A64_IR_CBNZ64:
                    case A64_IR_CBZ32:
                    case A64_IR_CBNZ32:
                        if (a64v_is_sp(o.r1))
                            return fail("SP used as CBZ/CBNZ register");
                        break;
                    case A64_IR_BL_SYM:
                        if ((uint64_t)o.aux < (uint64_t)tu.sym_start ||
                            (uint64_t)o.aux >= sym_end)
                            return fail("BL_SYM symbol outside owning TU");
                        break;
                    case A64_IR_BLR:
                    case A64_IR_BR:
                    case A64_IR_ADR_LBL:
                        if (a64v_is_sp(o.r1))
                            return fail("SP used as BLR register");
                        break;
                    case A64_IR_MOV_RR64:
                    case A64_IR_MOV_RR32:
                        break; // SP allowed on both sides
                    case A64_IR_MOV_IMM64:
                    case A64_IR_MOV_IMM32:
                        if (a64v_is_sp(o.r1))
                            return fail("SP used as MOV_IMM destination");
                        break;
                    case A64_IR_ADDR_SYM: {
                        if (a64v_is_sp(o.r1))
                            return fail("SP used as ADDR_SYM destination");
                        if ((uint64_t)o.aux < (uint64_t)tu.sym_start ||
                            (uint64_t)o.aux >= sym_end)
                            return fail("ADDR_SYM symbol outside owning TU");
                        int64_t add = (int64_t)o.imm;
                        if (add < -(1LL << 23) || add > ((1LL << 23) - 1LL))
                            return fail("ADDR_SYM addend outside signed 24-bit range");
                        break;
                    }
                    case A64_IR_ADDR_GOT:
                        if (a64v_is_sp(o.r1))
                            return fail("SP used as ADDR_GOT destination");
                        if ((uint64_t)o.aux < (uint64_t)tu.sym_start ||
                            (uint64_t)o.aux >= sym_end)
                            return fail("ADDR_GOT symbol outside owning TU");
                        break;
                    case A64_IR_LEA_FP: {
                        if (o.r1 == A64_XZR)
                            return fail("XZR used as LEA_FP destination");
                        long v = (long)o.imm;
                        if (v < -4095L || v > 4095L) {
                            if (a64v_is_x16(o.r1))
                                return fail("X16 clobbered in large-offset LEA_FP");
                        }
                        break;
                    }
                    case A64_IR_LDR64:
                    case A64_IR_STR64:
                    case A64_IR_LDR32:
                    case A64_IR_STR32:
                    case A64_IR_LDRSW:
                    case A64_IR_LDRH:
                    case A64_IR_LDRSH:
                    case A64_IR_LDRB:
                    case A64_IR_LDRSB:
                    case A64_IR_STRH:
                    case A64_IR_STRB:
                    case A64_IR_FLDR32:
                    case A64_IR_FLDR64:
                    case A64_IR_FSTR32:
                    case A64_IR_FSTR64: {
                        bool is_fp = (o.op == A64_IR_FLDR32 || o.op == A64_IR_FLDR64 ||
                                      o.op == A64_IR_FSTR32 || o.op == A64_IR_FSTR64);
                        uint32_t scale = 1u;
                        switch ((A64IrOpcode)o.op) {
                            case A64_IR_LDR64: case A64_IR_STR64:
                            case A64_IR_FLDR64: case A64_IR_FSTR64: scale = 8u; break;
                            case A64_IR_LDR32: case A64_IR_STR32: case A64_IR_LDRSW:
                            case A64_IR_FLDR32: case A64_IR_FSTR32: scale = 4u; break;
                            case A64_IR_LDRH: case A64_IR_LDRSH: case A64_IR_STRH: scale = 2u; break;
                            default: scale = 1u; break;
                        }
                        if (a64v_is_sp(o.r1))
                            return fail("SP used as load/store data register");
                        if (o.r2 == A64_XZR)
                            return fail("XZR used as load/store base register");
                        long off = (long)o.imm;
                        bool small = a64v_off_scaled_ok(off, scale) ||
                                     a64v_off_unscaled_ok(off);
                        if (!small) {
                            if (o.r2 == A64_SCRATCH0)
                                return fail("X16 clobbered as large-offset memory base");
                            if (!is_fp && o.r1 == A64_SCRATCH0)
                                return fail("X16 clobbered as large-offset memory data");
                        }
                        break;
                    }
                    case A64_IR_ADD64:
                    case A64_IR_ADD32:
                    case A64_IR_SUB64:
                    case A64_IR_SUB32:
                        if (a64v_is_sp(o.r3))
                            return fail("SP used as ADD/SUB Rm");
                        break;
                    case A64_IR_ADD_IMM64:
                    case A64_IR_SUB_IMM64: {
                        if (o.r1 == A64_XZR || o.r2 == A64_XZR)
                            return fail("XZR used as ADD_IMM/SUB_IMM Rd/Rn");
                        long v = (long)o.imm;
                        if (v < -4095L || v > 4095L) {
                            if (o.r1 == A64_SCRATCH0 || o.r2 == A64_SCRATCH0)
                                return fail("X16 clobbered in large-immediate ADD/SUB");
                        }
                        break;
                    }
                    case A64_IR_ADD_IMM32:
                    case A64_IR_SUB_IMM32: {
                        if (o.r1 == A64_XZR || o.r2 == A64_XZR)
                            return fail("XZR used as ADD_IMM/SUB_IMM Rd/Rn");
                        long v = (long)(int)(uint32_t)o.imm;
                        if (v < -4095L || v > 4095L) {
                            if (o.r1 == A64_SCRATCH0 || o.r2 == A64_SCRATCH0)
                                return fail("X16 clobbered in large-immediate ADD/SUB");
                        }
                        break;
                    }
                    case A64_IR_MUL64:
                    case A64_IR_MUL32:
                    case A64_IR_SDIV64:
                    case A64_IR_SDIV32:
                    case A64_IR_UDIV64:
                    case A64_IR_UDIV32:
                    case A64_IR_AND64:
                    case A64_IR_AND32:
                    case A64_IR_ORR64:
                    case A64_IR_ORR32:
                    case A64_IR_EOR64:
                    case A64_IR_EOR32:
                    case A64_IR_LSL64:
                    case A64_IR_LSL32:
                    case A64_IR_LSR64:
                    case A64_IR_LSR32:
                    case A64_IR_ASR64:
                    case A64_IR_ASR32:
                    case A64_IR_LSL_IMM64:
                    case A64_IR_LSL_IMM32:
                    case A64_IR_LSR_IMM64:
                    case A64_IR_LSR_IMM32:
                    case A64_IR_ASR_IMM64:
                    case A64_IR_ASR_IMM32:
                        if (a64v_is_sp(o.r1) || a64v_is_sp(o.r2) || a64v_is_sp(o.r3))
                            return fail("SP used in integer ALU/shift instruction");
                        break;
                    case A64_IR_SREM64:
                    case A64_IR_SREM32:
                    case A64_IR_UREM64:
                    case A64_IR_UREM32:
                        if (a64v_is_sp(o.r1) || a64v_is_sp(o.r2) || a64v_is_sp(o.r3))
                            return fail("SP used in REM instruction");
                        if (o.r1 == A64_SCRATCH0 || o.r2 == A64_SCRATCH0 ||
                            o.r3 == A64_SCRATCH0)
                            return fail("X16 clobbered in REM instruction");
                        break;
                    case A64_IR_NEG64:
                    case A64_IR_NEG32:
                    case A64_IR_MVN64:
                    case A64_IR_MVN32:
                    case A64_IR_SXTB64:
                    case A64_IR_SXTH64:
                    case A64_IR_SXTW64:
                    case A64_IR_UXTB32:
                    case A64_IR_UXTH32:
                        if (a64v_is_sp(o.r1) || a64v_is_sp(o.r2))
                            return fail("SP used in unary integer instruction");
                        break;
                    case A64_IR_CMP64:
                    case A64_IR_CMP32:
                        if (a64v_is_sp(o.r3))
                            return fail("SP used as CMP Rm");
                        break;
                    case A64_IR_CMP_IMM64: {
                        if (o.r2 == A64_XZR)
                            return fail("XZR used as CMP_IMM source");
                        long v = (long)o.imm;
                        if (v < -4095L || v > 4095L) {
                            if (o.r2 == A64_SCRATCH0)
                                return fail("X16 clobbered in large-immediate CMP");
                        }
                        break;
                    }
                    case A64_IR_CMP_IMM32: {
                        if (o.r2 == A64_XZR)
                            return fail("XZR used as CMP_IMM source");
                        long v = (long)(int)(uint32_t)o.imm;
                        if (v < -4095L || v > 4095L) {
                            if (o.r2 == A64_SCRATCH0)
                                return fail("X16 clobbered in large-immediate CMP");
                        }
                        break;
                    }
                    case A64_IR_CSET:
                        if (a64v_is_sp(o.r1))
                            return fail("SP used as CSET destination");
                        if ((uint32_t)o.r2 > 15u)
                            return fail("CSET condition code out of range");
                        break;
                    case A64_IR_FMOV_G2F32:
                    case A64_IR_FMOV_F2G32:
                    case A64_IR_FMOV_G2F64:
                    case A64_IR_FMOV_F2G64:
                    case A64_IR_SCVTF32:
                    case A64_IR_SCVTF64:
                    case A64_IR_UCVTF32:
                    case A64_IR_UCVTF64:
                    case A64_IR_FCVTZS32:
                    case A64_IR_FCVTZS64:
                    case A64_IR_FCVTZU32:
                    case A64_IR_FCVTZU64:
                    case A64_IR_SCVTF_W2D:
                    case A64_IR_UCVTF_W2D:
                    case A64_IR_SCVTF_X2S:
                    case A64_IR_UCVTF_X2S:
                    case A64_IR_FCVTZS_D2W:
                    case A64_IR_FCVTZU_D2W:
                    case A64_IR_FCVTZS_S2X:
                    case A64_IR_FCVTZU_S2X:
                    case A64_IR_REV16_32:
                    case A64_IR_REV32:
                    case A64_IR_REV64:
                    case A64_IR_CLZ32:
                    case A64_IR_CLZ64:
                    case A64_IR_RBIT32:
                    case A64_IR_RBIT64:
                        if (a64v_is_sp(o.r1) || a64v_is_sp(o.r2))
                            return fail("SP used in FP conversion instruction");
                        break;
                    case A64_IR_FMOV_RR32:
                    case A64_IR_FMOV_RR64:
                    case A64_IR_FADD32:
                    case A64_IR_FADD64:
                    case A64_IR_FSUB32:
                    case A64_IR_FSUB64:
                    case A64_IR_FMUL32:
                    case A64_IR_FMUL64:
                    case A64_IR_FDIV32:
                    case A64_IR_FDIV64:
                    case A64_IR_FNEG32:
                    case A64_IR_FNEG64:
                    case A64_IR_FCMP32:
                    case A64_IR_FCMP64:
                    case A64_IR_FCVT_S2D:
                    case A64_IR_FCVT_D2S:
                        if (a64v_is_sp(o.r1) || a64v_is_sp(o.r2) || a64v_is_sp(o.r3))
                            return fail("SP used in FP instruction");
                        break;
                    default:
                        return fail("unknown ARM64 IR opcode");
                }
            }

            // Branch targets must reference defined labels within this function.
            for (uint64_t i = ir_start; i < ir_end; i++) {
                const Arm64IrOp& o = in.ops[(size_t)i];
                switch ((A64IrOpcode)o.op) {
                    case A64_IR_B:
                    case A64_IR_B_COND:
                    case A64_IR_ADR_LBL:
                    case A64_IR_CBZ64:
                    case A64_IR_CBNZ64:
                    case A64_IR_CBZ32:
                    case A64_IR_CBNZ32:
                        if (o.aux >= fn.num_labels || !defined[(size_t)o.aux])
                            return fail("branch target label is missing or out of range");
                        break;
                    default:
                        break;
                }
            }
        }
    }

    for (uint64_t i = 0; i < num_syms; i++) {
        if (!cov_sym[(size_t)i]) return fail("symbol not owned by any TU");
    }
    for (uint64_t i = 0; i < num_funcs; i++) {
        if (!cov_func[(size_t)i]) return fail("function not owned by any TU");
    }
    for (uint64_t i = 0; i < num_drel; i++) {
        if (!cov_drel[(size_t)i]) return fail("data reloc not owned by any TU");
    }
    return true;
}

static bool a64_run_impl(
    const GpuArm64Input& in,
    id<MTLBuffer> external_ops_buf,
    uint32_t external_ops_count,
    bool skip_ops_host_validation,
    MetalMachoOutput& out,
    double* out_lower_gpu_ms,
    double* out_macho_gpu_ms,
    double* out_wall_ms,
    std::string* out_error,
    bool emit_elf64)
{
    std::string verr;
    uint64_t v_num_ops = (external_ops_buf != nil)
                             ? (uint64_t)external_ops_count
                             : (uint64_t)in.ops.size();
    bool v_skip_ops = (external_ops_buf != nil) && skip_ops_host_validation;
    if (!a64v_validate_input(in, v_num_ops, v_skip_ops, verr)) {
        if (out_error) *out_error = verr;
        if (out_lower_gpu_ms) *out_lower_gpu_ms = 0.0;
        if (out_macho_gpu_ms) *out_macho_gpu_ms = 0.0;
        if (out_wall_ms) *out_wall_ms = 0.0;
        return false;
    }

    double lower_gpu = 0.0;
    double macho_gpu = 0.0;
    auto t_wall0 = std::chrono::high_resolution_clock::now();

    std::lock_guard<std::mutex> lk(metal_global_mutex());
    @autoreleasepool {
        GpuArm64CacheMetal& C = a64_cache();
        MetalPrimitives& mp = metal_prim();
        id<MTLDevice> dev = metal_device();

        auto fail = [&](const std::string& m) -> bool {
            if (out_error) *out_error = m;
            if (out_lower_gpu_ms) *out_lower_gpu_ms = lower_gpu;
            if (out_macho_gpu_ms) *out_macho_gpu_ms = macho_gpu;
            if (out_wall_ms) {
                auto t_wall1 = std::chrono::high_resolution_clock::now();
                *out_wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
            }
            return false;
        };

        uint32_t num_tus = (uint32_t)in.tus.size();
        uint32_t num_funcs = (uint32_t)in.funcs.size();
        uint32_t num_syms = (uint32_t)in.syms.size();

        // ---------------- Upload inputs (unified memory) ----------------
        if (external_ops_buf == nil) {
            a64_upload(C.ops, dev, in.ops.data(), in.ops.size() * sizeof(Arm64IrOp));
        }
        id<MTLBuffer> ops_buf = (external_ops_buf != nil) ? external_ops_buf : C.ops.buf;
        a64_upload(C.syms, dev, in.syms.data(), in.syms.size() * sizeof(ObjSymInput));
        a64_upload(C.names, dev, in.sym_names.data(), in.sym_names.size());
        a64_upload(C.funcs, dev, in.funcs.data(), in.funcs.size() * sizeof(ObjFuncInput));
        a64_upload(C.tus, dev, in.tus.data(), in.tus.size() * sizeof(ObjTuInput));
        a64_upload(C.const_blob, dev, in.const_blob.data(), in.const_blob.size());
        a64_upload(C.data_blob, dev, in.data_blob.data(), in.data_blob.size());
        a64_upload(C.drelocs, dev, in.data_relocs.data(), in.data_relocs.size() * sizeof(ObjDataRelocInput));
        C.err_flags.ensure(dev, 16u);

        out.num_tus = num_tus;
        out.num_funcs = num_funcs;
        out.num_syms = num_syms;
        out.override_objs.clear();

        // ---------------- Label base prefix (host, tiny) ----------------
        std::vector<uint32_t> label_base((size_t)num_funcs + 1u, 0u);
        for (uint32_t f = 0; f < num_funcs; f++) {
            label_base[f + 1u] = label_base[f] + in.funcs[f].num_labels;
        }
        uint32_t total_labels = label_base[num_funcs];
        a64_upload(C.label_base, dev, label_base.data(), label_base.size() * sizeof(uint32_t));
        a64_upload(C.word_counts, dev, nullptr, (size_t)(num_funcs + 1u) * sizeof(uint32_t));
        a64_upload(C.reloc_counts, dev, nullptr, (size_t)(num_funcs + 1u) * sizeof(uint32_t));
        C.word_counts.ptr<uint32_t>()[num_funcs] = 0u;
        C.reloc_counts.ptr<uint32_t>()[num_funcs] = 0u;

        out.label_offs.ensure(dev, (size_t)(total_labels ? total_labels : 1u) * sizeof(uint32_t));
        if (total_labels > 0u) memset(out.label_offs.raw(), 0, (size_t)total_labels * sizeof(uint32_t));
        out.word_offsets.ensure(dev, (size_t)(num_funcs + 1u) * sizeof(uint32_t));
        out.reloc_offsets.ensure(dev, (size_t)(num_funcs + 1u) * sizeof(uint32_t));

        // ---------------- Lowering Pass 1: count + label offsets + scans ----------------
        {
            id<MTLCommandBuffer> cb1 = [metal_queue() commandBuffer];
            if (num_funcs > 0u) {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setComputePipelineState:C.p_lower_count];
                [enc setBuffer:ops_buf offset:0 atIndex:0];
                [enc setBuffer:C.funcs.buf offset:0 atIndex:1];
                [enc setBuffer:C.label_base.buf offset:0 atIndex:2];
                [enc setBuffer:out.label_offs.buf offset:0 atIndex:3];
                [enc setBuffer:C.word_counts.buf offset:0 atIndex:4];
                [enc setBuffer:C.reloc_counts.buf offset:0 atIndex:5];
                [enc setBytes:&num_funcs length:sizeof(uint32_t) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(a64_ceil_div_u32(num_funcs, 64u), 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
            }
            mp.enc_exclusive_sum_u32(cb1, C.word_counts.buf, out.word_offsets.buf, num_funcs + 1u);
            mp.enc_exclusive_sum_u32(cb1, C.reloc_counts.buf, out.reloc_offsets.buf, num_funcs + 1u);
            lower_gpu += metal_commit_wait(cb1);
        }

        uint32_t total_words = out.word_offsets.ptr<uint32_t>()[num_funcs];
        uint32_t total_relocs = out.reloc_offsets.ptr<uint32_t>()[num_funcs];
        {
            const uint32_t* wc = C.word_counts.ptr<uint32_t>();
            const uint32_t* rc = C.reloc_counts.ptr<uint32_t>();
            uint64_t sum_w = 0u, sum_r = 0u;
            for (uint32_t f = 0u; f < num_funcs; f++) {
                sum_w += (uint64_t)wc[f];
                sum_r += (uint64_t)rc[f];
            }
            if (sum_w != (uint64_t)total_words || sum_r != (uint64_t)total_relocs ||
                sum_w > 0xFFFFFFFFULL || sum_r > 0xFFFFFFFFULL) {
                return fail("ARM64 lowering word/reloc count overflow");
            }
        }
        out.total_code_words = total_words;
        out.total_code_relocs = total_relocs;
        out.total_label_count = total_labels;

        out.code.ensure(dev, (size_t)(total_words ? total_words : 1u) * sizeof(uint32_t));
        out.code_relocs.ensure(dev, (size_t)(total_relocs ? total_relocs : 1u) * sizeof(ObjCodeReloc));

        // ---------------- Lowering Pass 2: emit words + relocations ----------------
        if (num_funcs > 0u) {
            memset(C.err_flags.raw(), 0, 16u);
            id<MTLCommandBuffer> cb2 = [metal_queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            [enc setComputePipelineState:C.p_lower_emit];
            [enc setBuffer:ops_buf offset:0 atIndex:0];
            [enc setBuffer:C.funcs.buf offset:0 atIndex:1];
            [enc setBuffer:C.label_base.buf offset:0 atIndex:2];
            [enc setBuffer:out.label_offs.buf offset:0 atIndex:3];
            [enc setBuffer:out.word_offsets.buf offset:0 atIndex:4];
            [enc setBuffer:out.reloc_offsets.buf offset:0 atIndex:5];
            [enc setBuffer:out.code.buf offset:0 atIndex:6];
            [enc setBuffer:out.code_relocs.buf offset:0 atIndex:7];
            [enc setBytes:&num_funcs length:sizeof(uint32_t) atIndex:8];
            [enc setBuffer:C.err_flags.buf offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(a64_ceil_div_u32(num_funcs, 64u), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            lower_gpu += metal_commit_wait(cb2);
            if (C.err_flags.ptr<uint32_t>()[0] != 0u) {
                return fail("ARM64 lowering GPU error (branch displacement out of range or layout mismatch)");
            }
        }

        // ---------------- Object Layout Pass (Mach-O or ELF64) + size scan ----------------
        if (emit_elf64) C.ensure_elf64();
        out.tu_layouts.ensure(dev, (size_t)(num_tus ? num_tus : 1u) * sizeof(MachoTuLayout));
        out.obj_sizes.ensure(dev, (size_t)(num_tus + 1u) * sizeof(uint32_t));
        out.obj_offsets.ensure(dev, (size_t)(num_tus + 1u) * sizeof(uint32_t));
        out.obj_sizes.ptr<uint32_t>()[num_tus] = 0u;
        C.func_tu_text_off.ensure(dev, (size_t)(num_funcs ? num_funcs : 1u) * sizeof(uint32_t));
        C.sym_remap.ensure(dev, (size_t)(num_syms ? num_syms : 1u) * sizeof(uint32_t));

        {
            memset(C.err_flags.raw(), 0, 16u);
            id<MTLCommandBuffer> cb3 = [metal_queue() commandBuffer];
            if (num_tus > 0u) {
                id<MTLComputeCommandEncoder> enc = [cb3 computeCommandEncoder];
                [enc setComputePipelineState:(emit_elf64 ? C.p_elf64_layout : C.p_macho_layout)];
                [enc setBuffer:C.tus.buf offset:0 atIndex:0];
                [enc setBuffer:C.syms.buf offset:0 atIndex:1];
                [enc setBuffer:out.word_offsets.buf offset:0 atIndex:2];
                [enc setBuffer:out.reloc_offsets.buf offset:0 atIndex:3];
                [enc setBuffer:C.func_tu_text_off.buf offset:0 atIndex:4];
                [enc setBuffer:C.sym_remap.buf offset:0 atIndex:5];
                [enc setBuffer:out.tu_layouts.buf offset:0 atIndex:6];
                [enc setBuffer:out.obj_sizes.buf offset:0 atIndex:7];
                [enc setBytes:&num_tus length:sizeof(uint32_t) atIndex:8];
                [enc setBuffer:C.err_flags.buf offset:0 atIndex:9];
                if (emit_elf64) {
                    [enc setBuffer:out.code_relocs.buf offset:0 atIndex:10];
                }
                [enc dispatchThreadgroups:MTLSizeMake(a64_ceil_div_u32(num_tus, 64u), 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
            }
            mp.enc_exclusive_sum_u32(cb3, out.obj_sizes.buf, out.obj_offsets.buf, num_tus + 1u);
            macho_gpu += metal_commit_wait(cb3);
            if (C.err_flags.ptr<uint32_t>()[0] != 0u) {
                return fail(emit_elf64
                    ? "ELF64 layout GPU error (32-bit field overflow or TEXT symbol in empty .text)"
                    : "Mach-O layout GPU error (32-bit field overflow or TEXT symbol in empty __text)");
            }
        }

        uint32_t total_obj_bytes = out.obj_offsets.ptr<uint32_t>()[num_tus];
        {
            const uint32_t* osz = out.obj_sizes.ptr<uint32_t>();
            uint64_t sum_obj = 0u;
            for (uint32_t t = 0u; t < num_tus; t++) sum_obj += (uint64_t)osz[t];
            if (sum_obj != (uint64_t)total_obj_bytes || sum_obj > 0xFFFFFFFFULL) {
                return fail("Object total bytes overflow");
            }
        }
        out.total_obj_bytes = total_obj_bytes;
        out.obj_buf.ensure(dev, (size_t)(total_obj_bytes ? total_obj_bytes : 1u));

        // ---------------- Object Emit Pass (Mach-O or ELF64) ----------------
        if (num_tus > 0u) {
            id<MTLCommandBuffer> cb4 = [metal_queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
            [enc setComputePipelineState:(emit_elf64 ? C.p_elf64_emit : C.p_macho_emit)];
            [enc setBuffer:C.tus.buf offset:0 atIndex:0];
            [enc setBuffer:C.syms.buf offset:0 atIndex:1];
            [enc setBuffer:C.names.buf offset:0 atIndex:2];
            [enc setBuffer:C.funcs.buf offset:0 atIndex:3];
            [enc setBuffer:C.const_blob.buf offset:0 atIndex:4];
            [enc setBuffer:C.data_blob.buf offset:0 atIndex:5];
            [enc setBuffer:C.drelocs.buf offset:0 atIndex:6];
            [enc setBuffer:out.code.buf offset:0 atIndex:7];
            [enc setBuffer:out.code_relocs.buf offset:0 atIndex:8];
            [enc setBuffer:out.word_offsets.buf offset:0 atIndex:9];
            [enc setBuffer:out.reloc_offsets.buf offset:0 atIndex:10];
            [enc setBuffer:C.func_tu_text_off.buf offset:0 atIndex:11];
            [enc setBuffer:C.sym_remap.buf offset:0 atIndex:12];
            [enc setBuffer:out.tu_layouts.buf offset:0 atIndex:13];
            [enc setBuffer:out.obj_offsets.buf offset:0 atIndex:14];
            [enc setBuffer:out.obj_buf.buf offset:0 atIndex:15];
            [enc setBytes:&num_tus length:sizeof(uint32_t) atIndex:16];
            [enc dispatchThreadgroups:MTLSizeMake(a64_ceil_div_u32(num_tus, 64u), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            macho_gpu += metal_commit_wait(cb4);
        }
    }

    if (out_lower_gpu_ms) *out_lower_gpu_ms = lower_gpu;
    if (out_macho_gpu_ms) *out_macho_gpu_ms = macho_gpu;
    if (out_wall_ms) {
        auto t_wall1 = std::chrono::high_resolution_clock::now();
        *out_wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
    }
    return true;
}

bool run_gpu_arm64_macho_metal(
    const GpuArm64Input& in,
    MetalMachoOutput& out,
    double* out_lower_gpu_ms,
    double* out_macho_gpu_ms,
    double* out_wall_ms,
    std::string* out_error,
    bool emit_elf64)
{
    return a64_run_impl(in, nil, 0u, false, out,
                        out_lower_gpu_ms, out_macho_gpu_ms, out_wall_ms, out_error, emit_elf64);
}

bool run_gpu_arm64_macho_metal_direct(
    const GpuArm64Input& in,
    id<MTLBuffer> external_ops_buf,
    uint32_t external_ops_count,
    bool skip_ops_host_validation,
    MetalMachoOutput& out,
    double* out_lower_gpu_ms,
    double* out_macho_gpu_ms,
    double* out_wall_ms,
    std::string* out_error,
    bool emit_elf64)
{
    if (external_ops_buf == nil) {
        return a64_run_impl(in, nil, 0u, false, out,
                            out_lower_gpu_ms, out_macho_gpu_ms, out_wall_ms, out_error, emit_elf64);
    }
    return a64_run_impl(in, external_ops_buf, external_ops_count,
                        skip_ops_host_validation, out,
                        out_lower_gpu_ms, out_macho_gpu_ms, out_wall_ms, out_error, emit_elf64);
}

bool write_macho_file(const MetalMachoOutput& out, uint32_t tu_idx, const std::string& path) {
    if (tu_idx >= out.num_tus) return false;
    uint32_t size = out.obj_size(tu_idx);
    const uint8_t* p = out.obj_ptr(tu_idx);
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    size_t wr = (size > 0u) ? fwrite(p, 1, size, f) : 0u;
    int rc = fclose(f);
    return (wr == (size_t)size) && (rc == 0);
}
