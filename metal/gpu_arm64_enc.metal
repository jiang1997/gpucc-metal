#include <metal_stdlib>
#include "arm64_common.metal"

using namespace metal;

// ============================================================
// AArch64 machine-code encoders (pure integer bit-level)
// ============================================================

inline uint a64_enc_movz(uint rd, uint imm16, uint hw, bool sf) {
    return (sf ? 0xD2800000u : 0x52800000u) | ((hw & 3u) << 21) |
           ((imm16 & 0xFFFFu) << 5) | (rd & 31u);
}
inline uint a64_enc_movn(uint rd, uint imm16, uint hw, bool sf) {
    return (sf ? 0x92800000u : 0x12800000u) | ((hw & 3u) << 21) |
           ((imm16 & 0xFFFFu) << 5) | (rd & 31u);
}
inline uint a64_enc_movk(uint rd, uint imm16, uint hw, bool sf) {
    return (sf ? 0xF2800000u : 0x72800000u) | ((hw & 3u) << 21) |
           ((imm16 & 0xFFFFu) << 5) | (rd & 31u);
}

// IR uses A64_XZR = 31 and A64_SP = 32; hardware register field 31 means
// either XZR or SP depending on the instruction form.
inline bool a64_is_sp(uchar r) { return (uint)r == (uint)A64_SP; }
inline uint a64_hw_reg(uchar r) { return a64_is_sp(r) ? 31u : ((uint)r & 31u); }

inline uint a64_mov_imm64_words(ulong v) {
    if (((v >> 16) == 0UL) || (((~v) >> 16) == 0UL)) return 1u;
    uint n = 1u;
    for (uint hw = 1u; hw < 4u; hw++) {
        if (((v >> (16u * hw)) & 0xFFFFUL) != 0UL) n++;
    }
    return n;
}

inline uint emit_mov_imm64(device uint* code, uint idx, uint rd, ulong v) {
    if ((v >> 16) == 0UL) {
        code[idx++] = a64_enc_movz(rd, (uint)(v & 0xFFFFUL), 0u, true);
        return idx;
    }
    ulong inv = ~v;
    if ((inv >> 16) == 0UL) {
        code[idx++] = a64_enc_movn(rd, (uint)(inv & 0xFFFFUL), 0u, true);
        return idx;
    }
    code[idx++] = a64_enc_movz(rd, (uint)(v & 0xFFFFUL), 0u, true);
    for (uint hw = 1u; hw < 4u; hw++) {
        uint chunk = (uint)((v >> (16u * hw)) & 0xFFFFUL);
        if (chunk != 0u) code[idx++] = a64_enc_movk(rd, chunk, hw, true);
    }
    return idx;
}

inline uint a64_mov_imm32_words(uint v) {
    return ((v >> 16) != 0u) ? 2u : 1u;
}

inline uint emit_mov_imm32(device uint* code, uint idx, uint rd, uint v) {
    code[idx++] = a64_enc_movz(rd, v & 0xFFFFu, 0u, false);
    if ((v >> 16) != 0u) code[idx++] = a64_enc_movk(rd, (v >> 16) & 0xFFFFu, 1u, false);
    return idx;
}

// Add scratch register to base: Xscratch = Xbase + Xscratch.
inline uint emit_add_scratch_base(device uint* code, uint idx, uint scratch, uchar base_raw) {
    uint s = scratch & 31u;
    if (a64_is_sp(base_raw)) {
        // ADD Xs, SP, Xs, UXTX (extended register form allows SP as Rn)
        code[idx] = 0x8B200000u | (s << 16) | (3u << 13) |
                    (31u << 5) | s;
    } else {
        code[idx] = 0x8B000000u | (s << 16) |
                    (a64_hw_reg(base_raw) << 5) | s;
    }
    return idx + 1u;
}

inline bool a64_off_scaled_ok(long off, uint scale) {
    if (off < 0L) return false;
    if (scale > 1u && ((off & (long)(scale - 1u)) != 0L)) return false;
    return (off / (long)scale) <= 4095L;
}
inline bool a64_off_unscaled_ok(long off) {
    return off >= -256L && off <= 255L;
}

inline uint a64_mem_words(long off, uint scale) {
    if (a64_off_scaled_ok(off, scale)) return 1u;
    if (a64_off_unscaled_ok(off)) return 1u;
    return a64_mov_imm64_words((ulong)off) + 2u;
}

// Emit LDR/STR (GPR or FP) with arbitrary signed byte offset.
inline uint emit_mem_off(device uint* code, uint idx,
                        uint scaled_base, uint unscaled_base,
                        uint rt, uchar rn_raw, long off, uint scale, uint scratch)
{
    rt &= 31u;
    uint rn = a64_hw_reg(rn_raw);
    if (a64_off_scaled_ok(off, scale)) {
        code[idx] = scaled_base | (((uint)(off / (long)scale)) << 10) |
                    (rn << 5) | rt;
        return idx + 1u;
    }
    if (a64_off_unscaled_ok(off)) {
        code[idx] = unscaled_base | (((uint)off & 0x1FFu) << 12) |
                    (rn << 5) | rt;
        return idx + 1u;
    }
    idx = emit_mov_imm64(code, idx, scratch, (ulong)off);
    idx = emit_add_scratch_base(code, idx, scratch, rn_raw);
    code[idx++] = scaled_base | ((scratch & 31u) << 5) | rt;
    return idx;
}

inline uint a64_addsub_imm64_words(long v) {
    if (v >= 0L && v <= 4095L) return 1u;
    if (v >= -4095L && v < 0L) return 1u;
    return a64_mov_imm64_words((ulong)v) + 1u;
}
inline uint a64_addsub_imm32_words(long v) {
    if (v >= 0L && v <= 4095L) return 1u;
    if (v >= -4095L && v < 0L) return 1u;
    return a64_mov_imm32_words((uint)(int)v) + 1u;
}
inline uint a64_cmp_imm64_words(long v) {
    if (v >= 0L && v <= 4095L) return 1u;
    if (v >= -4095L && v < 0L) return 1u;
    return a64_mov_imm64_words((ulong)v) + 1u;
}
inline uint a64_cmp_imm32_words(long v) {
    if (v >= 0L && v <= 4095L) return 1u;
    if (v >= -4095L && v < 0L) return 1u;
    return a64_mov_imm32_words((uint)(int)v) + 1u;
}

// ADD/SUB immediate, 64-bit. is_sub selects SUB for positive imm.
// rd_raw/rn_raw use the IR encoding (A64_SP = 32; 31 = XZR is rejected on host).
inline uint emit_addsub_imm64(device uint* code, uint idx, uchar rd_raw, uchar rn_raw, long v, bool is_sub) {
    bool sp = a64_is_sp(rd_raw) || a64_is_sp(rn_raw);
    uint rd = a64_hw_reg(rd_raw);
    uint rn = a64_hw_reg(rn_raw);
    if (v >= 0L && v <= 4095L) {
        uint base = is_sub ? 0xD1000000u : 0x91000000u;
        code[idx] = base | ((uint)v << 10) | (rn << 5) | rd;
        return idx + 1u;
    }
    if (v >= -4095L && v < 0L) {
        uint base = is_sub ? 0x91000000u : 0xD1000000u;
        code[idx] = base | ((uint)(-v) << 10) | (rn << 5) | rd;
        return idx + 1u;
    }
    // Large immediate: load into X16 then register add/sub.
    idx = emit_mov_imm64(code, idx, 16u, (ulong)v);
    if (sp) {
        // Extended-register ADD/SUB Xd, Xn, X16, UXTX; allows SP as Rd/Rn.
        uint base = is_sub ? 0xCB200000u : 0x8B200000u;
        code[idx] = base | (16u << 16) | (3u << 13) | (rn << 5) | rd;
    } else {
        uint base = is_sub ? 0xCB000000u : 0x8B000000u;
        code[idx] = base | (16u << 16) | (rn << 5) | rd;
    }
    return idx + 1u;
}

inline uint emit_addsub_imm32(device uint* code, uint idx, uchar rd_raw, uchar rn_raw, long v, bool is_sub) {
    bool sp = a64_is_sp(rd_raw) || a64_is_sp(rn_raw);
    uint rd = a64_hw_reg(rd_raw);
    uint rn = a64_hw_reg(rn_raw);
    if (v >= 0L && v <= 4095L) {
        uint base = is_sub ? 0x51000000u : 0x11000000u;
        code[idx] = base | ((uint)v << 10) | (rn << 5) | rd;
        return idx + 1u;
    }
    if (v >= -4095L && v < 0L) {
        uint base = is_sub ? 0x11000000u : 0x51000000u;
        code[idx] = base | ((uint)(-v) << 10) | (rn << 5) | rd;
        return idx + 1u;
    }
    idx = emit_mov_imm32(code, idx, 16u, (uint)(int)v);
    if (sp) {
        // Extended-register ADD/SUB Wd, Wn, W16, UXTW; allows WSP as Rd/Rn.
        uint base = is_sub ? 0x4B200000u : 0x0B200000u;
        code[idx] = base | (16u << 16) | (2u << 13) | (rn << 5) | rd;
    } else {
        uint base = is_sub ? 0x4B000000u : 0x0B000000u;
        code[idx] = base | (16u << 16) | (rn << 5) | rd;
    }
    return idx + 1u;
}

inline uint emit_cmp_imm64(device uint* code, uint idx, uchar rn_raw, long v) {
    uint rn = a64_hw_reg(rn_raw);
    if (v >= 0L && v <= 4095L) {
        code[idx] = 0xF1000000u | ((uint)v << 10) | (rn << 5) | 31u;
        return idx + 1u;
    }
    if (v >= -4095L && v < 0L) {
        // CMN Xn, #-v  (ADDS XZR, Xn, #-v)
        code[idx] = 0xB1000000u | ((uint)(-v) << 10) | (rn << 5) | 31u;
        return idx + 1u;
    }
    idx = emit_mov_imm64(code, idx, 16u, (ulong)v);
    if (a64_is_sp(rn_raw)) {
        // Extended-register SUBS XZR, SP, X16, UXTX (Rd=31 stays ZR).
        code[idx] = 0xEB200000u | (16u << 16) | (3u << 13) | (31u << 5) | 31u;
    } else {
        code[idx] = 0xEB000000u | (16u << 16) | (rn << 5) | 31u;
    }
    return idx + 1u;
}

inline uint emit_cmp_imm32(device uint* code, uint idx, uchar rn_raw, long v) {
    uint rn = a64_hw_reg(rn_raw);
    if (v >= 0L && v <= 4095L) {
        code[idx] = 0x71000000u | ((uint)v << 10) | (rn << 5) | 31u;
        return idx + 1u;
    }
    if (v >= -4095L && v < 0L) {
        code[idx] = 0x31000000u | ((uint)(-v) << 10) | (rn << 5) | 31u;
        return idx + 1u;
    }
    idx = emit_mov_imm32(code, idx, 16u, (uint)(int)v);
    if (a64_is_sp(rn_raw)) {
        // Extended-register SUBS WZR, WSP, W16, UXTW (Rd=31 stays ZR).
        code[idx] = 0x6B200000u | (16u << 16) | (2u << 13) | (31u << 5) | 31u;
    } else {
        code[idx] = 0x6B000000u | (16u << 16) | (rn << 5) | 31u;
    }
    return idx + 1u;
}

inline uint a64_popcount10(uint mask) {
    uint c = 0u;
    for (uint i = 0u; i < 10u; i++) {
        if (((mask >> i) & 1u) != 0u) c++;
    }
    return c;
}

// Saved callee registers live right below x29: slot 0 (x19) at [x29,#-8],
// slot 1 at [x29,#-16], ... Locals / outgoing arg area live below them.
inline long a64_save_slot_off(uint slot) {
    return -8L * (long)(slot + 1u);
}

inline long a64_frame_total(long frame_size, uint mask) {
    uint nsaved = a64_popcount10(mask);
    if (frame_size < 0L) frame_size = 0L;
    return (frame_size + 8L * (long)nsaved + 15L) & ~15L;
}

inline uint a64_prologue_words(long frame_size, uint mask) {
    long total = a64_frame_total(frame_size, mask);
    uint n = 2u; // stp x29,x30,[sp,#-16]! ; mov x29,sp
    if (total <= 4095L) n += 1u;
    else n += a64_mov_imm64_words((ulong)total) + 1u;
    uint slot = 0u;
    for (uint i = 0u; i < 10u; i++) {
        if (((mask >> i) & 1u) != 0u) {
            n += a64_mem_words(a64_save_slot_off(slot), 8u);
            slot++;
        }
    }
    return n;
}

inline uint a64_epilogue_words(uint mask) {
    uint n = 3u; // add sp,x29,#0 ; ldp x29,x30,[sp],#16 ; ret
    uint slot = 0u;
    for (uint i = 0u; i < 10u; i++) {
        if (((mask >> i) & 1u) != 0u) {
            n += a64_mem_words(a64_save_slot_off(slot), 8u);
            slot++;
        }
    }
    return n;
}

inline uint emit_prologue(device uint* code, uint idx, long frame_size, uint mask) {
    // stp x29, x30, [sp, #-16]!
    code[idx++] = 0xA9BF7BFDu;
    // mov x29, sp
    code[idx++] = 0x910003FDu;
    long total = a64_frame_total(frame_size, mask);
    if (total <= 4095L) {
        // sub sp, sp, #total
        code[idx++] = 0xD1000000u | ((uint)total << 10) | (31u << 5) | 31u;
    } else {
        idx = emit_mov_imm64(code, idx, 16u, (ulong)total);
        // sub sp, sp, x16
        code[idx++] = 0xCB3063FFu;
    }
    uint slot = 0u;
    for (uint i = 0u; i < 10u; i++) {
        if (((mask >> i) & 1u) != 0u) {
            long off = a64_save_slot_off(slot);
            idx = emit_mem_off(code, idx, 0xF9000000u, 0xF8000000u, 19u + i, 29u, off, 8u, 16u);
            slot++;
        }
    }
    return idx;
}

inline uint emit_epilogue(device uint* code, uint idx, uint mask) {
    uint slot = 0u;
    for (uint i = 0u; i < 10u; i++) {
        if (((mask >> i) & 1u) != 0u) {
            long off = a64_save_slot_off(slot);
            idx = emit_mem_off(code, idx, 0xF9400000u, 0xF8400000u, 19u + i, 29u, off, 8u, 16u);
            slot++;
        }
    }
    // add sp, x29, #0 (mov sp, x29)
    code[idx++] = 0x910003BFu;
    // ldp x29, x30, [sp], #16
    code[idx++] = 0xA8C17BFDu;
    // ret
    code[idx++] = 0xD65F03C0u;
    return idx;
}

inline uint a64_lea_fp_words(long off) {
    if (off >= 0L && off <= 4095L) return 1u;
    if (off >= -4095L && off < 0L) return 1u;
    return a64_mov_imm64_words((ulong)off) + 1u;
}

inline uint emit_lea_fp(device uint* code, uint idx, uchar rd_raw, long off) {
    uint rd = a64_hw_reg(rd_raw);
    if (off >= 0L && off <= 4095L) {
        code[idx++] = 0x91000000u | ((uint)off << 10) | (29u << 5) | rd;
        return idx;
    }
    if (off >= -4095L && off < 0L) {
        code[idx++] = 0xD1000000u | ((uint)(-off) << 10) | (29u << 5) | rd;
        return idx;
    }
    idx = emit_mov_imm64(code, idx, 16u, (ulong)off);
    if (a64_is_sp(rd_raw)) {
        // Extended-register ADD SP, X29, X16, UXTX.
        code[idx++] = 0x8B200000u | (16u << 16) | (3u << 13) | (29u << 5) | 31u;
    } else {
        code[idx++] = 0x8B000000u | (16u << 16) | (29u << 5) | rd;
    }
    return idx;
}

inline uint push_reloc(device ObjCodeReloc* relocs, uint r,
                       uint func_idx, uint code_byte_off,
                       uint sym_idx, uint reloc_type, int addend)
{
    ObjCodeReloc cr;
    cr.func_idx = func_idx;
    cr.code_byte_off = code_byte_off;
    cr.sym_idx = sym_idx;
    cr.reloc_type = reloc_type;
    cr.addend = addend;
    relocs[r++] = cr;
    return r;
}

inline ulong label_word_at(device const uint* label_offs, uint base, uint lid, uint num_labels) {
    if (lid >= num_labels) return 0UL;
    return (ulong)label_offs[base + lid];
}

inline void a64_set_err(device atomic_uint* err_flags, uint bit) {
    atomic_fetch_or_explicit(&err_flags[0], bit, memory_order_relaxed);
}

// ============================================================
// Pass 1: count words & relocations + record label word offsets
// ============================================================
kernel void k_arm64_lower_count(
    device const Arm64IrOp* ops [[buffer(0)]],
    device const ObjFuncInput* funcs [[buffer(1)]],
    device const uint* label_base [[buffer(2)]],
    device uint* label_offs [[buffer(3)]],
    device uint* word_counts [[buffer(4)]],
    device uint* reloc_counts [[buffer(5)]],
    constant uint& num_funcs [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= num_funcs) return;
    ObjFuncInput fn = funcs[gid];
    uint ir_start = fn.ir_start;
    uint ir_end = ir_start + fn.ir_count;
    uint lbl_base = label_base[gid];
    uint num_labels = fn.num_labels;

    uint wc = 0u;
    uint rc = 0u;
    long frame_size = 0L;
    uint callee_mask = 0u;

    for (uint i = ir_start; i < ir_end; i++) {
        Arm64IrOp o = ops[i];
        switch (o.op) {
            case A64_IR_NOP: wc += 1u; break;
            case A64_IR_PROLOGUE:
                frame_size = (long)o.imm;
                callee_mask = o.aux;
                wc += a64_prologue_words(frame_size, callee_mask);
                break;
            case A64_IR_EPILOGUE_RET:
                wc += a64_epilogue_words(callee_mask);
                break;
            case A64_IR_LABEL:
                if (o.aux < num_labels) label_offs[lbl_base + o.aux] = wc;
                break;
            case A64_IR_B: wc += 1u; break;
            case A64_IR_B_COND: wc += 1u; break;
            case A64_IR_CBZ64: wc += 1u; break;
            case A64_IR_CBNZ64: wc += 1u; break;
            case A64_IR_CBZ32: wc += 1u; break;
            case A64_IR_CBNZ32: wc += 1u; break;
            case A64_IR_BL_SYM: wc += 1u; rc += 1u; break;
            case A64_IR_BLR: wc += 1u; break;
            case A64_IR_ADR_LBL: wc += 1u; break;
            case A64_IR_BR: wc += 1u; break;
            case A64_IR_MOV_RR64: wc += 1u; break;
            case A64_IR_MOV_RR32: wc += 1u; break;
            case A64_IR_MOV_IMM64: wc += a64_mov_imm64_words(o.imm); break;
            case A64_IR_MOV_IMM32: wc += a64_mov_imm32_words((uint)o.imm); break;
            case A64_IR_ADDR_SYM:
                wc += 2u;
                rc += ((long)o.imm != 0L) ? 4u : 2u;
                break;
            case A64_IR_ADDR_GOT: wc += 2u; rc += 2u; break;
            case A64_IR_LEA_FP: wc += a64_lea_fp_words((long)o.imm); break;
            case A64_IR_LDR64:
            case A64_IR_STR64: wc += a64_mem_words((long)o.imm, 8u); break;
            case A64_IR_LDR32:
            case A64_IR_LDRSW:
            case A64_IR_STR32: wc += a64_mem_words((long)o.imm, 4u); break;
            case A64_IR_LDRH:
            case A64_IR_LDRSH:
            case A64_IR_STRH: wc += a64_mem_words((long)o.imm, 2u); break;
            case A64_IR_LDRB:
            case A64_IR_LDRSB:
            case A64_IR_STRB: wc += a64_mem_words((long)o.imm, 1u); break;
            case A64_IR_ADD64:
            case A64_IR_ADD32:
            case A64_IR_SUB64:
            case A64_IR_SUB32:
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
            case A64_IR_NEG64:
            case A64_IR_NEG32:
            case A64_IR_MVN64:
            case A64_IR_MVN32:
            case A64_IR_SXTB64:
            case A64_IR_SXTH64:
            case A64_IR_SXTW64:
            case A64_IR_UXTB32:
            case A64_IR_UXTH32:
            case A64_IR_CMP64:
            case A64_IR_CMP32:
            case A64_IR_CSET: wc += 1u; break;
            case A64_IR_SREM64:
            case A64_IR_SREM32:
            case A64_IR_UREM64:
            case A64_IR_UREM32: wc += 2u; break;
            case A64_IR_ADD_IMM64:
            case A64_IR_SUB_IMM64: wc += a64_addsub_imm64_words((long)o.imm); break;
            case A64_IR_ADD_IMM32:
            case A64_IR_SUB_IMM32: wc += a64_addsub_imm32_words((long)(int)(uint)o.imm); break;
            case A64_IR_CMP_IMM64: wc += a64_cmp_imm64_words((long)o.imm); break;
            case A64_IR_CMP_IMM32: wc += a64_cmp_imm32_words((long)(int)(uint)o.imm); break;
            case A64_IR_FLDR32:
            case A64_IR_FSTR32: wc += a64_mem_words((long)o.imm, 4u); break;
            case A64_IR_FLDR64:
            case A64_IR_FSTR64: wc += a64_mem_words((long)o.imm, 8u); break;
            case A64_IR_FMOV_G2F32:
            case A64_IR_FMOV_F2G32:
            case A64_IR_FMOV_G2F64:
            case A64_IR_FMOV_F2G64:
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
            case A64_IR_RBIT64: wc += 1u; break;
            default: break;
        }
    }
    word_counts[gid] = wc;
    reloc_counts[gid] = rc;
}

// ============================================================
// Pass 2: emit AArch64 words + ObjCodeReloc entries
// ============================================================
kernel void k_arm64_lower_emit(
    device const Arm64IrOp* ops [[buffer(0)]],
    device const ObjFuncInput* funcs [[buffer(1)]],
    device const uint* label_base [[buffer(2)]],
    device const uint* label_offs [[buffer(3)]],
    device const uint* word_offsets [[buffer(4)]],
    device const uint* reloc_offsets [[buffer(5)]],
    device uint* code [[buffer(6)]],
    device ObjCodeReloc* code_relocs [[buffer(7)]],
    constant uint& num_funcs [[buffer(8)]],
    device atomic_uint* err_flags [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= num_funcs) return;
    ObjFuncInput fn = funcs[gid];
    uint ir_start = fn.ir_start;
    uint ir_end = ir_start + fn.ir_count;
    uint lbl_base = label_base[gid];
    uint num_labels = fn.num_labels;
    uint start_word = word_offsets[gid];
    uint r = reloc_offsets[gid];

    uint w = start_word;
    long frame_size = 0L;
    uint callee_mask = 0u;

    for (uint i = ir_start; i < ir_end; i++) {
        Arm64IrOp o = ops[i];
        uint r1 = a64_hw_reg(o.r1);
        uint r2 = a64_hw_reg(o.r2);
        uint r3 = a64_hw_reg(o.r3);
        switch (o.op) {
            case A64_IR_NOP: code[w++] = 0xD503201Fu; break;
            case A64_IR_PROLOGUE:
                frame_size = (long)o.imm;
                callee_mask = o.aux;
                w = emit_prologue(code, w, frame_size, callee_mask);
                break;
            case A64_IR_EPILOGUE_RET:
                w = emit_epilogue(code, w, callee_mask);
                break;
            case A64_IR_LABEL: break;
            case A64_IR_B: {
                ulong lw = label_word_at(label_offs, lbl_base, o.aux, num_labels);
                long delta = (long)lw - (long)(w - start_word);
                if (delta < -33554432L || delta > 33554431L) a64_set_err(err_flags, 1u);
                code[w++] = 0x14000000u | ((uint)delta & 0x03FFFFFFu);
                break;
            }
            case A64_IR_ADR_LBL: {
                ulong lw = label_word_at(label_offs, lbl_base, o.aux, num_labels);
                long byte_delta = ((long)lw - (long)(w - start_word)) * 4L;
                if (byte_delta < -1048576L || byte_delta > 1048575L) a64_set_err(err_flags, 1u);
                uint imm = (uint)byte_delta & 0x1FFFFFu;
                uint immlo = imm & 3u;
                uint immhi = (imm >> 2) & 0x7FFFFu;
                code[w++] = 0x10000000u | (immlo << 29) | (immhi << 5) | r1;
                break;
            }
            case A64_IR_BR:
                code[w++] = 0xD61F0000u | (r1 << 5);
                break;
            case A64_IR_B_COND: {
                ulong lw = label_word_at(label_offs, lbl_base, o.aux, num_labels);
                long delta = (long)lw - (long)(w - start_word);
                if (delta < -262144L || delta > 262143L) a64_set_err(err_flags, 2u);
                code[w++] = 0x54000000u | (((uint)delta & 0x7FFFFu) << 5) | ((uint)o.r1 & 15u);
                break;
            }
            case A64_IR_CBZ64:
            case A64_IR_CBNZ64:
            case A64_IR_CBZ32:
            case A64_IR_CBNZ32: {
                ulong lw = label_word_at(label_offs, lbl_base, o.aux, num_labels);
                long delta = (long)lw - (long)(w - start_word);
                if (delta < -262144L || delta > 262143L) a64_set_err(err_flags, 2u);
                bool is64 = (o.op == A64_IR_CBZ64 || o.op == A64_IR_CBNZ64);
                bool is_nz = (o.op == A64_IR_CBNZ64 || o.op == A64_IR_CBNZ32);
                uint base;
                if (is64) base = is_nz ? 0xB5000000u : 0xB4000000u;
                else      base = is_nz ? 0x35000000u : 0x34000000u;
                code[w++] = base | (((uint)delta & 0x7FFFFu) << 5) | r1;
                break;
            }
            case A64_IR_BL_SYM:
                code[w] = 0x94000000u;
                r = push_reloc(code_relocs, r, gid, (w - start_word) * 4u, o.aux,
                               ARM64_RELOC_BRANCH26, 0);
                w++;
                break;
            case A64_IR_BLR:
                code[w++] = 0xD63F0000u | (r1 << 5);
                break;
            case A64_IR_MOV_RR64:
                if (a64_is_sp(o.r1) || a64_is_sp(o.r2)) {
                    // ADD Rd, Rn, #0 (allows SP as Rd/Rn)
                    code[w++] = 0x91000000u | (r2 << 5) | r1;
                } else {
                    code[w++] = 0xAA0003E0u | (r2 << 16) | r1;
                }
                break;
            case A64_IR_MOV_RR32:
                if (a64_is_sp(o.r1) || a64_is_sp(o.r2)) {
                    code[w++] = 0x11000000u | (r2 << 5) | r1;
                } else {
                    code[w++] = 0x2A0003E0u | (r2 << 16) | r1;
                }
                break;
            case A64_IR_MOV_IMM64:
                w = emit_mov_imm64(code, w, r1, o.imm);
                break;
            case A64_IR_MOV_IMM32:
                w = emit_mov_imm32(code, w, r1, (uint)o.imm);
                break;
            case A64_IR_ADDR_SYM: {
                bool has_addend = ((long)o.imm != 0L);
                int add = (int)(long)o.imm;
                uint w0 = w;
                code[w++] = 0x90000000u | r1; // adrp r1, 0
                uint off0 = (w0 - start_word) * 4u;
                if (has_addend) {
                    r = push_reloc(code_relocs, r, gid, off0, 0u, ARM64_RELOC_ADDEND, add);
                }
                r = push_reloc(code_relocs, r, gid, off0, o.aux, ARM64_RELOC_PAGE21, add);
                uint w1 = w;
                code[w++] = 0x91000000u | (r1 << 5) | r1; // add r1, r1, #0
                uint off1 = (w1 - start_word) * 4u;
                if (has_addend) {
                    r = push_reloc(code_relocs, r, gid, off1, 0u, ARM64_RELOC_ADDEND, add);
                }
                r = push_reloc(code_relocs, r, gid, off1, o.aux, ARM64_RELOC_PAGEOFF12, add);
                break;
            }
            case A64_IR_ADDR_GOT: {
                uint w0 = w;
                code[w++] = 0x90000000u | r1; // adrp r1, 0
                r = push_reloc(code_relocs, r, gid, (w0 - start_word) * 4u, o.aux,
                               ARM64_RELOC_GOT_LOAD_PAGE21, 0);
                uint w1 = w;
                code[w++] = 0xF9400000u | (r1 << 5) | r1; // ldr r1, [r1]
                r = push_reloc(code_relocs, r, gid, (w1 - start_word) * 4u, o.aux,
                               ARM64_RELOC_GOT_LOAD_PAGEOFF12, 0);
                break;
            }
            case A64_IR_LEA_FP:
                w = emit_lea_fp(code, w, o.r1, (long)o.imm);
                break;
            case A64_IR_LDR64:
                w = emit_mem_off(code, w, 0xF9400000u, 0xF8400000u, r1, o.r2, (long)o.imm, 8u, 16u);
                break;
            case A64_IR_LDR32:
                w = emit_mem_off(code, w, 0xB9400000u, 0xB8400000u, r1, o.r2, (long)o.imm, 4u, 16u);
                break;
            case A64_IR_LDRSW:
                w = emit_mem_off(code, w, 0xB9800000u, 0xB8800000u, r1, o.r2, (long)o.imm, 4u, 16u);
                break;
            case A64_IR_LDRH:
                w = emit_mem_off(code, w, 0x79400000u, 0x78400000u, r1, o.r2, (long)o.imm, 2u, 16u);
                break;
            case A64_IR_LDRSH:
                w = emit_mem_off(code, w, 0x79800000u, 0x78800000u, r1, o.r2, (long)o.imm, 2u, 16u);
                break;
            case A64_IR_LDRB:
                w = emit_mem_off(code, w, 0x39400000u, 0x38400000u, r1, o.r2, (long)o.imm, 1u, 16u);
                break;
            case A64_IR_LDRSB:
                w = emit_mem_off(code, w, 0x39800000u, 0x38800000u, r1, o.r2, (long)o.imm, 1u, 16u);
                break;
            case A64_IR_STR64:
                w = emit_mem_off(code, w, 0xF9000000u, 0xF8000000u, r1, o.r2, (long)o.imm, 8u, 16u);
                break;
            case A64_IR_STR32:
                w = emit_mem_off(code, w, 0xB9000000u, 0xB8000000u, r1, o.r2, (long)o.imm, 4u, 16u);
                break;
            case A64_IR_STRH:
                w = emit_mem_off(code, w, 0x79000000u, 0x78000000u, r1, o.r2, (long)o.imm, 2u, 16u);
                break;
            case A64_IR_STRB:
                w = emit_mem_off(code, w, 0x39000000u, 0x38000000u, r1, o.r2, (long)o.imm, 1u, 16u);
                break;
            case A64_IR_ADD64:
                if (a64_is_sp(o.r1) || a64_is_sp(o.r2)) {
                    code[w++] = 0x8B200000u | (r3 << 16) | (3u << 13) | (r2 << 5) | r1;
                } else {
                    code[w++] = 0x8B000000u | (r3 << 16) | (r2 << 5) | r1;
                }
                break;
            case A64_IR_ADD32:
                if (a64_is_sp(o.r1) || a64_is_sp(o.r2)) {
                    code[w++] = 0x0B200000u | (r3 << 16) | (2u << 13) | (r2 << 5) | r1;
                } else {
                    code[w++] = 0x0B000000u | (r3 << 16) | (r2 << 5) | r1;
                }
                break;
            case A64_IR_ADD_IMM64:
                w = emit_addsub_imm64(code, w, o.r1, o.r2, (long)o.imm, false);
                break;
            case A64_IR_ADD_IMM32:
                w = emit_addsub_imm32(code, w, o.r1, o.r2, (long)(int)(uint)o.imm, false);
                break;
            case A64_IR_SUB64:
                if (a64_is_sp(o.r1) || a64_is_sp(o.r2)) {
                    code[w++] = 0xCB200000u | (r3 << 16) | (3u << 13) | (r2 << 5) | r1;
                } else {
                    code[w++] = 0xCB000000u | (r3 << 16) | (r2 << 5) | r1;
                }
                break;
            case A64_IR_SUB32:
                if (a64_is_sp(o.r1) || a64_is_sp(o.r2)) {
                    code[w++] = 0x4B200000u | (r3 << 16) | (2u << 13) | (r2 << 5) | r1;
                } else {
                    code[w++] = 0x4B000000u | (r3 << 16) | (r2 << 5) | r1;
                }
                break;
            case A64_IR_SUB_IMM64:
                w = emit_addsub_imm64(code, w, o.r1, o.r2, (long)o.imm, true);
                break;
            case A64_IR_SUB_IMM32:
                w = emit_addsub_imm32(code, w, o.r1, o.r2, (long)(int)(uint)o.imm, true);
                break;
            case A64_IR_MUL64:
                code[w++] = 0x9B007C00u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_MUL32:
                code[w++] = 0x1B007C00u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_SDIV64:
                code[w++] = 0x9AC00C00u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_SDIV32:
                code[w++] = 0x1AC00C00u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_UDIV64:
                code[w++] = 0x9AC00800u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_UDIV32:
                code[w++] = 0x1AC00800u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_SREM64:
                code[w++] = 0x9AC00C00u | (r3 << 16) | (r2 << 5) | 16u;
                code[w++] = 0x9B008000u | (r3 << 16) | (r2 << 10) | (16u << 5) | r1;
                break;
            case A64_IR_SREM32:
                code[w++] = 0x1AC00C00u | (r3 << 16) | (r2 << 5) | 16u;
                code[w++] = 0x1B008000u | (r3 << 16) | (r2 << 10) | (16u << 5) | r1;
                break;
            case A64_IR_UREM64:
                code[w++] = 0x9AC00800u | (r3 << 16) | (r2 << 5) | 16u;
                code[w++] = 0x9B008000u | (r3 << 16) | (r2 << 10) | (16u << 5) | r1;
                break;
            case A64_IR_UREM32:
                code[w++] = 0x1AC00800u | (r3 << 16) | (r2 << 5) | 16u;
                code[w++] = 0x1B008000u | (r3 << 16) | (r2 << 10) | (16u << 5) | r1;
                break;
            case A64_IR_AND64:
                code[w++] = 0x8A000000u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_AND32:
                code[w++] = 0x0A000000u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_ORR64:
                code[w++] = 0xAA000000u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_ORR32:
                code[w++] = 0x2A000000u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_EOR64:
                code[w++] = 0xCA000000u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_EOR32:
                code[w++] = 0x4A000000u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_LSL64:
                code[w++] = 0x9AC02000u | (r3 << 16) | (r2 << 5) | r1; // LSLV
                break;
            case A64_IR_LSL32:
                code[w++] = 0x1AC02000u | (r3 << 16) | (r2 << 5) | r1; // LSLV
                break;
            case A64_IR_LSR64:
                code[w++] = 0x9AC02400u | (r3 << 16) | (r2 << 5) | r1; // LSRV
                break;
            case A64_IR_LSR32:
                code[w++] = 0x1AC02400u | (r3 << 16) | (r2 << 5) | r1; // LSRV
                break;
            case A64_IR_ASR64:
                code[w++] = 0x9AC02800u | (r3 << 16) | (r2 << 5) | r1; // ASRV
                break;
            case A64_IR_ASR32:
                code[w++] = 0x1AC02800u | (r3 << 16) | (r2 << 5) | r1; // ASRV
                break;
            case A64_IR_LSL_IMM64: {
                uint sh = (uint)o.imm & 63u;
                code[w++] = 0xD3400000u | (((64u - sh) & 63u) << 16) |
                            ((63u - sh) << 10) | (r2 << 5) | r1;
                break;
            }
            case A64_IR_LSL_IMM32: {
                uint sh = (uint)o.imm & 31u;
                code[w++] = 0x53000000u | (((32u - sh) & 31u) << 16) |
                            ((31u - sh) << 10) | (r2 << 5) | r1;
                break;
            }
            case A64_IR_LSR_IMM64: {
                uint sh = (uint)o.imm & 63u;
                code[w++] = 0xD3400000u | (sh << 16) | (63u << 10) | (r2 << 5) | r1;
                break;
            }
            case A64_IR_LSR_IMM32: {
                uint sh = (uint)o.imm & 31u;
                code[w++] = 0x53000000u | (sh << 16) | (31u << 10) | (r2 << 5) | r1;
                break;
            }
            case A64_IR_ASR_IMM64: {
                uint sh = (uint)o.imm & 63u;
                code[w++] = 0x93400000u | (sh << 16) | (63u << 10) | (r2 << 5) | r1;
                break;
            }
            case A64_IR_ASR_IMM32: {
                uint sh = (uint)o.imm & 31u;
                code[w++] = 0x13000000u | (sh << 16) | (31u << 10) | (r2 << 5) | r1;
                break;
            }
            case A64_IR_NEG64:
                code[w++] = 0xCB000000u | (r2 << 16) | (31u << 5) | r1;
                break;
            case A64_IR_NEG32:
                code[w++] = 0x4B000000u | (r2 << 16) | (31u << 5) | r1;
                break;
            case A64_IR_MVN64:
                code[w++] = 0xAA200000u | (r2 << 16) | (31u << 5) | r1;
                break;
            case A64_IR_MVN32:
                code[w++] = 0x2A200000u | (r2 << 16) | (31u << 5) | r1;
                break;
            case A64_IR_SXTB64:
                code[w++] = 0x93400000u | (7u << 10) | (r2 << 5) | r1;
                break;
            case A64_IR_SXTH64:
                code[w++] = 0x93400000u | (15u << 10) | (r2 << 5) | r1;
                break;
            case A64_IR_SXTW64:
                code[w++] = 0x93400000u | (31u << 10) | (r2 << 5) | r1;
                break;
            case A64_IR_UXTB32:
                code[w++] = 0x53000000u | (7u << 10) | (r2 << 5) | r1;
                break;
            case A64_IR_UXTH32:
                code[w++] = 0x53000000u | (15u << 10) | (r2 << 5) | r1;
                break;
            case A64_IR_CMP64:
                if (a64_is_sp(o.r2)) {
                    code[w++] = 0xEB200000u | (r3 << 16) | (3u << 13) | (31u << 5) | 31u;
                } else {
                    code[w++] = 0xEB000000u | (r3 << 16) | (r2 << 5) | 31u;
                }
                break;
            case A64_IR_CMP32:
                if (a64_is_sp(o.r2)) {
                    code[w++] = 0x6B200000u | (r3 << 16) | (2u << 13) | (31u << 5) | 31u;
                } else {
                    code[w++] = 0x6B000000u | (r3 << 16) | (r2 << 5) | 31u;
                }
                break;
            case A64_IR_CMP_IMM64:
                w = emit_cmp_imm64(code, w, o.r2, (long)o.imm);
                break;
            case A64_IR_CMP_IMM32:
                w = emit_cmp_imm32(code, w, o.r2, (long)(int)(uint)o.imm);
                break;
            case A64_IR_CSET:
                if (((uint)o.r2 & 15u) >= (uint)A64_CC_AL) {
                    // CSET AL (always true) must produce 1, not 0.
                    code[w++] = a64_enc_movz(r1, 1u, 0u, true);
                } else {
                    code[w++] = 0x9A9F07E0u | ((((uint)o.r2 ^ 1u) & 15u) << 12) | r1;
                }
                break;
            case A64_IR_FLDR32:
                w = emit_mem_off(code, w, 0xBD400000u, 0xBC400000u, r1, o.r2, (long)o.imm, 4u, 16u);
                break;
            case A64_IR_FLDR64:
                w = emit_mem_off(code, w, 0xFD400000u, 0xFC400000u, r1, o.r2, (long)o.imm, 8u, 16u);
                break;
            case A64_IR_FSTR32:
                w = emit_mem_off(code, w, 0xBD000000u, 0xBC000000u, r1, o.r2, (long)o.imm, 4u, 16u);
                break;
            case A64_IR_FSTR64:
                w = emit_mem_off(code, w, 0xFD000000u, 0xFC000000u, r1, o.r2, (long)o.imm, 8u, 16u);
                break;
            case A64_IR_FMOV_G2F32:
                code[w++] = 0x1E270000u | (r2 << 5) | r1;
                break;
            case A64_IR_FMOV_F2G32:
                code[w++] = 0x1E260000u | (r2 << 5) | r1;
                break;
            case A64_IR_FMOV_G2F64:
                code[w++] = 0x9E670000u | (r2 << 5) | r1;
                break;
            case A64_IR_FMOV_F2G64:
                code[w++] = 0x9E660000u | (r2 << 5) | r1;
                break;
            case A64_IR_FMOV_RR32:
                code[w++] = 0x1E204000u | (r2 << 5) | r1;
                break;
            case A64_IR_FMOV_RR64:
                code[w++] = 0x1E604000u | (r2 << 5) | r1;
                break;
            case A64_IR_FADD32:
                code[w++] = 0x1E202800u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_FADD64:
                code[w++] = 0x1E602800u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_FSUB32:
                code[w++] = 0x1E203800u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_FSUB64:
                code[w++] = 0x1E603800u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_FMUL32:
                code[w++] = 0x1E200800u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_FMUL64:
                code[w++] = 0x1E600800u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_FDIV32:
                code[w++] = 0x1E201800u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_FDIV64:
                code[w++] = 0x1E601800u | (r3 << 16) | (r2 << 5) | r1;
                break;
            case A64_IR_FNEG32:
                code[w++] = 0x1E214000u | (r2 << 5) | r1;
                break;
            case A64_IR_FNEG64:
                code[w++] = 0x1E614000u | (r2 << 5) | r1;
                break;
            case A64_IR_FCMP32:
                code[w++] = 0x1E202000u | (r3 << 16) | (r2 << 5);
                break;
            case A64_IR_FCMP64:
                code[w++] = 0x1E602000u | (r3 << 16) | (r2 << 5);
                break;
            case A64_IR_FCVT_S2D:
                code[w++] = 0x1E22C000u | (r2 << 5) | r1;
                break;
            case A64_IR_FCVT_D2S:
                code[w++] = 0x1E624000u | (r2 << 5) | r1;
                break;
            case A64_IR_SCVTF32:
                code[w++] = 0x1E220000u | (r2 << 5) | r1;
                break;
            case A64_IR_SCVTF64:
                code[w++] = 0x9E620000u | (r2 << 5) | r1;
                break;
            case A64_IR_UCVTF32:
                code[w++] = 0x1E230000u | (r2 << 5) | r1;
                break;
            case A64_IR_UCVTF64:
                code[w++] = 0x9E630000u | (r2 << 5) | r1;
                break;
            case A64_IR_FCVTZS32:
                code[w++] = 0x1E380000u | (r2 << 5) | r1;
                break;
            case A64_IR_FCVTZS64:
                code[w++] = 0x9E780000u | (r2 << 5) | r1;
                break;
            case A64_IR_FCVTZU32:
                code[w++] = 0x1E390000u | (r2 << 5) | r1;
                break;
            case A64_IR_FCVTZU64:
                code[w++] = 0x9E790000u | (r2 << 5) | r1;
                break;
            case A64_IR_SCVTF_W2D:
                code[w++] = 0x1E620000u | (r2 << 5) | r1;
                break;
            case A64_IR_UCVTF_W2D:
                code[w++] = 0x1E630000u | (r2 << 5) | r1;
                break;
            case A64_IR_SCVTF_X2S:
                code[w++] = 0x9E220000u | (r2 << 5) | r1;
                break;
            case A64_IR_UCVTF_X2S:
                code[w++] = 0x9E230000u | (r2 << 5) | r1;
                break;
            case A64_IR_FCVTZS_D2W:
                code[w++] = 0x1E780000u | (r2 << 5) | r1;
                break;
            case A64_IR_FCVTZU_D2W:
                code[w++] = 0x1E790000u | (r2 << 5) | r1;
                break;
            case A64_IR_FCVTZS_S2X:
                code[w++] = 0x9E380000u | (r2 << 5) | r1;
                break;
            case A64_IR_FCVTZU_S2X:
                code[w++] = 0x9E390000u | (r2 << 5) | r1;
                break;
            case A64_IR_REV16_32:
                code[w++] = 0x5AC00400u | (r2 << 5) | r1;
                break;
            case A64_IR_REV32:
                code[w++] = 0x5AC00800u | (r2 << 5) | r1;
                break;
            case A64_IR_REV64:
                code[w++] = 0xDAC00C00u | (r2 << 5) | r1;
                break;
            case A64_IR_CLZ32:
                code[w++] = 0x5AC01000u | (r2 << 5) | r1;
                break;
            case A64_IR_CLZ64:
                code[w++] = 0xDAC01000u | (r2 << 5) | r1;
                break;
            case A64_IR_RBIT32:
                code[w++] = 0x5AC00000u | (r2 << 5) | r1;
                break;
            case A64_IR_RBIT64:
                code[w++] = 0xDAC00000u | (r2 << 5) | r1;
                break;
            default: break;
        }
    }
    if ((w - start_word) != (word_offsets[gid + 1u] - start_word)) {
        a64_set_err(err_flags, 4u);
    }
    if (r != reloc_offsets[gid + 1u]) {
        a64_set_err(err_flags, 8u);
    }
}
