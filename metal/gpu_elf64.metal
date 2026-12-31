#include <metal_stdlib>
#include "arm64_common.metal"

using namespace metal;

// ============================================================
// Parallel GPU ELF64 (EM_AARCH64) relocatable (.o) emitter
// ============================================================

constant uint ELF_SHT_NULL     = 0u;
constant uint ELF_SHT_PROGBITS = 1u;
constant uint ELF_SHT_SYMTAB   = 2u;
constant uint ELF_SHT_STRTAB   = 3u;
constant uint ELF_SHT_RELA     = 4u;
constant uint ELF_SHT_NOBITS   = 8u;

constant ulong ELF_SHF_WRITE     = 0x1UL;
constant ulong ELF_SHF_ALLOC     = 0x2UL;
constant ulong ELF_SHF_EXECINSTR = 0x4UL;
constant ulong ELF_SHF_INFO_LINK = 0x40UL;

constant uchar ELF_STB_LOCAL  = 0u;
constant uchar ELF_STB_GLOBAL = 1u;
constant uchar ELF_STB_WEAK   = 2u;

constant uchar ELF_STT_NOTYPE = 0u;
constant uchar ELF_STT_OBJECT = 1u;
constant uchar ELF_STT_FUNC   = 2u;

// Standard AArch64 ELF64 relocation types
constant uint ELF_R_AARCH64_ABS64              = 257u;
constant uint ELF_R_AARCH64_ADR_PREL_PG_HI21   = 275u;
constant uint ELF_R_AARCH64_ADD_ABS_LO12_NC    = 277u;
constant uint ELF_R_AARCH64_CALL26             = 283u;
constant uint ELF_R_AARCH64_ADR_GOT_PAGE       = 311u;
constant uint ELF_R_AARCH64_LD64_GOT_LO12_NC   = 312u;

constant uint ELF_SHSTRTAB_SIZE = 74u;
constant char ELF_SHSTRTAB_BYTES[74] = {
    0,
    '.','t','e','x','t',0,
    '.','r','o','d','a','t','a',0,
    '.','d','a','t','a',0,
    '.','b','s','s',0,
    '.','s','y','m','t','a','b',0,
    '.','s','t','r','t','a','b',0,
    '.','s','h','s','t','r','t','a','b',0,
    '.','r','e','l','a','.','t','e','x','t',0,
    '.','r','e','l','a','.','d','a','t','a',0
};

inline ulong elf_align_u64(ulong v, ulong a) {
    if (a <= 1UL) return v;
    return (v + (a - 1UL)) & ~(a - 1UL);
}
inline uint elf_sec_p2(uchar p2) {
    if (p2 < 3u) return 3u;
    if (p2 > 12u) return 12u;
    return (uint)p2;
}
inline void elf_err(device atomic_uint* err_flags, uint bit) {
    atomic_fetch_or_explicit(&err_flags[0], bit, memory_order_relaxed);
}
inline void elf_zero(device uchar* p, uint a, uint b) {
    for (uint i = a; i < b; i++) p[i] = 0;
}
inline void elf_w8(device uchar* p, uint off, uchar v) { p[off] = v; }
inline void elf_w16(device uchar* p, uint off, ushort v) {
    p[off] = (uchar)(v & 0xFFu);
    p[off + 1u] = (uchar)((v >> 8) & 0xFFu);
}
inline void elf_w32(device uchar* p, uint off, uint v) {
    p[off] = (uchar)(v & 0xFFu);
    p[off + 1u] = (uchar)((v >> 8) & 0xFFu);
    p[off + 2u] = (uchar)((v >> 16) & 0xFFu);
    p[off + 3u] = (uchar)((v >> 24) & 0xFFu);
}
inline void elf_w64(device uchar* p, uint off, ulong v) {
    elf_w32(p, off, (uint)(v & 0xFFFFFFFFUL));
    elf_w32(p, off + 4u, (uint)((v >> 32) & 0xFFFFFFFFUL));
}
inline ulong elf_r64(device const uchar* p, uint off) {
    ulong lo = (ulong)p[off] | ((ulong)p[off + 1u] << 8) |
               ((ulong)p[off + 2u] << 16) | ((ulong)p[off + 3u] << 24);
    ulong hi = (ulong)p[off + 4u] | ((ulong)p[off + 5u] << 8) |
               ((ulong)p[off + 6u] << 16) | ((ulong)p[off + 7u] << 24);
    return lo | (hi << 32);
}

inline uint elf_sym_is_local(ObjSymInput sy) {
    return (sy.section != OBJ_SEC_UNDEF && sy.linkage == OBJ_LINK_LOCAL) ? 1u : 0u;
}

inline void elf_write_shdr(
    device uchar* obj, uint shdr_off, uint sec_idx,
    uint sh_name, uint sh_type, ulong sh_flags, ulong sh_addr,
    ulong sh_offset, ulong sh_size, uint sh_link, uint sh_info,
    ulong sh_addralign, ulong sh_entsize)
{
    uint o = shdr_off + sec_idx * 64u;
    elf_w32(obj, o + 0u,  sh_name);
    elf_w32(obj, o + 4u,  sh_type);
    elf_w64(obj, o + 8u,  sh_flags);
    elf_w64(obj, o + 16u, sh_addr);
    elf_w64(obj, o + 24u, sh_offset);
    elf_w64(obj, o + 32u, sh_size);
    elf_w32(obj, o + 40u, sh_link);
    elf_w32(obj, o + 44u, sh_info);
    elf_w64(obj, o + 48u, sh_addralign);
    elf_w64(obj, o + 56u, sh_entsize);
}

// ============================================================
// Layout pass: 1 thread per TU
// ============================================================
kernel void k_elf64_layout_tus(
    device const ObjTuInput* tus [[buffer(0)]],
    device const ObjSymInput* syms [[buffer(1)]],
    device const uint* func_word_off [[buffer(2)]],
    device const uint* func_rel_off [[buffer(3)]],
    device uint* func_tu_text_off [[buffer(4)]],
    device uint* sym_remap [[buffer(5)]],
    device Elf64TuLayout* layouts [[buffer(6)]],
    device uint* obj_sizes [[buffer(7)]],
    constant uint& num_tus [[buffer(8)]],
    device atomic_uint* err_flags [[buffer(9)]],
    device const ObjCodeReloc* code_relocs [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= num_tus) return;
    const ulong U32MAX = 0xFFFFFFFFUL;
    ObjTuInput tu = tus[gid];
    Elf64TuLayout L;
    L._pad = 0u;

    uint const_p2 = elf_sec_p2(tu.const_align_p2);
    uint data_p2  = elf_sec_p2(tu.data_align_p2);
    ulong const_al = 1UL << const_p2;
    ulong data_al  = 1UL << data_p2;

    // ---- .text: concatenate functions in TU ----
    ulong text_size64 = 0UL;
    uint fbase = tu.func_start;
    uint fend = fbase + tu.func_count;
    for (uint f = fbase; f < fend; f++) {
        uint w0 = func_word_off[f];
        uint w1 = func_word_off[f + 1u];
        ulong fbytes = (ulong)(w1 - w0) * 4UL;
        if (text_size64 + fbytes > U32MAX) elf_err(err_flags, 1u);
        func_tu_text_off[f] = (uint)text_size64;
        text_size64 += fbytes;
    }

    // Count non-ADDEND relocations for .rela.text
    ulong rela_text_cnt64 = 0UL;
    for (uint f = fbase; f < fend; f++) {
        uint r0 = func_rel_off[f];
        uint r1 = func_rel_off[f + 1u];
        for (uint r = r0; r < r1; r++) {
            if (code_relocs[r].reloc_type != ARM64_RELOC_ADDEND) {
                rela_text_cnt64++;
            }
        }
    }
    if (rela_text_cnt64 > U32MAX) elf_err(err_flags, 1u);

    L.text_size = (uint)text_size64;
    L.const_size = tu.const_len;
    L.data_size = tu.data_len;
    L.bss_size = tu.bss_size;
    L.rela_text_count = (uint)rela_text_cnt64;
    L.rela_data_count = tu.data_reloc_count;
    L.nsyms = tu.sym_count;

    // ---- Assign ELF section indices (0 = SHT_NULL) ----
    uint nsects = 1u;
    L.sh_text = (L.text_size > 0u) ? nsects++ : 0u;
    L.sh_const = (L.const_size > 0u) ? nsects++ : 0u;
    L.sh_data = (L.data_size > 0u) ? nsects++ : 0u;
    L.sh_bss = (L.bss_size > 0u) ? nsects++ : 0u;
    L.sh_symtab = nsects++;
    L.sh_strtab = nsects++;
    L.sh_shstrtab = nsects++;
    L.sh_rela_text = (L.rela_text_count > 0u) ? nsects++ : 0u;
    L.sh_rela_data = (L.rela_data_count > 0u) ? nsects++ : 0u;
    L.nsects = nsects;

    // ---- Symbol ordering: STN_UNDEF (0), then locals [1..nlocal], then globals ----
    uint sbase = tu.sym_start;
    uint send = sbase + tu.sym_count;
    uint nlocal = 0u;
    ulong strtab_sz64 = 1UL; // leading '\0'
    for (uint s = sbase; s < send; s++) {
        ObjSymInput sy = syms[s];
        if (sy.section == OBJ_SEC_TEXT && L.sh_text == 0u) elf_err(err_flags, 2u);
        if (elf_sym_is_local(sy) != 0u) nlocal++;
        ulong nlen = (ulong)sy.name_len + (ulong)(sy.add_underscore ? 1u : 0u) + 1UL;
        strtab_sz64 += nlen;
    }
    if (strtab_sz64 > U32MAX) elf_err(err_flags, 1u);
    L.nlocal = nlocal;
    L.strtab_size = (uint)strtab_sz64;

    uint loc_idx = 1u;
    uint glb_idx = 1u + nlocal;
    for (uint s = sbase; s < send; s++) {
        if (elf_sym_is_local(syms[s]) != 0u) {
            sym_remap[s] = loc_idx++;
        } else {
            sym_remap[s] = glb_idx++;
        }
    }

    // ---- File layout ----
    ulong pos = 64UL; // sizeof(Elf64_Ehdr)
    if (L.sh_text != 0u) {
        pos = elf_align_u64(pos, 4UL);
        L.text_off = (uint)pos;
        pos += (ulong)L.text_size;
    } else {
        L.text_off = 0u;
    }
    if (L.sh_const != 0u) {
        pos = elf_align_u64(pos, const_al);
        L.const_off = (uint)pos;
        pos += (ulong)L.const_size;
    } else {
        L.const_off = 0u;
    }
    if (L.sh_data != 0u) {
        pos = elf_align_u64(pos, data_al);
        L.data_off = (uint)pos;
        pos += (ulong)L.data_size;
    } else {
        L.data_off = 0u;
    }

    pos = elf_align_u64(pos, 8UL);
    L.symtab_off = (uint)pos;
    pos += (ulong)(L.nsyms + 1u) * 24UL;

    L.strtab_off = (uint)pos;
    pos += (ulong)L.strtab_size;

    L.shstrtab_off = (uint)pos;
    pos += (ulong)ELF_SHSTRTAB_SIZE;

    if (L.sh_rela_text != 0u) {
        pos = elf_align_u64(pos, 8UL);
        L.rela_text_off = (uint)pos;
        pos += (ulong)L.rela_text_count * 24UL;
    } else {
        L.rela_text_off = 0u;
    }
    if (L.sh_rela_data != 0u) {
        pos = elf_align_u64(pos, 8UL);
        L.rela_data_off = (uint)pos;
        pos += (ulong)L.rela_data_count * 24UL;
    } else {
        L.rela_data_off = 0u;
    }

    pos = elf_align_u64(pos, 8UL);
    L.shdr_off = (uint)pos;
    pos += (ulong)L.nsects * 64UL;

    if (pos > U32MAX) {
        elf_err(err_flags, 1u);
        L.file_size = 0u;
        layouts[gid] = L;
        obj_sizes[gid] = 0u;
        return;
    }
    L.file_size = (uint)pos;
    layouts[gid] = L;
    obj_sizes[gid] = L.file_size;
}

// ============================================================
// Emit pass: 1 thread per TU
// ============================================================
kernel void k_elf64_emit_tus(
    device const ObjTuInput* tus [[buffer(0)]],
    device const ObjSymInput* syms [[buffer(1)]],
    device const uchar* sym_names [[buffer(2)]],
    device const ObjFuncInput* funcs [[buffer(3)]],
    device const uchar* const_blob [[buffer(4)]],
    device const uchar* data_blob [[buffer(5)]],
    device const ObjDataRelocInput* data_relocs [[buffer(6)]],
    device const uint* code_words [[buffer(7)]],
    device const ObjCodeReloc* code_relocs [[buffer(8)]],
    device const uint* func_word_off [[buffer(9)]],
    device const uint* func_rel_off [[buffer(10)]],
    device const uint* func_tu_text_off [[buffer(11)]],
    device const uint* sym_remap [[buffer(12)]],
    device const Elf64TuLayout* layouts [[buffer(13)]],
    device const uint* obj_offsets [[buffer(14)]],
    device uchar* obj_buf [[buffer(15)]],
    constant uint& num_tus [[buffer(16)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= num_tus) return;
    (void)funcs;
    ObjTuInput tu = tus[gid];
    Elf64TuLayout L = layouts[gid];
    device uchar* obj = obj_buf + obj_offsets[gid];

    // Zero entire object slice first so all padding/reserved fields are clean 0.
    elf_zero(obj, 0u, L.file_size);

    uint const_p2 = elf_sec_p2(tu.const_align_p2);
    uint data_p2  = elf_sec_p2(tu.data_align_p2);
    uint bss_p2   = elf_sec_p2(tu.bss_align_p2);
    ulong const_al = 1UL << const_p2;
    ulong data_al  = 1UL << data_p2;
    ulong bss_al   = 1UL << bss_p2;

    // ---- 1. Elf64_Ehdr (64 bytes) ----
    elf_w8(obj, 0u, 0x7Fu);
    elf_w8(obj, 1u, (uchar)'E');
    elf_w8(obj, 2u, (uchar)'L');
    elf_w8(obj, 3u, (uchar)'F');
    elf_w8(obj, 4u, 2u);   // ELFCLASS64
    elf_w8(obj, 5u, 1u);   // ELFDATA2LSB
    elf_w8(obj, 6u, 1u);   // EV_CURRENT
    elf_w8(obj, 7u, 0u);   // ELFOSABI_NONE (SYSV)
    elf_w16(obj, 16u, 1u); // ET_REL
    elf_w16(obj, 18u, 183u); // EM_AARCH64
    elf_w32(obj, 20u, 1u); // EV_CURRENT
    elf_w64(obj, 24u, 0UL); // e_entry
    elf_w64(obj, 32u, 0UL); // e_phoff
    elf_w64(obj, 40u, (ulong)L.shdr_off); // e_shoff
    elf_w32(obj, 48u, 0u);  // e_flags
    elf_w16(obj, 52u, 64u); // e_ehsize
    elf_w16(obj, 54u, 0u);  // e_phentsize
    elf_w16(obj, 56u, 0u);  // e_phnum
    elf_w16(obj, 58u, 64u); // e_shentsize
    elf_w16(obj, 60u, (ushort)L.nsects); // e_shnum
    elf_w16(obj, 62u, (ushort)L.sh_shstrtab); // e_shstrndx

    // ---- 2. .text ----
    uint fbase = tu.func_start;
    uint fend = fbase + tu.func_count;
    if (L.sh_text != 0u) {
        for (uint f = fbase; f < fend; f++) {
            uint w0 = func_word_off[f];
            uint w1 = func_word_off[f + 1u];
            uint dst = L.text_off + func_tu_text_off[f];
            for (uint w = w0; w < w1; w++) {
                elf_w32(obj, dst + (w - w0) * 4u, code_words[w]);
            }
        }
    }

    // ---- 3. .rodata ----
    if (L.sh_const != 0u) {
        for (uint i = 0u; i < L.const_size; i++) {
            obj[L.const_off + i] = const_blob[tu.const_off + i];
        }
    }

    // ---- 4. .data ----
    if (L.sh_data != 0u) {
        for (uint i = 0u; i < L.data_size; i++) {
            obj[L.data_off + i] = data_blob[tu.data_off + i];
        }
    }

    // ---- 5. .symtab + .strtab ----
    uint str_cur = 1u; // byte 0 is '\0'
    uint sbase = tu.sym_start;
    uint send = sbase + tu.sym_count;
    for (uint s = sbase; s < send; s++) {
        ObjSymInput sy = syms[s];
        uint esym = sym_remap[s];
        uint name_off = str_cur;
        if (sy.add_underscore != 0u) {
            obj[L.strtab_off + str_cur++] = (uchar)'_';
        }
        for (uint k = 0u; k < sy.name_len; k++) {
            obj[L.strtab_off + str_cur++] = sym_names[sy.name_off + k];
        }
        obj[L.strtab_off + str_cur++] = 0u;

        uchar bind = ELF_STB_GLOBAL;
        if (sy.is_weak != 0u) bind = ELF_STB_WEAK;
        else if (elf_sym_is_local(sy) != 0u) bind = ELF_STB_LOCAL;

        uchar stype = ELF_STT_NOTYPE;
        ushort shndx = 0u;
        ulong sval = 0UL;
        ulong ssize = 0UL;
        if (sy.section == OBJ_SEC_TEXT) {
            stype = ELF_STT_FUNC;
            shndx = (ushort)L.sh_text;
            if (sy.func_idx != 0xFFFFFFFFu) {
                sval = (ulong)func_tu_text_off[sy.func_idx];
                ssize = (ulong)(func_word_off[sy.func_idx + 1u] - func_word_off[sy.func_idx]) * 4UL;
            } else {
                sval = (ulong)sy.value;
            }
        } else if (sy.section == OBJ_SEC_CONST) {
            stype = ELF_STT_OBJECT;
            shndx = (ushort)L.sh_const;
            sval = (ulong)sy.value;
        } else if (sy.section == OBJ_SEC_DATA) {
            stype = ELF_STT_OBJECT;
            shndx = (ushort)L.sh_data;
            sval = (ulong)sy.value;
        } else if (sy.section == OBJ_SEC_BSS) {
            stype = ELF_STT_OBJECT;
            shndx = (ushort)L.sh_bss;
            sval = (ulong)sy.value;
        }

        uint so = L.symtab_off + esym * 24u;
        elf_w32(obj, so + 0u,  name_off);
        elf_w8 (obj, so + 4u,  (uchar)((bind << 4) | (stype & 0xFu)));
        elf_w8 (obj, so + 5u,  0u); // STV_DEFAULT
        elf_w16(obj, so + 6u,  shndx);
        elf_w64(obj, so + 8u,  sval);
        elf_w64(obj, so + 16u, ssize);
    }

    // ---- 6. .shstrtab ----
    for (uint i = 0u; i < ELF_SHSTRTAB_SIZE; i++) {
        obj[L.shstrtab_off + i] = (uchar)ELF_SHSTRTAB_BYTES[i];
    }

    // ---- 7. .rela.text ----
    if (L.sh_rela_text != 0u) {
        uint ro = L.rela_text_off;
        for (uint f = fbase; f < fend; f++) {
            uint foff = func_tu_text_off[f];
            uint r0 = func_rel_off[f];
            uint r1 = func_rel_off[f + 1u];
            for (uint r = r0; r < r1; r++) {
                ObjCodeReloc cr = code_relocs[r];
                if (cr.reloc_type == ARM64_RELOC_ADDEND) continue;
                uint etype = ELF_R_AARCH64_CALL26;
                if (cr.reloc_type == ARM64_RELOC_BRANCH26) etype = ELF_R_AARCH64_CALL26;
                else if (cr.reloc_type == ARM64_RELOC_PAGE21) etype = ELF_R_AARCH64_ADR_PREL_PG_HI21;
                else if (cr.reloc_type == ARM64_RELOC_PAGEOFF12) etype = ELF_R_AARCH64_ADD_ABS_LO12_NC;
                else if (cr.reloc_type == ARM64_RELOC_GOT_LOAD_PAGE21) etype = ELF_R_AARCH64_ADR_GOT_PAGE;
                else if (cr.reloc_type == ARM64_RELOC_GOT_LOAD_PAGEOFF12) etype = ELF_R_AARCH64_LD64_GOT_LO12_NC;
                uint esym = sym_remap[cr.sym_idx];
                elf_w64(obj, ro + 0u,  (ulong)(foff + cr.code_byte_off));
                elf_w64(obj, ro + 8u,  ((ulong)esym << 32) | (ulong)etype);
                elf_w64(obj, ro + 16u, (ulong)(long)cr.addend);
                ro += 24u;
            }
        }
    }

    // ---- 8. .rela.data ----
    if (L.sh_rela_data != 0u) {
        uint ro = L.rela_data_off;
        uint d0 = tu.data_reloc_start;
        uint d1 = d0 + tu.data_reloc_count;
        for (uint d = d0; d < d1; d++) {
            ObjDataRelocInput dr = data_relocs[d];
            ulong in_place = elf_r64(data_blob, tu.data_off + dr.data_off);
            // Canonical RELA: zero in-place slot and store total addend in r_addend.
            elf_w64(obj, L.data_off + dr.data_off, 0UL);
            ulong total_add = (ulong)((long)in_place + (long)dr.addend);
            uint esym = sym_remap[dr.sym_idx];
            elf_w64(obj, ro + 0u,  (ulong)dr.data_off);
            elf_w64(obj, ro + 8u,  ((ulong)esym << 32) | (ulong)ELF_R_AARCH64_ABS64);
            elf_w64(obj, ro + 16u, total_add);
            ro += 24u;
        }
    }

    // ---- 9. Section Header Table ----
    // Section 0: SHT_NULL already zeroed
    if (L.sh_text != 0u) {
        elf_write_shdr(obj, L.shdr_off, L.sh_text, 1u, ELF_SHT_PROGBITS,
                       ELF_SHF_ALLOC | ELF_SHF_EXECINSTR, 0UL,
                       (ulong)L.text_off, (ulong)L.text_size, 0u, 0u, 4UL, 0UL);
    }
    if (L.sh_const != 0u) {
        elf_write_shdr(obj, L.shdr_off, L.sh_const, 7u, ELF_SHT_PROGBITS,
                       ELF_SHF_ALLOC, 0UL,
                       (ulong)L.const_off, (ulong)L.const_size, 0u, 0u, const_al, 0UL);
    }
    if (L.sh_data != 0u) {
        elf_write_shdr(obj, L.shdr_off, L.sh_data, 15u, ELF_SHT_PROGBITS,
                       ELF_SHF_ALLOC | ELF_SHF_WRITE, 0UL,
                       (ulong)L.data_off, (ulong)L.data_size, 0u, 0u, data_al, 0UL);
    }
    if (L.sh_bss != 0u) {
        elf_write_shdr(obj, L.shdr_off, L.sh_bss, 21u, ELF_SHT_NOBITS,
                       ELF_SHF_ALLOC | ELF_SHF_WRITE, 0UL,
                       (ulong)L.symtab_off, (ulong)L.bss_size, 0u, 0u, bss_al, 0UL);
    }
    elf_write_shdr(obj, L.shdr_off, L.sh_symtab, 26u, ELF_SHT_SYMTAB,
                   0UL, 0UL,
                   (ulong)L.symtab_off, (ulong)(L.nsyms + 1u) * 24UL,
                   L.sh_strtab, 1u + L.nlocal, 8UL, 24UL);
    elf_write_shdr(obj, L.shdr_off, L.sh_strtab, 34u, ELF_SHT_STRTAB,
                   0UL, 0UL,
                   (ulong)L.strtab_off, (ulong)L.strtab_size, 0u, 0u, 1UL, 0UL);
    elf_write_shdr(obj, L.shdr_off, L.sh_shstrtab, 42u, ELF_SHT_STRTAB,
                   0UL, 0UL,
                   (ulong)L.shstrtab_off, (ulong)ELF_SHSTRTAB_SIZE, 0u, 0u, 1UL, 0UL);
    if (L.sh_rela_text != 0u) {
        elf_write_shdr(obj, L.shdr_off, L.sh_rela_text, 52u, ELF_SHT_RELA,
                       ELF_SHF_INFO_LINK, 0UL,
                       (ulong)L.rela_text_off, (ulong)L.rela_text_count * 24UL,
                       L.sh_symtab, L.sh_text, 8UL, 24UL);
    }
    if (L.sh_rela_data != 0u) {
        elf_write_shdr(obj, L.shdr_off, L.sh_rela_data, 63u, ELF_SHT_RELA,
                       ELF_SHF_INFO_LINK, 0UL,
                       (ulong)L.rela_data_off, (ulong)L.rela_data_count * 24UL,
                       L.sh_symtab, L.sh_data, 8UL, 24UL);
    }
}
