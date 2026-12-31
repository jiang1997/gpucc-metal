#include <metal_stdlib>
#include "arm64_common.metal"

using namespace metal;

// ============================================================
// Parallel GPU Mach-O 64-bit relocatable (.o) emitter
// ============================================================

inline uint macho_align8(uint v) { return (v + 7u) & ~7u; }
inline uint macho_align4(uint v) { return (v + 3u) & ~3u; }
inline ulong macho_align8_u64(ulong v) { return (v + 7UL) & ~7UL; }
inline ulong macho_align_u64(ulong v, ulong a) {
    if (a <= 1UL) return v;
    return (v + (a - 1UL)) & ~(a - 1UL);
}
inline uint macho_sec_p2(uchar p2) {
    if (p2 < 3u) return 3u;
    if (p2 > 12u) return 12u;
    return (uint)p2;
}

inline void macho_layout_err(device atomic_uint* err_flags, uint bit) {
    atomic_fetch_or_explicit(&err_flags[0], bit, memory_order_relaxed);
}
inline void macho_zero_range(device uchar* obj, uint a, uint b) {
    for (uint i = a; i < b; i++) obj[i] = 0;
}

inline uint macho_sym_group(ObjSymInput sy) {
    if (sy.section == OBJ_SEC_UNDEF) return 2u;       // undefined extern
    if (sy.linkage == OBJ_LINK_LOCAL) return 0u;      // local
    return 1u;                                        // external defined
}

inline void macho_w8(device uchar* p, uint off, uchar v) { p[off] = v; }
inline void macho_w16(device uchar* p, uint off, ushort v) {
    p[off] = (uchar)(v & 0xFFu);
    p[off + 1u] = (uchar)((v >> 8) & 0xFFu);
}
inline void macho_w32(device uchar* p, uint off, uint v) {
    p[off] = (uchar)(v & 0xFFu);
    p[off + 1u] = (uchar)((v >> 8) & 0xFFu);
    p[off + 2u] = (uchar)((v >> 16) & 0xFFu);
    p[off + 3u] = (uchar)((v >> 24) & 0xFFu);
}
inline void macho_w64(device uchar* p, uint off, ulong v) {
    macho_w32(p, off, (uint)(v & 0xFFFFFFFFUL));
    macho_w32(p, off + 4u, (uint)((v >> 32) & 0xFFFFFFFFUL));
}
inline ulong macho_r64(device const uchar* p, uint off) {
    ulong lo = (ulong)p[off] | ((ulong)p[off + 1u] << 8) |
               ((ulong)p[off + 2u] << 16) | ((ulong)p[off + 3u] << 24);
    ulong hi = (ulong)p[off + 4u] | ((ulong)p[off + 5u] << 8) |
               ((ulong)p[off + 6u] << 16) | ((ulong)p[off + 7u] << 24);
    return lo | (hi << 32);
}
inline void macho_wstr(device uchar* p, uint off, device const uchar* src, uint len) {
    for (uint i = 0u; i < len; i++) p[off + i] = src[i];
}

// ============================================================
// Layout pass: 1 thread per TU
// ============================================================
kernel void k_macho_layout_tus(
    device const ObjTuInput* tus [[buffer(0)]],
    device const ObjSymInput* syms [[buffer(1)]],
    device const uint* func_word_off [[buffer(2)]],
    device const uint* func_rel_off [[buffer(3)]],
    device uint* func_tu_text_off [[buffer(4)]],
    device uint* sym_remap [[buffer(5)]],
    device MachoTuLayout* layouts [[buffer(6)]],
    device uint* obj_sizes [[buffer(7)]],
    constant uint& num_tus [[buffer(8)]],
    device atomic_uint* err_flags [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= num_tus) return;
    const ulong U32MAX = 0xFFFFFFFFUL;
    ObjTuInput tu = tus[gid];
    MachoTuLayout L;
    L._pad = 0u;
    uint const_p2 = macho_sec_p2(tu.const_align_p2);
    uint data_p2 = macho_sec_p2(tu.data_align_p2);
    uint bss_p2 = macho_sec_p2(tu.bss_align_p2);
    ulong const_al = 1UL << const_p2;
    ulong data_al = 1UL << data_p2;
    ulong bss_al = 1UL << bss_p2;
    ulong max_al = (const_al > data_al) ? const_al : data_al;
    if (bss_al > max_al) max_al = bss_al;
    if (max_al < 8UL) max_al = 8UL;

    // ---- __text: concatenate TU functions in order ----
    ulong text_size64 = 0UL;
    uint fbase = tu.func_start;
    uint fend = fbase + tu.func_count;
    for (uint f = fbase; f < fend; f++) {
        uint w0 = func_word_off[f];
        uint w1 = func_word_off[f + 1u];
        ulong fbytes = (ulong)(w1 - w0) * 4UL;
        if (text_size64 + fbytes > U32MAX) macho_layout_err(err_flags, 1u);
        func_tu_text_off[f] = (uint)text_size64;
        text_size64 += fbytes;
    }
    ulong text_nreloc64 = 0UL;
    for (uint f = fbase; f < fend; f++) {
        text_nreloc64 += (ulong)(func_rel_off[f + 1u] - func_rel_off[f]);
    }
    if (text_nreloc64 > U32MAX) macho_layout_err(err_flags, 1u);
    uint text_size = (uint)text_size64;
    uint text_nreloc = (uint)text_nreloc64;

    L.text_size = text_size;
    L.const_size = tu.const_len;
    L.data_size = tu.data_len;
    L.bss_size = tu.bss_size;
    L.data_nreloc = tu.data_reloc_count;
    L.text_nreloc = text_nreloc;
    L.nsyms = tu.sym_count;

    // ---- section presence & 1-based Mach-O ordinals ----
    uint nsects = 0u;
    uint text_sect = 0u, const_sect = 0u, data_sect = 0u, bss_sect = 0u;
    if (L.text_size > 0u)  text_sect = ++nsects;
    if (L.const_size > 0u) const_sect = ++nsects;
    if (L.data_size > 0u)  data_sect = ++nsects;
    if (L.bss_size > 0u)   bss_sect = ++nsects;
    L.nsects = nsects;
    L.text_sect = text_sect;
    L.const_sect = const_sect;
    L.data_sect = data_sect;
    L.bss_sect = bss_sect;

    // ---- VM addresses (vmaddr starts at 0 for MH_OBJECT) ----
    ulong cursor = 0UL;
    if (text_sect != 0u) {
        L.text_vm = 0u;
        cursor = text_size64;
    } else {
        L.text_vm = 0u;
    }
    if (const_sect != 0u) {
        ulong vm = macho_align_u64(cursor, const_al);
        if (vm > U32MAX) macho_layout_err(err_flags, 1u);
        L.const_vm = (uint)vm;
        cursor = vm + (ulong)L.const_size;
    } else {
        L.const_vm = 0u;
    }
    if (data_sect != 0u) {
        ulong vm = macho_align_u64(cursor, data_al);
        if (vm > U32MAX) macho_layout_err(err_flags, 1u);
        L.data_vm = (uint)vm;
        cursor = vm + (ulong)L.data_size;
    } else {
        L.data_vm = 0u;
    }
    if (bss_sect != 0u) {
        ulong vm = macho_align_u64(cursor, bss_al);
        if (vm > U32MAX) macho_layout_err(err_flags, 1u);
        L.bss_vm = (uint)vm;
        cursor = vm + (ulong)L.bss_size;
    } else {
        L.bss_vm = 0u;
    }
    ulong vmsize64 = macho_align_u64(cursor, max_al);
    if (vmsize64 > U32MAX) macho_layout_err(err_flags, 1u);
    L.vmsize = (uint)vmsize64;

    // ---- file offsets ----
    ulong hdr_end = 232UL + 80UL * (ulong)nsects;
    ulong fc = hdr_end;
    if (text_sect != 0u) {
        if (fc > U32MAX) macho_layout_err(err_flags, 1u);
        L.text_file_off = (uint)fc;
        fc = fc + text_size64;
    } else {
        L.text_file_off = 0u;
    }
    if (const_sect != 0u) {
        fc = macho_align_u64(fc, const_al);
        if (fc > U32MAX) macho_layout_err(err_flags, 1u);
        L.const_file_off = (uint)fc;
        fc = fc + (ulong)L.const_size;
    } else {
        L.const_file_off = 0u;
    }
    if (data_sect != 0u) {
        fc = macho_align_u64(fc, data_al);
        if (fc > U32MAX) macho_layout_err(err_flags, 1u);
        L.data_file_off = (uint)fc;
        fc = fc + (ulong)L.data_size;
    } else {
        L.data_file_off = 0u;
    }
    ulong sections_file_end = fc;
    (void)sections_file_end;

    fc = macho_align8_u64(fc);
    if (L.text_nreloc > 0u) {
        if (fc > U32MAX) macho_layout_err(err_flags, 1u);
        L.text_reloff = (uint)fc;
        fc += (ulong)L.text_nreloc * 8UL;
    } else {
        L.text_reloff = 0u;
    }
    if (L.data_nreloc > 0u) {
        if (fc > U32MAX) macho_layout_err(err_flags, 1u);
        L.data_reloff = (uint)fc;
        fc += (ulong)L.data_nreloc * 8UL;
    } else {
        L.data_reloff = 0u;
    }
    fc = macho_align8_u64(fc);
    if (fc > U32MAX) macho_layout_err(err_flags, 1u);
    L.symoff = (uint)fc;
    fc += (ulong)L.nsyms * 16UL;
    if (fc > U32MAX) macho_layout_err(err_flags, 1u);
    L.stroff = (uint)fc;

    // ---- symbol partition counts & strtab size ----
    uint nlocal = 0u, nextdef = 0u, nundef = 0u;
    ulong strsize = 1UL; // leading NUL
    uint sbase = tu.sym_start;
    uint send = sbase + tu.sym_count;
    for (uint s = sbase; s < send; s++) {
        ObjSymInput sy = syms[s];
        uint grp = macho_sym_group(sy);
        if (grp == 0u) nlocal++;
        else if (grp == 1u) nextdef++;
        else nundef++;
        strsize += (ulong)sy.name_len + 1UL + ((sy.add_underscore != 0u) ? 1UL : 0UL);
    }
    if (strsize > U32MAX) macho_layout_err(err_flags, 1u);
    L.nlocal = nlocal;
    L.nextdef = nextdef;
    L.nundef = nundef;
    L.strsize = (uint)strsize;
    ulong file_size = (ulong)L.stroff + strsize;
    if (file_size > U32MAX) macho_layout_err(err_flags, 1u);
    L.file_size = (uint)file_size;

    // ---- defined TEXT symbol requires a non-empty __text ----
    for (uint s = sbase; s < send; s++) {
        ObjSymInput sy = syms[s];
        if (sy.section == OBJ_SEC_TEXT) {
            if (text_size == 0u) {
                macho_layout_err(err_flags, 2u);
            } else if (sy.func_idx == 0xFFFFFFFFu && sy.value > text_size) {
                macho_layout_err(err_flags, 2u);
            }
        }
    }

    // ---- symbol remap: input symbol index -> Mach-O nlist index ----
    uint i_local = 0u;
    uint i_ext = nlocal;
    uint i_undef = nlocal + nextdef;
    for (uint s = sbase; s < send; s++) {
        ObjSymInput sy = syms[s];
        uint grp = macho_sym_group(sy);
        if (grp == 0u) sym_remap[s] = i_local++;
        else if (grp == 1u) sym_remap[s] = i_ext++;
        else sym_remap[s] = i_undef++;
    }

    layouts[gid] = L;
    obj_sizes[gid] = L.file_size;
}

// ============================================================
// Emit pass: 1 thread per TU
// ============================================================
inline void macho_write_section(device uchar* obj, uint so, uint kind,
                                ulong addr, ulong size, uint foff, uint align,
                                uint reloff, uint nreloc, uint flags)
{
    for (uint i = 0u; i < 32u; i++) obj[so + i] = 0;
    obj[so + 0] = '_'; obj[so + 1] = '_';
    obj[so + 16] = '_'; obj[so + 17] = '_';
    if (kind == 0u) {
        // __text / __TEXT
        obj[so + 2] = 't'; obj[so + 3] = 'e'; obj[so + 4] = 'x'; obj[so + 5] = 't';
        obj[so + 18] = 'T'; obj[so + 19] = 'E'; obj[so + 20] = 'X'; obj[so + 21] = 'T';
    } else if (kind == 1u) {
        // __const / __TEXT
        obj[so + 2] = 'c'; obj[so + 3] = 'o'; obj[so + 4] = 'n'; obj[so + 5] = 's'; obj[so + 6] = 't';
        obj[so + 18] = 'T'; obj[so + 19] = 'E'; obj[so + 20] = 'X'; obj[so + 21] = 'T';
    } else if (kind == 2u) {
        // __data / __DATA
        obj[so + 2] = 'd'; obj[so + 3] = 'a'; obj[so + 4] = 't'; obj[so + 5] = 'a';
        obj[so + 18] = 'D'; obj[so + 19] = 'A'; obj[so + 20] = 'T'; obj[so + 21] = 'A';
    } else {
        // __bss / __DATA
        obj[so + 2] = 'b'; obj[so + 3] = 's'; obj[so + 4] = 's';
        obj[so + 18] = 'D'; obj[so + 19] = 'A'; obj[so + 20] = 'T'; obj[so + 21] = 'A';
    }
    macho_w64(obj, so + 32u, addr);
    macho_w64(obj, so + 40u, size);
    macho_w32(obj, so + 48u, foff);
    macho_w32(obj, so + 52u, align);
    macho_w32(obj, so + 56u, reloff);
    macho_w32(obj, so + 60u, nreloc);
    macho_w32(obj, so + 64u, flags);
    macho_w32(obj, so + 68u, 0u);
    macho_w32(obj, so + 72u, 0u);
    macho_w32(obj, so + 76u, 0u);
}

inline void macho_write_reloc(device uchar* obj, uint off, uint r_addr, uint r_info) {
    macho_w32(obj, off, r_addr);
    macho_w32(obj, off + 4u, r_info);
}

kernel void k_macho_emit_tus(
    device const ObjTuInput* tus [[buffer(0)]],
    device const ObjSymInput* syms [[buffer(1)]],
    device const uchar* sym_names [[buffer(2)]],
    device const ObjFuncInput* funcs [[buffer(3)]],
    device const uchar* const_blob [[buffer(4)]],
    device const uchar* data_blob [[buffer(5)]],
    device const ObjDataRelocInput* drelocs [[buffer(6)]],
    device const uint* code [[buffer(7)]],
    device const ObjCodeReloc* code_relocs [[buffer(8)]],
    device const uint* func_word_off [[buffer(9)]],
    device const uint* func_rel_off [[buffer(10)]],
    device const uint* func_tu_text_off [[buffer(11)]],
    device const uint* sym_remap [[buffer(12)]],
    device const MachoTuLayout* layouts [[buffer(13)]],
    device const uint* obj_offsets [[buffer(14)]],
    device uchar* obj_buf [[buffer(15)]],
    constant uint& num_tus [[buffer(16)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= num_tus) return;
    ObjTuInput tu = tus[gid];
    MachoTuLayout L = layouts[gid];
    device uchar* obj = obj_buf + obj_offsets[gid];
    (void)funcs;

    uint nsects = L.nsects;
    uint sizeofcmds = 200u + 80u * nsects;
    uint hdr_end = 232u + 80u * nsects;

    // ---- mach_header_64 (32 bytes) ----
    macho_w32(obj, 0u, 0xFEEDFACFu);       // magic
    macho_w32(obj, 4u, 0x0100000Cu);       // cputype = CPU_TYPE_ARM64
    macho_w32(obj, 8u, 0u);                // cpusubtype
    macho_w32(obj, 12u, 1u);               // filetype = MH_OBJECT
    macho_w32(obj, 16u, 4u);               // ncmds
    macho_w32(obj, 20u, sizeofcmds);
    macho_w32(obj, 24u, 0x2000u);          // flags: MH_SUBSECTIONS_VIA_SYMBOLS (weak coalescing)
    macho_w32(obj, 28u, 0u);               // reserved

    // ---- LC_SEGMENT_64 ----
    uint seg_off = 32u;
    macho_w32(obj, seg_off + 0u, 0x19u);
    macho_w32(obj, seg_off + 4u, 72u + 80u * nsects);
    for (uint i = 0u; i < 16u; i++) obj[seg_off + 8u + i] = 0; // segname ""
    macho_w64(obj, seg_off + 24u, 0u);              // vmaddr
    macho_w64(obj, seg_off + 32u, (ulong)L.vmsize); // vmsize
    uint sections_end = 0u;
    if (L.text_sect != 0u) {
        sections_end = L.text_file_off + L.text_size;
    }
    if (L.const_sect != 0u) {
        sections_end = L.const_file_off + L.const_size;
    }
    if (L.data_sect != 0u) {
        sections_end = L.data_file_off + L.data_size;
    }
    uint seg_filesize = (sections_end > hdr_end) ? (sections_end - hdr_end) : 0u;
    macho_w64(obj, seg_off + 40u, (ulong)hdr_end);       // fileoff
    macho_w64(obj, seg_off + 48u, (ulong)seg_filesize);  // filesize
    macho_w32(obj, seg_off + 56u, 7u);                   // maxprot
    macho_w32(obj, seg_off + 60u, 7u);                   // initprot
    macho_w32(obj, seg_off + 64u, nsects);
    macho_w32(obj, seg_off + 68u, 0u);

    // ---- section_64 headers ----
    uint const_p2 = macho_sec_p2(tu.const_align_p2);
    uint data_p2 = macho_sec_p2(tu.data_align_p2);
    uint bss_p2 = macho_sec_p2(tu.bss_align_p2);
    uint sec_off = seg_off + 72u;
    if (L.text_sect != 0u) {
        macho_write_section(obj, sec_off + (L.text_sect - 1u) * 80u, 0u,
                            (ulong)L.text_vm, (ulong)L.text_size, L.text_file_off, 2u,
                            L.text_reloff, L.text_nreloc, 0x80000400u);
    }
    if (L.const_sect != 0u) {
        macho_write_section(obj, sec_off + (L.const_sect - 1u) * 80u, 1u,
                            (ulong)L.const_vm, (ulong)L.const_size, L.const_file_off, const_p2,
                            0u, 0u, 0u);
    }
    if (L.data_sect != 0u) {
        macho_write_section(obj, sec_off + (L.data_sect - 1u) * 80u, 2u,
                            (ulong)L.data_vm, (ulong)L.data_size, L.data_file_off, data_p2,
                            L.data_reloff, L.data_nreloc, 0u);
    }
    if (L.bss_sect != 0u) {
        macho_write_section(obj, sec_off + (L.bss_sect - 1u) * 80u, 3u,
                            (ulong)L.bss_vm, (ulong)L.bss_size, 0u, bss_p2,
                            0u, 0u, 0x1u);
    }

    // ---- LC_BUILD_VERSION ----
    uint bv_off = seg_off + 72u + 80u * nsects;
    macho_w32(obj, bv_off + 0u, 0x32u);
    macho_w32(obj, bv_off + 4u, 24u);
    macho_w32(obj, bv_off + 8u, 1u);               // platform = MACOS
    macho_w32(obj, bv_off + 12u, 14u << 16);       // minos 14.0
    macho_w32(obj, bv_off + 16u, 14u << 16);       // sdk 14.0
    macho_w32(obj, bv_off + 20u, 0u);              // ntools = 0

    // ---- LC_SYMTAB ----
    uint st_off = bv_off + 24u;
    macho_w32(obj, st_off + 0u, 0x2u);
    macho_w32(obj, st_off + 4u, 24u);
    macho_w32(obj, st_off + 8u, L.symoff);
    macho_w32(obj, st_off + 12u, L.nsyms);
    macho_w32(obj, st_off + 16u, L.stroff);
    macho_w32(obj, st_off + 20u, L.strsize);

    // ---- LC_DYSYMTAB ----
    uint dy_off = st_off + 24u;
    macho_w32(obj, dy_off + 0u, 0xBu);
    macho_w32(obj, dy_off + 4u, 80u);
    macho_w32(obj, dy_off + 8u, 0u);               // ilocalsym
    macho_w32(obj, dy_off + 12u, L.nlocal);
    macho_w32(obj, dy_off + 16u, L.nlocal);        // iextdefsym
    macho_w32(obj, dy_off + 20u, L.nextdef);
    macho_w32(obj, dy_off + 24u, L.nlocal + L.nextdef); // iundefsym
    macho_w32(obj, dy_off + 28u, L.nundef);
    for (uint i = 0u; i < 12u; i++) macho_w32(obj, dy_off + 32u + i * 4u, 0u);

    // ---- __text machine code ----
    uint fbase = tu.func_start;
    uint fend = fbase + tu.func_count;
    if (L.text_sect != 0u) {
        for (uint f = fbase; f < fend; f++) {
            uint w0 = func_word_off[f];
            uint nwords = func_word_off[f + 1u] - w0;
            uint dst = L.text_file_off + func_tu_text_off[f];
            for (uint k = 0u; k < nwords; k++) {
                macho_w32(obj, dst + k * 4u, code[w0 + k]);
            }
        }
    }

    // ---- __const ----
    if (L.const_sect != 0u) {
        for (uint i = 0u; i < L.const_size; i++) {
            obj[L.const_file_off + i] = const_blob[tu.const_off + i];
        }
    }

    // ---- __data ----
    if (L.data_sect != 0u) {
        for (uint i = 0u; i < L.data_size; i++) {
            obj[L.data_file_off + i] = data_blob[tu.data_off + i];
        }
        // Apply data pointer relocation addends into their 8-byte slots.
        for (uint i = 0u; i < tu.data_reloc_count; i++) {
            ObjDataRelocInput dr = drelocs[tu.data_reloc_start + i];
            if (dr.data_off + 8u <= L.data_size) {
                uint slot = L.data_file_off + dr.data_off;
                ulong v = macho_r64(obj, slot);
                v += (ulong)(long)dr.addend;
                macho_w64(obj, slot, v);
            }
        }
    }

    // ---- __text relocation_info[] ----
    if (L.text_nreloc > 0u) {
        uint ridx = 0u;
        for (uint f = fbase; f < fend; f++) {
            uint foff = func_tu_text_off[f];
            uint rs = func_rel_off[f];
            uint re = func_rel_off[f + 1u];
            for (uint r = rs; r < re; r++) {
                ObjCodeReloc cr = code_relocs[r];
                uint r_addr = foff + cr.code_byte_off;
                uint type = cr.reloc_type;
                uint info;
                if (type == ARM64_RELOC_ADDEND) {
                    info = ((uint)cr.addend & 0xFFFFFFu) |
                           (0u << 24) | (2u << 25) | (0u << 27) | (10u << 28);
                } else {
                    uint symnum = sym_remap[cr.sym_idx] & 0xFFFFFFu;
                    uint pcrel = (type == ARM64_RELOC_BRANCH26 ||
                                  type == ARM64_RELOC_PAGE21 ||
                                  type == ARM64_RELOC_GOT_LOAD_PAGE21) ? 1u : 0u;
                    info = symnum | (pcrel << 24) | (2u << 25) |
                           (1u << 27) | ((type & 15u) << 28);
                }
                macho_write_reloc(obj, L.text_reloff + ridx * 8u, r_addr, info);
                ridx++;
            }
        }
    }

    // ---- __data relocation_info[] ----
    if (L.data_nreloc > 0u) {
        for (uint i = 0u; i < tu.data_reloc_count; i++) {
            ObjDataRelocInput dr = drelocs[tu.data_reloc_start + i];
            uint symnum = sym_remap[dr.sym_idx] & 0xFFFFFFu;
            uint info = symnum | (0u << 24) | (3u << 25) | (1u << 27) | (0u << 28);
            macho_write_reloc(obj, L.data_reloff + i * 8u, dr.data_off, info);
        }
    }

    // ---- nlist_64[] in Mach-O partition order: local, extdef, undef ----
    uint nidx = 0u;
    uint strcur = 1u;
    obj[L.stroff] = 0;
    uint sbase = tu.sym_start;
    uint send = sbase + tu.sym_count;
    for (uint grp = 0u; grp < 3u; grp++) {
        for (uint s = sbase; s < send; s++) {
            ObjSymInput sy = syms[s];
            if (macho_sym_group(sy) != grp) continue;

            uint strx = strcur;
            if (sy.add_underscore != 0u) obj[L.stroff + strcur++] = '_';
            for (uint k = 0u; k < sy.name_len; k++) {
                obj[L.stroff + strcur++] = sym_names[sy.name_off + k];
            }
            obj[L.stroff + strcur++] = 0;

            uchar ntype = 0u;
            uchar nsect = 0u;
            ulong nval = 0UL;
            if (grp == 2u) {
                ntype = 0x01u; // N_UNDF | N_EXT
                nsect = 0u;
                nval = 0UL;
            } else {
                ntype = (grp == 0u) ? 0x0Eu : 0x0Fu; // N_SECT or N_SECT|N_EXT
                uint base = 0u;
                uint off = 0u;
                if (sy.section == OBJ_SEC_TEXT) {
                    nsect = (uchar)L.text_sect;
                    base = L.text_vm;
                    off = (sy.func_idx != 0xFFFFFFFFu) ? func_tu_text_off[sy.func_idx] : sy.value;
                } else if (sy.section == OBJ_SEC_CONST) {
                    nsect = (uchar)L.const_sect;
                    base = L.const_vm;
                    off = sy.value;
                } else if (sy.section == OBJ_SEC_DATA) {
                    nsect = (uchar)L.data_sect;
                    base = L.data_vm;
                    off = sy.value;
                } else if (sy.section == OBJ_SEC_BSS) {
                    nsect = (uchar)L.bss_sect;
                    base = L.bss_vm;
                    off = sy.value;
                }
                nval = (ulong)(base + off);
            }
            uint noff = L.symoff + nidx * 16u;
            macho_w32(obj, noff, strx);
            obj[noff + 4u] = ntype;
            obj[noff + 5u] = nsect;
            macho_w16(obj, noff + 6u, (sy.is_weak != 0u) ? 0x0080u : 0u);
            macho_w64(obj, noff + 8u, nval);
            nidx++;
        }
    }
    // ---- hygiene: zero alignment gaps so reused obj_buf never leaks stale bytes ----
    uint z = hdr_end;
    if (L.text_sect != 0u) {
        z = L.text_file_off + L.text_size;
    }
    if (L.const_sect != 0u) {
        macho_zero_range(obj, z, L.const_file_off);
        z = L.const_file_off + L.const_size;
    }
    if (L.data_sect != 0u) {
        macho_zero_range(obj, z, L.data_file_off);
        z = L.data_file_off + L.data_size;
    }
    {
        uint z2 = macho_align8(z);
        macho_zero_range(obj, z, z2);
        z = z2;
    }
    if (L.text_nreloc > 0u) z += L.text_nreloc * 8u;
    if (L.data_nreloc > 0u) z += L.data_nreloc * 8u;
    {
        uint z2 = macho_align8(z);
        macho_zero_range(obj, z, z2);
    }

    (void)macho_align4;
    (void)macho_w8;
    (void)macho_wstr;
}
