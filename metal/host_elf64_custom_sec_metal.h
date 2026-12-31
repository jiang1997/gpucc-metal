#pragma once

#include "arm64_types_metal.h"
#include "decl_types_metal.h"
#include "gpu_arm64_macho_metal.h"
#include "gpu_decl_pass_metal.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================
// Host ELF64 (EM_AARCH64) Emitter with Custom Sections Support
// ============================================================
// Only invoked for ELF64 TUs that actually use __attribute__((section("...")))
// on at least one defined function or global variable (ZERO overhead for normal
// TUs, which use gpu_elf64.metal directly on the GPU).

static inline std::string elf_custom_sec_name(
    const MetalDeclOutput& decl, uint32_t tu,
    const MetalTokenStreamSoA& ts, const SymRec& sr)
{
    if (sr.sec_name_len == 0u) return std::string();
    if ((sr.sec_name_off & 0x80000000u) != 0u) {
        uint32_t off = sr.sec_name_off & 0x7FFFFFFFu;
        const DeclTuSlice& sl = decl.slice(tu);
        if ((uint64_t)off + sr.sec_name_len <= (uint64_t)sl.synth_size) {
            return std::string((const char*)(decl.tu_synth(tu) + off), sr.sec_name_len);
        }
        return std::string();
    }
    if ((uint64_t)sr.sec_name_off + sr.sec_name_len <= (uint64_t)ts.src_size) {
        return std::string(ts.d_src + sr.sec_name_off, sr.sec_name_len);
    }
    return std::string();
}

static inline bool elf_tu_has_custom_sections(
    const MetalDeclOutput& decl, uint32_t tu, const MetalTokenStreamSoA& ts)
{
    const DeclTuSlice& sl = decl.slice(tu);
    const SymRec* syms = decl.tu_syms(tu);
    for (uint32_t i = 0; i < sl.num_syms; i++) {
        const SymRec& s = syms[i];
        if (s.is_defined == 0u || s.sec_name_len == 0u) continue;
        std::string nm = elf_custom_sec_name(decl, tu, ts, s);
        if (!nm.empty() && nm != ".text" && nm != ".rodata" && nm != ".data" && nm != ".bss") {
            return true;
        }
    }
    return false;
}

static inline bool elf_emit_tu_with_custom_sections(
    const GpuArm64Input& in,
    const MetalMachoOutput& gpu_out,
    const MetalDeclOutput& decl,
    const MetalTokenStreamSoA& ts,
    uint32_t tu,
    const std::vector<uint32_t>& decl_to_builder_sym,
    std::vector<uint8_t>& out_obj,
    std::string& out_error)
{
    const ObjTuInput& otu = in.tus[tu];
    const DeclTuSlice& dsl = decl.slice(tu);
    const SymRec* dsyms = decl.tu_syms(tu);
    const TypeRec* dtypes = decl.tu_types(tu);

    const uint32_t* word_offs = gpu_out.word_offsets.ptr<uint32_t>();
    const uint32_t* rel_offs  = gpu_out.reloc_offsets.ptr<uint32_t>();
    const uint32_t* code_words = gpu_out.code.ptr<uint32_t>();
    const ObjCodeReloc* code_relocs = gpu_out.code_relocs.ptr<ObjCodeReloc>();

    // Map builder symbol index -> custom section name + decl metadata
    const uint32_t sbase = otu.sym_start;
    const uint32_t scount = otu.sym_count;
    std::vector<std::string> sym_custom_sec(scount);
    std::vector<uint32_t> sym_obj_size(scount, 0u);
    std::vector<uint32_t> sym_obj_align(scount, 8u);
    for (uint32_t di = 0; di < dsl.num_syms; di++) {
        uint32_t bs = decl_to_builder_sym[di];
        if (bs == UINT32_MAX || bs < sbase || bs >= sbase + scount) continue;
        uint32_t li = bs - sbase;
        const SymRec& ds = dsyms[di];
        if (ds.sec_name_len != 0u) {
            sym_custom_sec[li] = elf_custom_sec_name(decl, tu, ts, ds);
        }
        if (ds.type_id < dsl.num_types) {
            sym_obj_size[li] = dtypes[ds.type_id].size;
            uint32_t al = ds.align ? (uint32_t)ds.align : (uint32_t)dtypes[ds.type_id].align;
            if (al < 1u) al = 1u;
            sym_obj_align[li] = al;
        }
    }

    struct ElfRelaRec {
        uint64_t r_offset;
        uint32_t builder_sym;
        uint32_t r_type;
        int64_t  r_addend;
    };
    struct ElfSecBuf {
        std::string name;
        uint32_t sh_type = 1u;     // SHT_PROGBITS (1) or SHT_NOBITS (8)
        uint64_t sh_flags = 2ULL;  // SHF_ALLOC
        uint64_t sh_align = 8ULL;
        std::vector<uint8_t> bytes;
        uint64_t nobits_size = 0ULL;
        std::vector<ElfRelaRec> relas;
        uint32_t sh_idx = 0u;
        uint32_t rela_sh_idx = 0u;
        uint32_t name_off = 0u;
        uint32_t rela_name_off = 0u;
        uint64_t file_off = 0ULL;
        uint64_t rela_file_off = 0ULL;
    };

    std::vector<ElfSecBuf> secs;
    std::unordered_map<std::string, uint32_t> sec_map;
    auto get_or_add_sec = [&](const std::string& name, uint32_t sh_type,
                              uint64_t sh_flags, uint64_t align) -> uint32_t {
        auto it = sec_map.find(name);
        if (it != sec_map.end()) {
            ElfSecBuf& sb = secs[it->second];
            if (align > sb.sh_align) sb.sh_align = align;
            sb.sh_flags |= sh_flags;
            if (sh_type == 1u) sb.sh_type = 1u; // PROGBITS wins over NOBITS
            return it->second;
        }
        uint32_t idx = (uint32_t)secs.size();
        ElfSecBuf sb;
        sb.name = name;
        sb.sh_type = sh_type;
        sb.sh_flags = sh_flags;
        sb.sh_align = align < 1ULL ? 1ULL : align;
        secs.push_back(std::move(sb));
        sec_map[name] = idx;
        return idx;
    };

    auto align_up_u64 = [](uint64_t v, uint64_t a) -> uint64_t {
        if (a <= 1ULL) return v;
        return (v + (a - 1ULL)) & ~(a - 1ULL);
    };

    // Per-builder-symbol final (sec_vec_idx, offset_in_sec, size)
    std::vector<int32_t> sym_sec_vidx(scount, -1);
    std::vector<uint64_t> sym_final_val(scount, 0ULL);
    std::vector<uint64_t> sym_final_sz(scount, 0ULL);

    // 1. Place default .rodata / .data / .bss blobs first (for non-custom symbols)
    int32_t def_ro_vidx = -1, def_data_vidx = -1, def_bss_vidx = -1;
    uint64_t const_al = 1ULL << (otu.const_align_p2 < 3u ? 3u : otu.const_align_p2);
    uint64_t data_al  = 1ULL << (otu.data_align_p2 < 3u ? 3u : otu.data_align_p2);
    uint64_t bss_al   = 1ULL << (otu.bss_align_p2 < 3u ? 3u : otu.bss_align_p2);
    if (otu.const_len > 0u) {
        def_ro_vidx = (int32_t)get_or_add_sec(".rodata", 1u, 0x2ULL, const_al);
        secs[def_ro_vidx].bytes.assign(
            in.const_blob.data() + otu.const_off,
            in.const_blob.data() + otu.const_off + otu.const_len);
    }
    if (otu.data_len > 0u) {
        def_data_vidx = (int32_t)get_or_add_sec(".data", 1u, 0x3ULL, data_al);
        secs[def_data_vidx].bytes.assign(
            in.data_blob.data() + otu.data_off,
            in.data_blob.data() + otu.data_off + otu.data_len);
    }
    if (otu.bss_size > 0u) {
        def_bss_vidx = (int32_t)get_or_add_sec(".bss", 8u, 0x3ULL, bss_al);
        secs[def_bss_vidx].nobits_size = otu.bss_size;
    }

    // 2. Place functions into their target section (.text or custom e.g. .init.text)
    const uint32_t fbase = otu.func_start;
    const uint32_t fend  = fbase + otu.func_count;
    std::vector<int32_t> func_sec_vidx(otu.func_count, -1);
    std::vector<uint64_t> func_sec_off(otu.func_count, 0ULL);
    std::vector<uint64_t> func_byte_sz(otu.func_count, 0ULL);

    for (uint32_t f = fbase; f < fend; f++) {
        const ObjFuncInput& fn = in.funcs[f];
        uint32_t li = fn.sym_idx - sbase;
        std::string sname = sym_custom_sec[li].empty() ? ".text" : sym_custom_sec[li];
        uint32_t sv = get_or_add_sec(sname, 1u, 0x6ULL, 4ULL); // SHF_ALLOC | SHF_EXECINSTR
        ElfSecBuf& sb = secs[sv];
        while ((sb.bytes.size() & 3u) != 0u) sb.bytes.push_back(0u);
        uint64_t foff = sb.bytes.size();
        uint32_t w0 = word_offs[f], w1 = word_offs[f + 1u];
        uint64_t fbytes = (uint64_t)(w1 - w0) * 4ULL;
        sb.bytes.resize((size_t)(foff + fbytes));
        for (uint32_t w = w0; w < w1; w++) {
            uint32_t word = code_words[w];
            size_t o = (size_t)foff + (size_t)(w - w0) * 4u;
            sb.bytes[o + 0] = (uint8_t)(word & 0xFFu);
            sb.bytes[o + 1] = (uint8_t)((word >> 8) & 0xFFu);
            sb.bytes[o + 2] = (uint8_t)((word >> 16) & 0xFFu);
            sb.bytes[o + 3] = (uint8_t)((word >> 24) & 0xFFu);
        }
        // Emit function code relocations into sb.relas
        uint32_t r0 = rel_offs[f], r1 = rel_offs[f + 1u];
        for (uint32_t r = r0; r < r1; r++) {
            const ObjCodeReloc& cr = code_relocs[r];
            if (cr.reloc_type == ARM64_RELOC_ADDEND) continue;
            uint32_t etype = 283u; // R_AARCH64_CALL26
            if (cr.reloc_type == ARM64_RELOC_BRANCH26) etype = 283u;
            else if (cr.reloc_type == ARM64_RELOC_PAGE21) etype = 275u;
            else if (cr.reloc_type == ARM64_RELOC_PAGEOFF12) etype = 277u;
            else if (cr.reloc_type == ARM64_RELOC_GOT_LOAD_PAGE21) etype = 311u;
            else if (cr.reloc_type == ARM64_RELOC_GOT_LOAD_PAGEOFF12) etype = 312u;
            sb.relas.push_back(ElfRelaRec{ foff + cr.code_byte_off, cr.sym_idx, etype, (int64_t)cr.addend });
        }
        uint32_t fl = f - fbase;
        func_sec_vidx[fl] = (int32_t)sv;
        func_sec_off[fl] = foff;
        func_byte_sz[fl] = fbytes;
    }

    // 3. Place global data/const/bss symbols; relocate custom-section data relocs
    const uint32_t d0 = otu.data_reloc_start;
    const uint32_t d1 = d0 + otu.data_reloc_count;
    std::vector<uint8_t> drel_moved(otu.data_reloc_count, 0u);

    auto read_le64 = [](const uint8_t* p) -> uint64_t {
        uint64_t v = 0;
        for (int i = 0; i < 8; i++) v |= ((uint64_t)p[i] << (i * 8));
        return v;
    };

    for (uint32_t li = 0; li < scount; li++) {
        const ObjSymInput& sy = in.syms[sbase + li];
        if (sy.section == OBJ_SEC_UNDEF) continue;
        if (sy.section == OBJ_SEC_TEXT) {
            if (sy.func_idx != UINT32_MAX && sy.func_idx >= fbase && sy.func_idx < fend) {
                uint32_t fl = sy.func_idx - fbase;
                sym_sec_vidx[li] = func_sec_vidx[fl];
                sym_final_val[li] = func_sec_off[fl];
                sym_final_sz[li] = func_byte_sz[fl];
            } else {
                // Non-function text symbol fallback
                uint32_t sv = get_or_add_sec(".text", 1u, 0x6ULL, 4ULL);
                sym_sec_vidx[li] = (int32_t)sv;
                sym_final_val[li] = sy.value;
            }
            continue;
        }
        const std::string& cname = sym_custom_sec[li];
        bool is_custom = !cname.empty() && cname != ".rodata" && cname != ".data" && cname != ".bss";
        if (!is_custom) {
            if (sy.section == OBJ_SEC_CONST) sym_sec_vidx[li] = def_ro_vidx;
            else if (sy.section == OBJ_SEC_DATA) sym_sec_vidx[li] = def_data_vidx;
            else if (sy.section == OBJ_SEC_BSS) sym_sec_vidx[li] = def_bss_vidx;
            sym_final_val[li] = sy.value;
            sym_final_sz[li] = sym_obj_size[li];
            continue;
        }
        // Custom section for data/const/bss object
        uint32_t sz = sym_obj_size[li];
        if (sz == 0u) sz = 1u;
        uint64_t al = sym_obj_align[li] < 1u ? 1ULL : (uint64_t)sym_obj_align[li];
        bool is_ro_sec = (cname.rfind(".rodata", 0) == 0 || cname.rfind(".initcall", 0) == 0 ||
                          cname.rfind("___ksymtab", 0) == 0);
        bool is_bss_sec = (sy.section == OBJ_SEC_BSS && cname.rfind(".bss", 0) == 0);
        uint32_t stype = is_bss_sec ? 8u : 1u; // PROGBITS for non-.bss custom sections (e.g. .init.data)
        uint64_t sflags = is_ro_sec ? 0x2ULL : 0x3ULL; // SHF_ALLOC [| SHF_WRITE]
        uint32_t sv = get_or_add_sec(cname, stype, sflags, al);
        ElfSecBuf& sb = secs[sv];
        if (is_bss_sec && sb.sh_type == 8u) {
            uint64_t off = align_up_u64(sb.nobits_size, al);
            sb.nobits_size = off + sz;
            sym_sec_vidx[li] = (int32_t)sv;
            sym_final_val[li] = off;
            sym_final_sz[li] = sz;
        } else {
            uint64_t off = align_up_u64(sb.bytes.size(), al);
            sb.bytes.resize((size_t)(off + sz), 0u);
            if (sy.section == OBJ_SEC_DATA && (uint64_t)sy.value + sz <= (uint64_t)otu.data_len) {
                memcpy(sb.bytes.data() + off, in.data_blob.data() + otu.data_off + sy.value, sz);
                // Move any data relocs falling inside this object into sb.relas
                for (uint32_t d = d0; d < d1; d++) {
                    const ObjDataRelocInput& dr = in.data_relocs[d];
                    if (dr.data_off >= sy.value && dr.data_off + 8u <= sy.value + sz) {
                        drel_moved[d - d0] = 1u;
                        uint64_t rel_off = off + (dr.data_off - sy.value);
                        uint64_t in_place = read_le64(in.data_blob.data() + otu.data_off + dr.data_off);
                        memset(sb.bytes.data() + rel_off, 0, 8);
                        int64_t total_add = (int64_t)in_place + (int64_t)dr.addend;
                        sb.relas.push_back(ElfRelaRec{ rel_off, dr.sym_idx, 257u, total_add }); // R_AARCH64_ABS64
                    }
                }
            } else if (sy.section == OBJ_SEC_CONST && (uint64_t)sy.value + sz <= (uint64_t)otu.const_len) {
                memcpy(sb.bytes.data() + off, in.const_blob.data() + otu.const_off + sy.value, sz);
            }
            sym_sec_vidx[li] = (int32_t)sv;
            sym_final_val[li] = off;
            sym_final_sz[li] = sz;
        }
    }

    // Remaining non-custom data relocations go into default .data's relas
    if (def_data_vidx >= 0) {
        ElfSecBuf& db = secs[def_data_vidx];
        for (uint32_t d = d0; d < d1; d++) {
            if (drel_moved[d - d0]) continue;
            const ObjDataRelocInput& dr = in.data_relocs[d];
            uint64_t in_place = read_le64(in.data_blob.data() + otu.data_off + dr.data_off);
            memset(db.bytes.data() + dr.data_off, 0, 8);
            int64_t total_add = (int64_t)in_place + (int64_t)dr.addend;
            db.relas.push_back(ElfRelaRec{ dr.data_off, dr.sym_idx, 257u, total_add });
        }
    }

    // Re-sync alias symbols whose target landed in a custom section
    for (int pass = 0; pass < 8; pass++) {
        for (uint32_t di = 0; di < dsl.num_syms; di++) {
            const SymRec& ds = dsyms[di];
            if (ds.is_alias == 0u || ds.asm_name_len == 0u) continue;
            uint32_t dbs = decl_to_builder_sym[di];
            if (dbs == UINT32_MAX || dbs < sbase || dbs >= sbase + scount) continue;
            std::string tname(ts.d_src + ds.asm_name_off, ds.asm_name_len);
            for (uint32_t ti = 0; ti < dsl.num_syms; ti++) {
                if (ti == di || decl_to_builder_sym[ti] == UINT32_MAX) continue;
                const SymRec& ts_rec = dsyms[ti];
                if (ts_rec.is_synth_name == 0u && ts_rec.name_len == tname.size() &&
                    memcmp(ts.d_src + ts_rec.name_off, tname.data(), tname.size()) == 0) {
                    uint32_t tbs = decl_to_builder_sym[ti];
                    if (tbs >= sbase && tbs < sbase + scount) {
                        uint32_t dl = dbs - sbase, tl = tbs - sbase;
                        if (sym_sec_vidx[tl] >= 0) {
                            sym_sec_vidx[dl] = sym_sec_vidx[tl];
                            sym_final_val[dl] = sym_final_val[tl];
                            sym_final_sz[dl] = sym_final_sz[tl];
                        }
                    }
                    break;
                }
            }
        }
    }

    // 4. Build ELF64 section indices, .shstrtab, .symtab, .strtab
    std::string shstrtab;
    shstrtab.push_back('\0');
    auto add_shstr = [&](const std::string& s) -> uint32_t {
        uint32_t o = (uint32_t)shstrtab.size();
        shstrtab += s;
        shstrtab.push_back('\0');
        return o;
    };

    uint32_t next_sh = 1u; // 0 is SHT_NULL
    for (auto& sb : secs) {
        sb.sh_idx = next_sh++;
        sb.name_off = add_shstr(sb.name);
    }
    uint32_t sh_symtab = next_sh++;
    uint32_t symtab_name_off = add_shstr(".symtab");
    uint32_t sh_strtab = next_sh++;
    uint32_t strtab_name_off = add_shstr(".strtab");
    uint32_t sh_shstrtab = next_sh++;
    uint32_t shstrtab_name_off = add_shstr(".shstrtab");
    for (auto& sb : secs) {
        if (!sb.relas.empty()) {
            sb.rela_sh_idx = next_sh++;
            sb.rela_name_off = add_shstr(".rela" + sb.name);
        }
    }
    uint32_t total_sh = next_sh;

    // Order symbols: STN_UNDEF (0), then locals, then globals/weak/undef
    auto is_local_sym = [](const ObjSymInput& sy) -> bool {
        return sy.section != OBJ_SEC_UNDEF && sy.linkage == OBJ_LINK_LOCAL;
    };
    std::vector<uint32_t> sym_remap(scount, 0u);
    uint32_t nlocal = 0u;
    for (uint32_t li = 0; li < scount; li++) {
        if (is_local_sym(in.syms[sbase + li])) nlocal++;
    }
    uint32_t loc_i = 1u, glb_i = 1u + nlocal;
    for (uint32_t li = 0; li < scount; li++) {
        sym_remap[li] = is_local_sym(in.syms[sbase + li]) ? loc_i++ : glb_i++;
    }

    std::string strtab;
    strtab.push_back('\0');
    std::vector<uint32_t> sym_name_offs(scount, 0u);
    for (uint32_t li = 0; li < scount; li++) {
        const ObjSymInput& sy = in.syms[sbase + li];
        sym_name_offs[li] = (uint32_t)strtab.size();
        if (sy.add_underscore) strtab.push_back('_');
        strtab.append((const char*)(in.sym_names.data() + sy.name_off), sy.name_len);
        strtab.push_back('\0');
    }

    // 5. Layout file offsets
    uint64_t pos = 64ULL; // Elf64_Ehdr
    for (auto& sb : secs) {
        if (sb.sh_type == 8u) {
            sb.file_off = pos;
        } else {
            pos = align_up_u64(pos, sb.sh_align);
            sb.file_off = pos;
            pos += sb.bytes.size();
        }
    }
    pos = align_up_u64(pos, 8ULL);
    uint64_t symtab_off = pos;
    pos += (uint64_t)(scount + 1u) * 24ULL;

    uint64_t strtab_off = pos;
    pos += strtab.size();

    uint64_t shstrtab_off = pos;
    pos += shstrtab.size();

    for (auto& sb : secs) {
        if (!sb.relas.empty()) {
            pos = align_up_u64(pos, 8ULL);
            sb.rela_file_off = pos;
            pos += (uint64_t)sb.relas.size() * 24ULL;
        }
    }
    pos = align_up_u64(pos, 8ULL);
    uint64_t shdr_off = pos;
    pos += (uint64_t)total_sh * 64ULL;

    out_obj.assign((size_t)pos, 0u);
    auto w8 = [&](uint64_t o, uint8_t v) { out_obj[(size_t)o] = v; };
    auto w16 = [&](uint64_t o, uint16_t v) {
        out_obj[(size_t)o] = (uint8_t)(v & 0xFFu);
        out_obj[(size_t)o + 1] = (uint8_t)((v >> 8) & 0xFFu);
    };
    auto w32 = [&](uint64_t o, uint32_t v) {
        for (int i = 0; i < 4; i++) out_obj[(size_t)o + i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
    };
    auto w64 = [&](uint64_t o, uint64_t v) {
        for (int i = 0; i < 8; i++) out_obj[(size_t)o + i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
    };

    // Elf64_Ehdr
    w8(0, 0x7Fu); w8(1, 'E'); w8(2, 'L'); w8(3, 'F');
    w8(4, 2u); w8(5, 1u); w8(6, 1u); w8(7, 0u);
    w16(16, 1u); w16(18, 183u); w32(20, 1u);
    w64(40, shdr_off);
    w16(52, 64u); w16(58, 64u); w16(60, (uint16_t)total_sh); w16(62, (uint16_t)sh_shstrtab);

    // Section data
    for (const auto& sb : secs) {
        if (sb.sh_type != 8u && !sb.bytes.empty()) {
            memcpy(out_obj.data() + sb.file_off, sb.bytes.data(), sb.bytes.size());
        }
    }

    // .symtab
    for (uint32_t li = 0; li < scount; li++) {
        const ObjSymInput& sy = in.syms[sbase + li];
        uint32_t esym = sym_remap[li];
        uint8_t bind = sy.is_weak ? 2u : (is_local_sym(sy) ? 0u : 1u);
        uint8_t stype = 0u;
        uint16_t shndx = 0u;
        if (sy.section != OBJ_SEC_UNDEF && sym_sec_vidx[li] >= 0) {
            shndx = (uint16_t)secs[sym_sec_vidx[li]].sh_idx;
            stype = (sy.section == OBJ_SEC_TEXT) ? 2u : 1u;
        }
        uint64_t so = symtab_off + (uint64_t)esym * 24ULL;
        w32(so + 0, sym_name_offs[li]);
        w8 (so + 4, (uint8_t)((bind << 4) | (stype & 0xFu)));
        w8 (so + 5, 0u);
        w16(so + 6, shndx);
        w64(so + 8, sym_final_val[li]);
        w64(so + 16, sym_final_sz[li]);
    }

    // .strtab & .shstrtab
    memcpy(out_obj.data() + strtab_off, strtab.data(), strtab.size());
    memcpy(out_obj.data() + shstrtab_off, shstrtab.data(), shstrtab.size());

    // .rela.*
    for (const auto& sb : secs) {
        if (sb.relas.empty()) continue;
        uint64_t ro = sb.rela_file_off;
        for (const auto& rr : sb.relas) {
            if (rr.builder_sym < sbase || rr.builder_sym >= sbase + scount) {
                out_error = "elf64 custom section: reloc sym out of TU range";
                return false;
            }
            uint32_t esym = sym_remap[rr.builder_sym - sbase];
            w64(ro + 0, rr.r_offset);
            w64(ro + 8, ((uint64_t)esym << 32) | (uint64_t)rr.r_type);
            w64(ro + 16, (uint64_t)rr.r_addend);
            ro += 24ULL;
        }
    }

    // Section headers
    auto write_shdr = [&](uint32_t idx, uint32_t name, uint32_t type, uint64_t flags,
                          uint64_t off, uint64_t size, uint32_t link, uint32_t info,
                          uint64_t align, uint64_t entsz) {
        uint64_t o = shdr_off + (uint64_t)idx * 64ULL;
        w32(o + 0, name); w32(o + 4, type); w64(o + 8, flags); w64(o + 16, 0ULL);
        w64(o + 24, off); w64(o + 32, size); w32(o + 40, link); w32(o + 44, info);
        w64(o + 48, align); w64(o + 56, entsz);
    };
    for (const auto& sb : secs) {
        uint64_t sz = (sb.sh_type == 8u) ? sb.nobits_size : sb.bytes.size();
        write_shdr(sb.sh_idx, sb.name_off, sb.sh_type, sb.sh_flags,
                   sb.file_off, sz, 0u, 0u, sb.sh_align, 0ULL);
    }
    write_shdr(sh_symtab, symtab_name_off, 2u, 0ULL,
               symtab_off, (uint64_t)(scount + 1u) * 24ULL,
               sh_strtab, 1u + nlocal, 8ULL, 24ULL);
    write_shdr(sh_strtab, strtab_name_off, 3u, 0ULL,
               strtab_off, strtab.size(), 0u, 0u, 1ULL, 0ULL);
    write_shdr(sh_shstrtab, shstrtab_name_off, 3u, 0ULL,
               shstrtab_off, shstrtab.size(), 0u, 0u, 1ULL, 0ULL);
    for (const auto& sb : secs) {
        if (!sb.relas.empty()) {
            write_shdr(sb.rela_sh_idx, sb.rela_name_off, 4u, 0x40ULL,
                       sb.rela_file_off, (uint64_t)sb.relas.size() * 24ULL,
                       sh_symtab, sb.sh_idx, 8ULL, 24ULL);
        }
    }
    return true;
}
