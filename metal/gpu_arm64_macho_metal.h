#pragma once

#include "arm64_types_metal.h"
#include "common_metal.h"

#include <vector>
#include <string>
#include <string.h>

// ============================================================
// Host-side input container for GPU ARM64 lowering + Mach-O emitter
// ============================================================
struct GpuArm64Input {
    std::vector<Arm64IrOp> ops;
    std::vector<ObjSymInput> syms;
    std::vector<uint8_t> sym_names;
    std::vector<ObjFuncInput> funcs;
    std::vector<ObjTuInput> tus;
    std::vector<uint8_t> const_blob;
    std::vector<uint8_t> data_blob;
    std::vector<ObjDataRelocInput> data_relocs;
};

inline Arm64IrOp arm64_mkop(uint8_t op, uint8_t r1 = 0, uint8_t r2 = 0,
                            uint8_t r3 = 0, uint32_t aux = 0, uint64_t imm = 0)
{
    Arm64IrOp o;
    o.op = op;
    o.r1 = r1;
    o.r2 = r2;
    o.r3 = r3;
    o.aux = aux;
    o.imm = imm;
    return o;
}

// Convenience builder for assembling a GpuArm64Input.
struct GpuArm64Builder {
    GpuArm64Input in;
    uint32_t tu_sym_start = 0;
    uint32_t tu_func_start = 0;
    uint32_t tu_const_start = 0;
    uint32_t tu_data_start = 0;
    uint32_t tu_drel_start = 0;
    uint8_t  tu_const_align_p2 = 0;
    uint8_t  tu_data_align_p2 = 0;
    uint8_t  tu_bss_align_p2 = 0;
    bool tu_open = false;

    static uint8_t align_to_p2(uint32_t a) {
        if (a <= 1u) return 0;
        uint8_t p = 0;
        uint32_t v = 1u;
        while (v < a && p < 31u) { v <<= 1; p++; }
        if (p > 12u) p = 12u; // host-validated max 4096-byte section align
        return p;
    }

    void begin_tu() {
        tu_open = true;
        tu_sym_start = (uint32_t)in.syms.size();
        tu_func_start = (uint32_t)in.funcs.size();
        tu_const_start = (uint32_t)in.const_blob.size();
        tu_data_start = (uint32_t)in.data_blob.size();
        tu_drel_start = (uint32_t)in.data_relocs.size();
        tu_const_align_p2 = 0;
        tu_data_align_p2 = 0;
        tu_bss_align_p2 = 0;
    }

    void set_section_aligns(uint32_t const_al, uint32_t data_al, uint32_t bss_al) {
        tu_const_align_p2 = align_to_p2(const_al);
        tu_data_align_p2 = align_to_p2(data_al);
        tu_bss_align_p2 = align_to_p2(bss_al);
    }

    uint32_t cur_tu_id() const { return (uint32_t)in.tus.size(); }

    uint32_t add_sym(const char* name, uint8_t section, uint8_t linkage,
                     bool underscore, uint32_t value = 0)
    {
        ObjSymInput s;
        s.name_off = (uint32_t)in.sym_names.size();
        size_t nl = strlen(name);
        s.name_len = (uint32_t)nl;
        in.sym_names.insert(in.sym_names.end(),
                            (const uint8_t*)name, (const uint8_t*)name + nl);
        s.func_idx = UINT32_MAX;
        s.value = value;
        s.section = section;
        s.linkage = linkage;
        s.add_underscore = underscore ? 1 : 0;
        s.is_weak = 0;
        in.syms.push_back(s);
        return (uint32_t)in.syms.size() - 1;
    }

    uint32_t add_func(uint32_t sym_idx, uint32_t num_labels,
                      const std::vector<Arm64IrOp>& ops)
    {
        ObjFuncInput f;
        f.tu_id = cur_tu_id();
        f.sym_idx = sym_idx;
        f.ir_start = (uint32_t)in.ops.size();
        f.ir_count = (uint32_t)ops.size();
        f.num_labels = num_labels;
        in.ops.insert(in.ops.end(), ops.begin(), ops.end());
        in.funcs.push_back(f);
        uint32_t fi = (uint32_t)in.funcs.size() - 1;
        if (sym_idx < (uint32_t)in.syms.size()) in.syms[sym_idx].func_idx = fi;
        return fi;
    }

    // Registers a function whose IR ops already live in an external buffer
    // (e.g. the GPU codegen arena) at [ir_start, ir_start + ir_count).
    uint32_t add_func_external(uint32_t sym_idx, uint32_t num_labels,
                               uint32_t ir_start, uint32_t ir_count)
    {
        ObjFuncInput f;
        f.tu_id = cur_tu_id();
        f.sym_idx = sym_idx;
        f.ir_start = ir_start;
        f.ir_count = ir_count;
        f.num_labels = num_labels;
        in.funcs.push_back(f);
        uint32_t fi = (uint32_t)in.funcs.size() - 1;
        if (sym_idx < (uint32_t)in.syms.size()) in.syms[sym_idx].func_idx = fi;
        return fi;
    }

    uint32_t add_const_bytes(const void* data, uint32_t len) {
        uint32_t off = (uint32_t)(in.const_blob.size() - tu_const_start);
        const uint8_t* p = (const uint8_t*)data;
        in.const_blob.insert(in.const_blob.end(), p, p + len);
        return off;
    }

    uint32_t add_const_string(const char* s) {
        return add_const_bytes(s, (uint32_t)strlen(s) + 1u);
    }

    uint32_t align_data(uint32_t align = 8u) {
        if (align == 0u) align = 1u;
        uint32_t rel = (uint32_t)(in.data_blob.size() - tu_data_start);
        while ((rel % align) != 0u) {
            in.data_blob.push_back(0);
            rel++;
        }
        return rel;
    }

    uint32_t add_data_bytes(const void* data, uint32_t len, uint32_t align = 8u) {
        uint32_t off = align_data(align);
        const uint8_t* p = (const uint8_t*)data;
        in.data_blob.insert(in.data_blob.end(), p, p + len);
        return off;
    }

    uint32_t add_data_u64(uint64_t v) {
        return add_data_bytes(&v, 8u);
    }

    uint32_t add_data_u32(uint32_t v) {
        uint32_t pair[2] = { v, 0u };
        return add_data_bytes(pair, 8u);
    }

    uint32_t add_data_reloc(uint32_t data_off, uint32_t sym_idx, int32_t addend = 0) {
        ObjDataRelocInput d;
        d.tu_id = cur_tu_id();
        d.data_off = data_off;
        d.sym_idx = sym_idx;
        d.addend = addend;
        in.data_relocs.push_back(d);
        return (uint32_t)in.data_relocs.size() - 1;
    }

    uint32_t end_tu(uint32_t bss_size) {
        ObjTuInput t;
        t.sym_start = tu_sym_start;
        t.sym_count = (uint32_t)in.syms.size() - tu_sym_start;
        t.func_start = tu_func_start;
        t.func_count = (uint32_t)in.funcs.size() - tu_func_start;
        t.const_off = tu_const_start;
        t.const_len = (uint32_t)in.const_blob.size() - tu_const_start;
        t.data_off = tu_data_start;
        t.data_len = (uint32_t)in.data_blob.size() - tu_data_start;
        t.bss_size = bss_size;
        t.data_reloc_start = tu_drel_start;
        t.data_reloc_count = (uint32_t)in.data_relocs.size() - tu_drel_start;
        t.const_align_p2 = tu_const_align_p2;
        t.data_align_p2 = tu_data_align_p2;
        t.bss_align_p2 = tu_bss_align_p2;
        t._pad = 0;
        in.tus.push_back(t);
        tu_open = false;
        return (uint32_t)in.tus.size() - 1;
    }
};

// ============================================================
// Unified-memory output (zero D2H copy)
// ============================================================
#ifdef __OBJC__

struct MetalMachoOutput {
    MetalMachoOutput() = default;
    ~MetalMachoOutput() {
        code.release();
        code_relocs.release();
        label_offs.release();
        word_offsets.release();
        reloc_offsets.release();
        obj_buf.release();
        obj_sizes.release();
        obj_offsets.release();
        tu_layouts.release();
    }
    MetalMachoOutput(const MetalMachoOutput&) = delete;
    MetalMachoOutput& operator=(const MetalMachoOutput&) = delete;

    MetalBuffer code;           // uint32_t AArch64 machine words
    MetalBuffer code_relocs;    // ObjCodeReloc[]
    MetalBuffer label_offs;     // uint32_t per-label word offsets
    MetalBuffer word_offsets;   // uint32_t[num_funcs+1]
    MetalBuffer reloc_offsets;  // uint32_t[num_funcs+1]

    MetalBuffer obj_buf;        // concatenated Mach-O .o bytes
    MetalBuffer obj_sizes;      // uint32_t[num_tus+1]
    MetalBuffer obj_offsets;    // uint32_t[num_tus+1]
    MetalBuffer tu_layouts;     // MachoTuLayout[num_tus]

    uint32_t num_tus = 0;
    uint32_t num_funcs = 0;
    uint32_t num_syms = 0;
    uint32_t total_code_words = 0;
    uint32_t total_code_relocs = 0;
    uint32_t total_label_count = 0;
    uint32_t total_obj_bytes = 0;

    // Optional per-TU merged object bytes (populated only when a TU uses inline/file-scope asm).
    std::vector<std::vector<uint8_t>> override_objs;
    // Optional per-TU failure mask (populated only when GPUCC_BEST_EFFORT is enabled).
    std::vector<uint8_t> failed_tus;

    const uint8_t* obj_ptr(uint32_t tu) const {
        if (tu < (uint32_t)override_objs.size() && !override_objs[tu].empty()) {
            return override_objs[tu].data();
        }
        const uint32_t* offs = obj_offsets.ptr<uint32_t>();
        const uint8_t* base = (const uint8_t*)obj_buf.raw();
        return base + offs[tu];
    }
    uint32_t obj_size(uint32_t tu) const {
        if (tu < (uint32_t)override_objs.size() && !override_objs[tu].empty()) {
            return (uint32_t)override_objs[tu].size();
        }
        const uint32_t* offs = obj_offsets.ptr<uint32_t>();
        return offs[tu + 1u] - offs[tu];
    }
};

// Full GPU pipeline: parallel ARM64 lowering (2-pass) + parallel Mach-O emission.
// Returns false (and sets *out_error when provided) if validation or GPU-side
// consistency checks fail. Timings (optional): lowering GPU ms, Mach-O
// layout+emit GPU ms, end-to-end wall ms.
bool run_gpu_arm64_macho_metal(
    const GpuArm64Input& in,
    MetalMachoOutput& out,
    double* out_lower_gpu_ms = nullptr,
    double* out_macho_gpu_ms = nullptr,
    double* out_wall_ms = nullptr,
    std::string* out_error = nullptr,
    bool emit_elf64 = false);

// Zero-copy variant: when external_ops_buf != nil, ops are read directly from
// that unified-memory MTLBuffer (in-place remapped by k_cg_remap_ops_metal)
// instead of copying in.ops. ObjFuncInput.ir_start/ir_count index directly
// into external_ops_buf and may be non-contiguous across jobs.
bool run_gpu_arm64_macho_metal_direct(
    const GpuArm64Input& in,
    id<MTLBuffer> external_ops_buf,
    uint32_t external_ops_count,
    bool skip_ops_host_validation,
    MetalMachoOutput& out,
    double* out_lower_gpu_ms = nullptr,
    double* out_macho_gpu_ms = nullptr,
    double* out_wall_ms = nullptr,
    std::string* out_error = nullptr,
    bool emit_elf64 = false);

// Writes the tu_idx-th generated Mach-O object file to disk.
bool write_macho_file(const MetalMachoOutput& out, uint32_t tu_idx, const std::string& path);

#endif // __OBJC__
