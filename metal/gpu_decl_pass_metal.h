#pragma once

#include "decl_types_metal.h"
#include "common_metal.h"
#include "gpu_arm64_macho_metal.h"

#include <string>
#include <vector>
#include <stdint.h>

#ifdef __OBJC__

// ============================================================
// Host-side RAII output of the GPU C99 declaration pass (Phase 3B)
// ============================================================
struct MetalDeclOutput {
    MetalDeclOutput() = default;
    ~MetalDeclOutput() { release(); }
    MetalDeclOutput(const MetalDeclOutput&) = delete;
    MetalDeclOutput& operator=(const MetalDeclOutput&) = delete;

    // Resets observable counts/vectors while keeping all MTLBuffers alive for
    // reuse by the next run (avoids per-call unified-memory allocation/page faults).
    void reset_for_reuse() {
        num_tus = 0;
        max_type_cap = 0;
        total_types = 0;
        total_fields = 0;
        total_params = 0;
        total_syms = 0;
        total_rodata_bytes = 0;
        total_data_bytes = 0;
        total_data_relocs = 0;
        total_func_jobs = 0;
    }

    void release() {
        tu_slices.release();
        types.release();
        fields.release();
        params.release();
        syms.release();
        synth_names.release();
        rodata.release();
        data.release();
        data_relocs.release();
        func_jobs.release();
        agg_classes.release();
        sym_hash.release();
        tag_hash.release();
        num_tus = 0;
        max_type_cap = 0;
        total_types = 0;
        total_fields = 0;
        total_params = 0;
        total_syms = 0;
        total_rodata_bytes = 0;
        total_data_bytes = 0;
        total_data_relocs = 0;
        total_func_jobs = 0;
    }

    MetalBuffer tu_slices;    // DeclTuSlice[num_tus]
    MetalBuffer types;        // TypeRec[sum type caps]
    MetalBuffer fields;       // FieldRec[sum field caps]
    MetalBuffer params;       // FuncParamRec[sum param caps]
    MetalBuffer syms;         // SymRec[sum sym caps]
    MetalBuffer synth_names;  // uchar[sum synth caps]
    MetalBuffer rodata;       // uchar[sum rodata caps]
    MetalBuffer data;         // uchar[sum data caps]
    MetalBuffer data_relocs;  // DeclDataReloc[sum drel caps]
    MetalBuffer func_jobs;    // FuncJob[sum job caps]
    MetalBuffer agg_classes;  // Arm64AggClass[sum type caps]
    MetalBuffer sym_hash;     // int32_t[sum hash caps]
    MetalBuffer tag_hash;     // int32_t[sum hash caps]

    uint32_t num_tus = 0;
    uint32_t max_type_cap = 0;
    uint32_t total_types = 0;
    uint32_t total_fields = 0;
    uint32_t total_params = 0;
    uint32_t total_syms = 0;
    uint32_t total_rodata_bytes = 0;
    uint32_t total_data_bytes = 0;
    uint32_t total_data_relocs = 0;
    uint32_t total_func_jobs = 0;

    const DeclTuSlice& slice(uint32_t tu) const {
        return tu_slices.ptr<DeclTuSlice>()[tu];
    }
    const TypeRec* tu_types(uint32_t tu) const {
        return types.ptr<TypeRec>() + slice(tu).type_base;
    }
    const FieldRec* tu_fields(uint32_t tu) const {
        return fields.ptr<FieldRec>() + slice(tu).field_base;
    }
    const FuncParamRec* tu_params(uint32_t tu) const {
        return params.ptr<FuncParamRec>() + slice(tu).param_base;
    }
    const SymRec* tu_syms(uint32_t tu) const {
        return syms.ptr<SymRec>() + slice(tu).sym_base;
    }
    const uint8_t* tu_synth(uint32_t tu) const {
        return synth_names.ptr<uint8_t>() + slice(tu).synth_base;
    }
    const uint8_t* tu_rodata(uint32_t tu) const {
        return rodata.ptr<uint8_t>() + slice(tu).rodata_base;
    }
    const uint8_t* tu_data(uint32_t tu) const {
        return data.ptr<uint8_t>() + slice(tu).data_base;
    }
    const DeclDataReloc* tu_drelocs(uint32_t tu) const {
        return data_relocs.ptr<DeclDataReloc>() + slice(tu).drel_base;
    }
    const FuncJob* tu_jobs(uint32_t tu) const {
        return func_jobs.ptr<FuncJob>() + slice(tu).job_base;
    }
    const Arm64AggClass* tu_agg(uint32_t tu) const {
        return agg_classes.ptr<Arm64AggClass>() + slice(tu).type_base;
    }

    std::string sym_name(const MetalTokenStreamSoA& ts, uint32_t tu, const SymRec& sym) const {
        if (sym.is_synth_name != 0u) {
            const uint8_t* s = tu_synth(tu) + sym.name_off;
            return std::string((const char*)s, (size_t)sym.name_len);
        }
        return std::string(ts.d_src + sym.name_off, (size_t)sym.name_len);
    }
};

// Runs k_decl_pass_metal (1 thread per TU) and k_classify_types_metal.
bool run_gpu_decl_pass_metal(
    const MetalTokenStreamSoA& ts,
    id<MTLBuffer> d_tus,
    uint32_t num_tus,
    MetalDeclOutput& out,
    double* out_gpu_ms = nullptr,
    double* out_wall_ms = nullptr,
    std::string* out_error = nullptr,
    uint32_t opts_flags = 0u);

// Exports a TU's Phase 3B __const/__data/__bss/symbols/relocs into Phase 3A's
// GpuArm64Builder. The caller must have called builder.begin_tu() before and
// must call builder.end_tu(bss_size) after adding any function bodies.
// Returns the map decl_sym_idx -> builder_sym_idx (UINT32_MAX for skipped
// typedef/tag/enum-value symbols). *out_bss_size receives the TU's bss size.
std::vector<uint32_t> export_decl_tu_to_arm64_builder(
    const MetalDeclOutput& out,
    uint32_t tu,
    const MetalTokenStreamSoA& ts,
    GpuArm64Builder& builder,
    uint32_t* out_bss_size = nullptr,
    bool emit_elf64 = false,
    const uint8_t* emitted_text_sym_mask = nullptr);

#endif // __OBJC__
