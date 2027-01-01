#include "gpu_decl_pass_metal.h"
#include "cpu_decl_pass_metal.h"

#include <chrono>
#include <cstring>
#include <mutex>
#include <vector>
#include <string>
#include <algorithm>

// ============================================================
// Pipeline cache
// ============================================================
struct GpuDeclCacheMetal {
    bool gpu_initialized = false;
    id<MTLComputePipelineState> p_decl = nil;
    id<MTLComputePipelineState> p_classify = nil;

    // Persistent 512-worker scratch pool + work-stealing state (reused across runs).
    MetalBuffer scratch;
    MetalBuffer next_tu_buf;
    MetalBuffer tu_order_buf;

    // Lazy GPU Decl pipeline init: default CPU UMA mode never compiles or
    // loads gpu_decl_pass.metal on the GPU.
    void init_gpu() {
        if (gpu_initialized) return;
        id<MTLDevice> dev = metal_device();
        id<MTLLibrary> lib = metal_load_library(dev, "gpu_decl_pass.metal");
        p_decl = metal_make_pipeline(dev, lib, "k_decl_pass_metal");
        p_classify = metal_make_pipeline(dev, lib, "k_classify_types_metal");
        [lib release];
        gpu_initialized = true;
    }
};

static GpuDeclCacheMetal* g_decl_cache = nullptr;
static std::once_flag g_decl_cache_once;

static GpuDeclCacheMetal& decl_cache() {
    std::call_once(g_decl_cache_once, [] {
        g_decl_cache = new GpuDeclCacheMetal();
    });
    return *g_decl_cache;
}

static inline uint32_t decl_next_pow2(uint32_t v) {
    if (v == 0u) return 1u;
    v--;
    v |= v >> 1; v |= v >> 2; v |= v >> 4; v |= v >> 8; v |= v >> 16;
    return v + 1u;
}

static inline uint32_t decl_ceil_div(uint32_t a, uint32_t b) {
    return (a == 0u) ? 0u : (uint32_t)(((uint64_t)a + b - 1u) / b);
}

bool run_gpu_decl_pass_metal(
    const MetalTokenStreamSoA& ts,
    id<MTLBuffer> d_tus,
    uint32_t num_tus,
    MetalDeclOutput& out,
    double* out_gpu_ms,
    double* out_wall_ms,
    std::string* out_error,
    uint32_t opts_flags)
{
    auto t_wall0 = std::chrono::high_resolution_clock::now();
    if (out_gpu_ms) *out_gpu_ms = 0.0;
    if (out_wall_ms) *out_wall_ms = 0.0;
    out.reset_for_reuse();
    auto fail_empty = [&](const std::string& msg) -> bool {
        if (out_error) *out_error = msg;
        out.reset_for_reuse();
        if (out_wall_ms) {
            auto t1 = std::chrono::high_resolution_clock::now();
            *out_wall_ms = std::chrono::duration<double, std::milli>(t1 - t_wall0).count();
        }
        return false;
    };
    if (num_tus == 0u) {
        if (out_wall_ms) {
            auto t1 = std::chrono::high_resolution_clock::now();
            *out_wall_ms = std::chrono::duration<double, std::milli>(t1 - t_wall0).count();
        }
        return true;
    }
    if (d_tus == nil) return fail_empty("decl pass: d_tus is nil with num_tus > 0");
    if ((uint64_t)[d_tus length] < (uint64_t)num_tus * (uint64_t)sizeof(TuDesc))
        return fail_empty("decl pass: d_tus buffer too small for num_tus TU descriptors");
    if (!ts.src_buf || !ts.kind_buf.buf || !ts.off_buf.buf || !ts.len_buf.buf ||
        !ts.val_buf.buf || !ts.flags_buf.buf || !ts.match_buf.buf)
        return fail_empty("decl pass: required token stream buffers are nil");

    const TuDesc* h_tus = (const TuDesc*)[d_tus contents];
    if (!h_tus) return fail_empty("decl pass: d_tus has no host contents");
    for (uint32_t t = 0; t < num_tus; t++) {
        uint64_t tok_end = (uint64_t)h_tus[t].tok_start + (uint64_t)h_tus[t].tok_count;
        if (tok_end > (uint64_t)ts.total_tokens)
            return fail_empty("decl pass: TU token range exceeds token stream");
        uint64_t pp_end = (uint64_t)h_tus[t].pp_off + (uint64_t)h_tus[t].pp_len;
        if (pp_end > (uint64_t)ts.src_size)
            return fail_empty("decl pass: TU source range exceeds source buffer");
    }
    out.num_tus = num_tus;
    std::vector<DeclTuSlice> slices(num_tus);
    memset(slices.data(), 0, slices.size() * sizeof(DeclTuSlice));

    uint64_t type_total = 0, field_total = 0, param_total = 0, sym_total = 0;
    uint64_t synth_total = 0, rodata_total = 0, data_total = 0;
    uint64_t drel_total = 0, job_total = 0, hash_total = 0;
    uint32_t max_tcap = 0;

    for (uint32_t t = 0; t < num_tus; t++) {
        uint32_t ntok = h_tus[t].tok_count;
        uint32_t type_cap   = 384u + ntok / 2u;
        uint32_t field_cap  = 160u + ntok / 4u;
        uint32_t param_cap  = 160u + ntok / 4u;
        uint32_t sym_cap    = 320u + ntok / 2u;
        uint32_t synth_cap  = 1024u + ntok;
        uint32_t rodata_cap = 4096u + ntok * 2u;
        uint32_t data_cap   = 8192u + ntok * 2u;
        uint32_t bss_cap    = 0xFFFFFFFFu; // BSS has no backing buffer; decoupled from data_cap
        uint32_t drel_cap   = 192u + ntok / 4u;
        uint32_t job_cap    = 128u + ntok / 8u;
        uint32_t hash_cap   = decl_next_pow2(sym_cap / 2u + 64u);
        if (hash_cap < 256u) hash_cap = 256u;

        DeclTuSlice& s = slices[t];
        s.type_base = (uint32_t)type_total;     s.type_cap = type_cap;
        s.field_base = (uint32_t)field_total;   s.field_cap = field_cap;
        s.param_base = (uint32_t)param_total;   s.param_cap = param_cap;
        s.sym_base = (uint32_t)sym_total;       s.sym_cap = sym_cap;
        s.synth_base = (uint32_t)synth_total;   s.synth_cap = synth_cap;
        s.rodata_base = (uint32_t)rodata_total; s.rodata_cap = rodata_cap;
        s.data_base = (uint32_t)data_total;     s.data_cap = data_cap;
        s.bss_cap = bss_cap;
        s.drel_base = (uint32_t)drel_total;     s.drel_cap = drel_cap;
        s.job_base = (uint32_t)job_total;       s.job_cap = job_cap;
        s.hash_base = (uint32_t)hash_total;     s.hash_cap = hash_cap;
        s.opts_flags = opts_flags;

        type_total += type_cap;
        field_total += field_cap;
        param_total += param_cap;
        sym_total += sym_cap;
        synth_total += synth_cap;
        rodata_total += rodata_cap;
        data_total += data_cap;
        drel_total += drel_cap;
        job_total += job_cap;
        hash_total += hash_cap;
        if (type_cap > max_tcap) max_tcap = type_cap;
    }
    out.max_type_cap = max_tcap;

    if (type_total > 0xFFFFFFFFULL || field_total > 0xFFFFFFFFULL ||
        param_total > 0xFFFFFFFFULL || sym_total > 0xFFFFFFFFULL ||
        synth_total > 0xFFFFFFFFULL || rodata_total > 0xFFFFFFFFULL ||
        data_total > 0xFFFFFFFFULL || drel_total > 0xFFFFFFFFULL ||
        job_total > 0xFFFFFFFFULL || hash_total > 0xFFFFFFFFULL) {
        if (out_error) *out_error = "decl pass arena size exceeds 32-bit offsets";
        out.reset_for_reuse();
        return false;
    }

    const bool use_gpu_decl = (getenv("GPUCC_GPU_DECL") != nullptr);
    std::lock_guard<std::mutex> lk(metal_global_mutex());
    @autoreleasepool {
        GpuDeclCacheMetal& C = decl_cache();
        id<MTLDevice> dev = metal_device();

        out.tu_slices.ensure(dev, (size_t)num_tus * sizeof(DeclTuSlice));
        memcpy(out.tu_slices.raw(), slices.data(), (size_t)num_tus * sizeof(DeclTuSlice));

        out.types.ensure(dev, (size_t)type_total * sizeof(TypeRec));
        out.fields.ensure(dev, (size_t)field_total * sizeof(FieldRec));
        out.params.ensure(dev, (size_t)param_total * sizeof(FuncParamRec));
        out.syms.ensure(dev, (size_t)sym_total * sizeof(SymRec));
        out.synth_names.ensure(dev, (size_t)synth_total);
        out.rodata.ensure(dev, (size_t)rodata_total);
        out.data.ensure(dev, (size_t)data_total);
        out.data_relocs.ensure(dev, (size_t)drel_total * sizeof(DeclDataReloc));
        out.func_jobs.ensure(dev, (size_t)job_total * sizeof(FuncJob));
        out.agg_classes.ensure(dev, (size_t)type_total * sizeof(Arm64AggClass));
        out.sym_hash.ensure(dev, (size_t)hash_total * sizeof(int32_t));
        out.tag_hash.ensure(dev, (size_t)hash_total * sizeof(int32_t));
        memset(out.rodata.raw(), 0, (size_t)rodata_total);
        memset(out.data.raw(), 0, (size_t)data_total);
        memset(out.agg_classes.raw(), 0, (size_t)type_total * sizeof(Arm64AggClass));

        // O(N) 32-bucket counting pass: descending by tok_count (heaviest TUs first).
        std::vector<uint32_t> tu_order(num_tus);
        {
            std::vector<uint32_t> buckets[32];
            for (uint32_t t = 0u; t < num_tus; t++) {
                uint32_t n = h_tus[t].tok_count;
                uint32_t b = 0u;
                if (n > 0u) {
                    b = 31u - (uint32_t)__builtin_clz(n);
                    if (b > 31u) b = 31u;
                }
                buckets[b].push_back(t);
            }
            size_t pos = 0u;
            for (int b = 31; b >= 0; b--) {
                for (uint32_t t : buckets[b]) tu_order[pos++] = t;
            }
        }

        if (use_gpu_decl) {
            C.init_gpu();
            C.scratch.ensure(dev, (size_t)DECL_MAX_WORKERS * (size_t)DECL_TU_SCRATCH_BYTES);
            C.next_tu_buf.ensure(dev, 16u);
            C.tu_order_buf.ensure(dev, (size_t)num_tus * sizeof(uint32_t));
            memcpy(C.tu_order_buf.raw(), tu_order.data(), (size_t)num_tus * sizeof(uint32_t));
            memset(C.next_tu_buf.raw(), 0, 16u);

            memset(out.sym_hash.raw(), 0xFF, (size_t)hash_total * sizeof(int32_t));
            memset(out.tag_hash.raw(), 0xFF, (size_t)hash_total * sizeof(int32_t));

            id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:C.p_decl];
                [enc setBuffer:ts.kind_buf.buf offset:0 atIndex:0];
                [enc setBuffer:ts.off_buf.buf offset:0 atIndex:1];
                [enc setBuffer:ts.len_buf.buf offset:0 atIndex:2];
                [enc setBuffer:ts.val_buf.buf offset:0 atIndex:3];
                [enc setBuffer:ts.flags_buf.buf offset:0 atIndex:4];
                [enc setBuffer:ts.match_buf.buf offset:0 atIndex:5];
                [enc setBuffer:ts.src_buf offset:0 atIndex:6];
                [enc setBuffer:d_tus offset:0 atIndex:7];
                [enc setBuffer:out.tu_slices.buf offset:0 atIndex:8];
                [enc setBuffer:out.types.buf offset:0 atIndex:9];
                [enc setBuffer:out.fields.buf offset:0 atIndex:10];
                [enc setBuffer:out.params.buf offset:0 atIndex:11];
                [enc setBuffer:out.syms.buf offset:0 atIndex:12];
                [enc setBuffer:out.synth_names.buf offset:0 atIndex:13];
                [enc setBuffer:out.rodata.buf offset:0 atIndex:14];
                [enc setBuffer:out.data.buf offset:0 atIndex:15];
                [enc setBuffer:out.data_relocs.buf offset:0 atIndex:16];
                [enc setBuffer:out.func_jobs.buf offset:0 atIndex:17];
                [enc setBuffer:out.sym_hash.buf offset:0 atIndex:18];
                [enc setBuffer:out.tag_hash.buf offset:0 atIndex:19];
                [enc setBuffer:C.scratch.buf offset:0 atIndex:20];
                [enc setBytes:&num_tus length:sizeof(uint32_t) atIndex:21];
                [enc setBuffer:out.agg_classes.buf offset:0 atIndex:22];
                [enc setBuffer:C.tu_order_buf.buf offset:0 atIndex:23];
                [enc setBuffer:C.next_tu_buf.buf offset:0 atIndex:24];
                uint32_t num_workers = std::min<uint32_t>(num_tus, DECL_MAX_WORKERS);
                [enc setBytes:&num_workers length:sizeof(uint32_t) atIndex:25];
                uint32_t tpg = (num_workers <= 256u) ? 1u : 32u;
                [enc dispatchThreadgroups:MTLSizeMake(decl_ceil_div(num_workers, tpg), 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                [enc endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:C.p_classify];
                [enc setBuffer:out.tu_slices.buf offset:0 atIndex:0];
                [enc setBuffer:out.types.buf offset:0 atIndex:1];
                [enc setBuffer:out.fields.buf offset:0 atIndex:2];
                [enc setBuffer:out.agg_classes.buf offset:0 atIndex:3];
                uint32_t tx = 64u;
                [enc dispatchThreadgroups:MTLSizeMake(decl_ceil_div(max_tcap, tx), num_tus, 1)
                      threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
                [enc endEncoding];
            }
            double gpu_ms = metal_commit_wait(cb);
            if (out_gpu_ms) *out_gpu_ms = gpu_ms;
        } else {
            // Default CPU UMA path: parallel Decl + inline cache-hot aggregate
            // classification (per-TU sym_hash/tag_hash init inside workers).
            cpu_run_decl_pass_metal(
                ts.kind_buf.ptr<uint8_t>(),
                ts.off_buf.ptr<uint32_t>(),
                ts.len_buf.ptr<uint32_t>(),
                ts.val_buf.ptr<uint64_t>(),
                ts.flags_buf.ptr<uint16_t>(),
                ts.match_buf.ptr<uint32_t>(),
                (const uint8_t*)[ts.src_buf contents],
                h_tus, num_tus,
                out.tu_slices.ptr<DeclTuSlice>(),
                out.types.ptr<TypeRec>(),
                out.fields.ptr<FieldRec>(),
                out.params.ptr<FuncParamRec>(),
                out.syms.ptr<SymRec>(),
                out.synth_names.ptr<uint8_t>(),
                out.rodata.ptr<uint8_t>(),
                out.data.ptr<uint8_t>(),
                out.data_relocs.ptr<DeclDataReloc>(),
                out.func_jobs.ptr<FuncJob>(),
                out.sym_hash.ptr<int32_t>(),
                out.tag_hash.ptr<int32_t>(),
                out.agg_classes.ptr<Arm64AggClass>(),
                tu_order.data());
            if (out_gpu_ms) *out_gpu_ms = 0.0;
        }
    }

    DeclTuSlice* hs = out.tu_slices.ptr<DeclTuSlice>();
    bool verbose_err = (getenv("GPUCC_VERBOSE_ERRORS") != nullptr);
    bool best_effort = (getenv("GPUCC_BEST_EFFORT") != nullptr);
    std::string first_err;
    uint32_t fail_tus = 0u;
    for (uint32_t t = 0; t < num_tus; t++) {
        if (hs[t].error_code != 0 || hs[t].overflow_flags != 0u) {
            fail_tus++;
            char buf[384];
            char tokbuf[80];
            tokbuf[0] = '\0';
            if (hs[t].error_tok < ts.total_tokens && ts.d_off && ts.d_len && ts.src_buf) {
                uint32_t toff = ts.d_off[hs[t].error_tok];
                uint32_t tlen = ts.d_len[hs[t].error_tok];
                uint32_t cp = (tlen < 72u) ? tlen : 72u;
                const char* sb = (const char*)[ts.src_buf contents];
                if (sb && toff + cp <= [ts.src_buf length]) {
                    memcpy(tokbuf, sb + toff, cp);
                    tokbuf[cp] = '\0';
                }
            }
            snprintf(buf, sizeof(buf),
                     "decl pass TU %u failed: error_code=%d error_tok=%u overflow_flags=0x%x tok='%s'",
                     t, hs[t].error_code, hs[t].error_tok, hs[t].overflow_flags, tokbuf);
            if (first_err.empty()) first_err = buf;
            if (verbose_err || best_effort) {
                std::string ctx;
                if (hs[t].error_tok < ts.total_tokens && ts.d_off && ts.d_len && ts.src_buf) {
                    const char* sb = (const char*)[ts.src_buf contents];
                    uint32_t slen = (uint32_t)[ts.src_buf length];
                    uint32_t lo = (hs[t].error_tok >= 8u) ? (hs[t].error_tok - 8u) : 0u;
                    uint32_t hi = (hs[t].error_tok + 9u < ts.total_tokens) ? (hs[t].error_tok + 9u) : ts.total_tokens;
                    for (uint32_t ti = lo; ti < hi; ti++) {
                        if (ti == hs[t].error_tok) ctx += " >>>";
                        uint32_t to = ts.d_off[ti], tl = ts.d_len[ti];
                        if (tl > 32u) tl = 32u;
                        if (to + tl <= slen) ctx.append(sb + to, tl);
                        ctx += (ti == hs[t].error_tok) ? "<<< " : " ";
                    }
                }
                fprintf(stderr, "  [decl fail] %s | ctx: %s\n", buf, ctx.c_str());
                if (best_effort) {
                    hs[t].num_func_jobs = 0u;
                    hs[t].num_syms = 0u;
                    hs[t].rodata_size = 0u;
                    hs[t].data_size = 0u;
                    hs[t].num_data_relocs = 0u;
                }
                continue;
            }
            if (out_error) *out_error = buf;
            out.reset_for_reuse();
            if (out_wall_ms) {
                auto t1 = std::chrono::high_resolution_clock::now();
                *out_wall_ms = std::chrono::duration<double, std::milli>(t1 - t_wall0).count();
            }
            return false;
        }
    }
    if (fail_tus > 0u) {
        fprintf(stderr, "  Total decl TUs: %u, passed: %u, failed: %u\n", num_tus, num_tus - fail_tus, fail_tus);
        if (!best_effort) {
            if (out_error) *out_error = first_err;
            out.reset_for_reuse();
            if (out_wall_ms) {
                auto t1 = std::chrono::high_resolution_clock::now();
                *out_wall_ms = std::chrono::duration<double, std::milli>(t1 - t_wall0).count();
            }
            return false;
        }
    }

    uint64_t tot_types = 0, tot_fields = 0, tot_params = 0, tot_syms = 0;
    uint64_t tot_rodata = 0, tot_data = 0, tot_drel = 0, tot_jobs = 0;
    for (uint32_t t = 0; t < num_tus; t++) {
        tot_types += hs[t].num_types;
        tot_fields += hs[t].num_fields;
        tot_params += hs[t].num_params;
        tot_syms += hs[t].num_syms;
        tot_rodata += hs[t].rodata_size;
        tot_data += hs[t].data_size;
        tot_drel += hs[t].num_data_relocs;
        tot_jobs += hs[t].num_func_jobs;
    }
    out.total_types = (uint32_t)tot_types;
    out.total_fields = (uint32_t)tot_fields;
    out.total_params = (uint32_t)tot_params;
    out.total_syms = (uint32_t)tot_syms;
    out.total_rodata_bytes = (uint32_t)tot_rodata;
    out.total_data_bytes = (uint32_t)tot_data;
    out.total_data_relocs = (uint32_t)tot_drel;
    out.total_func_jobs = (uint32_t)tot_jobs;

    if (out_wall_ms) {
        auto t1 = std::chrono::high_resolution_clock::now();
        *out_wall_ms = std::chrono::duration<double, std::milli>(t1 - t_wall0).count();
    }
    return true;
}

static uint8_t decl_map_section(uint8_t s) {
    switch (s) {
        case SEC_UNDEF: return OBJ_SEC_UNDEF;
        case SEC_TEXT:  return OBJ_SEC_TEXT;
        case SEC_CONST: return OBJ_SEC_CONST;
        case SEC_DATA:  return OBJ_SEC_DATA;
        case SEC_BSS:   return OBJ_SEC_BSS;
        default:        return OBJ_SEC_UNDEF;
    }
}

std::vector<uint32_t> export_decl_tu_to_arm64_builder(
    const MetalDeclOutput& out,
    uint32_t tu,
    const MetalTokenStreamSoA& ts,
    GpuArm64Builder& builder,
    uint32_t* out_bss_size,
    bool emit_elf64,
    const uint8_t* emitted_text_sym_mask)
{
    std::vector<uint32_t> map;
    if (tu >= out.num_tus) return map;
    const DeclTuSlice& sl = out.slice(tu);
    const SymRec* syms = out.tu_syms(tu);
    map.assign(sl.num_syms, UINT32_MAX);

    // Export all concrete symbols first (so relocations can map them).
    for (uint32_t i = 0; i < sl.num_syms; i++) {
        const SymRec& s = syms[i];
        if (s.kind == SYM_TYPEDEF || s.kind == SYM_ENUMVAL || s.kind == SYM_TAG) continue;
        if (s.kind == SYM_VAR && s.linkage == LINK_LOCAL && s.section == SEC_UNDEF && s.is_defined == 0u) {
            continue; // Global explicit register variable (e.g. asm("sp")) has no object symbol.
        }
        if (emitted_text_sym_mask && s.section == SEC_TEXT && s.linkage == LINK_STATIC &&
            s.is_alias == 0u && emitted_text_sym_mask[i] == 0u) {
            continue;
        }
        std::string name;
        if (s.asm_name_len != 0u && s.is_alias == 0u) {
            name.assign(ts.d_src + s.asm_name_off, (size_t)s.asm_name_len);
        } else if (s.is_synth_name != 0u) {
            const uint8_t* p = out.tu_synth(tu) + s.name_off;
            name.assign((const char*)p, (size_t)s.name_len);
        } else {
            name.assign(ts.d_src + s.name_off, (size_t)s.name_len);
        }
        uint8_t sec = decl_map_section(s.section);
        uint8_t link;
        if (s.linkage == LINK_EXTERN) {
            link = (sec == OBJ_SEC_UNDEF) ? OBJ_LINK_EXTERN : OBJ_LINK_GLOBAL;
        } else if (s.linkage == LINK_GLOBAL) {
            link = OBJ_LINK_GLOBAL;
        } else {
            link = OBJ_LINK_LOCAL;
        }
        bool underscore = (!emit_elf64 && (s.asm_name_len == 0u || s.is_alias != 0u) && s.is_synth_name == 0u);
        uint32_t value = 0u;
        if (sec != OBJ_SEC_TEXT && sec != OBJ_SEC_UNDEF) value = (uint32_t)s.val;
        uint32_t bs = builder.add_sym(name.c_str(), sec, link, underscore, value);
        builder.in.syms[bs].is_weak = s.is_weak ? 1u : 0u;
        map[i] = bs;
    }
    uint32_t const_al = (sl.rodata_max_align > 8u) ? sl.rodata_max_align : 8u;
    uint32_t data_al = (sl.data_max_align > 8u) ? sl.data_max_align : 8u;
    uint32_t bss_al = (sl.bss_max_align > 8u) ? sl.bss_max_align : 8u;
    builder.set_section_aligns(const_al, data_al, bss_al);
    // Const / data blobs (TU-local offsets start at 0 right after begin_tu).
    if (sl.rodata_size > 0u) {
        builder.add_const_bytes(out.tu_rodata(tu), sl.rodata_size);
    }
    if (sl.data_size > 0u) {
        builder.add_data_bytes(out.tu_data(tu), sl.data_size, 1u);
    }
    const DeclDataReloc* rel = out.tu_drelocs(tu);
    for (uint32_t i = 0; i < sl.num_data_relocs; i++) {
        DeclDataReloc r = rel[i];
        if (r.sym_idx < map.size() && map[r.sym_idx] != UINT32_MAX) {
            builder.add_data_reloc(r.data_off, map[r.sym_idx], r.addend);
        }
    }
    if (out_bss_size) *out_bss_size = sl.bss_size;
    return map;
}
