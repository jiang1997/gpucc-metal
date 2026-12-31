#include "gpu_pp_pass0_metal.h"
#include "metal_primitives.h"

#include <chrono>
#include <mutex>

struct GpuPp0CacheMetal {
    bool initialized = false;

    id<MTLComputePipelineState> p_dfa_reduce = nil;
    id<MTLComputePipelineState> p_dir_count = nil;
    id<MTLComputePipelineState> p_dir_emit = nil;
    id<MTLComputePipelineState> p_map_file_dirs = nil;
    id<MTLComputePipelineState> p_dir_owner = nil;
    id<MTLComputePipelineState> p_predecode_dirs = nil;
    id<MTLComputePipelineState> p_emit_defines = nil;
    id<MTLComputePipelineState> p_parse_predefs = nil;
    id<MTLComputePipelineState> p_link_if_guards = nil;

    // Scratch buffers reused across calls.
    MetalBuffer vdfa, vdfa_pre, vnl;
    MetalBuffer dcnt, doff;
    MetalBuffer stat_isdef, stat_text, stat_param;
    MetalBuffer defid_pre, text_pre, param_pre;
    MetalBuffer clean_scratch;
    MetalBuffer counters;

    void init() {
        if (initialized) return;
        id<MTLDevice> dev = metal_device();
        id<MTLLibrary> lib = metal_load_library(dev, "gpu_pp_pass0.metal");
        p_dfa_reduce      = metal_make_pipeline(dev, lib, "k_vfs_dfa_reduce");
        p_dir_count       = metal_make_pipeline(dev, lib, "k_vfs_dir_count");
        p_dir_emit        = metal_make_pipeline(dev, lib, "k_vfs_dir_emit");
        p_map_file_dirs   = metal_make_pipeline(dev, lib, "k_vfs_map_file_dirs");
        p_dir_owner       = metal_make_pipeline(dev, lib, "k_vfs_dir_owner");
        p_predecode_dirs  = metal_make_pipeline(dev, lib, "k_vfs_predecode_dirs");
        p_emit_defines    = metal_make_pipeline(dev, lib, "k_vfs_emit_defines");
        p_parse_predefs   = metal_make_pipeline(dev, lib, "k_vfs_parse_predefs");
        p_link_if_guards  = metal_make_pipeline(dev, lib, "k_vfs_link_if_and_guards");
        [lib release];
        initialized = true;
    }
};

static GpuPp0CacheMetal* g_pp0_cache = nullptr;
static std::once_flag g_pp0_cache_once;

static GpuPp0CacheMetal& pp0_cache() {
    std::call_once(g_pp0_cache_once, [] {
        g_pp0_cache = new GpuPp0CacheMetal();
        g_pp0_cache->init();
    });
    return *g_pp0_cache;
}

static inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
    return (a == 0u) ? 0u : (uint32_t)(((uint64_t)a + b - 1u) / b);
}

void run_gpu_pp_pass0_metal(
    const MetalVfs& vfs,
    MetalPpPass0& out,
    double& out_gpu_ms,
    double& out_wall_ms)
{
    out_gpu_ms = 0.0;
    out_wall_ms = 0.0;
    out.reset_for_reuse();

    std::lock_guard<std::mutex> lk(metal_global_mutex());
    @autoreleasepool {
        auto t_wall0 = std::chrono::high_resolution_clock::now();
        GpuPp0CacheMetal& C = pp0_cache();
        MetalPrimitives& mp = metal_prim();
        id<MTLDevice> dev = metal_device();

        uint32_t data_size = vfs.data_size;
        uint32_t num_files = vfs.num_files;
        uint32_t predefs_len = vfs.predefs_len;
        MetalVfsParams vp = vfs.params();

        uint64_t nchunks64 = ((uint64_t)data_size + 255u) / 256u;
        if (nchunks64 > (uint64_t)UINT32_MAX) {
            fprintf(stderr, "[Metal] pp_pass0: data too large\n");
            exit(1);
        }
        uint32_t num_chunks = (uint32_t)nchunks64;

        double gpu_total = 0.0;

        // ---------------- CB_A: DFA reduce + dir count ----------------
        if (num_chunks > 0u) {
            C.vdfa.ensure(dev, (size_t)num_chunks * sizeof(uint64_t));
            C.vdfa_pre.ensure(dev, (size_t)num_chunks * sizeof(uint64_t));
            C.vnl.ensure(dev, (size_t)num_chunks * sizeof(uint32_t));
            out.vnl_pre.ensure(dev, (size_t)num_chunks * sizeof(uint32_t));
            C.dcnt.ensure(dev, ((size_t)num_chunks + 1u) * sizeof(uint32_t));
            C.doff.ensure(dev, ((size_t)num_chunks + 1u) * sizeof(uint32_t));
            C.dcnt.ptr<uint32_t>()[num_chunks] = 0u;

            id<MTLCommandBuffer> cbA = [metal_queue() commandBuffer];
            {
                id<MTLComputeCommandEncoder> enc = [cbA computeCommandEncoder];
                [enc setComputePipelineState:C.p_dfa_reduce];
                [enc setBuffer:vfs.slab.buf offset:0 atIndex:0];
                [enc setBytes:&data_size length:sizeof(data_size) atIndex:1];
                [enc setBuffer:C.vdfa.buf offset:0 atIndex:2];
                [enc setBuffer:C.vnl.buf offset:0 atIndex:3];
                [enc setBytes:&num_chunks length:sizeof(num_chunks) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(num_chunks, 64u), 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
            }
            mp.enc_exclusive_scan_dfa(cbA, C.vdfa.buf, C.vdfa_pre.buf, num_chunks);
            mp.enc_exclusive_sum_u32(cbA, C.vnl.buf, out.vnl_pre.buf, num_chunks);
            {
                id<MTLComputeCommandEncoder> enc = [cbA computeCommandEncoder];
                [enc setComputePipelineState:C.p_dir_count];
                [enc setBuffer:vfs.slab.buf offset:0 atIndex:0];
                [enc setBytes:&data_size length:sizeof(data_size) atIndex:1];
                [enc setBuffer:C.vdfa_pre.buf offset:0 atIndex:2];
                [enc setBuffer:C.dcnt.buf offset:0 atIndex:3];
                [enc setBytes:&num_chunks length:sizeof(num_chunks) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(num_chunks, 64u), 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
            }
            mp.enc_exclusive_sum_u32(cbA, C.dcnt.buf, C.doff.buf, num_chunks + 1u);
            gpu_total += metal_commit_wait(cbA);
        }

        uint32_t num_dirs = (num_chunks > 0u) ? C.doff.ptr<uint32_t>()[num_chunks] : 0u;
        out.num_chunks = num_chunks;

        // Zero Bloom filters (unified memory, host zero-fill before CB_B/C).
        out.global_bloom.ensure(dev, (size_t)PP_GBLOOM_WORDS_M * sizeof(uint32_t));
        out.undef_bloom.ensure(dev, (size_t)PP_UBLOOM_WORDS_M * sizeof(uint32_t));
        memset(out.global_bloom.raw(), 0, (size_t)PP_GBLOOM_WORDS_M * sizeof(uint32_t));
        memset(out.undef_bloom.raw(), 0, (size_t)PP_UBLOOM_WORDS_M * sizeof(uint32_t));

        out.dirs.ensure(dev, (size_t)num_dirs * sizeof(VfsDirEntry));
        out.file_idx.ensure(dev, (size_t)num_files * sizeof(VfsFileIndex));

        C.clean_scratch.ensure(dev, (size_t)data_size + (size_t)predefs_len + 2048u);

        uint32_t vfs_defs = 0u, vfs_params = 0u, vfs_text = 0u;

        // ---------------- CB_B: emit dirs + map/owner + predecode + scans ----------------
        if (num_dirs > 0u || num_files > 0u) {
            C.stat_isdef.ensure(dev, ((size_t)num_dirs + 1u) * sizeof(uint32_t));
            C.stat_text.ensure(dev, ((size_t)num_dirs + 1u) * sizeof(uint32_t));
            C.stat_param.ensure(dev, ((size_t)num_dirs + 1u) * sizeof(uint32_t));
            C.defid_pre.ensure(dev, ((size_t)num_dirs + 1u) * sizeof(uint32_t));
            C.text_pre.ensure(dev, ((size_t)num_dirs + 1u) * sizeof(uint32_t));
            C.param_pre.ensure(dev, ((size_t)num_dirs + 1u) * sizeof(uint32_t));
            out.file_base_nl.ensure(dev, ((size_t)num_files + 1u) * sizeof(uint32_t));
            if (num_dirs > 0u) {
                C.stat_isdef.ptr<uint32_t>()[num_dirs] = 0u;
                C.stat_text.ptr<uint32_t>()[num_dirs] = 0u;
                C.stat_param.ptr<uint32_t>()[num_dirs] = 0u;
            }

            id<MTLCommandBuffer> cbB = [metal_queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cbB computeCommandEncoder];
            bool have = false;

            if (num_dirs > 0u) {
                [enc setComputePipelineState:C.p_dir_emit];
                [enc setBuffer:vfs.slab.buf offset:0 atIndex:0];
                [enc setBytes:&data_size length:sizeof(data_size) atIndex:1];
                [enc setBuffer:C.vdfa_pre.buf offset:0 atIndex:2];
                [enc setBuffer:C.dcnt.buf offset:0 atIndex:3];
                [enc setBuffer:C.doff.buf offset:0 atIndex:4];
                [enc setBytes:&num_chunks length:sizeof(num_chunks) atIndex:5];
                [enc setBuffer:out.dirs.buf offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(num_chunks, 256u), 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                have = true;
            }
            if (num_files > 0u) {
                if (have) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:C.p_map_file_dirs];
                [enc setBuffer:vfs.slab.buf offset:(NSUInteger)vfs.off_files atIndex:0];
                [enc setBytes:&num_files length:sizeof(num_files) atIndex:1];
                [enc setBuffer:out.dirs.buf offset:0 atIndex:2];
                [enc setBytes:&num_dirs length:sizeof(num_dirs) atIndex:3];
                [enc setBuffer:out.vnl_pre.buf offset:0 atIndex:4];
                [enc setBuffer:vfs.slab.buf offset:0 atIndex:5];
                [enc setBuffer:out.file_idx.buf offset:0 atIndex:6];
                [enc setBuffer:out.file_base_nl.buf offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(num_files, 256u), 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                have = true;
            }
            if (num_dirs > 0u) {
                if (have) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:C.p_dir_owner];
                [enc setBuffer:vfs.slab.buf offset:(NSUInteger)vfs.off_files atIndex:0];
                [enc setBytes:&num_files length:sizeof(num_files) atIndex:1];
                [enc setBuffer:out.dirs.buf offset:0 atIndex:2];
                [enc setBytes:&num_dirs length:sizeof(num_dirs) atIndex:3];
                [enc setBuffer:out.vnl_pre.buf offset:0 atIndex:4];
                [enc setBuffer:vfs.slab.buf offset:0 atIndex:5];
                [enc setBuffer:out.file_base_nl.buf offset:0 atIndex:6];
                [enc setBytes:&data_size length:sizeof(data_size) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(num_dirs, 256u), 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:C.p_predecode_dirs];
                [enc setBuffer:vfs.slab.buf offset:0 atIndex:0];
                [enc setBuffer:vfs.slab.buf offset:(NSUInteger)vfs.off_files atIndex:1];
                [enc setBuffer:vfs.slab.buf offset:(NSUInteger)vfs.off_paths atIndex:2];
                [enc setBuffer:vfs.slab.buf offset:(NSUInteger)vfs.off_hash atIndex:3];
                [enc setBuffer:vfs.slab.buf offset:(NSUInteger)vfs.off_inc_off atIndex:4];
                [enc setBuffer:vfs.slab.buf offset:(NSUInteger)vfs.off_inc_len atIndex:5];
                [enc setBytes:&vp length:sizeof(MetalVfsParams) atIndex:6];
                [enc setBuffer:out.dirs.buf offset:0 atIndex:7];
                [enc setBytes:&num_dirs length:sizeof(num_dirs) atIndex:8];
                [enc setBuffer:C.clean_scratch.buf offset:0 atIndex:9];
                [enc setBuffer:C.stat_isdef.buf offset:0 atIndex:10];
                [enc setBuffer:C.stat_text.buf offset:0 atIndex:11];
                [enc setBuffer:C.stat_param.buf offset:0 atIndex:12];
                [enc setBuffer:out.global_bloom.buf offset:0 atIndex:13];
                [enc setBuffer:out.undef_bloom.buf offset:0 atIndex:14];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(num_dirs, 256u), 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                have = true;
            }
            [enc endEncoding];

            if (num_dirs > 0u) {
                mp.enc_exclusive_sum_u32(cbB, C.stat_isdef.buf, C.defid_pre.buf, num_dirs + 1u);
                mp.enc_exclusive_sum_u32(cbB, C.stat_text.buf, C.text_pre.buf, num_dirs + 1u);
                mp.enc_exclusive_sum_u32(cbB, C.stat_param.buf, C.param_pre.buf, num_dirs + 1u);
            }
            gpu_total += metal_commit_wait(cbB);
            if (num_dirs > 0u) {
                vfs_defs = C.defid_pre.ptr<uint32_t>()[num_dirs];
                vfs_text = C.text_pre.ptr<uint32_t>()[num_dirs];
                vfs_params = C.param_pre.ptr<uint32_t>()[num_dirs];
            }
        }

        // ---------------- CB_C: define emit + predefs + link/link guards ----------------
        uint32_t predef_cap = predefs_len / 7u + 16u;
        size_t defs_cap = (size_t)vfs_defs + predef_cap;
        size_t params_cap = (size_t)vfs_params + (size_t)predefs_len / 2u + 32u;
        size_t text_cap = (size_t)vfs_text + (size_t)predefs_len * 2u + 1024u;
        out.vmd_defs.ensure(dev, defs_cap * sizeof(VfsMacroDef));
        out.vmd_params.ensure(dev, params_cap * sizeof(VfsMacroParam));
        out.vmd_text.ensure(dev, text_cap);
        out.predef_defs.ensure(dev, (size_t)predef_cap * sizeof(uint32_t));
        C.counters.ensure(dev, 4u * sizeof(uint32_t));

        id<MTLCommandBuffer> cbC = [metal_queue() commandBuffer];
        id<MTLComputeCommandEncoder> encC = [cbC computeCommandEncoder];
        bool haveC = false;
        if (vfs_defs > 0u) {
            [encC setComputePipelineState:C.p_emit_defines];
            [encC setBuffer:out.dirs.buf offset:0 atIndex:0];
            [encC setBytes:&num_dirs length:sizeof(num_dirs) atIndex:1];
            [encC setBuffer:C.stat_isdef.buf offset:0 atIndex:2];
            [encC setBuffer:C.defid_pre.buf offset:0 atIndex:3];
            [encC setBuffer:C.text_pre.buf offset:0 atIndex:4];
            [encC setBuffer:C.param_pre.buf offset:0 atIndex:5];
            [encC setBuffer:C.clean_scratch.buf offset:0 atIndex:6];
            [encC setBuffer:out.vmd_defs.buf offset:0 atIndex:7];
            [encC setBuffer:out.vmd_params.buf offset:0 atIndex:8];
            [encC setBuffer:out.vmd_text.buf offset:0 atIndex:9];
            [encC setBuffer:out.global_bloom.buf offset:0 atIndex:10];
            [encC dispatchThreadgroups:MTLSizeMake(ceil_div_u32(num_dirs, 256u), 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            haveC = true;
        }
        if (haveC) [encC memoryBarrierWithScope:MTLBarrierScopeBuffers];
        {
            uint32_t clean_base_off = data_size;
            [encC setComputePipelineState:C.p_parse_predefs];
            [encC setBuffer:vfs.slab.buf offset:(NSUInteger)vfs.off_predefs atIndex:0];
            [encC setBytes:&predefs_len length:sizeof(predefs_len) atIndex:1];
            [encC setBuffer:C.clean_scratch.buf offset:0 atIndex:2];
            [encC setBytes:&clean_base_off length:sizeof(clean_base_off) atIndex:3];
            [encC setBuffer:out.vmd_defs.buf offset:0 atIndex:4];
            [encC setBuffer:out.vmd_params.buf offset:0 atIndex:5];
            [encC setBuffer:out.vmd_text.buf offset:0 atIndex:6];
            [encC setBuffer:out.global_bloom.buf offset:0 atIndex:7];
            [encC setBuffer:out.predef_defs.buf offset:0 atIndex:8];
            [encC setBuffer:C.counters.buf offset:0 atIndex:9];
            [encC setBytes:&vfs_defs length:sizeof(vfs_defs) atIndex:10];
            [encC setBytes:&vfs_params length:sizeof(vfs_params) atIndex:11];
            [encC setBytes:&vfs_text length:sizeof(vfs_text) atIndex:12];
            [encC dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            haveC = true;
        }
        if (num_files > 0u) {
            [encC memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [encC setComputePipelineState:C.p_link_if_guards];
            [encC setBuffer:vfs.slab.buf offset:0 atIndex:0];
            [encC setBuffer:vfs.slab.buf offset:(NSUInteger)vfs.off_files atIndex:1];
            [encC setBytes:&num_files length:sizeof(num_files) atIndex:2];
            [encC setBuffer:out.dirs.buf offset:0 atIndex:3];
            [encC setBuffer:out.file_idx.buf offset:0 atIndex:4];
            [encC dispatchThreadgroups:MTLSizeMake(ceil_div_u32(num_files, 64u), 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            haveC = true;
        }
        [encC endEncoding];
        (void)haveC;
        gpu_total += metal_commit_wait(cbC);

        uint32_t* ctr = C.counters.ptr<uint32_t>();
        out.num_dirs = num_dirs;
        out.predef_def_start = vfs_defs;
        out.num_predef_defs = ctr[0];
        out.num_vmd_defs = ctr[1];
        out.num_vmd_params = ctr[2];
        out.vmd_text_len = ctr[3];
        out_gpu_ms = gpu_total;

        auto t_wall1 = std::chrono::high_resolution_clock::now();
        out_wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
    }
}
