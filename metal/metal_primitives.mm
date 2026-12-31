#include "metal_primitives.h"

#include <string>
#include <vector>
#include <chrono>
#include <mutex>
#include <unordered_map>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef METAL_SRC_DIR
#define METAL_SRC_DIR "metal"
#endif

// ============================================================
// Runtime context / shader loading / timing
// ============================================================

std::mutex& metal_global_mutex() {
    static std::mutex m;
    return m;
}

MetalContext& metal_ctx() {
    static MetalContext* ctx = nullptr;
    static std::once_flag once;
    std::call_once(once, [] {
        ctx = new MetalContext();
        // MTLCreateSystemDefaultDevice() returns a +1 retained object under MRC.
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "[Metal] MTLCreateSystemDefaultDevice() returned nil (no Metal GPU)\n");
            exit(1);
        }
        ctx->dev = dev;
        // newCommandQueue also returns a +1 retained object under MRC.
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            fprintf(stderr, "[Metal] failed to create command queue\n");
            exit(1);
        }
        ctx->queue = q;
    });
    return *ctx;
}

static std::string metal_read_text_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[Metal] cannot open shader file: %s\n", path);
        exit(1);
    }
    std::string s;
    char buf[16384];
    size_t got;
    while ((got = fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, got);
    fclose(f);
    return s;
}

// ============================================================
// MTLBinaryArchive disk pipeline cache helpers
// ============================================================

struct MetalLibHashInfo {
    std::string stem;
    uint64_t src_hash = 0;
};

static std::mutex& metal_lib_registry_mutex() {
    static std::mutex m;
    return m;
}

static std::unordered_map<void*, MetalLibHashInfo>& metal_lib_registry() {
    static std::unordered_map<void*, MetalLibHashInfo> m;
    return m;
}

static std::mutex& metal_ba_stats_mutex() {
    static std::mutex m;
    return m;
}

static uint64_t g_metal_ba_hits = 0;
static uint64_t g_metal_ba_misses = 0;

void metal_binary_archive_stats(uint64_t* out_hits, uint64_t* out_misses) {
    std::lock_guard<std::mutex> lk(metal_ba_stats_mutex());
    if (out_hits) *out_hits = g_metal_ba_hits;
    if (out_misses) *out_misses = g_metal_ba_misses;
}

static inline uint64_t metal_fnv1a_continue(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t metal_fnv1a(const void* data, size_t n) {
    return metal_fnv1a_continue(14695981039346656037ULL, data, n);
}

static std::string metal_shader_stem(const char* shader_file) {
    std::string p = shader_file ? shader_file : "";
    size_t slash = p.find_last_of('/');
    if (slash != std::string::npos) p = p.substr(slash + 1);
    size_t dot = p.find_last_of('.');
    if (dot != std::string::npos && dot > 0) p = p.substr(0, dot);
    return p;
}

static void metal_mkdir_p(const std::string& dir) {
    if (dir.empty()) return;
    std::string cur;
    size_t i = 0;
    if (dir[0] == '/') { cur = "/"; i = 1; }
    while (i <= dir.size()) {
        size_t j = dir.find('/', i);
        if (j == std::string::npos) j = dir.size();
        if (j > i) {
            if (!cur.empty() && cur.back() != '/') cur += '/';
            cur.append(dir, i, j - i);
            if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                // Best effort; serialization is always optional.
            }
        }
        i = j + 1;
    }
}

static bool metal_no_cache_env() {
    const char* v = getenv("GPUCC_METAL_NO_CACHE");
    return v && strcmp(v, "1") == 0;
}

static std::string metal_cache_dir_env() {
    const char* env = getenv("GPUCC_METAL_CACHE_DIR");
    if (env && *env) return std::string(env);
    const char* home = getenv("HOME");
    if (home && *home) return std::string(home) + "/.cache/gpucc-metal";
    return "/tmp/gpucc-metal-cache";
}

id<MTLLibrary> metal_load_library(id<MTLDevice> dev, const char* shader_file) {
    @autoreleasepool {
        std::string dir = METAL_SRC_DIR;
        std::string common_path = dir + "/metal_common.metal";
        std::string shader_path = dir + "/" + shader_file;
        std::string common_src = metal_read_text_file(common_path.c_str());
        std::string shader_src = metal_read_text_file(shader_path.c_str());

        const std::string inc = "#include \"metal_common.metal\"";
        size_t pos = shader_src.find(inc);
        if (pos != std::string::npos) {
            shader_src.replace(pos, inc.size(), common_src);
        } else {
            shader_src = common_src + "\n" + shader_src;
        }
        const std::string ppinc = "#include \"pp_common.metal\"";
        size_t ppos = shader_src.find(ppinc);
        if (ppos != std::string::npos) {
            std::string pp_src = metal_read_text_file((dir + "/pp_common.metal").c_str());
            shader_src.replace(ppos, ppinc.size(), pp_src);
        }
        const std::string pexecinc = "#include \"pp_exec_common.metal\"";
        size_t pepos = shader_src.find(pexecinc);
        if (pepos != std::string::npos) {
            std::string pexec_src = metal_read_text_file((dir + "/pp_exec_common.metal").c_str());
            shader_src.replace(pepos, pexecinc.size(), pexec_src);
        }
        const std::string a64inc = "#include \"arm64_common.metal\"";
        size_t a64pos = shader_src.find(a64inc);
        if (a64pos != std::string::npos) {
            std::string a64_src = metal_read_text_file((dir + "/arm64_common.metal").c_str());
            shader_src.replace(a64pos, a64inc.size(), a64_src);
        }
        const std::string dclinc = "#include \"decl_common.metal\"";
        size_t dclpos = shader_src.find(dclinc);
        if (dclpos != std::string::npos) {
            std::string dcl_src = metal_read_text_file((dir + "/decl_common.metal").c_str());
            shader_src.replace(dclpos, dclinc.size(), dcl_src);
        }
        // codegen_common.metal itself includes arm64_common.metal and
        // decl_common.metal; expand it first, then expand those includes.
        const std::string cginc = "#include \"codegen_common.metal\"";
        size_t cgpos = shader_src.find(cginc);
        if (cgpos != std::string::npos) {
            std::string cg_src = metal_read_text_file((dir + "/codegen_common.metal").c_str());
            shader_src.replace(cgpos, cginc.size(), cg_src);
            // expand nested includes inserted above
            size_t p = shader_src.find("#include \"arm64_common.metal\"");
            if (p != std::string::npos) {
                std::string s = metal_read_text_file((dir + "/arm64_common.metal").c_str());
                shader_src.replace(p, std::string("#include \"arm64_common.metal\"").size(), s);
            }
            p = shader_src.find("#include \"decl_common.metal\"");
            if (p != std::string::npos) {
                std::string s = metal_read_text_file((dir + "/decl_common.metal").c_str());
                shader_src.replace(p, std::string("#include \"decl_common.metal\"").size(), s);
            }
        }
        shader_src = "#include <metal_stdlib>\n" + shader_src;

        NSString* src = [[NSString alloc] initWithBytes:shader_src.data()
                                                 length:shader_src.size()
                                               encoding:NSUTF8StringEncoding];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "============================================================\n");
            fprintf(stderr, "[Metal] Shader compilation FAILED for %s\n", shader_path.c_str());
            if (err) {
                fprintf(stderr, "%s\n", [[err localizedDescription] UTF8String]);
                fprintf(stderr, "userInfo: %s\n", [[[err userInfo] description] UTF8String]);
            } else {
                fprintf(stderr, "(NSError was nil)\n");
            }
            fprintf(stderr, "============================================================\n");
            fflush(stderr);
            [src release];
            [opts release];
            exit(1);
        }
        [src release];
        [opts release];

        // Register shader stem + FNV-1a(device.name + expanded shader source)
        // keyed by library pointer for metal_make_pipeline's archive key.
        {
            std::string dname;
            if (dev) {
                const char* n = [[dev name] UTF8String];
                if (n) dname = n;
            }
            uint64_t h = metal_fnv1a(dname.data(), dname.size());
            h = metal_fnv1a_continue(h, "\n", 1u);
            h = metal_fnv1a_continue(h, shader_src.data(), shader_src.size());
            std::lock_guard<std::mutex> lk(metal_lib_registry_mutex());
            MetalLibHashInfo info;
            info.stem = metal_shader_stem(shader_file);
            info.src_hash = h;
            metal_lib_registry()[(__bridge void*)lib] = info;
        }
        return lib;
    }
}

id<MTLComputePipelineState> metal_make_pipeline(
    id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn_name)
{
    @autoreleasepool {
        NSString* name = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            fprintf(stderr, "[Metal] kernel function '%s' not found in shader library\n", fn_name);
            exit(1);
        }

        if (metal_no_cache_env()) {
            NSError* err = nil;
            id<MTLComputePipelineState> pso =
                [dev newComputePipelineStateWithFunction:fn error:&err];
            [fn release];
            if (!pso) {
                fprintf(stderr, "[Metal] Failed to create pipeline state for '%s':\n%s\n",
                        fn_name, err ? [[err localizedDescription] UTF8String] : "(no error)");
                exit(1);
            }
            return pso;
        }

        MetalLibHashInfo info;
        bool have_info = false;
        {
            std::lock_guard<std::mutex> lk(metal_lib_registry_mutex());
            auto it = metal_lib_registry().find((__bridge void*)lib);
            if (it != metal_lib_registry().end()) {
                info = it->second;
                have_info = true;
            }
        }

        std::string cache_dir = metal_cache_dir_env();
        metal_mkdir_p(cache_dir);
        std::string archive_path;
        if (have_info) {
            uint64_t fn_hash = metal_fnv1a_continue(info.src_hash, fn_name, strlen(fn_name));
            char hex[17];
            snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)fn_hash);
            archive_path = cache_dir + "/" + info.stem + "_" + std::string(fn_name) +
                           "_" + std::string(hex) + ".metallib.bin";
        }

        // ---------------- Cache hit path ----------------
        if (!archive_path.empty() && access(archive_path.c_str(), R_OK) == 0) {
            NSString* path_s = [NSString stringWithUTF8String:archive_path.c_str()];
            NSURL* url = [NSURL fileURLWithPath:path_s];
            MTLBinaryArchiveDescriptor* bad = [[MTLBinaryArchiveDescriptor alloc] init];
            bad.url = url;
            NSError* err = nil;
            id<MTLBinaryArchive> ba = [dev newBinaryArchiveWithDescriptor:bad error:&err];
            [bad release];
            if (ba) {
                MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
                desc.computeFunction = fn;
                desc.binaryArchives = @[ba];
                err = nil;
                id<MTLComputePipelineState> pso =
                    [dev newComputePipelineStateWithDescriptor:desc
                                                       options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                    reflection:nil
                                                         error:&err];
                [desc release];
                [ba release];
                if (pso) {
                    {
                        std::lock_guard<std::mutex> lk(metal_ba_stats_mutex());
                        g_metal_ba_hits++;
                    }
                    [fn release];
                    return pso;
                }
            }
        }

        // ---------------- Cache miss / fallback path ----------------
        NSError* err = nil;
        id<MTLBinaryArchive> ba = nil;
        {
            MTLBinaryArchiveDescriptor* bad = [[MTLBinaryArchiveDescriptor alloc] init];
            bad.url = nil;
            ba = [dev newBinaryArchiveWithDescriptor:bad error:&err];
            [bad release];
        }
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        if (ba) {
            NSError* aerr = nil;
            BOOL added = [ba addComputePipelineFunctionsWithDescriptor:desc error:&aerr];
            if (added && !archive_path.empty()) {
                char pidbuf[32];
                snprintf(pidbuf, sizeof(pidbuf), "%ld", (long)getpid());
                std::string tmp = archive_path + ".tmp." + pidbuf;
                NSString* tmp_s = [NSString stringWithUTF8String:tmp.c_str()];
                NSURL* tmp_url = [NSURL fileURLWithPath:tmp_s];
                NSError* serr = nil;
                if ([ba serializeToURL:tmp_url error:&serr]) {
                    if (rename(tmp.c_str(), archive_path.c_str()) != 0) {
                        unlink(tmp.c_str());
                    }
                } else {
                    unlink(tmp.c_str());
                }
            }
        }
        err = nil;
        id<MTLComputePipelineState> pso =
            [dev newComputePipelineStateWithDescriptor:desc
                                               options:MTLPipelineOptionNone
                                            reflection:nil
                                                 error:&err];
        if (!pso) {
            err = nil;
            pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        }
        [desc release];
        [ba release];
        [fn release];
        if (!pso) {
            fprintf(stderr, "[Metal] Failed to create pipeline state for '%s':\n%s\n",
                    fn_name, err ? [[err localizedDescription] UTF8String] : "(no error)");
            exit(1);
        }
        {
            std::lock_guard<std::mutex> lk(metal_ba_stats_mutex());
            g_metal_ba_misses++;
        }
        return pso;
    }
}

double metal_commit_wait(id<MTLCommandBuffer> cb, double* out_wall_ms) {
    auto t0 = std::chrono::high_resolution_clock::now();
    [cb commit];
    [cb waitUntilCompleted];
    auto t1 = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_wall_ms) *out_wall_ms = wall_ms;
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "[Metal] command buffer failed (status=%ld): %s\n",
                (long)cb.status, cb.error ? [[cb.error localizedDescription] UTF8String] : "(no error)");
        exit(1);
    }
    double gs = cb.GPUStartTime;
    double ge = cb.GPUEndTime;
    if (ge > gs && gs > 0.0) return (ge - gs) * 1000.0;
    return wall_ms;
}

static inline void metal_blit_copy(id<MTLCommandBuffer> cb,
                                   id<MTLBuffer> dst, id<MTLBuffer> src, size_t bytes) {
    if (!bytes || dst == src) return;
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
    [blit endEncoding];
}

static inline void metal_enc_barrier(id<MTLComputeCommandEncoder> enc) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

// ============================================================
// MetalPrimitives
// ============================================================

static MetalPrimitives* g_metal_prim = nullptr;
static std::once_flag g_metal_prim_once;

MetalPrimitives& metal_prim() {
    std::call_once(g_metal_prim_once, [] {
        g_metal_prim = new MetalPrimitives();
        g_metal_prim->init();
    });
    return *g_metal_prim;
}

void MetalPrimitives::init() {
    if (initialized) return;
    id<MTLDevice> dev = metal_device();
    id<MTLLibrary> lib = metal_load_library(dev, "metal_primitives.metal");
    p_scan_block        = metal_make_pipeline(dev, lib, "k_scan_block_u32");
    p_add_block         = metal_make_pipeline(dev, lib, "k_add_block_prefix_u32");
    p_scan_block_dfa    = metal_make_pipeline(dev, lib, "k_scan_block_dfa");
    p_add_block_dfa     = metal_make_pipeline(dev, lib, "k_add_block_prefix_dfa");
    p_radix_hist_rank   = metal_make_pipeline(dev, lib, "k_radix_hist_rank");
    p_radix_hist_rank_u64 = metal_make_pipeline(dev, lib, "k_radix_hist_rank_u64");
    p_radix_scan_bins   = metal_make_pipeline(dev, lib, "k_radix_scan_bins");
    p_radix_bin_offsets = metal_make_pipeline(dev, lib, "k_radix_bin_offsets");
    p_radix_scatter_keys  = metal_make_pipeline(dev, lib, "k_radix_scatter_keys");
    p_radix_scatter_pairs = metal_make_pipeline(dev, lib, "k_radix_scatter_pairs");
    p_radix_scatter_pairs_u64 = metal_make_pipeline(dev, lib, "k_radix_scatter_pairs_u64");
    [lib release];
    initialized = true;
}

static constexpr int MP_MAX_LEVELS = 12;

void MetalPrimitives::enc_exclusive_sum_u32(
    id<MTLCommandBuffer> cb, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n)
{
    if (n == 0) return;
    id<MTLDevice> dev = metal_device();

    uint32_t sizes[MP_MAX_LEVELS];
    uint32_t m = n;
    int L = 0;
    while (m > 256u) {
        if (L + 1 >= MP_MAX_LEVELS) {
            fprintf(stderr, "[Metal] exclusive_sum_u32: n=%u exceeds scan hierarchy depth\n", n);
            exit(1);
        }
        sizes[L] = m;
        m = (m + 255u) >> 8u;
        L++;
    }
    sizes[L] = m;

    // Ensure per-level scratch buffers.
    for (int l = 0; l <= L; l++) {
        uint32_t nb = (sizes[l] + 255u) >> 8u;
        if (nb == 0u) nb = 1u;
        scan_sum[0][l].ensure(dev, (size_t)nb * sizeof(uint32_t));
        if (l >= 1) scan_out[0][l].ensure(dev, (size_t)sizes[l] * sizeof(uint32_t));
    }

    // Single encoder reused across all dependent scan passes.
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    int dispatch_idx = 0;
    for (int l = 0; l <= L; l++) {
        id<MTLBuffer> in_b  = (l == 0) ? src : scan_sum[0][l - 1].buf;
        id<MTLBuffer> out_b = (l == 0) ? dst : scan_out[0][l].buf;
        id<MTLBuffer> sum_b = scan_sum[0][l].buf;
        uint32_t grid = (sizes[l] + 255u) >> 8u;
        uint32_t len = sizes[l];

        if (dispatch_idx > 0) metal_enc_barrier(enc);
        [enc setComputePipelineState:p_scan_block];
        [enc setBuffer:in_b  offset:0 atIndex:0];
        [enc setBuffer:out_b offset:0 atIndex:1];
        [enc setBuffer:sum_b offset:0 atIndex:2];
        [enc setBytes:&len length:sizeof(len) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        dispatch_idx++;
    }

    for (int l = L - 1; l >= 0; l--) {
        id<MTLBuffer> out_b  = (l == 0) ? dst : scan_out[0][l].buf;
        id<MTLBuffer> pref_b = scan_out[0][l + 1].buf;
        uint32_t len = sizes[l];
        uint32_t grid = (sizes[l] + 255u) >> 8u;

        metal_enc_barrier(enc);
        [enc setComputePipelineState:p_add_block];
        [enc setBuffer:out_b  offset:0 atIndex:0];
        [enc setBuffer:pref_b offset:0 atIndex:1];
        [enc setBytes:&len length:sizeof(len) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc endEncoding];
}

void MetalPrimitives::enc_exclusive_sum_i32(
    id<MTLCommandBuffer> cb, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n)
{
    // Two's-complement addition is bitwise identical for signed/unsigned scans.
    enc_exclusive_sum_u32(cb, src, dst, n);
}

void MetalPrimitives::enc_exclusive_scan_dfa(
    id<MTLCommandBuffer> cb, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n)
{
    if (n == 0) return;
    id<MTLDevice> dev = metal_device();

    uint32_t sizes[MP_MAX_LEVELS];
    uint32_t m = n;
    int L = 0;
    while (m > 256u) {
        if (L + 1 >= MP_MAX_LEVELS) {
            fprintf(stderr, "[Metal] exclusive_scan_dfa: n=%u exceeds scan hierarchy depth\n", n);
            exit(1);
        }
        sizes[L] = m;
        m = (m + 255u) >> 8u;
        L++;
    }
    sizes[L] = m;

    for (int l = 0; l <= L; l++) {
        uint32_t nb = (sizes[l] + 255u) >> 8u;
        if (nb == 0u) nb = 1u;
        scan_sum[1][l].ensure(dev, (size_t)nb * sizeof(uint64_t));
        if (l >= 1) scan_out[1][l].ensure(dev, (size_t)sizes[l] * sizeof(uint64_t));
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    int dispatch_idx = 0;
    for (int l = 0; l <= L; l++) {
        id<MTLBuffer> in_b  = (l == 0) ? src : scan_sum[1][l - 1].buf;
        id<MTLBuffer> out_b = (l == 0) ? dst : scan_out[1][l].buf;
        id<MTLBuffer> sum_b = scan_sum[1][l].buf;
        uint32_t grid = (sizes[l] + 255u) >> 8u;
        uint32_t len = sizes[l];

        if (dispatch_idx > 0) metal_enc_barrier(enc);
        [enc setComputePipelineState:p_scan_block_dfa];
        [enc setBuffer:in_b  offset:0 atIndex:0];
        [enc setBuffer:out_b offset:0 atIndex:1];
        [enc setBuffer:sum_b offset:0 atIndex:2];
        [enc setBytes:&len length:sizeof(len) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        dispatch_idx++;
    }

    for (int l = L - 1; l >= 0; l--) {
        id<MTLBuffer> out_b  = (l == 0) ? dst : scan_out[1][l].buf;
        id<MTLBuffer> pref_b = scan_out[1][l + 1].buf;
        uint32_t len = sizes[l];
        uint32_t grid = (sizes[l] + 255u) >> 8u;

        metal_enc_barrier(enc);
        [enc setComputePipelineState:p_add_block_dfa];
        [enc setBuffer:out_b  offset:0 atIndex:0];
        [enc setBuffer:pref_b offset:0 atIndex:1];
        [enc setBytes:&len length:sizeof(len) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc endEncoding];
}

void MetalPrimitives::enc_radix_sort_keys_u32(
    id<MTLCommandBuffer> cb, id<MTLBuffer> keys_in, id<MTLBuffer> keys_out, uint32_t n)
{
    if (n == 0) return;
    id<MTLDevice> dev = metal_device();
    if (n == 1) {
        metal_blit_copy(cb, keys_out, keys_in, sizeof(uint32_t));
        return;
    }
    uint32_t num_blocks = (n + 255u) >> 8u;
    radix_keys_a.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_keys_b.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_ranks.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_hist.ensure(dev, ((size_t)num_blocks * 16u + 16u) * sizeof(uint32_t));
    radix_bin_offsets.ensure(dev, 16u * sizeof(uint32_t));

    id<MTLBuffer> kA = radix_keys_a.buf;
    id<MTLBuffer> kB = radix_keys_b.buf;
    id<MTLBuffer> cur = keys_in;
    bool need_copy = false;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    int dispatch_idx = 0;

    for (uint32_t pass = 0; pass < 8u; pass++) {
        uint32_t shift = pass * 4u;
        uint32_t mask = 15u;
        id<MTLBuffer> dest;
        if (pass == 7u) {
            if (keys_out != cur) {
                dest = keys_out;
            } else {
                dest = (cur == kA) ? kB : kA;
                need_copy = true;
            }
        } else {
            dest = (pass % 2u == 0u) ? kA : kB;
        }

        if (dispatch_idx > 0) metal_enc_barrier(enc);
        [enc setComputePipelineState:p_radix_hist_rank];
        [enc setBuffer:cur offset:0 atIndex:0];
        [enc setBuffer:radix_ranks.buf offset:0 atIndex:1];
        [enc setBuffer:radix_hist.buf offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc setBytes:&shift length:sizeof(shift) atIndex:4];
        [enc setBytes:&mask length:sizeof(mask) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        metal_enc_barrier(enc);
        [enc setComputePipelineState:p_radix_scan_bins];
        [enc setBuffer:radix_hist.buf offset:0 atIndex:0];
        [enc setBytes:&num_blocks length:sizeof(num_blocks) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        metal_enc_barrier(enc);
        [enc setComputePipelineState:p_radix_bin_offsets];
        [enc setBuffer:radix_hist.buf offset:0 atIndex:0];
        [enc setBuffer:radix_bin_offsets.buf offset:0 atIndex:1];
        [enc setBytes:&num_blocks length:sizeof(num_blocks) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];

        metal_enc_barrier(enc);
        [enc setComputePipelineState:p_radix_scatter_keys];
        [enc setBuffer:cur offset:0 atIndex:0];
        [enc setBuffer:radix_ranks.buf offset:0 atIndex:1];
        [enc setBuffer:radix_hist.buf offset:0 atIndex:2];
        [enc setBuffer:radix_bin_offsets.buf offset:0 atIndex:3];
        [enc setBuffer:dest offset:0 atIndex:4];
        [enc setBytes:&n length:sizeof(n) atIndex:5];
        [enc setBytes:&shift length:sizeof(shift) atIndex:6];
        [enc setBytes:&mask length:sizeof(mask) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        dispatch_idx = 1;
        cur = dest;
    }
    [enc endEncoding];
    if (need_copy) metal_blit_copy(cb, keys_out, cur, (size_t)n * sizeof(uint32_t));
}

void MetalPrimitives::enc_radix_sort_pairs_u32(
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> keys_in, id<MTLBuffer> keys_out,
    id<MTLBuffer> vals_in, id<MTLBuffer> vals_out,
    uint32_t n, uint32_t end_bit)
{
    if (n == 0) return;
    if (end_bit > 32u) end_bit = 32u;
    uint32_t passes = (end_bit + 3u) >> 2u;

    id<MTLDevice> dev = metal_device();
    if (n == 1 || passes == 0u) {
        metal_blit_copy(cb, keys_out, keys_in, (size_t)n * sizeof(uint32_t));
        metal_blit_copy(cb, vals_out, vals_in, (size_t)n * sizeof(uint32_t));
        return;
    }

    uint32_t num_blocks = (n + 255u) >> 8u;
    radix_keys_a.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_keys_b.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_vals_a.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_vals_b.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_ranks.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_hist.ensure(dev, ((size_t)num_blocks * 16u + 16u) * sizeof(uint32_t));
    radix_bin_offsets.ensure(dev, 16u * sizeof(uint32_t));

    id<MTLBuffer> kA = radix_keys_a.buf, kB = radix_keys_b.buf;
    id<MTLBuffer> vA = radix_vals_a.buf, vB = radix_vals_b.buf;
    id<MTLBuffer> cur_k = keys_in, cur_v = vals_in;
    bool copy_k = false, copy_v = false;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    int dispatch_idx = 0;

    for (uint32_t pass = 0; pass < passes; pass++) {
        uint32_t shift = pass * 4u;
        uint32_t rem = end_bit - shift;
        uint32_t mask = (rem >= 4u) ? 15u : ((1u << rem) - 1u);
        id<MTLBuffer> dest_k, dest_v;
        bool last = (pass + 1u == passes);
        if (last) {
            if (keys_out != cur_k) {
                dest_k = keys_out;
            } else {
                dest_k = (cur_k == kA) ? kB : kA;
                copy_k = true;
            }
            if (vals_out != cur_v) {
                dest_v = vals_out;
            } else {
                dest_v = (cur_v == vA) ? vB : vA;
                copy_v = true;
            }
        } else {
            bool even = ((pass & 1u) == 0u);
            dest_k = even ? kA : kB;
            dest_v = even ? vA : vB;
        }

        if (dispatch_idx > 0) metal_enc_barrier(enc);
        [enc setComputePipelineState:p_radix_hist_rank];
        [enc setBuffer:cur_k offset:0 atIndex:0];
        [enc setBuffer:radix_ranks.buf offset:0 atIndex:1];
        [enc setBuffer:radix_hist.buf offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc setBytes:&shift length:sizeof(shift) atIndex:4];
        [enc setBytes:&mask length:sizeof(mask) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        metal_enc_barrier(enc);
        [enc setComputePipelineState:p_radix_scan_bins];
        [enc setBuffer:radix_hist.buf offset:0 atIndex:0];
        [enc setBytes:&num_blocks length:sizeof(num_blocks) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        metal_enc_barrier(enc);
        [enc setComputePipelineState:p_radix_bin_offsets];
        [enc setBuffer:radix_hist.buf offset:0 atIndex:0];
        [enc setBuffer:radix_bin_offsets.buf offset:0 atIndex:1];
        [enc setBytes:&num_blocks length:sizeof(num_blocks) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];

        metal_enc_barrier(enc);
        [enc setComputePipelineState:p_radix_scatter_pairs];
        [enc setBuffer:cur_k offset:0 atIndex:0];
        [enc setBuffer:cur_v offset:0 atIndex:1];
        [enc setBuffer:radix_ranks.buf offset:0 atIndex:2];
        [enc setBuffer:radix_hist.buf offset:0 atIndex:3];
        [enc setBuffer:radix_bin_offsets.buf offset:0 atIndex:4];
        [enc setBuffer:dest_k offset:0 atIndex:5];
        [enc setBuffer:dest_v offset:0 atIndex:6];
        [enc setBytes:&n length:sizeof(n) atIndex:7];
        [enc setBytes:&shift length:sizeof(shift) atIndex:8];
        [enc setBytes:&mask length:sizeof(mask) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        dispatch_idx = 1;
        cur_k = dest_k;
        cur_v = dest_v;
    }
    [enc endEncoding];
    if (copy_k) metal_blit_copy(cb, keys_out, cur_k, (size_t)n * sizeof(uint32_t));
    if (copy_v) metal_blit_copy(cb, vals_out, cur_v, (size_t)n * sizeof(uint32_t));
}

void MetalPrimitives::enc_radix_sort_pairs_u64(
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> keys_in, id<MTLBuffer> keys_out,
    id<MTLBuffer> vals_in, id<MTLBuffer> vals_out,
    uint32_t n, uint32_t end_bit)
{
    if (n == 0) return;
    if (end_bit > 64u) end_bit = 64u;
    uint32_t passes = (end_bit + 3u) >> 2u;

    id<MTLDevice> dev = metal_device();
    if (n == 1 || passes == 0u) {
        metal_blit_copy(cb, keys_out, keys_in, (size_t)n * sizeof(uint64_t));
        metal_blit_copy(cb, vals_out, vals_in, (size_t)n * sizeof(uint32_t));
        return;
    }

    uint32_t num_blocks = (n + 255u) >> 8u;
    radix_keys64_a.ensure(dev, (size_t)n * sizeof(uint64_t));
    radix_keys64_b.ensure(dev, (size_t)n * sizeof(uint64_t));
    radix_vals_a.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_vals_b.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_ranks.ensure(dev, (size_t)n * sizeof(uint32_t));
    radix_hist.ensure(dev, ((size_t)num_blocks * 16u + 16u) * sizeof(uint32_t));
    radix_bin_offsets.ensure(dev, 16u * sizeof(uint32_t));

    id<MTLBuffer> kA = radix_keys64_a.buf, kB = radix_keys64_b.buf;
    id<MTLBuffer> vA = radix_vals_a.buf, vB = radix_vals_b.buf;
    id<MTLBuffer> cur_k = keys_in, cur_v = vals_in;
    bool copy_k = false, copy_v = false;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    int dispatch_idx = 0;

    for (uint32_t pass = 0; pass < passes; pass++) {
        uint32_t shift = pass * 4u;
        uint32_t rem = end_bit - shift;
        uint32_t mask = (rem >= 4u) ? 15u : ((1u << rem) - 1u);
        id<MTLBuffer> dest_k, dest_v;
        bool last = (pass + 1u == passes);
        if (last) {
            if (keys_out != cur_k) {
                dest_k = keys_out;
            } else {
                dest_k = (cur_k == kA) ? kB : kA;
                copy_k = true;
            }
            if (vals_out != cur_v) {
                dest_v = vals_out;
            } else {
                dest_v = (cur_v == vA) ? vB : vA;
                copy_v = true;
            }
        } else {
            bool even = ((pass & 1u) == 0u);
            dest_k = even ? kA : kB;
            dest_v = even ? vA : vB;
        }

        if (dispatch_idx > 0) metal_enc_barrier(enc);
        [enc setComputePipelineState:p_radix_hist_rank_u64];
        [enc setBuffer:cur_k offset:0 atIndex:0];
        [enc setBuffer:radix_ranks.buf offset:0 atIndex:1];
        [enc setBuffer:radix_hist.buf offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc setBytes:&shift length:sizeof(shift) atIndex:4];
        [enc setBytes:&mask length:sizeof(mask) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        metal_enc_barrier(enc);
        [enc setComputePipelineState:p_radix_scan_bins];
        [enc setBuffer:radix_hist.buf offset:0 atIndex:0];
        [enc setBytes:&num_blocks length:sizeof(num_blocks) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        metal_enc_barrier(enc);
        [enc setComputePipelineState:p_radix_bin_offsets];
        [enc setBuffer:radix_hist.buf offset:0 atIndex:0];
        [enc setBuffer:radix_bin_offsets.buf offset:0 atIndex:1];
        [enc setBytes:&num_blocks length:sizeof(num_blocks) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];

        metal_enc_barrier(enc);
        [enc setComputePipelineState:p_radix_scatter_pairs_u64];
        [enc setBuffer:cur_k offset:0 atIndex:0];
        [enc setBuffer:cur_v offset:0 atIndex:1];
        [enc setBuffer:radix_ranks.buf offset:0 atIndex:2];
        [enc setBuffer:radix_hist.buf offset:0 atIndex:3];
        [enc setBuffer:radix_bin_offsets.buf offset:0 atIndex:4];
        [enc setBuffer:dest_k offset:0 atIndex:5];
        [enc setBuffer:dest_v offset:0 atIndex:6];
        [enc setBytes:&n length:sizeof(n) atIndex:7];
        [enc setBytes:&shift length:sizeof(shift) atIndex:8];
        [enc setBytes:&mask length:sizeof(mask) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        dispatch_idx = 1;
        cur_k = dest_k;
        cur_v = dest_v;
    }
    [enc endEncoding];
    if (copy_k) metal_blit_copy(cb, keys_out, cur_k, (size_t)n * sizeof(uint64_t));
    if (copy_v) metal_blit_copy(cb, vals_out, cur_v, (size_t)n * sizeof(uint32_t));
}

// ============================================================
// Free-function wrappers
// ============================================================

void exclusive_sum_u32(id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(metal_global_mutex());
        MetalPrimitives& mp = metal_prim();
        id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
        mp.enc_exclusive_sum_u32(cb, src, dst, n);
        metal_commit_wait(cb);
    }
}

void exclusive_sum_i32(id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(metal_global_mutex());
        MetalPrimitives& mp = metal_prim();
        id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
        mp.enc_exclusive_sum_i32(cb, src, dst, n);
        metal_commit_wait(cb);
    }
}

void exclusive_scan_dfa(id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(metal_global_mutex());
        MetalPrimitives& mp = metal_prim();
        id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
        mp.enc_exclusive_scan_dfa(cb, src, dst, n);
        metal_commit_wait(cb);
    }
}

void radix_sort_keys_u32(id<MTLBuffer> keys_in, id<MTLBuffer> keys_out, uint32_t n) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(metal_global_mutex());
        MetalPrimitives& mp = metal_prim();
        id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
        mp.enc_radix_sort_keys_u32(cb, keys_in, keys_out, n);
        metal_commit_wait(cb);
    }
}

void radix_sort_pairs_u32(id<MTLBuffer> keys_in, id<MTLBuffer> keys_out,
                          id<MTLBuffer> vals_in, id<MTLBuffer> vals_out,
                          uint32_t n, uint32_t end_bit) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(metal_global_mutex());
        MetalPrimitives& mp = metal_prim();
        id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
        mp.enc_radix_sort_pairs_u32(cb, keys_in, keys_out, vals_in, vals_out, n, end_bit);
        metal_commit_wait(cb);
    }
}

void radix_sort_pairs_u64(id<MTLBuffer> keys_in, id<MTLBuffer> keys_out,
                          id<MTLBuffer> vals_in, id<MTLBuffer> vals_out,
                          uint32_t n, uint32_t end_bit) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(metal_global_mutex());
        MetalPrimitives& mp = metal_prim();
        id<MTLCommandBuffer> cb = [metal_queue() commandBuffer];
        mp.enc_radix_sort_pairs_u64(cb, keys_in, keys_out, vals_in, vals_out, n, end_bit);
        metal_commit_wait(cb);
    }
}
