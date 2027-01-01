#include "common_metal.h"
#include "vfs_metal.h"
#include "pp_exec_types.h"
#include "gpu_frontend_metal.h"
#include "gpu_lexer_metal.h"
#include "cpu_ref_lexer_idx.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>

#ifndef METAL_SRC_DIR
#define METAL_SRC_DIR "metal"
#endif
#ifndef GPUCC_REPO_DIR
#define GPUCC_REPO_DIR ".."
#endif

static int g_fail = 0;

static void check_cond(bool cond, const std::string& msg) {
    if (!cond) {
        printf("  [FAIL] %s\n", msg.c_str());
        g_fail++;
    }
}

static std::string repo_file(const std::string& rel) {
    return std::string(GPUCC_REPO_DIR) + "/" + rel;
}
static std::string src_file(const std::string& rel) {
    return std::string(METAL_SRC_DIR) + "/" + rel;
}

static std::string real_abs(const std::string& p) {
    char buf[4096];
    if (!realpath(p.c_str(), buf)) return p;
    return std::string(buf);
}

static bool write_text(const std::string& path, const std::string& content) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fwrite(content.data(), 1, content.size(), f);
    fclose(f);
    return true;
}

static void rm_rf(const std::string& path) {
    struct stat st{};
    if (lstat(path.c_str(), &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR* d = opendir(path.c_str());
        if (d) {
            struct dirent* de;
            while ((de = readdir(d))) {
                if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
                rm_rf(path + "/" + de->d_name);
            }
            closedir(d);
        }
        rmdir(path.c_str());
    } else {
        unlink(path.c_str());
    }
}

// ============================================================
// Real clang -E -P oracle
// ============================================================
struct TokenCheckResult {
    uint32_t mismatches = 0;
    uint32_t compared = 0;
    std::string detail;
};

static TokenCheckResult compare_tokens_gpu_ref(
    const MetalTokenStreamSoA& ts,
    const CpuRefResult& ref,
    const std::string& ref_src,
    const std::string& label)
{
    TokenCheckResult r;
    if (ts.total_tokens != (uint32_t)ref.tokens.size()) {
        r.mismatches++;
        char buf[256];
        snprintf(buf, sizeof(buf), "%s: token count mismatch GPU=%u REF=%zu\n",
                 label.c_str(), ts.total_tokens, ref.tokens.size());
        r.detail = buf;
        uint32_t lim = (uint32_t)std::min<size_t>(ts.total_tokens, ref.tokens.size());
        for (uint32_t i = 0; i < lim; i++) {
            const CpuToken& rt = ref.tokens[i];
            uint8_t kg = ts.d_kind[i];
            bool bad = (kg != rt.kind);
            if (!bad && (kg == TK_IDENT || kg == TK_STR)) {
                uint32_t glen = ts.d_len[i];
                if (glen != rt.len || memcmp(ts.d_src + ts.d_off[i], ref_src.data() + rt.off, glen) != 0) bad = true;
                if (ts.d_val[i] != rt.val) bad = true;
            } else if (!bad && (kg == TK_INT || kg == TK_FLOAT || kg == TK_CHAR)) {
                if (ts.d_val[i] != rt.val || (kg != TK_CHAR && ts.d_flags[i] != rt.flags)) bad = true;
            }
            if (bad) {
                auto show = [&](uint32_t j) {
                    char b2[128];
                    uint32_t l = std::min<uint32_t>(ts.d_len[j], 30u);
                    snprintf(b2, sizeof(b2), "%.*s", (int)l, ts.d_src + ts.d_off[j]);
                    return std::string(b2);
                };
                char b3[1024];
                snprintf(b3, sizeof(b3), "first diff at %u: GPU kind=%u '%s' val=%llu flags=%u | REF kind=%u '%.*s' val=%llu flags=%u\n",
                         i, kg, show(i).c_str(), (unsigned long long)ts.d_val[i], ts.d_flags[i],
                         rt.kind, (int)std::min<uint32_t>(rt.len, 30u), ref_src.data() + rt.off,
                         (unsigned long long)rt.val, rt.flags);
                r.detail += b3;
                uint32_t from = (i > 8u) ? i - 8u : 0u;
                for (uint32_t j = from; j < std::min<uint32_t>(i + 12u, lim); j++) {
                    char b4[512];
                    const CpuToken& rj = ref.tokens[j];
                    snprintf(b4, sizeof(b4), "  [%u] G(k=%u '%.*s') R(k=%u '%.*s')\n",
                             j, ts.d_kind[j], (int)std::min<uint32_t>(ts.d_len[j], 24u), ts.d_src + ts.d_off[j],
                             rj.kind, (int)std::min<uint32_t>(rj.len, 24u), ref_src.data() + rj.off);
                    r.detail += b4;
                }
                break;
            }
        }
        return r;
    }
    for (size_t i = 0; i < ref.tokens.size(); i++) {
        r.compared++;
        const CpuToken& rt = ref.tokens[i];
        uint8_t kg = ts.d_kind[i];
        uint32_t goff = ts.d_off[i], glen = ts.d_len[i];
        const char* gs = ts.d_src + goff;
        const char* rs = ref_src.data() + rt.off;
        bool bad = false;
        std::string why;
        if (kg != rt.kind) {
            bad = true; why = "kind";
        } else if (kg == TK_IDENT) {
            if (glen != rt.len || memcmp(gs, rs, glen) != 0) { bad = true; why = "ident spelling"; }
            else if (ts.d_val[i] != rt.val) { bad = true; why = "ident hash"; }
        } else if (kg == TK_INT || kg == TK_FLOAT) {
            if (ts.d_val[i] != rt.val) { bad = true; why = "number val"; }
            else if (ts.d_flags[i] != rt.flags) { bad = true; why = "number flags"; }
        } else if (kg == TK_CHAR) {
            if (ts.d_val[i] != rt.val) { bad = true; why = "char val"; }
            if (ts.d_flags[i] != rt.flags) { bad = true; why = "char flags"; }
        } else if (kg == TK_STR) {
            if (glen != rt.len || memcmp(gs, rs, glen) != 0) { bad = true; why = "string spelling"; }
        }
        if (bad) {
            r.mismatches++;
            if (r.detail.size() < 4000) {
                char buf[512];
                std::string gtxt(gs, std::min<uint32_t>(glen, 60u));
                std::string rtxt(rs, std::min<uint32_t>(rt.len, 60u));
                snprintf(buf, sizeof(buf),
                         "%s token[%zu] mismatch (%s): GPU kind=%u flags=%u val=%llu len=%u '%s' | REF kind=%u flags=%u val=%llu len=%u '%s'\n",
                         label.c_str(), i, why.c_str(), kg, ts.d_flags[i],
                         (unsigned long long)ts.d_val[i], glen, gtxt.c_str(),
                         rt.kind, rt.flags, (unsigned long long)rt.val, rt.len, rtxt.c_str());
                r.detail += buf;
            }
            if (r.mismatches >= 8u) break;
        }
    }
    return r;
}

static uint32_t count_unmatched_braces_gpu(const MetalTokenStreamSoA& ts) {
    uint32_t unmatched = 0;
    for (uint32_t i = 0; i < ts.total_tokens; i++) {
        if (ts.d_kind[i] == TK_LBRACE || ts.d_kind[i] == TK_RBRACE) {
            if (ts.d_match[i] == UINT32_MAX) unmatched++;
        }
    }
    return unmatched;
}

static uint32_t count_unmatched_braces_ref(const CpuRefResult& ref) {
    uint32_t unmatched = 0;
    for (const auto& t : ref.tokens) {
        if (t.kind == TK_LBRACE || t.kind == TK_RBRACE) {
            if (t.match == UINT32_MAX) unmatched++;
        }
    }
    return unmatched;
}

// Runs a disk-backed frontend differential test for 1+ TUs.
static bool run_differential_case(
    const std::string& label,
    const std::vector<std::string>& tu_paths,
    const std::vector<std::string>& inc_dirs,
    const std::vector<std::string>& defines,
    const std::vector<std::string>& force_includes = {},
    MetalFrontendProfile* out_prof = nullptr,
    std::string* out_pp = nullptr)
{
    printf("\n--- Differential case: %s ---\n", label.c_str());
    int fails_before = g_fail;
    uint32_t num_tus = (uint32_t)tu_paths.size();

    std::vector<std::string> abs_tus, abs_incs, abs_force;
    for (auto& p : tu_paths) abs_tus.push_back(real_abs(p));
    for (auto& p : inc_dirs) abs_incs.push_back(real_abs(p));
    for (auto& p : force_includes) abs_force.push_back(real_abs(p));

    MetalVfs vfs;
    HostVfsBuilder b;
    std::vector<int32_t> roots = b.build_and_upload(
        abs_tus, abs_incs, "", defines, vfs, abs_force, /*nostdinc=*/true);
    check_cond(roots.size() == num_tus, label + ": VFS roots built");
    for (uint32_t i = 0; i < num_tus; i++) {
        check_cond(roots.size() > i && roots[i] >= 0, label + ": TU root " + std::to_string(i) + " present");
    }
    if (vfs.num_files == 0) return false;

    // Reference clang -E -P output for each TU, separated by NUL.
    std::string ref_concat;
    ref_concat.reserve(1u << 20);
    for (uint32_t i = 0; i < num_tus; i++) {
        std::string out;
        std::string cmd = "/usr/bin/clang -E -P -std=gnu99 -nostdinc -w ";
        for (const auto& d : abs_incs) cmd += "-I '" + d + "' ";
        for (const auto& def : defines) cmd += "-D '" + def + "' ";
        for (const auto& fi : abs_force) cmd += "-include '" + fi + "' ";
        cmd += "'" + abs_tus[i] + "' 2>/dev/null";
        FILE* p = popen(cmd.c_str(), "r");
        bool ok = false;
        if (p) {
            char buf[16384];
            size_t n;
            while ((n = fread(buf, 1, sizeof(buf), p)) > 0) out.append(buf, n);
            ok = (pclose(p) == 0);
        }
        check_cond(ok, label + ": clang -E succeeded for TU " + std::to_string(i));
        ref_concat += out;
        ref_concat.push_back('\0');
    }

    size_t tus_bytes = (size_t)std::max<uint32_t>(num_tus, 1u) * sizeof(TuDesc);
    id<MTLBuffer> d_tus = [metal_device() newBufferWithLength:tus_bytes
                                                      options:MTLResourceStorageModeShared];
    TuDesc* td = (TuDesc*)[d_tus contents];
    memset(td, 0, tus_bytes);
    for (uint32_t i = 0; i < num_tus; i++) {
        td[i].tu_id = i;
        td[i].vfs_file_id = roots[i];
    }

    MetalTokenStreamSoA ts;
    MetalFrontendProfile prof;
    gpu_run_frontend_metal(vfs, d_tus, num_tus, ts, prof);
    if (out_prof) *out_prof = prof;
    if (out_pp) {
        out_pp->assign(ts.d_src ? ts.d_src : "", ts.src_size);
    }

    CpuRefResult ref = cpu_ref_lex_and_index(ref_concat.data(), (uint32_t)ref_concat.size(), num_tus);
    TokenCheckResult tr = compare_tokens_gpu_ref(ts, ref, ref_concat, label);
    if (tr.mismatches) {
        printf("  [FAIL] %s token mismatches=%u/%u\n%s", label.c_str(),
               tr.mismatches, tr.compared, tr.detail.c_str());
        g_fail++;
    } else {
        printf("  [OK] %s: 0 token mismatches vs clang -E (%u tokens, %u TUs)\n",
               label.c_str(), tr.compared, num_tus);
    }
    uint32_t ub_gpu = count_unmatched_braces_gpu(ts);
    uint32_t ub_ref = count_unmatched_braces_ref(ref);
    check_cond(ub_gpu == 0u, label + ": 0 unmatched braces on GPU");
    check_cond(ub_ref == 0u, label + ": 0 unmatched braces in clang oracle");
    if (ub_gpu || ub_ref) {
        printf("  [FAIL] unmatched braces: GPU=%u REF=%u\n", ub_gpu, ub_ref);
    }

    for (uint32_t i = 0; i < num_tus; i++) {
        check_cond(td[i].pp_len > 0u, label + ": TuDesc pp_len > 0 for TU " + std::to_string(i));
        if (td[i].pp_len > 0u) {
            uint32_t endoff = td[i].pp_off + td[i].pp_len;
            bool in_bounds = (endoff <= ts.src_size);
            check_cond(in_bounds, label + ": TU " + std::to_string(i) + " pp span in bounds");
            check_cond(in_bounds && ts.d_src[endoff - 1u] == '\0',
                       label + ": TU " + std::to_string(i) + " exact NUL terminator at pp_off+pp_len-1");
        }
    }
    printf("  Profile: pp0=%.3f p1=%.3f p2=%.3f dfa=%.3f tok=%.3f idx=%.3f totalGPU=%.3f wall=%.3f ms | chunks=%u ppMB=%.2f tokens=%u\n",
           prof.pp_pass0_ms, prof.pp_pass1_ms, prof.pp_pass2_ms,
           prof.lex_dfa_ms, prof.lex_tok_ms, prof.struct_idx_ms,
           prof.total_gpu_ms, prof.total_wall_ms, prof.total_chunks,
           (double)prof.total_pp_bytes / (1024.0 * 1024.0), prof.total_tokens);

    metal_ts_release(ts);
    [d_tus release];
    vfs.release();
    bool pass = (g_fail == fails_before);
    printf("  Case %s: %s\n", label.c_str(), pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================
// Test 1: C99 Preprocessor Torture Suite
// ============================================================
static bool run_test_torture() {
    printf("\n=== Phase 2B Test 1: C99 Preprocessor Torture Suite vs clang -E ===\n");
    int fails_before = g_fail;
    std::string dir = real_abs(src_file("testdata/pp_torture"));
    run_differential_case(
        "pp_torture",
        {dir + "/main.c"},
        {dir + "/inc", dir + "/inc2"},
        {});
    run_differential_case(
        "pp_torture_force_include",
        {dir + "/force_main.c"},
        {dir + "/inc"},
        {},
        {dir + "/force_inc.h"});
    bool pass = (g_fail == fails_before);
    printf("Test 1: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================
// Test 1b: Targeted Phase 2B regression suite vs clang -E
// ============================================================
static bool run_test_regressions() {
    printf("\n=== Phase 2B Test 1b: Targeted Regression Suite vs clang -E ===\n");
    int fails_before = g_fail;
    std::string dir = real_abs(src_file("testdata/pp_p2b_regress"));
    run_differential_case(
        "pp_p2b_regress_macro_semantics",
        {dir + "/main.c"},
        {dir + "/inc"},
        {});
    run_differential_case(
        "pp_p2b_regress_force_dup",
        {dir + "/force_main.c"},
        {dir + "/inc"},
        {},
        {dir + "/inc/force_dup.h", dir + "/inc/force_dup.h"});
    bool pass = (g_fail == fails_before);
    printf("Test 1b: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================
// Test 2: Real repo sources end-to-end vs clang -E
// ============================================================
static bool run_test_real_files() {
    printf("\n=== Phase 2B Test 2: Real Repo Sources End-to-End vs clang -E ===\n");
    int fails_before = g_fail;
    std::vector<std::string> inc_dirs = {
        real_abs(src_file("test_inc")),
        real_abs(repo_file("include"))
    };
    std::vector<std::string> defines = {"__GNUC__=13"};
    std::string t_c99 = real_abs(repo_file("tests/c99_torture.c"));
    std::string t_kern = real_abs(repo_file("tests/kernel_features_test.c"));
    std::string t_asm = real_abs(repo_file("tests/asm_torture.c"));

    run_differential_case("c99_torture.c", {t_c99}, inc_dirs, defines);
    run_differential_case("kernel_features_test.c", {t_kern}, inc_dirs, defines);
    run_differential_case("asm_torture.c", {t_asm}, inc_dirs, defines);
    run_differential_case("multi-TU batch (3 files)",
                          {t_c99, t_kern, t_asm}, inc_dirs, defines);

    bool pass = (g_fail == fails_before);
    printf("Test 2: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================
// Benchmark: 100 / 500 TU end-to-end frontend vs clang -E
// ============================================================
static std::string make_bench_header_sub() {
    std::string s;
    s += "#ifndef BENCH_SUB_H\n#define BENCH_SUB_H 1\n";
    s += "#define SUB_VAL_0 0\n#define SUB_VAL_1 1\n#define SUB_VAL_2 2\n#define SUB_VAL_3 3\n";
    s += "#define SUB_ADD(a, b) ((a) + (b))\n";
    s += "#define SUB_MUL(a, b) ((a) * (b))\n";
    s += "#define SUB_SQ(x) SUB_MUL(x, x)\n";
    s += "#define SUB_STR(x) #x\n";
    s += "#define SUB_CAT(a, b) a ## b\n";
    s += "struct SubRec { int a; int b; };\n";
    s += "static inline int sub_fn_0(int x) { return x + 1; }\n";
    s += "static inline int sub_fn_1(int x) { return x * 2; }\n";
    s += "static inline int sub_fn_2(int x) { return x - 3; }\n";
    s += "static inline int sub_fn_3(int x) { return x / 4; }\n";
    s += "#endif\n";
    return s;
}

static std::string make_bench_header_common() {
    std::string s;
    s += "#ifndef BENCH_COMMON_H\n#define BENCH_COMMON_H 1\n";
    s += "#include <bench_sub.h>\n";
    for (int i = 0; i < 24; i++) {
        char line[256];
        switch (i % 6) {
            case 0:
                snprintf(line, sizeof(line), "#define CMN_OBJ_%d %d\n", i, i * 7 + 3);
                break;
            case 1:
                snprintf(line, sizeof(line), "#define CMN_FN_%d(a, b) ((a) + (b) * %d)\n", i, i);
                break;
            case 2:
                snprintf(line, sizeof(line), "#define CMN_INT_%d 0x%XU\n", i, i * 37 + 11);
                break;
            case 3:
                snprintf(line, sizeof(line), "#define CMN_EMPTY_%d\n", i);
                break;
            case 4:
                snprintf(line, sizeof(line), "#define CMN_STR_%d(x) #x \"#%d\"\n", i, i);
                break;
            default:
                snprintf(line, sizeof(line), "#define CMN_VAR_%d(fmt, ...) printf(fmt, ##__VA_ARGS__)\n", i);
                break;
        }
        s += line;
    }
    for (int k = 0; k < 6; k++) {
        char line[512];
        snprintf(line, sizeof(line),
                 "#if defined(CMN_OBJ_0) && (CMN_OBJ_0 > 0)\n"
                 "#if (0)\n"
                 "#define CMN_DEAD_%d 1\n"
                 "#elif (1 ? 2 : 3) == 2\n"
                 "#define CMN_LIVE_%d (CMN_FN_1(%d, 2))\n"
                 "#else\n"
                 "#define CMN_ALT_%d 1\n"
                 "#endif\n"
                 "#endif\n", k, k, k, k);
        s += line;
    }
    s += "typedef unsigned long bench_u64;\n";
    s += "static inline int common_helper(int x) {\n";
    s += "    int acc = 0;\n";
    s += "    acc += CMN_FN_1(x, 2);\n";
    s += "    acc += CMN_FN_7(x, 3);\n";
    s += "    acc += CMN_FN_13(x, 4);\n";
    s += "    acc += SUB_ADD(x, SUB_VAL_1);\n";
    s += "    return acc;\n";
    s += "}\n";
    for (int i = 0; i < 36; i++) {
        char line[256];
        snprintf(line, sizeof(line),
                 "static inline int common_more_%d(int x) { int r = x * %d + CMN_OBJ_0; r += SUB_SQ(x); return r; }\n",
                 i, i + 5);
        s += line;
    }
    s += "#endif\n";
    return s;
}

static std::string make_bench_tu(int idx) {
    std::string s;
    s += "#include <bench_common.h>\n";
    s += "#include <bench_sub.h>\n";
    char line[512];
    snprintf(line, sizeof(line), "#define TU_%d_VAL %d\n", idx, idx + 1);
    s += line;
    snprintf(line, sizeof(line), "#define TU_%d_FN(a, b) ((a) * 3 + (b))\n", idx);
    s += line;
    snprintf(line, sizeof(line),
             "#if defined(CMN_LIVE_0) && (1 << 4) == 16 && 'A' == 65 && !(-1 < 1U)\n"
             "int tu_%d_cond = 1;\n"
             "#else\n"
             "int tu_%d_cond = 0;\n"
             "#endif\n", idx, idx);
    s += line;
    snprintf(line, sizeof(line),
             "static int tu_%d_fn(int x) {\n"
             "    int r = TU_%d_FN(x, CMN_OBJ_6);\n"
             "    r += CMN_FN_13(x, 4);\n"
             "    r += SUB_SQ(SUB_ADD(x, 3));\n"
             "    r += common_helper(x);\n"
             "    const char *s = CMN_STR_4(hello);\n"
             "    (void)s;\n"
             "    CMN_VAR_5(\"v=%%d\\n\", r);\n"
             "    return r;\n"
             "}\n", idx, idx);
    s += line;
    snprintf(line, sizeof(line),
             "int tu_%d_entry(int y) { return tu_%d_fn(y) + TU_%d_VAL + SUB_VAL_3; }\n",
             idx, idx, idx);
    s += line;
    for (int k = 0; k < 12; k++) {
        snprintf(line, sizeof(line),
                 "static int tu_%d_more_%d(int x) { int r = CMN_FN_1(x, %d); r += CMN_FN_7(x, 2); return r ^ %d; }\n",
                 idx, k, k, k * 3 + 1);
        s += line;
    }
    return s;
}

static void run_benchmark_size(uint32_t num_tus) {
    printf("\n--- Multi-TU E2E Benchmark: %u TUs ---\n", num_tus);
    char tmpl[] = "/tmp/gpucc_p2b_bench_XXXXXX";
    char* base_c = mkdtemp(tmpl);
    if (!base_c) { printf("  [FAIL] mkdtemp\n"); g_fail++; return; }
    std::string base = real_abs(base_c);
    write_text(base + "/bench_sub.h", make_bench_header_sub());
    write_text(base + "/bench_common.h", make_bench_header_common());
    std::vector<std::string> tu_paths;
    for (uint32_t i = 0; i < num_tus; i++) {
        char name[64];
        snprintf(name, sizeof(name), "/tu_%04u.c", i);
        std::string p = base + name;
        write_text(p, make_bench_tu((int)i));
        tu_paths.push_back(p);
    }

    MetalVfs vfs;
    HostVfsBuilder b;
    auto t_vfs0 = std::chrono::high_resolution_clock::now();
    std::vector<int32_t> roots = b.build_and_upload(
        tu_paths, {base}, "", {}, vfs, {}, /*nostdinc=*/true);
    auto t_vfs1 = std::chrono::high_resolution_clock::now();
    double vfs_ms = std::chrono::duration<double, std::milli>(t_vfs1 - t_vfs0).count();
    if (roots.size() != num_tus) { printf("  [FAIL] VFS roots\n"); g_fail++; rm_rf(base); return; }

    size_t tus_bytes = (size_t)num_tus * sizeof(TuDesc);
    id<MTLBuffer> d_tus = [metal_device() newBufferWithLength:tus_bytes
                                                      options:MTLResourceStorageModeShared];
    TuDesc* td = (TuDesc*)[d_tus contents];
    memset(td, 0, tus_bytes);
    for (uint32_t i = 0; i < num_tus; i++) {
        td[i].tu_id = i;
        td[i].vfs_file_id = roots[i];
    }

    MetalTokenStreamSoA ts;
    MetalFrontendProfile prof;
    // 3 warmup runs
    for (int r = 0; r < 3; r++) gpu_run_frontend_metal(vfs, d_tus, num_tus, ts, prof);
    const int NRUNS = 5;
    double sums[8] = {0};
    MetalFrontendProfile last{};
    for (int r = 0; r < NRUNS; r++) {
        gpu_run_frontend_metal(vfs, d_tus, num_tus, ts, prof);
        last = prof;
        sums[0] += prof.pp_pass0_ms;
        sums[1] += prof.pp_pass1_ms;
        sums[2] += prof.pp_pass2_ms;
        sums[3] += prof.lex_dfa_ms;
        sums[4] += prof.lex_tok_ms;
        sums[5] += prof.struct_idx_ms;
        sums[6] += prof.total_gpu_ms;
        sums[7] += prof.total_wall_ms;
    }
    for (int k = 0; k < 8; k++) sums[k] /= NRUNS;

    // GPU brace check
    uint32_t unmatched = count_unmatched_braces_gpu(ts);

    // clang -E -P oracle: one invocation over all TU files (fair single-process
    // baseline), output concatenated; compare GPU tokens excluding TU_END EOFs.
    std::string cmd = "/usr/bin/clang -E -P -std=gnu99 -nostdinc -w -I '" + base + "'";
    for (uint32_t i = 0; i < num_tus; i++) cmd += " '" + tu_paths[i] + "'";
    cmd += " 2>/dev/null";
    auto c0 = std::chrono::high_resolution_clock::now();
    std::string ref_out;
    ref_out.reserve((size_t)num_tus * 4096u);
    bool clang_ok = false;
    {
        FILE* p = popen(cmd.c_str(), "r");
        if (p) {
            char buf[16384];
            size_t n;
            while ((n = fread(buf, 1, sizeof(buf), p)) > 0) ref_out.append(buf, n);
            clang_ok = (pclose(p) == 0);
        }
    }
    auto c1 = std::chrono::high_resolution_clock::now();
    double clang_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();

    CpuRefResult ref = cpu_ref_lex_and_index(ref_out.data(), (uint32_t)ref_out.size(), 1);
    // Compare GPU non-EOF token stream against clang concatenated output.
    TokenCheckResult tr;
    uint32_t gi = 0, ri = 0;
    while (gi < ts.total_tokens) {
        uint8_t kg = ts.d_kind[gi];
        if (kg == TK_EOF) { gi++; continue; }
        if (ri >= ref.tokens.size()) {
            tr.mismatches++;
            tr.detail += "GPU has extra tokens beyond clang output\n";
            break;
        }
        const CpuToken& rt = ref.tokens[ri];
        const char* gs = ts.d_src + ts.d_off[gi];
        const char* rs = ref_out.data() + rt.off;
        bool bad = false;
        if (kg != rt.kind) bad = true;
        else if (kg == TK_IDENT) {
            if (ts.d_len[gi] != rt.len || memcmp(gs, rs, ts.d_len[gi]) != 0 || ts.d_val[gi] != rt.val) bad = true;
        } else if (kg == TK_INT || kg == TK_FLOAT) {
            if (ts.d_val[gi] != rt.val || ts.d_flags[gi] != rt.flags) bad = true;
        } else if (kg == TK_CHAR) {
            if (ts.d_val[gi] != rt.val || ts.d_flags[gi] != rt.flags) bad = true;
        } else if (kg == TK_STR) {
            if (ts.d_len[gi] != rt.len || memcmp(gs, rs, ts.d_len[gi]) != 0) bad = true;
        }
        if (bad) {
            tr.mismatches++;
            tr.detail += "token mismatch at GPU index " + std::to_string(gi) +
                         " / REF index " + std::to_string(ri) + "\n";
            if (tr.mismatches >= 8u) break;
        }
        tr.compared++;
        gi++; ri++;
    }
    if (ri != ref.tokens.size()) {
        tr.mismatches++;
        tr.detail += "clang has extra tokens beyond GPU output\n";
    }
    uint32_t ref_unmatched = count_unmatched_braces_ref(ref);

    double pp_mb = (double)last.total_pp_bytes / (1024.0 * 1024.0);
    printf("  VFS               : %8.3f ms host build (%.2f MB, %u files)\n",
           vfs_ms, (double)vfs.data_size / (1024.0 * 1024.0), vfs.num_files);
    printf("  PP_Pass0          : %8.3f ms\n", sums[0]);
    printf("  PP_Pass1          : %8.3f ms\n", sums[1]);
    printf("  PP_Pass2          : %8.3f ms\n", sums[2]);
    printf("  Lexer (DFA)       : %8.3f ms\n", sums[3]);
    printf("  Lexer (tokens)    : %8.3f ms\n", sums[4]);
    printf("  Structural Index  : %8.3f ms\n", sums[5]);
    printf("  Total GPU         : %8.3f ms\n", sums[6]);
    printf("  Total Wall        : %8.3f ms\n", sums[7]);
    printf("  Preprocessed      : %.2f MB (%u chunks, %u tokens)\n",
           pp_mb, last.total_chunks, last.total_tokens);
    printf("  Pass2 scratch peak: %8.3f MiB (%u persistent workers)\n",
           (double)last.peak_p2_scratch_bytes / (1024.0 * 1024.0), last.p2_workers);
    printf("  Unmatched braces  : GPU=%u REF=%u\n", unmatched, ref_unmatched);
    printf("  clang -E -P       : %8.3f ms (wall, %u TUs)\n", clang_ms, num_tus);
    printf("  Speedup vs clang  : %7.2fx (GPU) / %7.2fx (wall)\n",
           clang_ms / (sums[6] + 1e-9), clang_ms / (sums[7] + 1e-9));
    if (!clang_ok) { printf("  [FAIL] clang -E oracle failed\n"); g_fail++; }
    if (tr.mismatches) {
        printf("  [FAIL] benchmark token mismatches=%u/%u:\n%s",
               tr.mismatches, tr.compared, tr.detail.c_str());
        g_fail++;
    } else {
        printf("  clang tokens      : 0 mismatches (%u tokens)\n", tr.compared);
    }
    if (unmatched != 0u || ref_unmatched != 0u) {
        printf("  [FAIL] unmatched braces in benchmark\n");
        g_fail++;
    }

    metal_ts_release(ts);
    [d_tus release];
    vfs.release();
    rm_rf(base);
}

static void run_benchmark() {
    printf("\n============================================================\n");
    printf("Apple Metal Phase 2B Full Frontend Benchmark (%s)\n",
           [[metal_device() name] UTF8String]);
    printf("============================================================\n");
    run_benchmark_size(100);
    run_benchmark_size(500);
}

// ============================================================
// Test 3: Pass 2 same-wave chunk dedup cache correctness
// ============================================================
static bool run_test_p2_cache() {
    printf("\n=== Phase 2B Test 3: Pass 2 Same-Wave Cache Correctness ===\n");
    int fails_before = g_fail;
    char tmpl[] = "/tmp/gpucc_p2cache_XXXXXX";
    char* base_c = mkdtemp(tmpl);
    if (!base_c) { printf("  [FAIL] mkdtemp\n"); g_fail++; return false; }
    std::string base = real_abs(base_c);

    const std::string identical_h =
        "#ifndef IDENTICAL_H\n"
        "#define IDENTICAL_H 1\n"
        "#define ID_BASE 7\n"
        "#define ID_ADD(a, b) ((a) + (b))\n"
        "#define ID_MUL(a, b) ((a) * (b))\n"
        "#define ID_NEST(x) ID_ADD(ID_MUL(x, ID_BASE), 3)\n"
        "#define ID_VAL_1 11\n"
        "#define ID_CAT(a, b) a ## b\n"
        "#define ID_STR(x) #x\n"
        "struct IdRec { int a; int b; };\n"
        "static inline int id_fn(int x) {\n"
        "    int r = ID_NEST(x);\n"
        "    r += ID_ADD(x, ID_MUL(x, ID_BASE));\n"
        "    r += ID_CAT(ID_VAL_, 1);\n"
        "    const char *s = ID_STR(identical_marker);\n"
        "    (void)s;\n"
        "    return r;\n"
        "}\n"
        "#endif\n";
    write_text(base + "/identical.h", identical_h);

    // (1) Identical header included by 4 TUs with identical macros -> all
    // followers must hit the cache.
    {
        std::vector<std::string> tus;
        for (int i = 0; i < 4; i++) {
            std::string p = base + "/id_tu" + std::to_string(i) + ".c";
            std::string src = "#include <identical.h>\nint id_entry_" + std::to_string(i) +
                              "(int x) { return id_fn(x) + " + std::to_string(i) + "; }\n";
            write_text(p, src);
            tus.push_back(p);
        }
        MetalFrontendProfile prof{};
        run_differential_case("p2cache_identical_4tu", tus, {base}, {}, {}, &prof);
        printf("  [cache] identical_4tu: reps=%u followers=%u hits=%u\n",
               prof.p2_reps, prof.p2_followers, prof.p2_cache_hits);
        check_cond(prof.p2_reps > 0u, "identical_4tu: cache produced representatives");
        check_cond(prof.p2_followers > 0u, "identical_4tu: cache produced followers");
        check_cond(prof.p2_cache_hits == prof.p2_followers,
                   "identical_4tu: all followers cache-hit");
    }

    // (2) Negative dependency invalidation: TU1 defines a macro that TU0 does
    // not define; header chunk referencing it must MISS in TU1.
    {
        const std::string neg_h =
            "#ifndef NEG_COMMON_H\n"
            "#define NEG_COMMON_H 1\n"
            "#define NEG_ADD(a, b) ((a) + (b))\n"
            "static inline int neg_fn(int x) {\n"
            "    int r = NEG_ADD(x, TU_EXTRA_MACRO);\n"
            "    return r;\n"
            "}\n"
            "#endif\n";
        write_text(base + "/neg_common.h", neg_h);
        write_text(base + "/neg_tu0.c",
                   "#include <neg_common.h>\nint neg0(int x) { return neg_fn(x); }\n");
        write_text(base + "/neg_tu1.c",
                   "#define TU_EXTRA_MACRO 42\n"
                   "#include <neg_common.h>\nint neg1(int x) { return neg_fn(x); }\n");
        MetalFrontendProfile prof{};
        run_differential_case("p2cache_negative_dep",
                              {base + "/neg_tu0.c", base + "/neg_tu1.c"},
                              {base}, {}, {}, &prof);
        printf("  [cache] negative_dep: reps=%u followers=%u hits=%u\n",
               prof.p2_reps, prof.p2_followers, prof.p2_cache_hits);
        check_cond(prof.p2_followers > 0u, "negative_dep: followers present");
        check_cond(prof.p2_cache_hits < prof.p2_followers,
                   "negative_dep: negative dependency caused a cache miss");
    }

    // (3) Positive dependency invalidation: TU1 redefines FOO differently;
    // header chunk using FOO must MISS.
    {
        const std::string pos_h =
            "#ifndef POS_COMMON_H\n"
            "#define POS_COMMON_H 1\n"
            "#define POS_MUL(a, b) ((a) * (b))\n"
            "static inline int pos_fn(int x) {\n"
            "    int r = POS_MUL(x, FOO);\n"
            "    return r + FOO;\n"
            "}\n"
            "#endif\n";
        write_text(base + "/pos_cfg.h", "#define FOO 1\n");
        write_text(base + "/pos_common.h", pos_h);
        write_text(base + "/pos_tu0.c",
                   "#include <pos_cfg.h>\n"
                   "#include <pos_common.h>\n"
                   "int pos0(int x) { return pos_fn(x); }\n");
        write_text(base + "/pos_tu1.c",
                   "#include <pos_cfg.h>\n"
                   "#undef FOO\n"
                   "#define FOO 99\n"
                   "#include <pos_common.h>\n"
                   "int pos1(int x) { return pos_fn(x); }\n");
        MetalFrontendProfile prof{};
        run_differential_case("p2cache_positive_dep",
                              {base + "/pos_tu0.c", base + "/pos_tu1.c"},
                              {base}, {}, {}, &prof);
        printf("  [cache] positive_dep: reps=%u followers=%u hits=%u\n",
               prof.p2_reps, prof.p2_followers, prof.p2_cache_hits);
        check_cond(prof.p2_followers > 0u, "positive_dep: followers present");
        check_cond(prof.p2_cache_hits < prof.p2_followers,
                   "positive_dep: redefined macro caused a cache miss");
    }

    // (4) Volatile builtin __COUNTER__: representative must be uncacheable and
    // followers must fall back to expansion (MISS) with identical output.
    {
        const std::string cnt_h =
            "#ifndef CNT_H\n"
            "#define CNT_H 1\n"
            "#define C_ONE 1\n"
            "static inline int cnt_fn(int x) {\n"
            "    int a = __COUNTER__;\n"
            "    int b = __COUNTER__;\n"
            "    return a * 10 + b + C_ONE + x;\n"
            "}\n"
            "#endif\n";
        write_text(base + "/cnt_common.h", cnt_h);
        write_text(base + "/cnt_tu0.c",
                   "#include <cnt_common.h>\nint cnt0(int x) { return cnt_fn(x); }\n");
        write_text(base + "/cnt_tu1.c",
                   "#include <cnt_common.h>\nint cnt1(int x) { return cnt_fn(x); }\n");
        MetalFrontendProfile prof{};
        run_differential_case("p2cache_counter",
                              {base + "/cnt_tu0.c", base + "/cnt_tu1.c"},
                              {base}, {}, {}, &prof);
        printf("  [cache] counter: reps=%u followers=%u hits=%u\n",
               prof.p2_reps, prof.p2_followers, prof.p2_cache_hits);
        check_cond(prof.p2_followers > 0u, "counter: followers present");
        check_cond(prof.p2_cache_hits < prof.p2_followers,
                   "counter: volatile __COUNTER__ forced a miss");
    }

    // (5) Nested macro + ## token-pasting transitive dependency changed in TU1.
    {
        const std::string paste_h =
            "#ifndef PASTE_H\n"
            "#define PASTE_H 1\n"
            "#define CAT2(a, b) a ## b\n"
            "#define MAKE_NAME(a, b) CAT2(a, b)\n"
            "#define VAL_1 11\n"
            "#define VAL_2 22\n"
            "#define PREFIX 5\n"
            "static inline int paste_fn(int x) {\n"
            "    int r = CAT2(VAL_, PASTE_SUFFIX);\n"
            "    r += MAKE_NAME(VAL_, PASTE_SUFFIX);\n"
            "    r += PREFIX;\n"
            "    return r + x;\n"
            "}\n"
            "#endif\n";
        write_text(base + "/paste_cfg.h",
                   "#define PASTE_SUFFIX 1\n#define PREFIX 5\n");
        write_text(base + "/paste_common.h", paste_h);
        write_text(base + "/paste_tu0.c",
                   "#include <paste_cfg.h>\n"
                   "#include <paste_common.h>\n"
                   "int paste0(int x) { return paste_fn(x); }\n");
        write_text(base + "/paste_tu1.c",
                   "#include <paste_cfg.h>\n"
                   "#undef PASTE_SUFFIX\n"
                   "#define PASTE_SUFFIX 2\n"
                   "#include <paste_common.h>\n"
                   "int paste1(int x) { return paste_fn(x); }\n");
        MetalFrontendProfile prof{};
        run_differential_case("p2cache_paste_dep",
                              {base + "/paste_tu0.c", base + "/paste_tu1.c"},
                              {base}, {}, {}, &prof);
        printf("  [cache] paste_dep: reps=%u followers=%u hits=%u\n",
               prof.p2_reps, prof.p2_followers, prof.p2_cache_hits);
        check_cond(prof.p2_followers > 0u, "paste_dep: followers present");
        check_cond(prof.p2_cache_hits < prof.p2_followers,
                   "paste_dep: token-paste dependency change caused a miss");
    }

    // (6) GPUCC_NO_P2_CACHE disabled vs enabled -> byte-identical preprocessed
    // output (and both match clang -E).
    {
        const std::string parity_h =
            "#ifndef PARITY_H\n"
            "#define PARITY_H 1\n"
            "#define PAR_STEP 4\n"
            "#define PAR_MUL(a, b) ((a) * (b))\n"
            "static inline int par_helper(int x) { return PAR_MUL(x, PAR_STEP); }\n"
            "#define PAR_SEP 1\n"
            "static inline int par_fn(int x) {\n"
            "    int r = PAR_MUL(x, PAR_STEP);\n"
            "    r += PARITY_TWEAK;\n"
            "    return r + par_helper(x);\n"
            "}\n"
            "#endif\n";
        write_text(base + "/parity_common.h", parity_h);
        write_text(base + "/parity_tu0.c",
                   "#include <parity_common.h>\nint par0(int x) { return par_fn(x); }\n");
        write_text(base + "/parity_tu1.c",
                   "#define PARITY_TWEAK 42\n"
                   "#include <parity_common.h>\n"
                   "int par1(int x) { return par_fn(x); }\n");
        std::vector<std::string> tus = {base + "/parity_tu0.c", base + "/parity_tu1.c"};

        unsetenv("GPUCC_NO_P2_CACHE");
        MetalFrontendProfile prof_on{};
        std::string pp_on;
        run_differential_case("p2cache_parity_enabled", tus, {base}, {}, {}, &prof_on, &pp_on);
        printf("  [cache] parity enabled: reps=%u followers=%u hits=%u\n",
               prof_on.p2_reps, prof_on.p2_followers, prof_on.p2_cache_hits);
        check_cond(prof_on.p2_followers > 0u, "parity: cache followers present when enabled");

        setenv("GPUCC_NO_P2_CACHE", "1", 1);
        MetalFrontendProfile prof_off{};
        std::string pp_off;
        run_differential_case("p2cache_parity_disabled", tus, {base}, {}, {}, &prof_off, &pp_off);
        unsetenv("GPUCC_NO_P2_CACHE");
        printf("  [cache] parity disabled: reps=%u followers=%u hits=%u\n",
               prof_off.p2_reps, prof_off.p2_followers, prof_off.p2_cache_hits);
        check_cond(prof_off.p2_followers == 0u && prof_off.p2_reps == 0u,
                   "parity: cache skipped when GPUCC_NO_P2_CACHE=1");
        check_cond(pp_on.size() == pp_off.size() && pp_on == pp_off,
                   "parity: cache-enabled output byte-identical to cache-disabled");
    }

    rm_rf(base);
    bool pass = (g_fail == fails_before);
    printf("Test 3: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================
// Test 4: CPU UMA Pass 1+2 vs GPU Pass 1+2 byte-identical parity
// ============================================================
static bool run_test_uma_p1_parity() {
    printf("\n=== Phase 2B Test 4: CPU UMA Pass 1+2 vs GPU Pass 1+2 Parity ===\n");
    int fails_before = g_fail;
    char tmpl[] = "/tmp/gpucc_uma_p1_XXXXXX";
    char* base_c = mkdtemp(tmpl);
    if (!base_c) { printf("  [FAIL] mkdtemp\n"); g_fail++; return false; }
    std::string base = real_abs(base_c);

    // Shared headers exercise #pragma once, include guards, recursive
    // inclusion, #if/#elif/#else, function-like macros and ## token pasting.
    write_text(base + "/onced.h",
        "#pragma once\n"
        "#include <guarded.h>\n"
        "#define ONCE_BASE 7\n"
        "#define CAT2(a, b) a ## b\n"
        "#define MAKE_V(a, b) CAT2(a, b)\n"
        "#define VAL_1 11\n"
        "#define VAL_2 22\n"
        "#define ONCE_TWEAK 3\n"
        "static inline int once_fn(int x) {\n"
        "    int r = MAKE_V(VAL_, 1) + MAKE_V(VAL_, 2);\n"
        "    r += x * ONCE_BASE + ONCE_TWEAK;\n"
        "    return r;\n"
        "}\n");
    write_text(base + "/guarded.h",
        "#ifndef GUARDED_H\n"
        "#define GUARDED_H 1\n"
        "#include <onced.h>\n"
        "#include <onced.h>\n"
        "#if ONCE_BASE > 5\n"
        "#define GUARDED_FLAG 1\n"
        "#else\n"
        "#define GUARDED_FLAG 0\n"
        "#endif\n"
        "#define GUARDED_MUL(a, b) ((a) * (b))\n"
        "#endif\n");
    write_text(base + "/cond_a.h", "#define COND_PICK 1\n");
    write_text(base + "/cond_b.h", "#define COND_PICK 2\n");
    std::vector<std::string> tus;
    for (int i = 0; i < 3; i++) {
        std::string p = base + "/tu" + std::to_string(i) + ".c";
        std::string src;
        src += "#include <guarded.h>\n";
        src += "#include <guarded.h>\n";
        src += "#include <onced.h>\n";
        if (i == 0) src += "#define USE_COND_A 1\n";
        src += "#if defined(USE_COND_A) && USE_COND_A\n";
        src += "#include <cond_a.h>\n";
        src += "#elif 0\n";
        src += "#include <cond_b.h>\n";
        src += "#else\n";
        src += "#include <cond_b.h>\n";
        src += "#endif\n";
        src += "#if (GUARDED_FLAG && (VAL_1 == 11) && (1U - 2U > 0U))\n";
        src += "#define TU_MODE 1\n";
        src += "#else\n";
        src += "#define TU_MODE 2\n";
        src += "#endif\n";
        src += "#define PRIVATE_TWEAK " + std::to_string(i + 1) + "\n";
        src += "#define TU_CAT(a, b) a ## b\n";
        src += "int TU_CAT(tu_, " + std::to_string(i) + ") = ";
        src += "MAKE_V(VAL_, 2) + COND_PICK + GUARDED_MUL(TU_MODE, PRIVATE_TWEAK) + TU_MODE;\n";
        src += "int tu" + std::to_string(i) + "_fn(int x) { return once_fn(x) + COND_PICK; }\n";
        write_text(p, src);
        tus.push_back(p);
    }

    // Default CPU UMA Pass 1 + Pass 2 (cache enabled) vs GPU Pass 1 + GPU Pass 2.
    unsetenv("GPUCC_GPU_P1");
    unsetenv("GPUCC_GPU_P2");
    unsetenv("GPUCC_NO_P2_CACHE");
    MetalFrontendProfile prof_cpu{};
    std::string pp_cpu;
    run_differential_case("uma_p12_cpu", tus, {base}, {}, {}, &prof_cpu, &pp_cpu);

    setenv("GPUCC_GPU_P1", "1", 1);
    setenv("GPUCC_GPU_P2", "1", 1);
    MetalFrontendProfile prof_gpu{};
    std::string pp_gpu;
    run_differential_case("uma_p12_gpu", tus, {base}, {}, {}, &prof_gpu, &pp_gpu);

    // Same comparison with Pass 2 dedup cache disabled.
    setenv("GPUCC_NO_P2_CACHE", "1", 1);
    MetalFrontendProfile prof_gpu_nc{};
    std::string pp_gpu_nc;
    run_differential_case("uma_p12_gpu_nocache", tus, {base}, {}, {}, &prof_gpu_nc, &pp_gpu_nc);

    unsetenv("GPUCC_GPU_P1");
    unsetenv("GPUCC_GPU_P2");
    MetalFrontendProfile prof_cpu_nc{};
    std::string pp_cpu_nc;
    run_differential_case("uma_p12_cpu_nocache", tus, {base}, {}, {}, &prof_cpu_nc, &pp_cpu_nc);
    unsetenv("GPUCC_NO_P2_CACHE");

    printf("  [p1+p2 parity] cpu pp bytes=%zu gpu pp bytes=%zu | cpu p1=%.3fms p2=%.3fms | gpu p1=%.3fms p2=%.3fms\n",
           pp_cpu.size(), pp_gpu.size(),
           prof_cpu.pp_pass1_ms, prof_cpu.pp_pass2_ms,
           prof_gpu.pp_pass1_ms, prof_gpu.pp_pass2_ms);
    printf("  [p1+p2 parity nocache] cpu pp bytes=%zu gpu pp bytes=%zu | cpu p2=%.3fms gpu p2=%.3fms\n",
           pp_cpu_nc.size(), pp_gpu_nc.size(),
           prof_cpu_nc.pp_pass2_ms, prof_gpu_nc.pp_pass2_ms);
    check_cond(!pp_cpu.empty() && pp_cpu.size() == pp_gpu.size(),
               "uma p1 parity: preprocessed sizes match");
    check_cond(pp_cpu == pp_gpu,
               "uma p1+p2 parity: CPU UMA output byte-identical to GPU Pass 1+2");
    check_cond(prof_cpu.total_chunks == prof_gpu.total_chunks &&
               prof_cpu.total_pp_bytes == prof_gpu.total_pp_bytes &&
               prof_cpu.total_tokens == prof_gpu.total_tokens,
               "uma p1 parity: chunk/byte/token counts match");
    check_cond(prof_cpu.p2_followers > 0u,
               "uma p1+p2 parity: Pass 2 cache active on CPU path");
    check_cond(!pp_cpu_nc.empty() && pp_cpu_nc == pp_gpu_nc,
               "uma p1+p2 parity: CPU UMA byte-identical to GPU Pass 1+2 (cache disabled)");
    check_cond(pp_cpu == pp_cpu_nc,
               "uma p1+p2 parity: CPU cache-enabled byte-identical to cache-disabled");
    check_cond(prof_cpu_nc.p2_reps == 0u && prof_cpu_nc.p2_followers == 0u &&
               prof_gpu_nc.p2_reps == 0u && prof_gpu_nc.p2_followers == 0u,
               "uma p1+p2 parity: cache skipped when GPUCC_NO_P2_CACHE=1 (both paths)");

    rm_rf(base);
    bool pass = (g_fail == fails_before);
    printf("Test 4: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

int main(int argc, char** argv) {
    bool bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    if (bench) {
        run_benchmark();
        printf("\n%s\n", g_fail == 0 ? "BENCHMARK VERIFIED: 0 mismatches" : "BENCHMARK FAILED");
        return g_fail == 0 ? 0 : 1;
    }
    printf("============================================================\n");
    printf("Apple Metal Phase 2B Tests (%s)\n", [[metal_device() name] UTF8String]);
    printf("============================================================\n");
    run_test_torture();
    run_test_regressions();
    run_test_p2_cache();
    run_test_uma_p1_parity();
    run_test_real_files();
    printf("\n============================================================\n");
    if (g_fail == 0) {
        printf("ALL PHASE 2B TESTS PASSED (0 failures)\n");
    } else {
        printf("PHASE 2B TESTS FAILED: %d failures\n", g_fail);
    }
    printf("============================================================\n");
    return g_fail == 0 ? 0 : 1;
}
