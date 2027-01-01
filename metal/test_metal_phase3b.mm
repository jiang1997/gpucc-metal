#include "common_metal.h"
#include "vfs_metal.h"
#include "gpu_frontend_metal.h"
#include "gpu_lexer_metal.h"
#include "gpu_decl_pass_metal.h"
#include "gpu_arm64_macho_metal.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <sys/stat.h>
#include <unistd.h>

#ifndef METAL_SRC_DIR
#define METAL_SRC_DIR "metal"
#endif
#ifndef GPUCC_REPO_DIR
#define GPUCC_REPO_DIR ".."
#endif

static int g_fail = 0;
static void check_cond(bool cond, const std::string& msg) {
    if (!cond) { printf("  [FAIL] %s\n", msg.c_str()); g_fail++; }
}
static std::string repo_file(const std::string& rel) {
    return std::string(GPUCC_REPO_DIR) + "/" + rel;
}
static std::string src_file(const std::string& rel) {
    return std::string(METAL_SRC_DIR) + "/" + rel;
}
static std::string work_dir() {
    return std::string(METAL_SRC_DIR) + "/build/p3b_work";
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
struct CmdResult { int exit_code = -1; std::string output; };
static CmdResult run_cmd(const std::string& cmd) {
    CmdResult r;
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return r;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), p)) > 0) r.output.append(buf, n);
    int st = pclose(p);
    r.exit_code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    return r;
}

// ============================================================
// Shared frontend + decl-pass runner
// ============================================================
struct DeclRun {
    MetalVfs vfs;
    MetalTokenStreamSoA ts;
    id<MTLBuffer> d_tus = nil;
    MetalDeclOutput out;
    MetalFrontendProfile prof{};
    uint32_t num_tus = 0;
    bool decl_ok = false;
    double decl_gpu_ms = 0.0;
    double decl_wall_ms = 0.0;
    std::string err;

    DeclRun() = default;
    ~DeclRun() {
        if (d_tus) [d_tus release];
        metal_ts_release(ts);
    }
    DeclRun(const DeclRun&) = delete;
    DeclRun& operator=(const DeclRun&) = delete;

    bool run(const std::vector<std::string>& tu_paths,
             const std::vector<std::string>& inc_dirs,
             const std::vector<std::string>& defines,
             bool nostdinc = true)
    {
        std::vector<std::string> abs_tus, abs_incs;
        for (auto& p : tu_paths) abs_tus.push_back(real_abs(p));
        for (auto& p : inc_dirs) abs_incs.push_back(real_abs(p));
        HostVfsBuilder b;
        std::vector<int32_t> roots = b.build_and_upload(abs_tus, abs_incs, "", defines, vfs, {}, nostdinc);
        if (roots.size() != abs_tus.size()) { err = "VFS roots failed"; return false; }
        num_tus = (uint32_t)roots.size();
        size_t bytes = (size_t)num_tus * sizeof(TuDesc);
        d_tus = [metal_device() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        TuDesc* td = (TuDesc*)[d_tus contents];
        memset(td, 0, bytes);
        for (uint32_t i = 0; i < num_tus; i++) { td[i].tu_id = i; td[i].vfs_file_id = roots[i]; }
        gpu_run_frontend_metal(vfs, d_tus, num_tus, ts, prof);
        decl_ok = run_gpu_decl_pass_metal(ts, d_tus, num_tus, out, &decl_gpu_ms, &decl_wall_ms, &err);
        return decl_ok;
    }
};

static const SymRec* find_sym_by_name(const MetalDeclOutput& out, const MetalTokenStreamSoA& ts,
                                      uint32_t tu, const char* name, uint32_t* out_local_idx = nullptr)
{
    const DeclTuSlice& s = out.slice(tu);
    const SymRec* syms = out.tu_syms(tu);
    for (uint32_t i = 0; i < s.num_syms; i++) {
        if (syms[i].kind == SYM_TAG) continue;
        std::string n = out.sym_name(ts, tu, syms[i]);
        if (n == name) {
            if (out_local_idx) *out_local_idx = i;
            return &syms[i];
        }
    }
    return nullptr;
}

static const TypeRec* find_tag_type(const MetalDeclOutput& out, const MetalTokenStreamSoA& ts,
                                    uint32_t tu, const char* name, uint32_t* out_tid = nullptr)
{
    const DeclTuSlice& s = out.slice(tu);
    const SymRec* syms = out.tu_syms(tu);
    for (uint32_t i = 0; i < s.num_syms; i++) {
        if (syms[i].kind != SYM_TAG) continue;
        std::string n = out.sym_name(ts, tu, syms[i]);
        if (n == name) {
            uint32_t tid = syms[i].type_id;
            if (out_tid) *out_tid = tid;
            if (tid < s.num_types) return &out.tu_types(tu)[tid];
            return nullptr;
        }
    }
    return nullptr;
}

struct FieldLookupFrame { uint32_t tid, base, pos, end; };
static bool host_find_field(const MetalDeclOutput& out, const MetalTokenStreamSoA& ts,
                            uint32_t tu, uint32_t root_tid, const char* name,
                            uint32_t* out_off, uint32_t* out_field_idx = nullptr)
{
    const TypeRec* types = out.tu_types(tu);
    const FieldRec* fields = out.tu_fields(tu);
    const DeclTuSlice& sl = out.slice(tu);
    const char* src = ts.d_src;
    size_t nlen = strlen(name);
    uint32_t st_tid[16], st_base[16], st_pos[16], st_end[16];
    int sp = 1;
    st_tid[0] = root_tid; st_base[0] = 0;
    if (root_tid >= sl.num_types) return false;
    TypeRec rt = types[root_tid];
    st_pos[0] = rt.members_start;
    st_end[0] = rt.members_start + rt.members_count;
    while (sp > 0) {
        int lv = sp - 1;
        if (st_pos[lv] >= st_end[lv]) { sp--; continue; }
        uint32_t fi = st_pos[lv]++;
        FieldRec f = fields[fi];
        if (f.name_len == nlen && f.name_len > 0 &&
            memcmp(src + f.name_off, name, nlen) == 0) {
            if (out_off) *out_off = st_base[lv] + f.offset;
            if (out_field_idx) *out_field_idx = fi;
            return true;
        }
        if (f.is_anon && f.type_id < sl.num_types) {
            TypeRec ft = types[f.type_id];
            if ((ft.kind == TY_STRUCT || ft.kind == TY_UNION) && sp < 16) {
                st_tid[sp] = f.type_id;
                st_base[sp] = st_base[lv] + f.offset;
                st_pos[sp] = ft.members_start;
                st_end[sp] = ft.members_start + ft.members_count;
                sp++;
            }
        }
    }
    return false;
}

static uint64_t read_le(const uint8_t* p, uint32_t n) {
    uint64_t v = 0;
    for (uint32_t i = 0; i < n; i++) v |= ((uint64_t)p[i]) << (8u * i);
    return v;
}

static bool read_sym_u64(const MetalDeclOutput& out, const MetalTokenStreamSoA& ts,
                         uint32_t tu, const char* name, uint64_t* out_v, uint32_t* out_sz = nullptr)
{
    const SymRec* s = find_sym_by_name(out, ts, tu, name);
    if (!s) return false;
    uint32_t tid = s->type_id;
    const DeclTuSlice& sl = out.slice(tu);
    if (tid >= sl.num_types) return false;
    uint32_t sz = out.tu_types(tu)[tid].size;
    if (sz == 0 || sz > 8) return false;
    if (s->section == SEC_BSS) { *out_v = 0; if (out_sz) *out_sz = sz; return true; }
    if (s->section != SEC_DATA) return false;
    const uint8_t* d = out.tu_data(tu) + (uint32_t)s->val;
    *out_v = read_le(d, sz);
    if (out_sz) *out_sz = sz;
    return true;
}

// ============================================================
// Test 1: Apple ARM64 LP64 ABI layout oracle vs clang -arch arm64
// ============================================================
struct TypeExpect {
    const char* name;
    int nfields;
    const char* fields[6];
    int agg_kind;
    int agg_count;
};

static const char* kTest1Defs = R"C(
typedef unsigned long ulong_t;
typedef int (*binop_fn)(int, int);
struct BitS { unsigned int a:3; int b:5; unsigned int c:10; int :0; short d; };
struct SmallPair { int x; int y; };
struct FloatPair { double a; double b; };
struct Float3 { float a,b,c; };
struct Float5 { float a,b,c,d,e; };
struct BigStruct { long a,b,c,d; };
struct PackedS { char a; int b; long c; } __attribute__((packed));
struct AlignedS { char a; } __attribute__((aligned(16)));
struct AnonS { int x; struct { int y; int z; }; union { int u; float f; }; };
struct NestedU { union { float a; float b; } u; float c; };
struct MixedBitfields { char c; int a:3; long long b:40; int d:2; short e; };
struct LongDoubleAndVaList { long double ld; __builtin_va_list ap; };
struct Int128S { __int128 x; };
struct ArrayInStruct { char a[3]; double b; };
struct TypedefUser { ulong_t u; binop_fn fn; };
struct FieldAligned { char c; _Alignas(16) int x; };
struct EmptyS { };
struct FloatArr4 { float a[4]; };
struct FloatArr5 { float a[5]; };
union FloatUnion { float a; float b; };
struct MixedFloat { float a; double b; };
)C";

static void run_test1_abi_oracle() {
    printf("\n=== Test 1: Apple ARM64 LP64 ABI Layout Oracle vs clang -arch arm64 ===\n");
    int fails_before = g_fail;
    std::string wd = work_dir();
    std::string decl_c = wd + "/t1_decl.c";
    std::string oracle_c = wd + "/t1_oracle.c";
    std::string oracle_bin = wd + "/t1_oracle";

    TypeExpect types[] = {
        {"BitS", 1, {"d"}, A64_AGG_GPR, 1},
        {"SmallPair", 2, {"x","y"}, A64_AGG_GPR, 1},
        {"FloatPair", 2, {"a","b"}, A64_AGG_HFA_F64, 2},
        {"Float3", 3, {"a","b","c"}, A64_AGG_HFA_F32, 3},
        {"Float5", 5, {"a","b","c","d","e"}, A64_AGG_INDIRECT, 0},
        {"BigStruct", 4, {"a","b","c","d"}, A64_AGG_INDIRECT, 0},
        {"PackedS", 3, {"a","b","c"}, A64_AGG_GPR, 2},
        {"AlignedS", 1, {"a"}, A64_AGG_GPR, 2},
        {"AnonS", 3, {"x","y","z"}, A64_AGG_GPR, 2},
        {"NestedU", 2, {"u","c"}, A64_AGG_HFA_F32, 2},
        {"MixedBitfields", 2, {"c","e"}, A64_AGG_GPR, 2},
        {"LongDoubleAndVaList", 2, {"ld","ap"}, A64_AGG_GPR, 2},
        {"Int128S", 1, {"x"}, A64_AGG_GPR, 2},
        {"ArrayInStruct", 2, {"a","b"}, A64_AGG_GPR, 2},
        {"TypedefUser", 2, {"u","fn"}, A64_AGG_GPR, 2},
        {"FieldAligned", 2, {"c","x"}, A64_AGG_INDIRECT, 0},
        {"EmptyS", 0, {nullptr}, A64_AGG_NONE, 0},
        {"FloatArr4", 1, {"a"}, A64_AGG_HFA_F32, 4},
        {"FloatArr5", 1, {"a"}, A64_AGG_INDIRECT, 0},
        {"FloatUnion", 2, {"a","b"}, A64_AGG_HFA_F32, 1},
        {"MixedFloat", 2, {"a","b"}, A64_AGG_GPR, 2},
    };
    const int ntypes = (int)(sizeof(types) / sizeof(types[0]));

    std::string osc;
    osc += "#include <stdio.h>\n#include <stddef.h>\n";
    osc += kTest1Defs;
    osc += "int main(void) {\n";
    for (int i = 0; i < ntypes; i++) {
        char buf[512];
        const char* kw = (strcmp(types[i].name, "FloatUnion") == 0) ? "union" : "struct";
        snprintf(buf, sizeof(buf), "  printf(\"TYPE %s %%zu %%zu\\n\", sizeof(%s %s), _Alignof(%s %s));\n",
                 types[i].name, kw, types[i].name, kw, types[i].name);
        osc += buf;
        for (int f = 0; f < types[i].nfields; f++) {
            snprintf(buf, sizeof(buf), "  printf(\"FIELD %s %s %%zu\\n\", offsetof(%s %s, %s));\n",
                     types[i].name, types[i].fields[f], kw, types[i].name, types[i].fields[f]);
            osc += buf;
        }
    }
    osc += "  return 0;\n}\n";
    check_cond(write_text(decl_c, kTest1Defs), "t1: write decl source");
    check_cond(write_text(oracle_c, osc), "t1: write oracle source");
    CmdResult cc = run_cmd("/usr/bin/clang -arch arm64 -std=gnu11 -w -Wno-gnu-empty-struct '" + oracle_c + "' -o '" + oracle_bin + "' 2>&1");
    check_cond(cc.exit_code == 0, "t1: clang oracle compile: " + cc.output);
    if (cc.exit_code != 0) return;
    CmdResult run = run_cmd("'" + oracle_bin + "' 2>&1");
    check_cond(run.exit_code == 0, "t1: oracle run");

    struct OType { uint32_t size = 0, align = 0; bool have = false; };
    std::map<std::string, OType> otypes;
    std::map<std::string, uint32_t> ooffs;
    {
        size_t pos = 0;
        while (pos < run.output.size()) {
            size_t nl = run.output.find('\n', pos);
            if (nl == std::string::npos) nl = run.output.size();
            std::string line = run.output.substr(pos, nl - pos);
            pos = nl + 1;
            char nm[128]; unsigned long long a = 0, b = 0;
            if (sscanf(line.c_str(), "TYPE %127s %llu %llu", nm, &a, &b) == 3) {
                otypes[nm] = OType{(uint32_t)a, (uint32_t)b, true};
            } else if (sscanf(line.c_str(), "FIELD %127s %*s %llu", nm, &a) == 2) {
                // parse separately for type + field
                char tn[128], fn[128]; unsigned long long off = 0;
                if (sscanf(line.c_str(), "FIELD %127s %127s %llu", tn, fn, &off) == 3) {
                    ooffs[std::string(tn) + "." + fn] = (uint32_t)off;
                }
            }
        }
    }

    DeclRun dr;
    bool ok = dr.run({decl_c}, {}, {});
    check_cond(ok, "t1: GPU decl pass ok: " + dr.err);
    if (!ok) return;

    int size_checks = 0, field_checks = 0, agg_checks = 0, bit_checks = 0;
    int mismatches = 0;
    for (int i = 0; i < ntypes; i++) {
        uint32_t tid = 0;
        const TypeRec* gt = find_tag_type(dr.out, dr.ts, 0, types[i].name, &tid);
        if (!gt) { printf("  [FAIL] missing tag type %s\n", types[i].name); mismatches++; continue; }
        auto it = otypes.find(types[i].name);
        if (it == otypes.end()) { printf("  [FAIL] oracle missing %s\n", types[i].name); mismatches++; continue; }
        size_checks++;
        if (gt->size != it->second.size || gt->align != it->second.align) {
            printf("  [MISMATCH] %s sizeof/align GPU=%u/%u clang=%u/%u\n",
                   types[i].name, gt->size, gt->align, it->second.size, it->second.align);
            mismatches++;
        }
        for (int f = 0; f < types[i].nfields; f++) {
            uint32_t goff = 0;
            if (!host_find_field(dr.out, dr.ts, 0, tid, types[i].fields[f], &goff)) {
                printf("  [MISMATCH] %s.%s not found in GPU fields\n", types[i].name, types[i].fields[f]);
                mismatches++; continue;
            }
            field_checks++;
            auto oi = ooffs.find(std::string(types[i].name) + "." + types[i].fields[f]);
            if (oi == ooffs.end()) { printf("  [FAIL] oracle offset missing %s.%s\n", types[i].name, types[i].fields[f]); mismatches++; continue; }
            if (goff != oi->second) {
                printf("  [MISMATCH] %s.%s offset GPU=%u clang=%u\n", types[i].name, types[i].fields[f], goff, oi->second);
                mismatches++;
            }
        }
        const Arm64AggClass* ag = &dr.out.tu_agg(0)[tid];
        agg_checks++;
        if ((int)ag->kind != types[i].agg_kind || (int)ag->count != types[i].agg_count) {
            printf("  [MISMATCH] %s agg GPU=%u/%u expected=%d/%d\n",
                   types[i].name, (unsigned)ag->kind, (unsigned)ag->count, types[i].agg_kind, types[i].agg_count);
            mismatches++;
        }
    }

    // Bitfield layout expectations verified against clang -arch arm64 record layout.
    struct BitExpect { const char* type; const char* field; uint32_t off; uint8_t bitoff; uint8_t bitw; };
    const BitExpect bits[] = {
        {"BitS", "a", 0, 0, 3}, {"BitS", "b", 0, 3, 5}, {"BitS", "c", 1, 0, 10},
        {"MixedBitfields", "a", 1, 0, 3}, {"MixedBitfields", "b", 1, 3, 40}, {"MixedBitfields", "d", 6, 3, 2},
    };
    for (const auto& b : bits) {
        uint32_t tid = 0;
        const TypeRec* gt = find_tag_type(dr.out, dr.ts, 0, b.type, &tid);
        if (!gt) { mismatches++; continue; }
        const DeclTuSlice& sl = dr.out.slice(0);
        const FieldRec* fl = dr.out.tu_fields(0);
        bool found = false;
        for (uint32_t i = 0; i < gt->members_count; i++) {
            FieldRec f = fl[gt->members_start + i];
            if (f.name_len == strlen(b.field) &&
                memcmp(dr.ts.d_src + f.name_off, b.field, f.name_len) == 0) {
                found = true;
                bit_checks++;
                if (f.offset != b.off || f.bit_offset != b.bitoff || f.bit_width != b.bitw) {
                    printf("  [MISMATCH] %s.%s bitfield off=%u bitoff=%u bitw=%u expected=%u/%u/%u\n",
                           b.type, b.field, f.offset, f.bit_offset, f.bit_width, b.off, b.bitoff, b.bitw);
                    mismatches++;
                }
            }
        }
        if (!found) { printf("  [FAIL] bitfield %s.%s not found\n", b.type, b.field); mismatches++; }
        (void)sl;
    }

    printf("  Test 1: %d sizeof/align, %d field offsets, %d agg classes, %d bitfields -> %d mismatches\n",
           size_checks, field_checks, agg_checks, bit_checks, mismatches);
    check_cond(mismatches == 0, "t1: 0 ABI mismatches vs clang");
    if (g_fail == fails_before) printf("  Test 1: PASS\n");
}

// ============================================================
// Test 2: const-expr, enums, declarators, floats & designated init
// ============================================================
static void run_test2_const_decl_init() {
    printf("\n=== Test 2: Const-Expr, Enums, Complex Declarators, Floats & Designated Inits ===\n");
    int fails_before = g_fail;
    std::string wd = work_dir();
    std::string src = wd + "/t2.c";
    std::string csrc = R"C(
enum E { A = 1 << 4, B = A + 1, C = (int)(3.9), D = sizeof(long) == 8 ? 7 : 8, NEG = -5 };
_Static_assert(sizeof(long) == 8, "lp64");
_Static_assert(_Alignof(double) == 8, "align");
_Static_assert(1 << 4 == A, "enum const");
struct Outer { struct { int a; int b; } p; int arr[4]; };
struct BF { unsigned a:3; int b:5; unsigned c:10; int :0; short d; };
typedef int (*binop_fn)(int, int);
int (*(*fp)(int, char *))[4];
binop_fn g_bin;
int g_ce_sdiv = -15 / 4;
int g_ce_smod = -15 % 4;
unsigned g_ce_udiv = 0xFFFFFFF0U / 16U;
int g_ce_ucmp = (-1 < 1U);
int g_ce_shl = 1 << 10;
int g_ce_sar = (-16) >> 2;
int g_ce_tern = (1 ? 11 : 22);
int g_ce_tern2 = (0 ? 11 : (1 ? 33 : 44));
int g_ce_cast = (unsigned char)300;
int g_ce_sizeof = sizeof(long) + sizeof("abc") + sizeof(g_bin);
int g_ce_align = _Alignof(double);
int g_ce_off = __builtin_offsetof(struct Outer, arr[2]);
int a = 1, *p = &a, b[3] = {1,2,3};
int g_des[] = { [2] = 30, [0] = 10, [1] = 20, [3] = 40 };
struct Outer g_outer = { .p.a = 10, .p.b = 20, .arr = { [1 ... 3] = 99 } };
struct BF g_bf = { 5, -7, 777, 9 };
char g_hello[] = "hello " "world";
char g_exact[5] = "hello";
const char *g_ptrstr = "ab" "cd";
float g_f32 = 1.5f;
float g_f32n = -2.5f;
double g_f64 = -3.5;
double g_f64i = 5;
unsigned long long g_big = 18446744073709551615ULL;
double g_f64big = 18446744073709551615ULL;
struct BF g_bfdes = { .c = 777, .a = 5, .b = -7, .d = 9 };
)C";
    check_cond(write_text(src, csrc), "t2: write source");
    DeclRun dr;
    bool ok = dr.run({src}, {}, {});
    check_cond(ok, "t2: GPU decl pass ok: " + dr.err);
    if (!ok) return;

    const DeclTuSlice& sl = dr.out.slice(0);
    check_cond(sl.error_code == 0 && sl.overflow_flags == 0, "t2: 0 errors/overflows");

    // Enum values
    auto enum_val = [&](const char* n, int64_t expect) {
        const SymRec* s = find_sym_by_name(dr.out, dr.ts, 0, n);
        check_cond(s && s->kind == SYM_ENUMVAL && s->val == expect,
                   std::string("t2: enum ") + n + " value");
    };
    enum_val("A", 16); enum_val("B", 17); enum_val("C", 3);
    enum_val("D", 7); enum_val("NEG", -5);

    auto expect_i32 = [&](const char* n, uint32_t expect) {
        uint64_t v = 0; uint32_t sz = 0;
        bool okr = read_sym_u64(dr.out, dr.ts, 0, n, &v, &sz);
        check_cond(okr && sz == 4 && (uint32_t)v == expect,
                   std::string("t2: value ") + n + " expected " + std::to_string(expect) + " got " + std::to_string((uint32_t)v));
    };
    expect_i32("g_ce_sdiv", (uint32_t)(-3));
    expect_i32("g_ce_smod", (uint32_t)(-3));
    expect_i32("g_ce_udiv", 0x0FFFFFFFu);
    expect_i32("g_ce_ucmp", 0u);
    expect_i32("g_ce_shl", 1024u);
    expect_i32("g_ce_sar", (uint32_t)(-4));
    expect_i32("g_ce_tern", 11u);
    expect_i32("g_ce_tern2", 33u);
    expect_i32("g_ce_cast", 44u);
    expect_i32("g_ce_sizeof", 20u);
    expect_i32("g_ce_align", 8u);
    expect_i32("g_ce_off", 16u);

    // Multi-declarator globals + pointer reloc
    expect_i32("a", 1u);
    const SymRec* sa = find_sym_by_name(dr.out, dr.ts, 0, "a");
    const SymRec* sp = find_sym_by_name(dr.out, dr.ts, 0, "p");
    const SymRec* sb = find_sym_by_name(dr.out, dr.ts, 0, "b");
    check_cond(sa && sp && sb, "t2: a/p/b symbols");
    if (sa && sp && sb) {
        bool found_rel = false;
        const DeclDataReloc* rel = dr.out.tu_drelocs(0);
        for (uint32_t i = 0; i < sl.num_data_relocs; i++) {
            if (rel[i].data_off == (uint32_t)sp->val && rel[i].addend == 0 &&
                dr.out.sym_name(dr.ts, 0, dr.out.tu_syms(0)[rel[i].sym_idx]) == "a") found_rel = true;
        }
        check_cond(found_rel, "t2: p = &a reloc");
        const uint8_t* d = dr.out.tu_data(0) + (uint32_t)sb->val;
        check_cond(read_le(d, 4) == 1 && read_le(d + 4, 4) == 2 && read_le(d + 8, 4) == 3, "t2: b[3] = {1,2,3}");
    }
    // designated array
    const SymRec* sdes = find_sym_by_name(dr.out, dr.ts, 0, "g_des");
    check_cond(sdes != nullptr, "t2: g_des symbol");
    if (sdes) {
        uint32_t tid = sdes->type_id;
        TypeRec at = dr.out.tu_types(0)[tid];
        check_cond(at.kind == TY_ARRAY && at.array_len == 4 && at.size == 16, "t2: g_des deduced length 4");
        const uint8_t* d = dr.out.tu_data(0) + (uint32_t)sdes->val;
        check_cond(read_le(d, 4) == 10 && read_le(d + 4, 4) == 20 &&
                   read_le(d + 8, 4) == 30 && read_le(d + 12, 4) == 40, "t2: g_des designated values");
    }
    // struct designators + GNU range
    const SymRec* sou = find_sym_by_name(dr.out, dr.ts, 0, "g_outer");
    check_cond(sou != nullptr, "t2: g_outer symbol");
    if (sou) {
        const uint8_t* d = dr.out.tu_data(0) + (uint32_t)sou->val;
        check_cond(read_le(d + 0, 4) == 10 && read_le(d + 4, 4) == 20 &&
                   read_le(d + 8, 4) == 0 && read_le(d + 12, 4) == 99 &&
                   read_le(d + 16, 4) == 99 && read_le(d + 20, 4) == 99, "t2: g_outer designators");
    }
    // bitfield initialization (positional + designated)
    const uint8_t bf_expect[8] = {0xcd, 0x09, 0x03, 0x00, 0x09, 0x00, 0x00, 0x00};
    for (const char* nm : {"g_bf", "g_bfdes"}) {
        const SymRec* s = find_sym_by_name(dr.out, dr.ts, 0, nm);
        check_cond(s != nullptr, std::string("t2: ") + nm + " symbol");
        if (s) {
            const uint8_t* d = dr.out.tu_data(0) + (uint32_t)s->val;
            check_cond(memcmp(d, bf_expect, 8) == 0, std::string("t2: ") + nm + " bitfield bytes");
        }
    }
    // strings
    const SymRec* sh = find_sym_by_name(dr.out, dr.ts, 0, "g_hello");
    check_cond(sh != nullptr, "t2: g_hello symbol");
    if (sh) {
        TypeRec t = dr.out.tu_types(0)[sh->type_id];
        check_cond(t.kind == TY_ARRAY && t.array_len == 12 && t.size == 12, "t2: g_hello deduced length 12");
        const uint8_t* d = dr.out.tu_data(0) + (uint32_t)sh->val;
        check_cond(memcmp(d, "hello world", 12) == 0, "t2: g_hello concatenated bytes + NUL");
    }
    const SymRec* sex = find_sym_by_name(dr.out, dr.ts, 0, "g_exact");
    check_cond(sex != nullptr, "t2: g_exact symbol");
    if (sex) {
        TypeRec t = dr.out.tu_types(0)[sex->type_id];
        check_cond(t.array_len == 5 && t.size == 5, "t2: g_exact exact length 5");
        const uint8_t* d = dr.out.tu_data(0) + (uint32_t)sex->val;
        check_cond(memcmp(d, "hello", 5) == 0, "t2: g_exact bytes no NUL");
    }
    const SymRec* sps = find_sym_by_name(dr.out, dr.ts, 0, "g_ptrstr");
    check_cond(sps != nullptr, "t2: g_ptrstr symbol");
    if (sps) {
        bool found = false;
        const DeclDataReloc* rel = dr.out.tu_drelocs(0);
        for (uint32_t i = 0; i < sl.num_data_relocs; i++) {
            if (rel[i].data_off == (uint32_t)sps->val) {
                const SymRec& tgt = dr.out.tu_syms(0)[rel[i].sym_idx];
                check_cond(tgt.section == SEC_CONST && tgt.is_synth_name == 1 && rel[i].addend == 0,
                           "t2: g_ptrstr reloc to synth const sym");
                check_cond(sl.rodata_size >= 5 && memcmp(dr.out.tu_rodata(0), "abcd\0", 5) == 0,
                           "t2: g_ptrstr rodata abcd");
                found = true;
            }
        }
        check_cond(found, "t2: g_ptrstr reloc exists");
    }
    // floats / doubles bit-exact
    auto expect_bytes = [&](const char* n, const uint8_t* exp, uint32_t len) {
        const SymRec* s = find_sym_by_name(dr.out, dr.ts, 0, n);
        check_cond(s != nullptr, std::string("t2: ") + n + " symbol");
        if (!s) return;
        uint32_t sz = dr.out.tu_types(0)[s->type_id].size;
        check_cond(sz == len, std::string("t2: ") + n + " size");
        if (sz == len) {
            const uint8_t* d = dr.out.tu_data(0) + (uint32_t)s->val;
            check_cond(memcmp(d, exp, len) == 0, std::string("t2: ") + n + " bit-exact bytes");
        }
    };
    float f15 = 1.5f; uint32_t uf15; memcpy(&uf15, &f15, 4);
    uint8_t e_f15[4] = {(uint8_t)uf15, (uint8_t)(uf15 >> 8), (uint8_t)(uf15 >> 16), (uint8_t)(uf15 >> 24)};
    float fn25 = -2.5f; uint32_t ufn; memcpy(&ufn, &fn25, 4);
    uint8_t e_fn[4] = {(uint8_t)ufn, (uint8_t)(ufn >> 8), (uint8_t)(ufn >> 16), (uint8_t)(ufn >> 24)};
    double d35 = -3.5; uint64_t ud35; memcpy(&ud35, &d35, 8);
    uint8_t e_d35[8]; for (int i = 0; i < 8; i++) e_d35[i] = (uint8_t)(ud35 >> (8 * i));
    double d5 = 5.0; uint64_t ud5; memcpy(&ud5, &d5, 8);
    uint8_t e_d5[8]; for (int i = 0; i < 8; i++) e_d5[i] = (uint8_t)(ud5 >> (8 * i));
    uint8_t e_big[8] = {0,0,0,0,0,0,0xF0,0x43};
    uint8_t e_big_u[8] = {0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF};
    expect_bytes("g_f32", e_f15, 4);
    expect_bytes("g_f32n", e_fn, 4);
    expect_bytes("g_f64", e_d35, 8);
    expect_bytes("g_f64i", e_d5, 8);
    expect_bytes("g_big", e_big_u, 8);
    expect_bytes("g_f64big", e_big, 8);

    // Complex nested declarators
    const SymRec* sfp = find_sym_by_name(dr.out, dr.ts, 0, "fp");
    check_cond(sfp != nullptr, "t2: fp symbol");
    if (sfp) {
        const TypeRec* ty = dr.out.tu_types(0);
        TypeRec t = ty[sfp->type_id];
        check_cond(t.kind == TY_PTR, "t2: fp kind ptr");
        TypeRec f = ty[t.base];
        check_cond(f.kind == TY_FUNC && f.members_count == 2, "t2: fp func 2 params");
        TypeRec r = ty[f.base];
        check_cond(r.kind == TY_PTR, "t2: fp func returns ptr");
        TypeRec a = ty[r.base];
        check_cond(a.kind == TY_ARRAY && a.array_len == 4 && a.base == TID_I32, "t2: fp returns ptr to int[4]");
        const FuncParamRec* pr = dr.out.tu_params(0);
        TypeRec p0 = ty[pr[f.members_start].type_id];
        TypeRec p1 = ty[pr[f.members_start + 1].type_id];
        check_cond(p0.kind == TY_I32, "t2: fp param0 int");
        check_cond(p1.kind == TY_PTR && p1.base == TID_I8, "t2: fp param1 char*");
    }
    const SymRec* sbin = find_sym_by_name(dr.out, dr.ts, 0, "g_bin");
    check_cond(sbin != nullptr, "t2: g_bin symbol");
    if (sbin) {
        const TypeRec* ty = dr.out.tu_types(0);
        TypeRec t = ty[sbin->type_id];
        check_cond(t.kind == TY_PTR, "t2: g_bin ptr");
        TypeRec f = ty[t.base];
        check_cond(f.kind == TY_FUNC && f.members_count == 2, "t2: g_bin ptr to func(int,int)");
        const FuncParamRec* pr = dr.out.tu_params(0);
        check_cond(ty[pr[f.members_start].type_id].kind == TY_I32 &&
                   ty[pr[f.members_start + 1].type_id].kind == TY_I32, "t2: g_bin params int,int");
    }
    if (g_fail == fails_before) printf("  Test 2: PASS\n");
}

// ============================================================
// Test 3: Real repo files (c99_torture.c + kernel_features_test.c)
// ============================================================
static void run_test3_real_files() {
    printf("\n=== Test 3: Real Repo Files (c99_torture.c + kernel_features_test.c) ===\n");
    int fails_before = g_fail;
    std::vector<std::string> inc_dirs = {
        real_abs(src_file("test_inc")),
        real_abs(repo_file("include")),
    };
    std::vector<std::string> defines = {"__GNUC__=13"};
    std::vector<std::string> tus = {
        real_abs(repo_file("tests/c99_torture.c")),
        real_abs(repo_file("tests/kernel_features_test.c")),
    };
    DeclRun dr;
    bool ok = dr.run(tus, inc_dirs, defines);
    check_cond(ok, "t3: decl pass ok: " + dr.err);
    if (!ok) return;

    for (uint32_t t = 0; t < dr.num_tus; t++) {
        const DeclTuSlice& sl = dr.out.slice(t);
        check_cond(sl.error_code == 0 && sl.overflow_flags == 0,
                   "t3: TU" + std::to_string(t) + " 0 errors/overflows");
        const FuncJob* jobs = dr.out.tu_jobs(t);
        const SymRec* syms = dr.out.tu_syms(t);
        uint32_t defined_funcs = 0;
        for (uint32_t i = 0; i < sl.num_syms; i++) {
            if (syms[i].kind == SYM_FUNC && syms[i].is_defined) defined_funcs++;
        }
        check_cond(defined_funcs == sl.num_func_jobs,
                   "t3: TU" + std::to_string(t) + " every defined func has a FuncJob");
        for (uint32_t j = 0; j < sl.num_func_jobs; j++) {
            const FuncJob& jb = jobs[j];
            check_cond(jb.tu_id == t && jb.sym_idx < sl.num_syms && jb.body_start < jb.body_end,
                       "t3: job " + std::to_string(j) + " basic fields");
            check_cond(jb.body_end < dr.ts.total_tokens, "t3: job body_end in token range");
            if (jb.body_end < dr.ts.total_tokens) {
                check_cond(dr.ts.d_kind[jb.body_start] == TK_LBRACE && dr.ts.d_kind[jb.body_end] == TK_RBRACE,
                           "t3: job " + std::to_string(j) + " braces");
                check_cond(dr.ts.d_match[jb.body_start] == jb.body_end,
                           "t3: job " + std::to_string(j) + " exact span match");
            }
            const SymRec& sr = syms[jb.sym_idx];
            check_cond(sr.func_job_idx == sl.job_base + j,
                       "t3: job " + std::to_string(j) + " sym back-pointer");
        }
    }
    // c99_torture specifics
    {
        const uint32_t t = 0;
        const DeclTuSlice& sl = dr.out.slice(t);
        check_cond(sl.num_func_jobs == 17, "t3: c99_torture 17 function jobs (got " + std::to_string(sl.num_func_jobs) + ")");
        const SymRec* sg_arr = find_sym_by_name(dr.out, dr.ts, t, "g_arr");
        const SymRec* sg_str = find_sym_by_name(dr.out, dr.ts, t, "g_str");
        const SymRec* sg_ptr = find_sym_by_name(dr.out, dr.ts, t, "g_ptr");
        const SymRec* sg_ops = find_sym_by_name(dr.out, dr.ts, t, "g_ops");
        check_cond(sg_arr && sg_str && sg_ptr && sg_ops, "t3: c99_torture globals present");
        if (sg_arr && sg_str && sg_ptr && sg_ops) {
            const uint8_t* d = dr.out.tu_data(t);
            const uint8_t* a = d + (uint32_t)sg_arr->val;
            check_cond(read_le(a, 4) == 10 && read_le(a + 4, 4) == 20 &&
                       read_le(a + 8, 4) == 30 && read_le(a + 12, 4) == 40, "t3: g_arr bytes");
            const DeclDataReloc* rel = dr.out.tu_drelocs(t);
            const SymRec* syms = dr.out.tu_syms(t);
            bool r_str = false, r_arr = false, r_add = false, r_mul = false;
            for (uint32_t i = 0; i < sl.num_data_relocs; i++) {
                const SymRec& tgt = syms[rel[i].sym_idx];
                std::string tn = dr.out.sym_name(dr.ts, t, tgt);
                if (rel[i].data_off == (uint32_t)sg_str->val && tgt.section == SEC_CONST &&
                    tgt.is_synth_name && tn == ".str.0" && rel[i].addend == 0) r_str = true;
                if (rel[i].data_off == (uint32_t)sg_ptr->val && tn == "g_arr" && rel[i].addend == 8) r_arr = true;
                if (rel[i].data_off == (uint32_t)sg_ops->val && tn == "op_add" && rel[i].addend == 0) r_add = true;
                if (rel[i].data_off == (uint32_t)sg_ops->val + 8u && tn == "op_mul" && rel[i].addend == 0) r_mul = true;
            }
            check_cond(r_str, "t3: g_str -> .str.0 reloc");
            check_cond(r_arr, "t3: g_ptr -> g_arr + 8 reloc");
            check_cond(r_add && r_mul, "t3: g_ops -> op_add/op_mul relocs");
            check_cond(sl.rodata_size == 12 && memcmp(dr.out.tu_rodata(t), "hello_gpucc\0", 12) == 0,
                       "t3: .str.0 rodata bytes");
        }
    }
    // kernel_features_test specifics
    {
        const uint32_t t = 1;
        const DeclTuSlice& sl = dr.out.slice(t);
        check_cond(sl.num_func_jobs == 6, "t3: kernel_features 6 function jobs (got " + std::to_string(sl.num_func_jobs) + ")");
        const SymRec* sgo = find_sym_by_name(dr.out, dr.ts, t, "g_outer");
        const SymRec* siv = find_sym_by_name(dr.out, dr.ts, t, "init_var");
        const SymRec* suc = find_sym_by_name(dr.out, dr.ts, t, "__used_initcall");
        const SymRec* swf = find_sym_by_name(dr.out, dr.ts, t, "weak_func");
        const SymRec* sat = find_sym_by_name(dr.out, dr.ts, t, "alias_target");
        check_cond(sgo && siv && suc && swf && sat, "t3: kernel_features globals present");
        if (sgo && siv && suc && swf) {
            const uint8_t* d = dr.out.tu_data(t);
            const uint8_t* g = d + (uint32_t)sgo->val;
            check_cond(read_le(g, 4) == 10 && read_le(g + 4, 4) == 20 &&
                       read_le(g + 8, 4) == 0 && read_le(g + 12, 4) == 99 &&
                       read_le(g + 20, 4) == 99, "t3: g_outer designators/range bytes");
            check_cond(read_le(d + (uint32_t)siv->val, 4) == 42, "t3: init_var == 42");
            bool rel_ok = false;
            const DeclDataReloc* rel = dr.out.tu_drelocs(t);
            for (uint32_t i = 0; i < sl.num_data_relocs; i++) {
                if (rel[i].data_off == (uint32_t)suc->val &&
                    dr.out.sym_name(dr.ts, t, dr.out.tu_syms(t)[rel[i].sym_idx]) == "init_fn") rel_ok = true;
            }
            check_cond(rel_ok, "t3: __used_initcall -> init_fn reloc");
            check_cond(swf->is_weak == 1, "t3: weak_func is_weak");
        }
        if (sat) check_cond(sat->is_defined == 0, "t3: alias_target undefined decl");
    }
    printf("  Test 3: c99_torture jobs=%u, kernel_features jobs=%u\n",
           dr.out.slice(0).num_func_jobs, dr.out.slice(1).num_func_jobs);
    if (g_fail == fails_before) printf("  Test 3: PASS\n");
}

// ============================================================
// Test 4: End-to-End (Phase2B -> Phase3B -> Phase3A -> ld -> native M4)
// ============================================================
static void run_test4_end_to_end() {
    printf("\n=== Test 4: End-to-End Integration (Frontend -> Decl -> ARM64/Mach-O -> Native M4) ===\n");
    int fails_before = g_fail;
    std::string wd = work_dir();
    std::string cfile = wd + "/t4_input.c";
    std::string csrc = R"C(
typedef int (*binop_fn)(int, int);
static int op_add(int a, int b) { return a + b; }
static int op_mul(int a, int b) { return a * b; }
int g_arr[] = { [2] = 30, [0] = 10, [1] = 20, [3] = 40 };
const char *g_str = "hello_" "gpucc";
int *g_ptr = &g_arr[2];
double g_pi = 3.141592653589793;
float g_nf = -2.5f;
int g_bss;
binop_fn g_ops[2] = { op_add, op_mul };
)C";
    check_cond(write_text(cfile, csrc), "t4: write input C");
    DeclRun dr;
    bool ok = dr.run({cfile}, {}, {});
    check_cond(ok, "t4: decl pass ok: " + dr.err);
    if (!ok) return;
    check_cond(dr.out.num_tus == 1 && dr.out.slice(0).error_code == 0 && dr.out.slice(0).overflow_flags == 0,
               "t4: 0 errors/overflows");

    uint32_t i_add = 0, i_mul = 0, i_arr = 0, i_str = 0, i_ptr = 0, i_ops = 0, i_bss = 0, i_pi = 0, i_nf = 0;
    find_sym_by_name(dr.out, dr.ts, 0, "op_add", &i_add);
    find_sym_by_name(dr.out, dr.ts, 0, "op_mul", &i_mul);
    find_sym_by_name(dr.out, dr.ts, 0, "g_arr", &i_arr);
    find_sym_by_name(dr.out, dr.ts, 0, "g_str", &i_str);
    find_sym_by_name(dr.out, dr.ts, 0, "g_ptr", &i_ptr);
    find_sym_by_name(dr.out, dr.ts, 0, "g_ops", &i_ops);
    find_sym_by_name(dr.out, dr.ts, 0, "g_bss", &i_bss);
    find_sym_by_name(dr.out, dr.ts, 0, "g_pi", &i_pi);
    find_sym_by_name(dr.out, dr.ts, 0, "g_nf", &i_nf);
    check_cond(i_add != 0 && i_mul != 0 && i_arr != 0 && i_str != 0 && i_ptr != 0 && i_ops != 0 && i_bss != 0,
               "t4: all symbols found");

    GpuArm64Builder b;
    b.begin_tu();
    uint32_t bss_size = 0;
    std::vector<uint32_t> map = export_decl_tu_to_arm64_builder(dr.out, 0, dr.ts, b, &bss_size);
    check_cond(map[i_add] != UINT32_MAX && map[i_mul] != UINT32_MAX, "t4: export map");
    auto OP = [](uint8_t op, uint8_t r1 = 0, uint8_t r2 = 0, uint8_t r3 = 0, uint32_t aux = 0, uint64_t imm = 0) {
        Arm64IrOp o; o.op = op; o.r1 = r1; o.r2 = r2; o.r3 = r3; o.aux = aux; o.imm = imm; return o;
    };
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE));
        ops.push_back(OP(A64_IR_ADD32, A64_X0, A64_X0, A64_X1));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(map[i_add], 0, ops);
    }
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE));
        ops.push_back(OP(A64_IR_MUL32, A64_X0, A64_X0, A64_X1));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(map[i_mul], 0, ops);
    }
    b.end_tu(bss_size);

    MetalMachoOutput mobj;
    std::string err;
    bool mok = run_gpu_arm64_macho_metal(b.in, mobj, nullptr, nullptr, nullptr, &err);
    check_cond(mok, "t4: ARM64/Mach-O emit: " + err);
    if (!mok) return;
    std::string obj = wd + "/t4.o";
    check_cond(write_macho_file(mobj, 0, obj), "t4: write object");

    std::string harness = wd + "/t4_harness.c";
    std::string hsrc = R"C(
#include <stdio.h>
#include <stdint.h>
#include <string.h>
extern int g_arr[4];
extern const char *g_str;
extern int *g_ptr;
extern double g_pi;
extern float g_nf;
extern int g_bss;
extern int (*g_ops[2])(int, int);
int main(void) {
    int fail = 0;
    if (!(g_arr[0] == 10 && g_arr[1] == 20 && g_arr[2] == 30 && g_arr[3] == 40)) { printf("arr fail\n"); fail++; }
    if (strcmp(g_str, "hello_gpucc") != 0) { printf("str fail: '%s'\n", g_str); fail++; }
    if (g_ptr != &g_arr[2] || *g_ptr != 30) { printf("ptr fail\n"); fail++; }
    if (g_pi != 3.141592653589793) { printf("pi fail %.17g\n", g_pi); fail++; }
    if (g_nf != -2.5f) { printf("nf fail %.9g\n", (double)g_nf); fail++; }
    if (g_bss != 0) { printf("bss fail %d\n", g_bss); fail++; }
    if (g_ops[0](3, 4) != 7) { printf("op_add fail\n"); fail++; }
    if (g_ops[1](3, 4) != 12) { printf("op_mul fail\n"); fail++; }
    if (fail) { printf("TEST4 FAIL %d\n", fail); return 1; }
    printf("TEST4 PASS\n");
    return 0;
}
)C";
    check_cond(write_text(harness, hsrc), "t4: write harness");
    std::string exe = wd + "/t4_bin";
    CmdResult link = run_cmd("/usr/bin/clang -O2 '" + harness + "' '" + obj + "' -o '" + exe + "' 2>&1");
    check_cond(link.exit_code == 0, "t4: clang link: " + link.output);
    if (link.exit_code == 0) {
        CmdResult run = run_cmd("'" + exe + "' 2>&1");
        printf("  %s", run.output.c_str());
        check_cond(run.exit_code == 0 && run.output.find("TEST4 PASS") != std::string::npos,
                   "t4: native M4 execution result");
    }
    if (g_fail == fails_before) printf("  Test 4: PASS\n");
}

// ============================================================
// Test 5: Multi-TU batch & M4 benchmark
// ============================================================
static const char* kBenchTuSrc = R"C(
struct BenchPair { long a; long b; };
struct BenchBF { unsigned a:3; int b:5; unsigned c:10; int :0; short d; };
struct BenchF4 { float a,b,c,d; };
typedef int (*bench_fn)(int, int);
static int bf_add(int a, int b) { return a + b; }
static int bf_mul(int a, int b) { return a * b; }
int b_arr[] = { [2] = 30, [0] = 10, [1] = 20, [3] = 40 };
const char *b_str = "bench_" "gpucc";
double b_d = 3.141592653589793;
float b_f = -2.5f;
int b_bss;
bench_fn b_ops[2] = { bf_add, bf_mul };
int b_fn(int x) {
    struct BenchPair p = { x, x + 1 };
    return (int)(p.a + p.b) + b_arr[2];
}
)C";

static bool verify_bench_tus(const MetalDeclOutput& out, const MetalTokenStreamSoA& ts, uint32_t n, std::string& err) {
    if (out.num_tus != n) { err = "num_tus mismatch"; return false; }
    const DeclTuSlice& ref = out.slice(0);
    const SymRec* ref_syms = out.tu_syms(0);
    for (uint32_t t = 0; t < n; t++) {
        const DeclTuSlice& s = out.slice(t);
        if (s.error_code != 0 || s.overflow_flags != 0) { err = "TU error/overflow at " + std::to_string(t); return false; }
        if (s.num_types != ref.num_types || s.num_fields != ref.num_fields ||
            s.num_params != ref.num_params || s.num_syms != ref.num_syms ||
            s.num_func_jobs != ref.num_func_jobs || s.data_size != ref.data_size ||
            s.rodata_size != ref.rodata_size || s.num_data_relocs != ref.num_data_relocs) {
            err = "TU count mismatch at " + std::to_string(t); return false;
        }
        if (s.data_size && memcmp(out.tu_data(t), out.tu_data(0), s.data_size) != 0) {
            err = "TU data mismatch at " + std::to_string(t); return false;
        }
        if (s.rodata_size && memcmp(out.tu_rodata(t), out.tu_rodata(0), s.rodata_size) != 0) {
            err = "TU rodata mismatch at " + std::to_string(t); return false;
        }
        // verify b_arr bytes and one func job span
        const SymRec* syms = out.tu_syms(t);
        for (uint32_t i = 0; i < s.num_syms; i++) {
            if (syms[i].kind != SYM_TAG && out.sym_name(ts, t, syms[i]) == "b_arr") {
                const uint8_t* d = out.tu_data(t) + (uint32_t)syms[i].val;
                if (!(read_le(d, 4) == 10 && read_le(d + 4, 4) == 20 &&
                      read_le(d + 8, 4) == 30 && read_le(d + 12, 4) == 40)) {
                    err = "b_arr bytes mismatch at TU " + std::to_string(t); return false;
                }
            }
        }
        if (s.num_func_jobs > 0) {
            const FuncJob& jb = out.tu_jobs(t)[0];
            if (jb.body_end >= ts.total_tokens || ts.d_kind[jb.body_start] != TK_LBRACE ||
                ts.d_kind[jb.body_end] != TK_RBRACE || ts.d_match[jb.body_start] != jb.body_end) {
                err = "job span mismatch at TU " + std::to_string(t); return false;
            }
        }
    }
    // reference sanity: b_fn exists as one of the jobs; total jobs 3 (bf_add,bf_mul,b_fn)
    if (ref.num_func_jobs != 3) { err = "expected 3 func jobs in bench TU"; return false; }
    (void)ref_syms;
    return true;
}

static void run_bench_batch(uint32_t num_tus, uint64_t& out_types, uint64_t& out_syms, uint64_t& out_jobs,
                            double& out_gpu_ms, double& out_wall_ms, double& out_loop_ms, bool& out_ok)
{
    std::string wd = work_dir() + "/bench_" + std::to_string(num_tus);
    mkdir(wd.c_str(), 0755);
    std::vector<std::string> paths;
    for (uint32_t i = 0; i < num_tus; i++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "/tu_%04u.c", i);
        std::string p = wd + nm;
        write_text(p, kBenchTuSrc);
        paths.push_back(p);
    }
    MetalVfs vfs;
    HostVfsBuilder vb;
    std::vector<int32_t> roots = vb.build_and_upload(paths, {}, "", {}, vfs, {}, true);
    if (roots.size() != num_tus) { out_ok = false; return; }
    size_t bytes = (size_t)num_tus * sizeof(TuDesc);
    id<MTLBuffer> d_tus = [metal_device() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    TuDesc* td = (TuDesc*)[d_tus contents];
    memset(td, 0, bytes);
    for (uint32_t i = 0; i < num_tus; i++) { td[i].tu_id = i; td[i].vfs_file_id = roots[i]; }

    MetalTokenStreamSoA ts;
    MetalFrontendProfile prof{};
    // 3 warmup runs (full Frontend -> Decl pass)
    for (int r = 0; r < 3; r++) {
        gpu_run_frontend_metal(vfs, d_tus, num_tus, ts, prof);
        MetalDeclOutput wout; double g = 0, w = 0; std::string e;
        if (!run_gpu_decl_pass_metal(ts, d_tus, num_tus, wout, &g, &w, &e)) {
            printf("  [FAIL] bench warmup: %s\n", e.c_str());
            out_ok = false;
        }
    }
    const int NRUNS = 5;
    double sum_gpu = 0, sum_wall = 0, sum_loop = 0;
    uint64_t types = 0, syms = 0, jobs = 0;
    bool all_ok = true;
    for (int r = 0; r < NRUNS; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        gpu_run_frontend_metal(vfs, d_tus, num_tus, ts, prof);
        MetalDeclOutput out;
        double g = 0, w = 0; std::string e;
        bool ok = run_gpu_decl_pass_metal(ts, d_tus, num_tus, out, &g, &w, &e);
        auto t1 = std::chrono::high_resolution_clock::now();
        if (!ok) { printf("  [FAIL] bench run: %s\n", e.c_str()); all_ok = false; continue; }
        std::string verr;
        if (!verify_bench_tus(out, ts, num_tus, verr)) {
            printf("  [FAIL] bench verify: %s\n", verr.c_str());
            all_ok = false;
        }
        sum_gpu += g; sum_wall += w;
        sum_loop += std::chrono::duration<double, std::milli>(t1 - t0).count();
        types += out.total_types; syms += out.total_syms; jobs += out.total_func_jobs;
    }
    out_ok = all_ok;
    out_gpu_ms = sum_gpu / NRUNS;
    out_wall_ms = sum_wall / NRUNS;
    out_loop_ms = sum_loop / NRUNS;
    out_types = types / NRUNS;
    out_syms = syms / NRUNS;
    out_jobs = jobs / NRUNS;
    metal_ts_release(ts);
    [d_tus release];
    vfs.release();
}

static void run_benchmark() {
    printf("\n============================================================\n");
    printf("Apple Metal Phase 3B Decl Pass Benchmark (%s)\n", [[metal_device() name] UTF8String]);
    printf("============================================================\n");
    for (uint32_t n : {100u, 500u}) {
        uint64_t types = 0, syms = 0, jobs = 0;
        double gpu = 0, wall = 0, loop = 0;
        bool ok = false;
        run_bench_batch(n, types, syms, jobs, gpu, wall, loop, ok);
        printf("\nBatch %u TUs (%s):\n", n, ok ? "VERIFIED 0 errors/0 mismatches" : "FAILED");
        printf("  Decl_GPU ms: %.3f\n", gpu);
        printf("  Decl_Wall ms: %.3f\n", wall);
        printf("  Loop(Frontend+Decl) ms: %.3f\n", loop);
        printf("  Totals: TUs=%llu types=%llu syms=%llu func_jobs=%llu\n",
               (unsigned long long)n, (unsigned long long)types,
               (unsigned long long)syms, (unsigned long long)jobs);
        double sec = wall / 1000.0;
        if (sec > 0.0) {
            printf("  Throughput: %.1f TUs/s, %.1f types/s, %.1f syms/s, %.1f func_jobs/s\n",
                   n / sec, types / sec, syms / sec, jobs / sec);
        }
        if (!ok) g_fail++;
    }
}


// ============================================================
// Helpers for Phase 3B review-fix regression tests
// ============================================================
static bool write_decl_tu_object(DeclRun& dr, uint32_t tu, const std::string& path, std::string& err) {
    GpuArm64Builder b;
    b.begin_tu();
    uint32_t bss_size = 0;
    export_decl_tu_to_arm64_builder(dr.out, tu, dr.ts, b, &bss_size);
    b.end_tu(bss_size);
    MetalMachoOutput mobj;
    std::string e;
    if (!run_gpu_arm64_macho_metal(b.in, mobj, nullptr, nullptr, nullptr, &e)) {
        err = e;
        return false;
    }
    if (!write_macho_file(mobj, 0, path)) {
        err = "write_macho_file failed";
        return false;
    }
    return true;
}

static bool count_relocs_at(const MetalDeclOutput& out, const MetalTokenStreamSoA& ts,
                            uint32_t tu, uint32_t data_off, const std::string& target,
                            int32_t* out_addend = nullptr)
{
    const DeclTuSlice& sl = out.slice(tu);
    const DeclDataReloc* rel = out.tu_drelocs(tu);
    const SymRec* syms = out.tu_syms(tu);
    bool found = false;
    for (uint32_t i = 0; i < sl.num_data_relocs; i++) {
        if (rel[i].data_off != data_off) continue;
        if (rel[i].sym_idx >= sl.num_syms) continue;
        std::string tn = out.sym_name(ts, tu, syms[rel[i].sym_idx]);
        if (tn == target) {
            found = true;
            if (out_addend) *out_addend = rel[i].addend;
        }
    }
    return found;
}

static uint32_t count_relocs_at_off(const MetalDeclOutput& out, uint32_t tu, uint32_t data_off) {
    const DeclTuSlice& sl = out.slice(tu);
    const DeclDataReloc* rel = out.tu_drelocs(tu);
    uint32_t n = 0;
    for (uint32_t i = 0; i < sl.num_data_relocs; i++) {
        if (rel[i].data_off == data_off) n++;
    }
    return n;
}

// ============================================================
// Test 6: H2 + H3 Extra Layout & HFA Regression vs clang arm64
// ============================================================
static void run_test6_extra_abi() {
    printf("\n=== Test 6: H2 + H3 Packed/Aligned Layout & HFA Classifier vs clang -arch arm64 ===\n");
    int fails_before = g_fail;
    std::string wd = work_dir();
    std::string decl_c = wd + "/t6_decl.c";
    std::string oracle_c = wd + "/t6_oracle.c";
    std::string oracle_bin = wd + "/t6_oracle";

    const char* defs = R"C(
struct __attribute__((packed)) PZero { char c; int : 0; char d; };
struct __attribute__((packed)) QAlign { char c; _Alignas(16) int d; };
struct QAlignAttr { char c; int d __attribute__((aligned(16))); } __attribute__((packed));
struct AlignExpr { char c; _Alignas(8*4) int d; };
struct AlignAttrExpr { char c; int d __attribute__((aligned(8*4))); };
struct PostBitAttr { char a; unsigned x : 3 __attribute__((packed)); char b; };
union YUn { unsigned : 7; };
union PackedU { unsigned x : 1; } __attribute__((packed));
union PackedFieldU { unsigned x : 1 __attribute__((packed)); };
union NamedU { unsigned x : 1; };
union UHfa { struct { double a, b; } p; double a[2]; };
struct ZBF { float x; unsigned : 0; float y; };
struct __attribute__((aligned(16))) A16 { float x, y; };
struct OuterPad { float a; _Alignas(16) float b; };
struct SkipUnnamed { int a; int : 3; int b; };
struct ExtraEmpty { };
)C";

    struct ExtraExpect {
        const char* name;
        int nfields;
        const char* fields[3];
        int agg_kind;
        int agg_count;
    };
    ExtraExpect ex[] = {
        {"PZero", 2, {"c","d"}, A64_AGG_GPR, 1},
        {"QAlign", 2, {"c","d"}, A64_AGG_INDIRECT, 0},
        {"QAlignAttr", 2, {"c","d"}, A64_AGG_INDIRECT, 0},
        {"AlignExpr", 2, {"c","d"}, A64_AGG_INDIRECT, 0},
        {"AlignAttrExpr", 2, {"c","d"}, A64_AGG_INDIRECT, 0},
        {"PostBitAttr", 2, {"a","b"}, A64_AGG_GPR, 1},
        {"YUn", 0, {nullptr}, A64_AGG_GPR, 1},
        {"PackedU", 0, {nullptr}, A64_AGG_GPR, 1},
        {"PackedFieldU", 0, {nullptr}, A64_AGG_GPR, 1},
        {"NamedU", 0, {nullptr}, A64_AGG_GPR, 1},
        {"UHfa", 2, {"p","a"}, A64_AGG_HFA_F64, 2},
        {"ZBF", 2, {"x","y"}, A64_AGG_HFA_F32, 2},
        {"A16", 2, {"x","y"}, A64_AGG_GPR, 2},
        {"OuterPad", 2, {"a","b"}, A64_AGG_INDIRECT, 0},
        {"SkipUnnamed", 2, {"a","b"}, A64_AGG_GPR, 2},
        {"ExtraEmpty", 0, {nullptr}, A64_AGG_NONE, 0},
    };
    const int nex = (int)(sizeof(ex)/sizeof(ex[0]));

    std::string osc;
    osc += "#include <stdio.h>\n#include <stddef.h>\n";
    osc += defs;
    osc += "int main(void) {\n";
    for (int i = 0; i < nex; i++) {
        char buf[512];
        const char* kw = (strstr(ex[i].name, "U") == ex[i].name && strncmp(ex[i].name,"UHfa",4)!=0 &&
                          strncmp(ex[i].name,"Unnamed",7)!=0) ? "union" : "struct";
        // explicit union names
        if (strcmp(ex[i].name,"YUn")==0 || strcmp(ex[i].name,"PackedU")==0 ||
            strcmp(ex[i].name,"PackedFieldU")==0 || strcmp(ex[i].name,"NamedU")==0 ||
            strcmp(ex[i].name,"UHfa")==0) kw = "union";
        snprintf(buf, sizeof(buf), "  printf(\"TYPE %s %%zu %%zu\\n\", sizeof(%s %s), _Alignof(%s %s));\n",
                 ex[i].name, kw, ex[i].name, kw, ex[i].name);
        osc += buf;
        for (int f = 0; f < ex[i].nfields; f++) {
            snprintf(buf, sizeof(buf), "  printf(\"FIELD %s %s %%zu\\n\", offsetof(%s %s, %s));\n",
                     ex[i].name, ex[i].fields[f], kw, ex[i].name, ex[i].fields[f]);
            osc += buf;
        }
    }
    osc += "  return 0;\n}\n";

    check_cond(write_text(decl_c, defs), "t6: write decl source");
    check_cond(write_text(oracle_c, osc), "t6: write oracle source");
    CmdResult cc = run_cmd("/usr/bin/clang -arch arm64 -std=gnu11 -w -Wno-gnu-empty-struct '" + oracle_c + "' -o '" + oracle_bin + "' 2>&1");
    check_cond(cc.exit_code == 0, "t6: clang oracle compile: " + cc.output);
    if (cc.exit_code != 0) return;
    CmdResult run = run_cmd("'" + oracle_bin + "' 2>&1");
    check_cond(run.exit_code == 0, "t6: oracle run");

    struct OType { uint32_t size = 0, align = 0; };
    std::map<std::string, OType> otypes;
    std::map<std::string, uint32_t> ooffs;
    {
        size_t pos = 0;
        while (pos < run.output.size()) {
            size_t nl = run.output.find('\n', pos);
            if (nl == std::string::npos) nl = run.output.size();
            std::string line = run.output.substr(pos, nl - pos);
            pos = nl + 1;
            char nm[128]; unsigned long long a = 0, b = 0; char fn[128];
            if (sscanf(line.c_str(), "TYPE %127s %llu %llu", nm, &a, &b) == 3) {
                otypes[nm] = OType{(uint32_t)a, (uint32_t)b};
            } else if (sscanf(line.c_str(), "FIELD %127s %127s %llu", nm, fn, &a) == 3) {
                ooffs[std::string(nm) + "." + fn] = (uint32_t)a;
            }
        }
    }

    DeclRun dr;
    bool ok = dr.run({decl_c}, {}, {});
    check_cond(ok, "t6: GPU decl pass ok: " + dr.err);
    if (!ok) return;
    check_cond(dr.out.slice(0).error_code == 0 && dr.out.slice(0).overflow_flags == 0,
               "t6: 0 errors/overflows");

    int mismatches = 0;
    for (int i = 0; i < nex; i++) {
        uint32_t tid = 0;
        const TypeRec* gt = find_tag_type(dr.out, dr.ts, 0, ex[i].name, &tid);
        if (!gt) { printf("  [FAIL] missing tag %s\n", ex[i].name); mismatches++; continue; }
        auto it = otypes.find(ex[i].name);
        if (it == otypes.end()) { printf("  [FAIL] oracle missing %s\n", ex[i].name); mismatches++; continue; }
        if (gt->size != it->second.size || gt->align != it->second.align) {
            printf("  [MISMATCH] %s size/align GPU=%u/%u clang=%u/%u\n",
                   ex[i].name, gt->size, gt->align, it->second.size, it->second.align);
            mismatches++;
        }
        for (int f = 0; f < ex[i].nfields; f++) {
            uint32_t goff = 0;
            if (!host_find_field(dr.out, dr.ts, 0, tid, ex[i].fields[f], &goff)) {
                printf("  [MISMATCH] %s.%s not found\n", ex[i].name, ex[i].fields[f]); mismatches++; continue;
            }
            auto oi = ooffs.find(std::string(ex[i].name) + "." + ex[i].fields[f]);
            if (oi == ooffs.end() || oi->second != goff) {
                printf("  [MISMATCH] %s.%s GPU=%u clang=%u\n", ex[i].name, ex[i].fields[f],
                       goff, (oi == ooffs.end()) ? 999u : oi->second);
                mismatches++;
            }
        }
        const Arm64AggClass* ag = &dr.out.tu_agg(0)[tid];
        if ((int)ag->kind != ex[i].agg_kind || (int)ag->count != ex[i].agg_count) {
            printf("  [MISMATCH] %s agg GPU=%u/%u expected=%d/%d\n", ex[i].name,
                   (unsigned)ag->kind, (unsigned)ag->count, ex[i].agg_kind, ex[i].agg_count);
            mismatches++;
        }
    }
    // Scalar / non-aggregate root types must classify as A64_AGG_NONE.
    const Arm64AggClass* allagg = dr.out.tu_agg(0);
    check_cond(allagg[TID_F32].kind == A64_AGG_NONE && allagg[TID_F64].kind == A64_AGG_NONE &&
               allagg[TID_I32].kind == A64_AGG_NONE && allagg[TID_I64].kind == A64_AGG_NONE,
               "t6: scalar root classifier == A64_AGG_NONE");
    printf("  Test 6: %d extra types checked against clang, %d mismatches\n", nex, mismatches);
    check_cond(mismatches == 0, "t6: 0 extra ABI mismatches");
    if (g_fail == fails_before) printf("  Test 6: PASS\n");
}

// ============================================================
// Test 7: H1 Const-Expr Associativity / Promotions / Shifts / Ternary
// ============================================================
static void run_test7_const_expr_h1() {
    printf("\n=== Test 7: H1 Const-Expr Associativity, Promotions, Shifts & Ternary ===\n");
    int fails_before = g_fail;
    std::string wd = work_dir();
    std::string src = wd + "/t7.c";
    const char* csrc = R"C(
int v_div = 20 / 5 / 2;
int v_sub = 20 - 5 - 2;
int v_mod = 20 % 6 % 5;
int v_uslt = ((unsigned short)65535 < -1);
int v_usdiv = ((unsigned short)65535 / -1);
int v_shr = (-16 >> 1u);
long v_tern = (long)(1 ? -1 : 1u);
long v_lit = 4294967296;
enum E7 { E_DIV = 20 / 5 / 2, E_SUB = 20 - 5 - 2, E_MOD = 20 % 6 % 5,
          E_USLT = ((unsigned short)65535 < -1),
          E_USDIV = ((unsigned short)65535 / -1),
          E_SHR = (-16 >> 1u),
          E_TERN = (int)((1 ? -1 : 1u) == 0xFFFFFFFFu) };
)C";
    check_cond(write_text(src, csrc), "t7: write source");
    DeclRun dr;
    bool ok = dr.run({src}, {}, {});
    check_cond(ok, "t7: decl pass ok: " + dr.err);
    if (!ok) return;
    const uint8_t* d = dr.out.tu_data(0);
    auto sym_u32 = [&](const char* n, int64_t expect, const char* label) {
        const SymRec* sr = find_sym_by_name(dr.out, dr.ts, 0, n);
        bool okr = false; uint64_t got = 0; uint32_t sz = 0;
        if (sr) {
            sz = dr.out.tu_types(0)[sr->type_id].size;
            if (sr->section == SEC_BSS) got = 0;
            else if (sr->section == SEC_DATA && sz <= 8) got = read_le(d + (uint32_t)sr->val, sz);
            okr = (sz > 0 && sz <= 8) && (sr->section == SEC_BSS || sr->section == SEC_DATA);
        }
        bool match = false;
        if (okr) {
            if (sz <= 4u) match = ((uint32_t)got == (uint32_t)expect);
            else match = (got == (uint64_t)expect);
        }
        check_cond(match,
                   std::string("t7: ") + label + " expected " + std::to_string(expect) +
                   " got " + std::to_string((unsigned long long)got));
    };
    sym_u32("v_div", 2, "20/5/2");
    sym_u32("v_sub", 13, "20-5-2");
    sym_u32("v_mod", 2, "20%6%5");
    sym_u32("v_uslt", 0, "((unsigned short)65535 < -1)");
    sym_u32("v_usdiv", -65535, "((unsigned short)65535 / -1)");
    sym_u32("v_shr", -8, "(-16 >> 1u)");
    sym_u32("v_tern", 4294967295LL, "(long)(1?-1:1u)");
    {
        const SymRec* sr = find_sym_by_name(dr.out, dr.ts, 0, "v_lit");
        bool okr = false; uint64_t v = 0;
        if (sr) {
            uint32_t sz = dr.out.tu_types(0)[sr->type_id].size;
            if (sz == 8) { v = read_le(d + (uint32_t)sr->val, 8); okr = true; }
        }
        check_cond(okr && v == 4294967296ULL, "t7: long a = 4294967296");
    }
    auto enumv = [&](const char* n, int64_t expect) {
        const SymRec* sr = find_sym_by_name(dr.out, dr.ts, 0, n);
        check_cond(sr && sr->kind == SYM_ENUMVAL && sr->val == expect,
                   std::string("t7: enum ") + n);
    };
    enumv("E_DIV", 2); enumv("E_SUB", 13); enumv("E_MOD", 2);
    enumv("E_USLT", 0); enumv("E_USDIV", -65535); enumv("E_SHR", -8); enumv("E_TERN", 1);
    if (g_fail == fails_before) printf("  Test 7: PASS\n");
}

// ============================================================
// Test 8: H4 + M6 Deferred Tentatives, Composite Re-decl, Self-Ref, Linkage
// ============================================================
static void run_test8_symbols_redecl() {
    printf("\n=== Test 8: H4 + M6 Tentative Definitions, Composite Re-decl, Self-Ref & Linkage ===\n");
    int fails_before = g_fail;
    std::string wd = work_dir();
    std::string src = wd + "/t8.c";
    const char* csrc = R"C(
int x[];
int y;
int x[8];
int c[2] = {1, 2};
extern int c[];
int z;
int z = 5;
void *p = &p;
static int f(int);
int f(int x) { return x; }
__attribute__((weak)) int wdecl;
int wdecl;
int asmv __asm__("custom_asm_name");
extern int asmv;
typedef int TA[];
TA ta;
int h(int a, long b) { return (int)(a + b); }
int h(int, long);
)C";
    check_cond(write_text(src, csrc), "t8: write source");
    DeclRun dr;
    bool ok = dr.run({src}, {}, {});
    check_cond(ok, "t8: decl pass ok: " + dr.err);
    if (!ok) return;
    const DeclTuSlice& sl = dr.out.slice(0);
    check_cond(sl.error_code == 0 && sl.overflow_flags == 0, "t8: 0 errors/overflows");

    const SymRec* sx = find_sym_by_name(dr.out, dr.ts, 0, "x");
    const SymRec* sy = find_sym_by_name(dr.out, dr.ts, 0, "y");
    check_cond(sx && sy, "t8: x/y present");
    if (sx && sy) {
        TypeRec xt = dr.out.tu_types(0)[sx->type_id];
        check_cond(xt.kind == TY_ARRAY && xt.array_len == 8 && xt.size == 32,
                   "t8: x composite type int[8]");
        check_cond(sx->section == SEC_BSS && sy->section == SEC_BSS && sx->is_defined && sy->is_defined,
                   "t8: x/y finalized in BSS");
        uint32_t xs = (uint32_t)sx->val, xe = xs + 32u;
        uint32_t ys = (uint32_t)sy->val, ye = ys + 4u;
        check_cond((xe <= ys) || (ye <= xs), "t8: x and y BSS ranges do not overlap");
    }
    const SymRec* sc = find_sym_by_name(dr.out, dr.ts, 0, "c");
    check_cond(sc != nullptr, "t8: c symbol");
    if (sc) {
        TypeRec ct = dr.out.tu_types(0)[sc->type_id];
        check_cond(ct.kind == TY_ARRAY && ct.array_len == 2 && ct.size == 8,
                   "t8: extern int c[] keeps complete int[2]");
        check_cond(sc->section == SEC_DATA && sc->is_defined, "t8: c is defined data");
        const uint8_t* d = dr.out.tu_data(0) + (uint32_t)sc->val;
        check_cond(read_le(d, 4) == 1 && read_le(d + 4, 4) == 2, "t8: c values 1,2");
    }
    const SymRec* sz = find_sym_by_name(dr.out, dr.ts, 0, "z");
    check_cond(sz && sz->section == SEC_DATA && sz->is_tentative == 0 && sz->is_defined == 1,
               "t8: z initialized clears tentative and uses DATA");
    if (sz) {
        const uint8_t* d = dr.out.tu_data(0) + (uint32_t)sz->val;
        check_cond(read_le(d, 4) == 5, "t8: z == 5");
    }
    const SymRec* sp = find_sym_by_name(dr.out, dr.ts, 0, "p");
    check_cond(sp != nullptr, "t8: self-ref p symbol");
    if (sp) {
        int32_t add = 0;
        bool rel = count_relocs_at(dr.out, dr.ts, 0, (uint32_t)sp->val, "p", &add);
        check_cond(rel && add == 0, "t8: p reloc points to p addend 0");
    }
    const SymRec* sf = find_sym_by_name(dr.out, dr.ts, 0, "f");
    check_cond(sf && sf->kind == SYM_FUNC && sf->linkage == LINK_STATIC && sf->is_defined,
               "t8: static prototype + later definition stays LINK_STATIC");
    const SymRec* sw = find_sym_by_name(dr.out, dr.ts, 0, "wdecl");
    check_cond(sw && sw->is_weak == 1 && sw->is_tentative == 0 && sw->section == SEC_BSS,
               "t8: weak preserved across re-declaration and finalized BSS");
    const SymRec* sa = find_sym_by_name(dr.out, dr.ts, 0, "asmv");
    bool asm_ok = false;
    if (sa && sa->asm_name_len == 15u) {
        asm_ok = (memcmp(dr.ts.d_src + sa->asm_name_off, "custom_asm_name", 15) == 0);
    }
    check_cond(asm_ok, "t8: asm name preserved across extern re-declaration");
    // Tentative incomplete array via typedef must allocate fresh 1-element array.
    const SymRec* sTA = find_sym_by_name(dr.out, dr.ts, 0, "TA");
    const SymRec* sta = find_sym_by_name(dr.out, dr.ts, 0, "ta");
    check_cond(sTA && sta, "t8: TA typedef and ta tentative symbol");
    if (sTA && sta) {
        TypeRec tTA = dr.out.tu_types(0)[sTA->type_id];
        TypeRec tta = dr.out.tu_types(0)[sta->type_id];
        check_cond(tTA.kind == TY_ARRAY && tTA.array_len == 0,
                   "t8: typedef TA[] not mutated by tentative ta");
        check_cond(tta.kind == TY_ARRAY && tta.array_len == 1 && tta.size == 4 &&
                   sta->section == SEC_BSS && sta->is_defined && sta->is_tentative == 0,
                   "t8: tentative TA ta completed to fresh 1-element array in BSS");
    }
    // Prototype after a definition must not overwrite defined SymRec/FuncJob signature.
    const SymRec* sh = find_sym_by_name(dr.out, dr.ts, 0, "h");
    bool h_ok = false;
    if (sh && sh->kind == SYM_FUNC && sh->is_defined && sh->func_job_idx != UINT32_MAX) {
        uint32_t jidx = (uint32_t)(sh->func_job_idx - sl.job_base);
        if (jidx < sl.num_func_jobs) {
            const FuncJob& jb = dr.out.tu_jobs(0)[jidx];
            TypeRec ft = dr.out.tu_types(0)[sh->type_id];
            h_ok = (jb.func_type_id == sh->type_id && jb.params_count == 2u &&
                    ft.members_count == 2u);
        }
    }
    check_cond(h_ok, "t8: prototype after definition preserves SymRec/FuncJob params");
    // z must not have consumed BSS: x(32)+y(4)+wdecl(4)+asmv(4)+ta(4) = 48.
    check_cond(sl.bss_size == 48u, "t8: deferred tentative BSS has zero wasted space (got " +
               std::to_string(sl.bss_size) + ")");
    if (g_fail == fails_before) printf("  Test 8: PASS\n");
}

// ============================================================
// Test 9: H5 Overwrite Zeroing / Reloc Invalidation + Weak 2-TU Native
// ============================================================
static void run_test9_overwrite_native() {
    printf("\n=== Test 9: H5 Init Overwrite Cleanup & Weak Symbols Native Link ===\n");
    int fails_before = g_fail;
    std::string wd = work_dir();
    std::string src = wd + "/t9.c";
    const char* csrc = R"C(
int a[2] = {10, 20};
int *pa[1] = { [0] = &a[1], [0] = 0 };
int *pb[2] = { [0] = &a[1], [1] = &a[0], [0] = 0 };
const char *ps[1] = { [0] = "foo", [0] = "bar" };
struct E9 { int a; int b; };
struct O9 { struct E9 e; };
struct O9 o = { .e = {1, 2}, .e = {.b = 3} };
union UA9 { int a; char b; };
union UA9 ua = { .a = 0x12345678, .b = 1 };
void *selfp = &selfp;
)C";
    check_cond(write_text(src, csrc), "t9: write source");
    DeclRun dr;
    bool ok = dr.run({src}, {}, {});
    check_cond(ok, "t9: decl pass ok: " + dr.err);
    if (!ok) return;

    auto get_sym = [&](const char* n) { return find_sym_by_name(dr.out, dr.ts, 0, n); };
    const uint8_t* d = dr.out.tu_data(0);
    const SymRec* so = get_sym("o");
    check_cond(so != nullptr, "t9: o symbol");
    if (so) {
        const uint8_t* b = d + (uint32_t)so->val;
        check_cond(read_le(b, 4) == 0 && read_le(b + 4, 4) == 3,
                   "t9: .e={1,2}, .e={.b=3} zeroes overwritten e.a");
    }
    const SymRec* sua = get_sym("ua");
    check_cond(sua != nullptr, "t9: ua symbol");
    if (sua) {
        const uint8_t* b = d + (uint32_t)sua->val;
        check_cond(b[0] == 1 && b[1] == 0 && b[2] == 0 && b[3] == 0,
                   "t9: union arm switch zeroes old arm bytes");
    }
    const SymRec* spa = get_sym("pa");
    check_cond(spa != nullptr, "t9: pa symbol");
    if (spa) {
        uint32_t off = (uint32_t)spa->val;
        check_cond(count_relocs_at_off(dr.out, 0, off) == 0, "t9: pa has 0 relocs after overwrite");
        bool pa_zero = (spa->section == SEC_BSS) || (spa->section == SEC_DATA && read_le(d + off, 8) == 0);
        check_cond(pa_zero, "t9: pa[0] == 0 (all-zero object may live in BSS)");
    }
    const SymRec* spb = get_sym("pb");
    check_cond(spb != nullptr, "t9: pb symbol");
    if (spb) {
        uint32_t off = (uint32_t)spb->val;
        check_cond(spb->section == SEC_DATA, "t9: pb stays DATA due to second reloc");
        check_cond(count_relocs_at_off(dr.out, 0, off) == 0, "t9: pb[0] reloc invalidated");
        check_cond(count_relocs_at_off(dr.out, 0, off + 8u) == 1, "t9: pb[1] reloc preserved");
        check_cond(read_le(d + off, 8) == 0, "t9: pb[0] bytes zeroed in __data");
    }
    const SymRec* sps = get_sym("ps");
    check_cond(sps != nullptr, "t9: ps symbol");
    if (sps) {
        uint32_t off = (uint32_t)sps->val;
        check_cond(count_relocs_at_off(dr.out, 0, off) == 1, "t9: ps has exactly 1 reloc");
        bool bar_ok = false;
        const DeclTuSlice& sl = dr.out.slice(0);
        const DeclDataReloc* rel = dr.out.tu_drelocs(0);
        const SymRec* syms = dr.out.tu_syms(0);
        for (uint32_t i = 0; i < sl.num_data_relocs; i++) {
            if (rel[i].data_off != off) continue;
            const SymRec& tgt = syms[rel[i].sym_idx];
            if (tgt.section == SEC_CONST && tgt.val >= 0) {
                const uint8_t* rp = dr.out.tu_rodata(0) + (uint32_t)tgt.val;
                uint32_t rosz = sl.rodata_size - (uint32_t)tgt.val;
                if (rosz >= 4 && memcmp(rp, "bar", 4) == 0) bar_ok = true;
            }
        }
        check_cond(bar_ok, "t9: ps[0] reloc points to \"bar\"");
    }
    const SymRec* sself = get_sym("selfp");
    check_cond(sself != nullptr, "t9: selfp symbol");
    if (sself) {
        int32_t add = 0;
        check_cond(count_relocs_at(dr.out, dr.ts, 0, (uint32_t)sself->val, "selfp", &add) && add == 0,
                   "t9: selfp reloc -> selfp");
    }

    std::string obj, err;
    check_cond(write_decl_tu_object(dr, 0, wd + "/t9.o", err), "t9: emit object: " + err);
    std::string harness = wd + "/t9_h.c";
    const char* hsrc = R"C(
#include <stdio.h>
#include <string.h>
extern int a[2];
extern int *pa[1];
extern int *pb[2];
extern const char *ps[1];
extern void *selfp;
struct E9 { int a; int b; };
struct O9 { struct E9 e; };
extern struct O9 o;
union UA9 { int a; char b; };
extern union UA9 ua;
int main(void) {
    int fail = 0;
    if (pa[0] != 0) { printf("pa fail\n"); fail++; }
    if (pb[0] != 0 || pb[1] != &a[0]) { printf("pb fail\n"); fail++; }
    if (strcmp(ps[0], "bar") != 0) { printf("ps fail: %s\n", ps[0]); fail++; }
    if (!(o.e.a == 0 && o.e.b == 3)) { printf("o fail %d %d\n", o.e.a, o.e.b); fail++; }
    if (ua.b != 1 || *(int*)&ua != 1) { printf("ua fail %x\n", *(int*)&ua); fail++; }
    if (selfp != (void*)&selfp) { printf("selfp fail\n"); fail++; }
    if (fail) { printf("T9 FAIL %d\n", fail); return 1; }
    printf("T9 PASS\n");
    return 0;
}
)C";
    check_cond(write_text(harness, hsrc), "t9: write harness");
    std::string exe = wd + "/t9_bin";
    CmdResult link = run_cmd("/usr/bin/clang -O2 '" + harness + "' '" + wd + "/t9.o' -o '" + exe + "' 2>&1");
    check_cond(link.exit_code == 0, "t9: link harness: " + link.output);
    if (link.exit_code == 0) {
        CmdResult rr = run_cmd("'" + exe + "' 2>&1");
        printf("  %s", rr.output.c_str());
        check_cond(rr.exit_code == 0 && rr.output.find("T9 PASS") != std::string::npos,
                   "t9: native execution of overwrite cleanup");
    }

    // Weak duplicate definitions across 2 TUs linked natively.
    std::string w0 = wd + "/t9_w0.c", w1 = wd + "/t9_w1.c";
    check_cond(write_text(w0, "__attribute__((weak)) int wdup = 11;\nint w0 = 1;\n"), "t9: weak TU0");
    check_cond(write_text(w1, "__attribute__((weak)) int wdup = 22;\nint w1 = 2;\n"), "t9: weak TU1");
    DeclRun dw;
    bool wok = dw.run({w0, w1}, {}, {});
    check_cond(wok, "t9: weak decl pass ok: " + dw.err);
    if (wok) {
        const SymRec* sw0 = find_sym_by_name(dw.out, dw.ts, 0, "wdup");
        const SymRec* sw1 = find_sym_by_name(dw.out, dw.ts, 1, "wdup");
        check_cond(sw0 && sw0->is_weak == 1 && sw1 && sw1->is_weak == 1, "t9: weak flags set");
        std::string e0, e1;
        check_cond(write_decl_tu_object(dw, 0, wd + "/t9_w0.o", e0), "t9: emit weak TU0: " + e0);
        check_cond(write_decl_tu_object(dw, 1, wd + "/t9_w1.o", e1), "t9: emit weak TU1: " + e1);
        std::string wh = wd + "/t9_wh.c";
        check_cond(write_text(wh, R"C(
#include <stdio.h>
extern int wdup; extern int w0; extern int w1;
int main(void) {
    if (wdup != 11 && wdup != 22) { printf("weak fail %d\n", wdup); return 1; }
    if (w0 != 1 || w1 != 2) { printf("w0/w1 fail\n"); return 1; }
    printf("T9W PASS\n");
    return 0;
}
)C"), "t9: weak harness");
        std::string wexe = wd + "/t9_wbin";
        CmdResult wl = run_cmd("/usr/bin/clang -O2 '" + wh + "' '" + wd + "/t9_w0.o' '" + wd + "/t9_w1.o' -o '" + wexe + "' 2>&1");
        check_cond(wl.exit_code == 0, "t9: weak link: " + wl.output);
        if (wl.exit_code == 0) {
            CmdResult wr = run_cmd("'" + wexe + "' 2>&1");
            printf("  %s", wr.output.c_str());
            check_cond(wr.exit_code == 0 && wr.output.find("T9W PASS") != std::string::npos,
                       "t9: weak 2-TU native execution");
        }
    }
    if (g_fail == fails_before) printf("  Test 9: PASS\n");
}

// ============================================================
// Test 10: H6 >8-byte Alignment Preserved Through Mach-O Bridge
// ============================================================
static void run_test10_alignment_native() {
    printf("\n=== Test 10: H6 _Alignas(64) Data/BSS Alignment After Unaligned Predecessor ===\n");
    int fails_before = g_fail;
    std::string wd = work_dir();
    std::string src = wd + "/t10.c";
    check_cond(write_text(src, "_Alignas(64) int g64 = 7;\n_Alignas(64) int b64;\n"), "t10: write source");
    DeclRun dr;
    bool ok = dr.run({src}, {}, {});
    check_cond(ok, "t10: decl pass ok: " + dr.err);
    if (!ok) return;
    const DeclTuSlice& sl = dr.out.slice(0);
    check_cond(sl.data_max_align >= 64u && sl.bss_max_align >= 64u,
               "t10: data/bss max align >= 64");
    const SymRec* sg = find_sym_by_name(dr.out, dr.ts, 0, "g64");
    const SymRec* sb = find_sym_by_name(dr.out, dr.ts, 0, "b64");
    check_cond(sg && sg->align >= 64 && sb && sb->align >= 64, "t10: SymRec align >= 64");
    std::string err;
    check_cond(write_decl_tu_object(dr, 0, wd + "/t10.o", err), "t10: emit aligned object: " + err);

    std::string pred = wd + "/t10_pred.c";
    check_cond(write_text(pred, "char pred_data[3] = {1,2,3};\nchar pred_bss[3];\n"), "t10: pred source");
    CmdResult pc = run_cmd("/usr/bin/clang -arch arm64 -c '" + pred + "' -o '" + wd + "/t10_pred.o' 2>&1");
    check_cond(pc.exit_code == 0, "t10: clang pred object: " + pc.output);

    std::string harness = wd + "/t10_h.c";
    check_cond(write_text(harness, R"C(
#include <stdio.h>
#include <stdint.h>
extern int g64; extern int b64;
int main(void) {
    int fail = 0;
    printf("g64 addr=%p b64 addr=%p\n", (void*)&g64, (void*)&b64);
    if (((uintptr_t)&g64 % 64u) != 0u) { printf("g64 alignment fail\n"); fail++; }
    if (((uintptr_t)&b64 % 64u) != 0u) { printf("b64 alignment fail\n"); fail++; }
    if (g64 != 7 || b64 != 0) { printf("values fail\n"); fail++; }
    if (fail) { printf("T10 FAIL %d\n", fail); return 1; }
    printf("T10 PASS\n");
    return 0;
}
)C"), "t10: harness source");
    std::string exe = wd + "/t10_bin";
    CmdResult link = run_cmd("/usr/bin/clang -O2 '" + wd + "/t10_pred.o' '" + wd + "/t10.o' '" + harness + "' -o '" + exe + "' 2>&1");
    check_cond(link.exit_code == 0, "t10: link after unaligned predecessor: " + link.output);
    if (link.exit_code == 0) {
        CmdResult rr = run_cmd("'" + exe + "' 2>&1");
        printf("  %s", rr.output.c_str());
        check_cond(rr.exit_code == 0 && rr.output.find("T10 PASS") != std::string::npos,
                   "t10: native 64-byte alignment verified");
    }
    // Host validation: reject section alignment > 4096 (p2 > 12).
    {
        GpuArm64Builder b;
        b.begin_tu();
        uint32_t bs = 0;
        export_decl_tu_to_arm64_builder(dr.out, 0, dr.ts, b, &bs);
        b.end_tu(bs);
        if (!b.in.tus.empty()) b.in.tus[0].data_align_p2 = 13u;
        MetalMachoOutput mo; std::string e;
        bool hv = run_gpu_arm64_macho_metal(b.in, mo, nullptr, nullptr, nullptr, &e);
        check_cond(!hv, "t10: reject section align_p2 > 12");
    }
    if (g_fail == fails_before) printf("  Test 10: PASS\n");
}

// ============================================================
// Test 11: H7 + H8 + M1/M2/M5 Misc Fixes, Negative & Host Validation
// ============================================================
static void run_test11_misc_fixes() {
    printf("\n=== Test 11: H7 H8 M1/M2/M5 Float32, Int128, Bounds, Init Polish & Host Validation ===\n");
    int fails_before = g_fail;
    std::string wd = work_dir();
    std::string src = wd + "/t11.c";
    const char* csrc = R"C(
#define UINT64_MAX 18446744073709551615ULL
float fbig = 9223372586610589697ULL;
unsigned __int128 neg = -1;
signed __int128 pos = UINT64_MAX;
char big[9000];
int mat[2][2] = {1, 2, 3, 4};
char sbr[] = {"xy"};
typedef int A[];
A x = {1, 2};
A y = {1, 2, 3};
int addr[4] = {0, 1, 2, 3};
const void *p1 = (char*)addr + 1;
int *p2 = &addr[2] + 1;
int scalar_braced = {3};
int fcmp_lt = (1.0 < 2.0);
int fcmp_ge = (3.0 >= 2.0);
int fcmp_ne = (1.0 != 1.0);
struct UB11 { int a; int : 3; int b; };
struct UB11 ub = {1, 2};
)C";
    check_cond(write_text(src, csrc), "t11: write source");
    DeclRun dr;
    bool ok = dr.run({src}, {}, {});
    check_cond(ok, "t11: decl pass ok: " + dr.err);
    if (!ok) return;
    const DeclTuSlice& sl = dr.out.slice(0);
    check_cond(sl.error_code == 0 && sl.overflow_flags == 0, "t11: 0 errors/overflows");

    auto get_sym = [&](const char* n) { return find_sym_by_name(dr.out, dr.ts, 0, n); };
    const uint8_t* d = dr.out.tu_data(0);
    // float f = 9223372586610589697ULL -> 0x5f000001
    const SymRec* sf = get_sym("fbig");
    check_cond(sf != nullptr, "t11: fbig symbol");
    if (sf) {
        const uint8_t* b = d + (uint32_t)sf->val;
        check_cond(sf->section == SEC_DATA && read_le(b, 4) == 0x5F000001ULL,
                   "t11: direct int->f32 rounding == 0x5f000001 (got 0x" +
                   std::to_string(read_le(b, 4)) + ")");
    }
    const SymRec* sneg = get_sym("neg");
    const SymRec* spos = get_sym("pos");
    check_cond(sneg && spos, "t11: int128 symbols");
    if (sneg && spos) {
        const uint8_t* bn = d + (uint32_t)sneg->val;
        const uint8_t* bp = d + (uint32_t)spos->val;
        bool neg_ok = (read_le(bn, 8) == 0xFFFFFFFFFFFFFFFFULL &&
                       read_le(bn + 8, 8) == 0xFFFFFFFFFFFFFFFFULL);
        bool pos_ok = (read_le(bp, 8) == 0xFFFFFFFFFFFFFFFFULL && read_le(bp + 8, 8) == 0);
        check_cond(neg_ok, "t11: unsigned __int128 neg = -1");
        check_cond(pos_ok, "t11: signed __int128 pos = UINT64_MAX");
    }
    const SymRec* sbig = get_sym("big");
    check_cond(sbig && dr.out.tu_types(0)[sbig->type_id].size == 9000 &&
               sbig->section == SEC_BSS && sl.bss_size >= 9000,
               "t11: char big[9000] succeeds in BSS independent of data_cap");
    const SymRec* smat = get_sym("mat");
    check_cond(smat != nullptr, "t11: mat symbol");
    if (smat) {
        const uint8_t* b = d + (uint32_t)smat->val;
        check_cond(read_le(b, 4) == 1 && read_le(b + 4, 4) == 2 &&
                   read_le(b + 8, 4) == 3 && read_le(b + 12, 4) == 4,
                   "t11: int mat[2][2] = {1,2,3,4} brace-elided");
    }
    const SymRec* ssbr = get_sym("sbr");
    check_cond(ssbr != nullptr, "t11: sbr symbol");
    if (ssbr) {
        TypeRec t = dr.out.tu_types(0)[ssbr->type_id];
        const uint8_t* b = d + (uint32_t)ssbr->val;
        check_cond(t.array_len == 3 && t.size == 3 && b[0] == 'x' && b[1] == 'y' && b[2] == 0,
                   "t11: char sbr[] = {\"xy\"}");
    }
    const SymRec* sA = get_sym("A");
    const SymRec* sx = get_sym("x");
    const SymRec* sy = get_sym("y");
    check_cond(sA && sx && sy, "t11: typedef A and x/y symbols");
    if (sA && sx && sy) {
        TypeRec ta = dr.out.tu_types(0)[sA->type_id];
        TypeRec tx = dr.out.tu_types(0)[sx->type_id];
        TypeRec ty = dr.out.tu_types(0)[sy->type_id];
        check_cond(ta.kind == TY_ARRAY && ta.array_len == 0,
                   "t11: typedef A[] shared type not mutated");
        check_cond(tx.kind == TY_ARRAY && tx.array_len == 2 && tx.size == 8,
                   "t11: A x = {1,2} fresh TypeRec len2");
        check_cond(ty.kind == TY_ARRAY && ty.array_len == 3 && ty.size == 12,
                   "t11: A y = {1,2,3} fresh TypeRec len3");
        check_cond(sx->type_id != sy->type_id && sx->type_id != sA->type_id &&
                   sy->type_id != sA->type_id, "t11: x/y distinct array TypeRecs");
        const uint8_t* bx = d + (uint32_t)sx->val;
        const uint8_t* by = d + (uint32_t)sy->val;
        check_cond(read_le(bx, 4) == 1 && read_le(bx + 4, 4) == 2 &&
                   read_le(by, 4) == 1 && read_le(by + 4, 4) == 2 && read_le(by + 8, 4) == 3,
                   "t11: x/y initialized bytes");
    }
    const SymRec* sp1 = get_sym("p1");
    const SymRec* sp2 = get_sym("p2");
    check_cond(sp1 && sp2, "t11: p1/p2 symbols");
    if (sp1) {
        int32_t add = 999;
        bool rel = count_relocs_at(dr.out, dr.ts, 0, (uint32_t)sp1->val, "addr", &add);
        check_cond(rel && add == 1, "t11: (char*)addr + 1 addend +1 (add=" +
                   std::to_string((int)add) + ")");
    }
    if (sp2) {
        int32_t add = 0;
        bool rel = count_relocs_at(dr.out, dr.ts, 0, (uint32_t)sp2->val, "addr", &add);
        check_cond(rel && add == 12, "t11: &addr[2] + 1 addend +12");
    }
    const SymRec* ssb = get_sym("scalar_braced");
    check_cond(ssb && read_le(d + (uint32_t)ssb->val, 4) == 3,
               "t11: int scalar_braced = {3}");
    auto int_val = [&](const SymRec* sr) -> uint32_t {
        if (!sr) return 0xDEADBEEFu;
        if (sr->section == SEC_BSS) return 0u;
        return (uint32_t)read_le(d + (uint32_t)sr->val, 4);
    };
    const SymRec* sfc1 = get_sym("fcmp_lt");
    const SymRec* sfc2 = get_sym("fcmp_ge");
    const SymRec* sfc3 = get_sym("fcmp_ne");
    check_cond(int_val(sfc1) == 1, "t11: float const compare 1.0<2.0");
    check_cond(int_val(sfc2) == 1, "t11: float const compare 3.0>=2.0");
    check_cond(int_val(sfc3) == 0, "t11: float const compare 1.0!=1.0");
    const SymRec* sub = get_sym("ub");
    check_cond(sub != nullptr, "t11: ub symbol");
    if (sub) {
        const uint8_t* b = d + (uint32_t)sub->val;
        check_cond(read_le(b, 4) == 1 && read_le(b + 8, 4) == 2,
                   "t11: positional init skips unnamed bitfield (ub.b == 2)");
    }

    // ---- Negative tests: must fail cleanly ----
    auto expect_fail = [&](const std::string& body, const char* label) {
        std::string f = wd + "/t11_neg.c";
        write_text(f, body);
        DeclRun nd;
        bool nok = nd.run({f}, {}, {});
        check_cond(!nok, std::string("t11 negative: ") + label + " must fail");
        check_cond(!nd.err.empty(), std::string("t11 negative: ") + label + " reports error");
    };
    expect_fail("char a[4294967297ULL];\n", "array bound overflow 64-bit");
    expect_fail("int a[1] = {[4] = 77};\n", "designated index out of bounds");
    {
        std::string ex = "int g = ";
        for (int i = 0; i < 160; i++) ex += "- ";
        ex += "1;\n";
        expect_fail(ex, ">128-term expression stack overflow");
    }
    expect_fail("int g = (int)(1.5 & 2.0);\n", "unsupported float bitwise arithmetic");
    expect_fail("int g = (int)((unsigned __int128)1 << 70);\n", "unsupported >64-bit int128 shift");
    expect_fail("int prod[1073741824];\n", "array extent product overflow");
    expect_fail("int arr[4]; int *ap = &arr[1] + 2000000000;\n", "address addend exceeds int32");
    expect_fail("_Alignas(3) int a;\n", "non-power-of-two _Alignas");

    // ---- M5 host input validation ----
    {
        MetalTokenStreamSoA empty_ts;
        MetalDeclOutput o;
        std::string e;
        bool hv = run_gpu_decl_pass_metal(empty_ts, nil, 1u, o, nullptr, nullptr, &e);
        check_cond(!hv && !e.empty() && o.num_tus == 0 && o.tu_slices.buf == nil,
                   "t11: host rejects d_tus=nil with num_tus=1");
    }
    {
        // Build a valid DeclRun then corrupt TuDesc ranges into a fresh buffer.
        std::string good = wd + "/t11_good.c";
        write_text(good, "int gv = 1;\n");
        DeclRun dr2;
        if (dr2.run({good}, {}, {})) {
            size_t bytes = sizeof(TuDesc);
            TuDesc td = *(const TuDesc*)[dr2.d_tus contents];
            id<MTLBuffer> bad_tok = [metal_device() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            TuDesc* p1 = (TuDesc*)[bad_tok contents];
            *p1 = td; p1->tok_start = 1000000u; p1->tok_count = 1u;
            MetalDeclOutput o1; std::string e1;
            bool r1 = run_gpu_decl_pass_metal(dr2.ts, bad_tok, 1u, o1, nullptr, nullptr, &e1);
            check_cond(!r1 && !e1.empty() && o1.num_tus == 0, "t11: host rejects tok range OOB");
            [bad_tok release];

            id<MTLBuffer> bad_pp = [metal_device() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            TuDesc* p2 = (TuDesc*)[bad_pp contents];
            *p2 = td; p2->pp_off = 1000000u; p2->pp_len = 10u;
            MetalDeclOutput o2; std::string e2;
            bool r2 = run_gpu_decl_pass_metal(dr2.ts, bad_pp, 1u, o2, nullptr, nullptr, &e2);
            check_cond(!r2 && !e2.empty() && o2.num_tus == 0, "t11: host rejects pp range OOB");
            [bad_pp release];

            id<MTLBuffer> small = [metal_device() newBufferWithLength:8u options:MTLResourceStorageModeShared];
            MetalDeclOutput o3; std::string e3;
            bool r3 = run_gpu_decl_pass_metal(dr2.ts, small, 1u, o3, nullptr, nullptr, &e3);
            check_cond(!r3 && !e3.empty() && o3.num_tus == 0, "t11: host rejects short d_tus buffer");
            [small release];
        } else {
            check_cond(false, "t11: helper decl run failed: " + dr2.err);
        }
    }
    if (g_fail == fails_before) printf("  Test 11: PASS\n");
}


// ============================================================
// Test 12: Linux 6.12.6 ARM64 remaining-gap regression suite (Decl Pass)
// ============================================================
static void run_test12_linux_arm64_gaps() {
    printf("\n=== Test 12: Linux 6.12.6 ARM64 Remaining Gaps (Decl Pass) ===\n");
    int fails_before = g_fail;
    std::string wd = work_dir();
    std::string src = wd + "/t12_gaps.c";

    std::string csrc = std::string(R"C(
typedef void (*fn_t)(int);
static void fn_a(int x) { (void)x; }
static void fn_b(int x) { (void)x; }
struct Entry { const char *name; void *data; };
struct Entry table[] = {
  { "a", (fn_a == (fn_t)0) ? fn_a : fn_a },
  { "b", ((((fn_a == (fn_t)0) ? fn_a : fn_a) == (fn_t)0) ? fn_a : fn_b) },
};
int fn_eq_same = (fn_a == fn_a);
int fn_ne_null = (fn_a != 0);
int fn_eq_null = (fn_a == 0);

struct Store { int pad; char data[16]; };
struct Store store = { 0, "hi" };
struct Store *store_ptrs[(sizeof(store) / sizeof((store)[0])) + 1];
char *p_store = store.data;
struct Outer { int pre; struct Inner { int x; char name[8]; } in; };
struct Outer outer = { 0, { 0, "abc" } };
char *p_outer = outer.in.name;

struct Pair { int first; int second; };
struct Pair pairs[8] = {
  [0 ... 7] = { .first = 1, .second = 2 },
  [4] = { .first = 9 }
};
struct PtrPair { const void *p; };
struct PtrPair pp[4] = { [0 ... 3] = { .p = &store } };
void (*fns[6])(void) = { [0 ... 5] = fn_a, [2] = fn_b };

struct Ftr { int id; const char *name; };
struct Reg { const struct Ftr *reg; const char * const *names; };
struct Reg reg = {
  .reg = &(struct Ftr){ .id = 3, .name = "abc" },
  .names = (const char * const []){ "LEN0033", (void *)0 },
};
)C");
    // Deep nested ternary/constant expression (>64 stack entries, <=128).
    csrc += "int deep_expr = ";
    for (int i = 0; i < 90; i++) csrc += "(";
    csrc += "1";
    for (int i = 0; i < 90; i++) csrc += " ? (1 ? 42 : 0) : 0)";
    csrc += ";\n";

    check_cond(write_text(src, csrc), "t12: write source");
    DeclRun dr;
    bool ok = dr.run({src}, {}, {});
    check_cond(ok, "t12: decl pass ok: " + dr.err);
    if (!ok) return;
    const DeclTuSlice& sl = dr.out.slice(0);
    check_cond(sl.error_code == 0 && sl.overflow_flags == 0, "t12: 0 errors/overflows");
    const uint8_t* d = dr.out.tu_data(0);
    const uint8_t* ro = dr.out.tu_rodata(0);
    const SymRec* syms = dr.out.tu_syms(0);
    const DeclDataReloc* drels = dr.out.tu_drelocs(0);
    auto get_sym = [&](const char* n) { return find_sym_by_name(dr.out, dr.ts, 0, n); };
    auto sym_at_reloc = [&](uint32_t off, const std::string& target) -> bool {
        for (uint32_t i = 0; i < sl.num_data_relocs; i++) {
            if (drels[i].data_off != off) continue;
            if (drels[i].sym_idx >= sl.num_syms) continue;
            if (dr.out.sym_name(dr.ts, 0, syms[drels[i].sym_idx]) == target) return true;
        }
        return false;
    };
    auto reloc_target_idx = [&](uint32_t off, int32_t* out_add = nullptr) -> int {
        for (uint32_t i = 0; i < sl.num_data_relocs; i++) {
            if (drels[i].data_off == off) {
                if (out_add) *out_add = drels[i].addend;
                return (int)drels[i].sym_idx;
            }
        }
        return -1;
    };

    // A1 deep const expr
    {
        const SymRec* sd = get_sym("deep_expr");
        bool vok = false; uint32_t v = 0;
        if (sd && sd->section == SEC_DATA && sd->val >= 0) {
            v = (uint32_t)read_le(d + (uint32_t)sd->val, 4);
            vok = true;
        }
        check_cond(vok && v == 42, "t12: deep nested ternary const expr == 42");
    }

    // A2 symbol comparisons and ternaries
    {
        const SymRec* eqp = get_sym("fn_eq_same");
        const SymRec* nen = get_sym("fn_ne_null");
        const SymRec* eqn = get_sym("fn_eq_null");
        auto ival = [&](const SymRec* s) -> int {
            if (!s) return -999;
            if (s->section == SEC_BSS) return 0;
            return (int)read_le(d + (uint32_t)s->val, 4);
        };
        check_cond(eqp && ival(eqp) == 1, "t12: fn_a == fn_a folds to 1");
        check_cond(nen && ival(nen) == 1, "t12: fn_a != 0 folds to 1");
        check_cond(eqn && ival(eqn) == 0, "t12: fn_a == 0 folds to 0");
        const SymRec* tab = get_sym("table");
        check_cond(tab != nullptr, "t12: table symbol");
        if (tab) {
            uint32_t base = (uint32_t)tab->val;
            check_cond(sym_at_reloc(base + 8u, "fn_a"), "t12: table[0].data -> fn_a");
            check_cond(sym_at_reloc(base + 24u, "fn_b"), "t12: table[1].data -> fn_b (nested ternary)");
        }
    }

    // A3 bare array-member decay
    {
        const SymRec* ps = get_sym("p_store");
        const SymRec* po = get_sym("p_outer");
        int add = 0; int tgt = -1;
        if (ps) tgt = reloc_target_idx((uint32_t)ps->val, &add);
        check_cond(ps && tgt >= 0 && tgt < (int)sl.num_syms &&
                   dr.out.sym_name(dr.ts, 0, syms[tgt]) == "store" && add == 4,
                   "t12: store.data decay -> store+4");
        add = 0; tgt = -1;
        if (po) tgt = reloc_target_idx((uint32_t)po->val, &add);
        check_cond(po && tgt >= 0 && tgt < (int)sl.num_syms &&
                   dr.out.sym_name(dr.ts, 0, syms[tgt]) == "outer" && add == 8,
                   "t12: outer.in.name decay -> outer+8");
    }

    // Global sizeof((arr)[0]) / ARRAY_SIZE bound (B5 decl-side)
    {
        const SymRec* sps = get_sym("store_ptrs");
        bool ok_sz = false;
        if (sps) {
            TypeRec st = dr.out.tu_types(0)[sps->type_id];
            ok_sz = (st.kind == TY_ARRAY && st.array_len == 2u && st.size == 16u);
        }
        check_cond(ok_sz, "t12: global sizeof(store)/sizeof((store)[0]) array bound");
    }

    // A4 range designators (aggregate replication + relocation overwrite)
    {
        const SymRec* sp = get_sym("pairs");
        check_cond(sp != nullptr, "t12: pairs symbol");
        if (sp) {
            uint32_t b = (uint32_t)sp->val;
            auto first_at = [&](int i) { return (int)read_le(d + b + (uint32_t)(i * 8), 4); };
            auto second_at = [&](int i) { return (int)read_le(d + b + (uint32_t)(i * 8 + 4), 4); };
            bool pair_ok = true;
            for (int i = 0; i < 8; i++) {
                int ef = (i == 4) ? 9 : 1;
                int es = (i == 4) ? 0 : 2;
                if (first_at(i) != ef || second_at(i) != es) pair_ok = false;
            }
            check_cond(pair_ok, "t12: pairs[0..7] range aggregate + [4] overwrite");
        }
        const SymRec* spp = get_sym("pp");
        check_cond(spp != nullptr, "t12: pp symbol");
        if (spp) {
            uint32_t b = (uint32_t)spp->val;
            bool all_store = true;
            for (int i = 0; i < 4; i++) {
                if (!sym_at_reloc(b + (uint32_t)(i * 8), "store")) all_store = false;
            }
            check_cond(all_store, "t12: pp[0..3].p reloc replicated");
        }
        const SymRec* sf = get_sym("fns");
        check_cond(sf != nullptr, "t12: fns symbol");
        if (sf) {
            uint32_t b = (uint32_t)sf->val;
            bool fns_ok = true;
            for (int i = 0; i < 6; i++) {
                const char* expect = (i == 2) ? "fn_b" : "fn_a";
                if (!sym_at_reloc(b + (uint32_t)(i * 8), expect)) fns_ok = false;
                if (count_relocs_at_off(dr.out, 0, b + (uint32_t)(i * 8)) != 1u) fns_ok = false;
            }
            check_cond(fns_ok, "t12: fns[0..5] range relocs + [2] overwrite");
        }
    }

    // A5 global compound literals (&(T){...} and (array_type){...})
    {
        const SymRec* sr = get_sym("reg");
        check_cond(sr != nullptr, "t12: reg symbol");
        if (sr) {
            uint32_t b = (uint32_t)sr->val;
            int add = 0;
            int tgt = reloc_target_idx(b, &add);
            check_cond(tgt >= 0 && tgt < (int)sl.num_syms,
                       "t12: reg.reg reloc to synthetic clit");
            if (tgt >= 0 && tgt < (int)sl.num_syms) {
                SymRec cs = syms[tgt];
                std::string an = dr.out.sym_name(dr.ts, 0, cs);
                check_cond(cs.kind == SYM_VAR && cs.is_synth_name != 0u &&
                           cs.section == SEC_DATA &&
                           an.find(".Lclit") == 0,
                           "t12: &(struct Ftr){...} synthetic .Lclit data symbol");
                uint32_t cb = (uint32_t)cs.val;
                check_cond((int)read_le(d + cb, 4) == 3,
                           "t12: clit struct .id == 3");
                int nadd = 0;
                int ntgt = reloc_target_idx(cb + 8u, &nadd);
                bool name_ok = false;
                if (ntgt >= 0 && ntgt < (int)sl.num_syms) {
                    SymRec ns = syms[ntgt];
                    if (ns.section == SEC_CONST && ns.val >= 0) {
                        const char* sp = (const char*)(ro + (uint32_t)ns.val);
                        name_ok = (memcmp(sp, "abc", 4) == 0);
                    }
                }
                check_cond(name_ok, "t12: clit struct .name -> rodata \"abc\"");
            }
            int nadd = 0;
            int ntgt = reloc_target_idx(b + 8u, &nadd);
            check_cond(ntgt >= 0 && ntgt < (int)sl.num_syms,
                       "t12: reg.names reloc to synthetic array clit");
            if (ntgt >= 0 && ntgt < (int)sl.num_syms) {
                SymRec ns = syms[ntgt];
                TypeRec nt = dr.out.tu_types(0)[ns.type_id];
                check_cond(ns.kind == SYM_VAR && ns.is_synth_name != 0u &&
                           nt.kind == TY_ARRAY && nt.array_len == 2u,
                           "t12: (const char * const []) clit completed len 2");
                uint32_t nb = (uint32_t)ns.val;
                int e0add = 0;
                int e0 = reloc_target_idx(nb, &e0add);
                bool s0_ok = false;
                if (e0 >= 0 && e0 < (int)sl.num_syms) {
                    SymRec ss = syms[e0];
                    if (ss.section == SEC_CONST && ss.val >= 0)
                        s0_ok = (memcmp(ro + (uint32_t)ss.val, "LEN0033", 8) == 0);
                }
                check_cond(s0_ok, "t12: array clit[0] -> rodata \"LEN0033\"");
                check_cond(count_relocs_at_off(dr.out, 0, nb + 8u) == 0u &&
                           read_le(d + nb + 8u, 8) == 0,
                           "t12: array clit[1] == NULL");
            }
        }
    }
    if (g_fail == fails_before) printf("  Test 12: PASS\n");
}

// Test 13: Kernel HASH_BITS(ARRAY_SIZE(member-array)) constant folding.
// Boot-breaker context: workqueue.c's find_worker_executing_work() walks
// DECLARE_HASHTABLE(busy_hash, 6) via hash_for_each_possible(); HASH_BITS
// must fold to 6. The original defect (func codegen sizeof((expr)[idx]))
// made ARRAY_SIZE fold to 0 and the kernel hashed buckets with an unmasked
// 64-bit index. This locks the decl-side global constants.
static void run_test13_member_array_fold() {
    printf("\n=== Test 13: Member-Array ARRAY_SIZE Constant Folding (Decl Pass) ===\n");
    int fails_before = g_fail;
    std::string wd = work_dir();
    std::string src = wd + "/t13_fold.c";

    std::string csrc = std::string(R"C(
struct hlist_nulls_head { void *next; };
struct pool { int pad; struct hlist_nulls_head busy_hash[64]; };
struct pool gpool;
struct pool *gpoolp = &gpool;

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
int g_ratio_dot   = ARRAY_SIZE(gpool.busy_hash);
int g_ratio_arrow = ARRAY_SIZE(gpoolp->busy_hash);
int g_cmp_arrow   = (ARRAY_SIZE(gpoolp->busy_hash) < 2) ? 1 : 0;
int g_clz_arrow   = 63 - __builtin_clzll(ARRAY_SIZE(gpoolp->busy_hash));
int g_bcp_den     = __builtin_constant_p(sizeof((gpoolp->busy_hash)[0]));
)C");
    check_cond(write_text(src, csrc), "t13: write source");
    DeclRun dr;
    bool ok = dr.run({src}, {}, {});
    check_cond(ok, "t13: decl pass ok: " + dr.err);
    if (!ok) return;
    const DeclTuSlice& sl = dr.out.slice(0);
    check_cond(sl.error_code == 0 && sl.overflow_flags == 0, "t13: 0 errors/overflows");
    const uint8_t* d = dr.out.tu_data(0);
    auto get_sym = [&](const char* n) { return find_sym_by_name(dr.out, dr.ts, 0, n); };
    auto ival = [&](const char* n) -> int {
        const SymRec* s = get_sym(n);
        if (!s) return -999;
        if (s->section == SEC_BSS) return 0;
        return (int)read_le(d + (uint32_t)s->val, 4);
    };
    check_cond(ival("g_ratio_dot") == 64, "t13: dot ARRAY_SIZE folds to 64");
    check_cond(ival("g_ratio_arrow") == 64, "t13: arrow ARRAY_SIZE folds to 64");
    check_cond(ival("g_cmp_arrow") == 0, "t13: arrow ratio < 2 folds to 0 (ilog2 chain picks clz branch)");
    check_cond(ival("g_clz_arrow") == 6, "t13: 63 - clzll(ARRAY_SIZE) folds to 6 (HASH_BITS)");
    check_cond(ival("g_bcp_den") == 1, "t13: __builtin_constant_p(sizeof((expr)[0])) folds to 1");
    if (g_fail == fails_before) printf("  Test 13: PASS\n");
}

// Test 14: typeof() of a parenthesized member chain with '&'-of-paren primary.
// Boot-breaker context: workqueue.c's list_for_each_entry_rcu() expands
// READ_ONCE() to *(const volatile typeof(x) *)&(x) with
// x = (head)->next, head = &(wq)->pwqs, i.e. typeof(((&(wq)->pwqs)->next)).
// The original defect: the func-codegen typeof evaluator's inner chain walk
// had no primary branch for '(' after a '&'/'*' prefix, so the whole chain
// mistyped as int and every load through the casted pointer emitted a
// 32-bit ldrsw, truncating list_head pointers (kernel init SIGSEGV in
// wq_adjust_max_active). This locks the decl-side fold of sizeof(typeof(...)).
static void run_test14_typeof_paren_chain() {
    printf("\n=== Test 14: typeof() Paren-Chain Type Resolution (Decl Pass) ===\n");
    int fails_before = g_fail;
    std::string wd = work_dir();
    std::string src = wd + "/t14_typeof.c";

    std::string csrc = std::string(R"C(
struct list_head { struct list_head *next, *prev; };
struct wq { int pad; struct list_head pwqs; };
struct wq *gwp;

int g_t1 = sizeof(typeof(((&gwp->pwqs)->next)));    /* 8: ptr(list_head) */
int g_t2 = sizeof(typeof((&gwp->pwqs)->next));      /* 8: control, no outer parens */
int g_t3 = sizeof(typeof((gwp->pwqs).next));        /* 8: dot after paren group */
int g_t4 = sizeof(typeof((&gwp->pwqs)));            /* 8: & of member */
int g_t5 = sizeof(typeof((gwp->pwqs)));             /* 16: struct list_head */
int g_t6 = sizeof(typeof(gwp->pwqs.next));          /* 8: flat control */

/* nested paren group (task_cpu / WRITE_ONCE(task_thread_info(p)->cpu) shape) */
struct ti { unsigned long flags; unsigned long pc; unsigned int cpu; };
struct task { struct ti thread_info; int other; };
struct task *gtp;
int g_t7 = sizeof(typeof((&(gtp)->thread_info)->cpu));   /* 4: u32 field through nested parens */
int g_t8 = sizeof(typeof((&(gtp)->thread_info)));         /* 8: ptr(ti) */
)C");
    check_cond(write_text(src, csrc), "t14: write source");
    DeclRun dr;
    bool ok = dr.run({src}, {}, {});
    check_cond(ok, "t14: decl pass ok: " + dr.err);
    if (!ok) return;
    const DeclTuSlice& sl = dr.out.slice(0);
    check_cond(sl.error_code == 0 && sl.overflow_flags == 0, "t14: 0 errors/overflows");
    const uint8_t* d = dr.out.tu_data(0);
    auto get_sym = [&](const char* n) { return find_sym_by_name(dr.out, dr.ts, 0, n); };
    auto ival = [&](const char* n) -> int {
        const SymRec* s = get_sym(n);
        if (!s) return -999;
        if (s->section == SEC_BSS) return 0;
        return (int)read_le(d + (uint32_t)s->val, 4);
    };
    check_cond(ival("g_t1") == 8, "t14: sizeof(typeof(((&p->m)->next))) folds to 8");
    check_cond(ival("g_t2") == 8, "t14: sizeof(typeof((&p->m)->next)) folds to 8");
    check_cond(ival("g_t3") == 8, "t14: sizeof(typeof((p->m).next)) folds to 8");
    check_cond(ival("g_t4") == 8, "t14: sizeof(typeof(&p->m)) folds to 8");
    check_cond(ival("g_t5") == 16, "t14: sizeof(typeof((p->m))) folds to 16");
    check_cond(ival("g_t6") == 8, "t14: sizeof(typeof(p->m.next)) folds to 8");
    check_cond(ival("g_t7") == 4, "t14: sizeof(typeof((&(p)->ti)->cpu)) folds to 4 (nested paren)");
    check_cond(ival("g_t8") == 8, "t14: sizeof(typeof((&(p)->ti))) folds to 8 (nested paren)");
    if (g_fail == fails_before) printf("  Test 14: PASS\n");
}

// Test 15: unsized global array of pointers to compound literals (decl pass).
// Boot-breaker context: cpufeature.c arm64_ftr_regs[] (unsized array) entries
// point at &(struct arm64_ftr_reg){...} compound literals. decl_emit_global_init
// reserved the array's storage only after walking the initializer, so nested
// .Lclit objects were allocated from the same data arena starting at the array
// base and later overwritten by the array element data.
static void run_test15_clit_unsized_array_layout() {
    printf("\n=== Test 15: Compound Literals in Unsized Global Array Layout (Decl Pass) ===\n");
    int fails_before = g_fail;
    std::string wd = work_dir();
    std::string src = wd + "/t15_clit_array.c";

    std::string csrc = std::string(R"C(
struct bits { unsigned char width; };
static const struct bits b0[] = { { 4 }, { 0 } };
struct reg { const char *name; unsigned long mask; const struct bits *bits; };
struct entry { unsigned int sys_id; struct reg *reg; };
#define INNER(s, i, t) { .sys_id = i, .reg = &(struct reg){ .name = s, .mask = i, .bits = t } }
#define REG(id, t) INNER(#id, id, t)
#define SYS_A 0x180100
#define SYS_B 0x180120
struct entry regs[] = { REG(SYS_A, b0), REG(SYS_B, b0) };
)C");
    check_cond(write_text(src, csrc), "t15: write source");
    DeclRun dr;
    bool ok = dr.run({src}, {}, {});
    check_cond(ok, "t15: decl pass ok: " + dr.err);
    if (!ok) return;
    const DeclTuSlice& sl = dr.out.slice(0);
    check_cond(sl.error_code == 0 && sl.overflow_flags == 0, "t15: 0 errors/overflows");
    const uint8_t* d = dr.out.tu_data(0);
    const SymRec* syms = dr.out.tu_syms(0);
    const DeclDataReloc* drels = dr.out.tu_drelocs(0);
    auto get_sym = [&](const char* n) { return find_sym_by_name(dr.out, dr.ts, 0, n); };
    auto reloc_at = [&](uint32_t off, int32_t* out_add = nullptr) -> int {
        for (uint32_t i = 0; i < sl.num_data_relocs; i++) {
            if (drels[i].data_off == off) {
                if (out_add) *out_add = drels[i].addend;
                return (int)drels[i].sym_idx;
            }
        }
        return -1;
    };
    const SymRec* sregs = get_sym("regs");
    check_cond(sregs != nullptr, "t15: regs symbol");
    if (sregs) {
        TypeRec rt = dr.out.tu_types(0)[sregs->type_id];
        check_cond(rt.kind == TY_ARRAY && rt.array_len == 2u && rt.size == 32u,
                   "t15: regs[] completed len 2 size 32");
        uint32_t rb = (uint32_t)sregs->val;
        check_cond((int)read_le(d + rb, 4) == 0x180100, "t15: regs[0].sys_id");
        check_cond((int)read_le(d + rb + 16u, 4) == 0x180120, "t15: regs[1].sys_id");
        int t0 = reloc_at(rb + 8u);
        int t1 = reloc_at(rb + 24u);
        check_cond(t0 >= 0 && t0 < (int)sl.num_syms && t1 >= 0 && t1 < (int)sl.num_syms &&
                   t0 != t1, "t15: regs[0..1].reg -> distinct clit symbols");
        if (t0 >= 0 && t0 < (int)sl.num_syms && t1 >= 0 && t1 < (int)sl.num_syms) {
            SymRec c0 = syms[t0], c1 = syms[t1];
            uint32_t v0 = (uint32_t)c0.val, v1 = (uint32_t)c1.val;
            check_cond(c0.is_synth_name != 0u && c1.is_synth_name != 0u,
                       "t15: clit symbols marked synthetic");
            check_cond(!(v0 < rb + 32u && v0 + 24u > rb) && !(v1 < rb + 32u && v1 + 24u > rb),
                       "t15: clit storage does not overlap regs[] array");
            check_cond(v1 >= v0 + 24u || v0 >= v1 + 24u,
                       "t15: two clit objects do not overlap each other");
            check_cond((unsigned long)read_le(d + v0 + 8u, 8) == 0x180100UL &&
                       (unsigned long)read_le(d + v1 + 8u, 8) == 0x180120UL,
                       "t15: clit .mask fields intact");
            int bt0 = reloc_at(v0 + 16u);
            check_cond(bt0 >= 0 && bt0 < (int)sl.num_syms &&
                       dr.out.sym_name(dr.ts, 0, syms[bt0]) == "b0",
                       "t15: clit .bits -> b0");
        }
    }
    if (g_fail == fails_before) printf("  Test 15: PASS\n");
}

int main(int argc, char** argv) {
    bool bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    std::string wd = work_dir();
    mkdir((std::string(METAL_SRC_DIR) + "/build").c_str(), 0755);
    mkdir(wd.c_str(), 0755);
    if (bench) {
        run_benchmark();
        printf("\n%s\n", g_fail == 0 ? "PHASE 3B BENCHMARK VERIFIED: 0 failures" : "PHASE 3B BENCHMARK FAILED");
        return g_fail == 0 ? 0 : 1;
    }
    printf("============================================================\n");
    printf("Apple Metal Phase 3B Tests: C99 Type System + Decl Pass (%s)\n", [[metal_device() name] UTF8String]);
    printf("============================================================\n");
    run_test1_abi_oracle();
    run_test2_const_decl_init();
    run_test3_real_files();
    run_test4_end_to_end();
    run_test6_extra_abi();
    run_test7_const_expr_h1();
    run_test8_symbols_redecl();
    run_test9_overwrite_native();
    run_test10_alignment_native();
    run_test11_misc_fixes();
    run_test12_linux_arm64_gaps();
    run_test13_member_array_fold();
    run_test14_typeof_paren_chain();
    run_test15_clit_unsized_array_layout();
    printf("\n============================================================\n");
    if (g_fail == 0) printf("ALL PHASE 3B TESTS PASSED (0 failures)\n");
    else printf("PHASE 3B TESTS FAILED: %d failures\n", g_fail);
    printf("============================================================\n");
    return g_fail == 0 ? 0 : 1;
}
