#include "common_metal.h"
#include "vfs_metal.h"
#include "gpu_compiler_metal.h"
#include "gpu_arm64_macho_metal.h"
#include "gpu_decl_pass_metal.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <dirent.h>

#ifndef METAL_SRC_DIR
#define METAL_SRC_DIR "."
#endif
#ifndef GPUCC_REPO_DIR
#define GPUCC_REPO_DIR ".."
#endif

static int g_fail = 0;
static int g_pass = 0;

static void check(bool cond, const std::string& msg) {
    if (cond) { g_pass++; }
    else { g_fail++; printf("FAIL: %s\n", msg.c_str()); }
}

struct CmdResult {
    int exit_code = -1;
    std::string output;
};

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

static bool write_text(const std::string& path, const std::string& content) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    size_t wr = fwrite(content.data(), 1, content.size(), f);
    fclose(f);
    return wr == content.size();
}

static std::string sh_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

// Returns true if readelf -s output has a symbol line ending in `name`
// that also contains `must`. `name` must be followed by a whitespace column end.
static bool readelf_sym_line_has(const std::string& out, const std::string& name,
                                 const std::string& must)
{
    size_t pos = 0;
    while (pos < out.size()) {
        size_t eol = out.find('\n', pos);
        std::string line = out.substr(pos, (eol == std::string::npos ? out.size() : eol) - pos);
        pos = (eol == std::string::npos) ? out.size() : eol + 1;
        if (line.size() > name.size() &&
            line.compare(line.size() - name.size(), name.size(), name) == 0 &&
            line[line.size() - name.size() - 1] == ' ' &&
            line.find(must) != std::string::npos) {
            return true;
        }
    }
    return false;
}

static std::string readelf_func_sym_value(const std::string& out, const std::string& name,
                                          bool* found)
{
    *found = false;
    size_t pos = 0;
    while (pos < out.size()) {
        size_t eol = out.find('\n', pos);
        std::string line = out.substr(pos, (eol == std::string::npos ? out.size() : eol) - pos);
        pos = (eol == std::string::npos) ? out.size() : eol + 1;
        if (line.find(" FUNC ") == std::string::npos) continue;
        if (line.find(" UND ") != std::string::npos) continue;
        if (line.size() <= name.size()) continue;
        if (line.compare(line.size() - name.size(), name.size(), name) != 0) continue;
        if (line[line.size() - name.size() - 1] != ' ') continue;
        size_t p0 = line.find_first_not_of(' ');
        if (p0 == std::string::npos) continue;
        size_t p1 = line.find_first_of(' ', p0);
        if (p1 == std::string::npos) continue;
        size_t v0 = line.find_first_not_of(' ', p1);
        if (v0 == std::string::npos) continue;
        size_t v1 = line.find_first_of(' ', v0);
        *found = true;
        return line.substr(v0, (v1 == std::string::npos) ? std::string::npos : (v1 - v0));
    }
    return std::string();
}

// Assemble a tiny ELF64 boot stub, link `objs` into a kernel and boot it under QEMU.
static CmdResult elf64_build_and_run_qemu(const std::string& dir, const std::string& tag,
                                          const std::vector<std::string>& objs,
                                          bool* out_link_ok)
{
    CmdResult r;
    if (out_link_ok) *out_link_ok = false;
    std::string boot_s = dir + "/" + tag + "_boot.S";
    std::string boot_o = dir + "/" + tag + "_boot.o";
    std::string ld_s = dir + "/" + tag + "_link.ld";
    std::string elf = dir + "/" + tag + ".elf";
    if (!write_text(boot_s,
        ".section .text.boot, \"ax\"\n.globl _start\n_start:\n"
        "  adrp x0, _stack_top\n  add x0, x0, :lo12:_stack_top\n  mov sp, x0\n"
        "  bl kernel_main\n1: wfi\n  b 1b\n")) {
        r.output = "write boot.S failed";
        return r;
    }
    if (!write_text(ld_s,
        "ENTRY(_start)\nSECTIONS {\n  . = 0x40080000;\n"
        "  .text : { *(.text.boot) *(.text*) }\n"
        "  .rodata : ALIGN(16) { *(.rodata*) }\n"
        "  .data : ALIGN(16) { *(.data*) }\n"
        "  .bss : ALIGN(16) { *(.bss*) *(COMMON) }\n"
        "  . = ALIGN(16); . += 65536; _stack_top = .;\n}\n")) {
        r.output = "write linker.ld failed";
        return r;
    }
    CmdResult asr = run_cmd("/opt/homebrew/bin/aarch64-elf-as " + sh_quote(boot_s) +
                            " -o " + sh_quote(boot_o) + " 2>&1");
    if (asr.exit_code != 0) { r.output = "as: " + asr.output; return r; }
    std::string lcmd = "/opt/homebrew/bin/aarch64-elf-ld -T " + sh_quote(ld_s) +
                       " " + sh_quote(boot_o);
    for (const auto& o : objs) lcmd += " " + sh_quote(o);
    lcmd += " -o " + sh_quote(elf) + " 2>&1";
    CmdResult ldr = run_cmd(lcmd);
    if (ldr.exit_code != 0) { r.exit_code = ldr.exit_code; r.output = "ld: " + ldr.output; return r; }
    if (out_link_ok) *out_link_ok = true;
    return run_cmd("/opt/homebrew/bin/qemu-system-aarch64 -M virt -cpu cortex-a72 -m 128M -nographic -kernel " +
                   sh_quote(elf) + " 2>&1");
}

static std::string make_work_dir() {
    const char* tmp = getenv("TMPDIR");
    std::string base = tmp && *tmp ? tmp : "/tmp";
    std::string tmpl = base + "/gpucc_p3c_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* d = mkdtemp(buf.data());
    if (!d) return "/tmp/gpucc_p3c_fallback";
    return std::string(d);
}

static std::vector<std::string> default_inc_dirs() {
    return { std::string(METAL_SRC_DIR) + "/include_darwin",
             std::string(GPUCC_REPO_DIR) + "/include" };
}

// Compiles C source with gpucc_compile_metal, links with clang, runs natively.
static CmdResult compile_link_run(const std::string& cpath, const std::string& out_exe,
                                  bool* out_compile_ok, GpuccProfile* out_prof = nullptr,
                                  std::string* out_err = nullptr)
{
    GpuccCompileOptions opts;
    opts.input_files = { cpath };
    opts.include_dirs = default_inc_dirs();
    opts.compile_only = true;
    MetalMachoOutput mo;
    GpuccProfile prof;
    std::string err;
    bool ok = gpucc_compile_metal(opts, mo, &prof, &err);
    if (out_compile_ok) *out_compile_ok = ok;
    if (out_prof) *out_prof = prof;
    if (out_err) *out_err = err;
    CmdResult r;
    if (!ok) { r.exit_code = -1; r.output = err; return r; }
    std::string obj = out_exe + ".o";
    if (!write_macho_file(mo, 0, obj)) { r.exit_code = -2; r.output = "write_macho_file failed"; return r; }
    CmdResult link = run_cmd("/usr/bin/clang -arch arm64 " + sh_quote(obj) + " -o " + sh_quote(out_exe) + " 2>&1");
    if (link.exit_code != 0) { r.exit_code = link.exit_code; r.output = "link: " + link.output; return r; }
    r = run_cmd(sh_quote(out_exe) + " 2>&1");
    return r;
}

// ============================================================
// Test 1: hello.c via gpucc-metal CLI
// ============================================================
static void run_test1_cli() {
    printf("\n=== Test 1: hello.c via gpucc-metal CLI ===\n");
    int fails_before = g_fail;
    std::string wd = make_work_dir();
    std::string src = wd + "/hello.c";
    std::string csrc =
        "#include <stdio.h>\n"
        "int main(void) {\n"
        "    int a = 6, b = 7;\n"
        "    printf(\"hello from gpucc-metal: %d + %d = %d\\n\", a, b, a * b + a);\n"
        "    return 0;\n"
        "}\n";
    check(write_text(src, csrc), "t1: write hello.c");
    std::string exe = wd + "/hello";
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";
    CmdResult comp = run_cmd(sh_quote(cli) + " -o " + sh_quote(exe) + " " + sh_quote(src) + " 2>&1");
    check(comp.exit_code == 0, "t1: gpucc-metal CLI exit 0: " + comp.output);
    if (comp.exit_code == 0) {
        CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
        check(run.exit_code == 0, "t1: native exit 0");
        std::string expect = "hello from gpucc-metal: 6 + 7 = 48\n";
        check(run.output == expect, "t1: exact stdout (got '" + run.output + "')");
    }
    if (g_fail == fails_before) printf("  Test 1: PASS\n");
}

// ============================================================
// Test 2: tests/c99_torture.c unmodified end-to-end
// ============================================================
static void run_test2_torture() {
    printf("\n=== Test 2: tests/c99_torture.c (unmodified) native M4 run ===\n");
    int fails_before = g_fail;
    std::string wd = make_work_dir();
    std::string src = std::string(GPUCC_REPO_DIR) + "/tests/c99_torture.c";
    std::string exe = wd + "/c99_torture";
    bool ok = false;
    GpuccProfile prof;
    std::string err;
    CmdResult run = compile_link_run(src, exe, &ok, &prof, &err);
    check(ok, "t2: gpucc_compile_metal ok: " + err);
    if (ok) {
        check(run.exit_code == 0, "t2: torture native exit 0: " + run.output);
        check(run.output.find("C99 TORTURE SUITE:") != std::string::npos, "t2: summary present");
        check(run.output.find("0 FAILED") != std::string::npos, "t2: 0 FAILED present");
        check(prof.num_tus == 1 && prof.num_funcs == 17, "t2: 17 function jobs");
        check(prof.total_ir_ops > 1000 && prof.total_code_words > 1000, "t2: codegen counts");
        check(prof.total_obj_bytes > 0, "t2: object bytes");
    }
    if (g_fail == fails_before) printf("  Test 2: PASS\n");
}

// ============================================================
// Test 3: Multi-TU native C project (3 TUs in one GPU batch)
// ============================================================
static void run_test3_multitu() {
    printf("\n=== Test 3: Multi-TU native project (3 TUs, one GPU batch) ===\n");
    int fails_before = g_fail;
    std::string wd = make_work_dir();
    std::string f_a = wd + "/tu_a.c";
    std::string f_b = wd + "/tu_b.c";
    std::string f_c = wd + "/tu_c.c";

    std::string src_a =
        "#include <stdio.h>\n"
        "struct Vec2 { int x; int y; };\n"
        "int shared_global = 7;\n"
        "extern int tu_b_apply(int v);\n"
        "extern struct Vec2 tu_c_make_vec(int x, int y);\n"
        "typedef int (*op_fn)(int, int);\n"
        "extern op_fn g_op_ptr;\n"
        "static int helper(int x) { return x + 1; }\n"
        "int tu_a_entry(void) {\n"
        "    struct Vec2 v = tu_c_make_vec(3, 4);\n"
        "    int fp = g_op_ptr(5, 6);\n"
        "    return helper(shared_global) + tu_b_apply(10) + v.x * v.y + fp;\n"
        "}\n";
    std::string src_b =
        "#include <stdio.h>\n"
        "extern int shared_global;\n"
        "static int helper(int x) { return x * 2; }\n"
        "static int mul_op(int a, int b) { return a * b; }\n"
        "int (*g_op_ptr)(int, int) = mul_op;\n"
        "int tu_b_apply(int v) {\n"
        "    static int calls = 100;\n"
        "    calls += 1;\n"
        "    return helper(v) + shared_global + calls;\n"
        "}\n";
    std::string src_c =
        "#include <stdio.h>\n"
        "struct Vec2 { int x; int y; };\n"
        "extern int shared_global;\n"
        "extern int tu_a_entry(void);\n"
        "static struct Vec2 helper_vec(int x, int y) { struct Vec2 v = { .y = y, .x = x }; return v; }\n"
        "struct Vec2 tu_c_make_vec(int x, int y) { return helper_vec(x, y); }\n"
        "int main(void) {\n"
        "    int r = tu_a_entry();\n"
        "    printf(\"MULTITU %d\\n\", r);\n"
        "    return r == 178 ? 0 : 1;\n"
        "}\n";
    check(write_text(f_a, src_a) && write_text(f_b, src_b) && write_text(f_c, src_c),
          "t3: write 3 TU sources");

    GpuccCompileOptions opts;
    opts.input_files = { f_a, f_b, f_c };
    opts.include_dirs = default_inc_dirs();
    opts.compile_only = true;
    MetalMachoOutput mo;
    GpuccProfile prof;
    std::string err;
    bool ok = gpucc_compile_metal(opts, mo, &prof, &err);
    check(ok, "t3: one-batch compile ok: " + err);
    check(prof.num_tus == 3 && mo.num_tus == 3, "t3: 3 TUs emitted");
    if (!ok) return;

    std::string o_a = wd + "/tu_a.o";
    std::string o_b = wd + "/tu_b.o";
    std::string o_c = wd + "/tu_c.o";
    check(write_macho_file(mo, 0, o_a), "t3: write tu_a.o");
    check(write_macho_file(mo, 1, o_b), "t3: write tu_b.o");
    check(write_macho_file(mo, 2, o_c), "t3: write tu_c.o");
    std::string exe = wd + "/multitu";
    CmdResult link = run_cmd("/usr/bin/clang -arch arm64 " + sh_quote(o_a) + " " +
                             sh_quote(o_b) + " " + sh_quote(o_c) + " -o " +
                             sh_quote(exe) + " 2>&1");
    check(link.exit_code == 0, "t3: clang link: " + link.output);
    if (link.exit_code == 0) {
        CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
        check(run.exit_code == 0, "t3: native exit 0: " + run.output);
        check(run.output == "MULTITU 178\n", "t3: exact output (got '" + run.output + "')");
    }
    if (g_fail == fails_before) printf("  Test 3: PASS (tu A/B/C linked natively)\n");
}

// ============================================================
// Test 4: C99 edge-case execution suite + negative errors
// ============================================================
static const char* kEdgeSrc = R"C(
#include <stdio.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

struct F1 { float a; };
struct F2 { float a, b; };
struct F3 { float a, b, c; };
struct F4 { float a, b, c, d; };
struct D1 { double a; };
struct D2 { double a, b; };
struct D3 { double a, b, c; };
struct D4 { double a, b, c, d; };
struct Big { long a, b, c, d; };
struct Anon { int x; struct { int y; int z; }; union { int u; float f; }; };
struct BF { unsigned int a : 3; int b : 5; int c; };
struct Nest { int x; struct { int y; int z; } in; };

static struct F1 add_f1(struct F1 p, struct F1 q) { struct F1 r = {p.a + q.a}; return r; }
static struct F2 add_f2(struct F2 p, struct F2 q) { struct F2 r = {p.a + q.a, p.b + q.b}; return r; }
static struct F3 add_f3(struct F3 p, struct F3 q) { struct F3 r = {p.a + q.a, p.b + q.b, p.c + q.c}; return r; }
static struct F4 add_f4(struct F4 p, struct F4 q) { struct F4 r = {p.a + q.a, p.b + q.b, p.c + q.c, p.d + q.d}; return r; }
static struct D1 add_d1(struct D1 p, struct D1 q) { struct D1 r = {p.a + q.a}; return r; }
static struct D2 add_d2(struct D2 p, struct D2 q) { struct D2 r = {p.a + q.a, p.b + q.b}; return r; }
static struct D3 add_d3(struct D3 p, struct D3 q) { struct D3 r = {p.a + q.a, p.b + q.b, p.c + q.c}; return r; }
static struct D4 add_d4(struct D4 p, struct D4 q) { struct D4 r = {p.a + q.a, p.b + q.b, p.c + q.c, p.d + q.d}; return r; }
static struct Big mk_big(long b) { struct Big r = {b, b + 1, b + 2, b + 3}; return r; }
static void mutate_big(struct Big b) { b.a = 999; b.b = 888; b.c = 777; b.d = 666; }
static long sum_big(struct Big b) { mutate_big(b); return b.a + b.b + b.c + b.d; }
static int g(int a, int b) { return a * 10 + b; }
static int h(int a, int b) { return a * 100 + b; }
static int nest(int a, int b, int c, int d) { return g(a, b) + h(c, d); }
static int sum_va2(int n, ...) {
    va_list ap; va_start(ap, n);
    va_list cp; va_copy(cp, ap);
    int s = 0;
    for (int i = 0; i < n; i++) s += va_arg(cp, int);
    va_end(cp); va_end(ap);
    return s;
}
static int loops(void) {
    int i = 0, s = 0;
    do {
        i++;
        if (i == 2) continue;
        if (i == 6) break;
        s += i;
    } while (i < 10);
    return s;
}
static int sw(int x) {
    int r = 0;
    switch (x) {
        case 1: r += 10;
        case 2: r += 20; break;
        case 3: r = 99; break;
        default: r = -1;
    }
    return r;
}
static int back_goto(int n) {
    int s = 0, i = 0;
again:
    if (i >= n) return s;
    s += i;
    i++;
    goto again;
}
int main(void) {
    int fails = 0;
    struct F1 f1 = add_f1((struct F1){1.25f}, (struct F1){2.5f});
    struct F2 f2 = add_f2((struct F2){1,2}, (struct F2){3,4});
    struct F3 f3 = add_f3((struct F3){1,2,3}, (struct F3){4,5,6});
    struct F4 f4 = add_f4((struct F4){1,2,3,4}, (struct F4){5,6,7,8});
    if (!(f1.a == 3.75f && f2.a == 4 && f2.b == 6 &&
          f3.a == 5 && f3.b == 7 && f3.c == 9 &&
          f4.a == 6 && f4.b == 8 && f4.c == 10 && f4.d == 12)) fails++;
    struct D1 d1 = add_d1((struct D1){1.5}, (struct D1){2.25});
    struct D2 d2 = add_d2((struct D2){1,2}, (struct D2){3,4});
    struct D3 d3 = add_d3((struct D3){1,2,3}, (struct D3){4,5,6});
    struct D4 d4 = add_d4((struct D4){1,2,3,4}, (struct D4){5,6,7,8});
    if (!(d1.a == 3.75 && d2.a == 4 && d2.b == 6 &&
          d3.a == 5 && d3.b == 7 && d3.c == 9 &&
          d4.a == 6 && d4.b == 8 && d4.c == 10 && d4.d == 12)) fails++;
    struct Big b = mk_big(10);
    long sb = sum_big(b);
    if (sb != 46 || b.a != 10 || b.b != 11 || b.c != 12 || b.d != 13) fails++;
    if (nest(1, 2, 3, 4) != 12 + 304) fails++;
    if (sum_va2(5, 10, 20, 30, 40, 50) != 150) fails++;
    if (__builtin_bswap16(0x1234u) != 0x3412u) fails++;
    if (__builtin_bswap32(0x12345678u) != 0x78563412u) fails++;
    if (__builtin_bswap64(0x123456789ABCDEF0ULL) != 0xF0DEBC9A78563412ULL) fails++;
    if (__builtin_clz(1u) != 31 || __builtin_clz(0x80000000u) != 0) fails++;
    if (__builtin_clzll(1ULL) != 63) fails++;
    if (__builtin_ctz(8u) != 3 || __builtin_ctzll(1ULL << 40) != 40) fails++;
    if (__builtin_popcount(0xF0F0F0F0u) != 16) fails++;
    if (__builtin_popcountll(0xFFFFFFFFFFFFFFFFULL) != 64) fails++;
    uint32_t u = 0xFFFFFFFEu; u += 5u;
    if (u != 3u) fails++;
    uint8_t ub = 250; ub += 10;
    if (ub != 4) fails++;
    int8_t sb8 = 120; sb8 += 10;
    if (sb8 != -126) fails++;
    signed char sc = -5; unsigned char uc2 = 250;
    if ((sc + uc2) != 245) fails++;
    if ((unsigned)((sc + uc2) & 0xFF) != 245u) fails++;
    if (loops() != 13) fails++;
    if (sw(1) != 30 || sw(2) != 20 || sw(3) != 99 || sw(9) != -1) fails++;
    if (back_goto(5) != 10) fails++;
    struct Anon an = { .x = 1, .y = 2, .z = 3, .u = 0x3F800000 };
    an.z = 9;
    an.y += 4;
    if (an.x != 1 || an.y != 6 || an.z != 9 || an.f != 1.0f) fails++;
    int (*fp)(int, int) = h;
    if (fp(2, 3) != 203) fails++;
    int scnt = 0;
    int r = (0 && (++scnt));
    int r2 = (1 || (++scnt));
    if (r != 0 || r2 != 1 || scnt != 0) fails++;
    int t = (1 ? 42 : (++scnt));
    if (t != 42 || scnt != 0) fails++;
    struct BF bf = {0};
    bf.a = 7; bf.a++;
    if (bf.a != 0) fails++;
    bf.b = -1; bf.b--;
    if (bf.b != -2) fails++;
    bf.b += 4;
    if (bf.b != 2) fails++;
    bf.c = 5; bf.c <<= 3;
    if (bf.c != 40) fails++;
    struct Nest nn = { .x = 1, .in.y = 2, .in.z = 3 };
    nn.in.z = 9;
    if (nn.x != 1 || nn.in.y != 2 || nn.in.z != 9) fails++;
    struct Nest nn2 = nn;
    nn2.in.y = 7;
    if (nn.in.y != 2 || nn2.in.y != 7) fails++;
    int shadow = 1;
    { int shadow = 2; if (shadow != 2) fails++; }
    if (shadow != 1) fails++;
    int fs = 0;
    for (int i = 0; i < 5; i++) { if (i == 2) continue; fs += i; }
    if (fs != 8) fails++;
    const char *cc = "ab" "cd";
    if (cc[0] != 'a' || cc[3] != 'd' || cc[4] != 0) fails++;
    printf("EDGE fails=%d\n", fails);
    return fails ? 1 : 0;
}
)C";

static void run_test4_edges() {
    printf("\n=== Test 4: C99 Edge-Case Execution Suite + negative error handling ===\n");
    int fails_before = g_fail;
    std::string wd = make_work_dir();
    std::string src = wd + "/edge.c";
    std::string exe = wd + "/edge";
    check(write_text(src, kEdgeSrc), "t4: write edge.c");
    bool ok = false;
    std::string err;
    CmdResult run = compile_link_run(src, exe, &ok, nullptr, &err);
    check(ok, "t4: compile ok: " + err);
    if (ok) {
        check(run.exit_code == 0, "t4: native exit 0: " + run.output);
        check(run.output == "EDGE fails=0\n", "t4: output (got '" + run.output + "')");
    }

    // Negative test: syntax error inside a function must fail cleanly.
    std::string bad = wd + "/bad.c";
    std::string badsrc =
        "int main(void) {\n"
        "    int a = 1;\n"
        "    a = ;\n"
        "    return a;\n"
        "}\n";
    check(write_text(bad, badsrc), "t4: write bad.c");
    GpuccCompileOptions bopts;
    bopts.input_files = { bad };
    bopts.include_dirs = default_inc_dirs();
    bopts.compile_only = true;
    MetalMachoOutput bmo;
    GpuccProfile bprof;
    std::string berr;
    bool bok = gpucc_compile_metal(bopts, bmo, &bprof, &berr);
    check(!bok, "t4: syntax error returns false");
    check(!berr.empty(), "t4: syntax error sets error message");
    if (g_fail == fails_before) printf("  Test 4: PASS (HFA 1..4, >16B isolation, nested calls, va_copy, builtins, control flow, clean error)\n");
}

// ============================================================
// Test 6: Cross-compiler ABI interop (gpucc-metal -c <-> clang -arch arm64 -c)
// ============================================================
static const char* kInteropHeader = R"C(
#ifndef INTEROP_H
#define INTEROP_H
struct Hfa4f { float a, b, c, d; };
struct S3 { char a, b, c; };
struct S12 { int a, b, c; };
struct S24 { long a, b, c; };

int g_narrow(int a0,int a1,int a2,int a3,int a4,int a5,int a6,int a7,
             char c, short s, char d, int e);
int c_narrow(int a0,int a1,int a2,int a3,int a4,int a5,int a6,int a7,
             char c, short s, char d, int e);
float g_hfa(float f0,float f1,float f2,float f3,float f4,float f5,
            struct Hfa4f h, float tail);
float c_hfa(float f0,float f1,float f2,float f3,float f4,float f5,
            struct Hfa4f h, float tail);
long g_s3(struct S3 p, int k);
long c_s3(struct S3 p, int k);
long g_s12(struct S12 q, int k);
long c_s12(struct S12 q, int k);
long g_s24(struct S24 r, int k);
long c_s24(struct S24 r, int k);
long g_stack_aggs(int a0,int a1,int a2,int a3,int a4,int a5,int a6,int a7,
                  struct S3 p, struct S12 q, struct S24 r);
long c_stack_aggs(int a0,int a1,int a2,int a3,int a4,int a5,int a6,int a7,
                  struct S3 p, struct S12 q, struct S24 r);
long g_gpr_exhaust(int a0,int a1,int a2,int a3,int a4,int a5,int a6,
                   struct S12 q, int tail);
long c_gpr_exhaust(int a0,int a1,int a2,int a3,int a4,int a5,int a6,
                   struct S12 q, int tail);
int g_va9(int a0,int a1,int a2,int a3,int a4,int a5,int a6,int a7,int a8, ...);
int c_va9(int a0,int a1,int a2,int a3,int a4,int a5,int a6,int a7,int a8, ...);
int clang_checks(void);
#endif
)C";

static const char* kInteropGpucc = R"C(
#include <stdio.h>
#include <stdarg.h>
#include "interop.h"

int g_narrow(int a0,int a1,int a2,int a3,int a4,int a5,int a6,int a7,
             char c, short s, char d, int e) {
    return a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8
           + c*9 + s*10 + d*11 + e*12;
}
float g_hfa(float f0,float f1,float f2,float f3,float f4,float f5,
            struct Hfa4f h, float tail) {
    return f0*1 + f1*2 + f2*3 + f3*4 + f4*5 + f5*6
           + h.a*7 + h.b*8 + h.c*9 + h.d*10 + tail*11;
}
long g_s3(struct S3 p, int k) { return p.a*100 + p.b*10 + p.c + k; }
long g_s12(struct S12 q, int k) { return q.a*100 + q.b*10 + q.c + k; }
long g_s24(struct S24 r, int k) { return r.a + r.b*2 + r.c*3 + k; }
long g_stack_aggs(int a0,int a1,int a2,int a3,int a4,int a5,int a6,int a7,
                  struct S3 p, struct S12 q, struct S24 r) {
    return a0+a1+a2+a3+a4+a5+a6+a7 + p.a*100+p.b*10+p.c
           + q.a*1000+q.b*100+q.c*10 + r.a+r.b*2+r.c*3;
}
long g_gpr_exhaust(int a0,int a1,int a2,int a3,int a4,int a5,int a6,
                   struct S12 q, int tail) {
    return a0+a1+a2+a3+a4+a5+a6 + q.a*100+q.b*10+q.c + tail*7;
}
int g_va9(int a0,int a1,int a2,int a3,int a4,int a5,int a6,int a7,int a8, ...) {
    va_list ap; va_start(ap, a8);
    int s = a0+a1+a2+a3+a4+a5+a6+a7+a8;
    s += va_arg(ap, int);
    s += va_arg(ap, int);
    s += va_arg(ap, int);
    va_end(ap);
    return s;
}

int main(void) {
    int bad = 0;
    struct Hfa4f h = { 7, 8, 9, 10 };
    struct S3 s3 = { 1, 2, 3 };
    struct S12 s12 = { 4, 5, 6 };
    struct S24 s24 = { 7, 8, 9 };
    int exp_narrow = 1*1+2*2+3*3+4*4+5*5+6*6+7*7+8*8
                     + (-3)*9 + (-300)*10 + 120*11 + 99*12;
    float exp_hfa = 1*1+2*2+3*3+4*4+5*5+6*6
                    + 7*7+8*8+9*9+10*10 + 11*11;
    long exp_stack = (1+2+3+4+5+6+7+8) + (100+20+3)
                     + (4000+500+60) + (7+16+27);
    long exp_exh = (1+2+3+4+5+6+7) + (400+50+6) + 99*7;

    bad += !(c_narrow(1,2,3,4,5,6,7,8,-3,-300,120,99) == exp_narrow);
    bad += !(g_narrow(1,2,3,4,5,6,7,8,-3,-300,120,99) == exp_narrow);
    bad += !(c_hfa(1,2,3,4,5,6,h,11) == exp_hfa);
    bad += !(g_hfa(1,2,3,4,5,6,h,11) == exp_hfa);
    bad += !(c_s3(s3,5) == 123+5);
    bad += !(g_s3(s3,5) == 123+5);
    bad += !(c_s12(s12,5) == 456+5);
    bad += !(g_s12(s12,5) == 456+5);
    bad += !(c_s24(s24,5) == 50+5);
    bad += !(g_s24(s24,5) == 50+5);
    bad += !(c_stack_aggs(1,2,3,4,5,6,7,8,s3,s12,s24) == exp_stack);
    bad += !(g_stack_aggs(1,2,3,4,5,6,7,8,s3,s12,s24) == exp_stack);
    bad += !(c_gpr_exhaust(1,2,3,4,5,6,7,s12,99) == exp_exh);
    bad += !(g_gpr_exhaust(1,2,3,4,5,6,7,s12,99) == exp_exh);
    bad += !(c_va9(1,2,3,4,5,6,7,8,9,100,200,300) == 45+600);
    bad += !(g_va9(1,2,3,4,5,6,7,8,9,100,200,300) == 45+600);
    bad += clang_checks();
    printf("INTEROP bad=%d\n", bad);
    return bad ? 1 : 0;
}
)C";

static const char* kInteropClang = R"C(
#include <stdarg.h>
#include "interop.h"

int c_narrow(int a0,int a1,int a2,int a3,int a4,int a5,int a6,int a7,
             char c, short s, char d, int e) {
    return a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8
           + c*9 + s*10 + d*11 + e*12;
}
float c_hfa(float f0,float f1,float f2,float f3,float f4,float f5,
            struct Hfa4f h, float tail) {
    return f0*1 + f1*2 + f2*3 + f3*4 + f4*5 + f5*6
           + h.a*7 + h.b*8 + h.c*9 + h.d*10 + tail*11;
}
long c_s3(struct S3 p, int k) { return p.a*100 + p.b*10 + p.c + k; }
long c_s12(struct S12 q, int k) { return q.a*100 + q.b*10 + q.c + k; }
long c_s24(struct S24 r, int k) { return r.a + r.b*2 + r.c*3 + k; }
long c_stack_aggs(int a0,int a1,int a2,int a3,int a4,int a5,int a6,int a7,
                  struct S3 p, struct S12 q, struct S24 r) {
    return a0+a1+a2+a3+a4+a5+a6+a7 + p.a*100+p.b*10+p.c
           + q.a*1000+q.b*100+q.c*10 + r.a+r.b*2+r.c*3;
}
long c_gpr_exhaust(int a0,int a1,int a2,int a3,int a4,int a5,int a6,
                   struct S12 q, int tail) {
    return a0+a1+a2+a3+a4+a5+a6 + q.a*100+q.b*10+q.c + tail*7;
}
int c_va9(int a0,int a1,int a2,int a3,int a4,int a5,int a6,int a7,int a8, ...) {
    va_list ap; va_start(ap, a8);
    int s = a0+a1+a2+a3+a4+a5+a6+a7+a8;
    s += va_arg(ap, int);
    s += va_arg(ap, int);
    s += va_arg(ap, int);
    va_end(ap);
    return s;
}

int clang_checks(void) {
    int bad = 0;
    struct Hfa4f h = { 7, 8, 9, 10 };
    struct S3 s3 = { 1, 2, 3 };
    struct S12 s12 = { 4, 5, 6 };
    struct S24 s24 = { 7, 8, 9 };
    int exp_narrow = 1*1+2*2+3*3+4*4+5*5+6*6+7*7+8*8
                     + (-3)*9 + (-300)*10 + 120*11 + 99*12;
    float exp_hfa = 1*1+2*2+3*3+4*4+5*5+6*6
                    + 7*7+8*8+9*9+10*10 + 11*11;
    long exp_stack = (1+2+3+4+5+6+7+8) + (100+20+3)
                     + (4000+500+60) + (7+16+27);
    long exp_exh = (1+2+3+4+5+6+7) + (400+50+6) + 99*7;
    bad += !(g_narrow(1,2,3,4,5,6,7,8,-3,-300,120,99) == exp_narrow);
    bad += !(g_hfa(1,2,3,4,5,6,h,11) == exp_hfa);
    bad += !(g_s3(s3,5) == 123+5);
    bad += !(g_s12(s12,5) == 456+5);
    bad += !(g_s24(s24,5) == 50+5);
    bad += !(g_stack_aggs(1,2,3,4,5,6,7,8,s3,s12,s24) == exp_stack);
    bad += !(g_gpr_exhaust(1,2,3,4,5,6,7,s12,99) == exp_exh);
    bad += !(g_va9(1,2,3,4,5,6,7,8,9,100,200,300) == 45+600);
    return bad;
}
)C";

static void run_test6_interop_abi() {
    printf("\n=== Test 6: Cross-compiler ABI interop (gpucc-metal -c <-> clang -arch arm64 -c) ===\n");
    int fails_before = g_fail;
    std::string wd = make_work_dir();
    std::string hdr = wd + "/interop.h";
    std::string f_g = wd + "/tu_gpucc.c";
    std::string f_c = wd + "/tu_clang.c";
    std::string o_g = wd + "/tu_gpucc.o";
    std::string o_c = wd + "/tu_clang.o";
    std::string exe = wd + "/interop";
    check(write_text(hdr, kInteropHeader) &&
          write_text(f_g, kInteropGpucc) &&
          write_text(f_c, kInteropClang), "t6: write interop sources");
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";
    CmdResult cgcc = run_cmd(sh_quote(cli) + " -c -I " + sh_quote(wd) +
                             " -o " + sh_quote(o_g) + " " + sh_quote(f_g) + " 2>&1");
    check(cgcc.exit_code == 0, "t6: gpucc-metal -c ok: " + cgcc.output);
    CmdResult ccl = run_cmd("/usr/bin/clang -arch arm64 -c -I " + sh_quote(wd) +
                            " " + sh_quote(f_c) + " -o " + sh_quote(o_c) + " 2>&1");
    check(ccl.exit_code == 0, "t6: clang -c ok: " + ccl.output);
    if (cgcc.exit_code == 0 && ccl.exit_code == 0) {
        CmdResult link = run_cmd("/usr/bin/clang -arch arm64 " + sh_quote(o_g) +
                                 " " + sh_quote(o_c) + " -o " + sh_quote(exe) + " 2>&1");
        check(link.exit_code == 0, "t6: cross-link ok: " + link.output);
        if (link.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t6: native exit 0: " + run.output);
            check(run.output == "INTEROP bad=0\n",
                  "t6: exact output (got '" + run.output + "')");
        }
    }
    if (g_fail == fails_before)
        printf("  Test 6: PASS (narrow stack args, HFA overflow, S3/S12/S24, va9, both directions)\n");
}

// ============================================================
// Test 7: __builtin_memcpy with <string.h> single _memcpy symbol
// ============================================================
static void run_test7_builtin_memcpy() {
    printf("\n=== Test 7: __builtin_memcpy + <string.h> single U _memcpy ===\n");
    int fails_before = g_fail;
    std::string wd = make_work_dir();
    std::string src = wd + "/mc.c";
    std::string obj = wd + "/mc.o";
    std::string exe = wd + "/mc";
    const char* csrc = R"C(
#include <stdio.h>
#include <string.h>
int main(void) {
    char dst[16];
    const char *src = "hello_world";
    __builtin_memcpy(dst, src, 12);
    if (dst[0] != 'h' || dst[10] != 'd' || dst[11] != 0) return 2;
    printf("%s\n", dst);
    memcpy(dst, "abc", 4);
    if (dst[0] != 'a' || dst[3] != 0) return 3;
    printf("%s\n", dst);
    return 0;
}
)C";
    check(write_text(src, csrc), "t7: write mc.c");
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";
    CmdResult comp = run_cmd(sh_quote(cli) + " -c -o " + sh_quote(obj) + " " +
                             sh_quote(src) + " 2>&1");
    check(comp.exit_code == 0, "t7: gpucc-metal -c ok: " + comp.output);
    if (comp.exit_code == 0) {
        CmdResult nm = run_cmd("/usr/bin/nm -u " + sh_quote(obj) + " 2>&1");
        check(nm.exit_code == 0, "t7: nm ok: " + nm.output);
        int memcpy_syms = 0;
        size_t pos = 0;
        while (pos <= nm.output.size()) {
            size_t e = nm.output.find('\n', pos);
            std::string line = (e == std::string::npos) ? nm.output.substr(pos)
                                                        : nm.output.substr(pos, e - pos);
            size_t a = line.find_first_not_of(" \t\r");
            if (a != std::string::npos) {
                line = line.substr(a);
                while (!line.empty() &&
                       (line.back() == '\r' || line.back() == ' ' || line.back() == '\t'))
                    line.pop_back();
                if (line == "_memcpy" || line == "U _memcpy") memcpy_syms++;
            }
            if (e == std::string::npos) break;
            pos = e + 1;
        }
        check(memcpy_syms == 1,
              "t7: exactly one U _memcpy (got " + std::to_string(memcpy_syms) + ")");
        CmdResult link = run_cmd("/usr/bin/clang -arch arm64 " + sh_quote(obj) +
                                 " -o " + sh_quote(exe) + " 2>&1");
        check(link.exit_code == 0, "t7: link ok: " + link.output);
        if (link.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t7: native exit 0: " + run.output);
            check(run.output == "hello_world\nabc\n",
                  "t7: exact output (got '" + run.output + "')");
        }
    }
    if (g_fail == fails_before) printf("  Test 7: PASS (single _memcpy symbol + native exec)\n");
}

// ============================================================
// Test 8: Function-local static pointer/address initializers
// ============================================================
static void run_test8_static_ptr_init() {
    printf("\n=== Test 8: Function-local static pointer initializers ===\n");
    int fails_before = g_fail;
    std::string wd = make_work_dir();
    std::string src = wd + "/static_ptr.c";
    std::string exe = wd + "/static_ptr";
    const char* csrc = R"C(
#include <stdio.h>
int g_val = 42;
int g_arr[4] = { 11, 22, 33, 44 };
static int op_add(int a, int b) { return a + b; }
static int check_static(void) {
    static int *sp = &g_val;
    static int *sp2 = &g_arr[2];
    static int *sp3 = &g_arr[2] + 1;
    static const char *ss = "static_str";
    static int (*sfn)(int, int) = op_add;
    if (*sp != 42) return 1;
    if (*sp2 != 33) return 2;
    if (*sp3 != 44) return 3;
    if (ss[0] != 's' || ss[8] != 't' || ss[9] != 'r' || ss[10] != 0) return 4;
    if (sfn(20, 22) != 42) return 5;
    return 0;
}
int main(void) {
    int a = check_static();
    int b = check_static();
    if (a != 0 || b != 0) { printf("STATICPTR fail %d %d\n", a, b); return 1; }
    printf("STATICPTR ok\n");
    return 0;
}
)C";
    check(write_text(src, csrc), "t8: write static_ptr.c");
    bool ok = false;
    std::string err;
    CmdResult run = compile_link_run(src, exe, &ok, nullptr, &err);
    check(ok, "t8: compile ok: " + err);
    if (ok) {
        check(run.exit_code == 0, "t8: native exit 0: " + run.output);
        check(run.output == "STATICPTR ok\n", "t8: exact output (got '" + run.output + "')");
    }
    if (g_fail == fails_before) printf("  Test 8: PASS (&g_val, &g_arr[2], string literal, function pointer)\n");
}

// ============================================================
// Test 9: MTLBinaryArchive disk pipeline cache
// ============================================================
static int count_metallib_files(const std::string& dir) {
    DIR* d = opendir(dir.c_str());
    if (!d) return 0;
    int count = 0;
    struct dirent* e;
    while ((e = readdir(d)) != nullptr) {
        std::string name = e->d_name;
        if (name.size() > 13 &&
            name.compare(name.size() - 13, 13, ".metallib.bin") == 0) count++;
    }
    closedir(d);
    return count;
}

static bool parse_cache_stats(const std::string& out,
                              unsigned long long* hits,
                              unsigned long long* misses) {
    const char* p = strstr(out.c_str(), "pipeline cache:");
    if (!p) return false;
    unsigned long long h = 0, m = 0;
    if (sscanf(p, "pipeline cache: %llu hits, %llu misses", &h, &m) != 2) return false;
    if (hits) *hits = h;
    if (misses) *misses = m;
    return true;
}

static void run_test9_binary_archive_cache() {
    printf("\n=== Test 9: MTLBinaryArchive disk pipeline cache ===\n");
    int fails_before = g_fail;
    std::string wd = make_work_dir();
    std::string cache_dir = wd + "/pipe_cache";
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";
    std::string src = std::string(GPUCC_REPO_DIR) + "/tests/c99_torture.c";
    std::string exe1 = wd + "/torture_miss";
    std::string exe2 = wd + "/torture_hit";

    // First child invocation: fresh cache dir -> misses + archive files created.
    CmdResult c1 = run_cmd("env GPUCC_METAL_CACHE_DIR=" + sh_quote(cache_dir) + " " +
                           sh_quote(cli) + " --profile " + sh_quote(src) +
                           " -o " + sh_quote(exe1) + " 2>&1");
    check(c1.exit_code == 0, "t9: first CLI run exit 0: " + c1.output);
    int nfiles = count_metallib_files(cache_dir);
    check(nfiles > 0, "t9: archive files created in cache dir (got " +
                      std::to_string(nfiles) + ")");
    unsigned long long h1 = 0, m1 = 0;
    bool p1 = parse_cache_stats(c1.output, &h1, &m1);
    check(p1 && m1 > 0, "t9: first CLI run has archive misses (hits=" +
                        std::to_string(h1) + " misses=" + std::to_string(m1) + ")");
    if (c1.exit_code == 0) {
        CmdResult r1 = run_cmd(sh_quote(exe1) + " 2>&1");
        check(r1.exit_code == 0, "t9: first binary exit 0: " + r1.output);
        check(r1.output.find("39 PASSED, 0 FAILED") != std::string::npos,
              "t9: first binary 39 PASSED, 0 FAILED");
    }

    // Second child invocation: same cache dir -> all hits, no misses.
    CmdResult c2 = run_cmd("env GPUCC_METAL_CACHE_DIR=" + sh_quote(cache_dir) + " " +
                           sh_quote(cli) + " --profile " + sh_quote(src) +
                           " -o " + sh_quote(exe2) + " 2>&1");
    check(c2.exit_code == 0, "t9: second CLI run exit 0: " + c2.output);
    unsigned long long h2 = 0, m2 = 0;
    bool p2 = parse_cache_stats(c2.output, &h2, &m2);
    check(p2 && h2 > 0 && m2 == 0,
          "t9: second CLI run all cache hits (hits=" + std::to_string(h2) +
          " misses=" + std::to_string(m2) + ")");
    if (c2.exit_code == 0) {
        CmdResult r2 = run_cmd(sh_quote(exe2) + " 2>&1");
        check(r2.exit_code == 0, "t9: second binary exit 0: " + r2.output);
        check(r2.output.find("39 PASSED, 0 FAILED") != std::string::npos,
              "t9: second binary 39 PASSED, 0 FAILED");
    }

    // GPUCC_METAL_NO_CACHE=1 bypasses archive creation cleanly.
    std::string nocache_dir = wd + "/nocache";
    std::string exe3 = wd + "/torture_nocache";
    CmdResult c3 = run_cmd("env GPUCC_METAL_NO_CACHE=1 GPUCC_METAL_CACHE_DIR=" +
                           sh_quote(nocache_dir) + " " + sh_quote(cli) +
                           " --profile " + sh_quote(src) + " -o " + sh_quote(exe3) + " 2>&1");
    check(c3.exit_code == 0, "t9: NO_CACHE run exit 0: " + c3.output);
    check(count_metallib_files(nocache_dir) == 0,
          "t9: NO_CACHE creates no archive files");
    unsigned long long h3 = 0, m3 = 0;
    bool p3 = parse_cache_stats(c3.output, &h3, &m3);
    check(p3 && h3 == 0 && m3 == 0, "t9: NO_CACHE reports 0 hits/misses");
    if (g_fail == fails_before)
        printf("  Test 9: PASS (%d archive files, miss then all-hit, NO_CACHE bypass)\n", nfiles);
}

// ============================================================
// Test 10: Persistent 512-worker pool stress (>512 jobs & >512 TUs)
// ============================================================
static void run_test10_pool_stress() {
    printf("\n=== Test 10: Persistent 512-worker pool stress (525 TUs / 1051 funcs) ===\n");
    int fails_before = g_fail;
    std::string wd = make_work_dir();
    const int kTus = 525;
    std::vector<std::string> files;
    for (int i = 0; i < kTus; i++) {
        char nam[32];
        snprintf(nam, sizeof(nam), "/pool_%04d.c", i);
        std::string path = wd + nam;
        char body[1024];
        if (i == 0) {
            snprintf(body, sizeof(body),
                "#include <stdio.h>\n"
                "int f_%d(int x) { return x + %d; }\n"
                "int g_%d(int x) { return f_%d(x) * 2 + %d; }\n"
                "extern int g_524(int x);\n"
                "extern int g_100(int x);\n"
                "int main(void) {\n"
                "    int a = g_524(10);\n"
                "    int b = g_100(7);\n"
                "    if (a != 1592 || b != 314) return 1;\n"
                "    printf(\"POOL525 ok a=%%d b=%%d\\n\", a, b);\n"
                "    return 0;\n"
                "}\n", i, i, i, i, i);
        } else {
            snprintf(body, sizeof(body),
                "int f_%d(int x) { return x + %d; }\n"
                "int g_%d(int x) { return f_%d(x) * 2 + %d; }\n",
                i, i, i, i, i);
        }
        check(write_text(path, body), "t10: write pool TU");
        files.push_back(path);
    }

    GpuccCompileOptions opts;
    opts.input_files = files;
    opts.include_dirs = default_inc_dirs();
    opts.compile_only = true;

    MetalMachoOutput mo1, mo2;
    GpuccProfile prof1, prof2;
    std::string err1, err2;
    bool ok1 = gpucc_compile_metal(opts, mo1, &prof1, &err1);
    check(ok1, "t10: first 525-TU compile ok: " + err1);
    bool ok2 = gpucc_compile_metal(opts, mo2, &prof2, &err2);
    check(ok2, "t10: reused-workspace 525-TU compile ok: " + err2);
    if (!ok1 || !ok2) return;

    check(prof1.num_tus == (uint32_t)kTus && mo1.num_tus == (uint32_t)kTus,
          "t10: 525 TUs emitted (got " + std::to_string(prof1.num_tus) + ")");
    check(prof1.num_funcs == 2u * (uint32_t)kTus + 1u,
          "t10: 1051 func jobs (> CG_MAX_WORKERS=512, got " +
          std::to_string(prof1.num_funcs) + ")");
    check(prof2.num_funcs == prof1.num_funcs && prof2.total_obj_bytes == prof1.total_obj_bytes,
          "t10: second compile matches first");

    // Deterministic output across workspace reuse.
    bool same_last = false;
    if (mo2.obj_size((uint32_t)kTus - 1u) == mo1.obj_size((uint32_t)kTus - 1u)) {
        same_last = memcmp(mo2.obj_ptr((uint32_t)kTus - 1u),
                           mo1.obj_ptr((uint32_t)kTus - 1u),
                           mo1.obj_size((uint32_t)kTus - 1u)) == 0;
    }
    check(same_last, "t10: last TU object bytes identical across workspace reuse");

    std::vector<std::string> objs;
    bool wrote_all = true;
    for (int i = 0; i < kTus; i++) {
        char nam[32];
        snprintf(nam, sizeof(nam), "/pool_%04d.o", i);
        std::string op = wd + nam;
        if (!write_macho_file(mo2, (uint32_t)i, op)) { wrote_all = false; break; }
        objs.push_back(op);
    }
    check(wrote_all, "t10: wrote all 525 object files");

    std::string exe = wd + "/pool525";
    std::string link_cmd = "/usr/bin/clang -arch arm64";
    for (const auto& o : objs) link_cmd += " " + sh_quote(o);
    link_cmd += " -o " + sh_quote(exe) + " 2>&1";
    CmdResult link = run_cmd(link_cmd);
    check(link.exit_code == 0, "t10: native link ok: " + link.output);
    if (link.exit_code == 0) {
        CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
        check(run.exit_code == 0, "t10: native exit 0: " + run.output);
        check(run.output == "POOL525 ok a=1592 b=314\n",
              "t10: exact output (got '" + run.output + "')");
    }
    if (g_fail == fails_before)
        printf("  Test 10: PASS (525 TUs, 1051 funcs > 512 workers, workspace reuse, native exec)\n");
}

// ============================================================
// Test 5: Full-compiler M4 benchmark (100 TUs / 500 TUs)
// ============================================================
static std::string make_bench_tu(int id) {
    char buf[2048];
    snprintf(buf, sizeof(buf),
        "#include <stdio.h>\n"
        "struct Pair { int a; int b; };\n"
        "static int g_seed = %d;\n"
        "static int addmul(int x, int y) { return x * 3 + y * 2; }\n"
        "static struct Pair mkpair(int x) { struct Pair p = { .a = x + g_seed, .b = x * 2 }; return p; }\n"
        "static int sum_loop(int n) { int s = 0; for (int i = 1; i <= n; i++) s += i; return s; }\n"
        "static double scale(double x, int k) { return x * (double)k + 0.5; }\n"
        "int main(void) {\n"
        "    struct Pair p = mkpair(%d);\n"
        "    int r = addmul(p.a, p.b) + sum_loop(5);\n"
        "    double d = scale(1.5, p.b);\n"
        "    if (d < 0.0) r += 1;\n"
        "    printf(\"BENCH_TU %d r=%%d\\n\", r);\n"
        "    return 0;\n"
        "}\n", id % 17, id % 17, id);
    return std::string(buf);
}

static void run_bench_batch(int num_tus) {
    std::string wd = make_work_dir();
    std::string cdir = wd + "/clang_out";
    mkdir(cdir.c_str(), 0755);
    std::vector<std::string> files;
    for (int i = 0; i < num_tus; i++) {
        char name[64];
        snprintf(name, sizeof(name), "/tu_%04d.c", i);
        std::string p = wd + name;
        files.push_back(p);
        write_text(p, make_bench_tu(i));
    }
    GpuccCompileOptions opts;
    opts.input_files = files;
    opts.include_dirs = default_inc_dirs();
    opts.compile_only = true;

    const int warmups = 3;
    const int timed = 5;
    std::string sample_obj = wd + "/sample_tu.o";
    double fg = 0.0, fw = 0.0, dg = 0.0, dw = 0.0, cg = 0.0, cw = 0.0;
    double lg = 0.0, mg = 0.0, bw = 0.0, tw = 0.0;
    GpuccProfile last_prof;
    bool all_ok = true;
    std::string err;

    for (int r = 0; r < warmups + timed; r++) {
        MetalMachoOutput mo;
        GpuccProfile prof;
        std::string e;
        bool ok = gpucc_compile_metal(opts, mo, &prof, &e);
        if (!ok) { all_ok = false; err = e; break; }
        if (r == warmups + timed - 1) {
            last_prof = prof;
            write_macho_file(mo, (uint32_t)(num_tus / 2), sample_obj);
        }
        if (r >= warmups) {
            fg += prof.frontend_gpu_ms; fw += prof.frontend_wall_ms;
            dg += prof.decl_gpu_ms; dw += prof.decl_wall_ms;
            cg += prof.codegen_gpu_ms; cw += prof.codegen_wall_ms;
            lg += prof.lower_gpu_ms; mg += prof.macho_gpu_ms;
            bw += prof.backend_wall_ms; tw += prof.total_wall_ms;
        }
    }
    if (!all_ok) {
        printf("  bench %d TUs FAILED: %s\n", num_tus, err.c_str());
        g_fail++;
        return;
    }
    double inv = 1.0 / (double)timed;
    fg *= inv; fw *= inv; dg *= inv; dw *= inv; cg *= inv; cw *= inv;
    lg *= inv; mg *= inv; bw *= inv; tw *= inv;

    // Verify sampled TU executes natively.
    std::string exe = wd + "/sample_tu";
    CmdResult link = run_cmd("/usr/bin/clang -arch arm64 " + sh_quote(sample_obj) + " -o " + sh_quote(exe) + " 2>&1");
    CmdResult run = link.exit_code == 0 ? run_cmd(sh_quote(exe) + " 2>&1") : CmdResult{};
    bool sample_ok = (link.exit_code == 0 && run.exit_code == 0 &&
                      run.output.find("BENCH_TU ") != std::string::npos);
    if (!sample_ok) g_fail++;

    // clang -O0 -c same TU batch (one clang process compiling all TUs).
    std::string cmd = "cd " + sh_quote(cdir) + " && /usr/bin/clang -O0 -c";
    for (const auto& f : files) cmd += " " + sh_quote(f);
    cmd += " 2>&1";
    auto tc0 = std::chrono::high_resolution_clock::now();
    CmdResult cc = run_cmd(cmd);
    auto tc1 = std::chrono::high_resolution_clock::now();
    double clang_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
    bool clang_ok = (cc.exit_code == 0);

    printf("--- Benchmark: %d TUs (%u functions, %u tokens) ---\n",
           num_tus, last_prof.num_funcs, last_prof.num_tokens);
    printf("  avg of %d timed runs after %d warmups (shader compile excluded)\n", timed, warmups);
    printf("  vfs:            %8.3f ms wall\n", last_prof.vfs_ms);
    printf("  frontend:       %8.3f ms GPU   %8.3f ms wall\n", fg, fw);
    printf("  decl pass:      %8.3f ms GPU   %8.3f ms wall\n", dg, dw);
    printf("  func codegen:   %8.3f ms GPU   %8.3f ms wall\n", cg, cw);
    printf("  arm64 lowering: %8.3f ms GPU\n", lg);
    printf("  macho emit:     %8.3f ms GPU\n", mg);
    printf("  backend total:  %8.3f ms wall\n", bw);
    printf("  gpucc total:    %8.3f ms wall (IR ops=%llu, code words=%llu, obj bytes=%llu)\n",
           tw, (unsigned long long)last_prof.total_ir_ops,
           (unsigned long long)last_prof.total_code_words,
           (unsigned long long)last_prof.total_obj_bytes);
    printf("  clang -O0 -c:   %8.3f ms wall (%s)\n", clang_ms, clang_ok ? "ok" : "FAILED");
    if (clang_ok && clang_ms > 0.0) {
        printf("  gpucc speedup vs clang: %.1fx  (gpucc %.1f ms / clang %.1f ms)\n",
               (tw > 0.0) ? (clang_ms / tw) : 0.0, tw, clang_ms);
    }
    printf("  sampled TU native execution: %s (output: %s)\n",
           sample_ok ? "PASS" : "FAIL", run.output.c_str());
    if (!clang_ok) g_fail++; else g_pass++;
    if (!sample_ok) g_fail++; else g_pass++;
    (void)last_prof;
}

static void run_test11_zlib_regressions() {
    printf("\n=== Test 11: Lvalue/void/struct ternary & unsized local arrays (zlib regressions) ===\n");
    int fails_before = g_fail;
    std::string wd = make_work_dir();
    std::string cpath = wd + "/t11_zlib_reg.c";
    std::string exe = wd + "/t11_zlib_reg";
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";
    const char* src = R"C(
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

struct State { unsigned pending; unsigned avail; };
struct Pair { int x; int y; };

static int g_void_hits = 0;
static void bump_a(void) { g_void_hits += 10; }
static void bump_b(void) { g_void_hits += 1; }

static unsigned pick_len(struct State *s) {
    return s->pending > s->avail ? s->avail : s->pending;
}

static int pick_byte(int fail, unsigned char c) {
    unsigned char buf[1];
    buf[0] = c;
    return fail ? -1 : buf[0];
}

static int check_unsized_locals(void) {
    static const char my_ver[] = "1.4.0.1-motley";
    static const unsigned long init[] = {0, 0x9abcdef0UL, 0xffffffffUL};
    static const char *sizes[] = {"16 bits", "32 bits", "64 bits", "other"};
    static const char *types[] = {"uInt", "uLong", "voidpf", "z_off_t"};
    const char auto_str[] = "hello_auto";
    int auto_arr[] = { [2] = 30, [0] = 10, [1] = 20 };

    if (sizeof(my_ver) != 15) return 1;
    if (my_ver[0] != '1' || strcmp(my_ver, "1.4.0.1-motley") != 0) return 2;
    if (sizeof(init) != 3 * sizeof(unsigned long) || init[1] != 0x9abcdef0UL) return 3;
    if (sizeof(sizes) != 4 * sizeof(const char*) || strcmp(sizes[2], "64 bits") != 0) return 4;
    if (sizeof(types) != 4 * sizeof(const char*) || strcmp(types[3], "z_off_t") != 0) return 5;
    if (sizeof(auto_str) != 11 || strcmp(auto_str, "hello_auto") != 0) return 6;
    if (sizeof(auto_arr) != 12 || auto_arr[0] != 10 || auto_arr[2] != 30) return 7;
    return 0;
}

int main(void) {
    struct State s1 = { 100, 42 }, s2 = { 17, 42 };
    if (pick_len(&s1) != 42 || pick_len(&s2) != 17) return 10;
    if (pick_byte(1, ' ') != -1 || pick_byte(0, ' ') != ' ') return 11;

    1 ? bump_a() : bump_b();
    0 ? bump_a() : bump_b();
    if (g_void_hits != 11) return 12;

    struct Pair p1 = { 3, 4 }, p2 = { 7, 8 };
    struct Pair pr = (s1.pending > s1.avail) ? p1 : p2;
    if (pr.x != 3 || pr.y != 4) return 13;

    int rc = check_unsized_locals();
    if (rc != 0) return 20 + rc;

    errno = 0;
    int fd = open("/nonexistent_gpucc_path_xyz", O_RDONLY);
    if (fd != -1 || errno != ENOENT) return 30;
    if (stderr == NULL || stdout == NULL) return 31;

    printf("T11 PASS\n");
    return 0;
}
)C";
    check(write_text(cpath, src), "t11: write C source");
    CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(cpath) + " -o " + sh_quote(exe) + " 2>&1");
    check(comp.exit_code == 0, "t11: gpucc-metal compile ok: " + comp.output);
    if (comp.exit_code == 0) {
        CmdResult rr = run_cmd(sh_quote(exe) + " 2>&1");
        check(rr.exit_code == 0, "t11: native run exit 0: " + rr.output);
        check(rr.output.find("T11 PASS") != std::string::npos, "t11: stdout T11 PASS");
    }
    if (g_fail == fails_before) printf("  Test 11: PASS (lvalue/void/struct ternary, unsized local arrays, Darwin POSIX headers)\n");
}

static void run_test12_lua_regressions() {
    printf("\n=== Test 12: Local nested structs/enums, __builtin_inf/nan, setjmp (Lua 5.4 regressions) ===\n");
    int fails_before = g_fail;
    std::string wd = make_work_dir();
    std::string cpath = wd + "/t12_lua_reg.c";
    std::string exe = wd + "/t12_lua_reg";
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";
    const char* src = R"C(
#include <stdio.h>
#include <math.h>
#include <setjmp.h>
#include <ctype.h>
#include <sys/wait.h>

static jmp_buf g_jb;
static void do_jump(int v) { longjmp(g_jb, v); }

static int check_local_agg_and_inf(void) {
    struct cD { char c; union { long l; double d; void *p; } u; };
    struct cD x;
    x.c = 7;
    x.u.l = 0x12345678L;
    if (sizeof(struct cD) != 16) return 1;
    if (x.c != 7 || x.u.l != 0x12345678L) return 2;

    enum LocalE { LE_A = 10, LE_B, LE_C = 42 };
    if (sizeof(enum LocalE) != 4) return 3;

    double infv = HUGE_VAL;
    double nanv = __builtin_nan("");
    if (!(infv > 1e300)) return 4;
    if (nanv == nanv) return 5;
    if (tolower('A') != 'a' || !isdigit('7')) return 6;
    if (!WIFEXITED(0x0500) || WEXITSTATUS(0x0500) != 5) return 7;
    return 0;
}

int main(void) {
    int rc = check_local_agg_and_inf();
    if (rc != 0) return rc;
    int j = setjmp(g_jb);
    if (j == 0) {
        do_jump(77);
        return 20;
    }
    if (j != 77) return 21;
    printf("T12 PASS\n");
    return 0;
}
)C";
    check(write_text(cpath, src), "t12: write C source");
    CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(cpath) + " -lm -o " + sh_quote(exe) + " 2>&1");
    check(comp.exit_code == 0, "t12: gpucc-metal compile ok: " + comp.output);
    if (comp.exit_code == 0) {
        CmdResult rr = run_cmd(sh_quote(exe) + " 2>&1");
        check(rr.exit_code == 0, "t12: native run exit 0: " + rr.output);
        check(rr.output.find("T12 PASS") != std::string::npos, "t12: stdout T12 PASS");
    }
    if (g_fail == fails_before) printf("  Test 12: PASS (local nested struct/union, __builtin_inf/nan, setjmp/longjmp)\n");
}

static void run_test13_realworld_regressions() {
    printf("\n=== Test 13: Real-World Regressions (cJSON/lz4/md4c/stb) ===\n");
    int fails_before = g_fail;
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";
    std::string tmp = make_work_dir();
    std::string cpath = tmp + "/t13.c";
    std::string exe = tmp + "/t13";
    const char* src = R"C(
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <sys/stat.h>

/* 1. lz4 bench.c: 1ULL << 33 in Phase 3B static const (ULL must be 64-bit) */
static const size_t g_max_mem =
    (sizeof(size_t) == 4) ? (2u * 1024u * 1024u)
                          : (size_t)(1ULL << ((sizeof(size_t) * 8) - 31));

/* 2. stb_image.h: global static float binary arithmetic (1.0f / 2.2f) */
static float g_gamma_inv = 1.0f / 2.2f;
static double g_dmath = (1.5 + 2.25) * 4.0 - 3.0 / 2.0;

/* 3. cJSON misc_tests: 10,000-deep recursion must fit in default 8MB stack */
static int deep_rec(int depth, int acc) {
    int a = depth + 1;
    int b = acc ^ (depth & 7);
    int c = (a > 0) ? (b + 1) : (b - 1);
    int d = (c & 1) ? (c + 2) : (c + 3);
    if (depth >= 10000) return d;
    return deep_rec(depth + 1, (d & 0xFFFF));
}

/* 4. md4c + stb_image_write: local static sizeof(arr)/sizeof((arr)[0]) & float array fold */
static int test_local_statics(void) {
    static const unsigned MAP1[] = { (0x41 | 0x40000000u), (0x5a | 0x80000000u), 0xb5u, 0xc0u };
    static const struct {
        const unsigned *ptr;
        size_t cnt;
    } LIST[] = {
        { MAP1, sizeof(MAP1) / sizeof((MAP1)[0]) }
    };
    static const float AASF[] = {
        1.0f * 2.828427125f,
        1.387039845f * 2.828427125f,
        -2.5f / 5.0f,
        1 + 2.5f
    };
    if (LIST[0].cnt != 4) return 1;
    if (LIST[0].ptr[0] != 0x40000041u || LIST[0].ptr[2] != 0xb5u) return 2;
    if (fabs((double)AASF[0] - 2.828427125) > 1e-5) return 3;
    if (fabs((double)AASF[1] - 3.923141145) > 1e-4) return 4;
    if (fabs((double)AASF[2] - (-0.5)) > 1e-6) return 5;
    if (fabs((double)AASF[3] - 3.5) > 1e-6) return 6;
    return 0;
}

int main(void) {
    if (g_max_mem != (1ULL << 33)) { printf("FAIL max_mem=%zu\n", g_max_mem); return 1; }
    if (fabs((double)g_gamma_inv - (1.0 / 2.2)) > 1e-6) { printf("FAIL gamma=%f\n", g_gamma_inv); return 2; }
    if (fabs(g_dmath - 13.5) > 1e-12) { printf("FAIL dmath=%f\n", g_dmath); return 3; }
    int r = deep_rec(0, 1);
    if (r == 0) { printf("FAIL deep_rec\n"); return 4; }
    int ls = test_local_statics();
    if (ls != 0) { printf("FAIL local_statics=%d\n", ls); return 5; }
    struct stat st;
    if (stat("/tmp", &st) != 0 || !S_ISDIR(st.st_mode)) { printf("FAIL stat\n"); return 6; }
    int sx = 0, sy = 0;
    if (sscanf("42 -7", "%d %d", &sx, &sy) != 2 || sx != 42 || sy != -7) { printf("FAIL sscanf\n"); return 7; }
    printf("T13 PASS\n");
    return 0;
}
)C";
    check(write_text(cpath, src), "t13: write C source");
    CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(cpath) + " -lm -o " + sh_quote(exe) + " 2>&1");
    check(comp.exit_code == 0, "t13: gpucc-metal compile ok: " + comp.output);
    if (comp.exit_code == 0) {
        CmdResult rr = run_cmd(sh_quote(exe) + " 2>&1");
        check(rr.exit_code == 0, "t13: native run exit 0: " + rr.output);
        check(rr.output.find("T13 PASS") != std::string::npos, "t13: stdout T13 PASS");
    }
    if (g_fail == fails_before) printf("  Test 13: PASS (temp-slot reuse, ULL const, float const fold, sizeof(arr), stat/sscanf)\n");
}

static void run_test14_sqlite3_regressions() {
    printf("\n=== Test 14: SQLite 3.55 Regressions (>64-field struct, fn-ptr cast/local, 200-case switch, offsetof union) ===\n");
    int fails_before = g_fail;
    std::string tmp = make_work_dir();
    std::string cpath = tmp + "/t14_sqlite_reg.c";
    std::string exe = tmp + "/t14_sqlite_reg";
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";
    const char* src = R"C(
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <errno.h>

/* 1. >64 fields struct (flat pending_fields stack) */
#define F8(p) int p##0, p##1, p##2, p##3, p##4, p##5, p##6, p##7;
struct BigStruct {
    F8(a) F8(b) F8(c) F8(d) F8(e) F8(f) F8(g) F8(h)
    F8(i) F8(j)
    int tail;
};

/* 2. Function-pointer cast & local function-pointer declaration (E->dres preservation) */
static int add3(int a, int b, int c) { return a + b * 10 + c * 100; }
typedef void (*any_fn)(void);
static struct { any_fn fn; } g_tab[1] = { { (any_fn)add3 } };

static int test_fnptr(void) {
    int (*local_fn)(int, int, int) = add3;
    int r1 = local_fn(1, 2, 3);
    int r2 = ((int(*)(int, int, int))g_tab[0].fn)(4, 5, 6);
    static void *p_cast = (void *)&g_tab;
    if (p_cast != (void *)&g_tab) return -1;
    return r1 + r2;
}

/* 3. Local union with offsetof + sizeof array bound (sqlite3ResolveSelfReference pattern) */
struct FakeItem { const char *name; void *ptr; long aux; };
struct FakeList { int n; int alloc; struct FakeItem a[1]; };
#define SZ_FLIST_2 (offsetof(struct FakeList, a) + sizeof(struct FakeItem) * 2)

static int test_local_union_offsetof(void) {
    struct FakeList *p = NULL;
    int sentinel = 0x55aa1234;
    union {
        struct FakeList fl;
        unsigned char space[SZ_FLIST_2];
    } u;
    if (sizeof(u) < SZ_FLIST_2) return 1;
    memset(&u, 0, sizeof(u));
    p = &u.fl;
    p->n = 2;
    p->a[0].name = "col0";
    p->a[1].name = "col1";
    p->a[1].aux = 987654L;
    if (sentinel != 0x55aa1234) return 2;
    if (p->n != 2 || strcmp(p->a[1].name, "col1") != 0 || p->a[1].aux != 987654L) return 3;
    return 0;
}

/* 4. >128-case switch (flat LIFO sw_cases pool) */
#define C10(b) \
    case (b)+0: return (b)*3+0; case (b)+1: return (b)*3+1; \
    case (b)+2: return (b)*3+2; case (b)+3: return (b)*3+3; \
    case (b)+4: return (b)*3+4; case (b)+5: return (b)*3+5; \
    case (b)+6: return (b)*3+6; case (b)+7: return (b)*3+7; \
    case (b)+8: return (b)*3+8; case (b)+9: return (b)*3+9;
static int big_switch(int x) {
    switch (x) {
        C10(0) C10(10) C10(20) C10(30) C10(40)
        C10(50) C10(60) C10(70) C10(80) C10(90)
        C10(100) C10(110) C10(120) C10(130) C10(140)
        C10(150) C10(160) C10(170) C10(180) C10(190)
        default: return -1;
    }
}

int main(void) {
    struct BigStruct bs;
    memset(&bs, 0, sizeof(bs));
    bs.tail = 777;
    if (sizeof(struct BigStruct) != 81 * sizeof(int) || bs.tail != 777) return 1;
    if (test_fnptr() != (321 + 654)) return 2;
    if (test_local_union_offsetof() != 0) return 3;
    if (big_switch(0) != 0 || big_switch(148) != 428 || big_switch(199) != 579 || big_switch(200) != -1) return 4;
    if (!isinf((double)INFINITY) || !signbit(-0.0) || signbit(0.0)) return 5;
    if (FILENAME_MAX != 1024 || ETIMEDOUT != 60) return 6;
    printf("T14 PASS\n");
    return 0;
}
)C";
    check(write_text(cpath, src), "t14: write C source");
    CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(cpath) + " -lm -o " + sh_quote(exe) + " 2>&1");
    check(comp.exit_code == 0, "t14: gpucc-metal compile ok: " + comp.output);
    if (comp.exit_code == 0) {
        CmdResult rr = run_cmd(sh_quote(exe) + " 2>&1");
        check(rr.exit_code == 0, "t14: native run exit 0: " + rr.output);
        check(rr.output.find("T14 PASS") != std::string::npos, "t14: stdout T14 PASS");
    }
    if (g_fail == fails_before) printf("  Test 14: PASS (>64-field struct, fn-ptr cast/local, 200-case switch, offsetof union, signbit/INFINITY)\n");
}

static void run_test15_kernel_features() {
    printf("\n=== Test 15: GNU C / Linux Kernel Extensions ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";

    // 15a: Unmodified upstream tests/kernel_features_test.c with -funsigned-char
    std::string kf_src = std::string(GPUCC_REPO_DIR) + "/tests/kernel_features_test.c";
    std::string kf_exe = dir + "/kernel_features_test";
    CmdResult kf_comp = run_cmd(sh_quote(cli) + " -funsigned-char " + sh_quote(kf_src) +
                                " -o " + sh_quote(kf_exe) + " 2>&1");
    check(kf_comp.exit_code == 0, "t15a: kernel_features_test.c compile ok: " + kf_comp.output);
    if (kf_comp.exit_code == 0) {
        CmdResult rr = run_cmd(sh_quote(kf_exe) + " 2>&1");
        check(rr.exit_code == 0, "t15a: kernel_features_test.c exit 0: " + rr.output);
        check(rr.output.find("KERNEL FEATURES TEST: ALL PASSED") != std::string::npos,
              "t15a: stdout ALL PASSED: " + rr.output);
    }

    // 15b: Statement expressions, typeof/container_of, __builtin_expect, local enum,
    //      trailing __attribute__((aligned(16))), 64-bit overflow builtins, -include,
    //      and default signed char (without -funsigned-char)
    std::string hdr = dir + "/force_k.h";
    std::string cpath = dir + "/t15_gnuc.c";
    std::string exe = dir + "/t15_gnuc";
    check(write_text(hdr, "#define FORCED_MAGIC 0x5A5Au\n"), "t15b: write force-include header");
    const char* src = R"C(
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>

#define likely(x)   __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)
#define container_of(ptr, type, member) ({ \
    void *__mptr = (void *)(ptr); \
    ((type *)(__mptr - offsetof(type, member))); })
#define kmin(x, y) ({ typeof(x) _a = (x); typeof(y) _b = (y); _a < _b ? _a : _b; })

struct Node { int tag; long payload; int marker; };

static int add3(int a, int b, int c) { return a + b + c; }

int main(void) {
    // Default signed char without -funsigned-char
    char sc = (char)200;
    if ((int)sc != -56) return 1;

    // -include force-include macro
    if (FORCED_MAGIC != 0x5A5Au) return 2;

    // Nested statement expressions inside call args (stmt_expr_depth temp safety)
    int r = add3(({ int t = 10; t + 1; }),
                 ({ int u = 20; u + ({ int v = 2; v * 3; }); }),
                 kmin(100, 30));
    if (r != (11 + 26 + 30)) return 3;

    // typeof + container_of
    struct Node nd = { 42, 123456789L, 99 };
    struct Node *back = container_of(&nd.payload, struct Node, payload);
    if (back != &nd || back->tag != 42 || back->marker != 99) return 4;

    // __builtin_expect with comma-sensitive expression
    int cnt = 0;
    for (int i = 0; i < 10; i++) {
        if (likely(i < 8)) cnt += 2;
        if (unlikely(i == 9)) cnt += 100;
    }
    if (cnt != 116) return 5;

    // Function-local enum + trailing __attribute__((aligned(16)))
    enum { LOC_N = 64 };
    unsigned char buf[LOC_N] __attribute__((aligned(16)));
    if (sizeof(buf) != 64 || (((uintptr_t)buf) & 15u) != 0u) return 6;
    __builtin_prefetch(buf, 0, 1);

    // 64-bit signed & unsigned overflow builtins
    uint64_t u64 = 0;
    if (!__builtin_add_overflow(0xFFFFFFFFFFFFFFFFULL, 1ULL, &u64) || u64 != 0ULL) return 7;
    if (!__builtin_sub_overflow(0ULL, 1ULL, &u64)) return 8;
    int64_t s64 = 0;
    if (!__builtin_mul_overflow(0x4000000000000000LL, 4LL, &s64)) return 9;
    if (__builtin_mul_overflow(1000000LL, 2000000LL, &s64) || s64 != 2000000000000LL) return 10;

    printf("T15 PASS\n");
    return 0;
}
)C";
    check(write_text(cpath, src), "t15b: write GNU C regression source");
    CmdResult comp = run_cmd(sh_quote(cli) + " -include " + sh_quote(hdr) + " " +
                             sh_quote(cpath) + " -o " + sh_quote(exe) + " 2>&1");
    check(comp.exit_code == 0, "t15b: gpucc-metal compile ok: " + comp.output);
    if (comp.exit_code == 0) {
        CmdResult rr = run_cmd(sh_quote(exe) + " 2>&1");
        check(rr.exit_code == 0, "t15b: native run exit 0: " + rr.output);
        check(rr.output.find("T15 PASS") != std::string::npos, "t15b: stdout T15 PASS");
    }
    if (g_fail == fails_before) {
        printf("  Test 15: PASS (kernel_features_test.c + GNU stmt-expr/typeof/container_of/__builtin_expect/local-enum/aligned/overflow/-include)\n");
    }
}

static void run_test16_elf64_and_inline_asm() {
    printf("\n=== Test 16: ARM64 Extended Inline Asm + GPU ELF64 + QEMU EL1 Kernel Boot ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";

    // 16a: Native Apple M4 Mach-O ARM64 Inline Asm Torture Suite
    std::string asm_c = dir + "/asm_torture_arm64.c";
    std::string asm_exe = dir + "/asm_torture_arm64";
    const char* asm_src = R"C(
#include <stdio.h>
#include <stdint.h>

asm(
    ".text\n"
    ".p2align 2\n"
    ".globl _file_scope_add42\n"
    "_file_scope_add42:\n"
    "  add x0, x0, #42\n"
    "  ret\n"
);
asm(
    ".data\n"
    ".globl _octal_txt\n"
    "_octal_txt:\n"
    ".asciz \042hi\042\n"
    ".text\n"
);
extern long file_scope_add42(long x);
extern const char octal_txt[];
static uint64_t g_cnt = 100;
static int callee_fn(int x) { return x * 5; }
int g_neg_res = 0;
static int g_iamp_target = 77;

#define read_cntvct() ({ uint64_t __v; asm volatile("mrs %0, cntvct_el0" : "=r"(__v)); __v; })

static uint32_t cas32(uint32_t *ptr, uint32_t expected, uint32_t desired) {
    uint32_t old, st;
    asm volatile(
        "1:\n\t"
        "ldaxr %w[old], %[mem]\n\t"
        "cmp   %w[old], %w[exp]\n\t"
        "b.ne  2f\n\t"
        "stlxr %w[st], %w[des], %[mem]\n\t"
        "cbnz  %w[st], 1b\n\t"
        "2:\n\t"
        : [old] "=&r"(old), [st] "=&r"(st), [mem] "+Q"(*ptr)
        : [exp] "r"(expected), [des] "r"(desired)
        : "cc", "memory"
    );
    return old;
}

static int test_goto(int flag) {
    asm volatile goto("cbnz %w[f], %l[taken]" : : [f] "r"(flag) : "cc" : taken);
    return 10;
taken:
    return 20;
}

static int x19_clobber_test(void) {
    int a = 1234, o1 = 0, o2 = 0;
    asm volatile(
        "mov x19, #0x999\n\t"
        "mov %w[o1], %w[a]\n\t"
        "add %w[o2], %w[a], #5\n\t"
        : [o1] "=&r"(o1), [o2] "=&r"(o2)
        : [a] "r"(a)
        : "x19", "memory");
    // Odd saved_regs count including x28 ({19, 20, 28}): must pad with distinct reg, not x28!
    uint64_t r28 = 7;
    asm volatile("mov x28, #35\n\tadd %0, %0, x28" : "+r"(r28) : : "x28", "memory");
    return (o1 == 1234 && o2 == 1239 && r28 == 42) ? 0 : 1;
}

static int x20_clobber_test(void) {
    int x = 100;
    asm volatile(
        "add %w[x], %w[x], #1\n\t"
        "mov x20, #0x555\n\t"
        : [x] "+r"(x)
        :
        : "x0","x1","x2","x3","x4","x5","x6","x7",
          "x8","x9","x10","x11","x12","x13","x14","x15",
          "x19","x20","memory");
    return (x == 101) ? 0 : 1;
}

static int i_amp_test(void) {
    long p = 0;
    asm volatile("adrp %x[out], %c[sym]@PAGE\n\tadd %x[out], %x[out], %c[sym]@PAGEOFF"
                 : [out] "=r"(p) : [sym] "i"(&g_iamp_target) : "memory");
    return (p == (long)&g_iamp_target) ? 0 : 1;
}

static int ir_test(void) {
    int out = 0;
    asm volatile("add %w[o], %w[c], %w[c]" : [o] "=r"(out) : [c] "Ir"(74565));
    return (out == 149130) ? 0 : 1;
}

static int neg_imm_test(void) {
    asm volatile("mov x9, %n0\n\tadrp x10, _g_neg_res@PAGE\n\tadd x10, x10, _g_neg_res@PAGEOFF\n\tstr w9, [x10]"
                 : : "i"(42) : "x9", "x10", "memory");
    return (g_neg_res == -42) ? 0 : 1;
}

static int goto_inout_test(int flag) {
    int v = flag;
    asm volatile goto("cbnz %w[v], %l2" : [v] "+r"(v) : : "cc" : taken);
    return 10;
taken:
    return 20;
}

static int many_empty_asm_test(void) {
    int x = 7;
    asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm("");
    asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm("");
    asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm("");
    asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm("");
    asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm("");
    asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm(""); asm("");
    return x + 1;
}

int main(void) {
    if (file_scope_add42(100) != 142) return 1;
    uint64_t a = 10, b = 32, out = 0;
    asm volatile("add %[acc], %[acc], %[rhs]" : [acc] "=r"(out) : "0"(a), [rhs] "r"(b));
    if (out != 42) return 2;
    uint64_t x = 7;
    asm volatile("add %0, %0, %1" : "+r"(x) : "i"(15));
    if (x != 22) return 3;
    uint64_t v = 0x1122334455667788ULL, hi = 0;
    uint32_t lo = 0;
    asm volatile("mov %w[d32], %w[s]\n\tlsr %x[d64], %x[s], #32"
                 : [d32] "=r"(lo), [d64] "=r"(hi) : [s] "r"(v));
    if (lo != 0x55667788u || hi != 0x11223344ULL) return 4;
    uint64_t t1 = read_cntvct();
    asm volatile("isb" ::: "memory");
    if (read_cntvct() < t1) return 5;
    uint64_t r = 99;
    asm volatile("mov x21, #1234\n\tadd %0, %0, x21" : "+r"(r) : : "x21", "x22", "memory");
    if (r != 1333) return 6;
    asm volatile("ldr x9, %0\n\tadd x9, x9, #23\n\tstr x9, %0" : "+m"(g_cnt) : : "x9", "memory");
    if (g_cnt != 123) return 7;
    uint32_t tgt = 10;
    if (cas32(&tgt, 10, 99) != 10 || tgt != 99) return 8;
    if (cas32(&tgt, 10, 55) != 99 || tgt != 99) return 9;
    if (test_goto(0) != 10 || test_goto(1) != 20) return 10;
    int cr1 = 0, cr2 = 0;
    asm volatile("b 1f\n.Lu_%=:\n1:\n\tmov w0, #9\n\tbl %c[fn]\n\tmov %w[ret], w0"
                 : [ret] "=r"(cr1) : [fn] "i"(callee_fn)
                 : "x0","x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","memory");
    asm volatile("b 1f\n.Lu_%=:\n1:\n\tmov w0, #11\n\tbl %c[fn]\n\tmov %w[ret], w0"
                 : [ret] "=r"(cr2) : [fn] "i"(callee_fn)
                 : "x0","x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","memory");
    if (cr1 != 45 || cr2 != 55) return 11;
    if (x19_clobber_test() != 0) return 12;
    if (x20_clobber_test() != 0) return 13;
    if (i_amp_test() != 0) return 14;
    if (ir_test() != 0) return 15;
    if (neg_imm_test() != 0) return 16;
    if (goto_inout_test(0) != 10 || goto_inout_test(1) != 20) return 17;
    if (many_empty_asm_test() != 8) return 18;
    if (octal_txt[0] != 'h' || octal_txt[1] != 'i' || octal_txt[2] != 0) return 19;
    printf("T16A ASM PASS\n");
    return 0;
}
)C";
    check(write_text(asm_c, asm_src), "t16a: write arm64 inline asm test");
    CmdResult ac = run_cmd(sh_quote(cli) + " " + sh_quote(asm_c) + " -o " + sh_quote(asm_exe) + " 2>&1");
    check(ac.exit_code == 0, "t16a: compile arm64 inline asm ok: " + ac.output);
    if (ac.exit_code == 0) {
        CmdResult ar = run_cmd(sh_quote(asm_exe) + " 2>&1");
        check(ar.exit_code == 0, "t16a: native run exit 0: " + ar.output);
        check(ar.output.find("T16A ASM PASS") != std::string::npos, "t16a: stdout T16A ASM PASS");
    }

    // 16a2: invalid numeric operand index in inline asm must fail cleanly
    {
        std::string bad_c = dir + "/asm_bad_idx.c";
        std::string bad_o = dir + "/asm_bad_idx";
        check(write_text(bad_c,
            "int main(void) {\n"
            "    int x = 1;\n"
            "    asm volatile(\"mov %w0, %9\" : \"=r\"(x));\n"
            "    return x;\n"
            "}\n"), "t16a2: write invalid operand index source");
        CmdResult bc = run_cmd(sh_quote(cli) + " " + sh_quote(bad_c) +
                               " -o " + sh_quote(bad_o) + " 2>&1");
        check(bc.exit_code != 0, "t16a2: invalid %9 operand must fail with nonzero exit: " + bc.output);
        check(bc.output.find("inline asm") != std::string::npos && bc.output.find("out of range") != std::string::npos,
              "t16a2: clean out-of-range diagnostic (got: " + bc.output + ")");
    }

    // 16a3: two separately -c compiled Mach-O TUs with static helper() via "i"(helper)
    {
        std::string mt1 = dir + "/mtu1.c";
        std::string mt2 = dir + "/mtu2.c";
        std::string mo1 = dir + "/mtu1.o";
        std::string mo2 = dir + "/mtu2.o";
        std::string mex = dir + "/mtu_exe";
        check(write_text(mt1,
            "#include <stdio.h>\n"
            "static int helper(int x) { return x * 3 + 1; }\n"
            "int call1(int x) {\n"
            "    int r = 0;\n"
            "    asm volatile(\"mov w0, %w[in]\\n\\tbl %c[fn]\\n\\tmov %w[out], w0\"\n"
            "                 : [out] \"=r\"(r) : [in] \"r\"(x), [fn] \"i\"(helper)\n"
            "                 : \"x0\",\"x1\",\"x2\",\"x3\",\"x4\",\"x5\",\"x6\",\"x7\",\n"
            "                   \"x8\",\"x9\",\"x10\",\"x11\",\"x12\",\"x13\",\"x14\",\"x15\",\"memory\");\n"
            "    return r;\n"
            "}\n"
            "int call2(int x);\n"
            "int main(void) {\n"
            "    int a = call1(7), b = call2(5);\n"
            "    if (a == 22 && b == 27) { printf(\"MULTITU_OK\\n\"); return 0; }\n"
            "    printf(\"MULTITU_FAIL a=%d b=%d\\n\", a, b);\n"
            "    return 1;\n"
            "}\n"), "t16a3: write Mach-O multi-TU tu1");
        check(write_text(mt2,
            "static int helper(int x) { return x * 5 + 2; }\n"
            "int call2(int x) {\n"
            "    int r = 0;\n"
            "    asm volatile(\"mov w0, %w[in]\\n\\tbl %c[fn]\\n\\tmov %w[out], w0\"\n"
            "                 : [out] \"=r\"(r) : [in] \"r\"(x), [fn] \"i\"(helper)\n"
            "                 : \"x0\",\"x1\",\"x2\",\"x3\",\"x4\",\"x5\",\"x6\",\"x7\",\n"
            "                   \"x8\",\"x9\",\"x10\",\"x11\",\"x12\",\"x13\",\"x14\",\"x15\",\"memory\");\n"
            "    return r;\n"
            "}\n"), "t16a3: write Mach-O multi-TU tu2");
        CmdResult c1 = run_cmd(sh_quote(cli) + " -c " + sh_quote(mt1) + " -o " + sh_quote(mo1) + " 2>&1");
        check(c1.exit_code == 0, "t16a3: compile tu1 -c: " + c1.output);
        CmdResult c2 = run_cmd(sh_quote(cli) + " -c " + sh_quote(mt2) + " -o " + sh_quote(mo2) + " 2>&1");
        check(c2.exit_code == 0, "t16a3: compile tu2 -c: " + c2.output);
        if (c1.exit_code == 0 && c2.exit_code == 0) {
            CmdResult lk = run_cmd("/usr/bin/clang -arch arm64 " + sh_quote(mo1) + " " +
                                   sh_quote(mo2) + " -o " + sh_quote(mex) + " 2>&1");
            check(lk.exit_code == 0, "t16a3: link two Mach-O TUs sharing static helper(): " + lk.output);
            if (lk.exit_code == 0) {
                CmdResult rr = run_cmd(sh_quote(mex) + " 2>&1");
                check(rr.exit_code == 0, "t16a3: multi-TU native run exit 0: " + rr.output);
                check(rr.output.find("MULTITU_OK") != std::string::npos,
                      "t16a3: multi-TU stdout MULTITU_OK: " + rr.output);
            }
        }
    }

    // 16b: GPU ELF64 AArch64 object emission + live QEMU EL1 kernel boot (when tools present)
    std::string k_c = dir + "/k_elf64.c";
    std::string k_o = dir + "/k_elf64.o";
    const char* k_src = R"C(
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
#define UART0 ((volatile uint32_t *)0x09000000UL)
static void kputs(const char *s) { while (*s) *UART0 = (uint32_t)(uint8_t)*s++; }
#define read_sysreg(r) ({ uint64_t __v; asm volatile("mrs %0, " #r : "=r"(__v)); __v; })

static uint64_t g_val = 0x123456789ABCDEF0ULL;
static uint64_t *g_ptr = &g_val;

static uint64_t sum12(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,
                      uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7,
                      uint8_t s0, uint16_t s1, uint32_t s2, uint64_t s3) {
    return a0+a1+a2+a3+a4+a5+a6+a7+s0+s1+s2+s3;
}

static uint32_t kcas32(uint32_t *p, uint32_t e, uint32_t d) {
    uint32_t o, s;
    asm volatile("1:\n\tldaxr %w0, %2\n\tcmp %w0, %w3\n\tb.ne 2f\n\tstlxr %w1, %w4, %2\n\tcbnz %w1, 1b\n\t2:"
                 : "=&r"(o), "=&r"(s), "+Q"(*p) : "r"(e), "r"(d) : "cc", "memory");
    return o;
}

void kernel_main(void) {
    int fails = 0;
    uint64_t el = (read_sysreg(CurrentEL) >> 2) & 3ULL;
    if (el != 1ULL) fails++;
    if (*g_ptr != 0x123456789ABCDEF0ULL) fails++;
    if (sum12(1,2,3,4,5,6,7,8, 10,200,3000,40000) != 43246ULL) fails++;
    uint32_t w = 5;
    if (kcas32(&w, 5, 77) != 5 || w != 77) fails++;
    if (fails == 0) kputs("QEMU_EL1_BOOT_OK\n");
    else kputs("QEMU_EL1_BOOT_FAIL\n");
    uint64_t psci_off = 0x84000008ULL;
    asm volatile("mov x0, %0\n\thvc #0" : : "r"(psci_off) : "x0", "memory");
}
)C";
    check(write_text(k_c, k_src), "t16b: write ELF64 EL1 kernel source");
    CmdResult kc = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -nostdinc -c " +
                           sh_quote(k_c) + " -o " + sh_quote(k_o) + " 2>&1");
    check(kc.exit_code == 0, "t16b: compile ELF64 object ok: " + kc.output);
    if (kc.exit_code == 0) {
        CmdResult fi = run_cmd("file " + sh_quote(k_o) + " 2>&1");
        check(fi.output.find("ELF 64-bit LSB relocatable, ARM aarch64") != std::string::npos,
              "t16b: ELF64 AArch64 magic verified: " + fi.output);

        bool have_qemu = (access("/opt/homebrew/bin/qemu-system-aarch64", X_OK) == 0 &&
                          access("/opt/homebrew/bin/aarch64-elf-ld", X_OK) == 0 &&
                          access("/opt/homebrew/bin/aarch64-elf-as", X_OK) == 0);
        if (have_qemu) {
            std::string boot_s = dir + "/boot.S";
            std::string boot_o = dir + "/boot.o";
            std::string ld_s = dir + "/link.ld";
            std::string elf = dir + "/kernel.elf";
            check(write_text(boot_s,
                ".section .text.boot, \"ax\"\n.globl _start\n_start:\n"
                "  adrp x0, _stack_top\n  add x0, x0, :lo12:_stack_top\n  mov sp, x0\n"
                "  bl kernel_main\n1: wfi\n  b 1b\n"), "t16b: write boot.S");
            check(write_text(ld_s,
                "ENTRY(_start)\nSECTIONS {\n  . = 0x40080000;\n"
                "  .text : { *(.text.boot) *(.text*) }\n"
                "  .rodata : ALIGN(16) { *(.rodata*) }\n"
                "  .data : ALIGN(16) { *(.data*) }\n"
                "  .bss : ALIGN(16) { *(.bss*) *(COMMON) }\n"
                "  . = ALIGN(16); . += 65536; _stack_top = .;\n}\n"), "t16b: write linker.ld");
            CmdResult asr = run_cmd("/opt/homebrew/bin/aarch64-elf-as " + sh_quote(boot_s) + " -o " + sh_quote(boot_o) + " 2>&1");
            check(asr.exit_code == 0, "t16b: assemble boot.S: " + asr.output);
            CmdResult ldr = run_cmd("/opt/homebrew/bin/aarch64-elf-ld -T " + sh_quote(ld_s) + " " +
                                    sh_quote(boot_o) + " " + sh_quote(k_o) + " -o " + sh_quote(elf) + " 2>&1");
            check(ldr.exit_code == 0, "t16b: link kernel.elf: " + ldr.output);
            if (ldr.exit_code == 0) {
                CmdResult qr = run_cmd("/opt/homebrew/bin/qemu-system-aarch64 -M virt -cpu cortex-a72 -m 128M -nographic -kernel " +
                                       sh_quote(elf) + " 2>&1");
                check(qr.exit_code == 0, "t16b: QEMU exit 0: " + qr.output);
                check(qr.output.find("QEMU_EL1_BOOT_OK") != std::string::npos,
                      "t16b: QEMU EL1 stdout QEMU_EL1_BOOT_OK: " + qr.output);
            }
        }
    }

    // 16c: ELF64 default unsigned char, alias chains, weak/PIC GOT relocations
    {
        const bool have_elf_ld = (access("/opt/homebrew/bin/aarch64-elf-ld", X_OK) == 0);
        const bool have_elf_readelf = (access("/opt/homebrew/bin/aarch64-elf-readelf", X_OK) == 0);
        const bool have_elf_as = (access("/opt/homebrew/bin/aarch64-elf-as", X_OK) == 0);
        const bool have_qemu_sys = (access("/opt/homebrew/bin/qemu-system-aarch64", X_OK) == 0);

        // 16c1: default unsigned char + alias chain a -> b -> f, verified with readelf and QEMU
        std::string abi_c = dir + "/elf64_abi.c";
        std::string abi_o = dir + "/elf64_abi.o";
        check(write_text(abi_c, R"C(
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
#define UART0 ((volatile uint32_t *)0x09000000UL)
int f(int x) { return x + 7; }
extern int a(int) __attribute__((alias("b")));
extern int b(int) __attribute__((alias("f")));
static void kputs(const char *s) { while (*s) *UART0 = (uint32_t)(unsigned char)*s++; }
int char_is_unsigned(void) { char c = (char)-1; return c > 0; }
void kernel_main(void) {
    int fails = 0;
    if (char_is_unsigned() != 1) fails++;
    if (a(5) != 12) fails++;
    if (b(5) != 12) fails++;
    if (f(5) != 12) fails++;
    if (fails == 0) kputs("ELF64_ABI_OK\n"); else kputs("ELF64_ABI_FAIL\n");
    uint64_t psci_off = 0x84000008ULL;
    asm volatile("mov x0, %0\n\thvc #0" : : "r"(psci_off) : "x0", "memory");
}
)C"), "t16c1: write ELF64 ABI/alias source");
        CmdResult ac = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -nostdinc -c " +
                               sh_quote(abi_c) + " -o " + sh_quote(abi_o) + " 2>&1");
        check(ac.exit_code == 0, "t16c1: compile ELF64 default-unsigned-char+alias object: " + ac.output);
        if (ac.exit_code == 0 && have_elf_readelf) {
            CmdResult re = run_cmd("/opt/homebrew/bin/aarch64-elf-readelf -sW " + sh_quote(abi_o) + " 2>&1");
            check(re.exit_code == 0, "t16c1: readelf -s on alias object: " + re.output);
            bool fa = false, fb = false, ff = false;
            std::string va = readelf_func_sym_value(re.output, "a", &fa);
            std::string vb = readelf_func_sym_value(re.output, "b", &fb);
            std::string vf = readelf_func_sym_value(re.output, "f", &ff);
            check(fa && fb && ff, "t16c1: alias chain a -> b -> f all defined FUNC in readelf");
            check(fa && fb && ff && va == vb && vb == vf,
                  "t16c1: alias chain a/b share f address (a=" + va + " b=" + vb + " f=" + vf + ")");
        }
        if (ac.exit_code == 0 && have_elf_ld && have_elf_as && have_qemu_sys) {
            bool lok = false;
            CmdResult qr = elf64_build_and_run_qemu(dir, "abi", { abi_o }, &lok);
            check(lok, "t16c1: link QEMU ELF64 ABI kernel: " + qr.output);
            if (lok) {
                check(qr.exit_code == 0, "t16c1: QEMU exit 0: " + qr.output);
                check(qr.output.find("ELF64_ABI_OK") != std::string::npos,
                      "t16c1: ELF64 default unsigned char + alias chain runtime ELF64_ABI_OK: " + qr.output);
            }
        }

        // 16c2: ELF64 -fPIC object uses GOT and links as shared object
        std::string pic_c = dir + "/elf64_pic.c";
        std::string pic_o = dir + "/elf64_pic.o";
        check(write_text(pic_c, R"C(
extern int ext_var;
extern int ext_arr[4];
int *pic_addr_ext(void) { return &ext_var; }
int pic_read_ext(void) { return ext_var + ext_arr[2]; }
)C"), "t16c2: write ELF64 PIC source");
        CmdResult pc = run_cmd(sh_quote(cli) + " --target=aarch64-elf -fPIC -ffreestanding -nostdinc -c " +
                               sh_quote(pic_c) + " -o " + sh_quote(pic_o) + " 2>&1");
        check(pc.exit_code == 0, "t16c2: compile ELF64 -fPIC object: " + pc.output);
        if (pc.exit_code == 0 && have_elf_readelf) {
            CmdResult rr = run_cmd("/opt/homebrew/bin/aarch64-elf-readelf -rW " + sh_quote(pic_o) + " 2>&1");
            check(rr.exit_code == 0 && rr.output.find("R_AARCH64_ADR_GOT") != std::string::npos,
                  "t16c2: ELF64 -fPIC emits GOT page relocations: " + rr.output);
        }
        if (pc.exit_code == 0 && have_elf_ld) {
            std::string so = dir + "/libpic.so";
            CmdResult sl = run_cmd("/opt/homebrew/bin/aarch64-elf-ld -shared " + sh_quote(pic_o) +
                                   " -o " + sh_quote(so) + " 2>&1");
            check(sl.exit_code == 0, "t16c2: ELF64 -fPIC shared-object link: " + sl.output);
            if (sl.exit_code == 0 && have_elf_readelf) {
                CmdResult hh = run_cmd("/opt/homebrew/bin/aarch64-elf-readelf -h " + sh_quote(so) + " 2>&1");
                check(hh.exit_code == 0 && hh.output.find("DYN (Shared object file)") != std::string::npos,
                      "t16c2: shared object has ELF type DYN: " + hh.output);
            }
        }

        // 16c3: non-PIC ELF64 uses ADDR_SYM for normal undefined refs and GOT for weak undefined refs
        std::string np_c = dir + "/elf64_nonpic.c";
        std::string np_o = dir + "/elf64_nonpic.o";
        check(write_text(np_c, R"C(
extern int normal_ext;
extern int weak_ext __attribute__((weak));
int *addr_normal(void) { return &normal_ext; }
int *addr_weak(void) { return &weak_ext; }
)C"), "t16c3: write ELF64 non-PIC weak source");
        CmdResult nc = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -nostdinc -c " +
                               sh_quote(np_c) + " -o " + sh_quote(np_o) + " 2>&1");
        check(nc.exit_code == 0, "t16c3: compile ELF64 non-PIC weak object: " + nc.output);
        if (nc.exit_code == 0 && have_elf_readelf) {
            CmdResult rr = run_cmd("/opt/homebrew/bin/aarch64-elf-readelf -rW " + sh_quote(np_o) + " 2>&1");
            check(rr.exit_code == 0, "t16c3: readelf -r non-PIC object: " + rr.output);
            auto has_reloc = [&](const std::string& sym, const std::string& type) -> bool {
                size_t pos = 0;
                while (pos < rr.output.size()) {
                    size_t eol = rr.output.find('\n', pos);
                    std::string line = rr.output.substr(pos, (eol == std::string::npos ? rr.output.size() : eol) - pos);
                    pos = (eol == std::string::npos) ? rr.output.size() : eol + 1;
                    if (line.find(sym) != std::string::npos && line.find(type) != std::string::npos) return true;
                }
                return false;
            };
            check(has_reloc("normal_ext", "R_AARCH64_ADR_PRE") && !has_reloc("normal_ext", "GOT"),
                  "t16c3: non-PIC ELF64 normal extern uses ADDR_SYM (ADR_PREL_PG_HI21): " + rr.output);
            check(has_reloc("weak_ext", "R_AARCH64_ADR_GOT"),
                  "t16c3: non-PIC ELF64 weak undefined extern uses GOT: " + rr.output);
        }
    }

    // 16d: ELF64 multi-TU with static helper() via "i"(helper), linked & executed
    {
        const bool have_elf_ld = (access("/opt/homebrew/bin/aarch64-elf-ld", X_OK) == 0);
        const bool have_elf_readelf = (access("/opt/homebrew/bin/aarch64-elf-readelf", X_OK) == 0);
        const bool have_elf_as = (access("/opt/homebrew/bin/aarch64-elf-as", X_OK) == 0);
        const bool have_qemu_sys = (access("/opt/homebrew/bin/qemu-system-aarch64", X_OK) == 0);
        std::string e1_c = dir + "/elf64_mtu1.c";
        std::string e2_c = dir + "/elf64_mtu2.c";
        std::string e1_o = dir + "/elf64_mtu1.o";
        std::string e2_o = dir + "/elf64_mtu2.o";
        check(write_text(e1_c, R"C(
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
#define UART0 ((volatile uint32_t *)0x09000000UL)
static int helper(int x) { return x * 3 + 1; }
int test_call1(int x) {
    int r = 0;
    asm volatile("mov w0, %w[in]\n\tbl %c[fn]\n\tmov %w[out], w0"
                 : [out] "=r"(r) : [in] "r"(x), [fn] "i"(helper)
                 : "x0","x1","x2","x3","x4","x5","x6","x7",
                   "x8","x9","x10","x11","x12","x13","x14","x15","memory");
    return r;
}
int test_call2(int x);
static void kputs(const char *s) { while (*s) *UART0 = (uint32_t)(unsigned char)*s++; }
void kernel_main(void) {
    int fails = 0;
    if (test_call1(7) != 22) fails++;
    if (test_call2(5) != 27) fails++;
    if (fails == 0) kputs("ELF64_MULTITU_ASM_OK\n"); else kputs("ELF64_MULTITU_ASM_FAIL\n");
    uint64_t psci_off = 0x84000008ULL;
    asm volatile("mov x0, %0\n\thvc #0" : : "r"(psci_off) : "x0", "memory");
}
)C"), "t16d: write ELF64 multi-TU tu1");
        check(write_text(e2_c, R"C(
static int helper(int x) { return x * 5 + 2; }
int test_call2(int x) {
    int r = 0;
    asm volatile("mov w0, %w[in]\n\tbl %c[fn]\n\tmov %w[out], w0"
                 : [out] "=r"(r) : [in] "r"(x), [fn] "i"(helper)
                 : "x0","x1","x2","x3","x4","x5","x6","x7",
                   "x8","x9","x10","x11","x12","x13","x14","x15","memory");
    return r;
}
)C"), "t16d: write ELF64 multi-TU tu2");
        CmdResult c1 = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -nostdinc -c " +
                               sh_quote(e1_c) + " -o " + sh_quote(e1_o) + " 2>&1");
        check(c1.exit_code == 0, "t16d: compile ELF64 multi-TU tu1: " + c1.output);
        CmdResult c2 = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -nostdinc -c " +
                               sh_quote(e2_c) + " -o " + sh_quote(e2_o) + " 2>&1");
        check(c2.exit_code == 0, "t16d: compile ELF64 multi-TU tu2: " + c2.output);
        if (c1.exit_code == 0 && c2.exit_code == 0) {
            if (have_elf_readelf) {
                CmdResult r1 = run_cmd("/opt/homebrew/bin/aarch64-elf-readelf -sW " + sh_quote(e1_o) + " 2>&1");
                CmdResult r2 = run_cmd("/opt/homebrew/bin/aarch64-elf-readelf -sW " + sh_quote(e2_o) + " 2>&1");
                check(readelf_sym_line_has(r1.output, "helper", " LOCAL ") &&
                      readelf_sym_line_has(r2.output, "helper", " LOCAL "),
                      "t16d: promoted static helper symbols localized back to LOCAL in ELF64 objects");
                auto has_local_lasm = [](const std::string& out) -> bool {
                    size_t pos = 0;
                    while (pos < out.size()) {
                        size_t eol = out.find('\n', pos);
                        std::string line = out.substr(pos, (eol == std::string::npos ? out.size() : eol) - pos);
                        pos = (eol == std::string::npos) ? out.size() : eol + 1;
                        if (line.find("Lasm_") != std::string::npos &&
                            line.find(" LOCAL ") != std::string::npos) return true;
                    }
                    return false;
                };
                check(has_local_lasm(r1.output) && has_local_lasm(r2.output),
                      "t16d: inline-asm helper Lasm_* symbols localized to LOCAL in ELF64 objects");
            }
            if (have_elf_ld) {
                std::string exe = dir + "/elf64_mtu.elf";
                CmdResult lk = run_cmd("/opt/homebrew/bin/aarch64-elf-ld " + sh_quote(e1_o) + " " +
                                       sh_quote(e2_o) + " -o " + sh_quote(exe) + " 2>&1");
                check(lk.exit_code == 0, "t16d: ELF64 aarch64-elf-ld links two TUs with same static helper: " + lk.output);
                if (have_elf_as && have_qemu_sys) {
                    bool lok = false;
                    CmdResult qr = elf64_build_and_run_qemu(dir, "mtu", { e1_o, e2_o }, &lok);
                    check(lok, "t16d: link QEMU ELF64 multi-TU kernel: " + qr.output);
                    if (lok) {
                        check(qr.exit_code == 0, "t16d: QEMU exit 0: " + qr.output);
                        check(qr.output.find("ELF64_MULTITU_ASM_OK") != std::string::npos,
                              "t16d: ELF64 multi-TU QEMU output ELF64_MULTITU_ASM_OK: " + qr.output);
                    }
                }
            }
        }
    }
    if (g_fail == fails_before) {
        printf("  Test 16: PASS (ARM64 inline asm torture + GPU ELF64 AArch64 + QEMU EL1 kernel boot)\n");
    }
}

static void run_test17_kernel_pillars() {
    printf("\n=== Test 17: Linux 6.12 ARM64 Kernel Pillars (Custom Sections, AAPCS64 va_list, cleanup, register asm) ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";
    const bool have_elf_ld = (access("/opt/homebrew/bin/aarch64-elf-ld", X_OK) == 0);
    const bool have_elf_as = (access("/opt/homebrew/bin/aarch64-elf-as", X_OK) == 0);
    const bool have_elf_readelf = (access("/opt/homebrew/bin/aarch64-elf-readelf", X_OK) == 0);
    const bool have_elf_objdump = (access("/opt/homebrew/bin/aarch64-elf-objdump", X_OK) == 0);
    const bool have_qemu_sys = (access("/opt/homebrew/bin/qemu-system-aarch64", X_OK) == 0);

    // 17a: Native Mach-O test of __attribute__((cleanup(fn))) (incl. scoped_guard for-loop,
    //      pointer-type __free placement, early return, break, continue, stmt-expr)
    //      and local register ... asm("xN") explicit register variables (incl. x0, x1, x19).
    {
        std::string src_c = dir + "/native_pillars.c";
        std::string bin = dir + "/native_pillars";
        check(write_text(src_c, R"C(
#include <stdint.h>

static int cl_log[64];
static int cl_n = 0;
static void rec_int(int *p) { cl_log[cl_n++] = *p; }
static void rec_ptr(int **pp) { if (*pp) cl_log[cl_n++] = **pp + 100; }
static void rec_guard(int *p) { cl_log[cl_n++] = *p + 1000; }

static int test_early_return(void) {
    int a __attribute__((cleanup(rec_int))) = 1;
    __attribute__((__cleanup__(rec_int))) int b = 2;
    {
        int c __attribute__((cleanup(rec_int))) = 3;
        return a + b + c; // must capture 6 BEFORE cleanups run (3, 2, 1)
    }
}

static int test_loops_and_ptr(void) {
    int a __attribute__((cleanup(rec_int))) = 1;
    int sum = 0;
    for (int g __attribute__((cleanup(rec_guard))) = 5, i = 0; i < 4; i++) {
        int lv __attribute__((cleanup(rec_int))) = 10 + i;
        if (i == 1) continue;
        if (i == 2) break;
        sum += lv;
    }
    int v = 77;
    int * __attribute__((__cleanup__(rec_ptr))) p = &v;
    (void)p;
    int se = ({
        int sv __attribute__((cleanup(rec_int))) = 42;
        sv + 8;
    });
    return sum + se; // 10 + 50 = 60
}

static uint64_t test_fixed_regs(uint64_t a, uint64_t b) {
    register uint64_t r0 asm("x0") = a;
    register uint64_t r1 __asm__("x1") = b;
    register uint64_t r19 asm("x19") = 1000;
    asm volatile(
        "add x0, x0, x1\n\t"
        "add x0, x0, x19\n\t"
        "add x19, x19, #7"
        : "+r"(r0), "+r"(r19)
        : "r"(r1)
        : "memory");
    return r0 * 10000ULL + r19;
}

int main(void) {
    cl_n = 0;
    if (test_early_return() != 6) return 1;
    if (cl_n != 3 || cl_log[0] != 3 || cl_log[1] != 2 || cl_log[2] != 1) return 2;

    cl_n = 0;
    if (test_loops_and_ptr() != 60) return 3;
    // Order: iter0 lv(10), iter1 continue lv(11), iter2 break lv(12), for-init g(1005),
    //        stmt-expr sv(42), p(177), a(1)
    if (cl_n != 7 ||
        cl_log[0] != 10 || cl_log[1] != 11 || cl_log[2] != 12 ||
        cl_log[3] != 1005 || cl_log[4] != 42 || cl_log[5] != 177 || cl_log[6] != 1) return 4;

    if (test_fixed_regs(42, 58) != 11001007ULL) return 5;
    return 0;
}
)C"), "t17a: write native_pillars.c");
        CmdResult cr = run_cmd(sh_quote(cli) + " " + sh_quote(src_c) + " -o " + sh_quote(bin) + " 2>&1");
        check(cr.exit_code == 0, "t17a: compile native_pillars.c: " + cr.output);
        if (cr.exit_code == 0) {
            CmdResult rr = run_cmd(sh_quote(bin) + " 2>&1");
            check(rr.exit_code == 0, "t17a: run native_pillars (cleanup LIFO + register asm): exit=" +
                  std::to_string(rr.exit_code) + " " + rr.output);
        }
    }

    // 17b: -mgeneral-regs-only variadic function emits ZERO FP/SIMD instructions
    {
        std::string gro_c = dir + "/gro_va.c";
        std::string gro_o = dir + "/gro_va.o";
        check(write_text(gro_c, R"C(
typedef __builtin_va_list va_list;
int ksum_gro(int n, ...) {
    va_list ap;
    __builtin_va_start(ap, n);
    int s = 0;
    for (int i = 0; i < n; i++) s += __builtin_va_arg(ap, int);
    __builtin_va_end(ap);
    return s;
}
)C"), "t17b: write gro_va.c");
        CmdResult cr = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -nostdinc -mgeneral-regs-only -c " +
                               sh_quote(gro_c) + " -o " + sh_quote(gro_o) + " 2>&1");
        check(cr.exit_code == 0, "t17b: compile -mgeneral-regs-only ELF64 object: " + cr.output);
        if (cr.exit_code == 0 && have_elf_objdump) {
            CmdResult od = run_cmd("/opt/homebrew/bin/aarch64-elf-objdump -d " + sh_quote(gro_o) + " 2>&1");
            check(od.exit_code == 0, "t17b: objdump gro_va.o: " + od.output);
            bool has_fp = false;
            size_t pos = 0;
            while (pos < od.output.size()) {
                size_t eol = od.output.find('\n', pos);
                std::string line = od.output.substr(pos, (eol == std::string::npos ? od.output.size() : eol) - pos);
                pos = (eol == std::string::npos) ? od.output.size() : eol + 1;
                size_t t1 = line.find('\t');
                if (t1 == std::string::npos) continue;
                size_t t2 = line.find('\t', t1 + 1);
                if (t2 == std::string::npos) continue;
                std::string insn = line.substr(t2 + 1);
                auto has_fp_reg = [&](char pfx) -> bool {
                    for (size_t i = 0; i + 1 < insn.size(); i++) {
                        if (insn[i] == pfx && insn[i + 1] >= '0' && insn[i + 1] <= '9') {
                            if (i == 0 || insn[i - 1] == '\t' || insn[i - 1] == ' ' || insn[i - 1] == ',') {
                                return true;
                            }
                        }
                    }
                    return false;
                };
                if (insn.rfind("f", 0) == 0 || insn.find("cvtf") != std::string::npos ||
                    has_fp_reg('d') || has_fp_reg('q') || has_fp_reg('s') || has_fp_reg('v')) {
                    has_fp = true;
                    break;
                }
            }
            check(!has_fp, "t17b: -mgeneral-regs-only variadic prologue emits 0 FP instructions:\n" + od.output);
        }
    }

    // 17c: Full QEMU EL1 ARM64 test combining all 4 pillars + cross-Clang AAPCS64 variadic interop!
    if (have_elf_ld && have_elf_as && have_qemu_sys) {
        std::string gpu_c = dir + "/q17_gpu.c";
        std::string clg_c = dir + "/q17_clang.c";
        std::string gpu_o = dir + "/q17_gpu.o";
        std::string clg_o = dir + "/q17_clang.o";
        std::string boot_s = dir + "/q17_boot.S";
        std::string boot_o = dir + "/q17_boot.o";
        std::string ld_s = dir + "/q17_link.ld";
        std::string elf = dir + "/q17.elf";

        // Clang-compiled peer TU (AAPCS64 reference ABI)
        check(write_text(clg_c, R"C(
#include <stdarg.h>
#include <stdint.h>

typedef struct { int64_t a, b, c, d; } Big4;

int64_t clang_vsum_i64(int n, va_list ap) {
    int64_t s = 0;
    for (int i = 0; i < n; i++) s += va_arg(ap, int64_t);
    return s;
}

int64_t clang_sum_mixed(int n, ...) {
    va_list ap;
    va_start(ap, n);
    int64_t s = 0;
    for (int i = 0; i < n; i++) {
        int64_t iv = va_arg(ap, int64_t);
        double dv = va_arg(ap, double);
        s += iv + (int64_t)(dv * 10.0);
    }
    Big4 b = va_arg(ap, Big4);
    va_end(ap);
    return s + b.a + b.b + b.c + b.d;
}

extern int64_t gpu_sum_mixed(int n, ...);
extern int64_t gpu_vsum_i64(int n, va_list ap);

int64_t clang_calls_gpu_varargs(void) {
    Big4 b = { 100, 200, 300, 400 };
    // 10 pairs -> exceeds x0..x7 AND v0..v7, exercising register save areas + stack spill + indirect Big4!
    return gpu_sum_mixed(10,
        (int64_t)1, 0.5,  (int64_t)2, 1.5,  (int64_t)3, 2.5,  (int64_t)4, 3.5,  (int64_t)5, 4.5,
        (int64_t)6, 5.5,  (int64_t)7, 6.5,  (int64_t)8, 7.5,  (int64_t)9, 8.5,  (int64_t)10, 9.5,
        b);
}

int64_t clang_forwards_valist_to_gpu(int n, ...) {
    va_list ap;
    va_start(ap, n);
    int64_t r = gpu_vsum_i64(n, ap);
    va_end(ap);
    return r;
}
)C"), "t17c: write q17_clang.c");

        // gpucc-metal-compiled kernel TU exercising ALL 4 pillars
        check(write_text(gpu_c, R"C(
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef __builtin_va_list va_list;
#define UART0 ((volatile uint32_t *)0x09000000UL)

typedef struct { int64_t a, b, c, d; } Big4;
typedef int (*initcall_t)(void);

// Pillar 1: Custom ELF64 sections (.init.text, .init.data, concatenated .initcall6.init)
static int init_val __attribute__((section(".init.data"))) = 40;
static int __attribute__((section(".init.text"))) my_driver_init(void) {
    init_val += 2;
    return init_val;
}
static initcall_t __initcall_drv __attribute__((__section__(".initcall" "6" ".init"))) = my_driver_init;

extern initcall_t __initcall_start[];
extern initcall_t __initcall_end[];

// Pillar 2: AAPCS64 variadic functions (called by both gpucc-metal and Clang)
int64_t gpu_vsum_i64(int n, va_list ap) {
    int64_t s = 0;
    for (int i = 0; i < n; i++) s += __builtin_va_arg(ap, int64_t);
    return s;
}

int64_t gpu_sum_mixed(int n, ...) {
    va_list ap, ap2;
    __builtin_va_start(ap, n);
    __builtin_va_copy(ap2, ap);
    int64_t s = 0;
    for (int i = 0; i < n; i++) {
        int64_t iv = __builtin_va_arg(ap, int64_t);
        double dv = __builtin_va_arg(ap, double);
        s += iv + (int64_t)(dv * 10.0);
    }
    Big4 b = __builtin_va_arg(ap, Big4);
    // Verify va_copy preserved the first arg independently
    int64_t first = __builtin_va_arg(ap2, int64_t);
    __builtin_va_end(ap2);
    __builtin_va_end(ap);
    return s + b.a + b.b + b.c + b.d + (first == 1 ? 0 : -99999);
}

extern int64_t clang_vsum_i64(int n, va_list ap);
extern int64_t clang_sum_mixed(int n, ...);
extern int64_t clang_calls_gpu_varargs(void);
extern int64_t clang_forwards_valist_to_gpu(int n, ...);

static int64_t gpu_forwards_valist_to_clang(int n, ...) {
    va_list ap;
    __builtin_va_start(ap, n);
    // Passing va_list by value to Clang must NOT corrupt our local ap (AAPCS64 copy rule!)
    int64_t r1 = clang_vsum_i64(n, ap);
    int64_t r2 = gpu_vsum_i64(n, ap);
    __builtin_va_end(ap);
    return (r1 == r2) ? r1 : -1;
}

// Pillar 3: __attribute__((cleanup(fn)))
static int k_cl_sum = 0;
static void k_cl_fn(int *p) { k_cl_sum = k_cl_sum * 10 + *p; }
static int test_k_cleanup(void) {
    k_cl_sum = 0;
    for (int g __attribute__((cleanup(k_cl_fn))) = 9, i = 0; i < 2; i++) {
        int x __attribute__((cleanup(k_cl_fn))) = i + 1;
        if (i == 1) break;
    }
    return k_cl_sum; // 1 (iter 0), 2 (iter 1 break), 9 (for-init g) -> 129
}

static void kputs(const char *s) { while (*s) *UART0 = (uint32_t)(unsigned char)*s++; }

void kernel_main(void) {
    int fails = 0;
    // 1) Run .initcall6.init table via linker script symbols
    int ic_sum = 0;
    for (initcall_t *fn = __initcall_start; fn < __initcall_end; fn++) {
        ic_sum += (*fn)();
    }
    if (ic_sum != 42 || init_val != 42) fails |= 1;

    // 2) AAPCS64 variadic: expected = sum(1..10)=55 + sum(5,15..95)=500 + (100+200+300+400)=1000 = 1555
    Big4 b = { 100, 200, 300, 400 };
    int64_t g2c = clang_sum_mixed(10,
        (int64_t)1, 0.5,  (int64_t)2, 1.5,  (int64_t)3, 2.5,  (int64_t)4, 3.5,  (int64_t)5, 4.5,
        (int64_t)6, 5.5,  (int64_t)7, 6.5,  (int64_t)8, 7.5,  (int64_t)9, 8.5,  (int64_t)10, 9.5,
        b);
    if (g2c != 1555) fails |= 2;

    int64_t c2g = clang_calls_gpu_varargs();
    if (c2g != 1555) fails |= 4;

    int64_t fwd1 = gpu_forwards_valist_to_clang(10,
        (int64_t)1, (int64_t)2, (int64_t)3, (int64_t)4, (int64_t)5,
        (int64_t)6, (int64_t)7, (int64_t)8, (int64_t)9, (int64_t)10);
    if (fwd1 != 55) fails |= 8;

    int64_t fwd2 = clang_forwards_valist_to_gpu(10,
        (int64_t)10, (int64_t)20, (int64_t)30, (int64_t)40, (int64_t)50,
        (int64_t)60, (int64_t)70, (int64_t)80, (int64_t)90, (int64_t)100);
    if (fwd2 != 550) fails |= 16;

    // 3) cleanup attribute
    if (test_k_cleanup() != 129) fails |= 32;

    if (fails == 0) kputs("QEMU_KERNEL_PILLARS_OK\n");
    else kputs("QEMU_KERNEL_PILLARS_FAIL\n");

    // 4) Pillar 4: Explicit local register variable PSCI SYSTEM_OFF via hvc #0
    register uint64_t r0 asm("x0") = 0x84000008ULL;
    asm volatile("hvc #0" : "+r"(r0) : : "memory");
}
)C"), "t17c: write q17_gpu.c");

        // Boot stub enables CPACR_EL1.FPEN (bits 21:20 = 3) so EL1 FP/SIMD variadic tests run cleanly
        check(write_text(boot_s,
            ".section .text.boot, \"ax\"\n.globl _start\n_start:\n"
            "  mov x0, #(3 << 20)\n  msr cpacr_el1, x0\n  isb\n"
            "  adrp x0, _stack_top\n  add x0, x0, :lo12:_stack_top\n  mov sp, x0\n"
            "  bl kernel_main\n1: wfi\n  b 1b\n"), "t17c: write q17_boot.S");

        check(write_text(ld_s,
            "ENTRY(_start)\nSECTIONS {\n  . = 0x40080000;\n"
            "  .text : { *(.text.boot) *(.text*) *(.init.text) }\n"
            "  .rodata : ALIGN(16) { *(.rodata*) }\n"
            "  .initcall : ALIGN(8) {\n"
            "    __initcall_start = .;\n"
            "    KEEP(*(.initcall6.init))\n"
            "    __initcall_end = .;\n"
            "  }\n"
            "  .data : ALIGN(16) { *(.data*) *(.init.data) }\n"
            "  .bss : ALIGN(16) { *(.bss*) *(COMMON) }\n"
            "  . = ALIGN(16); . += 65536; _stack_top = .;\n}\n"), "t17c: write q17_link.ld");

        CmdResult cg = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -nostdinc -c " +
                               sh_quote(gpu_c) + " -o " + sh_quote(gpu_o) + " 2>&1");
        check(cg.exit_code == 0, "t17c: compile q17_gpu.c: " + cg.output);
        if (cg.exit_code == 0 && have_elf_readelf) {
            CmdResult rs = run_cmd("/opt/homebrew/bin/aarch64-elf-readelf -SW " + sh_quote(gpu_o) + " 2>&1");
            check(rs.output.find(".init.text") != std::string::npos &&
                  rs.output.find(".init.data") != std::string::npos &&
                  rs.output.find(".initcall6.init") != std::string::npos,
                  "t17c: readelf verifies custom sections .init.text/.init.data/.initcall6.init: " + rs.output);
        }

        CmdResult cc = run_cmd("/usr/bin/clang --target=aarch64-linux-gnu -ffreestanding -mstrict-align -O0 -c " +
                               sh_quote(clg_c) + " -o " + sh_quote(clg_o) + " 2>&1");
        check(cc.exit_code == 0, "t17c: compile q17_clang.c with Apple Clang --target=aarch64-linux-gnu: " + cc.output);

        CmdResult ca = run_cmd("/opt/homebrew/bin/aarch64-elf-as " + sh_quote(boot_s) + " -o " + sh_quote(boot_o) + " 2>&1");
        check(ca.exit_code == 0, "t17c: assemble q17_boot.S: " + ca.output);

        if (cg.exit_code == 0 && cc.exit_code == 0 && ca.exit_code == 0) {
            CmdResult lk = run_cmd("/opt/homebrew/bin/aarch64-elf-ld -T " + sh_quote(ld_s) + " " +
                                   sh_quote(boot_o) + " " + sh_quote(gpu_o) + " " + sh_quote(clg_o) +
                                   " -o " + sh_quote(elf) + " 2>&1");
            check(lk.exit_code == 0, "t17c: link QEMU kernel with custom initcall sections + cross-Clang objects: " + lk.output);
            if (lk.exit_code == 0) {
                CmdResult qr = run_cmd("python3 -c 'import subprocess,sys; p=subprocess.run(sys.argv[1:],timeout=15); sys.exit(p.returncode)' "
                                       "/opt/homebrew/bin/qemu-system-aarch64 -M virt -cpu cortex-a72 -m 128M -nographic -kernel " +
                                       sh_quote(elf) + " 2>&1");
                check(qr.exit_code == 0, "t17c: QEMU exit 0 (PSCI hvc via register asm(\"x0\")): " + qr.output);
                check(qr.output.find("QEMU_KERNEL_PILLARS_OK") != std::string::npos,
                      "t17c: QEMU output QEMU_KERNEL_PILLARS_OK: " + qr.output);
            }
        }
    }

    if (g_fail == fails_before) {
        printf("  Test 17: PASS (ELF64 custom sections + AAPCS64 va_list/cross-Clang + -mgeneral-regs-only + cleanup + register asm)\n");
    }
}

// ============================================================
// Test 18: CPU UMA Tier 2C (Pass 1 + Pass 2 + Decl) vs GPU Pass 1+2+Decl parity
// ============================================================
static void run_test18_uma_parity() {
    printf("\n=== Test 18: CPU UMA Tier 2C (Pass 1+2+Decl) vs GPU Pass 1+2+Decl parity ===\n");
    int fails_before = g_fail;
    std::string wd = make_work_dir();
    std::string src = std::string(GPUCC_REPO_DIR) + "/tests/c99_torture.c";

    auto compile_obj = [&](const char* tag, std::vector<uint8_t>& out_bytes,
                           GpuccProfile& out_prof, std::string& out_err) -> bool {
        GpuccCompileOptions opts;
        opts.input_files = { src };
        opts.include_dirs = default_inc_dirs();
        opts.compile_only = true;
        MetalMachoOutput mo;
        out_err.clear();
        bool ok = gpucc_compile_metal(opts, mo, &out_prof, &out_err);
        if (!ok) return false;
        std::string obj = wd + "/" + tag + ".o";
        if (!write_macho_file(mo, 0, obj)) { out_err = "write_macho_file failed"; return false; }
        FILE* f = fopen(obj.c_str(), "rb");
        if (!f) { out_err = "open obj failed"; return false; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        out_bytes.resize((size_t)(sz > 0 ? sz : 0));
        bool rd_ok = true;
        if (sz > 0) {
            size_t got = fread(out_bytes.data(), 1, (size_t)sz, f);
            if (got != (size_t)sz) rd_ok = false;
        }
        fclose(f);
        if (!rd_ok) { out_err = "short read"; return false; }
        return true;
    };

    // Default CPU UMA Tier 2C mode (CPU Pass 1 + CPU Pass 2 + CPU Decl).
    unsetenv("GPUCC_GPU_P1");
    unsetenv("GPUCC_GPU_P2");
    unsetenv("GPUCC_GPU_DECL");
    std::vector<uint8_t> obj_cpu;
    GpuccProfile prof_cpu;
    std::string err_cpu;
    bool ok_cpu = compile_obj("t18_cpu", obj_cpu, prof_cpu, err_cpu);
    check(ok_cpu, "t18: CPU UMA compile ok: " + err_cpu);

    // GPU fallback mode (GPU Pass 1 + GPU Pass 2 + GPU Decl).
    setenv("GPUCC_GPU_P1", "1", 1);
    setenv("GPUCC_GPU_P2", "1", 1);
    setenv("GPUCC_GPU_DECL", "1", 1);
    std::vector<uint8_t> obj_gpu;
    GpuccProfile prof_gpu;
    std::string err_gpu;
    bool ok_gpu = compile_obj("t18_gpu", obj_gpu, prof_gpu, err_gpu);
    unsetenv("GPUCC_GPU_P1");
    unsetenv("GPUCC_GPU_P2");
    unsetenv("GPUCC_GPU_DECL");
    check(ok_gpu, "t18: GPU P1+P2+Decl compile ok: " + err_gpu);

    if (ok_cpu && ok_gpu) {
        check(!obj_cpu.empty() && obj_cpu.size() == obj_gpu.size(),
              "t18: object sizes identical (cpu=" + std::to_string(obj_cpu.size()) +
              " gpu=" + std::to_string(obj_gpu.size()) + ")");
        check(obj_cpu == obj_gpu, "t18: CPU UMA .o byte-identical to GPU P1+P2+Decl .o");
        printf("  [t18] obj bytes=%zu | CPU p1=%.2fms p2=%.2fms decl_wall=%.2fms | GPU p1=%.2fms p2=%.2fms decl_wall=%.2fms\n",
               obj_cpu.size(), prof_cpu.pp_pass1_ms, prof_cpu.pp_pass2_ms, prof_cpu.decl_wall_ms,
               prof_gpu.pp_pass1_ms, prof_gpu.pp_pass2_ms, prof_gpu.decl_wall_ms);
    }

    // Link and run both objects natively (must print 39 PASSED, 0 FAILED).
    for (int mode = 0; mode < 2; mode++) {
        std::string tag = (mode == 0) ? "cpu" : "gpu";
        std::string obj = wd + "/t18_" + tag + ".o";
        std::string exe = wd + "/t18_" + tag + "_exe";
        CmdResult link = run_cmd("/usr/bin/clang -arch arm64 " + sh_quote(obj) + " -o " +
                                 sh_quote(exe) + " 2>&1");
        check(link.exit_code == 0, "t18: link " + tag + " obj: " + link.output);
        if (link.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t18: native run " + tag + " exit 0: " + run.output);
            check(run.output.find("39 PASSED, 0 FAILED") != std::string::npos,
                  "t18: " + tag + " native 39 PASSED, 0 FAILED");
        }
    }
    if (g_fail == fails_before) {
        printf("  Test 18: PASS (Tier 2C CPU UMA vs GPU Pass 1+2+Decl byte-identical, 39 PASSED 0 FAILED)\n");
    }
}


// ============================================================
// Test 19: Linux 6.12.6 ARM64 remaining-gap codegen regressions
// (native Mach-O execution + ELF64 QEMU boot)
// ============================================================
static void run_test19_linux_arm64_codegen_gaps() {
    printf("\n=== Test 19: Linux 6.12.6 ARM64 Remaining-Gap Codegen Regressions ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";

    // ---- Native Mach-O execution: all codegen features ----
    {
        std::string src = dir + "/t19_reg.c";
        std::string exe = dir + "/t19_reg";
        check(write_text(src, R"C(
#include <stdio.h>
#include <string.h>

struct Link { struct Link *next; struct Link *prev; };

// Function-local static struct with self-references using &(s).f,
// &((s).f) and &(s.f) patterns (B1).
static int local_static_self_test(void) {
  struct LNode { struct Link a; struct Link b; int v; };
  static struct LNode n = {
    .a = { .next = &(n).a, .prev = &((n).a) },
    .b = { .next = &(n.b), .prev = &(n).b },
    .v = 11
  };
  return n.a.next == &n.a && n.a.prev == &n.a &&
         n.b.next == &n.b && n.b.prev == &n.b && n.v == 11;
}

// Function-local static array with range designator + __builtin_constant_p
// designator index (B6).
static int local_mn_test(void) {
  static const char mnemonics[8][3] = {
    [0 ... 7] = "??",
    [__builtin_constant_p(1) ? 2 : 0] = "ok",
    [3] = "rd",
  };
  if (mnemonics[0][0] != '?' || mnemonics[0][2] != 0 || mnemonics[7][0] != '?') return 1;
  if (mnemonics[2][0] != 'o' || mnemonics[2][1] != 'k' || mnemonics[2][2] != 0) return 2;
  if (mnemonics[3][0] != 'r' || mnemonics[3][1] != 'd') return 3;
  return 0;
}

// ARM64 "Q" / "=Q" / typeof((p)) + sizeof(*__ai_ptr) (B2).
static unsigned int q_test(unsigned int *p, unsigned int v) {
  typeof((p)) __ai_ptr = (p);
  unsigned int old = 0;
  asm volatile ("ldar %w0, %1" : "=r"(old) : "Q" (*__ai_ptr) : "memory");
  asm volatile ("stlr %w1, %0" : "=Q" (*__ai_ptr) : "r"(v) : "memory");
  unsigned int cur = 0;
  asm volatile ("ldar %w0, %1" : "=r"(cur) : "Q" (*__ai_ptr) : "memory");
  return old + cur;
}
static unsigned int ai_ptr_sizeof(unsigned int *p) {
  typeof((p)) __ai_ptr = (p);
  return (unsigned int)sizeof(*__ai_ptr);
}

// __builtin_offsetof with typeof(*p) and runtime [i] designators (B3).
struct Off { char c; int arr[4]; };
struct Off2 { int head; struct Off inner; };
static int off_test(struct Off *p, int i) {
  int a = (int)__builtin_offsetof(typeof(*p), arr);
  int b = (int)__builtin_offsetof(struct Off, arr[i]);
  int c = (int)__builtin_offsetof(struct Off2, inner.arr[i]);
  return a + b + c;
}

// Local variable shadowing a global typedef (B4).
typedef unsigned int phandle;
static int shadow_test(void) {
  int phandle = 1;
  int z = (phandle = 7);
  while ((phandle = phandle - 1)) z += 10;
  return z + phandle;
}

// ARRAY_SIZE expression with __must_be_array in local array size (B5).
struct A { int x; };
static struct A garr[4];
static int array_size_test(void) {
  unsigned long p[(sizeof(garr) / sizeof((garr)[0]) + ((int)(sizeof(struct { int:(-!!(__builtin_types_compatible_p(typeof((garr)), typeof(&(garr)[0])))); })))) / sizeof(unsigned long) + 1] = {0};
  p[0] = 5;
  return (int)(sizeof(p) / sizeof(p[0])) + (int)p[0];
}

// Trailing __attribute__ after array [0] in local struct/variable (B7).
struct FZ { int n; char type[0] __attribute__((aligned(1))); };
static int attrs_test(void) {
  struct LocalFZ { int n; int type[0] __attribute__((aligned(1))); } lf;
  int arr[4] __attribute__((aligned(8))) = {1,2,3,4};
  lf.n = 3;
  return lf.n + arr[0] + arr[3] + (int)sizeof(struct FZ);
}

// Global compound literals &(struct){...} and (const char * const []){...} (A5).
struct Ftr { int id; const char *name; };
struct Reg { const struct Ftr *reg; const char * const *names; };
static struct Reg r = {
  .reg = &(struct Ftr){ .id = 3, .name = "abc" },
  .names = (const char * const []){ "LEN0033", (void *)0 },
};

int main(void) {
  int fails = 0;
  if (!local_static_self_test()) fails++;
  if (local_mn_test() != 0) fails++;
  if (shadow_test() != 67) fails++;
  { struct Off o;
    if (off_test(&o, 2) != 4 + (4 + 8) + (8 + 8)) fails++;
  }
  if (array_size_test() != 6) fails++;
  if (attrs_test() != 3 + 1 + 4 + 4) fails++;
  if (r.reg->id != 3 || strcmp(r.reg->name, "abc") != 0) fails++;
  if (strcmp(r.names[0], "LEN0033") != 0 || r.names[1] != 0) fails++;
  { unsigned int x = 55; if (q_test(&x, 77) != 55 + 77 || x != 77) fails++; }
  if (ai_ptr_sizeof(&(unsigned int){1}) != 4) fails++;
  printf("REG_CODEGEN fails=%d\n", fails);
  return fails != 0;
}
)C"), "t19: write native regression source");
        CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(src) + " -o " + sh_quote(exe) + " 2>&1");
        check(comp.exit_code == 0, "t19: native compile/link ok: " + comp.output);
        if (comp.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t19: native run exit 0: " + run.output);
            check(run.output.find("REG_CODEGEN fails=0") != std::string::npos,
                  "t19: native run output REG_CODEGEN fails=0: " + run.output);
        }
    }

    // ---- ELF64 kernel boot (QEMU when tools available) ----
    {
        std::string k_c = dir + "/t19_elf64.c";
        std::string k_o = dir + "/t19_elf64.o";
        check(write_text(k_c, R"C(
typedef unsigned int uint32_t;
typedef unsigned char uint8_t;
typedef unsigned long long uint64_t;
#define UART0 ((volatile uint32_t *)0x09000000UL)
static void kputs(const char *s) { while (*s) *UART0 = (uint32_t)(uint8_t)*s++; }
struct Link { struct Link *next; struct Link *prev; };
struct LNode { struct Link a; struct Link b; int v; };
static int local_self_ok(void) {
  static struct LNode n = {
    .a = { .next = &(n).a, .prev = &((n).a) },
    .b = { .next = &(n.b), .prev = &(n).b },
    .v = 11
  };
  return n.a.next == &n.a && n.a.prev == &n.a &&
         n.b.next == &n.b && n.b.prev == &n.b && n.v == 11;
}
static int local_mn_ok(void) {
  static const char m[8][3] = {
    [0 ... 7] = "??",
    [__builtin_constant_p(1) ? 2 : 0] = "ok",
    [3] = "rd",
  };
  return m[0][0] == '?' && m[0][2] == 0 && m[7][0] == '?' &&
         m[2][0] == 'o' && m[2][1] == 'k' && m[2][2] == 0 &&
         m[3][0] == 'r' && m[3][1] == 'd';
}
struct Off { char c; int arr[4]; };
static uint32_t offdyn(int i) { return (uint32_t)__builtin_offsetof(struct Off, arr[i]); }
static uint32_t qload(uint32_t *p) {
  typeof((p)) __ai_ptr = (p);
  uint32_t old = 0;
  asm volatile("ldar %w0, %1" : "=r"(old) : "Q" (*__ai_ptr) : "memory");
  return old + (uint32_t)sizeof(*__ai_ptr);
}
void kernel_main(void) {
  int fails = 0;
  if (!local_self_ok()) fails++;
  if (!local_mn_ok()) fails++;
  if (offdyn(2) != 12u) fails++;
  uint32_t w = 0x50u;
  if (qload(&w) != 0x50u + 4u) fails++;
  if (fails == 0) kputs("ELF64_GAPS_OK\n");
  else kputs("ELF64_GAPS_FAIL\n");
  uint64_t psci_off = 0x84000008ULL;
  asm volatile("mov x0, %0\n\thvc #0" : : "r"(psci_off) : "x0", "memory");
}
)C"), "t19: write ELF64 kernel source");
        CmdResult kc = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -mgeneral-regs-only -c " +
                               sh_quote(k_c) + " -o " + sh_quote(k_o) + " 2>&1");
        check(kc.exit_code == 0, "t19: compile ELF64 kernel object ok: " + kc.output);
        if (kc.exit_code == 0) {
            CmdResult fi = run_cmd("file " + sh_quote(k_o) + " 2>&1");
            check(fi.output.find("ELF 64-bit LSB relocatable, ARM aarch64") != std::string::npos,
                  "t19: ELF64 AArch64 object verified: " + fi.output);
            bool have_qemu = (access("/opt/homebrew/bin/qemu-system-aarch64", X_OK) == 0 &&
                              access("/opt/homebrew/bin/aarch64-elf-ld", X_OK) == 0 &&
                              access("/opt/homebrew/bin/aarch64-elf-as", X_OK) == 0);
            if (have_qemu) {
                std::string boot_s = dir + "/t19_boot.S";
                std::string boot_o = dir + "/t19_boot.o";
                std::string ld_s = dir + "/t19_link.ld";
                std::string elf = dir + "/t19.elf";
                check(write_text(boot_s,
                    ".section .text.boot, \"ax\"\n.globl _start\n_start:\n"
                    "  adrp x0, _stack_top\n  add x0, x0, :lo12:_stack_top\n  mov sp, x0\n"
                    "  bl kernel_main\n1: wfi\n  b 1b\n"), "t19: write boot.S");
                check(write_text(ld_s,
                    "ENTRY(_start)\nSECTIONS {\n  . = 0x40080000;\n"
                    "  .text : { *(.text.boot) *(.text*) }\n"
                    "  .rodata : ALIGN(16) { *(.rodata*) }\n"
                    "  .data : ALIGN(16) { *(.data*) }\n"
                    "  .bss : ALIGN(16) { *(.bss*) *(COMMON) }\n"
                    "  . = ALIGN(16); . += 65536; _stack_top = .;\n}\n"), "t19: write linker.ld");
                CmdResult asr = run_cmd("/opt/homebrew/bin/aarch64-elf-as " + sh_quote(boot_s) +
                                        " -o " + sh_quote(boot_o) + " 2>&1");
                check(asr.exit_code == 0, "t19: assemble boot.S: " + asr.output);
                CmdResult ldr = run_cmd("/opt/homebrew/bin/aarch64-elf-ld -T " + sh_quote(ld_s) + " " +
                                        sh_quote(boot_o) + " " + sh_quote(k_o) + " -o " + sh_quote(elf) + " 2>&1");
                check(ldr.exit_code == 0, "t19: link ELF64 kernel: " + ldr.output);
                if (ldr.exit_code == 0) {
                    CmdResult qr = run_cmd("/opt/homebrew/bin/qemu-system-aarch64 -M virt -cpu cortex-a72 -m 128M -nographic -kernel " +
                                           sh_quote(elf) + " 2>&1");
                    check(qr.exit_code == 0, "t19: QEMU exit 0: " + qr.output);
                    check(qr.output.find("ELF64_GAPS_OK") != std::string::npos,
                          "t19: QEMU ELF64 runtime output ELF64_GAPS_OK: " + qr.output);
                }
            }
        }
    }
    if (g_fail == fails_before) {
        printf("  Test 19: PASS (native Mach-O + ELF64 QEMU runtime)\n");
    }
}


// ============================================================
// Test 20: Linux 6.12.6 KUnit compiler bugfixes
// ============================================================
static void run_test20_linux_kunit_bugfixes() {
    printf("\n=== Test 20: Linux 6.12.6 KUnit Bugfixes (typeof/object_size/i128/enum + 4 compile gaps) ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";

    // ---- Native Mach-O execution of all 5 runtime fixes + compile gaps ----
    {
        std::string src = dir + "/t20_reg.c";
        std::string exe = dir + "/t20_reg";
        check(write_text(src, R"C(
#include <stdio.h>
#include <string.h>

typedef unsigned char u8;
typedef unsigned long long u64;
typedef unsigned __int128 u128;
typedef __int128 i128;

#define GENMASK_INPUT_CHECK(h, l) 0
#define __GENMASK(h, l) (((~0UL) - (1UL << (l)) + 1) & (~0UL >> (64 - 1 - (h))))
#define GENMASK(h, l) (GENMASK_INPUT_CHECK(h, l) + __GENMASK(h, l))
#define __GENMASK_ULL(h, l) (((~0ULL) - (1ULL << (l)) + 1) & (~0ULL >> (64 - 1 - (h))))
#define GENMASK_ULL(h, l) (GENMASK_INPUT_CHECK(h, l) + __GENMASK_ULL(h, l))
#define __GENMASK_U128(h, l) ((((unsigned __int128)1) << (h)) << 1) - (((unsigned __int128)1) << (l))
#define GENMASK_U128(h, l) (GENMASK_INPUT_CHECK(h, l) + __GENMASK_U128(h, l))

#define __aligned(x) __attribute__((aligned(x)))
#define PRAGMA_STMT _Pragma("GCC diagnostic push"); _Pragma("GCC diagnostic pop");
PRAGMA_STMT

struct TS { int m; int x; };
struct Wrap { unsigned long c1; unsigned char arr[8]; unsigned long c2; };

enum unsigned_enum { UNSIGNED_ENUM_ZERO = 0, UNSIGNED_ENUM_ONE = 1, UNSIGNED_ENUM_MAX = 0xffffffffU };
enum signed_enum { SIGNED_ENUM_NEG = -1, SIGNED_ENUM_ZERO = 0 };
enum big_unsigned_enum { BIG_U = 0x100000000ULL };
enum big_signed_enum { BIG_S = -2147483649LL };
enum string_size_units { STRING_UNITS_2, STRING_UNITS_10 };

static int typeof_tests(void) {
  typeof(GENMASK(31, 0)) g = GENMASK(31, 0);
  typeof(GENMASK_ULL(39, 21)) h = GENMASK_ULL(39, 21);
  struct TS s;
  s.m = 7; s.x = 0;
  typeof(({ typeof(&s.m) p = &s.m; p ? ({ void *m = p; (struct TS *)((char *)m - __builtin_offsetof(struct TS, m)); }) : ((void *)0); })) q = &s;
  return sizeof(g) == 8 && (u64)g == 0xffffffffULL &&
         sizeof(h) == 8 && (u64)h == 0x000000ffffe00000ULL &&
         sizeof(q) == 8 && q == &s && (unsigned long)q > 0xffffffffUL;
}

static int object_size_tests(void) {
  char dest[8];
  char arr[10];
  struct Wrap wrap;
  int a = (int)__builtin_object_size(dest, 1);
  int b = (int)__builtin_object_size(wrap.arr, 1);
  int c = (int)__builtin_object_size(wrap.arr, 0);
  int d = (int)__builtin_object_size(&arr[2], 1);
  int e = (int)__builtin_object_size(arr + 2, 1);
  int f = (int)__builtin_object_size(&wrap.arr[2], 1);
  int g = (int)__builtin_object_size(wrap.arr + 2, 1);
  int h = (int)__builtin_object_size("hello", 1);
  int i = __builtin_constant_p(__builtin_object_size(dest, 1));
  const unsigned long clen = __builtin_object_size(dest, 1);
  int j = __builtin_constant_p(clen);
  int k = (int)__builtin_dynamic_object_size(dest, 1);
  return a == 8 && b == 8 && c == 16 && d == 8 && e == 8 && f == 6 && g == 6 &&
         h == 6 && i == 1 && clen == 8 && j == 1 && k == 8;
}

static u64 accumulate(u64 sum, u64 data) {
  u128 tmp = (u128)sum + data;
  return (u64)(tmp + (tmp >> 64));
}
static u128 fold_u128(u128 a) { return a + ((a >> 64) | (a << 64)); }
static u128 mul_u128(u128 a, u128 b) { return a * b; }
static u128 add_u128(u128 a, u128 b) { return a + b; }
static u128 sub_u128(u128 a, u128 b) { return a - b; }
static u128 shl_u128(u128 a, int s) { return a << s; }
static u128 shr_u128(u128 a, int s) { return a >> s; }
static i128 sshr_i128(i128 a, int s) { return a >> s; }
static int cmp_u128(u128 a, u128 b) {
  return (a < b) + (a <= b) * 2 + (a > b) * 4 + (a >= b) * 8 + (a == b) * 16 + (a != b) * 32;
}
static u128 many_args(u64 a0, u64 a1, u64 a2, u64 a3, u64 a4, u64 a5, u64 a6, u64 a7,
                      u128 x, u128 y) {
  return x + y + a0 + a7 + (u128)a1 + (u128)a2 + (u128)a3 + (u128)a4 + (u128)a5 + (u128)a6;
}
static u128 odd_pair(u64 a, u128 x) { return x + (u128)a; }

static int int128_tests(void) {
  u64 acc = accumulate(0xffffffffffffffffULL, 1ULL);
  u128 g64 = GENMASK_U128(64, 0);
  u128 g126 = GENMASK_U128(127, 126);
  u128 g127 = GENMASK_U128(127, 0);
  u128 in = ((u128)0x123456789abcdef0ULL << 64) | 0x0fedcba987654321ULL;
  u128 fd = fold_u128(in);
  u128 ma = ((u128)0x123456789abcdef0ULL << 64) | 0xfedcba9876543210ULL;
  u128 mb = ((u128)0x0f0f0f0f0f0f0f0fULL << 64) | 0x1111222233334444ULL;
  u128 mp = mul_u128(ma, mb);
  u128 sh1 = shl_u128(((u128)1 << 64) | 3, 70);
  u128 sh2 = shr_u128(((u128)0x8000000000000000ULL << 64) | 5, 65);
  i128 ss = sshr_i128(-((i128)1 << 100), 65);
  u128 ad = add_u128(~(u128)0, 2);
  u128 sb = sub_u128(0, 1);
  u128 many = many_args(1, 2, 3, 4, 5, 6, 7, 8,
                        ((u128)0x1111111111111111ULL << 64) | 0x2222222222222222ULL,
                        ((u128)0x3333333333333333ULL << 64) | 0x4444444444444444ULL);
  u128 odd = odd_pair(0x55, ((u128)0x6666666666666666ULL << 64) | 0x7777777777777777ULL);
  int c1 = cmp_u128(1, 2);
  int c2 = cmp_u128(((u128)1 << 64), 2);
  int c3 = cmp_u128(2, ((u128)1 << 64));
  int c4 = cmp_u128(7, 7);
  return acc == 1 &&
         (u64)g64 == 0xffffffffffffffffULL && (u64)(g64 >> 64) == 1ULL &&
         (u64)(g126 >> 126) == 3ULL &&
         (u64)g127 == 0xffffffffffffffffULL && (u64)(g127 >> 64) == 0xffffffffffffffffULL &&
         (u64)(fd >> 64) == 0x2222222222222211ULL && (u64)fd == 0x2222222222222211ULL &&
         (u64)(mp >> 64) == 0xe7e242c11d0e54adULL && (u64)mp == 0x29092eccf4d98c40ULL &&
         (u64)(sh1 >> 70) == 3ULL &&
         (u64)sh2 == 0x4000000000000000ULL &&
         ((u64)((u128)ss >> 64) == 0xffffffffffffffffULL && (u64)ss == 0xfffffff800000000ULL) &&
         (u64)ad == 1ULL && (u64)(ad >> 64) == 0ULL &&
         (u64)sb == 0xffffffffffffffffULL && (u64)(sb >> 64) == 0xffffffffffffffffULL &&
         (u64)(many >> 64) == 0x4444444444444444ULL &&
         (u64)many == 0x666666666666668aULL &&
         (u64)(odd >> 64) == 0x6666666666666666ULL && (u64)odd == 0x7777777777777777ULL + 0x55ULL &&
         c1 == 35 && c2 == 44 && c3 == 35 && c4 == 26;
}

static int enum_tests(void) {
  int a = ((enum unsigned_enum)(-1)) < (enum unsigned_enum)1;
  int b = ((enum signed_enum)(-1)) < (enum signed_enum)1;
  int c = ((enum big_unsigned_enum)(-1)) < (enum big_unsigned_enum)1;
  int d = ((enum big_signed_enum)(-1)) < (enum big_signed_enum)1;
  return a == 0 && b == 1 && c == 0 && d == 1 &&
         sizeof(enum unsigned_enum) == 4 && sizeof(enum signed_enum) == 4 &&
         sizeof(enum big_unsigned_enum) == 8 && sizeof(enum big_signed_enum) == 8;
}

static int compile_gap_tests(void) {
  u8 in[64] __aligned(16);
  in[0] = 3;
  if (in[0] != 3 || (((unsigned long)&in[0]) & 15UL) != 0UL) return 0;
  struct { enum string_size_units units; const char *cut; } tests[] = {
    { STRING_UNITS_10, "B" },
    { STRING_UNITS_2, "K" },
  };
  if (tests[0].units != STRING_UNITS_10 || tests[0].cut[0] != 'B' ||
      tests[1].units != STRING_UNITS_2 || tests[1].cut[0] != 'K') return 0;
  PRAGMA_STMT
  int x = 1;
  PRAGMA_STMT
  return x == 1;
}

int main(void) {
  int f = 0;
  if (!typeof_tests()) f++;
  if (!object_size_tests()) f++;
  if (!int128_tests()) f++;
  if (!enum_tests()) f++;
  if (!compile_gap_tests()) f++;
  printf("TEST20 fails=%d\n", f);
  return f != 0;
}
)C"), "t20: write native regression source");
        CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(src) + " -o " + sh_quote(exe) + " 2>&1");
        check(comp.exit_code == 0, "t20: native compile/link ok: " + comp.output);
        if (comp.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t20: native run exit 0: " + run.output);
            check(run.output.find("TEST20 fails=0") != std::string::npos,
                  "t20: native run output TEST20 fails=0: " + run.output);
        }
    }

    // ---- >4096 labels (CG_OVF_LABELS / lib/overflow_kunit.c) ----
    {
        std::string src = dir + "/t20_labels.c";
        std::string exe = dir + "/t20_labels";
        std::string body =
            "extern int printf(const char*, ...);\n"
            "static int many(int y) { int x = 0;\n";
        for (int i = 0; i < 2500; i++) {
            body += "if (x == y + " + std::to_string(i) + ") x++;\n";
        }
        body += "return x; }\n"
                "int main(void) { int v = many(3); printf(\"labels=%d\\n\", v); return v != 0; }\n";
        check(write_text(src, body), "t20: write >4096-label source");
        CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(src) + " -o " + sh_quote(exe) + " 2>&1");
        check(comp.exit_code == 0, "t20: >4096-label native compile ok: " + comp.output);
        if (comp.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0 && run.output.find("labels=0") != std::string::npos,
                  "t20: >4096-label native run: " + run.output);
        }
        std::string lbl_o = dir + "/t20_labels_elf64.o";
        CmdResult lelf = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -mgeneral-regs-only -c " +
                                 sh_quote(src) + " -o " + sh_quote(lbl_o) + " 2>&1");
        check(lelf.exit_code == 0, "t20: >4096-label ELF64 compile ok: " + lelf.output);
    }

    // ---- ELF64 compile check + optional QEMU runtime of all fixes ----
    {
        std::string k_c = dir + "/t20_elf64.c";
        std::string k_o = dir + "/t20_elf64.o";
        check(write_text(k_c, R"C(
typedef unsigned int uint32_t;
typedef unsigned char uint8_t;
typedef unsigned long long u64;
typedef unsigned __int128 u128;
typedef __int128 i128;
typedef unsigned char u8;
#define UART0 ((volatile uint32_t *)0x09000000UL)
static void kputs(const char *s) { while (*s) *UART0 = (uint32_t)(uint8_t)*s++; }

#define GENMASK_INPUT_CHECK(h, l) 0
#define __GENMASK(h, l) (((~0UL) - (1UL << (l)) + 1) & (~0UL >> (64 - 1 - (h))))
#define GENMASK(h, l) (GENMASK_INPUT_CHECK(h, l) + __GENMASK(h, l))
#define __GENMASK_ULL(h, l) (((~0ULL) - (1ULL << (l)) + 1) & (~0ULL >> (64 - 1 - (h))))
#define GENMASK_ULL(h, l) (GENMASK_INPUT_CHECK(h, l) + __GENMASK_ULL(h, l))
#define __GENMASK_U128(h, l) ((((unsigned __int128)1) << (h)) << 1) - (((unsigned __int128)1) << (l))
#define GENMASK_U128(h, l) (GENMASK_INPUT_CHECK(h, l) + __GENMASK_U128(h, l))
#define __aligned(x) __attribute__((aligned(x)))
#define PRAGMA_STMT _Pragma("GCC diagnostic push"); _Pragma("GCC diagnostic pop");
PRAGMA_STMT

struct TS { int m; int x; };
struct Wrap { unsigned long c1; unsigned char arr[8]; unsigned long c2; };
enum unsigned_enum { UNSIGNED_ENUM_ZERO = 0, UNSIGNED_ENUM_ONE = 1 };
enum signed_enum { SIGNED_ENUM_NEG = -1, SIGNED_ENUM_ZERO = 0 };
enum string_size_units { STRING_UNITS_2, STRING_UNITS_10 };

static u64 accumulate(u64 sum, u64 data) { u128 tmp = (u128)sum + data; return (u64)(tmp + (tmp >> 64)); }
static u128 fold_u128(u128 a) { return a + ((a >> 64) | (a << 64)); }
static u128 mul_u128(u128 a, u128 b) { return a * b; }
static u128 shl_u128(u128 a, int s) { return a << s; }
static u128 shr_u128(u128 a, int s) { return a >> s; }
static i128 sshr_i128(i128 a, int s) { return a >> s; }
static int cmpu(u128 a, u128 b) { return (a < b) + (a <= b)*2 + (a > b)*4 + (a >= b)*8 + (a == b)*16 + (a != b)*32; }
static u128 many_args(u64 a0, u64 a1, u64 a2, u64 a3, u64 a4, u64 a5, u64 a6, u64 a7, u128 x, u128 y) {
  return x + y + a0 + a7 + (u128)a1 + (u128)a2 + (u128)a3 + (u128)a4 + (u128)a5 + (u128)a6;
}
static u128 odd_pair(u64 a, u128 x) { return x + (u128)a; }

static int tests(void) {
  int fails = 0;
  typeof(GENMASK(31, 0)) g = GENMASK(31, 0);
  typeof(GENMASK_ULL(39, 21)) h = GENMASK_ULL(39, 21);
  struct TS s; s.m = 7; s.x = 0;
  typeof(({ typeof(&s.m) p = &s.m; p ? ({ void *m = p; (struct TS *)((char *)m - __builtin_offsetof(struct TS, m)); }) : ((void *)0); })) q = &s;
  if (!(sizeof(g) == 8 && (u64)g == 0xffffffffULL && sizeof(h) == 8 &&
        (u64)h == 0x000000ffffe00000ULL && q == &s)) fails++;
  char dest[8]; char arr[10]; struct Wrap wrap;
  if ((int)__builtin_object_size(dest, 1) != 8) fails++;
  if ((int)__builtin_object_size(wrap.arr, 1) != 8) fails++;
  if ((int)__builtin_object_size(wrap.arr, 0) != 16) fails++;
  if ((int)__builtin_object_size(&arr[2], 1) != 8) fails++;
  if ((int)__builtin_object_size(&wrap.arr[2], 1) != 6) fails++;
  if ((int)__builtin_object_size("hello", 1) != 6) fails++;
  if (__builtin_constant_p(__builtin_object_size(dest, 1)) != 1) fails++;
  const unsigned long clen = __builtin_object_size(dest, 1);
  if (clen != 8 || __builtin_constant_p(clen) != 1) fails++;
  if (accumulate(0xffffffffffffffffULL, 1ULL) != 1) fails++;
  u128 g64 = GENMASK_U128(64, 0);
  if (!((u64)g64 == 0xffffffffffffffffULL && (u64)(g64 >> 64) == 1ULL)) fails++;
  if ((u64)(GENMASK_U128(127, 126) >> 126) != 3ULL) fails++;
  u128 fd = fold_u128(((u128)0x123456789abcdef0ULL << 64) | 0x0fedcba987654321ULL);
  if (!((u64)(fd >> 64) == 0x2222222222222211ULL && (u64)fd == 0x2222222222222211ULL)) fails++;
  u128 mp = mul_u128(((u128)0x123456789abcdef0ULL << 64) | 0xfedcba9876543210ULL,
                     ((u128)0x0f0f0f0f0f0f0f0fULL << 64) | 0x1111222233334444ULL);
  if (!((u64)(mp >> 64) == 0xe7e242c11d0e54adULL && (u64)mp == 0x29092eccf4d98c40ULL)) fails++;
  if ((u64)(shl_u128(((u128)1 << 64) | 3, 70) >> 70) != 3ULL) fails++;
  if ((u64)shr_u128(((u128)0x8000000000000000ULL << 64) | 5, 65) != 0x4000000000000000ULL) fails++;
  i128 ss = sshr_i128(-((i128)1 << 100), 65);
  if (!((u64)((u128)ss >> 64) == 0xffffffffffffffffULL && (u64)ss == 0xfffffff800000000ULL)) fails++;
  u128 many = many_args(1,2,3,4,5,6,7,8, ((u128)0x1111111111111111ULL << 64) | 0x2222222222222222ULL,
                        ((u128)0x3333333333333333ULL << 64) | 0x4444444444444444ULL);
  if (!((u64)(many >> 64) == 0x4444444444444444ULL && (u64)many == 0x666666666666668aULL)) fails++;
  u128 odd = odd_pair(0x55, ((u128)0x6666666666666666ULL << 64) | 0x7777777777777777ULL);
  if (!((u64)(odd >> 64) == 0x6666666666666666ULL && (u64)odd == 0x77777777777777ccULL)) fails++;
  if (cmpu(1, 2) != 35 || cmpu(((u128)1 << 64), 2) != 44 ||
      cmpu(2, ((u128)1 << 64)) != 35 || cmpu(7, 7) != 26) fails++;
  if (((enum unsigned_enum)(-1)) < (enum unsigned_enum)1) fails++;
  if (!(((enum signed_enum)(-1)) < (enum signed_enum)1)) fails++;
  u8 in[64] __aligned(16);
  in[0] = 3;
  if (in[0] != 3 || (((unsigned long)&in[0]) & 15UL) != 0UL) fails++;
  struct { enum string_size_units units; const char *cut; } cases[] = {
    { STRING_UNITS_10, "B" }, { STRING_UNITS_2, "K" }
  };
  if (cases[0].units != STRING_UNITS_10 || cases[0].cut[0] != 'B' ||
      cases[1].units != STRING_UNITS_2 || cases[1].cut[0] != 'K') fails++;
  PRAGMA_STMT
  int x = 1;
  PRAGMA_STMT
  if (x != 1) fails++;
  return fails;
}
void kernel_main(void) {
  int f = tests();
  if (f == 0) kputs("ELF64_TEST20_OK\n");
  else kputs("ELF64_TEST20_FAIL\n");
  u64 psci_off = 0x84000008ULL;
  asm volatile("mov x0, %0\n\thvc #0" : : "r"(psci_off) : "x0", "memory");
}
)C"), "t20: write ELF64 regression source");
        CmdResult kc = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -mgeneral-regs-only -c " +
                               sh_quote(k_c) + " -o " + sh_quote(k_o) + " 2>&1");
        check(kc.exit_code == 0, "t20: ELF64 compile ok: " + kc.output);
        if (kc.exit_code == 0) {
            CmdResult fi = run_cmd("file " + sh_quote(k_o) + " 2>&1");
            check(fi.output.find("ELF 64-bit LSB relocatable, ARM aarch64") != std::string::npos,
                  "t20: ELF64 AArch64 object verified: " + fi.output);
            bool have_qemu = (access("/opt/homebrew/bin/qemu-system-aarch64", X_OK) == 0 &&
                              access("/opt/homebrew/bin/aarch64-elf-ld", X_OK) == 0 &&
                              access("/opt/homebrew/bin/aarch64-elf-as", X_OK) == 0);
            if (have_qemu) {
                std::string boot_s = dir + "/t20_boot.S";
                std::string boot_o = dir + "/t20_boot.o";
                std::string ld_s = dir + "/t20_link.ld";
                std::string elfout = dir + "/t20.elf";
                check(write_text(boot_s,
                    ".section .text.boot, \"ax\"\n.globl _start\n_start:\n"
                    "  adrp x0, _stack_top\n  add x0, x0, :lo12:_stack_top\n  mov sp, x0\n"
                    "  bl kernel_main\n1: wfi\n  b 1b\n"), "t20: write boot.S");
                check(write_text(ld_s,
                    "ENTRY(_start)\nSECTIONS {\n  . = 0x40080000;\n"
                    "  .text : { *(.text.boot) *(.text*) }\n"
                    "  .rodata : ALIGN(16) { *(.rodata*) }\n"
                    "  .data : ALIGN(16) { *(.data*) }\n"
                    "  .bss : ALIGN(16) { *(.bss*) *(COMMON) }\n"
                    "  . = ALIGN(16); . += 65536; _stack_top = .;\n}\n"), "t20: write linker.ld");
                CmdResult asr = run_cmd("/opt/homebrew/bin/aarch64-elf-as " + sh_quote(boot_s) +
                                        " -o " + sh_quote(boot_o) + " 2>&1");
                check(asr.exit_code == 0, "t20: assemble boot.S: " + asr.output);
                CmdResult ldr = run_cmd("/opt/homebrew/bin/aarch64-elf-ld -T " + sh_quote(ld_s) + " " +
                                        sh_quote(boot_o) + " " + sh_quote(k_o) + " -o " + sh_quote(elfout) + " 2>&1");
                check(ldr.exit_code == 0, "t20: link ELF64 kernel: " + ldr.output);
                if (ldr.exit_code == 0) {
                    CmdResult qr = run_cmd("/opt/homebrew/bin/qemu-system-aarch64 -M virt -cpu cortex-a72 -m 128M -nographic -kernel " +
                                           sh_quote(elfout) + " 2>&1");
                    check(qr.exit_code == 0, "t20: QEMU exit 0: " + qr.output);
                    check(qr.output.find("ELF64_TEST20_OK") != std::string::npos,
                          "t20: QEMU ELF64 runtime output ELF64_TEST20_OK: " + qr.output);
                }
            }
        }
    }
    if (g_fail == fails_before) {
        printf("  Test 20: PASS (typeof/object_size/i128/enum + 4 compile gaps, native Mach-O + ELF64)\n");
    }
}

// Test 21: Kernel HASH_BITS(ARRAY_SIZE(member-array)) folding, end to end.
// Boot-breaker context: workqueue.c find_worker_executing_work() crashed in
// QEMU because sizeof((pool->busy_hash)[0]) folded to sizeof(*pool) instead
// of the element size, so kernel ilog2(ARRAY_SIZE(...)) collapsed to 0 and
// hash_for_each_possible() indexed the 64-entry busy_hash with a raw 64-bit
// hash (find_worker_executing_work+0x204 wild load). Fixes are locked here:
// native Mach-O execution asserts the full kernel macro chain, and local
// array-size declarations force compile-time folding at the same sites.
static void run_test21_member_array_fold_e2e() {
    printf("\n=== Test 21: Member-Array ARRAY_SIZE/HASH_BITS Folding (E2E) ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";

    {
        std::string src = dir + "/t21_fold.c";
        std::string exe = dir + "/t21_fold";
        check(write_text(src, R"C(
#include <stddef.h>
#include <stdio.h>

struct hlist_nulls_head { void *next; };
struct worker_pool { int pad; struct hlist_nulls_head busy_hash[64]; };

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

/* kernel include/linux/log2.h ilog2(), constant path verbatim */
#define ilog2(n)                                              \
    (__builtin_constant_p(n) ? ((n) < 2 ? 0 : 63 - __builtin_clzll(n)) \
      : ((sizeof(n) <= 4) ? 31 - __builtin_clz((unsigned)(n))     \
                          : 63 - __builtin_clzll((unsigned long)(n))))

#define HASH_SIZE(name) (ARRAY_SIZE(name))
#define HASH_BITS(name) ilog2(HASH_SIZE(name))
/* kernel include/linux/hash.h hash_min() */
#define hash_min(val, bits) \
    (sizeof(val) <= 4 ? hash_32((unsigned)(val), bits) : hash_long(val, bits))
static unsigned hash_32(unsigned v, unsigned bits) {
    return (unsigned)((v * 0x61c88647U) >> (32 - bits));
}
static unsigned long hash_long(unsigned long v, unsigned bits) {
    return (v * 0x9e37fffffffc4efdUL) >> (64 - bits);
}

int main(void) {
    struct worker_pool pool, *poolp = &pool;
    unsigned long key = 0xffff0000abcd1234UL;

    /* compile-time guards: same sites that mis-folded before the fix */
    int z1[(sizeof((poolp->busy_hash)[0]) == 8) ? 1 : -1];
    int z2[(sizeof((pool.busy_hash)[0]) == 8) ? 1 : -1];
    int z3[(HASH_SIZE(poolp->busy_hash) == 64) ? 1 : -1];
    int z4[(HASH_BITS(poolp->busy_hash) == 6) ? 1 : -1];
    int z5[(sizeof(poolp->busy_hash)/sizeof((poolp->busy_hash)[0]) < 2) ? -1 : 1];
    (void)z1; (void)z2; (void)z3; (void)z4; (void)z5;

    unsigned bkt_dot   = (unsigned)hash_min(key, HASH_BITS(pool.busy_hash));
    unsigned bkt_arrow = (unsigned)hash_min(key, HASH_BITS(poolp->busy_hash));
    size_t ratio = HASH_SIZE(poolp->busy_hash);
    int bits = (int)HASH_BITS(poolp->busy_hash);
    int den = (int)sizeof((poolp->busy_hash)[0]);
    printf("den=%d ratio=%zu HASH_BITS=%d dot=%u arrow=%u\n",
           den, ratio, bits, bkt_dot, bkt_arrow);

    int fails = 0;
    if (den != 8) fails++;
    if (ratio != 64) fails++;
    if (bits != 6) fails++;
    if (bkt_dot >= 64 || bkt_arrow >= 64) fails++;
    if (bkt_dot != bkt_arrow) fails++;
    printf("FOLD_E2E fails=%d\n", fails);
    return fails != 0;
}
)C"), "t21: write source");
        CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(src) + " -o " + sh_quote(exe) + " 2>&1");
        check(comp.exit_code == 0, "t21: compile/link ok: " + comp.output);
        if (comp.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t21: native run exit 0: " + run.output);
            check(run.output.find("den=8 ratio=64 HASH_BITS=6") != std::string::npos,
                  "t21: fold values den=8 ratio=64 HASH_BITS=6: " + run.output);
            check(run.output.find("FOLD_E2E fails=0") != std::string::npos,
                  "t21: FOLD_E2E fails=0: " + run.output);
        }
    }
    if (g_fail == fails_before) {
        printf("  Test 21: PASS (member-array ARRAY_SIZE/HASH_BITS folding, native Mach-O)\n");
    }
}

// Test 22: typeof() paren-chain pointer-load width (E2E).
// Boot-breaker context: workqueue.c list_for_each_entry_rcu() -> READ_ONCE()
// expands to *(const volatile typeof(x) *)&(x) with x = (head)->next where
// head = &(wq)->pwqs. Before the fix the func-codegen typeof evaluator
// mistyped the chain as int (no '(' primary branch after '&' in its inner
// walk), so the load emitted a 32-bit ldrsw, truncating the list_head
// pointer: kernel init died in wq_adjust_max_active walking wq->pwqs.
// The E2E below runs the exact shape at runtime on the host and fails if
// any pointer comes back truncated.
static void run_test22_typeof_paren_chain_e2e() {
    printf("\n=== Test 22: typeof Paren-Chain Pointer-Load Width (E2E) ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";

    {
        std::string src = dir + "/t22_typeof.c";
        std::string exe = dir + "/t22_typeof";
        check(write_text(src, R"C(
#include <stddef.h>
#include <stdio.h>

struct list_head { struct list_head *next, *prev; };
struct wq { int pad[4]; struct list_head pwqs; };
struct node { struct list_head pwqs_node; int id; };

/* Nested paren group: (&(p)->thread_info)->cpu -- the task_cpu() /
   WRITE_ONCE(task_thread_info(p)->cpu, cpu) shape from kernel/sched/core.c.
   The typeof() paren-chain walker must pop a descended group when it reaches
   the group's ')', otherwise the trailing '->cpu' is resolved against the
   outer struct pointer and typeof() yields struct task (32B): WRITE_ONCE()
   then becomes a bogus sizeof(struct task) byte copy. */
struct ti { unsigned long flags; unsigned long pc; unsigned int cpu; unsigned int pad2; };
struct task { struct ti thread_info; int other; };
#define WRITE_ONCE(x, val) do { *(volatile typeof(x) *)&(x) = (val); } while (0)
#define task_thread_info(p) (&(p)->thread_info)
static void set_cpu(struct task *p, unsigned int cpu) {
    WRITE_ONCE(task_thread_info(p)->cpu, cpu);
}
static int nested_size(struct task *p) {
    int z1[(sizeof(typeof((&(p)->thread_info)->cpu)) == 4) ? 1 : -1];
    int z2[(sizeof(typeof((&(p)->thread_info))) == 8) ? 1 : -1];
    (void)z1; (void)z2;
    return (int)sizeof(typeof((&(p)->thread_info)->cpu));
}

/* Parenthesized member-chain lvalue: (head)->next with head = &(wq)->pwqs,
   the READ_ONCE()/list_for_each_entry_rcu() argument shape that mistyped as
   int before the fix (32-bit ldrsw truncated list_head pointers; kernel
   init died in wq_adjust_max_active). Three load shapes are exercised
   through function-call boundaries, mirroring how the kernel consumes the
   value (list_entry_rcu assigns READ_ONCE()'s result to __mptr first):
   1. plain postfix chain;
   2. explicit-cast deref *(T **)&(chain);
   3. const-volatile typeof() cast over a flat chain (READ_ONCE's inner form).
   NOTE: bare typeof(paren-chain)-cast derefs used directly as initializers
   still have known defects (dropped deref / error_code=3 crashes); the
   kernel tree compiles these constructs through its statement-expression
   READ_ONCE macro and is verified separately. */
static struct list_head *ro_plain(struct wq *wq) {
    return (&(wq)->pwqs)->next;
}
static struct list_head *ro_cast(struct wq *wq) {
    return *(struct list_head **)&((&(wq)->pwqs)->next);
}
static struct list_head *ro_vol(struct wq *wq) {
    return *(const volatile typeof(&wq->pwqs.next) *)&wq->pwqs.next;
}
int main(void) {
    struct wq wq; struct node n1, n2;
    wq.pwqs.next = &n1.pwqs_node;
    wq.pwqs.prev = &n1.pwqs_node;
    n1.pwqs_node.next = &n2.pwqs_node;
    n1.pwqs_node.prev = &wq.pwqs;
    n1.id = 11;
    n2.pwqs_node.next = &wq.pwqs;
    n2.pwqs_node.prev = &n1.pwqs_node;
    n2.id = 22;
    int fails = 0;
    struct list_head *n = ro_plain(&wq);
    if (n != &n1.pwqs_node) fails++;
    n = ro_cast(&wq);
    if (n != &n1.pwqs_node) fails++;
    n = ro_vol(&wq);
    if (n != &n1.pwqs_node) fails++;
    int sum = 0;
    for (n = ro_cast(&wq); n != &wq.pwqs; n = n->next) {
        struct node *e = (struct node *)((char *)n - offsetof(struct node, pwqs_node));
        sum += e->id;
    }
    if (sum != 33) fails++;
    printf("TYPEOF_E2E fails=%d\n", fails);

    /* nested paren group + WRITE_ONCE store width (sched/core.c shape) */
    struct task t;
    int nfails = 0;
    t.thread_info.flags = 0x11110000UL;
    t.thread_info.pc = 0x22220000UL;
    t.thread_info.cpu = 7;
    t.thread_info.pad2 = 9;
    t.other = 0x5555;
    if (nested_size(&t) != 4) nfails++;
    set_cpu(&t, 42);
    if (t.thread_info.cpu != 42) nfails++;
    if (t.thread_info.flags != 0x11110000UL) nfails++;
    if (t.thread_info.pc != 0x22220000UL) nfails++;
    if (t.thread_info.pad2 != 9) nfails++;
    if (t.other != 0x5555) nfails++;
    printf("TYPEOF_NESTED fails=%d\n", nfails);
    return (fails != 0 || nfails != 0);
}
)C"), "t22: write source");
        CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(src) + " -o " + sh_quote(exe) + " 2>&1");
        check(comp.exit_code == 0, "t22: compile/link ok: " + comp.output);
        if (comp.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t22: native run exit 0: " + run.output);
            check(run.output.find("TYPEOF_E2E fails=0") != std::string::npos,
                  "t22: TYPEOF_E2E fails=0 (pointer not truncated): " + run.output);
            check(run.output.find("TYPEOF_NESTED fails=0") != std::string::npos,
                  "t22: TYPEOF_NESTED fails=0 (nested paren group + WRITE_ONCE width): " + run.output);
        }
    }
    if (g_fail == fails_before) {
        printf("  Test 22: PASS (typeof paren-chain pointer-load width, native Mach-O)\n");
    }
}

// Test 23: const-qualified locals must not be folded to their initializer after mutation.
// Boot-breaker context: drivers/tty/serial/serial_base_bus.c has
//   const char *port_match __free(kfree) = NULL;
//   port_match = kasprintf(...);
//   if (!port_match) return -ENOMEM;
// The compiler treated any declaration whose base type mentioned 'const' as a
// constant-foldable local (including 'const char *' where the pointee is const,
// not the pointer), recorded const_ok=1 from the NULL initializer, and never
// invalidated it on assignment. cg_eval_const_cval then folded 'if (!port_match)'
// to true unconditionally, so uart-pl011 probe always returned -ENOMEM.
static void run_test23_const_local_mutation_e2e() {
    printf("\n=== Test 23: const Local Mutation Not Folded to Initializer (E2E) ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";

    {
        std::string src = dir + "/t23_const_local.c";
        std::string exe = dir + "/t23_const_local";
        check(write_text(src, R"C(
#include <stdio.h>

static int g_calls;
static const char *maker(int idx) {
    g_calls++;
    return idx ? "ok" : 0;
}
static int fval(int v) { g_calls++; return v; }

/* const char *p = 0; p = maker(...); if (!p) ... (serial_base_bus shape) */
static int probe_ptr(int idx) {
    const char *p = 0;
    p = maker(idx);
    if (!p) return -12;
    return p[0];
}
static int probe_ptr_eq(int idx) {
    const char *p = 0;
    p = maker(idx);
    if (p == 0) return -12;
    return 6;
}
/* const int x = 0; x = fval(...); if (x == 0) ... (const_ok invalidation) */
static int probe_int(int v) {
    const int x = 0;
    x = fval(v);
    if (x == 0) return -1;
    return x;
}
static int probe_int_truth(int v) {
    const int x = 0;
    x = fval(v);
    if (x) return 8;
    return -1;
}
int main(void) {
    int fails = 0;
    if (probe_ptr(1) != 'o') fails++;
    if (probe_ptr(0) != -12) fails++;
    if (probe_ptr_eq(1) != 6) fails++;
    if (probe_ptr_eq(0) != -12) fails++;
    if (probe_int(7) != 7) fails++;
    if (probe_int(0) != -1) fails++;
    if (probe_int_truth(3) != 8) fails++;
    if (probe_int_truth(0) != -1) fails++;
    /* immutable const local still usable */
    const int k = 5;
    int arr[k];
    for (int i = 0; i < k; i++) arr[i] = i;
    if (sizeof(arr) != 20) fails++;
    printf("CONST_LOCAL_E2E fails=%d calls=%d\n", fails, g_calls);
    return fails != 0;
}
)C"), "t23: write source");
        CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(src) + " -o " + sh_quote(exe) + " 2>&1");
        check(comp.exit_code == 0, "t23: compile/link ok: " + comp.output);
        if (comp.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t23: native run exit 0: " + run.output);
            check(run.output.find("CONST_LOCAL_E2E fails=0") != std::string::npos,
                  "t23: CONST_LOCAL_E2E fails=0 (mutated const local folded): " + run.output);
        }
    }
    if (g_fail == fails_before) {
        printf("  Test 23: PASS (const local mutation not folded to initializer)\n");
    }
}

// Test 24: incomplete global array of pointers to compound literals.
// Boot-breaker context: arch/arm64/kernel/cpufeature.c arm64_ftr_regs[] uses
// ARM64_FTR_REG(id, table) -> { .sys_id = id, .reg = &(struct arm64_ftr_reg){...} }
// for an unsized array. decl_emit_global_init reserved the array storage only
// after walking the initializer, so nested .Lclit compound literals allocated
// first in the same data arena and were overwritten by the array elements
// (reg pointers pointed inside the table itself; sort_ftr_regs read garbage
// ftr_bits and faulted). The table entries must resolve to distinct literals
// with intact fields.
static void run_test24_clit_incomplete_array_e2e() {
    printf("\n=== Test 24: Compound Literals in Unsized Global Array (E2E) ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";

    {
        std::string src = dir + "/t24_clit_array.c";
        std::string exe = dir + "/t24_clit_array";
        check(write_text(src, R"C(
#include <stdio.h>
struct bits { unsigned char width; };
static const struct bits b_pfr0[] = { { 4 }, { 0 } };
static const struct bits b_pfr1[] = { { 8 }, { 0 } };
struct ftr_reg { const char *name; unsigned long mask; const struct bits *bits; };
struct entry { unsigned int id; struct ftr_reg *reg; };
#define FTR(sid, table) { .id = sid, .reg = &(struct ftr_reg){ .name = #sid, .mask = (sid) * 3, .bits = table } }
static const struct entry regs[] = {
    FTR(0x180100, b_pfr0),
    FTR(0x180120, b_pfr1),
};
int main(void) {
    int fails = 0;
    if (sizeof(regs) / sizeof(regs[0]) != 2) fails++;
    if (regs[0].id != 0x180100 || regs[1].id != 0x180120) fails++;
    if (regs[0].reg == regs[1].reg) fails++;
    if (regs[0].reg->bits != b_pfr0) fails++;
    if (regs[1].reg->bits != b_pfr1) fails++;
    if (regs[0].reg->mask != 0x180100UL * 3) fails++;
    if (regs[1].reg->mask != 0x180120UL * 3) fails++;
    if (regs[0].reg->name[0] != '0') fails++;
    if (regs[1].reg->name[0] != '0') fails++;
    if (regs[0].reg->bits[0].width != 4 || regs[0].reg->bits[1].width != 0) fails++;
    if (regs[1].reg->bits[0].width != 8) fails++;
    printf("FT_REG_TABLE_E2E fails=%d\n", fails);
    return fails != 0;
}
)C"), "t24: write source");
        CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(src) + " -o " + sh_quote(exe) + " 2>&1");
        check(comp.exit_code == 0, "t24: compile/link ok: " + comp.output);
        if (comp.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t24: native run exit 0: " + run.output);
            check(run.output.find("FT_REG_TABLE_E2E fails=0") != std::string::npos,
                  "t24: FT_REG_TABLE_E2E fails=0 (clits not overwritten by table): " + run.output);
        }
    }
    if (g_fail == fails_before) {
        printf("  Test 24: PASS (compound literals in unsized global array)\n");
    }
}

// Test 25: brace elision for aggregate locals initialized from a scalar.
// Boot-breaker context: drivers/of/fdt.c early_init_dt_check_for_usable_mem_range()
// has "struct memblock_region rgn[MAX_USABLE_RANGES] = {0};". Func-codegen
// treated the scalar 0 as an aggregate expression and byte-copied sizeof(struct)
// bytes from the 4-byte scalar temporary (loading an 8-byte "address" from a
// slot overlapping the rgn address slot) -> translation fault before console.
static void run_test25_brace_elision_e2e() {
    printf("\n=== Test 25: Aggregate Brace Elision From Scalar (E2E) ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";

    {
        std::string src = dir + "/t25_brace_elide.c";
        std::string exe = dir + "/t25_brace_elide";
        check(write_text(src, R"C(
#include <stdio.h>
struct r { unsigned long base, size; unsigned int flags, nid; };
struct inner4 { int a[4]; };
static unsigned long sum_rgn(struct r *rgn) {
    return rgn[0].base + rgn[0].size + rgn[1].base + rgn[1].size +
           rgn[0].nid + rgn[1].flags;
}
int main(void) {
    int fails = 0;
    struct r rgn[2] = {0};
    if (rgn[0].base || rgn[0].size || rgn[0].flags || rgn[0].nid) fails++;
    if (rgn[1].base || rgn[1].size || rgn[1].flags || rgn[1].nid) fails++;
    if (sum_rgn(rgn) != 0) fails++;
    rgn[0].base = 0x1234;
    rgn[1].size = 0x5678;
    if (rgn[0].base != 0x1234 || rgn[0].size != 0) fails++;
    if (rgn[1].base != 0 || rgn[1].size != 0x5678) fails++;
    struct r one[2] = { 7 };
    if (one[0].base != 7 || one[0].size != 0) fails++;
    if (one[1].base != 0 || one[1].size != 0) fails++;
    struct inner4 x = { 3 };
    if (x.a[0] != 3 || x.a[1] != 0 || x.a[2] != 0 || x.a[3] != 0) fails++;
    struct inner4 xs[2] = {0};
    xs[1].a[3] = 9;
    if (xs[0].a[0] != 0 || xs[1].a[0] != 0 || xs[1].a[3] != 9) fails++;
    printf("BRACE_ELIDE_E2E fails=%d\n", fails);
    return fails != 0;
}
)C"), "t25: write source");
        CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(src) + " -o " + sh_quote(exe) + " 2>&1");
        check(comp.exit_code == 0, "t25: compile/link ok: " + comp.output);
        if (comp.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t25: native run exit 0: " + run.output);
            check(run.output.find("BRACE_ELIDE_E2E fails=0") != std::string::npos,
                  "t25: BRACE_ELIDE_E2E fails=0 (aggregate {0} zero-init): " + run.output);
        }
    }
    if (g_fail == fails_before) {
        printf("  Test 25: PASS (aggregate brace elision from scalar)\n");
    }
}


// Test 26: overflow builtins 128-bit exact + __is_constexpr/castable_to_type
// + DEFINE_FLEX object-size tracking (Linux 6.12.6 lib/overflow_kunit.c).
static void run_test26_overflow_flex_e2e() {
    printf("\n=== Test 26: Overflow Builtins, __is_constexpr, DEFINE_FLEX (E2E) ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";

    {
        std::string src = dir + "/t26_overflow_flex.c";
        std::string exe = dir + "/t26_overflow_flex";
        check(write_text(src, R"C(
#include <stdio.h>
#include <stdint.h>
typedef int8_t s8; typedef uint8_t u8;
typedef int16_t s16; typedef uint16_t u16;
typedef int32_t s32; typedef uint32_t u32;
typedef int64_t s64; typedef uint64_t u64;
typedef unsigned long size_t;
#define __force
#define is_signed_type(type) (((type)(-1)) < (__force type)1)
#define is_unsigned_type(type) (!is_signed_type(type))
#define __type_half_max(type) ((type)1 << (8*sizeof(type) - 1 - is_signed_type(type)))
#define __type_max(T) ((T)((__type_half_max(T) - 1) + __type_half_max(T)))
#define type_max(t) __type_max(typeof(t))
#define __type_min(T) ((T)((T)-type_max(T)-(T)1))
#define type_min(t) __type_min(typeof(t))
#define __is_constexpr(x) (sizeof(int) == sizeof(*(8 ? ((void *)((long)(x) * 0l)) : (int *)8)))
#define __overflows_type_constexpr(x, T) ( \
    is_unsigned_type(typeof(x)) ? (x) > type_max(T) : \
    is_unsigned_type(typeof(T)) ? (x) < 0 || (x) > type_max(T) : \
    (x) < type_min(T) || (x) > type_max(T))
#define castable_to_type(n, T) __builtin_choose_expr(__is_constexpr(n), !__overflows_type_constexpr(n, T), __builtin_types_compatible_p(typeof(n), typeof(T)))
#define __same_type(a, b) __builtin_types_compatible_p(typeof(a), typeof(b))
#define BUILD_BUG_ON_ZERO(e) (sizeof(struct { int : -!!(e); }))
#define __must_be_array(a) BUILD_BUG_ON_ZERO(__same_type((a), &(a)[0]))
#define flex_array_size(p, member, count) \
  __builtin_choose_expr(__is_constexpr(count), \
    (count) * sizeof(*(p)->member) + __must_be_array((p)->member), 0)
#define struct_size(p, member, count) \
  __builtin_choose_expr(__is_constexpr(count), \
    sizeof(*(p)) + flex_array_size(p, member, count), 0)
#define struct_size_t(type, member, count) struct_size((type *)0, member, count)
#define _DEFINE_FLEX(type, name, member, count, initializer...) \
  _Static_assert(__builtin_constant_p(count), "const"); \
  union { u8 bytes[struct_size_t(type, member, count)]; type obj; } name##_u initializer; \
  type *name = (type *)&name##_u
#define DEFINE_FLEX(TYPE, NAME, MEMBER, COUNTER, COUNT) \
  _DEFINE_FLEX(TYPE, NAME, MEMBER, COUNT, = { .obj.COUNTER = COUNT, })
#define DEFINE_RAW_FLEX(type, name, member, count) _DEFINE_FLEX(type, name, member, count, = {})
#define __struct_size(p) __builtin_object_size(p, 0)
struct foo { int a; u32 counter; s16 array[]; };
struct bar { int a; u32 counter; s16 array[]; };
static int fails = 0;
#define CHK(name, expr, exp) do { if (((expr) != 0) != ((exp) != 0)) { printf("FAIL %s got=%d exp=%d\n", name, (int)(expr), (int)(exp)); fails++; } } while (0)
int main(void) {
  s8 r8; u8 ru8; s16 r16; u16 ru16; s32 r32; u32 ru32; s64 r64; u64 ru64; s16 rs16; u64 ud;
  CHK("s8add_ok", __builtin_add_overflow((s8)100, (s8)20, &r8), 0);
  CHK("s8add_of", __builtin_add_overflow((s8)100, (s8)30, &r8), 1);
  CHK("u8add_ok", __builtin_add_overflow((u8)200, (u8)20, &ru8), 0);
  CHK("u8add_of", __builtin_add_overflow((u8)200, (u8)100, &ru8), 1);
  CHK("s16add_of", __builtin_add_overflow((s16)-20000, (s16)-20000, &r16), 1);
  CHK("s16add_ok", __builtin_add_overflow((s16)1000, (s16)-2000, &r16), 0);
  CHK("u16add_of", __builtin_add_overflow((u16)60000, (u16)10000, &ru16), 1);
  CHK("s32sub_of", __builtin_sub_overflow((s32)INT32_MIN, (s32)1, &r32), 1);
  CHK("u32sub_of", __builtin_sub_overflow((u32)0, (u32)1, &ru32), 1);
  CHK("s64add_of", __builtin_add_overflow((s64)INT64_MAX, (s64)1, &r64), 1);
  CHK("u64add_of", __builtin_add_overflow((u64)UINT64_MAX, (u64)1, &ru64), 1);
  CHK("s64sub_of", __builtin_sub_overflow((s64)INT64_MIN, (s64)1, &r64), 1);
  CHK("s64mul_of", __builtin_mul_overflow((s64)-1, (s64)INT64_MIN, &r64), 1);
  CHK("s64mul_ok", __builtin_mul_overflow((s64)-1, (s64)INT64_MAX, &r64), 0);
  CHK("u64mul_max", __builtin_mul_overflow((u64)UINT64_MAX, (u64)UINT64_MAX, &ru64), 1);
  CHK("u64mul_one", __builtin_mul_overflow((u64)UINT64_MAX, (u64)1, &ru64), 0);
  CHK("mixed_u64", __builtin_add_overflow((s64)-1, (u64)0, &ud), 1);
  CHK("mixed_ok", __builtin_add_overflow((s64)1, (u64)2, &ud), 0);
  CHK("u64_to_s64", __builtin_add_overflow((u64)0x8000000000000000ULL, (u64)0, &r64), 1);
  CHK("narrow_s16", __builtin_add_overflow((s64)-32769, (s64)0, &rs16), 1);
  CHK("narrow_s16ok", __builtin_add_overflow((s64)-32768, (s64)0, &rs16), 0);

  s8 s8var = 0; u8 u8var = 0; s64 s64var = 0; u64 u64var = 0;
  s32 t1 = INT32_MIN; s64 t2 = 0; unsigned long big = ~0UL; signed long small = -2147483648L;
  CHK("ice_lit", __is_constexpr(5), 1);
  CHK("ice_neg", __is_constexpr(-16), 1);
  CHK("ice_cast", __is_constexpr((int)5), 1);
  CHK("ice_arith", __is_constexpr(1 + 2), 1);
  CHK("ice_tern", __is_constexpr(1 ? 7 : 9), 1);
  CHK("ice_tmin", __is_constexpr(type_min(u8)), 1);
  CHK("ice_castlong", __is_constexpr((signed long)((signed char)(-127-1)) - 1), 1);
  CHK("ice_var", __is_constexpr(s8var), 0);
  CHK("ice_big", __is_constexpr(big), 0);
  CHK("ice_small", __is_constexpr(small), 0);
  CHK("ovf_c_neg", __overflows_type_constexpr(-16, s64), 0);
  CHK("ovf_c_cast", __overflows_type_constexpr((signed long)((signed char)(-127-1)) - 1, s8), 1);
  CHK("ovf_c_tmin", __overflows_type_constexpr(type_min(u8), s8var), 0);
  CHK("ovf_c_var", __overflows_type_constexpr(t1, t2), 0);
  CHK("cast_tmin", castable_to_type(type_min(u8), s8var), 1);
  CHK("cast_neg", castable_to_type(-16, s64), 1);
  CHK("cast_bad", castable_to_type((signed long)((signed char)(-127-1)) - 1, s8), 0);
  CHK("cast_var", castable_to_type(s8var, u8), 0);
  CHK("cast_tmin64", castable_to_type(type_min(u64), s64var), 1);
  CHK("cast_big", castable_to_type(big, u8var), 0);

  DEFINE_RAW_FLEX(struct foo, two_but_zero, array, 2);
  DEFINE_RAW_FLEX(struct bar, two, array, 2);
  DEFINE_FLEX(struct foo, eight, array, counter, 8);
  DEFINE_FLEX(struct foo, empty, array, counter, 0);
  char *unk = 0;
  size_t u = __builtin_object_size(unk, 0);
  CHK("flex_raw", __struct_size(two_but_zero) == 12, 1);
  CHK("flex_two", __struct_size(two) == 12, 1);
  CHK("flex_eight", __struct_size(eight) == 24, 1);
  CHK("flex_empty", __struct_size(empty) == 8, 1);
  CHK("flex_unk", u == 0xFFFFFFFFFFFFFFFFULL, 1);
  CHK("flex_unk_hi", (u >> 32) == 0xFFFFFFFFUL, 1);
  CHK("flex_union_sz", sizeof(two_but_zero_u) == 12 && sizeof(two_u) == 12 &&
                      sizeof(eight_u) == 24 && sizeof(empty_u) == 8, 1);
  printf("TEST26 fails=%d unk=%llx\n", fails, (unsigned long long)u);
  return fails != 0;
}
)C"), "t26: write native source");
        CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(src) + " -o " + sh_quote(exe) + " 2>&1");
        check(comp.exit_code == 0, "t26: native compile/link ok: " + comp.output);
        if (comp.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t26: native run exit 0: " + run.output);
            check(run.output.find("TEST26 fails=0") != std::string::npos,
                  "t26: overflow/constexpr/DEFINE_FLEX native match: " + run.output);
            check(run.output.find("unk=ffffffffffffffff") != std::string::npos,
                  "t26: unknown object size full 64-bit: " + run.output);
        }
    }

    {
        std::string src = dir + "/t26_overflow_elf64.c";
        std::string obj = dir + "/t26_overflow_elf64.o";
        check(write_text(src, R"C(
typedef signed char s8; typedef unsigned char u8;
typedef short s16; typedef unsigned short u16;
typedef int s32; typedef unsigned int u32;
typedef long s64; typedef unsigned long u64;
typedef unsigned long size_t;
#define __force
#define is_signed_type(type) (((type)(-1)) < (__force type)1)
#define is_unsigned_type(type) (!is_signed_type(type))
#define __type_half_max(type) ((type)1 << (8*sizeof(type) - 1 - is_signed_type(type)))
#define __type_max(T) ((T)((__type_half_max(T) - 1) + __type_half_max(T)))
#define type_max(t) __type_max(typeof(t))
#define __type_min(T) ((T)((T)-type_max(T)-(T)1))
#define type_min(t) __type_min(typeof(t))
#define __is_constexpr(x) (sizeof(int) == sizeof(*(8 ? ((void *)((long)(x) * 0l)) : (int *)8)))
#define __overflows_type_constexpr(x, T) ( \
    is_unsigned_type(typeof(x)) ? (x) > type_max(T) : \
    is_unsigned_type(typeof(T)) ? (x) < 0 || (x) > type_max(T) : \
    (x) < type_min(T) || (x) > type_max(T))
#define castable_to_type(n, T) __builtin_choose_expr(__is_constexpr(n), !__overflows_type_constexpr(n, T), __builtin_types_compatible_p(typeof(n), typeof(T)))
#define __same_type(a, b) __builtin_types_compatible_p(typeof(a), typeof(b))
#define BUILD_BUG_ON_ZERO(e) (sizeof(struct { int : -!!(e); }))
#define __must_be_array(a) BUILD_BUG_ON_ZERO(__same_type((a), &(a)[0]))
#define flex_array_size(p, member, count) \
  __builtin_choose_expr(__is_constexpr(count), \
    (count) * sizeof(*(p)->member) + __must_be_array((p)->member), 0)
#define struct_size(p, member, count) \
  __builtin_choose_expr(__is_constexpr(count), \
    sizeof(*(p)) + flex_array_size(p, member, count), 0)
#define struct_size_t(type, member, count) struct_size((type *)0, member, count)
struct foo { int a; u32 counter; s16 array[]; };
#define _DEFINE_FLEX(type, name, member, count, initializer...) \
  union { u8 bytes[struct_size_t(type, member, count)]; type obj; } name##_u initializer; \
  type *name = (type *)&name##_u
volatile u64 sink;
int check26(void) {
  s64 r64; u64 ru64; s16 rs16; u64 ud;
  volatile int f = 0;
  f += __builtin_mul_overflow((s64)-1, (s64)(-9223372036854775807L - 1L), &r64);
  f += __builtin_mul_overflow((u64)-1UL, (u64)-1UL, &ru64);
  f += __builtin_add_overflow((s64)-1, (u64)0, &ud);
  f += __builtin_add_overflow((s64)-32769, (s64)0, &rs16);
  f += __overflows_type_constexpr(-16, s64);
  f += castable_to_type(type_min(u8), s64);
  f += !castable_to_type((signed long)((signed char)(-127 - 1)) - 1, s8);
  _DEFINE_FLEX(struct foo, flexv, array, 2, = {});
  sink = __builtin_object_size(flexv, 0);
  sink += __builtin_object_size((char *)0, 0);
  return f;
}
)C"), "t26: write ELF64 source");
        CmdResult ec = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -mgeneral-regs-only -nostdinc -c " +
                               sh_quote(src) + " -o " + sh_quote(obj) + " 2>&1");
        check(ec.exit_code == 0, "t26: ELF64 compile ok: " + ec.output);
        if (ec.exit_code == 0) {
            CmdResult fi = run_cmd("file " + sh_quote(obj) + " 2>&1");
            check(fi.output.find("ELF 64-bit LSB relocatable, ARM aarch64") != std::string::npos,
                  "t26: ELF64 AArch64 object verified: " + fi.output);
        }
    }
    if (g_fail == fails_before) {
        printf("  Test 26: PASS (128-bit overflow above, constexpr/flex, native + ELF64)\n");
    }
}

// Test 27: -ftrivial-auto-var-init=zero (Linux CONFIG_INIT_STACK_ALL_ZERO +
// lib/stackinit_kunit.c) and typeof(fn) function redeclaration.
// Every automatic local (uninitialized scalars/arrays/structs/unions, plus
// partial/full runtime aggregate initializers and compound literals) must have
// all bytes - including internal/trailing padding holes - zeroed before any
// initializer runs. A dirty_stack() helper fills the reused stack region with
// 0xFF first so any unzeroed byte is detected deterministically by memcmp.
static void run_test27_auto_var_init_e2e() {
    printf("\n=== Test 27: -ftrivial-auto-var-init=zero + typeof(fn) decl (E2E) ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";

    {
        std::string src = dir + "/t27_auto_init.c";
        std::string exe = dir + "/t27_auto_init";
        std::string exe_uninit = dir + "/t27_auto_init_uninit";
        std::string exe_pattern = dir + "/t27_auto_init_pattern";
        std::string elf_o = dir + "/t27_auto_init_elf64.o";
        check(write_text(src, R"C(
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long u64;
typedef unsigned long size_t;
extern void *memset(void *dst, int c, size_t n);
extern int memcmp(const void *a, const void *b, size_t n);
extern int printf(const char *fmt, ...);

struct small_hole { size_t one; char two; int three; unsigned long four; };
struct trailing_hole { char *one; char *two; char *three; char four; };
struct big_hole { u8 one; u8 two; u8 three; u8 four __attribute__((aligned(64))); } __attribute__((aligned(64)));
union test_union { unsigned long l; struct { u8 a; u32 b; } s; };

static volatile u8 g_sink;
static __attribute__((noinline)) void dirty_stack(void) {
    volatile u8 buf[1024];
    for (int i = 0; i < 1024; i++) buf[i] = 0xFF;
    g_sink = buf[7];
}
static __attribute__((noinline)) int check_none(void) {
    u8 a; u16 b; u32 c; u64 d;
    u8 arr[16];
    struct small_hole s1;
    struct trailing_hole s2;
    struct big_hole s3;
    union test_union u1;
    int fails = 0;
    if (a || b || c || d) fails++;
    u8 zarr[16];
    memset(zarr, 0, sizeof(zarr));
    if (memcmp(arr, zarr, sizeof(arr)) != 0) fails++;
    struct small_hole zs; struct trailing_hole zt; struct big_hole zb; union test_union zu;
    memset(&zs, 0, sizeof(zs)); if (memcmp(&s1, &zs, sizeof(s1)) != 0) fails++;
    memset(&zt, 0, sizeof(zt)); if (memcmp(&s2, &zt, sizeof(s2)) != 0) fails++;
    memset(&zb, 0, sizeof(zb)); if (memcmp(&s3, &zb, sizeof(s3)) != 0) fails++;
    memset(&zu, 0, sizeof(zu)); if (memcmp(&u1, &zu, sizeof(u1)) != 0) fails++;
    return fails;
}
static __attribute__((noinline)) int check_inits(void) {
    int fails = 0;
    struct small_hole exp;
    struct small_hole s1 = { .two = 5 };
    memset(&exp, 0, sizeof(exp)); exp.two = 5;
    if (memcmp(&s1, &exp, sizeof(s1)) != 0) fails++;
    struct small_hole s2;
    s2.two = 0;
    memset(&exp, 0, sizeof(exp));
    if (memcmp(&s2, &exp, sizeof(s2)) != 0) fails++;
    struct small_hole s3;
    s3.one = 3; s3.two = 4; s3.three = 5; s3.four = 6;
    memset(&exp, 0, sizeof(exp)); exp.one = 3; exp.two = 4; exp.three = 5; exp.four = 6;
    if (memcmp(&s3, &exp, sizeof(s3)) != 0) fails++;
    struct small_hole s4;
    s4 = (struct small_hole){ .two = 7 };
    memset(&exp, 0, sizeof(exp)); exp.two = 7;
    if (memcmp(&s4, &exp, sizeof(s4)) != 0) fails++;
    struct trailing_hole t1 = { .one = (char *)1, .four = 7 };
    struct trailing_hole et;
    memset(&et, 0, sizeof(et)); et.one = (char *)1; et.four = 7;
    if (memcmp(&t1, &et, sizeof(t1)) != 0) fails++;
    struct trailing_hole t2;
    t2.one = (char *)1; t2.two = (char *)2; t2.three = (char *)3; t2.four = 4;
    memset(&et, 0, sizeof(et)); et.one = (char *)1; et.two = (char *)2; et.three = (char *)3; et.four = 4;
    if (memcmp(&t2, &et, sizeof(t2)) != 0) fails++;
    struct big_hole b1 = { .four = 9 };
    struct big_hole eb;
    memset(&eb, 0, sizeof(eb)); eb.four = 9;
    if (memcmp(&b1, &eb, sizeof(b1)) != 0) fails++;
    struct big_hole b2;
    b2.one = 1; b2.two = 2; b2.three = 3; b2.four = 4;
    memset(&eb, 0, sizeof(eb)); eb.one = 1; eb.two = 2; eb.three = 3; eb.four = 4;
    if (memcmp(&b2, &eb, sizeof(b2)) != 0) fails++;
    int x = 42;
    if (x != 42) fails++;
    return fails;
}
static __attribute__((noinline)) int check_runtime_inits(
    struct small_hole *arg, struct trailing_hole *targ, struct big_hole *barg) {
    int fails = 0;
    /* Partial runtime brace initializer: unmentioned fields + padding holes zero. */
    struct small_hole s = { .two = arg->two, .three = arg->three };
    struct small_hole se;
    memset(&se, 0, sizeof(se)); se.two = arg->two; se.three = arg->three;
    if (memcmp(&s, &se, sizeof(s)) != 0) fails++;
    /* Full runtime brace initializer: trailing padding hole still zero. */
    struct trailing_hole t = { .one = targ->one, .two = targ->two, .three = targ->three, .four = targ->four };
    struct trailing_hole te;
    memset(&te, 0, sizeof(te)); te.one = targ->one; te.two = targ->two; te.three = targ->three; te.four = targ->four;
    if (memcmp(&t, &te, sizeof(t)) != 0) fails++;
    /* Full runtime brace initializer on large aligned struct: all holes zero. */
    struct big_hole b = { .one = barg->one, .two = barg->two, .three = barg->three, .four = barg->four };
    struct big_hole be;
    memset(&be, 0, sizeof(be)); be.one = barg->one; be.two = barg->two; be.three = barg->three; be.four = barg->four;
    if (memcmp(&b, &be, sizeof(b)) != 0) fails++;
    return fails;
}
static inline int my_helper(int a, int b) { return a + b; }
typeof(my_helper) my_redecl;
int my_redecl(int a, int b) { return my_helper(a, b) + 1; }
#ifndef ELF_ONLY
int main(void) {
    int fails = 0;
    struct small_hole in_s = { .one = 11, .two = 5, .three = 7, .four = 13 };
    struct trailing_hole in_t;
    in_t.one = (char *)1; in_t.two = (char *)2; in_t.three = (char *)3; in_t.four = 4;
    struct big_hole in_b = { .one = 1, .two = 2, .three = 3, .four = 4 };
    dirty_stack();
    fails += check_none();
    dirty_stack();
    fails += check_inits();
    dirty_stack();
    fails += check_runtime_inits(&in_s, &in_t, &in_b);
    if (my_redecl(3, 4) != 8) fails++;
    printf("T27 fails=%d\n", fails);
    return fails != 0;
}
#endif
)C"), "t27: write source");
        CmdResult comp = run_cmd(sh_quote(cli) + " -ftrivial-auto-var-init=zero " + sh_quote(src) +
                                 " -o " + sh_quote(exe) + " 2>&1");
        check(comp.exit_code == 0, "t27: compile/link with -ftrivial-auto-var-init=zero: " + comp.output);
        if (comp.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t27: native run exit 0: " + run.output);
            check(run.output.find("T27 fails=0") != std::string::npos,
                  "t27: native T27 fails=0 (all stack bytes zeroed): " + run.output);
        }
        CmdResult cu = run_cmd(sh_quote(cli) + " -ftrivial-auto-var-init=uninitialized " + sh_quote(src) +
                               " -o " + sh_quote(exe_uninit) + " 2>&1");
        check(cu.exit_code == 0, "t27: accept -ftrivial-auto-var-init=uninitialized: " + cu.output);
        CmdResult cp = run_cmd(sh_quote(cli) + " -ftrivial-auto-var-init=pattern " + sh_quote(src) +
                               " -o " + sh_quote(exe_pattern) + " 2>&1");
        check(cp.exit_code == 0, "t27: accept -ftrivial-auto-var-init=pattern: " + cp.output);
        CmdResult ce = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -mgeneral-regs-only -nostdinc -DELF_ONLY -ftrivial-auto-var-init=zero -c " +
                               sh_quote(src) + " -o " + sh_quote(elf_o) + " 2>&1");
        check(ce.exit_code == 0, "t27: ELF64 compile with -ftrivial-auto-var-init=zero: " + ce.output);
        if (ce.exit_code == 0) {
            CmdResult fi = run_cmd("file " + sh_quote(elf_o) + " 2>&1");
            check(fi.output.find("ELF 64-bit LSB relocatable, ARM aarch64") != std::string::npos,
                  "t27: ELF64 AArch64 object verified: " + fi.output);
        }
    }
    if (g_fail == fails_before) {
        printf("  Test 27: PASS (-ftrivial-auto-var-init=zero zero-pads all stack locals + typeof(fn) decl)\n");
    }
}

// Test 28: __typeof__(type-name) with array dimensions that are constant
// expressions (e.g. Linux arm64 DEFINE_PER_CPU_ALIGNED(unsigned long
// [IRQ_STACK_SIZE/sizeof(long)], irq_stack)). The array length must be
// evaluated, not collapsed to an incomplete/pointer-sized object.
static void run_test28_typeof_array_dim_e2e() {
    printf("\n=== Test 28: typeof(type-name) Array Dimension Expressions (E2E) ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";

    {
        std::string src = dir + "/t28_typeof_array.c";
        std::string exe = dir + "/t28_typeof_array";
        check(write_text(src, R"C(
#include <stdio.h>
#define IRQ_STACK_SIZE (1 << 12)
#define IRQ_WORDS (IRQ_STACK_SIZE / sizeof(unsigned long))
__typeof__(unsigned long [IRQ_WORDS]) irq_stack;
static unsigned long guard_after_irq = 0x1122334455667788UL;
__typeof__(unsigned long [(3 * 7 + 5)]) expr_stack;
static unsigned long guard_after_expr = 0x8877665544332211UL;
int main(void) {
  int fails = 0;
  if (sizeof(irq_stack) != IRQ_STACK_SIZE) fails++;
  if (sizeof(expr_stack) != (26 * sizeof(unsigned long))) fails++;
  irq_stack[0] = 0xaaUL;
  irq_stack[IRQ_WORDS - 1] = 0xbbUL;
  expr_stack[0] = 0xccUL;
  expr_stack[25] = 0xddUL;
  if (guard_after_irq != 0x1122334455667788UL) fails++;
  if (guard_after_expr != 0x8877665544332211UL) fails++;
  if (irq_stack[0] != 0xaaUL || irq_stack[IRQ_WORDS - 1] != 0xbbUL) fails++;
  if (expr_stack[0] != 0xccUL || expr_stack[25] != 0xddUL) fails++;
  printf("TEST28 fails=%d irq_sz=%lu expr_sz=%lu\n", fails,
         (unsigned long)sizeof(irq_stack), (unsigned long)sizeof(expr_stack));
  return fails != 0;
}
)C"), "t28: write native source");
        CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(src) + " -o " + sh_quote(exe) + " 2>&1");
        check(comp.exit_code == 0, "t28: native compile/link ok: " + comp.output);
        if (comp.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t28: native run exit 0: " + run.output);
            check(run.output.find("TEST28 fails=0 irq_sz=4096 expr_sz=208") != std::string::npos,
                  "t28: typeof(type-name) array dimensions native match: " + run.output);
        }
    }

    {
        std::string src = dir + "/t28_typeof_array_elf64.c";
        std::string obj = dir + "/t28_typeof_array_elf64.o";
        check(write_text(src, R"C(
#define IRQ_STACK_SIZE (1 << 12)
#define IRQ_WORDS (IRQ_STACK_SIZE / sizeof(unsigned long))
__typeof__(unsigned long [IRQ_WORDS]) irq_stack;
unsigned long after_irq = 1;
__typeof__(unsigned long [(3 * 7 + 5)]) expr_stack;
unsigned long after_expr = 2;
unsigned long touch28(void) {
  irq_stack[0] = 3;
  irq_stack[IRQ_WORDS - 1] = 4;
  expr_stack[25] = 5;
  return irq_stack[0] + irq_stack[IRQ_WORDS - 1] + expr_stack[25] + after_irq + after_expr;
}
)C"), "t28: write ELF64 source");
        CmdResult ec = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -mgeneral-regs-only -nostdinc -c " +
                               sh_quote(src) + " -o " + sh_quote(obj) + " 2>&1");
        check(ec.exit_code == 0, "t28: ELF64 compile ok: " + ec.output);
        if (ec.exit_code == 0) {
            CmdResult fi = run_cmd("file " + sh_quote(obj) + " 2>&1");
            check(fi.output.find("ELF 64-bit LSB relocatable, ARM aarch64") != std::string::npos,
                  "t28: ELF64 AArch64 object verified: " + fi.output);
            const bool have_elf_readelf = (access("/opt/homebrew/bin/aarch64-elf-readelf", X_OK) == 0);
            if (have_elf_readelf) {
                CmdResult re = run_cmd("/opt/homebrew/bin/aarch64-elf-readelf -sW " + sh_quote(obj) + " 2>&1");
                check(re.exit_code == 0, "t28: readelf -sW ELF64 object: " + re.output);
                check(readelf_sym_line_has(re.output, "irq_stack", " 0000000000000000 ") &&
                      readelf_sym_line_has(re.output, "irq_stack", " OBJECT "),
                      "t28: ELF64 irq_stack starts at section offset 0: " + re.output);
                check(readelf_sym_line_has(re.output, "expr_stack", " 0000000000001000 ") &&
                      readelf_sym_line_has(re.output, "expr_stack", " OBJECT "),
                      "t28: ELF64 expr_stack follows full 4096-byte irq_stack: " + re.output);
            }
        }
    }
    if (g_fail == fails_before) {
        printf("  Test 28: PASS (typeof(type-name) array dimension expressions, native + ELF64)\n");
    }
}

// Test 29: kernel codegen regressions: transparent_union call ABI, GNU
// case low ... high ranges, __builtin_choose_expr inside __typeof__
// declarations/parameters (Linux syscall __SC_LONG wrappers), and complex
// per_cpu/READ_ONCE typeof chains.
static void run_test29_linux_abi_regressions_e2e() {
    printf("\n=== Test 29: transparent_union, GNU case ranges, choose_expr typeof (E2E) ===\n");
    int fails_before = g_fail;
    std::string dir = make_work_dir();
    std::string cli = std::string(METAL_SRC_DIR) + "/build/gpucc-metal";

    {
        std::string src = dir + "/t29_linux_abi.c";
        std::string exe = dir + "/t29_linux_abi";
        check(write_text(src, R"C(
#include <stdio.h>
typedef union {
  int *ip;
  long *lp;
} arg_t __attribute__((__transparent_union__));

static int sum_first(arg_t a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) s += a.ip[i];
  return s;
}

static int cr_irq(int hw) {
  switch (hw) {
    case 0 ... 31: return 100 + hw;
    case 32 ... 63: return 200 + hw;
    default: return -1;
  }
}
static int cr_neg(int x) {
  switch (x) {
    case -5 ... -1: return -1;
    case 0: return 0;
    case 1 ... 5: return 1;
    default: return 9;
  }
}
static int cr_char(char c) {
  switch (c) {
    case 'a' ... 'f': return 10;
    case '0' ... '9': return 20;
    default: return 0;
  }
}
static int cr_uns(unsigned u) {
  switch (u) {
    case 0 ... 3: return 1;
    case 0xfffffffeu ... 0xffffffffu: return 2;
    default: return 0;
  }
}
static int cr_const10(void) {
  int r;
  switch (10) {
    case 0 ... 20: r = 1; break;
    case 21 ... 30: r = 2; break;
    default: r = 3; break;
  }
  return r;
}
static int cr_const25(void) {
  int r;
  switch (25) {
    case 0 ... 20: r = 1; break;
    case 21 ... 30: r = 2; break;
    default: r = 3; break;
  }
  return r;
}

#define TYPE_IS_LL(t) __builtin_types_compatible_p(t, long long)
#define SC_LONG(t, a) __typeof__(__builtin_choose_expr(TYPE_IS_LL(t), 0LL, 0L)) a
static unsigned long sc_test(SC_LONG(unsigned long, a), SC_LONG(long long, b)) {
  return ((unsigned long)a >> 4) ^ (unsigned long)b;
}
static int sz_choose(void) {
  __typeof__(__builtin_choose_expr(1, 0LL, 0)) x;
  __typeof__(__builtin_choose_expr(0, 0LL, 0)) y;
  __typeof__(__builtin_choose_expr(1, (int *)0, (char *)0)) p;
  return (int)(sizeof(x) * 100 + sizeof(y) * 10 + sizeof(p));
}

struct cg_sd { int flags; };
struct cg_rq { char pad[64]; struct cg_sd *sd; };
static struct cg_rq cg_rq_slots[2];
static struct cg_sd cg_target_sd;
#define CG_RELOC_HIDE(ptr, off) ({ unsigned long __ptr; __asm__("" : "=r"(__ptr) : "0"(ptr)); (typeof(ptr))(__ptr + (off)); })
#define CG_SHIFT_PERCPU_PTR(__p, __offset) CG_RELOC_HIDE((typeof(*(__p)) *)(__p), (__offset))
#define cg_per_cpu_ptr(ptr, cpu) ({ const void *__vpp_verify = (typeof((ptr) + 0))0; (void)__vpp_verify; CG_SHIFT_PERCPU_PTR((ptr), (unsigned long)(cpu) * sizeof(struct cg_rq)); })
#define cg_cpu_rq(cpu) (&(*cg_per_cpu_ptr(&cg_rq_slots[0], (cpu))))
#define CG_UNQUAL_SCALAR_TYPEOF(x) typeof(_Generic((x), char:(char)0, signed char:(signed char)0, unsigned char:(unsigned char)0, short:(short)0, unsigned short:(unsigned short)0, int:(int)0, unsigned int:(unsigned int)0, long:(long)0, unsigned long:(unsigned long)0, long long:(long long)0, unsigned long long:(unsigned long long)0, default:(x)))
#define CG_READ_ONCE(x) (*(const volatile CG_UNQUAL_SCALAR_TYPEOF(x) *)&(x))
static struct cg_sd *cg_read_complex(int cpu) {
  return (struct cg_sd *)CG_READ_ONCE((cg_cpu_rq(cpu))->sd);
}
static int cg_size_complex(int cpu) {
  return (int)sizeof(__typeof__((cg_cpu_rq(cpu))->sd));
}

int main(void) {
  int fails = 0;
  int arr[4] = { 1, 2, 3, 4 };
  arg_t u; u.ip = arr;
  if (sum_first(arr, 4) != 10) fails++;
  if (sum_first(u, 4) != 10) fails++;
  for (int hw = -1; hw <= 64; hw++) {
    int exp = (hw >= 0 && hw <= 31) ? 100 + hw :
              (hw >= 32 && hw <= 63) ? 200 + hw : -1;
    if (cr_irq(hw) != exp) fails++;
  }
  for (int x = -7; x <= 8; x++) {
    int exp = (x >= -5 && x <= -1) ? -1 : x == 0 ? 0 :
              (x >= 1 && x <= 5) ? 1 : 9;
    if (cr_neg(x) != exp) fails++;
  }
  for (int c = 0; c < 128; c++) {
    int exp = (c >= 'a' && c <= 'f') ? 10 :
              (c >= '0' && c <= '9') ? 20 : 0;
    if (cr_char((char)c) != exp) fails++;
  }
  if (cr_uns(0) != 1 || cr_uns(3) != 1 || cr_uns(4) != 0 || cr_uns(555) != 0) fails++;
  if (cr_uns(0xfffffffdu) != 0 || cr_uns(0xfffffffeu) != 2 || cr_uns(0xffffffffu) != 2) fails++;
  if (cr_const10() != 1 || cr_const25() != 2) fails++;
  unsigned long a = 0x123456789abcdef0UL;
  long long b = 0x0fedcba987654321LL;
  unsigned long got = sc_test(a, b);
  unsigned long want = (a >> 4) ^ (unsigned long)b;
  if (got != want) fails++;
  if (sz_choose() != 848) fails++;
  cg_rq_slots[1].sd = &cg_target_sd;
  if (cg_size_complex(1) != 8) fails++;
  if (cg_read_complex(1) != &cg_target_sd) fails++;
  printf("TEST29 fails=%d got=%lx want=%lx sz=%d\n", fails, got, want, sz_choose());
  return fails != 0;
}
)C"), "t29: write native source");
        CmdResult comp = run_cmd(sh_quote(cli) + " " + sh_quote(src) + " -o " + sh_quote(exe) + " 2>&1");
        check(comp.exit_code == 0, "t29: native compile/link ok: " + comp.output);
        if (comp.exit_code == 0) {
            CmdResult run = run_cmd(sh_quote(exe) + " 2>&1");
            check(run.exit_code == 0, "t29: native run exit 0: " + run.output);
            check(run.output.find("TEST29 fails=0") != std::string::npos,
                  "t29: transparent_union/case-range/choose_expr native match: " + run.output);
            check(run.output.find("sz=848") != std::string::npos,
                  "t29: choose_expr typeof widths (8/4/8) intact: " + run.output);
        }
    }

    {
        std::string src = dir + "/t29_linux_abi_elf64.c";
        std::string obj = dir + "/t29_linux_abi_elf64.o";
        check(write_text(src, R"C(
typedef union {
  int *ip;
  long *lp;
} arg_t __attribute__((__transparent_union__));
int sum_first_elf(arg_t a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) s += a.ip[i];
  return s;
}
int cr_irq_elf(int hw) {
  switch (hw) {
    case 0 ... 31: return 100 + hw;
    case 32 ... 63: return 200 + hw;
    default: return -1;
  }
}
int cr_neg_elf(int x) {
  switch (x) {
    case -5 ... -1: return -1;
    case 0: return 0;
    case 1 ... 5: return 1;
    default: return 9;
  }
}
#define TYPE_IS_LL(t) __builtin_types_compatible_p(t, long long)
#define SC_LONG(t, a) __typeof__(__builtin_choose_expr(TYPE_IS_LL(t), 0LL, 0L)) a
unsigned long sc_test_elf(SC_LONG(unsigned long, a), SC_LONG(long long, b)) {
  return ((unsigned long)a >> 4) ^ (unsigned long)b;
}
int sz_choose_elf(void) {
  __typeof__(__builtin_choose_expr(1, 0LL, 0)) x;
  __typeof__(__builtin_choose_expr(0, 0LL, 0)) y;
  return (int)(sizeof(x) * 100 + sizeof(y) * 10);
}
struct cg_sd_elf { int flags; };
struct cg_rq_elf { char pad[64]; struct cg_sd_elf *sd; };
static struct cg_rq_elf cg_rq_elf_slots[2];
#define CG_RELOC_HIDE(ptr, off) ({ unsigned long __ptr; __asm__("" : "=r"(__ptr) : "0"(ptr)); (typeof(ptr))(__ptr + (off)); })
#define CG_SHIFT_PERCPU_PTR(__p, __offset) CG_RELOC_HIDE((typeof(*(__p)) *)(__p), (__offset))
#define cg_per_cpu_ptr_elf(ptr, cpu) ({ const void *__vpp_verify = (typeof((ptr) + 0))0; (void)__vpp_verify; CG_SHIFT_PERCPU_PTR((ptr), (unsigned long)(cpu) * sizeof(struct cg_rq_elf)); })
#define cg_cpu_rq_elf(cpu) (&(*cg_per_cpu_ptr_elf(&cg_rq_elf_slots[0], (cpu))))
#define CG_UNQUAL_SCALAR_TYPEOF(x) typeof(_Generic((x), char:(char)0, signed char:(signed char)0, unsigned char:(unsigned char)0, short:(short)0, unsigned short:(unsigned short)0, int:(int)0, unsigned int:(unsigned int)0, long:(long)0, unsigned long:(unsigned long)0, long long:(long long)0, unsigned long long:(unsigned long long)0, default:(x)))
#define CG_READ_ONCE(x) (*(const volatile CG_UNQUAL_SCALAR_TYPEOF(x) *)&(x))
struct cg_sd_elf *cg_read_complex_elf(int cpu) {
  return (struct cg_sd_elf *)CG_READ_ONCE((cg_cpu_rq_elf(cpu))->sd);
}
int cg_size_complex_elf(int cpu) {
  return (int)sizeof(__typeof__((cg_cpu_rq_elf(cpu))->sd));
}
)C"), "t29: write ELF64 source");
        CmdResult ec = run_cmd(sh_quote(cli) + " --target=aarch64-elf -ffreestanding -mgeneral-regs-only -nostdinc -c " +
                               sh_quote(src) + " -o " + sh_quote(obj) + " 2>&1");
        check(ec.exit_code == 0, "t29: ELF64 compile ok: " + ec.output);
        if (ec.exit_code == 0) {
            CmdResult fi = run_cmd("file " + sh_quote(obj) + " 2>&1");
            check(fi.output.find("ELF 64-bit LSB relocatable, ARM aarch64") != std::string::npos,
                  "t29: ELF64 AArch64 object verified: " + fi.output);
            const bool have_elf_readelf = (access("/opt/homebrew/bin/aarch64-elf-readelf", X_OK) == 0);
            if (have_elf_readelf) {
                CmdResult re = run_cmd("/opt/homebrew/bin/aarch64-elf-readelf -sW " + sh_quote(obj) + " 2>&1");
                check(re.exit_code == 0, "t29: readelf -sW ELF64 object: " + re.output);
                check(readelf_sym_line_has(re.output, "sum_first_elf", " FUNC ") &&
                      readelf_sym_line_has(re.output, "cr_irq_elf", " FUNC ") &&
                      readelf_sym_line_has(re.output, "cr_neg_elf", " FUNC ") &&
                      readelf_sym_line_has(re.output, "sc_test_elf", " FUNC ") &&
                      readelf_sym_line_has(re.output, "sz_choose_elf", " FUNC ") &&
                      readelf_sym_line_has(re.output, "cg_read_complex_elf", " FUNC ") &&
                      readelf_sym_line_has(re.output, "cg_size_complex_elf", " FUNC "),
                      "t29: ELF64 regression functions emitted: " + re.output);
            }
        }
    }
    if (g_fail == fails_before) {
        printf("  Test 29: PASS (transparent_union ABI, GNU case ranges, choose_expr typeof, native + ELF64)\n");
    }
}

static void run_benchmark() {
    printf("\n=== Test 5: Full-Compiler Apple M4 Benchmark ===\n");
    run_bench_batch(100);
    run_bench_batch(500);
}

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) bench = true;
    }
    if (bench) {
        run_benchmark();
        printf("\nBENCH RESULT: %s (%d checks passed, %d failed)\n",
               g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    }
    run_test1_cli();
    run_test2_torture();
    run_test3_multitu();
    run_test4_edges();
    run_test6_interop_abi();
    run_test7_builtin_memcpy();
    run_test8_static_ptr_init();
    run_test9_binary_archive_cache();
    run_test10_pool_stress();
    run_test11_zlib_regressions();
    run_test12_lua_regressions();
    run_test13_realworld_regressions();
    run_test14_sqlite3_regressions();
    run_test15_kernel_features();
    run_test16_elf64_and_inline_asm();
    run_test17_kernel_pillars();
    run_test18_uma_parity();
    run_test19_linux_arm64_codegen_gaps();
    run_test20_linux_kunit_bugfixes();
    run_test21_member_array_fold_e2e();
    run_test22_typeof_paren_chain_e2e();
    run_test23_const_local_mutation_e2e();
    run_test24_clit_incomplete_array_e2e();
    run_test25_brace_elision_e2e();
    run_test26_overflow_flex_e2e();
    run_test27_auto_var_init_e2e();
    run_test28_typeof_array_dim_e2e();
    run_test29_linux_abi_regressions_e2e();
    printf("\nPhase 3C RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
