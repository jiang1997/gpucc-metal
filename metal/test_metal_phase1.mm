#include "common_metal.h"
#include "metal_primitives.h"
#include "gpu_lexer_metal.h"
#include "gpu_struct_index_metal.h"
#include "cpu_ref_lexer_idx.hpp"

#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <utility>
#include <cstdio>

#ifndef METAL_SRC_DIR
#define METAL_SRC_DIR "metal"
#endif
#ifndef GPUCC_REPO_DIR
#define GPUCC_REPO_DIR ".."
#endif

// ============================================================
// Test utilities
// ============================================================
template <typename T>
struct GBuf {
    id<MTLBuffer> buf = nil;
    T* h = nullptr;
    size_t n = 0;

    GBuf() = default;
    explicit GBuf(size_t count) { alloc(count); }
    ~GBuf() { if (buf) [buf release]; }
    GBuf(const GBuf&) = delete;
    GBuf& operator=(const GBuf&) = delete;

    void alloc(size_t count) {
        n = count;
        size_t bytes = count * sizeof(T);
        if (bytes < 16) bytes = 16;
        if (buf) [buf release];
        buf = [metal_device() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) {
            fprintf(stderr, "GBuf: failed to allocate %zu bytes\n", bytes);
            exit(1);
        }
        h = (T*)[buf contents];
    }
};

static uint64_t g_rng_state = 0x9E3779B97F4A7C15ULL;
static inline uint32_t rng32() {
    g_rng_state ^= g_rng_state >> 12;
    g_rng_state ^= g_rng_state << 25;
    g_rng_state ^= g_rng_state >> 27;
    return (uint32_t)((g_rng_state * 0x2545F4914F6CDD1DULL) >> 32);
}

static std::string read_file_string(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "Cannot open %s\n", path.c_str());
        exit(1);
    }
    std::string s;
    char b[16384];
    size_t got;
    while ((got = fread(b, 1, sizeof(b), f)) > 0) s.append(b, got);
    fclose(f);
    return s;
}

static std::string repo_file(const std::string& rel) {
    return std::string(GPUCC_REPO_DIR) + "/" + rel;
}

// ============================================================
// Test 1: Metal parallel primitives
// ============================================================
static bool test_primitives() {
    const uint32_t sizes[] = { 1, 31, 32, 33, 255, 256, 257, 4096, 65536, 70000, 300000 };
    const int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));

    uint64_t mm_sum32 = 0, mm_sum_i32 = 0, mm_dfa = 0, mm_keys = 0, mm_pairs = 0;
    uint64_t checked_sum32 = 0, checked_sum_i32 = 0, checked_dfa = 0, checked_keys = 0, checked_pairs = 0;

    for (int si = 0; si < nsizes; si++) {
        uint32_t n = sizes[si];

        // ---- exclusive_sum_u32 ----
        {
            GBuf<uint32_t> in(n), out(n);
            for (uint32_t i = 0; i < n; i++) in.h[i] = rng32();
            exclusive_sum_u32(in.buf, out.buf, n);
            uint32_t acc = 0;
            for (uint32_t i = 0; i < n; i++) {
                if (out.h[i] != acc) {
                    if (mm_sum32 < 5) printf("  sum32 mismatch n=%u i=%u got=%u exp=%u\n", n, i, out.h[i], acc);
                    mm_sum32++;
                }
                acc += in.h[i];
                checked_sum32++;
            }
        }

        // ---- exclusive_sum_i32 ----
        {
            GBuf<int32_t> in(n), out(n);
            for (uint32_t i = 0; i < n; i++) {
                int32_t v = (int32_t)rng32();
                in.h[i] = v;
            }
            exclusive_sum_i32(in.buf, out.buf, n);
            uint32_t acc = 0;
            for (uint32_t i = 0; i < n; i++) {
                int32_t exp = (int32_t)acc;
                if (out.h[i] != exp) {
                    if (mm_sum_i32 < 5) printf("  sum_i32 mismatch n=%u i=%u got=%d exp=%d\n", n, i, out.h[i], exp);
                    mm_sum_i32++;
                }
                acc += (uint32_t)in.h[i];
                checked_sum_i32++;
            }
        }

        // ---- non-commutative exclusive_scan_dfa ----
        {
            GBuf<uint64_t> in(n), out(n);
            for (uint32_t i = 0; i < n; i++) {
                uint64_t f = 0;
                for (int s = 0; s < 12; s++) {
                    f |= ((uint64_t)(rng32() % 12u)) << (s * 4);
                }
                in.h[i] = f;
            }
            exclusive_scan_dfa(in.buf, out.buf, n);
            uint64_t acc = DFA_IDENTITY;
            for (uint32_t i = 0; i < n; i++) {
                if (out.h[i] != acc) {
                    if (mm_dfa < 5) printf("  dfa mismatch n=%u i=%u got=%llx exp=%llx\n",
                                           n, i, (unsigned long long)out.h[i], (unsigned long long)acc);
                    mm_dfa++;
                }
                acc = host_dfa_compose(acc, in.h[i]);
                checked_dfa++;
            }
        }

        // ---- radix_sort_keys_u32 ----
        {
            GBuf<uint32_t> in(n), out(n);
            for (uint32_t i = 0; i < n; i++) {
                uint32_t v = rng32();
                if ((i % 5u) == 0u) v &= 0x3FFu;
                in.h[i] = v;
            }
            radix_sort_keys_u32(in.buf, out.buf, n);
            std::vector<uint32_t> exp(in.h, in.h + n);
            std::sort(exp.begin(), exp.end());
            for (uint32_t i = 0; i < n; i++) {
                if (out.h[i] != exp[i]) {
                    if (mm_keys < 5) printf("  keys mismatch n=%u i=%u got=%u exp=%u\n", n, i, out.h[i], exp[i]);
                    mm_keys++;
                }
                checked_keys++;
            }
        }

        // ---- stable radix_sort_pairs_u32 (duplicate keys spread over all 32 bits) ----
        {
            uint32_t pool[32];
            for (int k = 0; k < 32; k++) pool[k] = rng32();
            GBuf<uint32_t> kin(n), kout(n), vin(n), vout(n);
            for (uint32_t i = 0; i < n; i++) {
                kin.h[i] = pool[rng32() & 31u];
                vin.h[i] = i;
            }
            radix_sort_pairs_u32(kin.buf, kout.buf, vin.buf, vout.buf, n, 32u);

            std::vector<std::pair<uint32_t, uint32_t>> exp(n);
            for (uint32_t i = 0; i < n; i++) exp[i] = std::make_pair(kin.h[i], vin.h[i]);
            std::stable_sort(exp.begin(), exp.end(),
                [](const std::pair<uint32_t, uint32_t>& a, const std::pair<uint32_t, uint32_t>& b) {
                    return a.first < b.first;
                });
            for (uint32_t i = 0; i < n; i++) {
                if (kout.h[i] != exp[i].first || vout.h[i] != exp[i].second) {
                    if (mm_pairs < 5) printf("  pairs mismatch n=%u i=%u got=(%u,%u) exp=(%u,%u)\n",
                                             n, i, kout.h[i], vout.h[i], exp[i].first, exp[i].second);
                    mm_pairs++;
                }
                checked_pairs++;
            }

            // Partial-width end_bit tests
            if (n == 4096u || n == 65536u) {
                uint32_t end_bit = (n == 4096u) ? 12u : 17u;
                uint32_t mask = (end_bit == 32u) ? 0xFFFFFFFFu : ((1u << end_bit) - 1u);
                for (uint32_t i = 0; i < n; i++) {
                    kin.h[i] = rng32() & mask;
                    vin.h[i] = i;
                }
                radix_sort_pairs_u32(kin.buf, kout.buf, vin.buf, vout.buf, n, end_bit);
                for (uint32_t i = 0; i < n; i++) exp[i] = std::make_pair(kin.h[i], vin.h[i]);
                std::stable_sort(exp.begin(), exp.end(),
                    [](const std::pair<uint32_t, uint32_t>& a, const std::pair<uint32_t, uint32_t>& b) {
                        return a.first < b.first;
                    });
                for (uint32_t i = 0; i < n; i++) {
                    if (kout.h[i] != exp[i].first || vout.h[i] != exp[i].second) {
                        if (mm_pairs < 5) printf("  pairs(end_bit=%u) mismatch n=%u i=%u\n", end_bit, n, i);
                        mm_pairs++;
                    }
                    checked_pairs++;
                }
            }
        }
    }

    // Unmasked adversarial partial end_bit test: end_bit=17 must mask bit 17+
    // on the final 1-bit pass so 0x20000 collides with 0 (digit 0), and stability
    // preserves the original order [0x20000(idx0), 0(idx2), 0x10000(idx1)].
    {
        GBuf<uint32_t> kin(3), kout(3), vin(3), vout(3);
        kin.h[0] = 0x20000u; kin.h[1] = 0x10000u; kin.h[2] = 0u;
        vin.h[0] = 0u; vin.h[1] = 1u; vin.h[2] = 2u;
        radix_sort_pairs_u32(kin.buf, kout.buf, vin.buf, vout.buf, 3u, 17u);
        const uint32_t exp_k[3] = { 0x20000u, 0u, 0x10000u };
        const uint32_t exp_v[3] = { 0u, 2u, 1u };
        for (int i = 0; i < 3; i++) {
            if (kout.h[i] != exp_k[i] || vout.h[i] != exp_v[i]) {
                if (mm_pairs < 5) printf("  pairs(end_bit=17 adversarial) mismatch i=%d got=(%u,%u) exp=(%u,%u)\n",
                                         i, kout.h[i], vout.h[i], exp_k[i], exp_v[i]);
                mm_pairs++;
            }
            checked_pairs++;
        }
    }

    // DFA_IDENTITY consistency with 12-state packed identity.
    {
        uint64_t id12 = host_dfa_pack(0,1,2,3,4,5,6,7,8,9,10,11);
        if (id12 != DFA_IDENTITY) {
            printf("  BUG: DFA_IDENTITY=%llx does not match 12-state pack %llx\n",
                   (unsigned long long)DFA_IDENTITY, (unsigned long long)id12);
            mm_dfa++;
        }
    }

    // Explicit non-commutativity sanity check on a crafted 2-element DFA sequence.
    {
        GBuf<uint64_t> in(32), out(32);
        uint64_t f = host_dfa_char_trans('"');
        uint64_t g = host_dfa_char_trans('a');
        for (uint32_t i = 0; i < 32; i++) in.h[i] = (i == 0) ? f : g;
        exclusive_scan_dfa(in.buf, out.buf, 32);
        uint64_t fg = host_dfa_compose(f, g);
        uint64_t gf = host_dfa_compose(g, f);
        if (fg == gf) { printf("  BUG: crafted DFA ops commute!\n"); mm_dfa++; }
        if (out.h[2] != fg) {
            printf("  dfa order mismatch: out[2]=%llx fg=%llx\n",
                   (unsigned long long)out.h[2], (unsigned long long)fg);
            mm_dfa++;
        }
        checked_dfa++;
    }

    bool ok = (mm_sum32 == 0 && mm_sum_i32 == 0 && mm_dfa == 0 && mm_keys == 0 && mm_pairs == 0);
    printf("[%s] Test 1 primitives (11 sizes up to 300000):\n", ok ? "PASS" : "FAIL");
    printf("  exclusive_sum_u32        : %llu mismatches (%llu elements checked)\n",
           (unsigned long long)mm_sum32, (unsigned long long)checked_sum32);
    printf("  exclusive_sum_i32        : %llu mismatches (%llu elements checked)\n",
           (unsigned long long)mm_sum_i32, (unsigned long long)checked_sum_i32);
    printf("  exclusive_scan_dfa       : %llu mismatches (%llu elements checked)\n",
           (unsigned long long)mm_dfa, (unsigned long long)checked_dfa);
    printf("  radix_sort_keys_u32      : %llu mismatches (%llu elements checked)\n",
           (unsigned long long)mm_keys, (unsigned long long)checked_keys);
    printf("  radix_sort_pairs_u32     : %llu mismatches (%llu elements checked)\n",
           (unsigned long long)mm_pairs, (unsigned long long)checked_pairs);
    return ok;
}

// ============================================================
// CPU-vs-GPU verification helper
// ============================================================
static bool g_any_fail = false;
static uint64_t g_total_mismatches = 0;

static void init_tus(id<MTLBuffer> buf, uint32_t num_tus) {
    TuDesc* p = (TuDesc*)[buf contents];
    memset(p, 0, sizeof(TuDesc) * (size_t)num_tus);
    for (uint32_t i = 0; i < num_tus; i++) {
        p[i].tu_id = i;
        p[i].vfs_file_id = -1;
    }
}

static bool verify_case(const std::string& name, const std::string& src,
                        uint32_t num_tus, bool require_zero_unmatched,
                        uint32_t* out_tokens = nullptr, uint32_t* out_unmatched = nullptr,
                        uint32_t* out_eofs = nullptr)
{
    MetalTokenStreamSoA ts{};
    metal_ts_set_source(ts, src.data(), (uint32_t)src.size());

    size_t tus_bytes = (size_t)(num_tus ? num_tus : 1u) * sizeof(TuDesc);
    if (tus_bytes < 16) tus_bytes = 16;
    id<MTLBuffer> tus_buf = [metal_device() newBufferWithLength:tus_bytes
                                                         options:MTLResourceStorageModeShared];
    if (!tus_buf) { fprintf(stderr, "verify_case: tus allocation failed\n"); exit(1); }
    init_tus(tus_buf, num_tus);

    double dfa_ms = 0, tok_ms = 0, idx_ms = 0;
    run_gpu_data_parallel_lexer(ts, tus_buf, num_tus, dfa_ms, tok_ms);
    run_gpu_structural_indexer_metal(ts, tus_buf, num_tus, idx_ms);

    CpuRefResult ref = cpu_ref_lex_and_index(src.data(), (uint32_t)src.size(), num_tus);

    uint64_t mism = 0;
    bool ok = true;
    if (ts.total_tokens != (uint32_t)ref.tokens.size()) {
        printf("[FAIL] %s: token count mismatch GPU=%u CPU=%zu\n",
               name.c_str(), ts.total_tokens, ref.tokens.size());
        ok = false;
        mism++;
    }

    uint32_t cmp_n = (ts.total_tokens < (uint32_t)ref.tokens.size())
                   ? ts.total_tokens : (uint32_t)ref.tokens.size();
    int printed = 0;
    for (uint32_t i = 0; i < cmp_n; i++) {
        const CpuToken& rt = ref.tokens[i];
        bool bad = false;
        const char* field = "";
        if (ts.d_kind[i] != rt.kind) { bad = true; field = "kind"; }
        else if (ts.d_off[i] != rt.off) { bad = true; field = "off"; }
        else if (ts.d_len[i] != rt.len) { bad = true; field = "len"; }
        else if ((rt.kind == TK_IDENT || rt.kind == TK_INT ||
                  rt.kind == TK_FLOAT || rt.kind == TK_CHAR) &&
                 ts.d_val[i] != rt.val) { bad = true; field = "val"; }
        else if (ts.d_flags[i] != rt.flags) { bad = true; field = "flags"; }
        else if (ts.d_depth[i] != rt.depth) { bad = true; field = "depth"; }
        else if (ts.d_match[i] != rt.match) { bad = true; field = "match"; }
        if (bad) {
            if (printed < 6) {
                printf("  mismatch tok %u (%s): GPU(kind=%u off=%u len=%u val=%llu flags=%u depth=%d match=%u) "
                       "CPU(kind=%u off=%u len=%u val=%llu flags=%u depth=%d match=%u)\n",
                       i, field,
                       ts.d_kind[i], ts.d_off[i], ts.d_len[i],
                       (unsigned long long)ts.d_val[i], ts.d_flags[i],
                       ts.d_depth[i], ts.d_match[i],
                       rt.kind, rt.off, rt.len,
                       (unsigned long long)rt.val, rt.flags,
                       rt.depth, rt.match);
                printed++;
            }
            mism++;
            ok = false;
        }
    }

    TuDesc* htus = (TuDesc*)[tus_buf contents];
    for (uint32_t t = 0; t < num_tus; t++) {
        if (htus[t].tok_start != ref.tus[t].tok_start ||
            htus[t].tok_count != ref.tus[t].tok_count) {
            if (printed < 8) {
                printf("  TuDesc mismatch tu=%u GPU(start=%u count=%u) CPU(start=%u count=%u)\n",
                       t, htus[t].tok_start, htus[t].tok_count,
                       ref.tus[t].tok_start, ref.tus[t].tok_count);
                printed++;
            }
            mism++;
            ok = false;
        }
    }

    uint32_t unmatched = 0;
    uint32_t eof_count = 0;
    for (uint32_t i = 0; i < ts.total_tokens; i++) {
        if (ts.d_kind[i] == TK_EOF) eof_count++;
        if ((ts.d_kind[i] == TK_LBRACE || ts.d_kind[i] == TK_RBRACE) &&
            ts.d_match[i] == UINT32_MAX) {
            unmatched++;
        }
    }
    if (require_zero_unmatched && unmatched != 0) {
        printf("  %s: %u unmatched braces\n", name.c_str(), unmatched);
        mism += unmatched;
        ok = false;
    }

    if (out_tokens) *out_tokens = ts.total_tokens;
    if (out_unmatched) *out_unmatched = unmatched;
    if (out_eofs) *out_eofs = eof_count;
    g_total_mismatches += mism;
    if (!ok) g_any_fail = true;

    printf("[%s] %-34s tokens=%-8u TUs=%-5u mismatches=%llu unmatched=%u (dfa=%.2fms tok=%.2fms idx=%.2fms)\n",
           ok ? "PASS" : "FAIL", name.c_str(), ts.total_tokens, num_tus,
           (unsigned long long)mism, unmatched, dfa_ms, tok_ms, idx_ms);

    metal_ts_release(ts);
    [tus_buf release];
    return ok;
}

// ============================================================
// Test 2: Edge cases
// ============================================================
static bool test_edge_cases() {
    bool ok = true;

    // ---- Case 1: chunk/block boundary straddling ----
    {
        std::string s;
        for (int pad = 24; pad <= 40; pad++) {
            s.append((size_t)pad, ' ');
            s += "int a = 0x1.fp+3; /* block comment straddle { } */ "
                 "char *p = L\"wide\\\"str\"; const char c = L'x'; "
                 "float f = 1.5e-3f; double d = 1e100; int x = 123ull; "
                 "x <<= 1; x >>= 1; x = y ... -> ++ -- && || == != <= >= += -= *= /= %= &= ^= |= ; "
                 "// line comment with { } and \" quote\n";
        }
        // Long comment and long string spanning multiple chunks/blocks
        s += "char *big = \"";
        s.append(5000, 'A');
        s += "\";\n/*";
        s.append(5000, 'B');
        s += "*/\n";
        // Tokens starting right at 32/4096 boundaries
        s += std::string(4096 - (s.size() % 4096), ' ');
        s += "int boundary_tok = 42;\n";
        ok &= verify_case("edge_chunk_straddle", s + std::string(1, '\0'), 1, true);
    }

    // ---- Case 2: wide literals, escapes, hex/decimal floats, ints ----
    {
        std::string s;
        s += "L\"wide { } \\\" esc \\\\n \\x41 \\101\" L'x' L'\\n' L'\\x41' L'\\101' L'\\0' L'\\''\n";
        s += "0x1.fp+3 0x1.8p-2 0x1p0 0X1.2P+4 0x.8p0 0x1.fffffffffffffp+1023\n";
        s += "1.5e-3f 1e100 1e-320 0.0L .5 1. 3.14159265358979323846 123.456e+7F 7.0l\n";
        s += "0 1 42 0xdeadBEEF 0X1F 0777 0b1010 123u 123ul 123ULL 123LLU 0x10u 0B11\n";
        s += "'a' '\\n' '\\t' '\\x41' '\\101' '\\0' '\\'' '\\\\' '\\?' '\\e'\n";
        s += "char *tricky = \"a\\\nb { } not braces\";\n";
        s += "\"unterminated at newline\nint after = 1;\n";
        s += "int Lx = 1; int L = 2; L\"still wide\";\n";
        s += "float f2 = 1.5e-3f; /* comment } */ // { \n";
        s += "char c2 = '{'; char c3 = '}'; char* s3 = \"{ }\";\n";
        s += "int ok = 0;\n";
        ok &= verify_case("edge_literals_escapes", s + std::string(1, '\0'), 1, true);
    }

    // ---- Case 3: pragma preserved vs other line markers skipped ----
    {
        std::string s;
        s += "# 42 \"foo.c\"\n";
        s += "#define FOO 1\n";
        s += "#include <stdio.h>\n";
        s += "#pragma pack(1)\n";
        s += "int a = 1; // kept { }\n";
        s += "# pragma once\n";
        s += "#pragmaX skip_this_identifier 123\n";
        s += "int b = 2;\n";
        s += "# if 0\n";
        s += "int c = 3;\n";
        s += "# endif\n";
        s += "int d = a # b;\n";
        s += "int e = a ## b;\n";
        s += "#\n";
        s += "int tail = 4;\n";
        ok &= verify_case("edge_pragma_linemarkers", s + std::string(1, '\0'), 1, true);
    }

    // ---- Case 4: all C99 + GNU keywords/builtins ----
    {
        std::string s =
            "auto break case char const continue default do double else enum extern float for goto if "
            "inline int long register restrict return short signed sizeof static struct switch typedef "
            "union unsigned void volatile while _Bool _Complex _Imaginary _Generic _Alignof _Alignas "
            "_Noreturn _Static_assert _Thread_local _Float32 _Float64 _Float32x _Float64x "
            "asm typeof typeof_unqual "
            "__auto_type __attribute __attribute__ __extension__ __restrict __restrict__ __inline "
            "__inline__ __const __const__ __volatile __volatile__ __signed __signed__ __asm __asm__ "
            "__typeof __typeof__ __alignof __alignof__ __thread __int128 __int128_t __uint128_t "
            "__typeof_unqual__ __builtin_va_list __builtin_va_start __builtin_va_arg __builtin_va_end "
            "__builtin_va_copy __builtin_offsetof __builtin_expect __builtin_constant_p "
            "__builtin_unreachable __builtin_bswap16 __builtin_bswap32 __builtin_bswap64 "
            "__builtin_clz __builtin_clzl __builtin_clzll __builtin_ctz __builtin_ctzl __builtin_ctzll "
            "__builtin_popcount __builtin_popcountl __builtin_popcountll __builtin_inf __builtin_inff "
            "__builtin_huge_val __builtin_nan __builtin_nanf __builtin_choose_expr "
            "__builtin_types_compatible_p __builtin_trap __builtin_prefetch "
            "__builtin_extract_return_addr __builtin_ffs __builtin_ffsl __builtin_ffsll "
            "__builtin_object_size __builtin_dynamic_object_size __builtin_return_address "
            "__builtin_frame_address __builtin_memcpy __builtin_memset __builtin_memmove "
            "__builtin_memcmp __builtin_strlen __builtin_add_overflow __builtin_sub_overflow "
            "__builtin_mul_overflow __builtin_alloca __builtin_alloca_uninitialized "
            "whilex _Boolx __attribute__x auto2 ident_123 $dollar\n"
            "void f(void) { int x = 1; if (x) { x++; } }\n";
        ok &= verify_case("edge_all_keywords_builtins", s + std::string(1, '\0'), 1, true);
    }

    // ---- Case 5: multi-TU including empty TUs ----
    {
        std::string s;
        auto add_tu = [&](const std::string& body) {
            s += body;
            s.push_back('\0');
        };
        add_tu("int x = 1;");
        add_tu("");
        add_tu("void f(void) { if (1) { } }");
        add_tu("");
        add_tu("");
        add_tu("int y = 2;");
        ok &= verify_case("edge_multi_tu_empty", s, 6, true);
    }

    // ---- Case 6: deeply nested braces + repeated equal-depth functions ----
    {
        std::string s;
        for (int f = 0; f < 8; f++) {
            s += "void fn" + std::to_string(f) + "(void) { if (1) { } if (2) { } { { int z; } } }\n";
        }
        int depth = 512;
        s += "void deep(void) {";
        s.append((size_t)depth, '{');
        s += "int x;";
        s.append((size_t)depth, '}');
        s += "}\n";
        ok &= verify_case("edge_deep_braces", s + std::string(1, '\0'), 1, true);
    }

    // ---- Case 7: tricky comments/stray bytes/unterminated block comment ----
    {
        std::string s;
        s += "int a = 1; /* block { } */ // line { }\n";
        s += "char *q = \"//not comment\"; char c = '/'; char d = '\\'';\n";
        s += "int b = 2; @ $ ` \\\n";
        s += "/* unterminated block comment at end";
        std::string src = s + std::string(1, '\0');
        ok &= verify_case("edge_tricky_comments", src, 1, true);
    }

    return ok;
}

// ============================================================
// Regression tests: DFA safe starts, literal/comment edge cases,
// structural indexer limits, float parsing
// ============================================================
static bool gpu_token_text_present(const std::string& src, const char* text, uint8_t kind) {
    MetalTokenStreamSoA ts{};
    metal_ts_set_source(ts, src.data(), (uint32_t)src.size());
    id<MTLBuffer> tus_buf = [metal_device() newBufferWithLength:sizeof(TuDesc)
                                                        options:MTLResourceStorageModeShared];
    if (!tus_buf) { fprintf(stderr, "gpu_token_text_present: alloc failed\n"); exit(1); }
    init_tus(tus_buf, 1);
    double dfa = 0, tok = 0;
    run_gpu_data_parallel_lexer(ts, tus_buf, 1, dfa, tok);
    size_t tlen = strlen(text);
    bool found = false;
    for (uint32_t i = 0; i < ts.total_tokens; i++) {
        if (ts.d_kind[i] == kind && ts.d_len[i] == tlen &&
            memcmp(ts.d_src + ts.d_off[i], text, tlen) == 0) {
            found = true;
            break;
        }
    }
    metal_ts_release(ts);
    [tus_buf release];
    return found;
}

static bool test_regressions() {
    bool ok = true;

    // ---- 12-state DFA: '#skip /*' must not corrupt safe starts/lexing ----
    {
        bool all_ok = true;
        for (int pad = 0; pad < (int)LEX_CHUNK; pad++) {
            std::string s((size_t)pad, ' ');
            s += "#skip /*\n";
            s.append(25, ' ');
            s += "char *s=\"*/\"; /*\nint ghost;\n*/\nint real;\n";
            s.push_back('\0');
            std::string name = "reg_skip_block_pad" + std::to_string(pad);
            all_ok &= verify_case(name, s, 1, true);
        }
        ok &= all_ok;
    }

    // ---- CRLF directive line continuation: bar skipped, int x emitted ----
    {
        std::string s = "#define FOO \\\r\n  bar\r\nint x;\r\n";
        s.push_back('\0');
        ok &= verify_case("reg_crlf_directive", s, 1, true);
        bool has_bar = gpu_token_text_present(s, "bar", TK_IDENT);
        bool has_int = gpu_token_text_present(s, "int", TK_INT_KW);
        bool has_x   = gpu_token_text_present(s, "x", TK_IDENT);
        if (has_bar || !has_int || !has_x) {
            printf("  reg_crlf_directive semantic check failed: bar=%d int=%d x=%d\n",
                   (int)has_bar, (int)has_int, (int)has_x);
            ok = false;
            g_any_fail = true;
        }
    }

    // ---- Long single-line input (~100 KB, no newlines) ----
    {
        std::string s;
        s.reserve(101000);
        while (s.size() < 100000u) {
            s += "int value = 42; char *p = \"abc\"; x += p[0]; ";
        }
        s.push_back('\0');
        ok &= verify_case("reg_long_single_line_100kb", s, 1, true);
    }

    // ---- Trailing '\' before NUL must not eat TU separator ----
    {
        std::string s = "char *x=\"a\\";
        s.push_back('\0');
        s += "int y;";
        s.push_back('\0');
        uint32_t tokens = 0, eofs = 0;
        bool cok = verify_case("reg_trailing_bslash_nul", s, 2, false, &tokens, nullptr, &eofs);
        ok &= cok;
        if (eofs != 2u) {
            printf("  reg_trailing_bslash_nul: expected 2 EOFs, got %u (tokens=%u)\n", eofs, tokens);
            ok = false;
        }
    }

    // ---- Unterminated block comment without NUL must not emit 'c' ----
    {
        std::string s = "int a; /* abc"; // no trailing NUL
        uint32_t tokens = 0;
        ok &= verify_case("reg_unterm_block_no_nul", s, 1, false, &tokens);
        if (tokens != 3u) {
            printf("  reg_unterm_block_no_nul: expected 3 tokens, got %u\n", tokens);
            ok = false;
        }
    }

    // ---- Stale scratch: warmup 3 EOFs then 2-EOF buffer with num_tus=3 ----
    {
        std::string warm = "int a;";
        warm.push_back('\0');
        warm += "int b;"; warm.push_back('\0');
        warm += "int c;"; warm.push_back('\0');
        ok &= verify_case("reg_stale_warmup_3eof", warm, 3, true);

        std::string two = "int a;";
        two.push_back('\0');
        two += "int b;"; two.push_back('\0');
        ok &= verify_case("reg_stale_2eof_3tus", two, 3, false);
        uint32_t eofs = 0;
        ok &= verify_case("reg_stale_2eof_3tus_recheck", two, 3, false, nullptr, nullptr, &eofs);
        if (eofs != 2u) {
            printf("  reg_stale_2eof_3tus: expected 2 EOFs, got %u\n", eofs);
            ok = false;
        }
    }

    // ---- Negative brace depth collision: }{ {}} ----
    {
        std::string s = "}{{}}";
        s.push_back('\0');
        uint32_t unmatched = 0;
        ok &= verify_case("reg_negative_depth_mismatch", s, 1, false, nullptr, &unmatched);
        if (unmatched != 1u) {
            printf("  reg_negative_depth_mismatch: expected 1 unmatched brace, got %u\n", unmatched);
            ok = false;
        }
    }

    // ---- Balanced 70,000-deep braces (wide 64-bit key path) ----
    {
        std::string s;
        s.reserve(140020);
        s.append(70000, '{');
        s += "int x;";
        s.append(70000, '}');
        s.push_back('\0');
        ok &= verify_case("reg_deep_braces_70000", s, 1, true);
    }

    // ---- 65,536 TUs (wide key path, > 65535 TUs) ----
    {
        std::string s;
        s.reserve(65545);
        s.append(65535, '\0');
        s += "{ int x; }";
        s.push_back('\0'); // 65536 EOFs / TUs
        ok &= verify_case("reg_tus_65536", s, 65536, true);
    }

    if (!ok) g_any_fail = true;
    return ok;
}

static bool test_float_conversion() {
    struct FCase {
        const char* text;
        uint64_t expected_bits;
        uint16_t expected_flags;
    };
    const FCase cases[] = {
        { "0x1p2147483648",              0x7FF0000000000000ULL, 0 },
        { "10000000000000000000e-340",   0x00000000000000CAULL, 0 },
        { "1.5e-3f",                      0x3F589374BC6A7EFAULL, TF_FLOAT32 },
        { "0x1.fp+3",                     0x402F000000000000ULL, 0 },
        { "-0.0",                         0x8000000000000000ULL, 0 },
        { "0.0",                          0x0000000000000000ULL, 0 },
        { "0.0L",                         0x0000000000000000ULL, TF_LDOUBLE },
    };
    const int ncases = (int)(sizeof(cases) / sizeof(cases[0]));
    uint64_t mism = 0;
    for (int ci = 0; ci < ncases; ci++) {
        const char* t = cases[ci].text;
        uint32_t len = (uint32_t)strlen(t);
        bool is_hex = (len >= 2u && t[0] == '0' && (t[1] == 'x' || t[1] == 'X'));
        uint64_t bits = 0;
        uint16_t fl = 0;
        host_parse_float_token(t, len, is_hex, bits, fl);
        if (bits != cases[ci].expected_bits || fl != cases[ci].expected_flags) {
            printf("  float mismatch '%s': got bits=%016llx flags=%u exp bits=%016llx flags=%u\n",
                   t, (unsigned long long)bits, fl,
                   (unsigned long long)cases[ci].expected_bits, cases[ci].expected_flags);
            mism++;
        }
        uint8_t nk = 0;
        uint64_t nv = 0;
        uint16_t nf = 0;
        host_parse_number_token(t, len, nk, nv, nf);
        if (nk != TK_FLOAT || nv != cases[ci].expected_bits || nf != cases[ci].expected_flags) {
            printf("  number float mismatch '%s': kind=%u bits=%016llx flags=%u\n",
                   t, nk, (unsigned long long)nv, nf);
            mism++;
        }
    }
    bool ok = (mism == 0);
    printf("[%s] Float IEEE-754 bit patterns (%d cases): %llu mismatches\n",
           ok ? "PASS" : "FAIL", ncases, (unsigned long long)mism);
    if (!ok) g_any_fail = true;
    return ok;
}

// ============================================================
// Test 3: Real repo source files
// ============================================================
struct RepoFiles {
    std::vector<std::string> names;
    std::vector<std::string> contents;

    void load(const std::vector<std::string>& rels) {
        names = rels;
        contents.clear();
        for (const auto& r : rels) contents.push_back(read_file_string(repo_file(r)));
    }
};

static bool test_real_repo_files() {
    bool ok = true;
    RepoFiles rf;
    rf.load({
        "tests/c99_torture.c",
        "tests/kernel_features_test.c",
        "tests/asm_torture.c",
        "src/gpucc_client.c",
        "include/float.h",
        "include/limits.h",
        "include/stdarg.h",
        "include/stdatomic.h",
        "include/stdbool.h",
        "include/stddef.h",
        "include/stdint.h",
    });

    // Individual required files as single TUs
    for (int idx : { 0, 1, 2 }) {
        std::string src = rf.contents[idx];
        src.push_back('\0');
        ok &= verify_case(rf.names[idx], src, 1, true);
    }

    // Multi-TU batch combining all of the above
    {
        std::string src;
        for (const auto& c : rf.contents) {
            src += c;
            src.push_back('\0');
        }
        ok &= verify_case("multi_tu_repo_batch", src, (uint32_t)rf.contents.size(), true);
    }
    return ok;
}

// ============================================================
// Large-scale (~1 MB) multi-TU full field-by-field verification
// ============================================================
static bool test_large_scale_verify() {
    RepoFiles rf;
    rf.load({
        "tests/c99_torture.c",
        "tests/kernel_features_test.c",
        "tests/asm_torture.c",
        "src/gpucc_client.c",
        "include/float.h",
        "include/limits.h",
        "include/stdarg.h",
        "include/stdatomic.h",
        "include/stdbool.h",
        "include/stddef.h",
        "include/stdint.h",
    });
    size_t batch_bytes = 0;
    for (const auto& c : rf.contents) batch_bytes += c.size() + 1;
    const size_t target = 1024u * 1024u;
    std::string src;
    src.reserve(target + batch_bytes + 16);
    uint32_t num_tus = 0;
    while (src.size() < target) {
        for (const auto& c : rf.contents) {
            src += c;
            src.push_back('\0');
            num_tus++;
        }
    }
    bool ok = verify_case("large_1mb_multi_tu", src, num_tus, true);
    if (!ok) g_any_fail = true;
    return ok;
}

// ============================================================
// Benchmark: ~10 MB and ~50 MB multi-TU buffers
// ============================================================
static void run_benchmark() {
    RepoFiles rf;
    rf.load({
        "tests/c99_torture.c",
        "tests/kernel_features_test.c",
        "tests/asm_torture.c",
        "src/gpucc_client.c",
        "include/float.h",
        "include/limits.h",
        "include/stdarg.h",
        "include/stdatomic.h",
        "include/stdbool.h",
        "include/stddef.h",
        "include/stdint.h",
    });
    size_t batch_bytes = 0;
    for (const auto& c : rf.contents) batch_bytes += c.size() + 1;

    const size_t targets[2] = { 10u * 1024u * 1024u, 50u * 1024u * 1024u };
    printf("\n");
    printf("============================================================\n");
    printf("Apple Metal Phase 1 Benchmark (%s)\n", [[metal_device() name] UTF8String]);
    printf("============================================================\n");

    for (int ti = 0; ti < 2; ti++) {
        size_t target = targets[ti];
        size_t expected_repeats = (target + batch_bytes - 1u) / batch_bytes;
        uint32_t max_repeats = 65535u / (uint32_t)rf.contents.size();
        if (expected_repeats > max_repeats) expected_repeats = max_repeats;

        std::string src;
        src.reserve(expected_repeats * batch_bytes + 16);
        uint32_t num_tus = 0;
        for (size_t rep = 0; rep < expected_repeats; rep++) {
            for (const auto& c : rf.contents) {
                src += c;
                src.push_back('\0');
                num_tus++;
            }
        }

        MetalTokenStreamSoA ts{};
        metal_ts_set_source(ts, src.data(), (uint32_t)src.size());
        id<MTLBuffer> tus_buf = [metal_device() newBufferWithLength:(size_t)num_tus * sizeof(TuDesc)
                                                             options:MTLResourceStorageModeShared];
        init_tus(tus_buf, num_tus);

        // Warmup 3 runs
        for (int r = 0; r < 3; r++) {
            double dfa_ms = 0, tok_ms = 0, idx_ms = 0;
            run_gpu_data_parallel_lexer(ts, tus_buf, num_tus, dfa_ms, tok_ms);
            run_gpu_structural_indexer_metal(ts, tus_buf, num_tus, idx_ms);
        }

        // Timed 5 runs: record both GPU timestamps and true end-to-end wall time
        // (includes command buffer submission/wait and the Host FP64 post-pass).
        const int NRUNS = 5;
        std::vector<double> dfa_t, tok_t, idx_t, wall_t;
        for (int r = 0; r < NRUNS; r++) {
            double dfa_ms = 0, tok_ms = 0, idx_ms = 0;
            auto w0 = std::chrono::high_resolution_clock::now();
            run_gpu_data_parallel_lexer(ts, tus_buf, num_tus, dfa_ms, tok_ms);
            run_gpu_structural_indexer_metal(ts, tus_buf, num_tus, idx_ms);
            auto w1 = std::chrono::high_resolution_clock::now();
            double wall_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
            dfa_t.push_back(dfa_ms);
            tok_t.push_back(tok_ms);
            idx_t.push_back(idx_ms);
            wall_t.push_back(wall_ms);
        }
        double dfa_avg = 0, tok_avg = 0, idx_avg = 0, wall_avg = 0;
        for (int r = 0; r < NRUNS; r++) {
            dfa_avg += dfa_t[r];
            tok_avg += tok_t[r];
            idx_avg += idx_t[r];
            wall_avg += wall_t[r];
        }
        dfa_avg /= NRUNS;
        tok_avg /= NRUNS;
        idx_avg /= NRUNS;
        wall_avg /= NRUNS;
        double total_gpu = dfa_avg + tok_avg + idx_avg;

        uint32_t gpu_tokens = ts.total_tokens;
        uint32_t unmatched = 0;
        uint32_t top_braces = 0;
        for (uint32_t i = 0; i < ts.total_tokens; i++) {
            if ((ts.d_kind[i] == TK_LBRACE || ts.d_kind[i] == TK_RBRACE) &&
                ts.d_match[i] == UINT32_MAX) unmatched++;
            if (ts.d_kind[i] == TK_LBRACE && ts.d_depth[i] == 0) top_braces++;
        }

        // Release GPU token buffers before CPU oracle to reduce peak memory.
        metal_ts_release(ts);
        [tus_buf release];

        // Single-threaded CPU reference timing and token count check
        auto c0 = std::chrono::high_resolution_clock::now();
        CpuRefResult ref = cpu_ref_lex_and_index(src.data(), (uint32_t)src.size(), num_tus);
        auto c1 = std::chrono::high_resolution_clock::now();
        double cpu_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();

        bool count_ok = (gpu_tokens == (uint32_t)ref.tokens.size());
        bool ok = count_ok && unmatched == 0;

        double gb = (double)src.size() / 1e9;
        double dfa_gbs = gb / (dfa_avg / 1e3 + 1e-9);
        double mtoks = ((double)gpu_tokens / 1e6) / (total_gpu / 1e3 + 1e-9);
        double speedup_gpu = cpu_ms / (total_gpu + 1e-9);
        double speedup_wall = cpu_ms / (wall_avg + 1e-9);

        printf("\n--- Target ~%d MB (actual %.2f MB, TUs=%u, tokens=%u, top_braces=%u) ---\n",
               (int)(target / (1024 * 1024)), (double)src.size() / (1024.0 * 1024.0),
               num_tus, gpu_tokens, top_braces);
        printf("GPU_DFA   : %8.3f ms  (%.2f GB/s)\n", dfa_avg, dfa_gbs);
        printf("GPU_Tok   : %8.3f ms\n", tok_avg);
        printf("GPU_Idx   : %8.3f ms\n", idx_avg);
        printf("Total_GPU : %8.3f ms  (%.2f M tok/s)\n", total_gpu, mtoks);
        printf("Total_Wall: %8.3f ms  (end-to-end incl. CB submit/wait + Host FP64 post-pass)\n", wall_avg);
        printf("CPU_ref   : %8.3f ms  (single-thread lex+index)\n", cpu_ms);
        printf("Speedup   : %8.2fx (GPU timestamps) / %.2fx (true wall-clock)\n",
               speedup_gpu, speedup_wall);
        printf("Verify    : tokens GPU=%u CPU=%zu (%s), unmatched braces=%u (%s)\n",
               gpu_tokens, ref.tokens.size(), count_ok ? "MATCH" : "MISMATCH",
               unmatched, unmatched == 0 ? "OK" : "FAIL");
        if (!ok) g_any_fail = true;
    }
}

// ============================================================
// Main
// ============================================================
int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) bench = true;
    }
    // Initialize Metal device + primitive pipelines early (also prints device).
    @autoreleasepool {
        id<MTLDevice> dev = metal_device();
        printf("Metal device: %s\n", [[dev name] UTF8String]);
        if (bench) {
            metal_prim();
            run_benchmark();
        } else {
            bool ok1 = test_primitives();
            printf("\n");
            bool ok2 = test_edge_cases();
            printf("\n");
            bool ok3 = test_real_repo_files();
            printf("\n");
            bool ok4 = test_regressions();
            printf("\n");
            bool ok5 = test_float_conversion();
            printf("\n");
            bool ok6 = test_large_scale_verify();
            printf("\n============================================================\n");
            printf("Phase 1 Metal Test Summary: primitives=%s edge_cases=%s real_files=%s regressions=%s float=%s large_1mb=%s total_mismatches=%llu\n",
                   ok1 ? "PASS" : "FAIL", ok2 ? "PASS" : "FAIL", ok3 ? "PASS" : "FAIL",
                   ok4 ? "PASS" : "FAIL", ok5 ? "PASS" : "FAIL", ok6 ? "PASS" : "FAIL",
                   (unsigned long long)g_total_mismatches);
            if (!ok1 || !ok2 || !ok3 || !ok4 || !ok5 || !ok6 || g_any_fail) {
                printf("RESULT: FAIL\n");
                return 1;
            }
            printf("RESULT: ALL TESTS PASSED (0 mismatches)\n");
        }
    }
    if (g_any_fail) return 1;
    return 0;
}
