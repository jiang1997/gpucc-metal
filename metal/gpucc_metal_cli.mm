#include "gpu_compiler_metal.h"
#include "gpu_arm64_macho_metal.h"
#include "metal_primitives.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <string>
#include <vector>
#include <unistd.h>

#ifndef METAL_SRC_DIR
#define METAL_SRC_DIR "."
#endif
#ifndef GPUCC_REPO_DIR
#define GPUCC_REPO_DIR ".."
#endif

static std::string sh_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

static std::string base_object_name(const std::string& path) {
    size_t slash = path.find_last_of('/');
    std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t dot = base.find_last_of('.');
    if (dot != std::string::npos && dot > 0) base = base.substr(0, dot);
    return base + ".o";
}

static void print_profile(const GpuccProfile& p, double link_ms) {
    fprintf(stderr, "=== gpucc-metal profile ===\n");
    fprintf(stderr, "  TUs: %u  tokens: %u  functions: %u  IR ops: %llu\n",
            p.num_tus, p.num_tokens, p.num_funcs,
            (unsigned long long)p.total_ir_ops);
    fprintf(stderr, "  code words: %llu  object bytes: %llu\n",
            (unsigned long long)p.total_code_words,
            (unsigned long long)p.total_obj_bytes);
    fprintf(stderr, "  vfs:              %8.3f ms wall\n", p.vfs_ms);
    fprintf(stderr, "  frontend:         %8.3f ms GPU  %8.3f ms wall\n",
            p.frontend_gpu_ms, p.frontend_wall_ms);
    fprintf(stderr, "  --- frontend sub-stages ---\n");
    fprintf(stderr, "  pp pass0:         %8.3f ms GPU\n", p.pp_pass0_ms);
    fprintf(stderr, "  pp pass1:         %8.3f ms GPU\n", p.pp_pass1_ms);
    fprintf(stderr, "  pp pass2:         %8.3f ms GPU\n", p.pp_pass2_ms);
    fprintf(stderr, "  lex dfa:          %8.3f ms GPU\n", p.lex_dfa_ms);
    fprintf(stderr, "  lex tok:          %8.3f ms GPU\n", p.lex_tok_ms);
    fprintf(stderr, "  struct index:     %8.3f ms GPU\n", p.struct_idx_ms);
    fprintf(stderr, "  pp chunks:        %u  total pp bytes: %u\n",
            p.total_chunks, p.total_pp_bytes);
    fprintf(stderr, "  decl pass:        %8.3f ms GPU  %8.3f ms wall\n",
            p.decl_gpu_ms, p.decl_wall_ms);
    fprintf(stderr, "  func codegen:     %8.3f ms GPU  %8.3f ms wall\n",
            p.codegen_gpu_ms, p.codegen_wall_ms);
    fprintf(stderr, "  --- stage 5 host sub-stages ---\n");
    fprintf(stderr, "  host build+remap: %8.3f ms wall\n", p.host_build_ms);
    fprintf(stderr, "  arm64 lowering:   %8.3f ms GPU\n", p.lower_gpu_ms);
    fprintf(stderr, "  macho emit:       %8.3f ms GPU\n", p.macho_gpu_ms);
    fprintf(stderr, "  backend total:    %8.3f ms wall\n", p.backend_wall_ms);
    fprintf(stderr, "  stage 5a custom:  %8.3f ms wall\n", p.custom_sec_ms);
    fprintf(stderr, "  stage 5b asm:     %8.3f ms wall\n", p.asm_merge_ms);
    if (link_ms > 0.0) fprintf(stderr, "  link (clang):     %8.3f ms wall\n", link_ms);
    double accounted = p.vfs_ms + p.frontend_wall_ms + p.decl_wall_ms +
                       p.codegen_wall_ms + p.host_build_ms + p.backend_wall_ms +
                       p.custom_sec_ms + p.asm_merge_ms;
    fprintf(stderr, "  residual/other:   %8.3f ms wall\n", p.total_wall_ms - accounted);
    fprintf(stderr, "  total wall:       %8.3f ms\n", p.total_wall_ms + link_ms);
    uint64_t ah = 0, am = 0;
    metal_binary_archive_stats(&ah, &am);
    fprintf(stderr, "  pipeline cache:   %llu hits, %llu misses\n",
            (unsigned long long)ah, (unsigned long long)am);
}

int main(int argc, char** argv) {
    GpuccCompileOptions opts;
    std::vector<std::string> inputs;
    std::string out_path;
    bool compile_only = false;
    bool emit_profile = false;
    bool unsigned_char = false;
    bool char_signed_explicit = false;
    bool emit_elf64 = false;
    bool pic = false;
    bool nostdinc = false;
    bool general_regs_only = false;
    bool auto_var_init_zero = false;
    bool outdir_tree = false;
    std::string outdir;
    std::vector<std::string> user_inc;
    std::vector<std::string> defines;
    std::vector<std::string> force_includes;
    std::vector<std::string> link_args;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-c") { compile_only = true; continue; }
        if (a == "--profile") { emit_profile = true; continue; }
        if (a == "-funsigned-char") { unsigned_char = true; char_signed_explicit = true; continue; }
        if (a == "-fsigned-char") { unsigned_char = false; char_signed_explicit = true; continue; }
        if (a == "-fPIC" || a == "-fpic") { pic = true; continue; }
        if (a == "-fno-pic" || a == "-fno-pie") { pic = false; continue; }
        if (a == "-ftrivial-auto-var-init=zero") { auto_var_init_zero = true; continue; }
        if (a == "-ftrivial-auto-var-init=uninitialized" ||
            a == "-ftrivial-auto-var-init=pattern") { auto_var_init_zero = false; continue; }
        if (a == "-melf64" || a == "--target=aarch64-elf" || a == "--target=aarch64-linux-gnu" ||
            a == "--target=aarch64-none-elf") { emit_elf64 = true; continue; }
        if (a == "-nostdinc") { nostdinc = true; continue; }
        if (a == "-mgeneral-regs-only") { general_regs_only = true; continue; }
        if (a == "--outdir") {
            if (i + 1 >= argc) { fprintf(stderr, "gpucc-metal: --outdir requires an argument\n"); return 1; }
            outdir = argv[++i]; continue;
        }
        if (a == "--outdir-tree") { outdir_tree = true; continue; }
        if (a == "-T") {
            if (i + 1 >= argc) { fprintf(stderr, "gpucc-metal: -T requires an argument\n"); return 1; }
            link_args.push_back("-T");
            link_args.push_back(argv[++i]); continue;
        }
        if (a == "-include") {
            if (i + 1 >= argc) { fprintf(stderr, "gpucc-metal: -include requires an argument\n"); return 1; }
            force_includes.push_back(argv[++i]); continue;
        }
        if (a == "-mno-sse" || a == "-mno-mmx" || a == "-mno-red-zone" ||
            a == "-fno-strict-aliasing" || a == "-fwrapv" || a == "-fno-common" ||
            a == "-fno-pie" || a == "-fPIC" || a == "-fpic" || a == "-pipe" ||
            a == "-ffreestanding" || a == "-mstrict-align" ||
            a == "-g" || a == "-O0" || a == "-O1" || a == "-O2" || a == "-O3" || a == "-Os" ||
            a.rfind("-std=", 0) == 0 || a.rfind("-fno-", 0) == 0 ||
            a.rfind("-mcmodel=", 0) == 0 || a.rfind("-march=", 0) == 0 ||
            a.rfind("-mcpu=", 0) == 0 || a.rfind("-mabi=", 0) == 0) {
            continue;
        }
        if (a == "-o") {
            if (i + 1 >= argc) { fprintf(stderr, "gpucc-metal: -o requires an argument\n"); return 1; }
            out_path = argv[++i]; continue;
        }
        if (a == "-I") {
            if (i + 1 >= argc) { fprintf(stderr, "gpucc-metal: -I requires an argument\n"); return 1; }
            user_inc.push_back(argv[++i]); continue;
        }
        if (a.rfind("-I", 0) == 0 && a.size() > 2) { user_inc.push_back(a.substr(2)); continue; }
        if (a == "-D") {
            if (i + 1 >= argc) { fprintf(stderr, "gpucc-metal: -D requires an argument\n"); return 1; }
            defines.push_back(argv[++i]); continue;
        }
        if (a.rfind("-D", 0) == 0 && a.size() > 2) { defines.push_back(a.substr(2)); continue; }
        if (a.rfind("-l", 0) == 0 || a.rfind("-L", 0) == 0 || a.rfind("-W", 0) == 0) {
            link_args.push_back(a); continue;
        }
        if (!a.empty() && a[0] == '-') {
            fprintf(stderr, "gpucc-metal: unknown option: %s\n", a.c_str());
            return 1;
        }
        inputs.push_back(a);
    }
    if (inputs.empty()) {
        fprintf(stderr, "usage: gpucc-metal [-c] [-o <out>] [-I <dir>]... [-D <macro>[=<val>]]... [--profile] <file1.c> [file2.c ...]\n");
        return 1;
    }

    opts.input_files = inputs;
    opts.defines = defines;
    opts.force_includes = force_includes;
    opts.link_args = link_args;
    opts.output_path = out_path;
    opts.compile_only = compile_only;
    opts.emit_profile = emit_profile;
    // AArch64 SysV/Linux ABI: plain char is unsigned by default on ELF64 targets.
    opts.unsigned_char = (emit_elf64 && !char_signed_explicit) ? true : unsigned_char;
    opts.emit_elf64 = emit_elf64;
    opts.pic = pic;
    opts.nostdinc = nostdinc;
    opts.general_regs_only = general_regs_only;
    opts.auto_var_init_zero = auto_var_init_zero;
    opts.include_dirs = user_inc;
    if (!nostdinc) {
        if (!emit_elf64) opts.include_dirs.push_back(std::string(METAL_SRC_DIR) + "/include_darwin");
        opts.include_dirs.push_back(std::string(GPUCC_REPO_DIR) + "/include");
    }

    MetalMachoOutput macho;
    GpuccProfile prof;
    std::string err;
    if (!gpucc_compile_metal(opts, macho, &prof, &err)) {
        fprintf(stderr, "gpucc-metal: %s\n", err.c_str());
        return 1;
    }

    double link_ms = 0.0;
    if (compile_only) {
        uint32_t written = 0u, skipped = 0u;
        for (uint32_t t = 0; t < macho.num_tus; t++) {
            if (t < macho.failed_tus.size() && macho.failed_tus[t]) {
                skipped++;
                continue;
            }
            std::string outp;
            if (!outdir.empty() && outdir_tree) {
                std::string rel = inputs[t];
                while (rel.rfind("./", 0) == 0) rel = rel.substr(2);
                while (!rel.empty() && rel[0] == '/') rel = rel.substr(1);
                size_t dot = rel.find_last_of('.');
                if (dot != std::string::npos) rel = rel.substr(0, dot) + ".o";
                else rel += ".o";
                outp = outdir + "/" + rel;
                std::error_code ec;
                std::filesystem::create_directories(std::filesystem::path(outp).parent_path(), ec);
            } else if (!outdir.empty()) outp = outdir + "/" + base_object_name(inputs[t]);
            else if (!out_path.empty() && macho.num_tus == 1u) outp = out_path;
            else if (!out_path.empty()) outp = out_path + "." + std::to_string(t) + ".o";
            else outp = base_object_name(inputs[t]);
            if (!write_macho_file(macho, t, outp)) {
                fprintf(stderr, "gpucc-metal: failed to write %s\n", outp.c_str());
                return 1;
            }
            written++;
        }
        if (skipped > 0u) {
            fprintf(stderr, "[BEST_EFFORT] wrote %u / %u objects (%u failed)\n",
                    written, macho.num_tus, skipped);
        }
    } else {
        std::vector<std::string> temps;
        auto unlink_temps = [&]() {
            for (const auto& t : temps) unlink(t.c_str());
        };
        for (uint32_t t = 0; t < macho.num_tus; t++) {
            const char* tmpdir = getenv("TMPDIR");
            if (!tmpdir || !*tmpdir) tmpdir = "/tmp";
            std::string tmpl = std::string(tmpdir) + "/gpucc_obj_XXXXXX.o";
            std::vector<char> buf(tmpl.begin(), tmpl.end());
            buf.push_back('\0');
            int fd = mkstemps(buf.data(), 2);
            if (fd < 0) {
                unlink_temps();
                fprintf(stderr, "gpucc-metal: mkstemps failed\n");
                return 1;
            }
            close(fd);
            std::string p = buf.data();
            if (!write_macho_file(macho, t, p)) {
                unlink(p.c_str());
                unlink_temps();
                fprintf(stderr, "gpucc-metal: failed to write temp object\n");
                return 1;
            }
            temps.push_back(p);
        }
        std::string out = out_path.empty() ? "a.out" : out_path;
        std::string ld_elf = (access("/opt/homebrew/bin/aarch64-elf-ld", X_OK) == 0)
            ? "/opt/homebrew/bin/aarch64-elf-ld" : "aarch64-elf-ld";
        std::string cmd = emit_elf64 ? ld_elf : "/usr/bin/clang -arch arm64";
        for (const auto& la : link_args) cmd += " " + sh_quote(la);
        for (const auto& t : temps) cmd += " " + sh_quote(t);
        cmd += " -o " + sh_quote(out);
        auto tl0 = std::chrono::high_resolution_clock::now();
        int rc = system(cmd.c_str());
        auto tl1 = std::chrono::high_resolution_clock::now();
        link_ms = std::chrono::duration<double, std::milli>(tl1 - tl0).count();
        for (const auto& t : temps) unlink(t.c_str());
        if (rc != 0) {
            fprintf(stderr, "gpucc-metal: link failed: %s\n", cmd.c_str());
            return 1;
        }
    }
    if (emit_profile) print_profile(prof, link_ms);
    return 0;
}
