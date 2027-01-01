#pragma once

#include "codegen_types_metal.h"
#include "common_metal.h"
#include "gpu_arm64_macho_metal.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

// ============================================================
// Host-side ARM64 Extended Inline Assembly & File-Scope Asm Emitter
// ============================================================
// Only invoked for TUs that actually contain file-scope asm(...) or
// function-body inline asm statements (ZERO cost for pure-C TUs).

struct HostAsmSiteInfo {
    std::string sym_name;     // e.g. "Lasm$4$0" (or "_Lasm$4$0" on Mach-O)
    uint32_t unique_id = 0;   // unique per-site number for %=
    CgAsmSite site{};
    std::vector<CgAsmOp> ops;
};

static inline std::string asm_unescape_c_str(const char* src, uint32_t off, uint32_t len) {
    std::string out;
    if (len < 2u) return out;
    uint32_t i = 0u;
    // Skip optional L/u/U/u8 prefix before opening quote
    while (i < len && src[off + i] != '"') i++;
    if (i >= len) return out;
    i++; // skip '"'
    uint32_t end = len;
    while (end > i && src[off + end - 1u] != '"') end--;
    if (end > i) end--; // strip closing '"'
    out.reserve(end - i);
    while (i < end) {
        char c = src[off + i++];
        if (c == '\\' && i < end) {
            char e = src[off + i++];
            switch (e) {
                case 'n': out.push_back('\n'); break;
                case 't': out.push_back('\t'); break;
                case 'r': out.push_back('\r'); break;
                case '\\': out.push_back('\\'); break;
                case '"': out.push_back('"'); break;
                case '\'': out.push_back('\''); break;
                case '0': case '1': case '2': case '3':
                case '4': case '5': case '6': case '7': {
                    int v = e - '0';
                    int digits = 1;
                    while (digits < 3 && i < end) {
                        char h = src[off + i];
                        if (h < '0' || h > '7') break;
                        v = (v << 3) | (h - '0');
                        i++;
                        digits++;
                    }
                    out.push_back((char)v);
                    break;
                }
                case 'x': {
                    int v = 0;
                    while (i < end) {
                        char h = src[off + i];
                        int d = -1;
                        if (h >= '0' && h <= '9') d = h - '0';
                        else if (h >= 'a' && h <= 'f') d = 10 + (h - 'a');
                        else if (h >= 'A' && h <= 'F') d = 10 + (h - 'A');
                        else break;
                        v = (v << 4) | d;
                        i++;
                    }
                    out.push_back((char)v);
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

// Collect file-scope `asm("...");` statements in TU [tok_start, tok_end).
static inline std::vector<std::string> asm_extract_file_scope(
    const MetalTokenStreamSoA& ts, uint32_t tok_start, uint32_t tok_end)
{
    std::vector<std::string> res;
    int brace_depth = 0;
    int paren_depth = 0;
    for (uint32_t t = tok_start; t < tok_end; t++) {
        uint8_t k = ts.d_kind[t];
        if (k == TK_LBRACE) { brace_depth++; continue; }
        if (k == TK_RBRACE) { if (brace_depth > 0) brace_depth--; continue; }
        if (k == TK_LPAREN) { paren_depth++; continue; }
        if (k == TK_RPAREN) { if (paren_depth > 0) paren_depth--; continue; }
        if (brace_depth == 0 && paren_depth == 0 && k == TK_ASM) {
            // Skip asm labels attached to declarations (preceded by ident, ')', or ']')
            if (t > tok_start) {
                uint8_t pk = ts.d_kind[t - 1u];
                if (pk == TK_IDENT || pk == TK_RPAREN || pk == TK_RBRACK) continue;
            }
            uint32_t p = t + 1u;
            if (p < tok_end && ts.d_kind[p] == TK_LPAREN) {
                uint32_t rp = p;
                int d = 1;
                for (uint32_t q = p + 1u; q < tok_end && d > 0; q++) {
                    if (ts.d_kind[q] == TK_LPAREN) d++;
                    else if (ts.d_kind[q] == TK_RPAREN) {
                        d--;
                        if (d == 0) rp = q;
                    }
                }
                if (rp > p && rp < tok_end) {
                    std::string s;
                    for (uint32_t q = p + 1u; q < rp; q++) {
                        if (ts.d_kind[q] == TK_STR) {
                            s += asm_unescape_c_str(ts.d_src, ts.d_off[q], ts.d_len[q]);
                        }
                    }
                    if (!s.empty()) res.push_back(s);
                    t = rp;
                }
            }
        }
    }
    return res;
}

static inline std::string asm_reg_name(int reg, bool is32) {
    return std::string(is32 ? "w" : "x") + std::to_string(reg);
}

// Build complete ARM64 assembly source for one TU's file-scope asm and inline-asm helpers.
static inline bool asm_build_tu_source(
    const MetalTokenStreamSoA& ts,
    const std::vector<std::string>& file_asms,
    const std::vector<HostAsmSiteInfo>& sites,
    bool emit_elf64,
    std::string& out_src,
    std::string& out_error)
{
    out_src.clear();
    out_error.clear();
    std::string out;
    out.reserve(4096);

    for (const auto& fa : file_asms) {
        out += fa;
        if (fa.empty() || fa.back() != '\n') out += '\n';
    }

    if (!sites.empty()) {
        out += "\n.text\n.p2align 2\n";
    }

    for (const auto& si : sites) {
        const CgAsmSite& s = si.site;
        const auto& ops = si.ops;
        const uint32_t nops = (uint32_t)ops.size();
        const bool is_goto = (s.flags & 1u) != 0u;

        // Gather goto label names
        std::vector<std::string> goto_names;
        if (is_goto && s.goto_start < s.goto_end) {
            for (uint32_t q = s.goto_start; q < s.goto_end; q++) {
                if (ts.d_kind[q] == TK_IDENT) {
                    goto_names.emplace_back(ts.d_src + ts.d_off[q], (size_t)ts.d_len[q]);
                }
            }
        }

        // Gather clobbered general-purpose registers (x0..x28).
        // We always save x29, x30, x19, x20 (x19 holds &asm_args[0]).
        uint32_t save_mask = (1u << 19) | (1u << 20);
        uint32_t clob_mask = 0u;
        if (s.clob_start < s.clob_end) {
            for (uint32_t q = s.clob_start; q < s.clob_end; q++) {
                if (ts.d_kind[q] != TK_STR) continue;
                std::string cl = asm_unescape_c_str(ts.d_src, ts.d_off[q], ts.d_len[q]);
                if (cl.size() >= 2 && (cl[0] == 'x' || cl[0] == 'w' || cl[0] == 'r')) {
                    int rn = atoi(cl.c_str() + 1);
                    if (rn >= 19 && rn <= 28) save_mask |= (1u << rn);
                    if (rn >= 0 && rn <= 28) clob_mask |= (1u << rn);
                }
            }
        }

        // Assign distinct scratch registers:
        // Pass 0: pre-bind explicit local register variables (register ... asm("xN"))
        std::vector<int> op_reg(nops, -1);
        uint32_t used_regs = clob_mask;
        for (uint32_t i = 0; i < nops; i++) {
            if (ops[i].kind == 0u && ops[i].fixed_reg >= 0 && ops[i].fixed_reg <= 28) {
                int fr = (int)ops[i].fixed_reg;
                op_reg[i] = fr;
                used_regs |= (1u << fr);
                if (fr >= 19 && fr <= 28) save_mask |= (1u << fr);
            }
        }
        auto alloc_reg = [&]() -> int {
            for (int r = 0; r <= 15; r++) {
                if ((used_regs & (1u << r)) == 0u) {
                    used_regs |= (1u << r);
                    return r;
                }
            }
            for (int r = 20; r <= 27; r++) {
                if ((used_regs & (1u << r)) == 0u) {
                    used_regs |= (1u << r);
                    save_mask |= (1u << r);
                    return r;
                }
            }
            return 0;
        };
        // First pass: outputs & non-tied inputs & memory base pointers
        for (uint32_t i = 0; i < nops; i++) {
            if ((ops[i].kind == 0u || ops[i].kind == 1u) && op_reg[i] < 0) {
                op_reg[i] = alloc_reg();
            }
        }
        // Second pass: tied inputs share their target output's register
        for (uint32_t i = 0; i < nops; i++) {
            if (ops[i].kind == 3u) {
                uint32_t t = ops[i].tied_to;
                op_reg[i] = (t < nops && op_reg[t] >= 0) ? op_reg[t] : alloc_reg();
            }
        }

        // Build template string
        std::string tpl;
        for (uint32_t q = s.tpl_start; q < s.tpl_end; q++) {
            if (ts.d_kind[q] == TK_STR) {
                tpl += asm_unescape_c_str(ts.d_src, ts.d_off[q], ts.d_len[q]);
            }
        }

        // Build list of saved register pairs beyond (x29, x30)
        std::vector<int> saved_regs;
        for (int r = 19; r <= 28; r++) {
            if (save_mask & (1u << r)) saved_regs.push_back(r);
        }
        if ((saved_regs.size() & 1u) != 0u) {
            // Pick a distinct pad register in 19..28 not already in save_mask
            // so we never emit illegal `ldp x28, x28, [sp], #16`.
            int pad_reg = 28;
            for (int r = 28; r >= 19; r--) {
                if ((save_mask & (1u << r)) == 0u) { pad_reg = r; break; }
            }
            saved_regs.push_back(pad_reg);
        }

        // GNU inline asm numbering: each '+' inout output consumes an extra hidden
        // input operand slot, so numeric goto labels start at nops + num_inout.
        uint32_t num_inout = 0u;
        for (uint32_t i = 0; i < nops; i++) {
            if (ops[i].dir == 1u) num_inout++;
        }
        uint32_t goto_base = nops + num_inout;

        // Helper: emit operand substitution for operand index `idx` with modifier `mod`
        auto format_op = [&](uint32_t idx, char mod) -> std::string {
            if (idx >= nops) {
                // asm goto label by numeric index
                uint32_t gi = (idx >= goto_base) ? (idx - goto_base) : 0xFFFFFFFFu;
                if (gi < (uint32_t)goto_names.size()) {
                    return ".Lasm_gt_" + std::to_string(si.unique_id) + "_" + std::to_string(gi);
                }
                return "0";
            }
            const CgAsmOp& op = ops[idx];
            if (op.kind == 2u) {
                // Integer immediate: %c -> plain decimal, %n -> negated plain decimal
                long long v = (long long)op.imm_val;
                if (mod == 'c') return std::to_string(v);
                if (mod == 'n') return std::to_string(-v);
                return "#" + std::to_string(v);
            }
            if (op.kind == 4u) {
                // Symbol immediate
                std::string sym(ts.d_src + op.sym_off, (size_t)op.sym_len);
                if (!emit_elf64) sym = "_" + sym;
                return sym;
            }
            if (op.kind == 1u) {
                // Memory operand: address loaded into x<op_reg[idx]>
                return "[" + asm_reg_name(op_reg[idx], false) + "]";
            }
            // Register (or tied)
            if (mod == 'a') {
                return "[" + asm_reg_name(op_reg[idx], false) + "]";
            }
            bool is32 = (op.width <= 4u);
            if (mod == 'w') is32 = true;
            else if (mod == 'x') is32 = false;
            return asm_reg_name(op_reg[idx], is32);
        };

        auto find_named_op = [&](const std::string& nm) -> int {
            for (uint32_t i = 0; i < nops; i++) {
                if (ops[i].name_len == nm.size() &&
                    memcmp(ts.d_src + ops[i].name_off, nm.data(), nm.size()) == 0) {
                    return (int)i;
                }
            }
            for (uint32_t g = 0; g < (uint32_t)goto_names.size(); g++) {
                if (goto_names[g] == nm) return (int)(nops + g);
            }
            return -1;
        };

        // Perform template substitution
        std::string subst;
        subst.reserve(tpl.size() + 64);
        for (size_t i = 0; i < tpl.size(); ) {
            if (tpl[i] != '%') { subst.push_back(tpl[i++]); continue; }
            if (i + 1 >= tpl.size()) { subst.push_back(tpl[i++]); break; }
            char nxt = tpl[i + 1];
            if (nxt == '%') { subst.push_back('%'); i += 2; continue; }
            if (nxt == '=') { subst += std::to_string(si.unique_id); i += 2; continue; }
            size_t j = i + 1;
            char mod = 0;
            if (nxt == 'w' || nxt == 'x' || nxt == 'c' || nxt == 'n' || nxt == 'l' || nxt == 'a') {
                mod = nxt;
                j++;
            }
            if (j < tpl.size() && tpl[j] == '[') {
                size_t rb = tpl.find(']', j + 1);
                if (rb != std::string::npos) {
                    std::string nm = tpl.substr(j + 1, rb - (j + 1));
                    int idx = find_named_op(nm);
                    if (idx >= 0) {
                        if ((uint32_t)idx >= nops) {
                            subst += ".Lasm_gt_" + std::to_string(si.unique_id) + "_" +
                                     std::to_string((uint32_t)idx - nops);
                        } else if (mod == 'l') {
                            out_error = "inline asm: %l modifier on non-goto operand '" + nm + "'";
                            return false;
                        } else {
                            subst += format_op((uint32_t)idx, mod);
                        }
                        i = rb + 1;
                        continue;
                    }
                    out_error = "inline asm: unknown named operand '[" + nm + "]'";
                    return false;
                }
            } else if (j < tpl.size() && tpl[j] >= '0' && tpl[j] <= '9') {
                uint32_t idx = 0u;
                while (j < tpl.size() && tpl[j] >= '0' && tpl[j] <= '9') {
                    idx = idx * 10u + (uint32_t)(tpl[j] - '0');
                    j++;
                }
                if (idx < nops) {
                    if (mod == 'l') {
                        out_error = "inline asm: %l" + std::to_string(idx) +
                                    " does not reference a goto label";
                        return false;
                    }
                    subst += format_op(idx, mod);
                } else if (mod == 'l') {
                    if (idx < goto_base || idx - goto_base >= (uint32_t)goto_names.size()) {
                        out_error = "inline asm: numeric goto label index %l" +
                                    std::to_string(idx) + " out of range";
                        return false;
                    }
                    subst += ".Lasm_gt_" + std::to_string(si.unique_id) + "_" +
                             std::to_string(idx - goto_base);
                } else if (idx >= goto_base && idx - goto_base < (uint32_t)goto_names.size()) {
                    subst += ".Lasm_gt_" + std::to_string(si.unique_id) + "_" +
                             std::to_string(idx - goto_base);
                } else {
                    out_error = "inline asm: operand index %" + std::to_string(idx) +
                                " out of range (nops=" + std::to_string(nops) + ")";
                    return false;
                }
                i = j;
                continue;
            }
            subst.push_back(tpl[i++]);
        }

        // Emit function header
        std::string gsym = emit_elf64 ? si.sym_name : ("_" + si.sym_name);
        out += ".globl " + gsym + "\n";
        if (emit_elf64) out += ".type " + gsym + ", %function\n";
        out += gsym + ":\n";
        out += "  stp x29, x30, [sp, #-16]!\n";
        out += "  mov x29, sp\n";
        for (size_t k = 0; k < saved_regs.size(); k += 2) {
            out += "  stp x" + std::to_string(saved_regs[k]) + ", x" +
                   std::to_string(saved_regs[k + 1]) + ", [sp, #-16]!\n";
        }
        // Dedicated 16-byte stack slot holds &asm_args[0] so outputs can be stored
        // safely even if user assembly clobbers x19..x28 or binds a fixed_reg to x19.
        bool has_in_16 = false, has_out_16 = false;
        for (uint32_t i = 0; i < nops; i++) {
            if (ops[i].arg_slot == 0xFFu) continue;
            if ((ops[i].kind == 1u || ops[i].dir == 1u || ops[i].dir == 2u) && op_reg[i] == 16) has_in_16 = true;
            if ((ops[i].dir == 0u || ops[i].dir == 1u) && ops[i].kind == 0u && op_reg[i] == 16) has_out_16 = true;
        }
        int in_base = has_in_16 ? 17 : 16;
        int out_base = has_out_16 ? 17 : 16;
        out += "  sub sp, sp, #16\n";
        out += "  str x0, [sp]\n";
        out += "  mov x" + std::to_string(in_base) + ", x0\n";

        // Load inputs, inout initial values, and memory addresses from [x<in_base>, #slot*8].
        // Load any operand bound to in_base last (if both x16 and x17 were fixed).
        for (int pass = 0; pass < 2; pass++) {
            for (uint32_t i = 0; i < nops; i++) {
                const CgAsmOp& op = ops[i];
                if (op.arg_slot == 0xFFu) continue;
                if (op.kind == 1u || op.dir == 1u || op.dir == 2u) {
                    bool is_base = (op_reg[i] == in_base);
                    if ((pass == 0 && is_base) || (pass == 1 && !is_base)) continue;
                    out += "  ldr x" + std::to_string(op_reg[i]) + ", [x" +
                           std::to_string(in_base) + ", #" +
                           std::to_string((uint32_t)op.arg_slot * 8u) + "]\n";
                }
            }
        }

        // Emit user assembly body
        out += "  " + subst;
        if (subst.empty() || subst.back() != '\n') out += "\n";

        auto emit_store_and_ret = [&](uint32_t ret_code) {
            // Reload &asm_args[0] into x16/x17 (never collides with x0..x15/x19..x28 outputs).
            out += "  ldr x" + std::to_string(out_base) + ", [sp]\n";
            for (uint32_t i = 0; i < nops; i++) {
                const CgAsmOp& op = ops[i];
                if ((op.dir == 0u || op.dir == 1u) && op.kind == 0u && op.arg_slot != 0xFFu) {
                    out += "  str x" + std::to_string(op_reg[i]) + ", [x" +
                           std::to_string(out_base) + ", #" +
                           std::to_string((uint32_t)op.arg_slot * 8u) + "]\n";
                }
            }
            out += "  mov x0, #" + std::to_string(ret_code) + "\n";
            out += "  add sp, sp, #16\n";
            for (int k = (int)saved_regs.size() - 2; k >= 0; k -= 2) {
                out += "  ldp x" + std::to_string(saved_regs[k]) + ", x" +
                       std::to_string(saved_regs[k + 1]) + ", [sp], #16\n";
            }
            out += "  ldp x29, x30, [sp], #16\n";
            out += "  ret\n";
        };

        emit_store_and_ret(0u);
        for (uint32_t g = 0; g < (uint32_t)goto_names.size(); g++) {
            out += ".Lasm_gt_" + std::to_string(si.unique_id) + "_" + std::to_string(g) + ":\n";
            emit_store_and_ret(g + 1u);
        }
    }
    out_src = std::move(out);
    return true;
}

static inline bool asm_path_executable(const char* p) {
    return access(p, X_OK) == 0;
}

// Spawn `exe` with `args` (argv[0] is supplied automatically) and wait for it.
// Uses posix_spawn for absolute/relative paths and posix_spawnp for bare names
// (PATH lookup). Zero /bin/sh and zero macOS system() global mutex.
static inline bool asm_spawn_wait(const char* exe, const std::vector<std::string>& args) {
    std::vector<char*> argv;
    argv.reserve(args.size() + 2u);
    argv.push_back(const_cast<char*>(exe));
    for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    pid_t pid = 0;
    int rc = (strchr(exe, '/') != nullptr)
        ? posix_spawn(&pid, exe, nullptr, nullptr, argv.data(), environ)
        : posix_spawnp(&pid, exe, nullptr, nullptr, argv.data(), environ);
    if (rc != 0) return false;
    int status = 0;
    for (;;) {
        pid_t w = waitpid(pid, &status, 0);
        if (w == pid) break;
        if (w < 0 && errno == EINTR) continue;
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

// Resolve host toolchain paths once per process (thread-safe C++11 statics).
static inline const std::string& asm_resolve_clang_bin() {
    static const std::string path = []() -> std::string {
        static const char* const cands[] = {
            "/Library/Developer/CommandLineTools/usr/bin/clang",
            "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang"
        };
        for (const char* c : cands) {
            if (asm_path_executable(c)) return std::string(c);
        }
        return std::string("/usr/bin/clang");
    }();
    return path;
}

static inline const std::string& asm_resolve_darwin_ld_bin() {
    static const std::string path = []() -> std::string {
        static const char* const cands[] = {
            "/Library/Developer/CommandLineTools/usr/bin/ld",
            "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld"
        };
        for (const char* c : cands) {
            if (asm_path_executable(c)) return std::string(c);
        }
        return std::string("/usr/bin/ld");
    }();
    return path;
}

static inline const std::string& asm_resolve_elf_ld_bin() {
    static const std::string path = []() -> std::string {
        if (asm_path_executable("/opt/homebrew/bin/aarch64-elf-ld")) {
            return std::string("/opt/homebrew/bin/aarch64-elf-ld");
        }
        return std::string("aarch64-elf-ld"); // posix_spawnp PATH fallback
    }();
    return path;
}

static inline const std::string& asm_resolve_elf_objcopy_bin() {
    static const std::string path = []() -> std::string {
        if (asm_path_executable("/opt/homebrew/bin/aarch64-elf-objcopy")) {
            return std::string("/opt/homebrew/bin/aarch64-elf-objcopy");
        }
        return std::string("aarch64-elf-objcopy"); // posix_spawnp PATH fallback
    }();
    return path;
}

// Assemble TU asm source and merge with GPU-emitted .o into out_merged_bytes via ld -r.
// localize_syms lists symbols (bare names without Mach-O leading underscore) that must
// become local/private-extern in the merged object: inline-asm helper symbols (Lasm_*)
// and any static symbols promoted to global so sym_imm operands could bind at ld -r.
static inline bool asm_assemble_and_merge_tu(
    const uint8_t* gpu_obj, uint32_t gpu_obj_size,
    const std::string& asm_src,
    bool emit_elf64,
    const std::vector<std::string>& localize_syms,
    std::vector<uint8_t>& out_merged,
    std::string& out_error)
{
    const char* tmpdir = getenv("TMPDIR");
    if (!tmpdir || !*tmpdir) tmpdir = "/tmp";
    char dir_tmpl[512];
    snprintf(dir_tmpl, sizeof(dir_tmpl), "%s/gpucc_asm_XXXXXX", tmpdir);
    if (!mkdtemp(dir_tmpl)) {
        out_error = "asm merge: mkdtemp failed";
        return false;
    }
    std::string d = dir_tmpl;
    std::string p_gpu = d + "/gpu.o";
    std::string p_s   = d + "/inline.s";
    std::string p_asm = d + "/inline.o";
    std::string p_mrg = d + "/merged.o";

    auto cleanup = [&]() {
        unlink(p_gpu.c_str());
        unlink(p_s.c_str());
        unlink(p_asm.c_str());
        unlink(p_mrg.c_str());
        rmdir(d.c_str());
    };

    auto write_all = [](const std::string& path, const void* data, size_t len) -> bool {
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) return false;
        size_t wr = len ? fwrite(data, 1, len, f) : 0u;
        return (wr == len) && (fclose(f) == 0);
    };

    if (!write_all(p_gpu, gpu_obj, gpu_obj_size) ||
        !write_all(p_s, asm_src.data(), asm_src.size())) {
        cleanup();
        out_error = "asm merge: failed to write temp files";
        return false;
    }

    const std::string& clang_bin = asm_resolve_clang_bin();
    bool as_ok = false;
    // Prefer direct clang -cc1as: skips the clang driver + xcrun shim entirely.
    if (clang_bin != "/usr/bin/clang") {
        std::vector<std::string> args = {
            "-cc1as",
            "-triple", emit_elf64 ? "aarch64-unknown-linux-gnu" : "arm64-apple-macosx14.0.0",
            "-filetype", "obj",
            "-target-cpu", emit_elf64 ? "generic" : "apple-m1",
            "-target-feature", emit_elf64 ? "+v8a" : "+v8.5a",
            "-target-feature", "+fp-armv8",
            "-target-feature", "+neon",
            "-mrelocation-model", "pic",
            "-o", p_asm,
            p_s
        };
        as_ok = asm_spawn_wait(clang_bin.c_str(), args);
    }
    if (!as_ok) {
        // Fallback to the regular clang driver interface.
        std::vector<std::string> args;
        args.push_back(emit_elf64 ? "--target=aarch64-linux-gnu" : "--target=arm64-apple-darwin");
        if (!emit_elf64) args.push_back("-mmacosx-version-min=14.0");
        args.push_back("-c");
        args.push_back("-x");
        args.push_back("assembler");
        args.push_back(p_s);
        args.push_back("-o");
        args.push_back(p_asm);
        as_ok = asm_spawn_wait(clang_bin.c_str(), args);
    }
    if (!as_ok) {
        cleanup();
        out_error = "asm merge: assembler failed";
        return false;
    }

    if (emit_elf64) {
        const std::string& ld_bin = asm_resolve_elf_ld_bin();
        if (!asm_spawn_wait(ld_bin.c_str(), {"-r", p_gpu, p_asm, "-o", p_mrg})) {
            cleanup();
            out_error = "asm merge: relocatable ld -r failed";
            return false;
        }
    } else {
        const std::string& ld_bin = asm_resolve_darwin_ld_bin();
        std::vector<std::string> args = {
            "-r", "-arch", "arm64", "-platform_version", "macos", "14.0", "14.0"
        };
        for (const auto& ls : localize_syms) {
            args.push_back("-unexported_symbol");
            args.push_back("_" + ls);
        }
        args.push_back(p_gpu);
        args.push_back(p_asm);
        args.push_back("-o");
        args.push_back(p_mrg);
        if (!asm_spawn_wait(ld_bin.c_str(), args)) {
            cleanup();
            out_error = "asm merge: relocatable ld -r failed";
            return false;
        }
    }

    if (emit_elf64 && !localize_syms.empty()) {
        const std::string& oc_bin = asm_resolve_elf_objcopy_bin();
        std::vector<std::string> args;
        for (const auto& ls : localize_syms) {
            args.push_back("-L");
            args.push_back(ls);
        }
        args.push_back(p_mrg);
        if (!asm_spawn_wait(oc_bin.c_str(), args)) {
            cleanup();
            out_error = "asm merge: symbol localization failed";
            return false;
        }
    }

    FILE* f = fopen(p_mrg.c_str(), "rb");
    if (!f) {
        cleanup();
        out_error = "asm merge: failed to read merged object";
        return false;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    out_merged.resize((size_t)(sz > 0 ? sz : 0));
    bool rok = (sz <= 0) || (fread(out_merged.data(), 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    cleanup();
    if (!rok) {
        out_error = "asm merge: short read";
        return false;
    }
    return true;
}
