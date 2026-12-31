#include "common_metal.h"
#include "vfs_metal.h"
#include "pp_types_metal.h"
#include "gpu_pp_pass0_metal.h"
#include "cpu_ref_pp_pass0.hpp"

#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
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
    if (!cond) {
        printf("  [FAIL] %s\n", msg.c_str());
        g_fail++;
    }
}

static std::string repo_file(const std::string& rel) {
    return std::string(GPUCC_REPO_DIR) + "/" + rel;
}

static int32_t find_fid(const MetalVfs& vfs, const std::string& path) {
    for (uint32_t i = 0; i < vfs.num_files; i++) {
        const VfsFileEntry& e = vfs.d_files[i];
        std::string p(vfs.d_paths + e.path_off, e.path_len);
        if (p == path) return (int32_t)i;
    }
    return -1;
}

static bool path_contains(const VfsFileEntry& e, const MetalVfs& vfs, const char* sub) {
    std::string p(vfs.d_paths + e.path_off, e.path_len);
    return p.find(sub) != std::string::npos;
}

static std::string def_name(const MetalPpPass0& out, const VfsMacroDef& d) {
    const char* txt = out.vmd_text.ptr<char>();
    return std::string(txt + d.name_off, d.name_len);
}
static std::string def_body(const MetalPpPass0& out, const VfsMacroDef& d) {
    if (d.body_len == 0) return std::string();
    const char* txt = out.vmd_text.ptr<char>();
    return std::string(txt + d.body_off, d.body_len);
}
static std::string param_name(const MetalPpPass0& out, const VfsMacroParam& p) {
    const char* txt = out.vmd_text.ptr<char>();
    return std::string(txt + p.off, p.len);
}

static int find_def(const MetalPpPass0& out, const std::string& name) {
    const VfsMacroDef* defs = out.vmd_defs.ptr<VfsMacroDef>();
    for (uint32_t i = 0; i < out.num_vmd_defs; i++) {
        if (def_name(out, defs[i]) == name) return (int)i;
    }
    return -1;
}

static uint64_t fnv1a_str(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < s.size(); i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static bool bloom_test_vec(const std::vector<uint32_t>& bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    return ((bloom[b1 >> 5] >> (b1 & 31)) & 1u) && ((bloom[b2 >> 5] >> (b2 & 31)) & 1u);
}

// ============================================================
// Test 1: Synthetic multi-file VFS & directive edge cases
// ============================================================
static bool run_test_synthetic() {
    printf("\n=== Phase 2A Test 1: Synthetic multi-file VFS & directive edge cases ===\n");
    int fails_before = g_fail;

    std::vector<MetalVfsMemFile> files;

    files.push_back({"/proj/inc/a.h",
        "#pragma once\n"
        "#include \"b.h\"\n"
        "#include_next <a.h>\n"
        "#include \"../sub/local.h\"\n"});

    files.push_back({"/proj/inc/b.h",
        "#ifndef B_H\n"
        "#define B_H 1\n"
        "#include \"../sub/local.h\"\n"
        "#endif\n"});

    files.push_back({"/proj/inc2/a.h",
        "#ifndef A2_H\n"
        "#define A2_H 1\n"
        "#include \"b.h\"\n"
        "#endif\n"});

    files.push_back({"/proj/inc2/b.h",
        "#ifndef B2_H\n"
        "#define B2_H 1\n"
        "/* inc2 b.h */\n"
        "#endif\n"});

    files.push_back({"/proj/sub/local.h",
        "#ifndef LOCAL_H\n"
        "#define LOCAL_H\n"
        "#include <guard.h>\n"
        "#endif\n"});

    files.push_back({"/proj/inc/guard.h",
        "/* canonical include guard */\n"
        "#ifndef GUARD_H\n"
        "#define GUARD_H 1\n"
        "struct Guarded { int x; };\n"
        "#endif\n"
        "/* trailing comment */\n"});

    files.push_back({"/proj/inc/once.h",
        "#pragma once\n"
        "#define ONCE_VALUE 3\n"});

    // CRLF file: CRLF line endings and CRLF macro continuations.
    std::string crlf;
    crlf += "#ifndef CRLF_H\r\n";
    crlf += "#define CRLF_H 1\r\n";
    crlf += "#  define CRLF_MULTI(a, b) \\\r\n";
    crlf += "   ((a) + /* comment */ \\\r\n";
    crlf += "    (b))\r\n";
    crlf += "#define CRLF_EMPTY\r\n";
    crlf += "#define CRLF_INT ( 0x10U )\r\n";
    crlf += "#if ( 1 )\r\n";
    crlf += "#define CRLF_OK 1\r\n";
    crlf += "#elif 0\r\n";
    crlf += "#define CRLF_NO 1\r\n";
    crlf += "#else\r\n";
    crlf += "#define CRLF_NO 1\r\n";
    crlf += "#endif\r\n";
    crlf += "#endif\r\n";
    files.push_back({"/proj/crlf.h", crlf});

    files.push_back({"/proj/main.c",
        "/* leading comment */\n"
        "#include \"inc/a.h\"\n"
        "#include \"sub/local.h\"\n"
        "#include \"inc/guard.h\"\n"
        "#include \"inc/once.h\"\n"
        "#include \"../proj/sub/local.h\"\n"
        "#include <a.h>\n"
        "#include <guard.h>\n"
        "#include \"crlf.h\"\n"
        "\n"
        "/* fake directives inside block comment:\n"
        "#define FAKE_BLOCK 1\n"
        "#include \"nope.h\"\n"
        "#endif\n"
        "*/\n"
        "// #define FAKE_LINE 2\n"
        "static const char* fake1 = \"#define FAKE_STR 3\\n#include \\\"nope.h\\\"\\n#endif\\n\";\n"
        "static const char fake2 = '#';\n"
        "#define HDR \"guard.h\"\n"
        "#include HDR\n"
        "#define OBJ 123\n"
        "#   define INDENTED 7\n"
        "#\tdefine TAB_DEF(x) ((x) * 2)\n"
        "#define EMPTY_MACRO\n"
        "#define INT42 42\n"
        "#define HEXU 0xFFU\n"
        "#define NEG1 (-1)\n"
        "#define STR(x) #x\n"
        "#define CAT(a, b) a ## b\n"
        "#define FOO_FN() 77\n"
        "#define ADD(a, b) ((a) + (b))\n"
        "#define LOG(fmt, ...) printf(fmt, __VA_ARGS__)\n"
        "#define DBG(fmt, args...) printf(fmt, args)\n"
        "#define MULTI_LF(a, b) \\\n"
        "    ((a) + /* comment */ \\\n"
        "     (b))\n"
        "#define STRWITHHASH \"a#b\"\n"
        "#if 0\n"
        "#define DEAD 1\n"
        "#elif 1\n"
        "#  if defined(FOO)\n"
        "#    ifdef BAR\n"
        "#define NESTED_OK 1\n"
        "#    elif 0\n"
        "#define NESTED_NO 1\n"
        "#    else\n"
        "#define NESTED_ELSE 1\n"
        "#    endif\n"
        "#  else\n"
        "#define NESTED_NO2 1\n"
        "#  endif\n"
        "#else\n"
        "#define ELSE_NO 1\n"
        "#endif\n"
        "#if ( 0 ) // parens\n"
        "#error no\n"
        "#elif /* c */ ((1))\n"
        "#if !defined(TAB_DEF)\n"
        "#define NOTDEF_OK 1\n"
        "#endif\n"
        "#endif\n"
        "#ifdef FOO\n"
        "int use_foo = BAR;\n"
        "#endif\n"
        "#ifndef NO_SUCH\n"
        "#undef SOME_UNDEF\n"
        "#endif\n"
        "#pragma pack(push, 1)\n"
        "struct Packed { int x; };\n"
        "#pragma pack(pop)\n"});

    MetalVfs vfs = HostVfsBuilder::build_from_memory(
        files, {"FOO", "BAR=123", "BAZ(x)=(x+1)"}, {"/proj/inc", "/proj/inc2"});

    check_cond(vfs.num_files == files.size(), "all synthetic files present");
    check_cond(vfs.num_files == 9, "expected 9 synthetic files");
    check_cond(vfs.hash_cap >= 32 && (vfs.hash_cap & (vfs.hash_cap - 1)) == 0, "hash_cap power of two");

    int32_t main_fid = find_fid(vfs, "/proj/main.c");
    int32_t a1_fid = find_fid(vfs, "/proj/inc/a.h");
    int32_t a2_fid = find_fid(vfs, "/proj/inc2/a.h");
    int32_t guard_fid = find_fid(vfs, "/proj/inc/guard.h");
    int32_t once_fid = find_fid(vfs, "/proj/inc/once.h");
    int32_t crlf_fid = find_fid(vfs, "/proj/crlf.h");
    check_cond(main_fid >= 0 && a1_fid >= 0 && a2_fid >= 0 && guard_fid >= 0 &&
               once_fid >= 0 && crlf_fid >= 0, "synthetic fids found");
    check_cond(vfs.d_files[a1_fid].include_dir_id == 0, "inc/a.h include_dir_id == 0");
    check_cond(vfs.d_files[a2_fid].include_dir_id == 1, "inc2/a.h include_dir_id == 1");

    MetalPpPass0 out;
    double gpu_ms = 0, wall_ms = 0;
    run_gpu_pp_pass0_metal(vfs, out, gpu_ms, wall_ms);
    printf("  GPU Pass0: %.3f ms GPU / %.3f ms wall, dirs=%u defs=%u params=%u text=%u\n",
           gpu_ms, wall_ms, out.num_dirs, out.num_vmd_defs, out.num_vmd_params, out.vmd_text_len);

    CpuRefPpPass0 ref = cpu_ref_pp_pass0(vfs);
    std::string err;
    bool ok = verify_pp_pass0(out, ref, err);
    if (!ok) {
        printf("  [FAIL] GPU vs CPU oracle mismatch:\n%s", err.c_str());
        g_fail++;
    } else {
        printf("  [OK] GPU vs CPU oracle: 0 mismatches over %u dirs, %u defs, %u params\n",
               out.num_dirs, out.num_vmd_defs, out.num_vmd_params);
    }

    const VfsDirEntry* dirs = out.dirs.ptr<VfsDirEntry>();
    const VfsFileIndex* fidx = out.file_idx.ptr<VfsFileIndex>();

    // Fake directives inside comments/strings must not exist.
    for (const char* fake : {"FAKE_BLOCK", "FAKE_LINE", "FAKE_STR"}) {
        check_cond(find_def(out, fake) < 0, std::string("comment/string fake macro absent: ") + fake);
    }
    // Every preprocessor branch is indexed (Pass 0 does not evaluate conditions).
    for (const char* branch : {"DEAD", "ELSE_NO", "NESTED_NO", "NESTED_ELSE",
                              "NESTED_NO2", "CRLF_NO"}) {
        check_cond(find_def(out, branch) >= 0, std::string("excluded-branch macro indexed: ") + branch);
    }

    // Predefs appended after VFS macros.
    check_cond(out.num_predef_defs == 3, "3 CLI -D predefs parsed");
    check_cond(out.predef_def_start == out.num_vmd_defs - 3, "predefs appended after VFS defs");
    {
        int id_foo = find_def(out, "FOO");
        int id_bar = find_def(out, "BAR");
        int id_baz = find_def(out, "BAZ");
        check_cond(id_foo >= (int)out.predef_def_start, "predef FOO present after VFS defs");
        check_cond(id_bar >= (int)out.predef_def_start, "predef BAR present");
        check_cond(id_baz >= (int)out.predef_def_start, "predef BAZ present");
        const VfsMacroDef* defs = out.vmd_defs.ptr<VfsMacroDef>();
        if (id_foo >= 0) {
            const VfsMacroDef& d = defs[id_foo];
            check_cond(def_body(out, d) == "1", "FOO body == 1");
            check_cond((d.flags & VMD_SIMPLE_INT) && d.simple_int_val == 1, "FOO simple int 1");
            check_cond(d.num_params == -1, "FOO object-like");
        }
        if (id_bar >= 0) {
            const VfsMacroDef& d = defs[id_bar];
            check_cond(def_body(out, d) == "123", "BAR body == 123");
            check_cond((d.flags & VMD_SIMPLE_INT) && d.simple_int_val == 123, "BAR simple int 123");
        }
        if (id_baz >= 0) {
            const VfsMacroDef& d = defs[id_baz];
            check_cond(d.num_params == 1 && !d.is_variadic && !d.has_named_va, "BAZ(x) 1-param function");
            check_cond(def_body(out, d) == "(x+1)", "BAZ(x) body == (x+1)");
            const VfsMacroParam* params = out.vmd_params.ptr<VfsMacroParam>();
            check_cond(d.param_start + 0 < out.num_vmd_params &&
                       param_name(out, params[d.param_start]) == "x", "BAZ param name x");
            check_cond(params[d.param_start].hash == fnv1a_str("x"), "BAZ param hash x");
        }
        const uint32_t* gb = out.global_bloom.ptr<uint32_t>();
        check_cond((gb[(fnv1a_str("FOO") & PP_GBLOOM_MASK_M) >> 5] >>
                    (fnv1a_str("FOO") & 31)) & 1u, "global bloom contains FOO");
    }

    // Macro classification checks.
    {
        const VfsMacroDef* defs = out.vmd_defs.ptr<VfsMacroDef>();
        auto get = [&](const char* name) -> const VfsMacroDef* {
            int id = find_def(out, name);
            return id >= 0 ? &defs[id] : nullptr;
        };
        const VfsMacroDef* d = get("OBJ");
        check_cond(d && def_body(out, *d) == "123" && (d->flags & VMD_SIMPLE_INT) &&
                   d->simple_int_val == 123 && (d->flags & VMD_SIMPLE_LIT), "OBJ == 123 simple int/lit");
        d = get("INDENTED");
        check_cond(d && d->simple_int_val == 7, "indented #   define INDENTED 7");
        d = get("TAB_DEF");
        check_cond(d && d->num_params == 1 && def_body(out, *d) == "((x) * 2)", "tab-indented TAB_DEF(x)");
        d = get("EMPTY_MACRO");
        check_cond(d && (d->flags & VMD_EMPTY) && d->body_len == 0 && d->num_params == -1, "EMPTY_MACRO");
        d = get("INT42");
        check_cond(d && d->simple_int_val == 42 && (d->flags & VMD_SIMPLE_INT) &&
                   !(d->flags & VMD_INT_UNSIGNED), "INT42 decimal");
        d = get("HEXU");
        check_cond(d && d->simple_int_val == 255 && (d->flags & VMD_SIMPLE_INT) &&
                   (d->flags & VMD_INT_UNSIGNED), "HEXU 0xFFU unsigned");
        d = get("NEG1");
        check_cond(d && d->simple_int_val == -1 && (d->flags & VMD_SIMPLE_INT) &&
                   !(d->flags & VMD_INT_UNSIGNED), "NEG1 (-1)");
        d = get("STR");
        check_cond(d && d->num_params == 1 && (d->flags & VMD_HAS_HASH), "STR(x) has hash");
        d = get("CAT");
        check_cond(d && d->num_params == 2 && (d->flags & VMD_HAS_HASH), "CAT(a,b) has hash");
        d = get("FOO_FN");
        check_cond(d && d->num_params == 0 && d->is_variadic == 0 && def_body(out, *d) == "77", "FOO_FN() 0-arg");
        d = get("ADD");
        check_cond(d && d->num_params == 2 && def_body(out, *d) == "((a) + (b))", "ADD(a,b)");
        if (d) {
            const VfsMacroParam* params = out.vmd_params.ptr<VfsMacroParam>();
            check_cond(param_name(out, params[d->param_start]) == "a" &&
                       param_name(out, params[d->param_start + 1]) == "b", "ADD params a,b");
        }
        d = get("LOG");
        check_cond(d && d->num_params == 1 && d->is_variadic == 1 && d->has_named_va == 0 &&
                   def_body(out, *d) == "printf(fmt, __VA_ARGS__)", "LOG variadic");
        d = get("DBG");
        check_cond(d && d->num_params == 1 && d->is_variadic == 1 && d->has_named_va == 1 &&
                   def_body(out, *d) == "printf(fmt, args)", "DBG GNU named variadic");
        if (d) {
            const VfsMacroParam* params = out.vmd_params.ptr<VfsMacroParam>();
            check_cond(param_name(out, params[d->param_start]) == "fmt" &&
                       param_name(out, params[d->param_start + 1]) == "args", "DBG params fmt,args");
        }
        d = get("MULTI_LF");
        check_cond(d && d->num_params == 2 && def_body(out, *d) == "((a) + (b))", "MULTI_LF normalized body");
        d = get("STRWITHHASH");
        check_cond(d && !(d->flags & VMD_HAS_HASH) && def_body(out, *d) == "\"a#b\"" &&
                   (d->flags & VMD_SIMPLE_LIT), "STRWITHHASH '#' in string not hash");
        d = get("NESTED_OK");
        check_cond(d != nullptr, "NESTED_OK defined");
        d = get("CRLF_MULTI");
        check_cond(d && d->num_params == 2 && def_body(out, *d) == "((a) + (b))", "CRLF_MULTI body");
        d = get("CRLF_EMPTY");
        check_cond(d && (d->flags & VMD_EMPTY), "CRLF_EMPTY");
        d = get("CRLF_INT");
        check_cond(d && d->simple_int_val == 16 && (d->flags & VMD_SIMPLE_INT) &&
                   (d->flags & VMD_INT_UNSIGNED), "CRLF_INT ( 0x10U )");
        d = get("CRLF_OK");
        check_cond(d != nullptr, "CRLF_OK defined");
        d = get("NOTDEF_OK");
        check_cond(d != nullptr, "NOTDEF_OK indexed under folded #if");
    }

    // Include resolution checks.
    {
        bool saw_a1_quoted = false, saw_local_rel = false;
        bool saw_guard_angle = false, saw_crlf = false, saw_a2_next = false;
        bool saw_macro_include_computed = false, saw_local_quoted = false;
        for (uint32_t i = 0; i < out.num_dirs; i++) {
            const VfsDirEntry& d = dirs[i];
            if (d.kind != DIR_INCLUDE && d.kind != DIR_INCLUDE_NEXT) continue;
            std::string arg_incl;
            if (d.resolved_fid == PP_INCLUDE_COMPUTED) {
                std::string line((const char*)vfs.d_data + d.off,
                                 dirs[i].end_off - dirs[i].off);
                if (line.find("#include HDR") != std::string::npos) saw_macro_include_computed = true;
                continue;
            }
            if (d.resolved_fid < 0) continue;
            check_cond(d.resolved_fid >= 0 && (uint32_t)d.resolved_fid < vfs.num_files,
                       "resolved include fid in range");
            if (d.file_id == (uint32_t)main_fid) {
                if (d.resolved_fid == a1_fid) saw_a1_quoted = true;
                if (d.kind == DIR_INCLUDE && d.resolved_fid == guard_fid) saw_guard_angle = true;
                if (d.kind == DIR_INCLUDE && d.resolved_fid == crlf_fid) saw_crlf = true;
                std::string line((const char*)vfs.d_data + d.off, d.end_off - d.off);
                if (line.find("../proj/sub/local.h") != std::string::npos &&
                    d.resolved_fid >= 0) saw_local_rel = true;
                if (line.find("\"sub/local.h\"") != std::string::npos) saw_local_quoted = true;
            }
            if (d.file_id == (uint32_t)a1_fid && d.kind == DIR_INCLUDE_NEXT &&
                d.resolved_fid == a2_fid) {
                saw_a2_next = true;
            }
            (void)arg_incl;
        }
        check_cond(saw_a1_quoted && saw_local_rel && saw_local_quoted && saw_guard_angle &&
                   saw_crlf && saw_a2_next && saw_macro_include_computed,
                   "all static includes / include_next resolved; macro include flagged computed (-2)");
    }

    // Deep #if/#elif/#else/#endif links.
    {
        uint32_t ds = fidx[main_fid].dir_start;
        uint32_t de = ds + fidx[main_fid].dir_count;
        int64_t if0_idx = -1;
        for (uint32_t i = ds; i < de; i++) {
            if (dirs[i].kind == DIR_IF_0 && if0_idx < 0) { if0_idx = i; break; }
        }
        // Walk the first #if 0 chain.
        if (if0_idx >= 0) {
            uint32_t j = (uint32_t)if0_idx;
            // Walk to its next alternative (elif_1 or else/endif).
            uint32_t alt = dirs[j].jump_false;
            check_cond(alt < de && (dirs[alt].kind == DIR_ELIF_1 || dirs[alt].kind == DIR_ELIF ||
                                    dirs[alt].kind == DIR_ELSE || dirs[alt].kind == DIR_ENDIF),
                       "first #if 0 jump_false -> next branch");
            uint32_t end = dirs[j].jump_end;
            check_cond(end < de && dirs[end].kind == DIR_ENDIF, "#if 0 jump_end -> matching #endif");
            check_cond(dirs[alt].jump_end == end, "elif/else jump_end == same #endif");
            uint32_t alt2 = dirs[alt].jump_false;
            check_cond(alt2 < de && dirs[alt2].kind == DIR_ELSE, "alternate branch jumps to #else");
            check_cond(dirs[alt2].jump_false == end && dirs[alt2].jump_end == end,
                       "#else jump_false/jump_end -> #endif");
            check_cond(dirs[end].jump_false == UINT32_MAX && dirs[end].jump_end == UINT32_MAX,
                       "#endif has no outgoing jumps");
        } else {
            check_cond(false, "first #if 0 found in main.c");
        }

        // Nested #ifdef BAR inside #if defined(FOO) chain.
        int64_t ifdef_bar = -1;
        for (uint32_t i = ds; i < de; i++) {
            if (dirs[i].kind == DIR_IFDEF && dirs[i].arg_hash == fnv1a_str("BAR")) {
                ifdef_bar = i;
                break;
            }
        }
        check_cond(ifdef_bar >= 0, "nested #ifdef BAR found");
        if (ifdef_bar >= 0) {
            uint32_t j = (uint32_t)ifdef_bar;
            uint32_t alt = dirs[j].jump_false;
            check_cond(alt < de && dirs[alt].kind == DIR_ELIF_0, "nested #ifdef BAR jump_false -> #elif 0");
            uint32_t alt2 = dirs[alt].jump_false;
            check_cond(alt2 < de && dirs[alt2].kind == DIR_ELSE, "nested #elif 0 jump_false -> #else");
            uint32_t end = dirs[j].jump_end;
            check_cond(end < de && dirs[end].kind == DIR_ENDIF && dirs[alt2].jump_false == end &&
                       dirs[alt2].jump_end == end && dirs[alt].jump_end == end,
                       "nested chain jump_end -> matching #endif");
        }

        // Folded defined() -> IFDEF / IFNDEF
        bool saw_defined_fold = false, saw_notdefined_fold = false;
        for (uint32_t i = ds; i < de; i++) {
            if (dirs[i].kind == DIR_IFDEF && dirs[i].arg_hash == fnv1a_str("FOO")) {
                // Could also come from actual #ifdef FOO later; check preceding source text.
                std::string line((const char*)vfs.d_data + dirs[i].off, dirs[i].end_off - dirs[i].off);
                if (line.find("defined(FOO)") != std::string::npos) saw_defined_fold = true;
            }
            if (dirs[i].kind == DIR_IFNDEF && dirs[i].arg_hash == fnv1a_str("TAB_DEF")) {
                std::string line((const char*)vfs.d_data + dirs[i].off, dirs[i].end_off - dirs[i].off);
                if (line.find("!defined(TAB_DEF)") != std::string::npos) saw_notdefined_fold = true;
            }
        }
        check_cond(saw_defined_fold && saw_notdefined_fold, "#if defined() / !defined() folding");

        // Folded constants with parens/comments.
        bool saw_elif1 = false, saw_if1 = false;
        for (uint32_t i = ds; i < de; i++) {
            if (dirs[i].kind == DIR_ELIF_1) {
                std::string line((const char*)vfs.d_data + dirs[i].off, dirs[i].end_off - dirs[i].off);
                if (line.find("((1))") != std::string::npos) saw_elif1 = true;
            }
            if (dirs[i].kind == DIR_IF_0) {
                std::string line((const char*)vfs.d_data + dirs[i].off, dirs[i].end_off - dirs[i].off);
                if (line.find("( 0 )") != std::string::npos) saw_if1 = true; // folded IF_0 w/ parens
            }
        }
        check_cond(saw_elif1 && saw_if1, "#if ( 0 ) / #elif ((1)) folding");
    }

    // Ensure no directive was emitted from inside comments/strings.
    {
        int fake_dirs = 0;
        for (uint32_t i = 0; i < out.num_dirs; i++) {
            std::string line((const char*)vfs.d_data + dirs[i].off, dirs[i].end_off - dirs[i].off);
            if (line.find("FAKE_") != std::string::npos) fake_dirs++;
        }
        check_cond(fake_dirs == 0, "no directives emitted from comments/strings");
    }

    // Pragma once / pragma pack.
    {
        bool saw_once = false, saw_pack = false;
        for (uint32_t i = 0; i < out.num_dirs; i++) {
            if (dirs[i].kind == DIR_PRAGMA_ONCE) saw_once = true;
            if (dirs[i].kind == DIR_PRAGMA_PACK) saw_pack = true;
        }
        check_cond(saw_once, "DIR_PRAGMA_ONCE present");
        check_cond(saw_pack, "DIR_PRAGMA_PACK present");
    }

    // Guards.
    check_cond(fidx[guard_fid].guard_hash == fnv1a_str("GUARD_H") &&
               fidx[guard_fid].guard_dir_idx == fidx[guard_fid].dir_start &&
               fidx[guard_fid].is_pragma_once == 0, "canonical guard detected for guard.h");
    check_cond(fidx[once_fid].is_pragma_once == 1 &&
               fidx[once_fid].guard_dir_idx == UINT32_MAX &&
               fidx[once_fid].guard_hash == 0, "pragma once detected for once.h");
    check_cond(fidx[crlf_fid].guard_hash == fnv1a_str("CRLF_H") &&
               fidx[crlf_fid].guard_dir_idx == fidx[crlf_fid].dir_start,
               "CRLF canonical guard detected");
    check_cond(fidx[a2_fid].guard_hash == fnv1a_str("A2_H") &&
               fidx[a2_fid].guard_dir_idx == fidx[a2_fid].dir_start,
               "inc2/a.h guard detected");
    check_cond(fidx[main_fid].guard_hash == 0 && fidx[main_fid].is_pragma_once == 0,
               "main.c has no guard");
    check_cond(fidx[a1_fid].is_pragma_once == 1, "inc/a.h pragma once");

    // Undef bloom.
    {
        const uint32_t* ub = out.undef_bloom.ptr<uint32_t>();
        uint64_t h = fnv1a_str("SOME_UNDEF");
        uint32_t b1 = (uint32_t)h & PP_UBLOOM_MASK_M;
        check_cond(((ub[b1 >> 5] >> (b1 & 31)) & 1u) != 0, "undef bloom contains SOME_UNDEF");
    }
    check_cond(bloom_test_vec(ref.global_bloom, PP_GBLOOM_MASK_M, fnv1a_str("OBJ")),
               "oracle bloom sanity contains OBJ");
    (void)path_contains;

    bool pass = (g_fail == fails_before);
    printf("  Test 1: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================
// Test 2: Real repo files & headers (+ macOS SDK headers)
// ============================================================
static bool run_test_real_repo() {
    printf("\n=== Phase 2A Test 2: Real repo files & headers ===\n");
    int fails_before = g_fail;

    MetalVfs vfs;
    HostVfsBuilder builder;
    std::vector<std::string> tus = {
        repo_file("tests/c99_torture.c"),
        repo_file("tests/kernel_features_test.c"),
        repo_file("tests/asm_torture.c"),
        repo_file("src/gpucc_client.c"),
    };
    std::vector<std::string> incs = {};
    std::string builtin = repo_file("include");
    std::vector<std::string> defs = {"TEST_DEFINE=7", "FEATURE_A"};
    std::vector<std::string> force = {"limits.h"};
    std::vector<int32_t> root_fids = builder.build_and_upload(
        tus, incs, builtin, defs, vfs, force, /*nostdinc=*/true);
    check_cond(root_fids.size() == 4 && root_fids[0] >= 0 && root_fids[1] >= 0 &&
               root_fids[2] >= 0 && root_fids[3] >= 0, "real repo root TUs loaded");
    check_cond(vfs.num_files >= 8, "real repo VFS loaded project headers");
    int32_t stdint_fid = find_fid(vfs, HostVfsBuilder::norm_path(HostVfsBuilder::make_abs(repo_file("include/stdint.h"))));
    int32_t stddef_fid = find_fid(vfs, HostVfsBuilder::norm_path(HostVfsBuilder::make_abs(repo_file("include/stddef.h"))));
    check_cond(stdint_fid >= 0 && stddef_fid >= 0, "real repo project headers loaded");
    check_cond(vfs.num_force_inc == 1 && vfs.force_inc_fids[0] >= 0, "-include limits.h force fid");
    printf("  Real repo VFS: files=%u data=%.1f KB dirs/predecode...\n",
           vfs.num_files, (double)vfs.data_size / 1024.0);

    MetalPpPass0 out;
    double gpu_ms = 0, wall_ms = 0;
    run_gpu_pp_pass0_metal(vfs, out, gpu_ms, wall_ms);
    printf("  GPU Pass0: %.3f ms GPU / %.3f ms wall, dirs=%u defs=%u params=%u\n",
           gpu_ms, wall_ms, out.num_dirs, out.num_vmd_defs, out.num_vmd_params);

    CpuRefPpPass0 ref = cpu_ref_pp_pass0(vfs);
    std::string err;
    if (!verify_pp_pass0(out, ref, err)) {
        printf("  [FAIL] GPU vs CPU oracle mismatch (real repo):\n%s", err.c_str());
        g_fail++;
    } else {
        printf("  [OK] GPU vs CPU oracle (real repo): 0 mismatches over %u dirs, %u defs\n",
               out.num_dirs, out.num_vmd_defs);
    }
    check_cond(out.num_dirs > 100, "real repo has >100 directives");
    check_cond(out.num_vmd_defs > 50, "real repo has >50 macro defs");
    check_cond(out.num_predef_defs == 2, "real repo 2 CLI predefs");
    check_cond(find_def(out, "TEST_DEFINE") >= 0 && find_def(out, "FEATURE_A") >= 0,
               "real repo predefs present");

    // Second test: nostdinc=false with real macOS SDK headers.
    std::string tmp_tu = std::string(METAL_SRC_DIR) + "/build/phase2a_sdk_tu_" +
                         std::to_string((long)getpid()) + ".c";
    {
        FILE* f = fopen(tmp_tu.c_str(), "wb");
        if (!f) {
            printf("  [FAIL] cannot create temporary SDK TU %s\n", tmp_tu.c_str());
            g_fail++;
            return false;
        }
        const char* src =
            "#include <stdint.h>\n"
            "#include <stddef.h>\n"
            "#include <stdbool.h>\n"
            "#include <limits.h>\n"
            "#include <stdio.h>\n"
            "#define SDK_ONE 1\n"
            "#define SDK_FN(x) ((x) + 1)\n"
            "#if 0\n"
            "#define SDK_DEAD 1\n"
            "#elif 1\n"
            "#define SDK_LIVE 1\n"
            "#endif\n";
        fwrite(src, 1, strlen(src), f);
        fclose(f);
    }

    MetalVfs vfs_sdk;
    HostVfsBuilder builder2;
    std::vector<int32_t> sdk_roots = builder2.build_and_upload(
        {tmp_tu}, {}, /*builtin_inc_dir=*/"", {"SDK_TEST=1"}, vfs_sdk, {}, /*nostdinc=*/false);
    check_cond(sdk_roots.size() == 1 && sdk_roots[0] >= 0, "SDK TU loaded");
    check_cond(vfs_sdk.num_files > 10, "SDK VFS loaded real system headers");
    bool saw_sdk_header = false;
    for (uint32_t i = 0; i < vfs_sdk.num_files; i++) {
        if (path_contains(vfs_sdk.d_files[i], vfs_sdk, "/SDKs/MacOSX.sdk/usr/include/") ||
            path_contains(vfs_sdk.d_files[i], vfs_sdk, "/usr/include/")) {
            if (path_contains(vfs_sdk.d_files[i], vfs_sdk, "/stdint.h") ||
                path_contains(vfs_sdk.d_files[i], vfs_sdk, "/stdio.h")) {
                saw_sdk_header = true;
            }
        }
    }
    check_cond(saw_sdk_header, "real macOS SDK stdint.h/stdio.h loaded");

    MetalPpPass0 out_sdk;
    run_gpu_pp_pass0_metal(vfs_sdk, out_sdk, gpu_ms, wall_ms);
    CpuRefPpPass0 ref_sdk = cpu_ref_pp_pass0(vfs_sdk);
    if (!verify_pp_pass0(out_sdk, ref_sdk, err)) {
        printf("  [FAIL] GPU vs CPU oracle mismatch (SDK):\n%s", err.c_str());
        g_fail++;
    } else {
        printf("  [OK] GPU vs CPU oracle (macOS SDK): 0 mismatches over %u files, %u dirs, %u defs\n",
               vfs_sdk.num_files, out_sdk.num_dirs, out_sdk.num_vmd_defs);
    }
    // Verify the five includes resolved.
    {
        int32_t tu_fid = find_fid(vfs_sdk, HostVfsBuilder::norm_path(HostVfsBuilder::make_abs(tmp_tu)));
        check_cond(tu_fid >= 0, "SDK TU fid found");
        int resolved_cnt = 0;
        if (tu_fid >= 0) {
            const VfsDirEntry* d = out_sdk.dirs.ptr<VfsDirEntry>();
            const VfsFileIndex* fi = out_sdk.file_idx.ptr<VfsFileIndex>();
            uint32_t ds = fi[tu_fid].dir_start, de = ds + fi[tu_fid].dir_count;
            for (uint32_t i = ds; i < de; i++) {
                if ((d[i].kind == DIR_INCLUDE || d[i].kind == DIR_INCLUDE_NEXT) && d[i].resolved_fid >= 0)
                    resolved_cnt++;
            }
        }
        check_cond(resolved_cnt >= 5, "all 5 SDK includes resolved");
    }
    remove(tmp_tu.c_str());

    bool pass = (g_fail == fails_before);
    printf("  Test 2: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================
// Regression tests for Pass 0 / Host VFS review fixes
// ============================================================
static bool mkdir_p(const std::string& p) {
    if (p.empty()) return false;
    for (size_t i = 1; i <= p.size(); i++) {
        if (i == p.size() || p[i] == '/') {
            std::string sub = p.substr(0, i);
            if (::mkdir(sub.c_str(), 0755) != 0 && errno != EEXIST) return false;
        }
    }
    return true;
}

static bool write_text_file(const std::string& path, const std::string& content) {
    auto slash = path.find_last_of('/');
    if (slash != std::string::npos) mkdir_p(path.substr(0, slash));
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    if (!content.empty()) fwrite(content.data(), 1, content.size(), f);
    fclose(f);
    return true;
}

static void rm_rf(const std::string& p) {
    struct stat st{};
    if (::lstat(p.c_str(), &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR* d = opendir(p.c_str());
        if (d) {
            while (struct dirent* de = readdir(d)) {
                if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
                rm_rf(p + "/" + de->d_name);
            }
            closedir(d);
        }
        ::rmdir(p.c_str());
    } else {
        ::unlink(p.c_str());
    }
}

static std::string dir_line(const MetalVfs& vfs, const VfsDirEntry& d) {
    return std::string(vfs.d_data + d.off, d.end_off - d.off);
}

static bool run_test_regressions_memory() {
    printf("\n=== Phase 2A Test 3: Pass 0 regression fixes ===\n");
    int fails_before = g_fail;

    std::vector<MetalVfsMemFile> files;

    files.push_back({"/reg/comment_dir.c",
        "/* lead */ #define CDIR 1\n"
        "/* spanning\n"
        "   comment */ #define MLDIR 2\n"
        "#if 1\n"
        "/* lead */ #else\n"
        "#define CDIR_ELSE 1\n"
        "#endif\n"});

    files.push_back({"/reg/bad_guard1.h",
        "#ifndef BAD_G1\n"
        "#define BAD_G1 1\n"
        "/* lead */ #else\n"
        "#define BAD_G1_ELSE 1\n"
        "#endif\n"});

    files.push_back({"/reg/bad_guard2.h",
        "#ifndef BAD_G2\n"
        "#define BAD_G2 1\n"
        "#undef BAD_G2\n"
        "#endif\n"});

    files.push_back({"/reg/good_guard.h",
        "/* leading */\n"
        "#ifndef GOOD_G\n"
        "/* between */\n"
        "#define GOOD_G 1\n"
        "#endif\n"});

    files.push_back({"/reg/pragma_late.h",
        "#define BEFORE_PO 1\n"
        "#pragma once\n"});

    files.push_back({"/reg/pragma_nested.h",
        "#if 1\n"
        "#pragma once\n"
        "#endif\n"});

    {
        std::string c;
        for (int i = 0; i < 130; i++) c += "#if 1\n";
        for (int i = 0; i < 130; i++) c += "#endif\n";
        files.push_back({"/reg/depth130.h", c});
    }
    {
        std::string c = "#if 0\n";
        for (int i = 0; i < 260; i++) c += "#elif 0\n";
        c += "#endif\n";
        files.push_back({"/reg/elif260.h", c});
    }

    files.push_back({"/reg/ints.h",
        "#define OK_HEX 0x10\n"
        "#define OK_BIN 0b101\n"
        "#define OK_OCT 077\n"
        "#define OK_DEC 42\n"
        "#define OK_SUFU 1U\n"
        "#define OK_SUFL 1L\n"
        "#define OK_SUFLL 1LL\n"
        "#define OK_SUFUL 1UL\n"
        "#define OK_SUFLU 1LU\n"
        "#define OK_SUFULL 1ULL\n"
        "#define OK_SUFLLU 1LLU\n"
        "#define OK_HEXU 0xFFUL\n"
        "#define NEG_ONE (-1)\n"
        "#define BAD_HEX_EMPTY 0x\n"
        "#define BAD_BIN_EMPTY 0b\n"
        "#define BAD_DEC_OVF 18446744073709551616\n"
        "#define BAD_HEX_OVF 0x10000000000000000\n"
        "#define BAD_SUF_GIB 1ULLUL\n"
        "#define BAD_SUF_MIX 1lL\n"
        "#define BAD_SUF_REP 1LLL\n"});

    files.push_back({"/reg/splice.h",
        "#define SPLICE_STR \"ab\\\ncd\"\n"
        "#define SPLICE_CHR '\\\nZ'\n"});

    files.push_back({"/reg/inc/sub/b.h",
        "#ifndef SUB_B_H\n#define SUB_B_H 1\n#endif\n"});

    files.push_back({"/reg/includes.h",
        "#include \"missing_literal.h\"\n"
        "#include \"/reg/good_guard.h\"\n"
        "#include/**/\"good_guard.h\"\n"
        "#include <sub//b.h>\n"
        "#define HDR_MACRO \"good_guard.h\"\n"
        "#include HDR_MACRO\n"});

    MetalVfs vfs = HostVfsBuilder::build_from_memory(files, {}, {"/reg/inc"});
    check_cond(vfs.num_files == files.size(), "regression VFS files loaded");

    MetalPpPass0 out;
    double gpu_ms = 0, wall_ms = 0;
    run_gpu_pp_pass0_metal(vfs, out, gpu_ms, wall_ms);
    CpuRefPpPass0 ref = cpu_ref_pp_pass0(vfs);
    std::string err;
    if (!verify_pp_pass0(out, ref, err)) {
        printf("  [FAIL] GPU vs CPU oracle mismatch (regressions):\n%s", err.c_str());
        g_fail++;
    } else {
        printf("  [OK] GPU vs CPU oracle (regressions): 0 mismatches over %u dirs\n",
               out.num_dirs);
    }
    check_cond(out.num_chunks > 0 && out.vnl_pre.buf != nil && out.file_base_nl.buf != nil,
               "MetalPpPass0 retains vnl_pre and file_base_nl buffers");

    const VfsDirEntry* dirs = out.dirs.ptr<VfsDirEntry>();
    const VfsFileIndex* fidx = out.file_idx.ptr<VfsFileIndex>();

    int32_t good_fid = find_fid(vfs, "/reg/good_guard.h");
    int32_t sub_b_fid = find_fid(vfs, "/reg/inc/sub/b.h");
    int32_t inc_fid = find_fid(vfs, "/reg/includes.h");
    check_cond(good_fid >= 0 && sub_b_fid >= 0 && inc_fid >= 0, "regression fids found");

    // Block comment before '#' on a directive line.
    check_cond(find_def(out, "CDIR") >= 0, "/* lead */ #define CDIR recognized");
    check_cond(find_def(out, "MLDIR") >= 0, "multi-line /* ... */ #define recognized");

    // Guards.
    {
        int32_t f1 = find_fid(vfs, "/reg/bad_guard1.h");
        int32_t f2 = find_fid(vfs, "/reg/bad_guard2.h");
        check_cond(f1 >= 0 && fidx[f1].guard_hash == 0 && fidx[f1].guard_dir_idx == UINT32_MAX,
                   "/* lead */ #else prevents include-guard detection");
        bool saw_else = false;
        if (f1 >= 0) {
            uint32_t ds = fidx[f1].dir_start, de = ds + fidx[f1].dir_count;
            for (uint32_t i = ds; i < de; i++) {
                if (dirs[i].kind == DIR_ELSE) saw_else = true;
            }
        }
        check_cond(saw_else, "/* lead */ #else parsed as DIR_ELSE");
        check_cond(f2 >= 0 && fidx[f2].guard_hash == 0 && fidx[f2].guard_dir_idx == UINT32_MAX,
                   "#undef of guard macro prevents include-guard detection");
        check_cond(good_fid >= 0 && fidx[good_fid].guard_hash == fnv1a_str("GOOD_G"),
                   "canonical guard with comments recognized");
    }
    {
        int32_t pl = find_fid(vfs, "/reg/pragma_late.h");
        int32_t pn = find_fid(vfs, "/reg/pragma_nested.h");
        check_cond(pl >= 0 && fidx[pl].is_pragma_once == 1,
                   "#pragma once at non-first top-level directive detected");
        check_cond(pn >= 0 && fidx[pn].is_pragma_once == 0,
                   "nested #pragma once not treated as file pragma once");
    }

    // Deep #if nesting and long #elif chains.
    {
        int32_t f = find_fid(vfs, "/reg/depth130.h");
        if (f >= 0) {
            uint32_t ds = fidx[f].dir_start, de = ds + fidx[f].dir_count;
            check_cond(de - ds == 260, "depth130 has 260 directives");
            check_cond(dirs[ds].kind == DIR_IF_1 && dirs[de - 1].kind == DIR_ENDIF &&
                       dirs[ds].jump_end == de - 1 && dirs[ds].jump_false == de - 1,
                       "overflow-depth #if 130 still links to outermost #endif");
        } else {
            check_cond(false, "depth130.h present");
        }
    }
    {
        int32_t f = find_fid(vfs, "/reg/elif260.h");
        if (f >= 0) {
            uint32_t ds = fidx[f].dir_start, de = ds + fidx[f].dir_count;
            check_cond(de - ds == 262, "elif260 has 262 directives");
            bool ok = true;
            uint32_t cur = ds;
            int branches = 0;
            while (cur < de - 1 && branches < 300) {
                if (dirs[cur].jump_end != de - 1) { ok = false; break; }
                uint32_t nx = dirs[cur].jump_false;
                if (nx != cur + 1) { ok = false; break; }
                cur = nx;
                branches++;
            }
            check_cond(ok && cur == de - 1 && branches == 261,
                       "260-branch #elif chain links every branch to #endif");
        } else {
            check_cond(false, "elif260.h present");
        }
    }

    // Integer literal validation.
    {
        const VfsMacroDef* defs = out.vmd_defs.ptr<VfsMacroDef>();
        auto has_simple_int = [&](const char* name) -> bool {
            int id = find_def(out, name);
            return id >= 0 && (defs[id].flags & VMD_SIMPLE_INT) != 0;
        };
        for (const char* ok_name : {"OK_HEX", "OK_BIN", "OK_OCT", "OK_DEC", "OK_SUFU",
                                    "OK_SUFL", "OK_SUFLL", "OK_SUFUL", "OK_SUFLU",
                                    "OK_SUFULL", "OK_SUFLLU", "OK_HEXU", "NEG_ONE"}) {
            check_cond(has_simple_int(ok_name), std::string("valid simple int: ") + ok_name);
        }
        for (const char* bad_name : {"BAD_HEX_EMPTY", "BAD_BIN_EMPTY", "BAD_DEC_OVF",
                                     "BAD_HEX_OVF", "BAD_SUF_GIB", "BAD_SUF_MIX",
                                     "BAD_SUF_REP"}) {
            check_cond(!has_simple_int(bad_name), std::string("invalid simple int rejected: ") + bad_name);
        }
        int neg = find_def(out, "NEG_ONE");
        check_cond(neg >= 0 && defs[neg].simple_int_val == -1 &&
                   !(defs[neg].flags & VMD_INT_UNSIGNED), "NEG_ONE == -1 signed");
    }

    // String/char literal line splicing inside #define.
    {
        int s = find_def(out, "SPLICE_STR");
        int ch = find_def(out, "SPLICE_CHR");
        const VfsMacroDef* defs = out.vmd_defs.ptr<VfsMacroDef>();
        check_cond(s >= 0 && def_body(out, defs[s]) == "\"abcd\"",
                   "define string literal \\<LF> splice");
        check_cond(ch >= 0 && def_body(out, defs[ch]) == "'Z'",
                   "define char literal \\<LF> splice");
    }

    // Include discovery edge cases.
    if (inc_fid >= 0) {
        uint32_t ds = fidx[inc_fid].dir_start, de = ds + fidx[inc_fid].dir_count;
        bool saw_missing = false, saw_abs = false, saw_inline_comment = false;
        bool saw_double_slash = false, saw_computed = false;
        for (uint32_t i = ds; i < de; i++) {
            const VfsDirEntry& d = dirs[i];
            if (d.kind != DIR_INCLUDE && d.kind != DIR_INCLUDE_NEXT) continue;
            std::string line = dir_line(vfs, d);
            std::string arg(vfs.d_data + d.arg_off, d.arg_len);
            if (line.find("missing_literal.h") != std::string::npos) {
                check_cond(d.resolved_fid == -1, "missing literal include -> -1");
                check_cond(arg == "missing_literal.h" && d.arg_len == 17,
                           "missing literal arg_off/arg_len is raw operand span");
                saw_missing = true;
            } else if (line.find("/reg/good_guard.h") != std::string::npos) {
                check_cond(d.resolved_fid == good_fid, "absolute quoted include resolves");
                check_cond(arg == "/reg/good_guard.h", "absolute quoted arg span");
                saw_abs = true;
            } else if (line.find("/**/") != std::string::npos) {
                check_cond(d.resolved_fid == good_fid, "#include/**/\"...\" resolves");
                check_cond(arg == "good_guard.h", "#include/**/ arg span skips comment");
                saw_inline_comment = true;
            } else if (line.find("sub//b.h") != std::string::npos) {
                check_cond(d.resolved_fid == sub_b_fid, "<sub//b.h> keeps // in path");
                check_cond(arg == "sub//b.h", "<sub//b.h> arg span raw");
                saw_double_slash = true;
            } else if (line.find("HDR_MACRO") != std::string::npos) {
                check_cond(d.resolved_fid == PP_INCLUDE_COMPUTED,
                           "#include MACRO_HDR -> PP_INCLUDE_COMPUTED (-2)");
                saw_computed = true;
            }
        }
        check_cond(saw_missing && saw_abs && saw_inline_comment &&
                   saw_double_slash && saw_computed,
                   "all include discovery regression cases observed");
    }

    bool pass = (g_fail == fails_before);
    printf("  Test 3: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

static bool run_test_disk_vfs() {
    printf("\n=== Phase 2A Test 4: Host VFS disk build regressions ===\n");
    int fails_before = g_fail;

    char tmpl[] = "/tmp/gpucc_p2a_disk_XXXXXX";
    char* base_c = mkdtemp(tmpl);
    if (!base_c) {
        printf("  [FAIL] mkdtemp failed\n");
        g_fail++;
        return false;
    }
    std::string base = base_c;

    // ---- Case A: 2+ quoted sibling includes; -I has a shadowing copy of 2nd.
    {
        std::string src = base + "/caseA/src";
        std::string inc = base + "/caseA/inc";
        write_text_file(src + "/main.c",
            "#include \"a.h\"\n"
            "#include \"b.h\"\n");
        write_text_file(src + "/a.h", "#define A_SIBLING 1\n");
        write_text_file(src + "/b.h", "#define B_SIBLING 1\n");
        write_text_file(inc + "/b.h", "#define B_SHADOW 2\n");

        MetalVfs vfs;
        HostVfsBuilder b;
        std::vector<int32_t> roots = b.build_and_upload(
            {src + "/main.c"}, {inc}, "", {}, vfs, {}, /*nostdinc=*/true);
        check_cond(roots.size() == 1 && roots[0] >= 0, "caseA TU loaded");
        int32_t main_fid = find_fid(vfs, src + "/main.c");
        int32_t a_fid = find_fid(vfs, src + "/a.h");
        int32_t b_fid = find_fid(vfs, src + "/b.h");
        int32_t shadow_fid = find_fid(vfs, inc + "/b.h");
        check_cond(main_fid >= 0 && a_fid >= 0 && b_fid >= 0,
                   "caseA sibling headers loaded");
        check_cond(shadow_fid < 0, "caseA shadow -I copy of 2nd sibling not loaded");
    }

    // ---- Case B: #include/**/, absolute quoted include, <sub//b.h>.
    {
        std::string spec = base + "/caseB/spec";
        std::string abs_dir = base + "/caseB/abs";
        std::string abs_hdr = abs_dir + "/abs.h";
        write_text_file(spec + "/b.h", "#define SPEC_B 1\n");
        write_text_file(spec + "/sub/b.h", "#define SUB_B 1\n");
        write_text_file(abs_dir + "/abs.h", "#define ABS_H 1\n");
        write_text_file(spec + "/main2.c",
            "#include/**/\"b.h\"\n"
            "#include \"" + abs_hdr + "\"\n"
            "#include <sub//b.h>\n");

        MetalVfs vfs;
        HostVfsBuilder b;
        std::vector<int32_t> roots = b.build_and_upload(
            {spec + "/main2.c"}, {spec}, "", {}, vfs, {}, /*nostdinc=*/true);
        check_cond(roots.size() == 1 && roots[0] >= 0, "caseB TU loaded");
        int32_t main_fid = find_fid(vfs, spec + "/main2.c");
        int32_t b_fid = find_fid(vfs, spec + "/b.h");
        int32_t sub_b_fid = find_fid(vfs, spec + "/sub/b.h");
        int32_t abs_fid = find_fid(vfs, abs_hdr);
        check_cond(main_fid >= 0 && b_fid >= 0 && sub_b_fid >= 0 && abs_fid >= 0,
                   "caseB all special-include targets loaded");

        MetalPpPass0 out;
        double gpu_ms = 0, wall_ms = 0;
        run_gpu_pp_pass0_metal(vfs, out, gpu_ms, wall_ms);
        CpuRefPpPass0 ref = cpu_ref_pp_pass0(vfs);
        std::string err;
        if (!verify_pp_pass0(out, ref, err)) {
            printf("  [FAIL] GPU vs CPU oracle mismatch (caseB):\n%s", err.c_str());
            g_fail++;
        }
        const VfsDirEntry* dirs = out.dirs.ptr<VfsDirEntry>();
        const VfsFileIndex* fidx = out.file_idx.ptr<VfsFileIndex>();
        int resolved = 0;
        if (main_fid >= 0) {
            uint32_t ds = fidx[main_fid].dir_start, de = ds + fidx[main_fid].dir_count;
            for (uint32_t i = ds; i < de; i++) {
                if (dirs[i].kind != DIR_INCLUDE) continue;
                std::string line = dir_line(vfs, dirs[i]);
                if (line.find("/**/") != std::string::npos) {
                    check_cond(dirs[i].resolved_fid == b_fid,
                               "disk #include/**/\"b.h\" resolves sibling");
                    resolved++;
                } else if (line.find("abs.h") != std::string::npos) {
                    check_cond(dirs[i].resolved_fid == abs_fid,
                               "disk absolute quoted include resolves directly");
                    resolved++;
                } else if (line.find("sub//b.h") != std::string::npos) {
                    check_cond(dirs[i].resolved_fid == sub_b_fid,
                               "disk <sub//b.h> resolves with raw // preserved");
                    resolved++;
                }
            }
        }
        check_cond(resolved == 3, "caseB all 3 special includes resolved");
    }

    // ---- Case C: overlapping/duplicate -I roots + include_next self exclusion.
    {
        std::string incA = base + "/caseC/incA";
        std::string incB = base + "/caseC/incB";
        write_text_file(incA + "/x.h", "#include_next <x.h>\n");
        write_text_file(incB + "/x.h", "#define X_FROM_B 1\n");
        write_text_file(incA + "/main3.c", "#include <x.h>\n");

        MetalVfs vfs;
        HostVfsBuilder b;
        std::vector<int32_t> roots = b.build_and_upload(
            {incA + "/main3.c"}, {incA, incA, incB}, "", {}, vfs, {}, /*nostdinc=*/true);
        check_cond(roots.size() == 1 && roots[0] >= 0, "caseC TU loaded");
        int32_t xa = find_fid(vfs, incA + "/x.h");
        int32_t xb = find_fid(vfs, incB + "/x.h");
        check_cond(xa >= 0 && xb >= 0 && xa != xb, "caseC both x.h copies loaded");
        if (xa >= 0 && xb >= 0) {
            check_cond(vfs.d_files[xa].include_dir_id == 0,
                       "caseC incA/x.h matched include_dir_id == 0");
            check_cond(vfs.d_files[xb].include_dir_id == 2,
                       "caseC incB/x.h matched include_dir_id == 2 (after overlap)");
            MetalPpPass0 out;
            double gpu_ms = 0, wall_ms = 0;
            run_gpu_pp_pass0_metal(vfs, out, gpu_ms, wall_ms);
            CpuRefPpPass0 ref = cpu_ref_pp_pass0(vfs);
            std::string err;
            if (!verify_pp_pass0(out, ref, err)) {
                printf("  [FAIL] GPU vs CPU oracle mismatch (caseC):\n%s", err.c_str());
                g_fail++;
            }
            const VfsDirEntry* dirs = out.dirs.ptr<VfsDirEntry>();
            const VfsFileIndex* fidx = out.file_idx.ptr<VfsFileIndex>();
            bool saw_next = false;
            uint32_t ds = fidx[xa].dir_start, de = ds + fidx[xa].dir_count;
            for (uint32_t i = ds; i < de; i++) {
                if (dirs[i].kind == DIR_INCLUDE_NEXT) {
                    check_cond(dirs[i].resolved_fid == xb,
                               "include_next skips duplicate-root self and finds incB");
                    check_cond(dirs[i].resolved_fid != xa, "include_next does not resolve to self");
                    saw_next = true;
                }
            }
            check_cond(saw_next, "caseC include_next directive present");
        }
    }

    rm_rf(base);
    bool pass = (g_fail == fails_before);
    printf("  Test 4: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================
// Benchmark: ~10 MB realistic multi-header VFS
// ============================================================
static void run_benchmark() {
    printf("\n============================================================\n");
    printf("Apple Metal Phase 2A Pass 0 Benchmark (%s)\n", [[metal_device() name] UTF8String]);
    printf("============================================================\n");

    std::vector<MetalVfsMemFile> files;
    const size_t target_bytes = 10u * 1024u * 1024u;
    size_t total_bytes = 0;
    const int NCOND = 14;
    const int NDEFS = 72;
    int hidx = 0;
    while (total_bytes < target_bytes && hidx < 4000) {
        char path[128];
        snprintf(path, sizeof(path), "/bench/inc/hdr_%05d.h", hidx);
        std::string c;
        c.reserve(9000);
        char line[512];
        snprintf(line, sizeof(line), "#ifndef HDR_%05d_H\n#define HDR_%05d_H 1\n", hidx, hidx);
        c += line;
        if (hidx > 0) {
            snprintf(line, sizeof(line), "#include \"hdr_%05d.h\"\n", hidx - 1);
            c += line;
        }
        for (int d = 0; d < NDEFS; d++) {
            switch (d % 6) {
                case 0:
                    snprintf(line, sizeof(line), "#define HDR_%05d_OBJ_%d %d\n", hidx, d, d * 7 + 1);
                    c += line;
                    break;
                case 1:
                    snprintf(line, sizeof(line), "#define HDR_%05d_FN_%d(a, b) ((a) + (b) * %d)\n", hidx, d, d);
                    c += line;
                    break;
                case 2:
                    snprintf(line, sizeof(line), "#define HDR_%05d_INT_%d 0x%XU\n", hidx, d, d * 131 + 3);
                    c += line;
                    break;
                case 3:
                    snprintf(line, sizeof(line), "#define HDR_%05d_EMPTY_%d\n", hidx, d);
                    c += line;
                    break;
                case 4:
                    snprintf(line, sizeof(line), "#define HDR_%05d_STR_%d(x) #x \"hdr#%d\"\n", hidx, d, d);
                    c += line;
                    break;
                default:
                    snprintf(line, sizeof(line),
                             "#define HDR_%05d_MULTI_%d(a, b) \\\n"
                             "    ((a) + /* c */ \\\n"
                             "     (b) * %d)\n", hidx, d, d);
                    c += line;
                    break;
            }
        }
        for (int k = 0; k < NCOND; k++) {
            snprintf(line, sizeof(line),
                     "#if 0\n"
                     "#define HDR_%05d_DEAD_%d 1\n"
                     "#elif 1\n"
                     "#if defined(HDR_%05d_OBJ_0)\n"
                     "#ifdef HDR_%05d_H\n"
                     "#define HDR_%05d_LIVE_%d %d\n"
                     "#else\n"
                     "#define HDR_%05d_ALT_%d 1\n"
                     "#endif\n"
                     "#endif\n"
                     "#else\n"
                     "#define HDR_%05d_NEVER_%d 1\n"
                     "#endif\n",
                     hidx, k, hidx, hidx, hidx, k, k, hidx, k, hidx, k);
            c += line;
        }
        for (int q = 0; q < 24; q++) {
            snprintf(line, sizeof(line),
                     "static inline int hdr_%05d_helper_%d(int x) { return x * %d; }\n",
                     hidx, q, q + 3);
            c += line;
        }
        c += "/* trailer comment: #define NOT_A_DIRECTIVE 1 */\n";
        c += "#endif\n";
        total_bytes += c.size();
        files.push_back({path, std::move(c)});
        hidx++;
    }
    // One TU including a few headers.
    {
        std::string c = "#include \"hdr_00000.h\"\n#include <hdr_00001.h>\n#define BENCH_TU 1\n";
        for (int i = 0; i < 8; i++) {
            char line[128];
            snprintf(line, sizeof(line), "#define BENCH_EXTRA_%d %d\n", i, i);
            c += line;
        }
        files.push_back({"/bench/main.c", std::move(c)});
    }

    MetalVfs vfs = HostVfsBuilder::build_from_memory(
        files, {"BENCH_DEF_1=1", "BENCH_DEF_2=2", "BENCH_FN(x)=(x)"}, {"/bench/inc"});
    printf("VFS files : %u\n", vfs.num_files);
    printf("VFS size  : %.2f MB (%u bytes)\n",
           (double)vfs.data_size / (1024.0 * 1024.0), vfs.data_size);

    MetalPpPass0 out;
    double gpu_ms = 0, wall_ms = 0;
    // 3 warmup runs
    for (int r = 0; r < 3; r++) run_gpu_pp_pass0_metal(vfs, out, gpu_ms, wall_ms);
    // 5 timed runs
    double sum_gpu = 0, sum_wall = 0;
    const int NRUNS = 5;
    for (int r = 0; r < NRUNS; r++) {
        run_gpu_pp_pass0_metal(vfs, out, gpu_ms, wall_ms);
        sum_gpu += gpu_ms;
        sum_wall += wall_ms;
    }
    double avg_gpu = sum_gpu / NRUNS;
    double avg_wall = sum_wall / NRUNS;

    // Single-threaded CPU reference oracle timing.
    auto c0 = std::chrono::high_resolution_clock::now();
    CpuRefPpPass0 ref = cpu_ref_pp_pass0(vfs);
    auto c1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();

    std::string err;
    bool ok = verify_pp_pass0(out, ref, err);
    double gb = (double)vfs.data_size / 1e9;
    double gbs = gb / (avg_gpu / 1e3 + 1e-12);
    double sp_gpu = cpu_ms / (avg_gpu + 1e-9);
    double sp_wall = cpu_ms / (avg_wall + 1e-9);

    printf("Directives: %u\n", out.num_dirs);
    printf("Macros    : %u total (%u VFS + %u predefs), params=%u, text=%.2f MB\n",
           out.num_vmd_defs, out.predef_def_start, out.num_predef_defs,
           out.num_vmd_params, (double)out.vmd_text_len / (1024.0 * 1024.0));
    printf("GPU_Pass0 : %8.3f ms GPU timestamps / %8.3f ms true wall-clock (%.2f GB/s)\n",
           avg_gpu, avg_wall, gbs);
    printf("CPU_ref   : %8.3f ms (single-thread reference oracle)\n", cpu_ms);
    printf("Speedup   : %8.2fx (GPU) / %.2fx (true wall-clock)\n", sp_gpu, sp_wall);
    if (!ok) {
        printf("Verify    : FAILED (mismatches):\n%s", err.c_str());
        g_fail++;
    } else {
        printf("Verify    : 0 mismatches (all dirs, defs, params, text, file_idx, links, blooms)\n");
    }
}

int main(int argc, char** argv) {
    bool bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    if (bench) {
        run_benchmark();
        printf("\n%s\n", g_fail == 0 ? "BENCHMARK VERIFIED: 0 mismatches" : "BENCHMARK FAILED");
        return g_fail == 0 ? 0 : 1;
    }
    printf("============================================================\n");
    printf("Apple Metal Phase 2A Tests (%s)\n", [[metal_device() name] UTF8String]);
    printf("============================================================\n");
    run_test_synthetic();
    run_test_real_repo();
    run_test_regressions_memory();
    run_test_disk_vfs();
    printf("\n============================================================\n");
    if (g_fail == 0) {
        printf("ALL PHASE 2A TESTS PASSED (0 failures)\n");
    } else {
        printf("PHASE 2A TESTS FAILED: %d failures\n", g_fail);
    }
    printf("============================================================\n");
    return g_fail == 0 ? 0 : 1;
}
