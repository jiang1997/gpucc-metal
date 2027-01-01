#pragma once

#include "common_metal.h"

#include <string>
#include <vector>

// ============================================================
// GPU-resident Virtual File System (Metal port of src/common.cuh + src/host_vfs.hpp)
// ============================================================
// All metadata lives in ONE unified-memory MTLBuffer slab
// (MTLResourceStorageModeShared) -> zero-copy host<->GPU access.

struct VfsFileEntry {
    uint32_t path_off;       // offset in d_paths (NUL-terminated)
    uint32_t path_len;
    uint32_t dir_off;        // parent directory offset in d_paths
    uint32_t dir_len;
    uint32_t data_off;       // offset in d_data (relative to slab base)
    uint32_t data_len;       // includes appended trailing '\n', excludes NUL
    uint64_t path_hash;      // FNV-1a of canonical path
    int32_t  include_dir_id; // which include search dir it came from (-1 if local)
    uint64_t guard_hash;     // 0 if no canonical include guard, else FNV-1a of guard name
    uint32_t guard_off;      // offset in d_paths
    uint32_t guard_len;
};

static_assert(sizeof(VfsFileEntry) == 56, "VfsFileEntry layout");

struct VfsLookupSlot {
    uint64_t key_hash;
    uint32_t key_off;        // offset in d_paths
    uint32_t key_len;
    int32_t  file_id;        // -1 if empty
    uint32_t _pad;
};

static_assert(sizeof(VfsLookupSlot) == 24, "VfsLookupSlot layout");

// GPU-facing constant struct (mirrored in pp_common.metal).
struct MetalVfsParams {
    uint32_t data_size;
    uint32_t num_files;
    uint32_t hash_cap;
    uint32_t num_inc_dirs;
    uint32_t predefs_len;
    uint32_t num_force_inc;
    uint64_t off_paths;
    uint64_t off_files;
    uint64_t off_hash;
    uint64_t off_inc_off;
    uint64_t off_inc_len;
    uint64_t off_predefs;
    int32_t  force_inc_fids[8];
    uint32_t _pad[2];
};

static_assert(sizeof(MetalVfsParams) == 112, "MetalVfsParams layout");

#ifdef __OBJC__
// Unified-memory VFS. Non-copyable, movable.
struct MetalVfs {
    MetalBuffer slab;

    uint32_t data_size = 0;     // total data region bytes (incl. per-file NULs)
    uint32_t paths_size = 0;
    uint32_t num_files = 0;
    uint32_t hash_cap = 0;      // power of two
    uint32_t num_inc_dirs = 0;
    uint32_t predefs_len = 0;
    uint32_t num_force_inc = 0;
    int32_t  force_inc_fids[8] = {};

    // 64-byte aligned slab offsets.
    uint64_t off_data = 0;
    uint64_t off_paths = 0;
    uint64_t off_files = 0;
    uint64_t off_hash = 0;
    uint64_t off_inc_off = 0;
    uint64_t off_inc_len = 0;
    uint64_t off_predefs = 0;

    // Host pointers directly into [slab.buf contents] -- zero copy.
    const char*       d_data = nullptr;
    const char*       d_paths = nullptr;
    const VfsFileEntry* d_files = nullptr;
    const VfsLookupSlot* d_hash = nullptr;
    const uint32_t*   d_inc_off = nullptr;
    const uint32_t*   d_inc_len = nullptr;
    const char*       d_predefs = nullptr;

    MetalVfs() = default;
    ~MetalVfs() { release(); }
    MetalVfs(const MetalVfs&) = delete;
    MetalVfs& operator=(const MetalVfs&) = delete;

    MetalVfs(MetalVfs&& o) noexcept { *this = std::move(o); }
    MetalVfs& operator=(MetalVfs&& o) noexcept {
        if (this == &o) return *this;
        release();
        slab.buf = o.slab.buf;
        slab.cap = o.slab.cap;
        data_size = o.data_size;
        paths_size = o.paths_size;
        num_files = o.num_files;
        hash_cap = o.hash_cap;
        num_inc_dirs = o.num_inc_dirs;
        predefs_len = o.predefs_len;
        num_force_inc = o.num_force_inc;
        for (int i = 0; i < 8; i++) force_inc_fids[i] = o.force_inc_fids[i];
        off_data = o.off_data;
        off_paths = o.off_paths;
        off_files = o.off_files;
        off_hash = o.off_hash;
        off_inc_off = o.off_inc_off;
        off_inc_len = o.off_inc_len;
        off_predefs = o.off_predefs;
        d_data = o.d_data;
        d_paths = o.d_paths;
        d_files = o.d_files;
        d_hash = o.d_hash;
        d_inc_off = o.d_inc_off;
        d_inc_len = o.d_inc_len;
        d_predefs = o.d_predefs;
        o.slab.buf = nil;
        o.slab.cap = 0;
        o.clear_views();
        return *this;
    }

    void clear_views() {
        data_size = paths_size = num_files = hash_cap = 0;
        num_inc_dirs = predefs_len = num_force_inc = 0;
        off_data = off_paths = off_files = off_hash = 0;
        off_inc_off = off_inc_len = off_predefs = 0;
        d_data = d_paths = d_predefs = nullptr;
        d_files = nullptr;
        d_hash = nullptr;
        d_inc_off = nullptr;
        d_inc_len = nullptr;
        for (int i = 0; i < 8; i++) force_inc_fids[i] = -1;
    }

    void release() {
        slab.release();
        clear_views();
    }

    MetalVfsParams params() const {
        MetalVfsParams p{};
        p.data_size = data_size;
        p.num_files = num_files;
        p.hash_cap = hash_cap;
        p.num_inc_dirs = num_inc_dirs;
        p.predefs_len = predefs_len;
        p.num_force_inc = num_force_inc;
        p.off_paths = off_paths;
        p.off_files = off_files;
        p.off_hash = off_hash;
        p.off_inc_off = off_inc_off;
        p.off_inc_len = off_inc_len;
        p.off_predefs = off_predefs;
        for (int i = 0; i < 8; i++) p.force_inc_fids[i] = force_inc_fids[i];
        return p;
    }
};

// ============================================================
// Host VFS Builder (macOS port of src/host_vfs.hpp)
// ============================================================

struct MetalVfsIncReq {
    bool is_quoted = false;
    bool is_next = false;
    bool pre_def = false;
    std::string rel;
};

struct MetalVfsMemFile {
    std::string path;
    std::string content;
};

struct HostVfsBuilder {
    HostVfsBuilder() = default;

    // Disk-based multi-threaded parallel BFS build -> single unified-memory slab.
    std::vector<int32_t> build_and_upload(
        const std::vector<std::string>& tu_paths,
        const std::vector<std::string>& user_inc_dirs,
        const std::string& builtin_inc_dir,
        const std::vector<std::string>& cli_defines,
        MetalVfs& out_vfs,
        const std::vector<std::string>& force_includes = {},
        bool nostdinc = false);

    // Memory-only helper for unit tests: all files provided up-front.
    // Relative paths/inc_dirs are rooted at "/" so disk-free trees are canonical.
    static MetalVfs build_from_memory(
        const std::vector<MetalVfsMemFile>& files,
        const std::vector<std::string>& cli_defines = {},
        const std::vector<std::string>& include_dirs = {},
        const std::vector<std::string>& force_includes = {});

    // Path helpers (exposed for tests / oracle).
    static std::string norm_path(const std::string& p);
    static std::string dirname_of(const std::string& p);
    static std::string make_abs(const std::string& p);

    // Canonical include-guard detector (exports FNV-1a hash + macro name).
    static void detect_include_guard(
        const char* s, size_t len, uint64_t& out_hash, std::string& out_name);
};

// Convenience wrappers.
inline std::vector<int32_t> vfs_build_and_upload(
    const std::vector<std::string>& tu_paths,
    const std::vector<std::string>& user_inc_dirs,
    const std::string& builtin_inc_dir,
    const std::vector<std::string>& cli_defines,
    MetalVfs& out_vfs,
    const std::vector<std::string>& force_includes = {},
    bool nostdinc = false)
{
    HostVfsBuilder b;
    return b.build_and_upload(tu_paths, user_inc_dirs, builtin_inc_dir,
                              cli_defines, out_vfs, force_includes, nostdinc);
}
#endif // __OBJC__
