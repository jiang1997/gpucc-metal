#include "vfs_metal.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <new>
#include <queue>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

inline uint64_t vfs_fnv1a(const char* s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

inline bool vfs_is_ident_start(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$';
}
inline bool vfs_is_ident_cont(unsigned char c) {
    return vfs_is_ident_start(c) || (c >= '0' && c <= '9');
}

// ============================================================
// Small reusable thread pool (zero per-level spawn overhead)
// ============================================================
struct VfsPool {
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::mutex submit_mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<void(size_t)> cur_fn;
    std::atomic<size_t> next_idx{0};
    size_t total_items = 0;
    size_t gen = 0;
    size_t active_workers = 0;
    bool stop = false;

    static unsigned default_threads() {
        unsigned n = std::thread::hardware_concurrency();
        if (n > 16) n = 16;
        if (n < 2) n = 2;
        return n;
    }

    explicit VfsPool(unsigned nthr = default_threads()) {
        workers.reserve(nthr);
        for (unsigned t = 0; t < nthr; t++) {
            workers.emplace_back([this]() {
                size_t my_gen = 0;
                while (true) {
                    std::function<void(size_t)> fn;
                    size_t n = 0;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        fn = cur_fn;
                        n = total_items;
                    }
                    while (true) {
                        size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= n) break;
                        fn(i);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (--active_workers == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    ~VfsPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& w : workers) if (w.joinable()) w.join();
    }

    template <typename Fn>
    void parallel_for(size_t n, Fn&& fn, size_t min_par = 4) {
        std::lock_guard<std::mutex> submit_lk(submit_mtx);
        if (n == 0) return;
        if (n < min_par || workers.size() <= 1) {
            for (size_t i = 0; i < n; i++) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            cur_fn = fn;
            total_items = n;
            next_idx.store(0, std::memory_order_relaxed);
            active_workers = workers.size();
            gen++;
        }
        cv_work.notify_all();
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&]() { return active_workers == 0; });
        cur_fn = nullptr;
    }
};

VfsPool& vfs_pool() {
    static VfsPool* p = new VfsPool();
    return *p;
}

// ============================================================
// Directive/include scanning helpers (portable scalar)
// ============================================================

// Returns true if position `pos` is a '#' at the beginning of a logical line.
inline bool is_line_start_hash(const char* base, size_t len, size_t pos) {
    if (pos >= len || base[pos] != '#') return false;
    size_t ls = pos;
    while (ls > 0) {
        char prev = base[ls - 1];
        if (prev == '\n' || prev == '\0') break;
        if (prev != ' ' && prev != '\t') return false;
        ls--;
    }
    if (ls >= 2 && base[ls - 1] == '\n' && base[ls - 2] == '\\') return false;
    if (ls >= 3 && base[ls - 1] == '\n' && base[ls - 2] == '\r' && base[ls - 3] == '\\') return false;
    return true;
}

static const char* skip_ws_com_inline(const char* p, const char* end) {
    while (p < end) {
        char c = *p;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v') {
            p++;
            continue;
        }
        if (c == '\\' && p + 1 < end && p[1] == '\n') { p += 2; continue; }
        if (c == '\\' && p + 2 < end && p[1] == '\r' && p[2] == '\n') { p += 3; continue; }
        if (c == '/' && p + 1 < end && p[1] == '*') {
            p += 2;
            while (p + 1 < end && !(p[0] == '*' && p[1] == '/')) p++;
            if (p + 1 < end) p += 2; else p = end;
            continue;
        }
        break;
    }
    return p;
}

static void scan_file_includes(const char* buf, size_t rd, std::vector<MetalVfsIncReq>& reqs) {
    reqs.clear();
    bool seen_def = false;
    int if_depth = 0;
    uint8_t st = S_BOL;
    for (size_t i = 0; i < rd; i++) {
        unsigned char c = (unsigned char)buf[i];
        if (c == '#' && (st == S_CODE || st == S_BOL) && is_line_start_hash(buf, rd, i)) {
            const char* le = (const char*)memchr(buf + i, '\n', rd - i);
            const char* end = le ? le : (buf + rd);
            const char* p = buf + i + 1;
            while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) p++;
            auto kw_at = [&](const char* q, const char* kw, size_t kl) -> bool {
                if ((size_t)(end - q) < kl) return false;
                if (memcmp(q, kw, kl) != 0) return false;
                if (q + kl == end) return true;
                char nx = q[kl];
                return nx == ' ' || nx == '\t' || nx == '\r' || nx == '<' || nx == '"' ||
                       nx == '(' || nx == '/';
            };
            auto add_literal_include = [&](const char* q, bool is_next) -> bool {
                q = skip_ws_com_inline(q, end);
                if (q < end && (*q == '"' || *q == '<')) {
                    char open_ch = *q;
                    char close_ch = (open_ch == '"') ? '"' : '>';
                    const char* ns = q + 1;
                    std::string rel;
                    const char* rp = ns;
                    bool closed = false;
                    while (rp < end) {
                        if (*rp == '\\' && rp + 1 < end && rp[1] == '\n') { rp += 2; continue; }
                        if (*rp == '\\' && rp + 2 < end && rp[1] == '\r' && rp[2] == '\n') { rp += 3; continue; }
                        if (*rp == close_ch) { closed = true; break; }
                        rel.push_back(*rp++);
                    }
                    if (closed && !rel.empty()) {
                        MetalVfsIncReq rq;
                        rq.is_quoted = (open_ch == '"');
                        rq.is_next = is_next;
                        rq.pre_def = (!seen_def && if_depth == 0);
                        rq.rel = std::move(rel);
                        reqs.push_back(std::move(rq));
                    }
                    return true;
                }
                return false;
            };
            if (kw_at(p, "include_next", 12)) {
                add_literal_include(p + 12, true);
            } else if (kw_at(p, "include", 7)) {
                add_literal_include(p + 7, false);
            } else if (kw_at(p, "define", 6)) {
                const char* m = p + 6;
                while (m < end && (*m == ' ' || *m == '\t' || *m == '\r')) m++;
                bool is_pr_fmt = (m + 6 <= end && memcmp(m, "pr_fmt", 6) == 0 &&
                                  (m + 6 == end || m[6] == '(' || m[6] == ' ' || m[6] == '\t' || m[6] == '\r'));
                if (!is_pr_fmt) seen_def = true;
            } else if (kw_at(p, "undef", 5)) {
                seen_def = true;
            } else if (kw_at(p, "ifdef", 5) || kw_at(p, "ifndef", 6) ||
                       ((size_t)(end - p) >= 2 && memcmp(p, "if", 2) == 0 &&
                        (p + 2 == end || p[2] == ' ' || p[2] == '\t' || p[2] == '\r' || p[2] == '('))) {
                if_depth++;
            } else if (kw_at(p, "endif", 5)) {
                if (if_depth > 0) if_depth--;
            }
        }
        st = host_dfa_apply(host_dfa_char_trans(c), st);
    }
}

static bool skip_ws_com(const char* s, size_t len, size_t& pos) {
    while (pos < len) {
        if (host_is_space_ch((unsigned char)s[pos])) { pos++; continue; }
        if (pos + 1 < len && s[pos] == '/' && s[pos + 1] == '/') {
            const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
            pos = nl ? (size_t)(nl - s) : len;
            continue;
        }
        if (pos + 1 < len && s[pos] == '/' && s[pos + 1] == '*') {
            pos += 2;
            while (pos + 1 < len) {
                const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                if (!st) { pos = len; break; }
                pos = (size_t)(st - s);
                if (s[pos + 1] == '/') { pos += 2; break; }
                pos++;
            }
            continue;
        }
        break;
    }
    return pos >= len;
}

static size_t find_interesting_in_line(const char* s, size_t pos, size_t len) {
    while (pos < len) {
        char c = s[pos];
        if (c == '\n' || c == '"' || c == '\'' || c == '/') return pos;
        pos++;
    }
    return len;
}

// ============================================================
// Loaded file + disk reading
// ============================================================
struct LoadedFile {
    std::string path;
    std::string bytes;      // rd bytes + '\n' + '\0'
    uint32_t data_len = 0;  // rd + 1 (includes appended '\n', excludes NUL)
    uint64_t guard_hash = 0;
    std::string guard_name;
    int32_t include_dir_id = -1;
    std::vector<MetalVfsIncReq> incs;
    bool ok = false;
};

static LoadedFile read_disk_file(const std::string& np, int32_t inc_dir_id) {
    LoadedFile lf;
    lf.path = np;
    lf.include_dir_id = inc_dir_id;
    std::string bytes;
    size_t rd = 0;
    for (int attempt = 0; attempt < 2; attempt++) {
        int fd = ::open(np.c_str(), O_RDONLY);
        if (fd < 0) return lf;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) { ::close(fd); return lf; }
        size_t sz = (size_t)st.st_size;
        bytes.resize(sz + 2);
        rd = 0;
        while (rd < sz) {
            ssize_t n = ::read(fd, &bytes[rd], sz - rd);
            if (n <= 0) break;
            rd += (size_t)n;
        }
        ::close(fd);
        if (rd == sz || attempt == 1) break;
    }
    bytes.resize(rd + 2);
    bytes[rd] = '\n';
    bytes[rd + 1] = '\0';
    lf.bytes = std::move(bytes);
    lf.data_len = (uint32_t)(rd + 1);
    scan_file_includes(lf.bytes.data(), rd, lf.incs);
    HostVfsBuilder::detect_include_guard(lf.bytes.data(), rd, lf.guard_hash, lf.guard_name);
    lf.ok = true;
    return lf;
}

struct BuildState {
    std::vector<std::string> inc_dirs;
    std::string predefs;
    std::string paths_buf;
    std::vector<VfsFileEntry> files;
    std::vector<std::string> file_data; // aligned with files: bytes including NUL
    std::vector<std::vector<MetalVfsIncReq>> file_incs; // aligned with files: pre-scanned includes
    std::vector<int32_t> force_fids;
    uint64_t cur_data_off = 0;
    bool overflow = false;
};

static void finalize_vfs_to_slab(
    const std::vector<std::string>& inc_dirs,
    const std::string& predefs,
    const std::string& paths_buf,
    const std::vector<VfsFileEntry>& files,
    const std::vector<std::string>& file_data,
    const std::vector<int32_t>& force_fids,
    uint64_t cur_data_off,
    MetalVfs& out_vfs)
{
    // Preserve out_vfs.slab capacity across builds; only reset metadata.
    out_vfs.clear_views();

    auto reject = [&](const char* what) {
        fprintf(stderr, "metal-vfs: %s overflow; refusing to build VFS\n", what);
        out_vfs.release();
    };
    if (cur_data_off > (uint64_t)UINT32_MAX) {
        reject("data region size");
        return;
    }
    if (paths_buf.size() > (size_t)UINT32_MAX || predefs.size() > (size_t)UINT32_MAX) {
        reject("metadata size");
        return;
    }

    size_t cap_sz = 64u;
    while (cap_sz < files.size() * 4u) {
        if (cap_sz > (SIZE_MAX >> 1u)) { reject("lookup table size"); return; }
        cap_sz <<= 1u;
        if (cap_sz == 0u) { reject("lookup table size"); return; }
    }
    uint32_t cap = (uint32_t)cap_sz;
    std::vector<VfsLookupSlot> htab;
    try {
        htab.assign(cap, VfsLookupSlot{0, 0, 0, -1, 0});
    } catch (const std::bad_alloc&) {
        reject("lookup table allocation");
        return;
    }
    for (uint32_t i = 0; i < (uint32_t)files.size(); i++) {
        uint64_t h = files[i].path_hash;
        uint32_t slot = (uint32_t)(h & (cap - 1));
        while (htab[slot].file_id != -1) slot = (slot + 1) & (cap - 1);
        htab[slot].key_hash = h;
        htab[slot].key_off = files[i].path_off;
        htab[slot].key_len = files[i].path_len;
        htab[slot].file_id = (int32_t)i;
    }

    std::vector<uint32_t> inc_off(inc_dirs.size(), 0);
    std::vector<uint32_t> inc_len(inc_dirs.size(), 0);
    std::string paths_all = paths_buf;
    for (size_t i = 0; i < inc_dirs.size(); i++) {
        if (paths_all.size() > (size_t)UINT32_MAX) { reject("paths buffer size"); return; }
        inc_off[i] = (uint32_t)paths_all.size();
        inc_len[i] = (uint32_t)inc_dirs[i].size();
        paths_all.append(inc_dirs[i]);
        paths_all.push_back('\0');
    }
    if (paths_all.size() > (size_t)UINT32_MAX) { reject("paths buffer size"); return; }

    auto add_checked = [](size_t a, size_t b, size_t& out) -> bool {
        if (a > SIZE_MAX - b) return false;
        out = a + b;
        return true;
    };
    auto al64 = [](size_t v, size_t& out) -> bool {
        if (v > SIZE_MAX - 63u) return false;
        out = (v + 63u) & ~size_t(63u);
        return true;
    };
    auto mul_checked = [](size_t a, size_t b, size_t& out) -> bool {
        if (a != 0u && b > SIZE_MAX / a) return false;
        out = a * b;
        return true;
    };

    size_t pos = 0;
    if (!add_checked((size_t)cur_data_off, 16u, pos) || !al64(pos, pos)) {
        reject("slab layout");
        return;
    }
    uint64_t off_paths = 0, off_files = 0, off_hash = 0;
    uint64_t off_inc_off = 0, off_inc_len = 0, off_predefs = 0;
    auto reserve = [&](size_t count, size_t elem_size, uint64_t& off) -> bool {
        size_t raw = 0;
        if (!mul_checked(count, elem_size, raw)) return false;
        if (!add_checked(raw, 16u, raw)) return false;
        size_t aligned = 0;
        if (!al64(raw, aligned)) return false;
        off = (uint64_t)pos;
        return add_checked(pos, aligned, pos);
    };
    if (!reserve(paths_all.size(), 1u, off_paths)) { reject("paths field"); return; }
    if (!reserve(files.size(), sizeof(VfsFileEntry), off_files)) { reject("files field"); return; }
    if (!reserve(htab.size(), sizeof(VfsLookupSlot), off_hash)) { reject("hash field"); return; }
    if (!reserve(inc_off.size(), sizeof(uint32_t), off_inc_off)) { reject("inc_off field"); return; }
    if (!reserve(inc_len.size(), sizeof(uint32_t), off_inc_len)) { reject("inc_len field"); return; }
    if (!reserve(predefs.size(), 1u, off_predefs)) { reject("predefs field"); return; }
    size_t total = pos;

    id<MTLDevice> dev = metal_device();
    out_vfs.slab.ensure(dev, total);
    char* base = (char*)out_vfs.slab.raw();
    memset(base, 0, total);

    size_t nf = files.size();
    vfs_pool().parallel_for(nf, [&](size_t i) {
        const std::string& src = file_data[i];
        if (!src.empty()) memcpy(base + files[i].data_off, src.data(), src.size());
    }, 16);
    if (paths_all.size()) memcpy(base + off_paths, paths_all.data(), paths_all.size());
    if (!files.empty()) memcpy(base + off_files, files.data(), sizeof(VfsFileEntry) * files.size());
    memcpy(base + off_hash, htab.data(), sizeof(VfsLookupSlot) * htab.size());
    if (!inc_off.empty()) memcpy(base + off_inc_off, inc_off.data(), sizeof(uint32_t) * inc_off.size());
    if (!inc_len.empty()) memcpy(base + off_inc_len, inc_len.data(), sizeof(uint32_t) * inc_len.size());
    if (!predefs.empty()) memcpy(base + off_predefs, predefs.data(), predefs.size());

    out_vfs.data_size = (uint32_t)cur_data_off;
    out_vfs.paths_size = (uint32_t)paths_all.size();
    out_vfs.num_files = (uint32_t)files.size();
    out_vfs.hash_cap = cap;
    out_vfs.num_inc_dirs = (uint32_t)inc_dirs.size();
    out_vfs.predefs_len = (uint32_t)predefs.size();
    out_vfs.num_force_inc = (uint32_t)(force_fids.size() < 8 ? force_fids.size() : 8);
    for (int i = 0; i < 8; i++) out_vfs.force_inc_fids[i] = -1;
    for (uint32_t k = 0; k < out_vfs.num_force_inc; k++) out_vfs.force_inc_fids[k] = force_fids[k];
    out_vfs.off_data = 0;
    out_vfs.off_paths = off_paths;
    out_vfs.off_files = off_files;
    out_vfs.off_hash = off_hash;
    out_vfs.off_inc_off = off_inc_off;
    out_vfs.off_inc_len = off_inc_len;
    out_vfs.off_predefs = off_predefs;
    out_vfs.d_data = base;
    out_vfs.d_paths = base + off_paths;
    out_vfs.d_files = (const VfsFileEntry*)(base + off_files);
    out_vfs.d_hash = (const VfsLookupSlot*)(base + off_hash);
    out_vfs.d_inc_off = (const uint32_t*)(base + off_inc_off);
    out_vfs.d_inc_len = (const uint32_t*)(base + off_inc_len);
    out_vfs.d_predefs = base + off_predefs;
}

static std::string format_predefs(const std::vector<std::string>& cli_defines) {
    std::string pd;
    pd.reserve(1024);
    for (const auto& def : cli_defines) {
        auto eq = def.find('=');
        pd += "#define ";
        if (eq == std::string::npos) {
            pd += def;
            pd += " 1\n";
        } else {
            pd.append(def.data(), eq);
            pd.push_back(' ');
            pd.append(def.data() + eq + 1, def.size() - eq - 1);
            pd.push_back('\n');
        }
    }
    return pd;
}

static int32_t make_file_entry(BuildState& st, LoadedFile& lf)
{
    uint64_t add = (uint64_t)lf.bytes.size();
    if (st.cur_data_off > (uint64_t)UINT32_MAX ||
        add > (uint64_t)UINT32_MAX - st.cur_data_off) {
        fprintf(stderr, "metal-vfs: data region size overflow (4 GiB limit)\n");
        st.overflow = true;
        return -1;
    }
    uint64_t new_paths_len = (uint64_t)st.paths_buf.size() + lf.path.size() + 1u +
                             HostVfsBuilder::dirname_of(lf.path).size() + 1u +
                             lf.guard_name.size() + 1u;
    if (new_paths_len > (uint64_t)UINT32_MAX) {
        fprintf(stderr, "metal-vfs: paths buffer size overflow (4 GiB limit)\n");
        st.overflow = true;
        return -1;
    }
    uint32_t data_off = (uint32_t)st.cur_data_off;
    st.cur_data_off += add;

    std::string dir = HostVfsBuilder::dirname_of(lf.path);
    uint32_t p_off = (uint32_t)st.paths_buf.size();
    st.paths_buf.append(lf.path);
    st.paths_buf.push_back('\0');
    uint32_t d_off = (uint32_t)st.paths_buf.size();
    st.paths_buf.append(dir);
    st.paths_buf.push_back('\0');

    uint32_t g_off = 0, g_len = 0;
    if (lf.guard_hash != 0 && !lf.guard_name.empty()) {
        g_off = (uint32_t)st.paths_buf.size();
        g_len = (uint32_t)lf.guard_name.size();
        st.paths_buf.append(lf.guard_name);
        st.paths_buf.push_back('\0');
    }

    VfsFileEntry e{};
    e.path_off = p_off;
    e.path_len = (uint32_t)lf.path.size();
    e.dir_off = d_off;
    e.dir_len = (uint32_t)dir.size();
    e.data_off = data_off;
    e.data_len = lf.data_len;
    e.path_hash = vfs_fnv1a(lf.path.data(), lf.path.size());
    e.include_dir_id = lf.include_dir_id;
    e.guard_hash = lf.guard_hash;
    e.guard_off = g_off;
    e.guard_len = g_len;
    int32_t id = (int32_t)st.files.size();
    st.files.push_back(e);
    st.file_data.push_back(std::move(lf.bytes));
    st.file_incs.push_back(std::move(lf.incs));
    return id;
}

} // namespace

// ============================================================
// HostVfsBuilder path helpers
// ============================================================
std::string HostVfsBuilder::norm_path(const std::string& p) {
    if (p.empty()) return ".";
    if (p.find("/.") == std::string::npos && p.find("//") == std::string::npos &&
        (p.size() < 2 || p[0] != '.' || p[1] != '/')) {
        return p;
    }
    std::vector<std::string_view> parts;
    parts.reserve(16);
    bool abs = (p[0] == '/');
    size_t i = 0, n = p.size();
    while (i < n) {
        while (i < n && p[i] == '/') i++;
        size_t j = i;
        while (j < n && p[j] != '/') j++;
        if (j > i) {
            std::string_view seg(p.data() + i, j - i);
            if (seg == ".") {
            } else if (seg == "..") {
                if (!parts.empty() && parts.back() != "..") parts.pop_back();
                else if (!abs) parts.push_back("..");
            } else {
                parts.push_back(seg);
            }
        }
        i = j;
    }
    std::string res;
    res.reserve(p.size());
    if (abs) res.push_back('/');
    for (size_t k = 0; k < parts.size(); k++) {
        if (k > 0) res.push_back('/');
        res.append(parts[k].data(), parts[k].size());
    }
    if (res.empty()) res = abs ? "/" : ".";
    return res;
}

std::string HostVfsBuilder::dirname_of(const std::string& p) {
    auto pos = p.find_last_of('/');
    if (pos == std::string::npos) return ".";
    if (pos == 0) return "/";
    return p.substr(0, pos);
}

std::string HostVfsBuilder::make_abs(const std::string& p) {
    if (!p.empty() && p[0] == '/') return p;
    char cwdbuf[4096];
    if (!::getcwd(cwdbuf, sizeof(cwdbuf))) return p;
    std::string r(cwdbuf);
    if (r.empty() || r.back() != '/') r.push_back('/');
    r.append(p);
    return r;
}

void HostVfsBuilder::detect_include_guard(
    const char* s, size_t len, uint64_t& out_hash, std::string& out_name)
{
    out_hash = 0;
    out_name.clear();
    size_t pos = 0;
    skip_ws_com(s, len, pos);
    if (pos >= len || s[pos] != '#') return;
    pos++;
    while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
    if (pos + 6 >= len || memcmp(s + pos, "ifndef", 6) != 0 ||
        (s[pos + 6] != ' ' && s[pos + 6] != '\t')) return;
    pos += 6;
    while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
    size_t gs = pos;
    while (pos < len && vfs_is_ident_cont((unsigned char)s[pos])) pos++;
    size_t ge = pos;
    if (ge <= gs) return;
    std::string gname(s + gs, ge - gs);
    const char* nl0 = (const char*)memchr(s + pos, '\n', len - pos);
    pos = nl0 ? (size_t)(nl0 - s) + 1u : len;

    // Canonical guards require `#define GUARD` as the next directive.
    skip_ws_com(s, len, pos);
    if (pos >= len || s[pos] != '#') return;
    pos++;
    while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
    if (pos + 6 >= len || memcmp(s + pos, "define", 6) != 0 ||
        (s[pos + 6] != ' ' && s[pos + 6] != '\t')) return;
    pos += 6;
    while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
    size_t ds = pos;
    while (pos < len && vfs_is_ident_cont((unsigned char)s[pos])) pos++;
    if (pos - ds != gname.size() || memcmp(s + ds, gname.data(), gname.size()) != 0) return;
    const char* nl1 = (const char*)memchr(s + pos, '\n', len - pos);
    pos = nl1 ? (size_t)(nl1 - s) + 1u : len;

    int depth = 1;
    size_t endif_end = 0;
    bool ok = true;
    while (pos < len && depth > 0) {
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) pos++;
        if (pos >= len) break;
        if (pos + 1 < len && s[pos] == '/' && s[pos + 1] == '*') {
            pos += 2;
            while (pos + 1 < len) {
                const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                if (!st) { pos = len; break; }
                pos = (size_t)(st - s);
                if (s[pos + 1] == '/') { pos += 2; break; }
                pos++;
            }
            continue;
        }
        if (pos + 1 < len && s[pos] == '/' && s[pos + 1] == '/') {
            const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
            pos = nl ? (size_t)(nl - s) : len;
            continue;
        }
        if (s[pos] == '#') {
            pos++;
            while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
            size_t ks = pos;
            while (pos < len && vfs_is_ident_cont((unsigned char)s[pos])) pos++;
            size_t kl = pos - ks;
            if ((kl == 2 && memcmp(s + ks, "if", 2) == 0) ||
                (kl == 5 && memcmp(s + ks, "ifdef", 5) == 0) ||
                (kl == 6 && memcmp(s + ks, "ifndef", 6) == 0)) {
                depth++;
            } else if (kl == 5 && memcmp(s + ks, "endif", 5) == 0) {
                depth--;
                if (depth == 0) {
                    const char* nl = (const char*)memchr(s + pos, '\n', len - pos);
                    pos = nl ? (size_t)(nl - s) + 1u : len;
                    endif_end = pos;
                    break;
                }
            } else if (depth == 1 &&
                       ((kl == 4 && memcmp(s + ks, "else", 4) == 0) ||
                        (kl == 4 && memcmp(s + ks, "elif", 4) == 0))) {
                ok = false;
                break;
            }
        }
        while (pos < len && s[pos] != '\n') {
            pos = find_interesting_in_line(s, pos, len);
            if (pos >= len || s[pos] == '\n') break;
            if (s[pos] == '"' || s[pos] == '\'') {
                char q = s[pos++];
                while (pos < len && s[pos] != q && s[pos] != '\n') {
                    if (s[pos] == '\\' && pos + 1 < len) pos += 2;
                    else pos++;
                }
                if (pos < len && s[pos] == q) pos++;
            } else if (pos + 1 < len && s[pos] == '/' && s[pos + 1] == '*') {
                pos += 2;
                while (pos + 1 < len) {
                    const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                    if (!st) { pos = len; break; }
                    pos = (size_t)(st - s);
                    if (s[pos + 1] == '/') { pos += 2; break; }
                    pos++;
                }
            } else if (pos + 1 < len && s[pos] == '/' && s[pos + 1] == '/') {
                const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
                pos = nl ? (size_t)(nl - s) : len;
                break;
            } else {
                pos++;
            }
        }
        if (pos < len && s[pos] == '\n') pos++;
    }
    if (ok && depth == 0 && endif_end > 0) {
        size_t tail = endif_end;
        skip_ws_com(s, len, tail);
        if (tail >= len) {
            out_name = std::move(gname);
            out_hash = vfs_fnv1a(out_name.data(), out_name.size());
        }
    }
}

// ============================================================
// Disk-based parallel BFS build
// ============================================================
std::vector<int32_t> HostVfsBuilder::build_and_upload(
    const std::vector<std::string>& tu_paths,
    const std::vector<std::string>& user_inc_dirs,
    const std::string& builtin_inc_dir,
    const std::vector<std::string>& cli_defines,
    MetalVfs& out_vfs,
    const std::vector<std::string>& force_includes,
    bool nostdinc)
{
    BuildState st;
    st.predefs = format_predefs(cli_defines);

    for (const auto& d : user_inc_dirs) st.inc_dirs.push_back(norm_path(make_abs(d)));
    if (!builtin_inc_dir.empty()) st.inc_dirs.push_back(norm_path(make_abs(builtin_inc_dir)));
    if (!nostdinc) {
        const char* sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include";
        struct stat sst{};
        if (::stat(sdk, &sst) == 0 && S_ISDIR(sst.st_mode)) st.inc_dirs.push_back(sdk);
        else st.inc_dirs.push_back("/usr/include");
        // macOS SDK omits compiler builtin headers such as <stdbool.h>; add
        // the clang resource include dir if present (deterministic order).
        const char* clang_lib = "/Library/Developer/CommandLineTools/usr/lib/clang";
        DIR* cd = ::opendir(clang_lib);
        if (cd) {
            std::vector<std::string> vers;
            while (struct dirent* de = ::readdir(cd)) {
                if (de->d_name[0] == '.') continue;
                vers.emplace_back(de->d_name);
            }
            ::closedir(cd);
            std::sort(vers.begin(), vers.end());
            for (const auto& v : vers) {
                std::string idir = std::string(clang_lib) + "/" + v + "/include";
                std::string probe = idir + "/stdbool.h";
                if (::stat(probe.c_str(), &sst) == 0 && S_ISREG(sst.st_mode)) {
                    st.inc_dirs.push_back(idir);
                    break;
                }
            }
        }
    }

    std::unordered_map<std::string, int32_t> path_to_id;
    std::unordered_set<std::string> missing_paths;
    std::unordered_map<std::string, int32_t> angle_inc_cache;
    path_to_id.reserve(tu_paths.size() * 2 + 1024);
    missing_paths.reserve(1024);
    angle_inc_cache.reserve(1024);

    std::vector<int32_t> pending; // BFS queue
    auto match_inc_dir_for_path = [&](const std::string& np) -> int32_t {
        for (size_t k = 0; k < st.inc_dirs.size(); k++) {
            const std::string& d = st.inc_dirs[k];
            if (d == "/") {
                if (!np.empty() && np[0] == '/') return (int32_t)k;
            } else if (np.size() > d.size() + 1u &&
                       np.compare(0, d.size(), d) == 0 && np[d.size()] == '/') {
                return (int32_t)k;
            }
        }
        return -1;
    };
    auto commit_loaded = [&](LoadedFile& lf) -> int32_t {
        auto it = path_to_id.find(lf.path);
        if (it != path_to_id.end()) return it->second;
        if (!lf.ok) { missing_paths.insert(lf.path); return -1; }
        int32_t new_id = (int32_t)st.files.size();
        if (make_file_entry(st, lf) < 0) return -1;
        path_to_id.emplace(lf.path, new_id);
        pending.push_back(new_id);
        return new_id;
    };
    auto load_one = [&](const std::string& raw_path, int32_t inc_id) -> int32_t {
        std::string np = norm_path(raw_path);
        auto it = path_to_id.find(np);
        if (it != path_to_id.end()) return it->second;
        if (missing_paths.count(np)) return -1;
        LoadedFile lf = read_disk_file(np, inc_id);
        return commit_loaded(lf);
    };

    // Normalize all root TU paths, read unique ones in parallel across the
    // pool, then commit in exact tu_paths order to keep file_id assignment and
    // data offsets 100% deterministic.
    std::vector<int32_t> root_ids;
    root_ids.reserve(tu_paths.size());
    if (!tu_paths.empty()) {
        std::vector<std::string> tu_np(tu_paths.size());
        std::unordered_map<std::string, size_t> np_to_ui;
        np_to_ui.reserve(tu_paths.size() * 2);
        std::vector<std::string> unique_np;
        unique_np.reserve(tu_paths.size());
        std::vector<size_t> tu_uid(tu_paths.size());
        for (size_t i = 0; i < tu_paths.size(); i++) {
            tu_np[i] = norm_path(make_abs(tu_paths[i]));
            auto it = np_to_ui.find(tu_np[i]);
            if (it == np_to_ui.end()) {
                size_t ui = unique_np.size();
                np_to_ui.emplace(tu_np[i], ui);
                unique_np.push_back(tu_np[i]);
                tu_uid[i] = ui;
            } else {
                tu_uid[i] = it->second;
            }
        }
        size_t n_unique = unique_np.size();
        std::vector<LoadedFile> lfs(n_unique);
        vfs_pool().parallel_for(n_unique, [&](size_t i) {
            lfs[i] = read_disk_file(unique_np[i], -1);
        });
        const int32_t kUncommitted = -2;
        std::vector<int32_t> uid_fid(n_unique, kUncommitted);
        for (size_t i = 0; i < tu_paths.size(); i++) {
            size_t ui = tu_uid[i];
            int32_t id = uid_fid[ui];
            if (id == kUncommitted) {
                id = commit_loaded(lfs[ui]);
                uid_fid[ui] = id;
            }
            root_ids.push_back(id);
            if (id < 0) fprintf(stderr, "metal-vfs: cannot open input file: %s\n", tu_paths[i].c_str());
        }
    }

    for (const auto& fi : force_includes) {
        int32_t fid = load_one(make_abs(fi), -1);
        if (fid < 0) {
            for (size_t k = 0; k < st.inc_dirs.size(); k++) {
                fid = load_one(st.inc_dirs[k] + "/" + fi, (int32_t)k);
                if (fid >= 0) break;
            }
        }
        if (fid >= 0) st.force_fids.push_back(fid);
    }

    // Parallel BFS levels.
    struct Job {
        bool is_quoted = false;
        bool is_next = false;
        int32_t inc_dir_id = -1;
        int32_t owner_fid = -1;
        std::string cur_dir;
        std::string rel;
    };
    struct JobRes {
        int32_t existing_fid = -1;
        LoadedFile lf;
        bool used_angle_fallback = false;
        int32_t matched_inc_dir = -1;
        std::string missed_quoted;
    };

    size_t lvl_begin = 0;
    while (lvl_begin < pending.size()) {
        size_t lvl_end = pending.size();
        std::vector<Job> jobs;
        std::unordered_map<std::string, size_t> job_dedup;
        jobs.reserve((lvl_end - lvl_begin) * 4);
        for (size_t di = lvl_begin; di < lvl_end; di++) {
            int32_t fid = pending[di];
            const VfsFileEntry& fe = st.files[(size_t)fid];
            std::string cur_dir(st.paths_buf.c_str() + fe.dir_off, fe.dir_len);
            // Reuse the include requests already scanned on the read worker.
            const std::vector<MetalVfsIncReq>& rqs = st.file_incs[(size_t)fid];
            for (const auto& rq : rqs) {
                if (!rq.is_quoted && !rq.is_next) {
                    auto cit = angle_inc_cache.find(rq.rel);
                    if (cit != angle_inc_cache.end()) continue;
                }
                bool rel_abs = !rq.rel.empty() && rq.rel[0] == '/';
                std::string key;
                if (!rq.is_quoted && !rq.is_next) {
                    key.reserve(2 + rq.rel.size());
                    key.append("A\1", 2); key.append(rq.rel);
                } else if (rq.is_quoted && !rq.is_next) {
                    if (rel_abs) {
                        key.reserve(3 + rq.rel.size());
                        key.append("QA\1", 3); key.append(rq.rel);
                    } else {
                        key.reserve(3 + cur_dir.size() + rq.rel.size());
                        key.append("Q\1", 2); key.append(cur_dir); key.push_back('\1'); key.append(rq.rel);
                    }
                } else {
                    key = "N\1" + std::to_string(fid) + "\1" +
                          std::to_string(fe.include_dir_id) + "\1" + rq.rel;
                }
                auto [it, ins] = job_dedup.emplace(std::move(key), jobs.size());
                if (ins) {
                    Job j;
                    j.is_quoted = rq.is_quoted;
                    j.is_next = rq.is_next;
                    j.inc_dir_id = fe.include_dir_id;
                    j.owner_fid = fid;
                    if (rq.is_quoted && !rq.is_next && !rel_abs) j.cur_dir = cur_dir;
                    j.rel = rq.rel;
                    jobs.push_back(std::move(j));
                }
                (void)it;
            }
        }
        size_t nj = jobs.size();
        std::vector<JobRes> jres(nj);

        // Parallel disk probing; shared maps are read-only during this phase.
        vfs_pool().parallel_for(nj, [&](size_t j) {
            const Job& jb = jobs[j];
            JobRes& out = jres[j];
            bool rel_abs = !jb.rel.empty() && jb.rel[0] == '/';
            auto candidate_for = [&](const std::string& dir) -> std::string {
                if (rel_abs) return norm_path(jb.rel);
                return norm_path(dir + "/" + jb.rel);
            };
            if (jb.is_quoted && !jb.is_next) {
                std::string qnp = rel_abs ? norm_path(jb.rel)
                                          : candidate_for(jb.cur_dir);
                int32_t q_inc = match_inc_dir_for_path(qnp);
                auto pit = path_to_id.find(qnp);
                if (pit != path_to_id.end()) {
                    out.existing_fid = pit->second;
                    out.matched_inc_dir = q_inc;
                    return;
                }
                if (!missing_paths.count(qnp)) {
                    LoadedFile lf = read_disk_file(qnp, q_inc);
                    if (lf.ok) {
                        out.lf = std::move(lf);
                        out.matched_inc_dir = q_inc;
                        return;
                    }
                    out.missed_quoted = std::move(qnp);
                }
                if (rel_abs) return;
            }
            if (!jb.is_next) {
                out.used_angle_fallback = true;
                if (!rel_abs) {
                    auto ait = angle_inc_cache.find(jb.rel);
                    if (ait != angle_inc_cache.end()) {
                        out.existing_fid = ait->second;
                        return;
                    }
                }
                for (size_t k = 0; k < st.inc_dirs.size(); k++) {
                    std::string np = candidate_for(st.inc_dirs[k]);
                    auto pit = path_to_id.find(np);
                    if (pit != path_to_id.end()) {
                        out.existing_fid = pit->second;
                        out.matched_inc_dir = (int32_t)k;
                        return;
                    }
                    if (missing_paths.count(np)) continue;
                    LoadedFile lf = read_disk_file(np, (int32_t)k);
                    if (lf.ok) {
                        out.lf = std::move(lf);
                        out.matched_inc_dir = (int32_t)k;
                        return;
                    }
                }
            } else {
                int start_idx = jb.inc_dir_id + 1;
                if (start_idx < 0) start_idx = 0;
                for (int k = start_idx; k < (int)st.inc_dirs.size(); k++) {
                    std::string np = candidate_for(st.inc_dirs[(size_t)k]);
                    auto pit = path_to_id.find(np);
                    if (pit != path_to_id.end()) {
                        if (pit->second == jb.owner_fid) continue;
                        out.existing_fid = pit->second;
                        out.matched_inc_dir = k;
                        return;
                    }
                    if (missing_paths.count(np)) continue;
                    LoadedFile lf = read_disk_file(np, k);
                    if (lf.ok) {
                        out.lf = std::move(lf);
                        out.matched_inc_dir = k;
                        return;
                    }
                }
            }
        }, 4);

        // Deterministic single-threaded commit phase.
        for (size_t j = 0; j < nj; j++) {
            JobRes& res = jres[j];
            if (!res.missed_quoted.empty()) missing_paths.insert(res.missed_quoted);
            int32_t fid = res.existing_fid;
            if (fid < 0 && res.lf.ok) {
                if (res.matched_inc_dir >= 0) res.lf.include_dir_id = res.matched_inc_dir;
                fid = commit_loaded(res.lf);
            }
            if (fid >= 0 && res.matched_inc_dir >= 0) {
                int32_t& cur = st.files[(size_t)fid].include_dir_id;
                if (cur < 0 || res.matched_inc_dir < cur) cur = res.matched_inc_dir;
            }
            if (res.used_angle_fallback && !(jobs[j].rel.size() && jobs[j].rel[0] == '/'))
                angle_inc_cache.emplace(jobs[j].rel, fid);
        }
        lvl_begin = lvl_end;
    }

    if (st.overflow) {
        out_vfs.release();
        return root_ids;
    }
    finalize_vfs_to_slab(st.inc_dirs, st.predefs, st.paths_buf, st.files, st.file_data,
                         st.force_fids, st.cur_data_off, out_vfs);
    return root_ids;
}

// ============================================================
// In-memory VFS builder for unit tests
// ============================================================
MetalVfs HostVfsBuilder::build_from_memory(
    const std::vector<MetalVfsMemFile>& files,
    const std::vector<std::string>& cli_defines,
    const std::vector<std::string>& include_dirs,
    const std::vector<std::string>& force_includes)
{
    BuildState st;
    st.predefs = format_predefs(cli_defines);

    auto root_abs = [](const std::string& p) -> std::string {
        if (p.empty()) return "/";
        if (p[0] == '/') return norm_path(p);
        return norm_path("/" + p);
    };
    for (const auto& d : include_dirs) st.inc_dirs.push_back(root_abs(d));

    std::unordered_map<std::string, int32_t> path_to_id;
    path_to_id.reserve(files.size() * 2 + 16);
    for (const auto& mf : files) {
        std::string np = root_abs(mf.path);
        if (path_to_id.count(np)) continue;
        std::string content = mf.content;
        if (content.empty() || content.back() != '\n') content.push_back('\n');
        uint32_t data_len = (uint32_t)content.size();
        content.push_back('\0');
        LoadedFile lf;
        lf.path = np;
        lf.bytes = std::move(content);
        lf.data_len = data_len;
        lf.ok = true;
        uint64_t gh = 0; std::string gn;
        detect_include_guard(lf.bytes.data(), data_len, gh, gn);
        lf.guard_hash = gh;
        lf.guard_name = std::move(gn);
        lf.include_dir_id = -1;
        // Assign include_dir_id from first matching -I dir prefix.
        for (size_t k = 0; k < st.inc_dirs.size(); k++) {
            const std::string& idir = st.inc_dirs[k];
            if (np.size() > idir.size() + 1 &&
                np.compare(0, idir.size(), idir) == 0 &&
                np[idir.size()] == '/') {
                lf.include_dir_id = (int32_t)k;
                break;
            }
        }
        int32_t id = (int32_t)st.files.size();
        if (make_file_entry(st, lf) < 0) continue;
        path_to_id.emplace(np, id);
    }

    for (const auto& fi : force_includes) {
        std::string np = root_abs(fi);
        auto it = path_to_id.find(np);
        if (it != path_to_id.end()) st.force_fids.push_back(it->second);
    }

    MetalVfs vfs;
    if (st.overflow) return vfs;
    finalize_vfs_to_slab(st.inc_dirs, st.predefs, st.paths_buf, st.files, st.file_data,
                         st.force_fids, st.cur_data_off, vfs);
    return vfs;
}
