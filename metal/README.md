# gpucc-metal — Apple Silicon Metal port of `gpucc`

`gpucc-metal` is a native Apple Silicon port of the `kklemon/gpucc` C99 compiler.
The frontend (preprocessor, lexer, parser, type/decl pass, function codegen),
ARM64 lowering, and Mach-O 64-bit object emission all run on the GPU as 100%
iterative Metal Shading Language (MSL) kernels: there is zero recursion in the
kernels, and no `double` type is used on the GPU (float/double literals are
carried as IEEE-754 bit patterns). The host side builds a VFS, dispatches the
Metal pipelines, and links the emitted objects. Output objects are standard
native ARM64 Mach-O 64-bit relocatable files (`arm64-apple-darwin` ABI) that
link with the system linker/`clang` and execute natively.

## Requirements

- Apple Silicon Mac (tested on Apple M4)
- macOS Command Line Tools (`/usr/bin/clang++`, `/usr/bin/clang`, Metal framework)
- Xcode is **not** required.

## Build, test, and bench

Run from the repository root:

```sh
make -C metal all        # build all phase test binaries + build/gpucc-metal
make -C metal test       # run Phase 1, 2A, 2B, 3A, 3B, 3C test suites
make -C metal bench-p3c  # full-compiler 100-TU / 500-TU benchmark (Phase 3C)
```

Individual suites are also available: `make -C metal test-p3c`,
`test-p3b`, `test-p3a`, `test-p2b`, `test-p2a`, and the matching `bench-*`
targets. `make -C metal clean` removes `metal/build/`.

## CLI usage

```sh
./metal/build/gpucc-metal --profile tests/c99_torture.c -o /tmp/c99_torture && /tmp/c99_torture
```

The compiler accepts `-c` (emit object(s) only), `-o <out>`, `--outdir <dir>`,
`-I <dir>` / `-Idir`, `-D <macro>[=<val>]` / `-D<macro>`, `-include <file>`
(force-include), `-funsigned-char`, `--target=aarch64-elf` / `-melf64` (GPU
ELF64 AArch64 + AAPCS64 output), `-ffreestanding`, `-nostdinc`, `-T <script>`,
link flags (`-l*`, `-L*`, `-W*`), and multiple input files in one GPU batch.
Without `-c`, it emits temporary objects and links them with `/usr/bin/clang
-arch arm64` (or `aarch64-elf-ld` for ELF64); `--profile` prints per-stage
timings to stderr. C99 torture output:

```
C99 TORTURE SUITE: 39 PASSED, 0 FAILED
```

## Apple M4 benchmark (measured after Optimizations 1 & 2)

Optimization 1 adds an `MTLBinaryArchive` disk pipeline cache (one archive per
shader/function keyed by `FNV-1a(device.name + shader_src, fn_name)`, stored
under `GPUCC_METAL_CACHE_DIR` or `$HOME/.cache/gpucc-metal`; set
`GPUCC_METAL_NO_CACHE=1` to bypass). Optimization 2 adds persistent 512-worker
work-stealing scratch pools for Phase 3B/3C, reusable unified-memory stage
buffers in a process-lifetime compiler workspace, and a zero-copy GPU
symbol-remap (`k_cg_remap_ops_metal`) feeding Phase 3C ops directly into Phase
3A lowering.

`make -C metal bench-p3c` compiles synthetic multi-function C TUs in one GPU
batch and compares against `/usr/bin/clang -O0 -c` compiling the same TU list
in a single process. The clang baseline is **sequential per-TU** (one clang
invocation for all files, no parallel jobs); gpucc also processes the batch as
one multi-TU job. Numbers are averages of 5 timed runs after 3 warmups, with
GPU shader compilation excluded:

| Batch | gpucc total wall | clang `-O0 -c` (sequential/TU) | Speedup |
|-------|------------------|--------------------------------|---------|
| 100 TUs (500 funcs, 33k tokens) | **14.1 ms** | ~902 ms | ~64x |
| 500 TUs (2500 funcs, 165k tokens) | **25.3 ms** | ~4.30 s | ~170x |

Pass 2 / VFS optimization pass (Apple M4): the register-resident raw scanner
with direct-VFS zero-stage gather cuts `PP_Pass2` to ~16.0 ms (100 TUs) /
~55.7 ms (500 TUs) on `make -C metal bench-p2b`, and parallel root TU loading,
single-`fstat` reads, pre-scanned include reuse, cached Pass 0 buffers and
reused VFS slab reduce host VFS build to ~0.75 ms / ~2.83 ms (100 / 500 TUs).

Selected stage timings (500 TUs): VFS 4.2 ms wall, frontend 7.5 ms GPU /
11.8 ms wall, decl pass 1.32 ms GPU / 1.90 ms wall, function codegen
3.75 ms GPU / 4.38 ms wall, ARM64 lowering 0.34 ms GPU, Mach-O emit 0.20 ms
GPU, backend 1.94 ms wall. For 100 TUs: VFS 1.1 ms, frontend 3.4 ms GPU /
6.9 ms wall, decl 1.30 ms GPU / 1.70 ms wall, function codegen 1.59 ms GPU /
2.01 ms wall, lowering 0.33 ms GPU, Mach-O emit 0.20 ms GPU, backend 1.84 ms
wall. Sampled output objects from both batches linked and executed natively on
the M4 with `PASS`.

CLI cold-start (`./metal/build/gpucc-metal --profile tests/c99_torture.c -o
/tmp/c99_opt && /tmp/c99_opt`) with a fresh `GPUCC_METAL_CACHE_DIR`: first run
(archive miss, 45 archives serialized) is ~336-463 ms total process wall;
second run (45 hits / 0 misses) is ~136-149 ms total process wall. Both emit
`C99 TORTURE SUITE: 39 PASSED, 0 FAILED`.

Reproduce with `make -C metal bench-p3c`; timings naturally vary with machine
load and macOS version.

## Real-world project verification (`madler/zlib`)

`gpucc-metal` compiles all 16 unmodified `madler/zlib` (1.4.0.1-motley) source
files (`adler32.c`, `compress.c`, `crc32.c`, `deflate.c`, `gzclose.c`,
`gzlib.c`, `gzread.c`, `gzwrite.c`, `infback.c`, `inffast.c`, `inflate.c`,
`inftrees.c`, `trees.c`, `uncompr.c`, `zutil.c`, and `test/example.c` —
106,654 tokens, 179 functions, 282,220 AArch64 instructions, 1.25 MB of Mach-O
objects) in a single GPU batch and passes the full official `zlib` test suite
natively on Apple M4:

```sh
git clone --depth=1 https://github.com/madler/zlib.git /tmp/zlib-test
cd /tmp/zlib-test
/path/to/gpucc/metal/build/gpucc-metal --profile -I . -DZ_HAVE_UNISTD_H=1 \
  adler32.c compress.c crc32.c deflate.c gzclose.c gzlib.c gzread.c gzwrite.c \
  infback.c inffast.c inflate.c inftrees.c trees.c uncompr.c zutil.c \
  test/example.c -o /tmp/zlib_example && /tmp/zlib_example
```

Observed output (`exit 0`): `adler32 check ok`, `crc32 check ok`,
`uncompress(): hello, hello!`, `gzread(): hello, hello!`,
`gzgets() after gzseek:  hello!`, `inflate(): hello, hello!`,
`large_inflate(): OK`, `after inflateSync(): hello, hello!`,
`inflate with dictionary: hello, hello!`.

With a warm binary archive on Apple M4, compiling and linking this 16-TU
library takes ~857 ms wall (backend lowering + Mach-O emit: ~31 ms; frontend +
codegen are single-thread-latency-bound on monolithic functions such as
`inflate()` when only 16 TUs are active, vs ~342 ms for `clang -O0`). GPU
throughput advantage emerges on large multi-TU batches (100–500+ TUs above).

## Real-world project verification (`lua/lua` v5.4.7)

`gpucc-metal` compiles all 33 unmodified **Lua 5.4.7** source files
(excluding `onelua.c` and `ltests.c` — **369,879 tokens, 1,099 functions,
304,033 IR ops, 598,905 AArch64 instructions, 2.83 MB** of Mach-O objects) in
a single GPU batch into a working native Apple Silicon `lua` interpreter:

```sh
git clone --depth=1 --branch v5.4.7 https://github.com/lua/lua.git /tmp/lua-test
cd /tmp/lua-test
/path/to/gpucc/metal/build/gpucc-metal --profile -I . -DLUA_USE_POSIX \
  $(ls *.c | grep -vE '^(onelua|ltests)\.c$') -lm -o /tmp/lua54
/tmp/lua54 -e 'print("Lua 5.4.7 on M4 GPU! fib(20) =", (function f(n) return n<=1 and n or f(n-1)+f(n-2) end)(20))'
```

Verified natively on Apple M4: recursion (`fib(20) = 6765`), closures &
metatables/operator overloading, 64-bit bitwise/integer division, `pcall`/`error`
(`setjmp`/`longjmp`), coroutines (`create`/`yield`/`resume`), bytecode
`string.dump` + `load`, weak-table garbage collection (`collectgarbage`),
`utf8`, `string.gsub`, `string.pack`/`unpack`, `math`, and `io.open` file I/O.
Warm-archive build time for all 33 files + link on M4 is ~1.89 s (backend
lowering + Mach-O emit for 1,099 functions: ~58 ms; single-thread-latency-bound
on the monolithic VM file `lvm.c`, vs ~561 ms for `clang -O0`).

## Additional real-world C projects verified on Apple M4

All projects below were compiled unmodified from upstream source with
`gpucc-metal` and executed natively on Apple M4 against their official test
suites or byte-for-byte Clang output diffs:

| Project | TUs | Tokens | Functions | AArch64 Insn | Mach-O Size | Native M4 Verification |
|---------|----:|-------:|----------:|-------------:|------------:|------------------------|
| `madler/zlib` 1.4.0.1 | 16 | 106,654 | 179 | 282,220 | 1.25 MB | Official `test/example.c` 100% PASS |
| `lua/lua` v5.4.7 | 33 | 369,879 | 1,099 | 598,905 | 2.83 MB | Full native `lua` interpreter (GC, coroutines, `pcall`, `string.dump`, `utf8`, I/O) |
| `DaveGamble/cJSON` | 3 (+20 suites) | 31,980 | 154 | 48,182 | 235 KB | `test.c` exact Clang diff + **20/20** official Unity suites (default 8 MB stack) |
| `lz4/lz4` v1.12.0 (lib + CLI) | 12 | 141,270 | 695 | 286,658 | 1.41 MB | Full native `lz4` CLI (`-1`/`-9`/`-d`/`-t`/`-b1`/`-b9`) + LZ4/HC/Frame/XXH32/64 exact Clang diff |
| `mity/md4c` 0.5.2 (lib + `md2html`) | 5 | 100,736 | 175 | 188,166 | 958 KB | **804/804** official CommonMark 0.31 + GFM + regression spec tests + exact HTML diff |
| `nothings/stb` (`stb_image` + `write`) | 1 | 68,536 | 265 | 190,239 | 833 KB | Lossless PNG/BMP/TGA roundtrip + JPEG q95 decode/encode (MAD=2.98) |
| **`sqlite/sqlite` 3.55.0** (276K-line amalgamation) | 1 | 654,741 | 2,618 | 1,640,437 | 6.8 MB | In-memory + persistent disk DB (B-tree indexes, txn/rollback/savepoint, JOINs, recursive CTE, window fns, JSON1, triggers, `PRAGMA integrity_check = ok`, verified by macOS `/usr/bin/sqlite3` & exact Clang diff; 5.57 s warm GPU wall, 828 ms codegen, 34.3 ms lowering, 142.7 ms Mach-O emit) |
| **`tests/kernel_features_test.c`** (GNU C / kernel suite) | 1 | 1,948 | 6 | 1,551 | 9.5 KB | `KERNEL FEATURES TEST: ALL PASSED` (`-funsigned-char`, `__attribute__((alias))`, `__builtin_constant_p` dead-branch elim, `_Generic`, `__auto_type`, `__builtin_choose_expr`, `__builtin_types_compatible_p`, `__builtin_ffs*`, `__builtin_*_overflow`, `__builtin_strlen`, range designators) |
| **Linux v6.12 `lib/` (11 unmodified kernel modules)** | 12 | 51,170 | 317 | 105,215 | 474 KB | `rbtree.c`, `sort.c`, `bsearch.c`, `list_sort.c`, `crc8.c`, `crc16.c`, `crc-ccitt.c`, `crypto/sha256.c`, `crypto/chacha.c`, `crypto/libchacha.c`, `siphash.c` — single GPU batch (~415 ms warm wall), NIST SHA-256/224, RFC 8439 ChaCha20, SipHash-2-4, RB-tree & stable `list_sort` 100% byte-for-byte identical to Apple Clang |
| **ARM64 ELF64 + EL1 Inline Asm + Linux 6.12 `lib/` QEMU Kernel** | 8 | 39,699 | 219 | 94,102 | 475 KB | Single GPU batch (~374 ms warm wall) emitting ELF64 (`EM_AARCH64`, `gpu_elf64.metal`) + extended inline asm (`mrs CurrentEL`/`MIDR_EL1`/`CNTFRQ_EL0`/`CNTVCT_EL0`, `ldaxr`/`stlxr` CAS, `asm goto`, `dmb`, PSCI `hvc #0`), linked with `aarch64-elf-ld` and booted live in `qemu-system-aarch64 -M virt -cpu cortex-a72` running unmodified Linux 6.12 `rbtree`/`sort`/`bsearch`/`list_sort`/`crc16`/`sha256`/`siphash` in EL1 (`0 failures`) |
| **Upstream Linux 6.12.6 `ARCH=arm64` Kernel (Live QEMU Boot)** | **533 / 566 compiled (94.2%)**, **498 / 566 booted live (88.0%)** | 16.8M (37-TU core batch) | 176,149 (37-TU core batch) | 855,617 (37-TU core batch) | 23 MB `Image` (`20,288K` kernel code) | Unmodified upstream Linux 6.12.6 `ARCH=arm64` compiled with `gpucc-metal --target=aarch64-elf -mgeneral-regs-only`: **37/37** core subsystems (`init/main.o`, `kernel/sched/core.o`, `kernel/irq/manage.o`, `mm/page_alloc.o`, `mm/slub.o`, `mm/mmap.o`, `fs/dcache.o`, `fs/namei.o`, `fs/open.o`, `drivers/tty/serial/amba-pl011.o`, `arch/arm64/kernel/{setup,traps}.o`, `lib/vsprintf.o`, etc.) compiled in **67.1 s** warm wall (**183.5 ms** GPU codegen, **3.88 ms** ARM64 lowering, **76.1 ms** ELF64 emit) and booted 37/37 together; full 566-file sweep compiled **533/566** (94.2%), linked **503/566** cleanly, and booted **498/566** (88.0% — `init/` 8/8, `security/` 2/2, `lib/` 128/131, `drivers/` 114/126, `fs/` 82/92, `kernel/` 89/106, `mm/` 42/55, `arch/` 33/46) live together in `qemu-system-aarch64 -M virt -cpu cortex-a57` to `/init` (`GPUCC_METAL_LINUX_6_12_BOOT_OK`, exit 0) |

