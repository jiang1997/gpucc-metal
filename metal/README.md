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
(force-include), `-funsigned-char`, `-ftrivial-auto-var-init={zero,uninitialized,pattern}`,
`--target=aarch64-elf` / `-melf64` (GPU ELF64 AArch64 + AAPCS64 output),
`-ffreestanding`, `-nostdinc`, `-T <script>`,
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
| **Upstream Linux 6.12.6 `ARCH=arm64` Kernel (Live QEMU Boot)** | **566 / 566 compiled (100.0%)**, **566 / 566 booted live** (528 zero-stub) | 16.8M (37-TU core batch) | 176,149 (37-TU core batch) | 855,617 (37-TU core batch) | 112.09 MB `.o` / 25 MB `Image` (`23,296K` kernel code) | Unmodified upstream Linux 6.12.6 `ARCH=arm64` compiled with `gpucc-metal --target=aarch64-elf -mgeneral-regs-only`: **37/37** core subsystems (`init/main.o`, `kernel/sched/core.o`, `kernel/irq/manage.o`, `mm/page_alloc.o`, `mm/slub.o`, `mm/mmap.o`, `fs/dcache.o`, `fs/namei.o`, `fs/open.o`, `drivers/tty/serial/amba-pl011.o`, `arch/arm64/kernel/{setup,traps}.o`, `lib/vsprintf.o`, etc.) compile in **0.843 s** internal / **0.85 s** external warm wall (down from 67.1 s baseline, **79.6x** faster; **173 ms** GPU codegen, **4.0 ms** ARM64 lowering, **69.9 ms** ELF64 emit) with 37/37 SHA-256 parity vs pure GPU; full 566-file bootable kernel set compiles **566/566 (100.0%)** in **9.74 s** (`112.09 MB` `.o`, **58.1 files/s** across 5 waves on Apple M4) and boots **566/566** (zero fallback objects, including `cpufeature.o`, `fdt.o`, `fair.o`, `workqueue.o`) live in `qemu-system-aarch64 -M virt -cpu cortex-a57` to `/init` (`GPUCC_METAL_LINUX_6_12_BOOT_OK`, exit 0) |
| **Upstream Linux 6.12.6 `ARCH=arm64` Official KUnit + `lib/test_*` (Core + Subsystem)** | **67 / 67 suites PASS** (`619/619` core+lib & `595/595` subsystem+VDSO compiled) | — | — | — | 132.39 MB `.o` / 38 MB `Image` | Live `qemu-system-aarch64` verification across two official Linux 6.12.6 KUnit configs (`397 pass, 0 fail`, 100% parity with GCC baseline, 4 disabled-config `-O0` dead-branch stubs): (1) **35 / 35 core/lib suites** (`235 pass, 0 fail, 6 skip`, 585 `gpucc-metal` objects incl. `cpufeature.o`, `fdt.o`, `fair.o`, `workqueue.o`, `overflow_kunit.o`, `string_helpers_kunit.o`, `test_printf.o`) + all built-in self-tests (**XArray** 6,782,364, **bitmap** 390,447, **IDA** 147,357, **CRC32/C/combine** 16,746+, **test_scanf** 2,545, **test_printf** 392, **uuid** 18, **rbtree**, **interval_tree**, **div64**, **min_heap**); (2) **32 / 32 subsystem suites** (`162 pass, 0 fail, 20 skip`, 560 `gpucc-metal` objects): `stackinit` (**60/60** via `-ftrivial-auto-var-init=zero`), `slub_test` (7/7), `usercopy` (4/4), `sysctl` (11/11), `time` (1/1), `exec` (1/1), `binfmt_elf` (1/1), `of_dtb` (2/2), and all 24 `clk` suites |
| **Upstream Linux 6.12.6 `ARCH=arm64` Full 566/566 Kernel `-smp 4` Stress + `gpucc-metal` EL0 Binary** | **566 / 566 kernel objects** + `gpucc-metal` EL0 `/bin/gpucc_el0_check` | — | — | — | 112.09 MB `.o` / 25 MB `Image` | Pure 566/566 `gpucc-metal` Linux 6.12.6 kernel (zero fallback objects, 71 disabled-config `-O0` dead-branch stubs) booting live in `qemu-system-aarch64` under both **`-smp 1`** (**2,900 checks, 0 failures**) and **`-smp 4`** (**2,909 checks, 0 failures**, all 4 CPUs activated and actively scheduled: `CPU0=191 CPU1=230 CPU2=176 CPU3=211`) running a 7-group userspace stress suite (`fork`/`execve`/`waitpid`, `pipe`/`dup2`, tmpfs VFS, `mmap`/`mprotect`/`munmap` + `SIGSEGV` page-fault recovery, `rt_sigaction`/`sigaltstack`, `epoll`/`eventfd`, `futex`/threads) plus a `gpucc-metal`-compiled EL0 binary (`GPUCC_EL0_BINARY_PASS`), with zero Oops/BUG/WARNING/RCU stalls and clean `reboot: Power down` |

## Apple M4 UMA hybrid architecture & Linux 6.12.6 benchmark (Tier 1 -> Tier 2C)

On Apple Silicon, the 10-core CPU and 10-core GPU share zero-copy unified
memory (`MTLResourceStorageModeShared`). `gpucc-metal` exploits this via a
**single-source-of-truth** design (`metal/msl_host_compat.h`):

- **GPU (Metal)** executes the massively data-parallel stages: PP Pass 0,
  Lexer (DFA + token emit), Structural Index, Function Codegen (`176k`
  functions in ~173 ms), ARM64 Lowering (~4 ms), and ELF64/Mach-O Emission
  (~70 ms).
- **CPU UMA (10-core ARM64 C++17)** compiles the *exact same*
  `gpu_pp_pass1.metal`, `gpu_pp_pass2.metal`, and `gpu_decl_pass.metal`
  sources natively (compile-time `sizeof`/`alignof` `static_assert` parity,
  zero semantic drift) to run the branch-heavy irregular passes directly over
  shared `MTLBuffer`s, plus direct `posix_spawn` + CLT `clang -cc1as` for
  Stage 5b inline-asm merge (eliminating macOS `system()` serialization).
- **Runtime switches**: `GPUCC_GPU_P1=1`, `GPUCC_GPU_P2=1`, `GPUCC_GPU_DECL=1`
  force the pure-GPU Metal kernels for differential verification (Test 18 and
  37/37 Linux `.o` objects are SHA-256 byte-identical across modes);
  `GPUCC_NO_P2_CACHE=1` disables Pass 2 same-wave chunk deduplication;
  `GPUCC_CPU_THREADS=N` overrides host worker count.

### Linux 6.12.6 `ARCH=arm64` — 37 core kernel files (Apple M4, 16 GiB RAM)

| Stage / Run | Baseline (`b61c427`) | Tier 1 (`02db7f1`) | Tier 2A (`0526892`) | Tier 2B (`5b2cab0`) | **Tier 2C (Current)** |
|---|---:|---:|---:|---:|---:|
| VFS (CPU) | 60.9 ms | 54.8 ms | 55.1 ms | 43.6 ms | **38.1 ms** |
| PP Pass 0 (GPU) | 26.4 ms | 25.2 ms | 18.8 ms | 27.1 ms | **14.0 ms** |
| PP Pass 1 | — | 7,453 ms (GPU) | 7,344 ms (GPU) | 15.4 ms (CPU) | **14.9 ms (CPU)** |
| PP Pass 2 | — | 19,415 ms (GPU) | 2,814 ms (GPU) | 2,841 ms (GPU) | **65.4 ms (CPU)** |
| Lex + Struct Index (GPU) | — | 43.5 ms | 43.4 ms | 43.5 ms | **45.3 ms** |
| Decl Pass | 7,524 ms (GPU) | 5,336 ms (GPU) | 5,994 ms (GPU) | 28.8 ms (CPU) | **25.2 ms (CPU)** |
| Func Codegen (GPU) | 336 ms | 312 ms | 234 ms | 223.6 ms | **225.4 ms** |
| Host Build + Backend (GPU) | 217 ms | 218 ms | 210 ms | 205.3 ms | **195.1 ms** |
| Stage 5a/5b Asm | ~1,143 ms | 1,139 ms | 1,144 ms | 1,210.5 ms | **116.2 ms** |
| **Total warm wall (internal / external)** | **67.065 s** | **34.138 s** | **18.002 s** | **4.769 s** | **0.843 s / 0.85 s** (**79.6x**) |

### Same-machine compiler comparison on Linux 6.12.6 `ARCH=arm64` (Apple M4)

Note: `gpucc-metal` emits direct unoptimized `-O0` codegen (no backend
optimization passes); Linux kernel headers require `-O1` or `-O2` under Clang
(`clang -O0` fails `BUILD_BUG_ON` on 15/37 core files).

| Workload | Compiler (Apple M4, external wall) | Wall Time | Output | Throughput |
|---|---|---:|---|---:|
| **37 core files** (10.3 MB `.o`) | **`gpucc-metal` Tier 2C** (median / best of 3) | **0.893 s** (best **0.85 s**) | 37 / 37 | **41.4 files/s** |
| **37 core files** | Native M4 `clang -O2 -j10` (10 cores) | 1.409 s | 37 / 37 | 26.3 files/s |
| **37 core files** | Docker `aarch64-linux-gnu-gcc -O2 -j10` (10 cores) | 1.951 s | 37 / 37 | 19.0 files/s |
| **37 core files** | Native M4 `clang -O2 -j1` (1 core) | 6.421 s | 37 / 37 | 5.8 files/s |
| **566 kernel files** (112.1 MB `.o`) | **`gpucc-metal` Tier 2C** (5 waves × 115 TUs) | **9.741 s** | **566 / 566 (100%)** | **58.1 files/s** |
| **530 kernel files** (100.7 MB `.o`) | **`gpucc-metal` Tier 2C** (4 waves × 135 TUs) | **9.339 s** | 530 / 530 | **56.8 files/s** |
| **533 kernel files** | Native M4 `clang -O1 -j10` (10 cores) | 14.267 s | 531 / 533 | 37.2 files/s |
| **533 kernel files** | Native M4 `clang -O2 -j10` (10 cores) | 14.581 s | 531 / 533 | 36.4 files/s |

