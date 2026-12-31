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

The compiler accepts `-c` (emit object(s) only), `-o <out>`, `-I <dir>` /
`-Idir`, `-D <macro>[=<val>]` / `-D<macro>`, link flags (`-l*`, `-L*`, `-W*`),
and multiple input files in one GPU batch. Without `-c`, it emits temporary
objects and links them with `/usr/bin/clang -arch arm64`; `--profile` prints
per-stage timings to stderr. C99 torture output:

```
C99 TORTURE SUITE: 39 PASSED, 0 FAILED
```

## Apple M4 benchmark (measured after ABI/reloc fixes)

`make -C metal bench-p3c` compiles synthetic multi-function C TUs in one GPU
batch and compares against `/usr/bin/clang -O0 -c` compiling the same TU list
in a single process. The clang baseline is **sequential per-TU** (one clang
invocation for all files, no parallel jobs); gpucc also processes the batch as
one multi-TU job. Numbers are averages of 5 timed runs after 3 warmups, with
GPU shader compilation excluded:

| Batch | gpucc total wall | clang `-O0 -c` (sequential/TU) | Speedup |
|-------|------------------|--------------------------------|---------|
| 100 TUs (500 funcs, 33k tokens) | 20.673 ms | 903.825 ms | 43.7x |
| 500 TUs (2500 funcs, 165k tokens) | 39.740 ms | 4311.426 ms | 108.5x |

Selected stage timings (500 TUs): VFS 9.110 ms wall, frontend 11.915 ms GPU /
15.822 ms wall, decl pass 0.880 ms GPU / 3.049 ms wall, function codegen
1.567 ms GPU / 7.059 ms wall, ARM64 lowering 0.343 ms GPU, Mach-O emit
0.124 ms GPU, backend 2.025 ms wall. For 100 TUs: VFS 2.819 ms, frontend
6.376 ms GPU / 10.120 ms wall, decl 1.303 ms GPU / 2.211 ms wall, function
codegen 1.677 ms GPU / 3.303 ms wall, lowering 0.336 ms GPU, Mach-O emit
0.198 ms GPU, backend 1.751 ms wall. Sampled output objects from both batches
linked and executed natively on the M4 with `PASS`.

Reproduce with `make -C metal bench-p3c`; timings naturally vary with machine
load and macOS version.
