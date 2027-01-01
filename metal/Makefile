CC := /usr/bin/clang++
CXXFLAGS := -ObjC++ -std=c++17 -O3 -Wall -Wextra \
            -DMETAL_SRC_DIR='"$(CURDIR)"' \
            -DGPUCC_REPO_DIR='"$(abspath $(CURDIR)/..)"'
CPU_CXXFLAGS := -std=c++17 -O3 -Wall -Wextra \
                -DMETAL_SRC_DIR='"$(CURDIR)"' \
                -DGPUCC_REPO_DIR='"$(abspath $(CURDIR)/..)"'
FRAMEWORKS := -framework Metal -framework Foundation

P1_OBJS := build/metal_primitives.o \
           build/gpu_lexer_metal.o \
           build/gpu_struct_index_metal.o \
           build/test_metal_phase1.o

P2A_OBJS := build/metal_primitives.o \
            build/host_vfs_metal.o \
            build/gpu_pp_pass0_metal.o \
            build/test_metal_phase2a.o

P2B_OBJS := build/metal_primitives.o \
            build/host_vfs_metal.o \
            build/gpu_pp_pass0_metal.o \
            build/gpu_pp_exec_metal.o \
            build/cpu_pp_pass1_metal.o \
            build/cpu_pp_pass2_metal.o \
            build/gpu_lexer_metal.o \
            build/gpu_struct_index_metal.o \
            build/gpu_frontend_metal.o \
            build/test_metal_phase2b.o

P3A_OBJS := build/metal_primitives.o \
            build/gpu_arm64_macho_metal.o \
            build/test_metal_phase3a.o

P2B_BASE_OBJS := build/metal_primitives.o \
                 build/host_vfs_metal.o \
                 build/gpu_pp_pass0_metal.o \
                 build/gpu_pp_exec_metal.o \
                 build/cpu_pp_pass1_metal.o \
                 build/cpu_pp_pass2_metal.o \
                 build/gpu_lexer_metal.o \
                 build/gpu_struct_index_metal.o \
                 build/gpu_frontend_metal.o

P3B_OBJS := $(P2B_BASE_OBJS) \
            build/gpu_arm64_macho_metal.o \
            build/gpu_decl_pass_metal.o \
            build/cpu_decl_pass_metal.o \
            build/test_metal_phase3b.o

P3C_CORE_OBJS := $(P2B_BASE_OBJS) \
                 build/gpu_arm64_macho_metal.o \
                 build/gpu_decl_pass_metal.o \
                 build/cpu_decl_pass_metal.o \
                 build/gpu_func_codegen_metal.o \
                 build/gpu_compiler_metal.o

P3C_OBJS := $(P3C_CORE_OBJS) \
            build/test_metal_phase3c.o

CLI_OBJS := $(P3C_CORE_OBJS) \
            build/gpucc_metal_cli.o

HEADERS := common_metal.h metal_primitives.h gpu_lexer_metal.h \
           gpu_struct_index_metal.h cpu_ref_lexer_idx.hpp \
           vfs_metal.h pp_types_metal.h gpu_pp_pass0_metal.h \
           cpu_ref_pp_pass0.hpp \
           pp_exec_types.h gpu_pp_exec_metal.h gpu_frontend_metal.h \
           arm64_types_metal.h gpu_arm64_macho_metal.h \
           decl_types_metal.h gpu_decl_pass_metal.h \
           codegen_types_metal.h gpu_func_codegen_metal.h \
           gpu_compiler_metal.h host_arm64_asm_metal.h host_elf64_custom_sec_metal.h \
           msl_host_compat.h cpu_pp_pass1_metal.h cpu_pp_pass2_metal.h cpu_decl_pass_metal.h
SHADERS := metal_common.metal metal_primitives.metal gpu_lexer.metal \
           gpu_struct_index.metal pp_common.metal gpu_pp_pass0.metal \
           pp_exec_common.metal gpu_pp_pass1.metal gpu_pp_pass2.metal \
           arm64_common.metal gpu_arm64_enc.metal gpu_macho.metal gpu_elf64.metal \
           decl_common.metal gpu_decl_pass.metal \
           codegen_common.metal gpu_func_codegen.metal

all: build/test_metal_phase1 build/test_metal_phase2a build/test_metal_phase2b \
     build/test_metal_phase3a build/test_metal_phase3b \
     build/gpucc-metal build/test_metal_phase3c

build:
	mkdir -p build

build/%.o: %.mm $(HEADERS) $(SHADERS) | build
	$(CC) $(CXXFLAGS) -c $< -o $@

build/%.o: %.cpp $(HEADERS) $(SHADERS) | build
	$(CC) $(CPU_CXXFLAGS) -c $< -o $@

build/test_metal_phase1: $(P1_OBJS)
	$(CC) -ObjC++ -std=c++17 -O3 -Wall -Wextra $(P1_OBJS) $(FRAMEWORKS) -o $@

build/test_metal_phase2a: $(P2A_OBJS)
	$(CC) -ObjC++ -std=c++17 -O3 -Wall -Wextra $(P2A_OBJS) $(FRAMEWORKS) -o $@

build/test_metal_phase2b: $(P2B_OBJS)
	$(CC) -ObjC++ -std=c++17 -O3 -Wall -Wextra $(P2B_OBJS) $(FRAMEWORKS) -o $@

build/test_metal_phase3a: $(P3A_OBJS)
	$(CC) -ObjC++ -std=c++17 -O3 -Wall -Wextra $(P3A_OBJS) $(FRAMEWORKS) -o $@

build/test_metal_phase3b: $(P3B_OBJS)
	$(CC) -ObjC++ -std=c++17 -O3 -Wall -Wextra $(P3B_OBJS) $(FRAMEWORKS) -o $@

build/gpucc-metal: $(CLI_OBJS)
	$(CC) -ObjC++ -std=c++17 -O3 -Wall -Wextra $(CLI_OBJS) $(FRAMEWORKS) -o $@

build/test_metal_phase3c: $(P3C_OBJS)
	$(CC) -ObjC++ -std=c++17 -O3 -Wall -Wextra $(P3C_OBJS) $(FRAMEWORKS) -o $@

test: build/test_metal_phase1 build/test_metal_phase2a build/test_metal_phase2b \
      build/test_metal_phase3a build/test_metal_phase3b \
      build/gpucc-metal build/test_metal_phase3c
	./build/test_metal_phase1
	./build/test_metal_phase2a
	./build/test_metal_phase2b
	./build/test_metal_phase3a
	./build/test_metal_phase3b
	./build/test_metal_phase3c

test-p2a: build/test_metal_phase2a
	./build/test_metal_phase2a

test-p2b: build/test_metal_phase2b
	./build/test_metal_phase2b

test-p3a: build/test_metal_phase3a
	./build/test_metal_phase3a

test-p3b: build/test_metal_phase3b
	./build/test_metal_phase3b

test-p3c: build/gpucc-metal build/test_metal_phase3c
	./build/test_metal_phase3c

bench: build/test_metal_phase1
	./build/test_metal_phase1 --bench

bench-p2a: build/test_metal_phase2a
	./build/test_metal_phase2a --bench

bench-p2b: build/test_metal_phase2b
	./build/test_metal_phase2b --bench

bench-p3a: build/test_metal_phase3a
	./build/test_metal_phase3a --bench

bench-p3b: build/test_metal_phase3b
	./build/test_metal_phase3b --bench

bench-p3c: build/gpucc-metal build/test_metal_phase3c
	./build/test_metal_phase3c --bench

clean:
	rm -rf build

.PHONY: all test test-p2a test-p2b test-p3a test-p3b test-p3c \
        bench bench-p2a bench-p2b bench-p3a bench-p3b bench-p3c clean
