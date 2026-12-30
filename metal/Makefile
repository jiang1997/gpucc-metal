CC := /usr/bin/clang++
CXXFLAGS := -ObjC++ -std=c++17 -O3 -Wall -Wextra \
            -DMETAL_SRC_DIR='"$(CURDIR)"' \
            -DGPUCC_REPO_DIR='"$(abspath $(CURDIR)/..)"'
FRAMEWORKS := -framework Metal -framework Foundation

OBJS := build/metal_primitives.o \
        build/gpu_lexer_metal.o \
        build/gpu_struct_index_metal.o \
        build/test_metal_phase1.o

HEADERS := common_metal.h metal_primitives.h gpu_lexer_metal.h \
           gpu_struct_index_metal.h cpu_ref_lexer_idx.hpp
SHADERS := metal_common.metal metal_primitives.metal gpu_lexer.metal gpu_struct_index.metal

all: build/test_metal_phase1

build:
	mkdir -p build

build/%.o: %.mm $(HEADERS) $(SHADERS) | build
	$(CC) $(CXXFLAGS) -c $< -o $@

build/test_metal_phase1: $(OBJS)
	$(CC) -ObjC++ -std=c++17 -O3 -Wall -Wextra $(OBJS) $(FRAMEWORKS) -o $@

test: build/test_metal_phase1
	./build/test_metal_phase1

bench: build/test_metal_phase1
	./build/test_metal_phase1 --bench

clean:
	rm -rf build

.PHONY: all test bench clean
