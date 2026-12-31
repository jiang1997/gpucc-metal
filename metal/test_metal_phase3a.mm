#include "common_metal.h"
#include "gpu_arm64_macho_metal.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef METAL_SRC_DIR
#define METAL_SRC_DIR "metal"
#endif

static int g_fail = 0;

static void check_cond(bool cond, const std::string& msg) {
    if (!cond) {
        printf("  [FAIL] %s\n", msg.c_str());
        g_fail++;
    }
}

static std::string work_dir() {
    return std::string(METAL_SRC_DIR) + "/build/p3a_work";
}

static bool write_text(const std::string& path, const std::string& content) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fwrite(content.data(), 1, content.size(), f);
    fclose(f);
    return true;
}

struct CmdResult {
    int exit_code = -1;
    std::string output;
};

static CmdResult run_cmd(const std::string& cmd) {
    CmdResult r;
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return r;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), p)) > 0) r.output.append(buf, n);
    int st = pclose(p);
    if (WIFEXITED(st)) r.exit_code = WEXITSTATUS(st);
    return r;
}

static Arm64IrOp OP(uint8_t op, uint8_t r1 = 0, uint8_t r2 = 0, uint8_t r3 = 0,
                    uint32_t aux = 0, uint64_t imm = 0)
{
    return arm64_mkop(op, r1, r2, r3, aux, imm);
}

// ============================================================
// Test 1: integer ALU, branches, loops, recursion, callee-saved
//         regs, large immediates, large stack frame offsets
// ============================================================
static void run_test1_native_integer() {
    printf("\n--- Test 1: integer ALU / branches / loops / recursion / callee-saved / large frames ---\n");
    GpuArm64Builder b;
    b.begin_tu();

    uint32_t s_fib   = b.add_sym("fib", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_sum   = b.add_sym("sum_loop", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_div   = b.add_sym("div_rem", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_udiv  = b.add_sym("udiv_rem", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_bits  = b.add_sym("bitwise_shifts", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_ret   = b.add_sym("ret_imm64", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_stack = b.add_sym("stack_frame_stress", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_alu32 = b.add_sym("alu32_check", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_mem   = b.add_sym("mem_ops", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_small = b.add_sym("callee_save_small", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);

    // ---- fib(n): recursive, callee-saved x19/x20, branch, BL_SYM ----
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0x3, 0)); // save x19,x20
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X19, A64_X0));
        ops.push_back(OP(A64_IR_CMP_IMM64, 0, A64_X19, 0, 0, 2));
        ops.push_back(OP(A64_IR_B_COND, A64_CC_LT, 0, 0, 0));
        ops.push_back(OP(A64_IR_SUB_IMM64, A64_X0, A64_X19, 0, 0, 1));
        ops.push_back(OP(A64_IR_BL_SYM, 0, 0, 0, s_fib));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X20, A64_X0));
        ops.push_back(OP(A64_IR_SUB_IMM64, A64_X0, A64_X19, 0, 0, 2));
        ops.push_back(OP(A64_IR_BL_SYM, 0, 0, 0, s_fib));
        ops.push_back(OP(A64_IR_ADD64, A64_X0, A64_X20, A64_X0));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        ops.push_back(OP(A64_IR_LABEL, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X0, A64_X19));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_fib, 1, ops);
    }

    // ---- sum_loop(n) ----
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_MOV_IMM64, A64_X1, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_MOV_IMM64, A64_X2, 0, 0, 0, 1));
        ops.push_back(OP(A64_IR_CMP64, 0, A64_X2, A64_X0));
        ops.push_back(OP(A64_IR_B_COND, A64_CC_GT, 0, 0, 1));
        ops.push_back(OP(A64_IR_LABEL, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_ADD64, A64_X1, A64_X1, A64_X2));
        ops.push_back(OP(A64_IR_ADD_IMM64, A64_X2, A64_X2, 0, 0, 1));
        ops.push_back(OP(A64_IR_CMP64, 0, A64_X2, A64_X0));
        ops.push_back(OP(A64_IR_B_COND, A64_CC_LE, 0, 0, 0));
        ops.push_back(OP(A64_IR_LABEL, 0, 0, 0, 1));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X0, A64_X1));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_sum, 2, ops);
    }

    // ---- div_rem(a, b, int64_t *out_r) ----
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_SDIV64, A64_X3, A64_X0, A64_X1));
        ops.push_back(OP(A64_IR_SREM64, A64_X4, A64_X0, A64_X1));
        ops.push_back(OP(A64_IR_STR64, A64_X4, A64_X2, 0, 0, 0));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X0, A64_X3));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_div, 0, ops);
    }

    // ---- udiv_rem(a, b, uint64_t *out_r) ----
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_UDIV64, A64_X3, A64_X0, A64_X1));
        ops.push_back(OP(A64_IR_UREM64, A64_X4, A64_X0, A64_X1));
        ops.push_back(OP(A64_IR_STR64, A64_X4, A64_X2, 0, 0, 0));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X0, A64_X3));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_udiv, 0, ops);
    }

    // ---- bitwise_shifts(a, b) ----
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_MOV_IMM64, A64_X5, 0, 0, 0, 13));
        ops.push_back(OP(A64_IR_AND64, A64_X2, A64_X0, A64_X1));
        ops.push_back(OP(A64_IR_ORR64, A64_X3, A64_X0, A64_X1));
        ops.push_back(OP(A64_IR_EOR64, A64_X4, A64_X2, A64_X3));
        ops.push_back(OP(A64_IR_LSL64, A64_X6, A64_X0, A64_X5));
        ops.push_back(OP(A64_IR_LSR64, A64_X7, A64_X1, A64_X5));
        ops.push_back(OP(A64_IR_ASR64, A64_X8, A64_X0, A64_X5));
        ops.push_back(OP(A64_IR_LSL_IMM64, A64_X9, A64_X0, 0, 0, 7));
        ops.push_back(OP(A64_IR_LSR_IMM64, A64_X10, A64_X1, 0, 0, 9));
        ops.push_back(OP(A64_IR_ASR_IMM64, A64_X11, A64_X0, 0, 0, 11));
        ops.push_back(OP(A64_IR_ADD64, A64_X2, A64_X2, A64_X3));
        ops.push_back(OP(A64_IR_ADD64, A64_X2, A64_X2, A64_X4));
        ops.push_back(OP(A64_IR_ADD64, A64_X2, A64_X2, A64_X6));
        ops.push_back(OP(A64_IR_ADD64, A64_X2, A64_X2, A64_X7));
        ops.push_back(OP(A64_IR_ADD64, A64_X2, A64_X2, A64_X8));
        ops.push_back(OP(A64_IR_ADD64, A64_X2, A64_X2, A64_X9));
        ops.push_back(OP(A64_IR_ADD64, A64_X2, A64_X2, A64_X10));
        ops.push_back(OP(A64_IR_ADD64, A64_X2, A64_X2, A64_X11));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X0, A64_X2));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_bits, 0, ops);
    }

    // ---- ret_imm64() ----
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_MOV_IMM64, A64_X0, 0, 0, 0, 0x123456789ABCDEF0ULL));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_ret, 0, ops);
    }

    // ---- stack_frame_stress(x): 5008-byte frame + huge negative offsets ----
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0x201, 5008)); // save x19, x28
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X9, A64_X0));
        ops.push_back(OP(A64_IR_STR64, A64_X9, A64_X29, 0, 0, (uint64_t)(int64_t)-4016));
        ops.push_back(OP(A64_IR_MOV_IMM64, A64_X10, 0, 0, 0, 0x1122334455667788ULL));
        ops.push_back(OP(A64_IR_STR64, A64_X10, A64_X29, 0, 0, (uint64_t)(int64_t)-24));
        ops.push_back(OP(A64_IR_LEA_FP, A64_X11, 0, 0, 0, (uint64_t)(int64_t)-2500));
        ops.push_back(OP(A64_IR_STR64, A64_X9, A64_X11, 0, 0, 0));
        ops.push_back(OP(A64_IR_LDR64, A64_X12, A64_X29, 0, 0, (uint64_t)(int64_t)-4016));
        ops.push_back(OP(A64_IR_LDR64, A64_X13, A64_X29, 0, 0, (uint64_t)(int64_t)-24));
        ops.push_back(OP(A64_IR_LDR64, A64_X14, A64_X11, 0, 0, 0));
        ops.push_back(OP(A64_IR_ADD64, A64_X12, A64_X12, A64_X13));
        ops.push_back(OP(A64_IR_ADD64, A64_X12, A64_X12, A64_X14));
        ops.push_back(OP(A64_IR_MOV_IMM64, A64_X28, 0, 0, 0, 0x100));
        ops.push_back(OP(A64_IR_ADD64, A64_X12, A64_X12, A64_X28));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X0, A64_X12));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_stack, 0, ops);
    }

    // ---- alu32_check(a, b, uint64_t *out) ----
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        auto st = [&](int k) { ops.push_back(OP(A64_IR_STR64, A64_X3, A64_X2, 0, 0, (uint64_t)(k * 8))); };
        ops.push_back(OP(A64_IR_ADD32, A64_X3, A64_X0, A64_X1)); st(0);
        ops.push_back(OP(A64_IR_SUB32, A64_X3, A64_X0, A64_X1)); st(1);
        ops.push_back(OP(A64_IR_MUL32, A64_X3, A64_X0, A64_X1)); st(2);
        ops.push_back(OP(A64_IR_SDIV32, A64_X3, A64_X0, A64_X1)); st(3);
        ops.push_back(OP(A64_IR_UDIV32, A64_X3, A64_X0, A64_X1)); st(4);
        ops.push_back(OP(A64_IR_SREM32, A64_X3, A64_X0, A64_X1)); st(5);
        ops.push_back(OP(A64_IR_AND32, A64_X3, A64_X0, A64_X1)); st(6);
        ops.push_back(OP(A64_IR_ORR32, A64_X3, A64_X0, A64_X1)); st(7);
        ops.push_back(OP(A64_IR_EOR32, A64_X3, A64_X0, A64_X1)); st(8);
        ops.push_back(OP(A64_IR_LSL32, A64_X3, A64_X0, A64_X1)); st(9);
        ops.push_back(OP(A64_IR_LSR32, A64_X3, A64_X0, A64_X1)); st(10);
        ops.push_back(OP(A64_IR_ASR32, A64_X3, A64_X0, A64_X1)); st(11);
        ops.push_back(OP(A64_IR_NEG32, A64_X3, A64_X0, 0)); st(12);
        ops.push_back(OP(A64_IR_MVN32, A64_X3, A64_X0, 0)); st(13);
        ops.push_back(OP(A64_IR_SXTB64, A64_X3, A64_X0, 0)); st(14);
        ops.push_back(OP(A64_IR_SXTH64, A64_X3, A64_X0, 0)); st(15);
        ops.push_back(OP(A64_IR_SXTW64, A64_X3, A64_X0, 0)); st(16);
        ops.push_back(OP(A64_IR_UXTB32, A64_X3, A64_X0, 0)); st(17);
        ops.push_back(OP(A64_IR_UXTH32, A64_X3, A64_X0, 0)); st(18);
        ops.push_back(OP(A64_IR_ADD_IMM32, A64_X3, A64_X0, 0, 0, 1234)); st(19);
        ops.push_back(OP(A64_IR_SUB_IMM32, A64_X3, A64_X0, 0, 0, 1234)); st(20);
        ops.push_back(OP(A64_IR_CMP32, 0, A64_X0, A64_X1));
        ops.push_back(OP(A64_IR_CSET, A64_X3, A64_CC_LT)); st(21);
        ops.push_back(OP(A64_IR_CSET, A64_X3, A64_CC_GE)); st(22);
        ops.push_back(OP(A64_IR_CSET, A64_X3, A64_CC_EQ)); st(23);
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_alu32, 0, ops);
    }

    // ---- mem_ops(uint8_t *buf) ----
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_MOV_IMM64, A64_X3, 0, 0, 0, 0xABC));
        ops.push_back(OP(A64_IR_STRH, A64_X3, A64_X0, 0, 0, 0));
        ops.push_back(OP(A64_IR_MOV_IMM64, A64_X4, 0, 0, 0, 0x7F));
        ops.push_back(OP(A64_IR_STRB, A64_X4, A64_X0, 0, 0, 2));
        ops.push_back(OP(A64_IR_MOV_IMM64, A64_X5, 0, 0, 0, 0xF0));
        ops.push_back(OP(A64_IR_STRB, A64_X5, A64_X0, 0, 0, 8));
        ops.push_back(OP(A64_IR_MOV_IMM64, A64_X6, 0, 0, 0, 0x8001));
        ops.push_back(OP(A64_IR_STRH, A64_X6, A64_X0, 0, 0, 16));
        ops.push_back(OP(A64_IR_MOV_IMM64, A64_X7, 0, 0, 0, 0x80000000ULL));
        ops.push_back(OP(A64_IR_STR32, A64_X7, A64_X0, 0, 0, 32));
        ops.push_back(OP(A64_IR_MOV_IMM64, A64_X8, 0, 0, 0, 0x123456780000002AULL));
        ops.push_back(OP(A64_IR_STR64, A64_X8, A64_X0, 0, 0, 40));
        ops.push_back(OP(A64_IR_LDRB, A64_X9, A64_X0, 0, 0, 0));
        ops.push_back(OP(A64_IR_LDRH, A64_X10, A64_X0, 0, 0, 0));
        ops.push_back(OP(A64_IR_LDRSB, A64_X11, A64_X0, 0, 0, 8));
        ops.push_back(OP(A64_IR_LDRSH, A64_X12, A64_X0, 0, 0, 16));
        ops.push_back(OP(A64_IR_LDRSW, A64_X13, A64_X0, 0, 0, 32));
        ops.push_back(OP(A64_IR_LDR32, A64_X14, A64_X0, 0, 0, 32));
        ops.push_back(OP(A64_IR_LDR64, A64_X15, A64_X0, 0, 0, 40));
        ops.push_back(OP(A64_IR_ADD64, A64_X9, A64_X9, A64_X10));
        ops.push_back(OP(A64_IR_ADD64, A64_X9, A64_X9, A64_X11));
        ops.push_back(OP(A64_IR_ADD64, A64_X9, A64_X9, A64_X12));
        ops.push_back(OP(A64_IR_ADD64, A64_X9, A64_X9, A64_X13));
        ops.push_back(OP(A64_IR_ADD64, A64_X9, A64_X9, A64_X14));
        ops.push_back(OP(A64_IR_ADD64, A64_X9, A64_X9, A64_X15));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X0, A64_X9));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_mem, 0, ops);
    }

    // ---- callee_save_small(x): STUR/LDUR path (-24 offset) ----
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0x1, 0));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X19, A64_X0));
        ops.push_back(OP(A64_IR_ADD_IMM64, A64_X0, A64_X19, 0, 0, 3));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_small, 0, ops);
    }

    b.end_tu(0);
    GpuArm64Input in = std::move(b.in);
    MetalMachoOutput out;
    run_gpu_arm64_macho_metal(in, out);
    std::string odir = work_dir();
    std::string obj = odir + "/test1.o";
    check_cond(write_macho_file(out, 0, obj), "test1: write_macho_file");

    std::string harness = odir + "/test1_harness.c";
    std::string exe = odir + "/test1_bin";
    write_text(harness, R"C(
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern uint64_t fib(uint64_t n);
extern uint64_t sum_loop(uint64_t n);
extern int64_t div_rem(int64_t a, int64_t b, int64_t *r);
extern uint64_t udiv_rem(uint64_t a, uint64_t b, uint64_t *r);
extern uint64_t bitwise_shifts(uint64_t a, uint64_t b);
extern uint64_t ret_imm64(void);
extern uint64_t stack_frame_stress(uint64_t x);
extern void alu32_check(int32_t a, int32_t b, uint64_t *out);
extern uint64_t mem_ops(uint8_t *buf);
extern uint64_t callee_save_small(uint64_t x);

static int fails = 0;
static void ck(int cond, const char *msg) {
    if (!cond) { printf("FAIL: %s\n", msg); fails++; }
}

int main(void) {
    ck(fib(10) == 55, "fib(10)==55");
    ck(fib(0) == 0, "fib(0)==0");
    ck(fib(1) == 1, "fib(1)==1");
    ck(fib(15) == 610, "fib(15)==610");
    ck(sum_loop(100) == 5050, "sum_loop(100)==5050");
    ck(sum_loop(0) == 0, "sum_loop(0)==0");
    ck(sum_loop(1000) == 500500, "sum_loop(1000)==500500");

    int64_t r = 0;
    int64_t q = div_rem(-17, 5, &r);
    ck(q == -3 && r == -2, "div_rem(-17,5) == q=-3,r=-2");
    q = div_rem(100, -7, &r);
    ck(q == -14 && r == 2, "div_rem(100,-7) == q=-14,r=2");

    uint64_t ur = 0;
    uint64_t uq = udiv_rem(0xFFFFFFFFFFFFFFF5ULL, 10, &ur);
    ck(uq == 1844674407370955160ULL && ur == 5, "udiv_rem large");
    uq = udiv_rem(1000, 7, &ur);
    ck(uq == 142 && ur == 6, "udiv_rem 1000/7");

    uint64_t a = 0xFEDCBA9876543210ULL, b = 0x0F1E2D3C4B5A6978ULL;
    uint64_t ref = (a & b) + (a | b) + ((a & b) ^ (a | b))
                 + (a << 13) + (b >> 13) + (uint64_t)((int64_t)a >> 13)
                 + (a << 7) + (b >> 9) + (uint64_t)((int64_t)a >> 11);
    ck(bitwise_shifts(a, b) == ref, "bitwise_shifts ref");
    ck(ret_imm64() == 0x123456789ABCDEF0ULL, "ret_imm64");

    uint64_t e1 = 2ULL * 77ULL + 0x1122334455667888ULL;
    uint64_t e2 = 2ULL * 0x123456789ULL + 0x1122334455667888ULL;
    ck(stack_frame_stress(77) == e1, "stack_frame_stress(77)");
    ck(stack_frame_stress(0x123456789ULL) == e2, "stack_frame_stress(large)");

    int32_t ia = -123456789, ib = 37;
    uint32_t ua = (uint32_t)ia, ub = (uint32_t)ib;
    uint64_t exp[24], got[24];
    memset(got, 0xAA, sizeof(got));
    exp[0]  = (uint32_t)(ua + ub);
    exp[1]  = (uint32_t)(ua - ub);
    exp[2]  = (uint32_t)(ua * ub);
    exp[3]  = (uint32_t)(int32_t)(ia / ib);
    exp[4]  = (uint32_t)(ua / ub);
    exp[5]  = (uint32_t)(int32_t)(ia % ib);
    exp[6]  = ua & ub;
    exp[7]  = ua | ub;
    exp[8]  = ua ^ ub;
    exp[9]  = ua << (ub & 31);
    exp[10] = ua >> (ub & 31);
    exp[11] = (uint32_t)((int32_t)ua >> (ub & 31));
    exp[12] = (uint32_t)(-ia);
    exp[13] = ~ua;
    exp[14] = (uint64_t)(int64_t)(int8_t)ua;
    exp[15] = (uint64_t)(int64_t)(int16_t)ua;
    exp[16] = (uint64_t)(int64_t)(int32_t)ua;
    exp[17] = (uint32_t)(uint8_t)ua;
    exp[18] = (uint32_t)(uint16_t)ua;
    exp[19] = (uint32_t)(ua + 1234);
    exp[20] = (uint32_t)(ua - 1234);
    exp[21] = (ia < ib) ? 1 : 0;
    exp[22] = (ia >= ib) ? 1 : 0;
    exp[23] = (ia == ib) ? 1 : 0;
    alu32_check(ia, ib, got);
    for (int i = 0; i < 24; i++) {
        if (got[i] != exp[i]) {
            printf("FAIL alu32[%d] got=%llu exp=%llu\n", i,
                   (unsigned long long)got[i], (unsigned long long)exp[i]);
            fails++;
        }
    }

    uint8_t buf[64];
    memset(buf, 0, sizeof(buf));
    uint64_t mb = mem_ops(buf);
    uint64_t mb_exp = (uint64_t)0xBC + (uint64_t)0xABC + (uint64_t)(int64_t)-16
                    + (uint64_t)(int64_t)-32767 + 0x123456780000002AULL;
    ck(mb == mb_exp, "mem_ops return checksum");
    uint8_t want[64];
    memset(want, 0, sizeof(want));
    want[0] = 0xBC; want[1] = 0x0A; want[2] = 0x7F; want[8] = 0xF0;
    want[16] = 0x01; want[17] = 0x80;
    want[32] = 0x00; want[33] = 0x00; want[34] = 0x00; want[35] = 0x80;
    want[40] = 0x2A; want[44] = 0x78; want[45] = 0x56; want[46] = 0x34; want[47] = 0x12;
    ck(memcmp(buf, want, sizeof(buf)) == 0, "mem_ops stored bytes");

    ck(callee_save_small(39) == 42, "callee_save_small(39)==42");

    if (fails == 0) printf("test1 native harness: ALL OK\n");
    return fails ? 1 : 0;
}
)C");

    std::string cmd = "/usr/bin/clang -O2 '" + harness + "' '" + obj + "' -o '" + exe + "' 2>&1";
    CmdResult link = run_cmd(cmd);
    check_cond(link.exit_code == 0, "test1: clang link failed: " + link.output);
    if (link.exit_code == 0) {
        CmdResult run = run_cmd("'" + exe + "' 2>&1");
        printf("  %s", run.output.c_str());
        check_cond(run.exit_code == 0 && run.output.find("test1 native harness: ALL OK") != std::string::npos,
                   "test1: native run result");
    }
}

// ============================================================
// Test 2: standalone executable with globals, __const, __bss,
//         ARM64_RELOC_UNSIGNED data pointer, Darwin variadic printf
// ============================================================
static void run_test2_standalone() {
    printf("\n--- Test 2: standalone executable + globals + data reloc + Darwin variadic printf ---\n");
    GpuArm64Builder b;
    b.begin_tu();

    uint32_t s_main   = b.add_sym("main", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_val    = b.add_sym("g_val", OBJ_SEC_DATA, OBJ_LINK_GLOBAL, true, 0);
    uint32_t s_ptr    = b.add_sym("g_ptr", OBJ_SEC_DATA, OBJ_LINK_GLOBAL, true, 8);
    uint32_t s_bss    = b.add_sym("g_bss", OBJ_SEC_BSS, OBJ_LINK_GLOBAL, true, 0);
    uint32_t s_str    = b.add_sym("L_str", OBJ_SEC_CONST, OBJ_LINK_LOCAL, false, 0);
    uint32_t s_printf = b.add_sym("printf", OBJ_SEC_UNDEF, OBJ_LINK_EXTERN, true);

    b.add_const_string("ok: val=%d bss=%d ptr=%d\n");
    b.add_data_u32(42);        // offset 0: g_val = 42 (8-byte slot)
    b.add_data_u64(0);         // offset 8: g_ptr slot (reloc + addend fills pointer)
    b.add_data_reloc(8, s_val, 0);

    std::vector<Arm64IrOp> ops;
    ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 32)); // room for 3 stack varargs
    ops.push_back(OP(A64_IR_ADDR_SYM, A64_X3, 0, 0, s_ptr, 0));
    ops.push_back(OP(A64_IR_LDR64, A64_X4, A64_X3, 0, 0, 0));       // x4 = g_ptr (&g_val)
    ops.push_back(OP(A64_IR_ADDR_SYM, A64_X6, 0, 0, s_val, 0));
    ops.push_back(OP(A64_IR_LDR32, A64_X5, A64_X6, 0, 0, 0));       // v = g_val = 42
    ops.push_back(OP(A64_IR_ADDR_SYM, A64_X7, 0, 0, s_bss, 0));
    ops.push_back(OP(A64_IR_MOV_IMM32, A64_X8, 0, 0, 0, 99));
    ops.push_back(OP(A64_IR_STR32, A64_X8, A64_X7, 0, 0, 0));       // g_bss = 99
    ops.push_back(OP(A64_IR_LDR32, A64_X9, A64_X7, 0, 0, 0));       // bv = 99
    ops.push_back(OP(A64_IR_LDR32, A64_X10, A64_X4, 0, 0, 0));      // pv = *g_ptr = 42
    ops.push_back(OP(A64_IR_ADDR_SYM, A64_X0, 0, 0, s_str, 0));     // fmt
    ops.push_back(OP(A64_IR_STR64, A64_X5, A64_SP, 0, 0, 0));
    ops.push_back(OP(A64_IR_STR64, A64_X9, A64_SP, 0, 0, 8));
    ops.push_back(OP(A64_IR_STR64, A64_X10, A64_SP, 0, 0, 16));
    ops.push_back(OP(A64_IR_BL_SYM, 0, 0, 0, s_printf));
    ops.push_back(OP(A64_IR_MOV_IMM32, A64_X0, 0, 0, 0, 0));
    ops.push_back(OP(A64_IR_EPILOGUE_RET));
    b.add_func(s_main, 0, ops);

    b.end_tu(8); // g_bss (8 bytes, zero-initialized)
    GpuArm64Input in = std::move(b.in);

    MetalMachoOutput out;
    run_gpu_arm64_macho_metal(in, out);
    std::string odir = work_dir();
    std::string obj = odir + "/standalone.o";
    std::string exe = odir + "/standalone";
    check_cond(write_macho_file(out, 0, obj), "test2: write_macho_file");

    CmdResult link = run_cmd("/usr/bin/clang '" + obj + "' -o '" + exe + "' 2>&1");
    check_cond(link.exit_code == 0, "test2: clang link failed: " + link.output);
    if (link.exit_code == 0) {
        CmdResult run = run_cmd("'" + exe + "' 2>&1");
        printf("  standalone stdout: %s", run.output.c_str());
        check_cond(run.exit_code == 0, "test2: standalone exit code 0");
        check_cond(run.output == "ok: val=42 bss=99 ptr=42\n", "test2: exact stdout");
    }
}

// ============================================================
// Test 3: IEEE-754 float + double + conversions + FP compares
// ============================================================
static void run_test3_fp() {
    printf("\n--- Test 3: IEEE-754 float/double ops, conversions, FP comparisons ---\n");
    GpuArm64Builder b;
    b.begin_tu();

    uint32_t s_fma   = b.add_sym("fma_poly", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_f32   = b.add_sym("f32_ops", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_d2i   = b.add_sym("dbl_to_i64", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_i2d   = b.add_sym("i64_to_dbl", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_cmpd  = b.add_sym("fcmp_lt", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_s2d   = b.add_sym("f32_to_f64", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_d2s   = b.add_sym("f64_to_f32", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_d2u   = b.add_sym("dbl_to_u64", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_i2f   = b.add_sym("i32_to_f32", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_u2f   = b.add_sym("u32_to_f32", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_u2d   = b.add_sym("u64_to_dbl", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_cmpf  = b.add_sym("f32_lt", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_f2b   = b.add_sym("f32_bits", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_b2f   = b.add_sym("bits_to_f32", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_dbits = b.add_sym("f64_bits", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_b2d   = b.add_sym("bits_to_f64", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_dmem  = b.add_sym("double_mem", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_fmem  = b.add_sym("float_mem", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_fstk  = b.add_sym("fp_stack_rw", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_fneg  = b.add_sym("fneg64", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);

    auto add_simple = [&](uint32_t sym, uint32_t nops, const std::vector<Arm64IrOp>& body, uint32_t nlabels = 0) {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.insert(ops.end(), body.begin(), body.end());
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        (void)nops;
        b.add_func(sym, nlabels, ops);
    };

    // fma_poly(a,b,c) = a*b + c
    add_simple(s_fma, 2, {
        OP(A64_IR_FMUL64, A64_V3, A64_V0, A64_V1),
        OP(A64_IR_FADD64, A64_V0, A64_V3, A64_V2),
    });
    // f32_ops(x,y) = -(((x+y)*(x-y)) - (x/y))
    add_simple(s_f32, 6, {
        OP(A64_IR_FADD32, A64_V2, A64_V0, A64_V1),
        OP(A64_IR_FSUB32, A64_V3, A64_V0, A64_V1),
        OP(A64_IR_FMUL32, A64_V4, A64_V2, A64_V3),
        OP(A64_IR_FDIV32, A64_V5, A64_V0, A64_V1),
        OP(A64_IR_FSUB32, A64_V4, A64_V4, A64_V5),
        OP(A64_IR_FNEG32, A64_V4, A64_V4),
        OP(A64_IR_FMOV_RR32, A64_V0, A64_V4),
    });
    add_simple(s_d2i, 1, { OP(A64_IR_FCVTZS64, A64_X0, A64_V0) });
    add_simple(s_i2d, 1, { OP(A64_IR_SCVTF64, A64_V0, A64_X0) });
    add_simple(s_cmpd, 2, {
        OP(A64_IR_FCMP64, 0, A64_V0, A64_V1),
        OP(A64_IR_CSET, A64_X0, A64_CC_MI), // ordered less-than (false for NaN)
    });
    add_simple(s_s2d, 1, { OP(A64_IR_FCVT_S2D, A64_V0, A64_V0) });
    add_simple(s_d2s, 1, { OP(A64_IR_FCVT_D2S, A64_V0, A64_V0) });
    add_simple(s_d2u, 1, { OP(A64_IR_FCVTZU64, A64_X0, A64_V0) });
    add_simple(s_i2f, 1, { OP(A64_IR_SCVTF32, A64_V0, A64_X0) });
    add_simple(s_u2f, 1, { OP(A64_IR_UCVTF32, A64_V0, A64_X0) });
    add_simple(s_u2d, 1, { OP(A64_IR_UCVTF64, A64_V0, A64_X0) });
    add_simple(s_cmpf, 2, {
        OP(A64_IR_FCMP32, 0, A64_V0, A64_V1),
        OP(A64_IR_CSET, A64_X0, A64_CC_MI), // ordered less-than (false for NaN)
    });
    add_simple(s_f2b, 1, { OP(A64_IR_FMOV_F2G32, A64_X0, A64_V0) });
    add_simple(s_b2f, 1, { OP(A64_IR_FMOV_G2F32, A64_V0, A64_X0) });
    add_simple(s_dbits, 1, { OP(A64_IR_FMOV_F2G64, A64_X0, A64_V0) });
    add_simple(s_b2d, 1, { OP(A64_IR_FMOV_G2F64, A64_V0, A64_X0) });
    // double_mem(double x, double *p): *p = x; return *p + 2.0
    // Note: Darwin ABI assigns d0 for x and x0 for p independently.
    add_simple(s_dmem, 5, {
        OP(A64_IR_FSTR64, A64_V0, A64_X0, 0, 0, 0),
        OP(A64_IR_FLDR64, A64_V1, A64_X0, 0, 0, 0),
        OP(A64_IR_MOV_IMM64, A64_X2, 0, 0, 0, 0x4000000000000000ULL),
        OP(A64_IR_FMOV_G2F64, A64_V2, A64_X2),
        OP(A64_IR_FADD64, A64_V0, A64_V1, A64_V2),
    });
    // float_mem(float x, float *p): *p = x; return *p
    add_simple(s_fmem, 4, {
        OP(A64_IR_FSTR32, A64_V0, A64_X0, 0, 0, 0),
        OP(A64_IR_FLDR32, A64_V1, A64_X0, 0, 0, 0),
        OP(A64_IR_FMOV_RR32, A64_V0, A64_V1),
    });
    // fp_stack_rw(x): save/load double via FP-negative offset (STUR/LDUR), double frame
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 16));
        ops.push_back(OP(A64_IR_FSTR64, A64_V0, A64_FP, 0, 0, (uint64_t)(int64_t)-8));
        ops.push_back(OP(A64_IR_FLDR64, A64_V1, A64_FP, 0, 0, (uint64_t)(int64_t)-8));
        ops.push_back(OP(A64_IR_FMOV_RR64, A64_V0, A64_V1));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_fstk, 0, ops);
    }
    add_simple(s_fneg, 1, { OP(A64_IR_FNEG64, A64_V0, A64_V0) });

    b.end_tu(0);
    GpuArm64Input in = std::move(b.in);

    MetalMachoOutput out;
    run_gpu_arm64_macho_metal(in, out);
    std::string odir = work_dir();
    std::string obj = odir + "/test3_fp.o";
    check_cond(write_macho_file(out, 0, obj), "test3: write_macho_file");

    std::string harness = odir + "/test3_harness.c";
    std::string exe = odir + "/test3_bin";
    write_text(harness, R"C(
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern double fma_poly(double a, double b, double c);
extern float f32_ops(float x, float y);
extern int64_t dbl_to_i64(double x);
extern double i64_to_dbl(int64_t x);
extern int fcmp_lt(double a, double b);
extern double f32_to_f64(float x);
extern float f64_to_f32(double x);
extern uint64_t dbl_to_u64(double x);
extern float i32_to_f32(int32_t x);
extern float u32_to_f32(uint32_t x);
extern double u64_to_dbl(uint64_t x);
extern int f32_lt(float a, float b);
extern uint32_t f32_bits(float x);
extern float bits_to_f32(uint32_t b);
extern uint64_t f64_bits(double x);
extern double bits_to_f64(uint64_t b);
extern double double_mem(double x, double *p);
extern float float_mem(float x, float *p);
extern double fp_stack_rw(double x);
extern double fneg64(double x);

static int fails = 0;
static void ck(int cond, const char *msg) {
    if (!cond) { printf("FAIL: %s\n", msg); fails++; }
}

int main(void) {
    ck(fma_poly(2.5, 4.0, 1.25) == 11.25, "fma_poly 1");
    ck(fma_poly(1.5, -3.0, 0.25) == -4.25, "fma_poly 2");
    ck(f32_ops(5.0f, 2.0f) == -18.5f, "f32_ops 1");
    ck(f32_ops(-1.5f, 0.5f) == -5.0f, "f32_ops 2");
    ck(dbl_to_i64(-1234.75) == -1234, "dbl_to_i64 neg");
    ck(dbl_to_i64(1234.9) == 1234, "dbl_to_i64 pos");
    ck(i64_to_dbl(-1234567890123LL) == -1234567890123.0, "i64_to_dbl");
    ck(i64_to_dbl(1LL << 53) == 9007199254740992.0, "i64_to_dbl 2^53");
    ck(fcmp_lt(1.0, 2.0) == 1, "fcmp_lt true");
    ck(fcmp_lt(2.0, 1.0) == 0, "fcmp_lt false");
    ck(fcmp_lt(1.0, 1.0) == 0, "fcmp_lt equal");
    volatile double z = 0.0;
    double nanv = z / z;
    ck(fcmp_lt(nanv, 1.0) == 0, "fcmp_lt NaN");
    ck(f32_to_f64(1.5f) == 1.5, "f32_to_f64");
    ck(f64_to_f32(2.25) == 2.25f, "f64_to_f32");
    ck(dbl_to_u64(1000000.9) == 1000000ULL, "dbl_to_u64");
    ck(i32_to_f32(-12345) == -12345.0f, "i32_to_f32");
    ck(u32_to_f32(3000000000u) == 3000000000.0f, "u32_to_f32");
    ck(u64_to_dbl(1234567890123456ULL) == 1234567890123456.0, "u64_to_dbl");
    ck(f32_lt(1.0f, 2.0f) == 1, "f32_lt true");
    ck(f32_lt(2.0f, 1.0f) == 0, "f32_lt false");
    volatile float zf = 0.0f;
    float nanf = zf / zf;
    ck(f32_lt(nanf, 1.0f) == 0, "f32_lt NaN");
    ck(f32_bits(1.5f) == 0x3FC00000u, "f32_bits");
    ck(bits_to_f32(0x3FC00000u) == 1.5f, "bits_to_f32");
    ck(f32_bits(-3.25f) == 0xC0500000u, "f32_bits neg");
    ck(f64_bits(1.5) == 0x3FF8000000000000ULL, "f64_bits");
    ck(bits_to_f64(0x4004000000000000ULL) == 2.5, "bits_to_f64");
    ck(bits_to_f64(f64_bits(-7.125)) == -7.125, "f64 bits roundtrip");
    double p = 0.0;
    ck(double_mem(3.25, &p) == 5.25 && p == 3.25, "double_mem");
    float pf = 0.0f;
    ck(float_mem(-2.5f, &pf) == -2.5f && pf == -2.5f, "float_mem");
    ck(fp_stack_rw(7.75) == 7.75, "fp_stack_rw");
    ck(fneg64(3.5) == -3.5, "fneg64");
    if (fails == 0) printf("test3 fp harness: ALL OK\n");
    return fails ? 1 : 0;
}
)C");

    CmdResult link = run_cmd("/usr/bin/clang -O2 '" + harness + "' '" + obj + "' -o '" + exe + "' 2>&1");
    check_cond(link.exit_code == 0, "test3: clang link failed: " + link.output);
    if (link.exit_code == 0) {
        CmdResult run = run_cmd("'" + exe + "' 2>&1");
        printf("  %s", run.output.c_str());
        check_cond(run.exit_code == 0 && run.output.find("test3 fp harness: ALL OK") != std::string::npos,
                   "test3: native run result");
    }
}

// ============================================================
// Test 4: multi-TU parallel dispatch + cross-TU linking
// ============================================================
static void run_test4_multi_tu() {
    printf("\n--- Test 4: multi-TU parallel dispatch + cross-TU linking + GOT ---\n");
    GpuArm64Builder b;

    // ---- TU0: main, extern ext_compute, extern g_shared via GOT, printf ----
    b.begin_tu();
    uint32_t s_main   = b.add_sym("main", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_printf = b.add_sym("printf", OBJ_SEC_UNDEF, OBJ_LINK_EXTERN, true);
    uint32_t s_ext    = b.add_sym("ext_compute", OBJ_SEC_UNDEF, OBJ_LINK_EXTERN, true);
    uint32_t s_gsh    = b.add_sym("g_shared", OBJ_SEC_UNDEF, OBJ_LINK_EXTERN, true);
    uint32_t s_fmt    = b.add_sym("L_fmt", OBJ_SEC_CONST, OBJ_LINK_LOCAL, false, 0);
    b.add_const_string("multi: r=%d shared=%d\n");
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0x1, 16)); // save x19, varargs area
        ops.push_back(OP(A64_IR_ADDR_GOT, A64_X3, 0, 0, s_gsh, 0));
        ops.push_back(OP(A64_IR_MOV_IMM32, A64_X4, 0, 0, 0, 10));
        ops.push_back(OP(A64_IR_STR32, A64_X4, A64_X3, 0, 0, 0)); // g_shared = 10
        ops.push_back(OP(A64_IR_MOV_IMM32, A64_X0, 0, 0, 0, 32));
        ops.push_back(OP(A64_IR_BL_SYM, 0, 0, 0, s_ext));         // r = ext_compute(32)
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X5, A64_X0));
        ops.push_back(OP(A64_IR_ADDR_GOT, A64_X3, 0, 0, s_gsh, 0));
        ops.push_back(OP(A64_IR_LDR32, A64_X6, A64_X3, 0, 0, 0)); // shared
        ops.push_back(OP(A64_IR_CMP_IMM64, 0, A64_X5, 0, 0, 42));
        ops.push_back(OP(A64_IR_CSET, A64_X7, A64_CC_NE));
        ops.push_back(OP(A64_IR_CMP_IMM64, 0, A64_X6, 0, 0, 42));
        ops.push_back(OP(A64_IR_CSET, A64_X8, A64_CC_NE));
        ops.push_back(OP(A64_IR_ORR64, A64_X19, A64_X7, A64_X8));
        ops.push_back(OP(A64_IR_ADDR_SYM, A64_X0, 0, 0, s_fmt, 0));
        ops.push_back(OP(A64_IR_STR64, A64_X5, A64_SP, 0, 0, 0));
        ops.push_back(OP(A64_IR_STR64, A64_X6, A64_SP, 0, 0, 8));
        ops.push_back(OP(A64_IR_BL_SYM, 0, 0, 0, s_printf));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X0, A64_X19));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_main, 0, ops);
    }
    b.end_tu(0);

    // ---- TU1: g_shared = 7 (data), ext_compute(x) { g_shared += x; return g_shared; } ----
    b.begin_tu();
    uint32_t s_gsh_def = b.add_sym("g_shared", OBJ_SEC_DATA, OBJ_LINK_GLOBAL, true, 0);
    uint32_t s_ext_def = b.add_sym("ext_compute", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    b.add_data_u32(7);
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_ADDR_SYM, A64_X1, 0, 0, s_gsh_def, 0));
        ops.push_back(OP(A64_IR_LDR32, A64_X2, A64_X1, 0, 0, 0));
        ops.push_back(OP(A64_IR_ADD32, A64_X3, A64_X2, A64_X0));
        ops.push_back(OP(A64_IR_STR32, A64_X3, A64_X1, 0, 0, 0));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X0, A64_X3));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_ext_def, 0, ops);
    }
    b.end_tu(0);

    GpuArm64Input in = std::move(b.in);
    MetalMachoOutput out;
    double lower_ms = 0.0, macho_ms = 0.0, wall_ms = 0.0;
    run_gpu_arm64_macho_metal(in, out, &lower_ms, &macho_ms, &wall_ms);
    check_cond(out.num_tus == 2, "test4: two TUs emitted in one dispatch");
    std::string odir = work_dir();
    std::string o0 = odir + "/tu0.o";
    std::string o1 = odir + "/tu1.o";
    std::string exe = odir + "/multi";
    check_cond(write_macho_file(out, 0, o0), "test4: write tu0.o");
    check_cond(write_macho_file(out, 1, o1), "test4: write tu1.o");

    CmdResult link = run_cmd("/usr/bin/clang '" + o0 + "' '" + o1 + "' -o '" + exe + "' 2>&1");
    check_cond(link.exit_code == 0, "test4: clang link failed: " + link.output);
    if (link.exit_code == 0) {
        CmdResult run = run_cmd("'" + exe + "' 2>&1");
        printf("  multi stdout: %s", run.output.c_str());
        check_cond(run.exit_code == 0, "test4: multi exit code 0");
        check_cond(run.output == "multi: r=42 shared=42\n", "test4: exact stdout");
    }
}

// ============================================================
// Test 5: otool -hv / -tv verification of generated objects
// ============================================================
static void run_test5_otool() {
    printf("\n--- Test 5: otool -hv / -tv verification ---\n");
    std::string odir = work_dir();
    const char* objs[] = {
        "/test1.o", "/standalone.o", "/test3_fp.o", "/tu0.o", "/tu1.o"
    };
    for (const char* name : objs) {
        std::string obj = odir + name;
        CmdResult hv = run_cmd("/usr/bin/otool -hv '" + obj + "' 2>&1");
        check_cond(hv.exit_code == 0, std::string("otool -hv exit 0 for ") + name);
        check_cond(hv.output.find("MH_MAGIC_64") != std::string::npos &&
                   hv.output.find("ARM64") != std::string::npos &&
                   hv.output.find("OBJECT") != std::string::npos,
                   std::string("otool -hv fields for ") + name);
        CmdResult tv = run_cmd("/usr/bin/otool -tv '" + obj + "' 2>&1");
        check_cond(tv.exit_code == 0, std::string("otool -tv exit 0 for ") + name + ": " + tv.output);
        check_cond(tv.output.find("ret") != std::string::npos,
                   std::string("otool -tv disassembly for ") + name);
        printf("  otool verified %s\n", name);
    }
}


// ============================================================
// Test 6: SP vs XZR encodings, CSET AL, INT64_MIN safety
// ============================================================
static bool func_has_word(const MetalMachoOutput& out, uint32_t fidx, uint32_t word) {
    const uint32_t* wo = out.word_offsets.ptr<uint32_t>();
    const uint32_t* code = out.code.ptr<uint32_t>();
    for (uint32_t i = wo[fidx]; i < wo[fidx + 1u]; i++) {
        if (code[i] == word) return true;
    }
    return false;
}

static void run_native_harness(const std::string& obj, const std::string& tag,
                               const std::string& csrc, const std::string& ok_marker) {
    std::string odir = work_dir();
    std::string harness = odir + "/" + tag + "_harness.c";
    std::string exe = odir + "/" + tag + "_bin";
    check_cond(write_text(harness, csrc), tag + ": write harness");
    CmdResult link = run_cmd("/usr/bin/clang -O2 '" + harness + "' '" + obj + "' -o '" + exe + "' 2>&1");
    check_cond(link.exit_code == 0, tag + ": clang link failed: " + link.output);
    if (link.exit_code == 0) {
        CmdResult run = run_cmd("'" + exe + "' 2>&1");
        printf("  %s", run.output.c_str());
        check_cond(run.exit_code == 0 && run.output.find(ok_marker) != std::string::npos,
                   tag + ": native run result");
    }
}

static void run_test6_sp_cset_min() {
    printf("\n--- Test 6: SP vs XZR encodings, CSET AL, INT64_MIN ---\n");
    GpuArm64Builder b;
    b.begin_tu();
    uint32_t s_enc   = b.add_sym("sp_encodings", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_cset  = b.add_sym("cset_al", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_walk  = b.add_sym("sp_framewalk", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_addm  = b.add_sym("add_min", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_cmpm  = b.add_sym("cmp_min_eq", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);

    const uint64_t min64 = (uint64_t)1ULL << 63;

    // sp_encodings is inspected by decoded words only (some forms mutate SP/WSP).
    uint32_t f_enc;
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X0, A64_SP));
        ops.push_back(OP(A64_IR_ADD_IMM64, A64_SP, A64_X1, 0, 0, 4112));
        ops.push_back(OP(A64_IR_SUB_IMM32, A64_X1, A64_SP, 0, 0, 4112));
        ops.push_back(OP(A64_IR_CMP_IMM64, 0, A64_SP, 0, 0, 4112));
        ops.push_back(OP(A64_IR_LEA_FP, A64_SP, 0, 0, 0, (uint64_t)(int64_t)-4112));
        ops.push_back(OP(A64_IR_ADD_IMM64, A64_X2, A64_X3, 0, 0, min64));
        ops.push_back(OP(A64_IR_CMP_IMM64, 0, A64_X4, 0, 0, min64));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        f_enc = b.add_func(s_enc, 0, ops);
    }
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_CSET, A64_X0, A64_CC_AL));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_cset, 0, ops);
    }
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X1, A64_SP));
        ops.push_back(OP(A64_IR_ADD_IMM64, A64_SP, A64_X1, 0, 0, 4112));
        ops.push_back(OP(A64_IR_SUB_IMM64, A64_SP, A64_SP, 0, 0, 4112));
        ops.push_back(OP(A64_IR_CMP64, 0, A64_SP, A64_X1));
        ops.push_back(OP(A64_IR_CSET, A64_X0, A64_CC_EQ));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_walk, 0, ops);
    }
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_ADD_IMM64, A64_X0, A64_X0, 0, 0, min64));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_addm, 0, ops);
    }
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_CMP_IMM64, 0, A64_X0, 0, 0, min64));
        ops.push_back(OP(A64_IR_CSET, A64_X0, A64_CC_EQ));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_cmpm, 0, ops);
    }
    b.end_tu(0);

    GpuArm64Input in = std::move(b.in);
    MetalMachoOutput out;
    std::string err;
    bool ok = run_gpu_arm64_macho_metal(in, out, nullptr, nullptr, nullptr, &err);
    check_cond(ok, "test6: run_gpu_arm64_macho_metal failed: " + err);
    if (!ok) return;

    check_cond(func_has_word(out, f_enc, 0x910003E0u), "test6: MOV_RR64 x0, SP -> ADD X0,SP,#0");
    check_cond(func_has_word(out, f_enc, 0x8B30603Fu), "test6: ADD_IMM64 SP,X1,4112 extended UXTX");
    check_cond(func_has_word(out, f_enc, 0x4B3043E1u), "test6: SUB_IMM32 w1,WSP,4112 extended UXTW");
    check_cond(func_has_word(out, f_enc, 0xEB3063FFu), "test6: CMP_IMM64 SP,4112 extended SUBS");
    check_cond(func_has_word(out, f_enc, 0x8B3063BFu), "test6: LEA_FP SP,-4112 extended ADD");
    check_cond(func_has_word(out, f_enc, 0x8B100062u), "test6: ADD_IMM64 X2,X3,INT64_MIN");
    check_cond(func_has_word(out, f_enc, 0xEB10009Fu), "test6: CMP_IMM64 X4,INT64_MIN");

    std::string odir = work_dir();
    std::string obj = odir + "/test6_sp.o";
    check_cond(write_macho_file(out, 0, obj), "test6: write_macho_file");
    std::string csrc = R"C(
#include <stdint.h>
#include <stdio.h>
extern uint64_t cset_al(void);
extern uint64_t sp_framewalk(void);
extern uint64_t add_min(uint64_t x);
extern uint64_t cmp_min_eq(uint64_t x);
static int fails = 0;
static void ck(int cond, const char *msg) {
    if (!cond) { printf("FAIL: %s\n", msg); fails++; }
}
int main(void) {
    uint64_t minv = 1ULL << 63;
    ck(cset_al() == 1, "cset_al == 1");
    ck(sp_framewalk() == 1, "sp_framewalk");
    ck(add_min(0) == minv, "add_min(0)");
    ck(add_min(minv) == 0, "add_min(INT64_MIN)");
    ck(add_min(5) == minv + 5, "add_min(5)");
    ck(cmp_min_eq(minv) == 1, "cmp_min_eq(INT64_MIN)");
    ck(cmp_min_eq(0) == 0, "cmp_min_eq(0)");
    ck(cmp_min_eq(minv + 1) == 0, "cmp_min_eq(INT64_MIN+1)");
    if (fails == 0) printf("test6 sp/cset/min harness: ALL OK\n");
    return fails ? 1 : 0;
}
)C";
    run_native_harness(obj, "test6", csrc, "test6 sp/cset/min harness: ALL OK");
}

// ============================================================
// Test 7: variable shifts with X0/W0 and immediate shifts
// ============================================================
static void run_test7_shifts() {
    printf("\n--- Test 7: variable shifts with X0/W0 and *_IMM* shifts ---\n");
    GpuArm64Builder b;
    b.begin_tu();
    uint32_t s_lsl64 = b.add_sym("lsl64_x0", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_lsr64 = b.add_sym("lsr64_x0", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_asr64 = b.add_sym("asr64_x0", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_lsl32 = b.add_sym("lsl32_x0", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_lsr32 = b.add_sym("lsr32_x0", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_asr32 = b.add_sym("asr32_x0", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_imm64 = b.add_sym("imm_shifts64", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_imm32 = b.add_sym("imm_shifts32", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);

    auto add_bin_shift = [&](uint32_t sym, uint8_t opc, bool is32) {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(is32 ? A64_IR_MOV_RR32 : A64_IR_MOV_RR64, A64_X2, A64_X0));
        ops.push_back(OP(is32 ? A64_IR_MOV_RR32 : A64_IR_MOV_RR64, A64_X0, A64_X1));
        ops.push_back(OP(opc, A64_X3, A64_X2, A64_X0));
        ops.push_back(OP(is32 ? A64_IR_MOV_RR32 : A64_IR_MOV_RR64, A64_X0, A64_X3));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(sym, 0, ops);
    };
    add_bin_shift(s_lsl64, A64_IR_LSL64, false);
    add_bin_shift(s_lsr64, A64_IR_LSR64, false);
    add_bin_shift(s_asr64, A64_IR_ASR64, false);
    add_bin_shift(s_lsl32, A64_IR_LSL32, true);
    add_bin_shift(s_lsr32, A64_IR_LSR32, true);
    add_bin_shift(s_asr32, A64_IR_ASR32, true);

    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_LSL_IMM64, A64_X1, A64_X0, 0, 0, 13));
        ops.push_back(OP(A64_IR_LSR_IMM64, A64_X2, A64_X0, 0, 0, 9));
        ops.push_back(OP(A64_IR_ASR_IMM64, A64_X3, A64_X0, 0, 0, 11));
        ops.push_back(OP(A64_IR_EOR64, A64_X4, A64_X1, A64_X2));
        ops.push_back(OP(A64_IR_ADD64, A64_X4, A64_X4, A64_X3));
        ops.push_back(OP(A64_IR_MOV_RR64, A64_X0, A64_X4));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_imm64, 0, ops);
    }
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_LSL_IMM32, A64_X1, A64_X0, 0, 0, 7));
        ops.push_back(OP(A64_IR_LSR_IMM32, A64_X2, A64_X0, 0, 0, 9));
        ops.push_back(OP(A64_IR_ASR_IMM32, A64_X3, A64_X0, 0, 0, 11));
        ops.push_back(OP(A64_IR_EOR32, A64_X4, A64_X1, A64_X2));
        ops.push_back(OP(A64_IR_ADD32, A64_X4, A64_X4, A64_X3));
        ops.push_back(OP(A64_IR_MOV_RR32, A64_X0, A64_X4));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_imm32, 0, ops);
    }
    b.end_tu(0);

    GpuArm64Input in = std::move(b.in);
    MetalMachoOutput out;
    std::string err;
    bool ok = run_gpu_arm64_macho_metal(in, out, nullptr, nullptr, nullptr, &err);
    check_cond(ok, "test7: run_gpu_arm64_macho_metal failed: " + err);
    if (!ok) return;
    std::string odir = work_dir();
    std::string obj = odir + "/test7_shifts.o";
    check_cond(write_macho_file(out, 0, obj), "test7: write_macho_file");
    std::string csrc = R"C(
#include <stdint.h>
#include <stdio.h>
extern uint64_t lsl64_x0(uint64_t, uint64_t);
extern uint64_t lsr64_x0(uint64_t, uint64_t);
extern uint64_t asr64_x0(uint64_t, uint64_t);
extern uint32_t lsl32_x0(uint32_t, uint32_t);
extern uint32_t lsr32_x0(uint32_t, uint32_t);
extern uint32_t asr32_x0(uint32_t, uint32_t);
extern uint64_t imm_shifts64(uint64_t);
extern uint32_t imm_shifts32(uint32_t);
static int fails = 0;
static void ck(int cond, const char *msg) {
    if (!cond) { printf("FAIL: %s\n", msg); fails++; }
}
int main(void) {
    uint64_t a = 0xFEDCBA9876543210ULL;
    uint64_t shs[] = {0ULL, 1ULL, 13ULL, 17ULL, 63ULL, 64ULL};
    for (unsigned i = 0; i < sizeof(shs)/sizeof(shs[0]); i++) {
        uint64_t sh = shs[i];
        uint64_t m = sh & 63ULL;
        ck(lsl64_x0(a, sh) == (uint64_t)(a << m), "lsl64_x0");
        ck(lsr64_x0(a, sh) == (uint64_t)(a >> m), "lsr64_x0");
        ck(asr64_x0(a, sh) == (uint64_t)((int64_t)a >> m), "asr64_x0");
    }
    uint32_t a32 = 0xFEDCBA98u;
    uint32_t sh32s[] = {0u, 1u, 13u, 31u, 32u, 7u};
    for (unsigned i = 0; i < sizeof(sh32s)/sizeof(sh32s[0]); i++) {
        uint32_t sh = sh32s[i];
        uint32_t m = sh & 31u;
        ck(lsl32_x0(a32, sh) == (uint32_t)(a32 << m), "lsl32_x0");
        ck(lsr32_x0(a32, sh) == (uint32_t)(a32 >> m), "lsr32_x0");
        ck(asr32_x0(a32, sh) == (uint32_t)((int32_t)a32 >> m), "asr32_x0");
    }
    uint64_t e64 = ((a << 13) ^ (a >> 9)) + (uint64_t)((int64_t)a >> 11);
    ck(imm_shifts64(a) == e64, "imm_shifts64");
    uint32_t e32 = ((a32 << 7) ^ (a32 >> 9)) + (uint32_t)((int32_t)a32 >> 11);
    ck(imm_shifts32(a32) == e32, "imm_shifts32");
    if (fails == 0) printf("test7 shift harness: ALL OK\n");
    return fails ? 1 : 0;
}
)C";
    run_native_harness(obj, "test7", csrc, "test7 shift harness: ALL OK");
}

// ============================================================
// Test 8: multi-TU builder TU-local alignment + data reloc
// ============================================================
static void run_test8_builder_multi_tu() {
    printf("\n--- Test 8: multi-TU builder TU-local alignment + data reloc ---\n");
    GpuArm64Builder b;
    // TU0: entry function + 3-byte (unaligned length) __data
    b.begin_tu();
    uint32_t s_entry = b.add_sym("tu0_entry", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_read_ext = b.add_sym("read_ptr", OBJ_SEC_UNDEF, OBJ_LINK_EXTERN, true);
    uint32_t s_raw = b.add_sym("g_raw", OBJ_SEC_DATA, OBJ_LINK_GLOBAL, true, 0);
    (void)s_raw;
    uint8_t raw3[3] = {0x11, 0x22, 0x33};
    uint32_t raw_off = b.add_data_bytes(raw3, 3u, 1u);
    check_cond(raw_off == 0u, "test8: TU0 data offset is TU-local 0");
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_BL_SYM, 0, 0, 0, s_read_ext));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_entry, 0, ops);
    }
    b.end_tu(0);

    // TU1: 8-byte aligned data pointer slot + reloc to TU1 __const
    b.begin_tu();
    uint32_t s_read = b.add_sym("read_ptr", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_gptr = b.add_sym("g_ptr", OBJ_SEC_DATA, OBJ_LINK_GLOBAL, true, 0);
    uint32_t s_cval = b.add_sym("c_val", OBJ_SEC_CONST, OBJ_LINK_GLOBAL, true, 0);
    uint64_t cval = 5678ULL;
    uint32_t coff = b.add_const_bytes(&cval, 8u);
    uint32_t poff = b.add_data_u64(0ULL);
    check_cond(coff == 0u, "test8: TU1 const offset is TU-local 0");
    check_cond(poff == 0u, "test8: TU1 data pointer offset is TU-local 0");
    b.add_data_reloc(poff, s_cval, 0);
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_ADDR_SYM, A64_X1, 0, 0, s_gptr, 0));
        ops.push_back(OP(A64_IR_LDR64, A64_X2, A64_X1, 0, 0, 0));
        ops.push_back(OP(A64_IR_LDR32, A64_X0, A64_X2, 0, 0, 0));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_read, 0, ops);
    }
    b.end_tu(0);

    check_cond(b.in.tus[0].data_len == 3u, "test8: TU0 data_len == 3");
    check_cond(b.in.tus[1].data_len == 8u, "test8: TU1 data_len == 8");
    check_cond(b.in.tus[1].const_len == 8u, "test8: TU1 const_len == 8");

    GpuArm64Input in = std::move(b.in);
    MetalMachoOutput out;
    std::string err;
    bool ok = run_gpu_arm64_macho_metal(in, out, nullptr, nullptr, nullptr, &err);
    check_cond(ok, "test8: run_gpu_arm64_macho_metal failed: " + err);
    if (!ok) return;
    std::string odir = work_dir();
    std::string o0 = odir + "/test8_tu0.o";
    std::string o1 = odir + "/test8_tu1.o";
    std::string harness = odir + "/test8_harness.c";
    std::string exe = odir + "/test8_bin";
    check_cond(write_macho_file(out, 0, o0), "test8: write tu0.o");
    check_cond(write_macho_file(out, 1, o1), "test8: write tu1.o");
    write_text(harness, R"C(
#include <stdint.h>
#include <stdio.h>
extern uint64_t tu0_entry(void);
int main(void) {
    uint64_t v = tu0_entry();
    if (v != 5678ULL) { printf("FAIL got=%llu\n", (unsigned long long)v); return 1; }
    printf("test8 multi-TU builder: ALL OK\n");
    return 0;
}
)C");
    CmdResult link = run_cmd("/usr/bin/clang -O2 '" + harness + "' '" + o0 + "' '" + o1 + "' -o '" + exe + "' 2>&1");
    check_cond(link.exit_code == 0, "test8: clang link failed: " + link.output);
    if (link.exit_code == 0) {
        CmdResult run = run_cmd("'" + exe + "' 2>&1");
        printf("  %s", run.output.c_str());
        check_cond(run.exit_code == 0 && run.output.find("test8 multi-TU builder: ALL OK") != std::string::npos,
                   "test8: native run result");
    }
}

// ============================================================
// Test 9: ADDR_SYM signed addends + data reloc negative addend
// ============================================================
static void run_test9_addend() {
    printf("\n--- Test 9: ADDR_SYM addends (+/-4, +/-4096) + data reloc -4 ---\n");
    GpuArm64Builder b;
    b.begin_tu();
    uint32_t s_m4 = b.add_sym("f_m4", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_p4 = b.add_sym("f_p4", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_m4096 = b.add_sym("f_m4096", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_p4096 = b.add_sym("f_p4096", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_rel = b.add_sym("f_reloc_m4", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_mid = b.add_sym("mid", OBJ_SEC_DATA, OBJ_LINK_GLOBAL, true, 4096);
    uint32_t s_slot = b.add_sym("g_ptr", OBJ_SEC_DATA, OBJ_LINK_GLOBAL, true, 8200);

    std::vector<uint8_t> data(8200u, 0u);
    auto put32 = [&](size_t off, uint32_t v) { memcpy(&data[off], &v, 4u); };
    put32(0u, 111u);
    put32(4092u, 777u);
    put32(4100u, 666u);
    put32(8192u, 555u);
    uint32_t dbase = b.add_data_bytes(data.data(), 8200u, 8u);
    check_cond(dbase == 0u, "test9: data base offset 0");
    uint32_t slot = b.add_data_u64(0ULL);
    check_cond(slot == 8200u, "test9: data slot offset 8200");
    b.add_data_reloc(slot, s_mid, -4);

    auto add_addr_fn = [&](uint32_t sym, uint32_t target, int64_t addend) {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_ADDR_SYM, A64_X1, 0, 0, target, (uint64_t)addend));
        ops.push_back(OP(A64_IR_LDR32, A64_X0, A64_X1, 0, 0, 0));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(sym, 0, ops);
    };
    add_addr_fn(s_m4, s_mid, -4);
    add_addr_fn(s_p4, s_mid, 4);
    add_addr_fn(s_m4096, s_mid, -4096);
    add_addr_fn(s_p4096, s_mid, 4096);
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_ADDR_SYM, A64_X1, 0, 0, s_slot, 0));
        ops.push_back(OP(A64_IR_LDR64, A64_X2, A64_X1, 0, 0, 0));
        ops.push_back(OP(A64_IR_LDR32, A64_X0, A64_X2, 0, 0, 0));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_rel, 0, ops);
    }
    b.end_tu(0);

    GpuArm64Input in = std::move(b.in);
    MetalMachoOutput out;
    std::string err;
    bool ok = run_gpu_arm64_macho_metal(in, out, nullptr, nullptr, nullptr, &err);
    check_cond(ok, "test9: run_gpu_arm64_macho_metal failed: " + err);
    if (!ok) return;
    std::string odir = work_dir();
    std::string obj = odir + "/test9_addend.o";
    check_cond(write_macho_file(out, 0, obj), "test9: write_macho_file");
    std::string csrc = R"C(
#include <stdint.h>
#include <stdio.h>
extern uint32_t f_m4(void);
extern uint32_t f_p4(void);
extern uint32_t f_m4096(void);
extern uint32_t f_p4096(void);
extern uint32_t f_reloc_m4(void);
static int fails = 0;
static void ck(int cond, const char *msg) {
    if (!cond) { printf("FAIL: %s\n", msg); fails++; }
}
int main(void) {
    ck(f_m4() == 777u, "f_m4 == 777");
    ck(f_p4() == 666u, "f_p4 == 666");
    ck(f_m4096() == 111u, "f_m4096 == 111");
    ck(f_p4096() == 555u, "f_p4096 == 555");
    ck(f_reloc_m4() == 777u, "f_reloc_m4 == 777");
    if (fails == 0) printf("test9 addend harness: ALL OK\n");
    return fails ? 1 : 0;
}
)C";
    run_native_harness(obj, "test9", csrc, "test9 addend harness: ALL OK");
}

// ============================================================
// Test 10: reused obj_buf pre-filled with 0xA5 -> gaps zeroed
// ============================================================
static void run_test10_gap_hygiene() {
    printf("\n--- Test 10: reused obj_buf 0xA5 prefill -> alignment gaps zero ---\n");
    GpuArm64Builder b;
    b.begin_tu();
    uint32_t s_f = b.add_sym("gap_fn", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
    uint32_t s_ext = b.add_sym("gap_ext", OBJ_SEC_UNDEF, OBJ_LINK_EXTERN, true);
    uint8_t c3[3] = {0x11, 0x22, 0x33};
    uint8_t d3[3] = {0x44, 0x55, 0x66};
    b.add_const_bytes(c3, 3u);
    b.add_data_bytes(d3, 3u, 1u);
    {
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_BL_SYM, 0, 0, 0, s_ext));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s_f, 0, ops);
    }
    b.end_tu(0);

    GpuArm64Input in = std::move(b.in);
    MetalMachoOutput out;
    std::string err;
    bool ok = run_gpu_arm64_macho_metal(in, out, nullptr, nullptr, nullptr, &err);
    check_cond(ok, "test10: first run failed: " + err);
    if (!ok) return;

    memset(out.obj_buf.raw(), 0xA5, out.obj_buf.cap);
    ok = run_gpu_arm64_macho_metal(in, out, nullptr, nullptr, nullptr, &err);
    check_cond(ok, "test10: second run failed: " + err);
    if (!ok) return;

    const uint8_t* p = out.obj_ptr(0);
    const MachoTuLayout* Lp = out.tu_layouts.ptr<MachoTuLayout>();
    MachoTuLayout L = Lp[0];
    auto align8 = [](uint32_t v) { return (v + 7u) & ~7u; };
    auto all_zero = [&](uint32_t a, uint32_t c) -> bool {
        if (c < a) return false;
        for (uint32_t i = a; i < c; i++) if (p[i] != 0u) return false;
        return true;
    };

    uint32_t te = L.text_file_off + L.text_size;
    uint32_t ta = align8(te);
    check_cond(ta > te, "test10: text alignment gap present");
    check_cond(all_zero(te, ta), "test10: text gap zeroed");
    uint32_t ce = L.const_file_off + L.const_size;
    uint32_t ca = align8(ce);
    check_cond(ca > ce, "test10: const alignment gap present");
    check_cond(all_zero(ce, ca), "test10: const gap zeroed");
    uint32_t de = L.data_file_off + L.data_size;
    uint32_t da = align8(de);
    check_cond(da > de, "test10: data alignment gap present");
    check_cond(all_zero(de, da), "test10: data gap zeroed");
    uint32_t hdr_end = 232u + 80u * L.nsects;
    uint32_t z = (L.text_nreloc > 0u) ? (L.text_reloff + L.text_nreloc * 8u) : hdr_end;
    if (L.data_nreloc > 0u) z = L.data_reloff + L.data_nreloc * 8u;
    check_cond(z <= L.symoff, "test10: reloc end <= symoff");
    check_cond(all_zero(z, L.symoff), "test10: reloc->symtab gap zeroed");
    check_cond(p[L.const_file_off] == 0x11u && p[L.const_file_off + 2u] == 0x33u,
               "test10: const bytes written");
    check_cond(p[L.data_file_off] == 0x44u && p[L.data_file_off + 2u] == 0x66u,
               "test10: data bytes written");
}

// ============================================================
// Test 11: negative validation tests
// ============================================================
static void expect_invalid(const std::string& name, const GpuArm64Input& in) {
    MetalMachoOutput out;
    std::string err;
    bool ok = run_gpu_arm64_macho_metal(in, out, nullptr, nullptr, nullptr, &err);
    check_cond(!ok && !err.empty(), name + ": expected clean validation failure");
}

static void run_test11_negative_validation() {
    printf("\n--- Test 11: negative validation tests ---\n");

    // 1. Cross-TU BL_SYM target.
    {
        GpuArm64Builder b;
        b.begin_tu();
        uint32_t s0 = b.add_sym("f0", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
        (void)b.add_sym("ext0", OBJ_SEC_UNDEF, OBJ_LINK_EXTERN, true);
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_NOP));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s0, 0, ops);
        b.end_tu(0);
        b.begin_tu();
        uint32_t s1 = b.add_sym("f1", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
        std::vector<Arm64IrOp> ops1;
        ops1.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops1.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s1, 0, ops1);
        b.end_tu(0);
        uint32_t at = b.in.funcs[0].ir_start + 1u;
        b.in.ops[at] = OP(A64_IR_BL_SYM, 0, 0, 0, s1);
        expect_invalid("cross-TU BL_SYM sym_idx", b.in);
    }

    // 2. Cross-TU data reloc symbol.
    {
        GpuArm64Builder b;
        b.begin_tu();
        uint32_t s0 = b.add_sym("d0", OBJ_SEC_DATA, OBJ_LINK_GLOBAL, true, 0);
        (void)b.add_data_u64(1ULL);
        b.end_tu(0);
        b.begin_tu();
        (void)b.add_sym("d1", OBJ_SEC_DATA, OBJ_LINK_GLOBAL, true, 0);
        uint32_t off = b.add_data_u64(0ULL);
        b.add_data_reloc(off, s0, 0);
        b.end_tu(0);
        expect_invalid("cross-TU data reloc sym_idx", b.in);
    }

    // 3. Out-of-range CBZ (> 1 MiB displacement).
    {
        GpuArm64Builder b;
        b.begin_tu();
        uint32_t s = b.add_sym("big_cbz", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
        std::vector<Arm64IrOp> ops;
        ops.reserve(270010u);
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_CBZ64, A64_X0, 0, 0, 0));
        for (uint32_t i = 0; i < 270000u; i++) ops.push_back(OP(A64_IR_NOP));
        ops.push_back(OP(A64_IR_LABEL, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s, 1, ops);
        b.end_tu(0);
        expect_invalid("out-of-range CBZ displacement", b.in);
    }

    // 4. Missing label and duplicate label.
    {
        GpuArm64Builder b;
        b.begin_tu();
        uint32_t s = b.add_sym("miss_lbl", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_B_COND, A64_CC_EQ, 0, 0, 0));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s, 1, ops);
        b.end_tu(0);
        expect_invalid("missing branch label", b.in);
    }
    {
        GpuArm64Builder b;
        b.begin_tu();
        uint32_t s = b.add_sym("dup_lbl", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_LABEL, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_LABEL, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s, 1, ops);
        b.end_tu(0);
        expect_invalid("duplicate label id", b.in);
    }

    // 5. ADDR_SYM addend out of signed 24-bit range.
    auto make_addr_bad = [&](uint64_t addend) {
        GpuArm64Builder b;
        b.begin_tu();
        uint32_t s = b.add_sym("addr_bad", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
        uint32_t g = b.add_sym("g", OBJ_SEC_DATA, OBJ_LINK_GLOBAL, true, 0);
        (void)b.add_data_u64(0ULL);
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_ADDR_SYM, A64_X0, 0, 0, g, addend));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s, 0, ops);
        b.end_tu(0);
        return b.in;
    };
    expect_invalid("ADDR_SYM addend 0x100000000", make_addr_bad(0x100000000ULL));
    expect_invalid("ADDR_SYM addend +0x800000", make_addr_bad(0x800000ULL));

    // 6. BSS symbol with bss_size == 0.
    {
        GpuArm64Builder b;
        b.begin_tu();
        (void)b.add_sym("g_bss", OBJ_SEC_BSS, OBJ_LINK_GLOBAL, true, 0);
        b.end_tu(0);
        expect_invalid("BSS symbol with bss_size == 0", b.in);
    }

    // 7. Data reloc unaligned / out-of-bounds.
    {
        GpuArm64Builder b;
        b.begin_tu();
        uint32_t d = b.add_sym("dg", OBJ_SEC_DATA, OBJ_LINK_GLOBAL, true, 0);
        (void)b.add_data_u64(1ULL);
        uint32_t off = b.add_data_u64(0ULL);
        b.add_data_reloc(off, d, 0);
        b.end_tu(0);
        b.in.data_relocs[0].data_off = 4u; // unaligned, in-bounds length 16
        expect_invalid("unaligned data reloc offset", b.in);
    }
    {
        GpuArm64Builder b;
        b.begin_tu();
        uint32_t d = b.add_sym("dg", OBJ_SEC_DATA, OBJ_LINK_GLOBAL, true, 0);
        (void)b.add_data_u64(1ULL);
        uint32_t off = b.add_data_u64(0ULL);
        b.add_data_reloc(off, d, 0);
        b.end_tu(0);
        b.in.data_relocs[0].data_off = 16u; // aligned but +8 > data_len
        expect_invalid("out-of-bounds data reloc offset", b.in);
    }

    // 8. X16 scratch operand clobbers.
    {
        GpuArm64Builder b;
        b.begin_tu();
        uint32_t s = b.add_sym("rem_x16", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_SREM64, A64_X0, A64_X16, A64_X1));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s, 0, ops);
        b.end_tu(0);
        expect_invalid("SREM64 X16 source operand", b.in);
    }
    {
        GpuArm64Builder b;
        b.begin_tu();
        uint32_t s = b.add_sym("ldr_x16", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_LDR64, A64_X0, A64_X16, 0, 0, 100000));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s, 0, ops);
        b.end_tu(0);
        expect_invalid("large-offset LDR64 X16 base operand", b.in);
    }
    {
        GpuArm64Builder b;
        b.begin_tu();
        uint32_t s = b.add_sym("ldr_x16d", OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
        std::vector<Arm64IrOp> ops;
        ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
        ops.push_back(OP(A64_IR_LDR64, A64_X16, A64_X0, 0, 0, 100000));
        ops.push_back(OP(A64_IR_EPILOGUE_RET));
        b.add_func(s, 0, ops);
        b.end_tu(0);
        expect_invalid("large-offset LDR64 X16 data operand", b.in);
    }

    // 9. bss_size = UINT32_MAX Mach-O vmsize overflow.
    {
        GpuArm64Builder b;
        b.begin_tu();
        (void)b.add_sym("g_huge_bss", OBJ_SEC_BSS, OBJ_LINK_GLOBAL, true, 0);
        b.end_tu(UINT32_MAX);
        expect_invalid("bss_size UINT32_MAX overflow", b.in);
    }
    printf("  negative validation cases complete\n");
}

// ============================================================
// Benchmark: 1,000 TUs / 10,000 ARM64 functions in one dispatch
// ============================================================
static uint64_t bench_expected_tu0_fn0(uint64_t a, uint64_t b) {
    uint64_t data = 5ULL;
    uint64_t cst = 3ULL;
    uint64_t x19 = a, x20 = b;
    uint64_t x4 = data + x19;
    uint64_t x6 = cst;
    uint64_t x7 = 0;
    for (int iter = 0; iter < 4; iter++) {
        uint64_t x9 = x4 * x6;
        x7 += x9;
        x4 -= 1;
        x6 += 3;
        x7 ^= x20;
        uint64_t x10 = x7 << 3;
        x7 += x10;
    }
    // helper(a=x7, b=x20) = a*3 + b + 7
    uint64_t helper = x7 * 3ULL + x20 + 7ULL;
    return helper + x19;
}

static void run_benchmark() {
    printf("\n============================================================\n");
    printf("Apple Metal Phase 3A ARM64 + Mach-O Benchmark (%s)\n",
           [[metal_device() name] UTF8String]);
    printf("============================================================\n");

    const uint32_t NUM_TUS = 1000;
    const uint32_t FUNCS_PER_TU = 10;
    const uint32_t NUM_FUNCS = NUM_TUS * FUNCS_PER_TU;

    GpuArm64Builder b;
    b.in.syms.reserve(NUM_TUS * 13);
    b.in.funcs.reserve(NUM_FUNCS);
    b.in.ops.reserve((size_t)NUM_FUNCS * 40);

    for (uint32_t t = 0; t < NUM_TUS; t++) {
        b.begin_tu();
        uint32_t fsym[FUNCS_PER_TU];
        char nm[64];
        for (uint32_t i = 0; i < FUNCS_PER_TU; i++) {
            snprintf(nm, sizeof(nm), "bench_fn_%u_%u", t, i);
            fsym[i] = b.add_sym(nm, OBJ_SEC_TEXT, OBJ_LINK_GLOBAL, true);
        }
        snprintf(nm, sizeof(nm), "bench_data_%u", t);
        uint32_t s_data = b.add_sym(nm, OBJ_SEC_DATA, OBJ_LINK_GLOBAL, true, 0);
        snprintf(nm, sizeof(nm), "bench_const_%u", t);
        uint32_t s_const = b.add_sym(nm, OBJ_SEC_CONST, OBJ_LINK_GLOBAL, true, 0);
        snprintf(nm, sizeof(nm), "bench_bss_%u", t);
        uint32_t s_bss = b.add_sym(nm, OBJ_SEC_BSS, OBJ_LINK_GLOBAL, true, 0);
        (void)s_bss;

        uint64_t cval = 3ULL;
        b.add_const_bytes(&cval, 8);
        uint64_t dval = 5ULL + (uint64_t)t;
        b.add_data_u64(dval);

        for (uint32_t i = 0; i < FUNCS_PER_TU; i++) {
            std::vector<Arm64IrOp> ops;
            if (i == 1) {
                // helper(a,b) = a*3 + b + 7
                ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0, 0));
                ops.push_back(OP(A64_IR_MOV_IMM64, A64_X3, 0, 0, 0, 3));
                ops.push_back(OP(A64_IR_MUL64, A64_X2, A64_X0, A64_X3));
                ops.push_back(OP(A64_IR_ADD64, A64_X2, A64_X2, A64_X1));
                ops.push_back(OP(A64_IR_ADD_IMM64, A64_X0, A64_X2, 0, 0, 7));
                ops.push_back(OP(A64_IR_EPILOGUE_RET));
            } else {
                ops.push_back(OP(A64_IR_PROLOGUE, 0, 0, 0, 0x7, 16));
                ops.push_back(OP(A64_IR_MOV_RR64, A64_X19, A64_X0));
                ops.push_back(OP(A64_IR_MOV_RR64, A64_X20, A64_X1));
                ops.push_back(OP(A64_IR_ADDR_SYM, A64_X3, 0, 0, s_data, 0));
                ops.push_back(OP(A64_IR_LDR64, A64_X4, A64_X3, 0, 0, 0));
                ops.push_back(OP(A64_IR_ADD64, A64_X4, A64_X4, A64_X19));
                ops.push_back(OP(A64_IR_STR64, A64_X4, A64_X3, 0, 0, 0));
                ops.push_back(OP(A64_IR_ADDR_SYM, A64_X5, 0, 0, s_const, 0));
                ops.push_back(OP(A64_IR_LDR64, A64_X6, A64_X5, 0, 0, 0));
                ops.push_back(OP(A64_IR_MOV_IMM64, A64_X7, 0, 0, 0, 0));
                ops.push_back(OP(A64_IR_MOV_IMM64, A64_X8, 0, 0, 0, 4));
                ops.push_back(OP(A64_IR_LABEL, 0, 0, 0, 0));
                ops.push_back(OP(A64_IR_MUL64, A64_X9, A64_X4, A64_X6));
                ops.push_back(OP(A64_IR_ADD64, A64_X7, A64_X7, A64_X9));
                ops.push_back(OP(A64_IR_SUB_IMM64, A64_X4, A64_X4, 0, 0, 1));
                ops.push_back(OP(A64_IR_ADD_IMM64, A64_X6, A64_X6, 0, 0, 3));
                ops.push_back(OP(A64_IR_EOR64, A64_X7, A64_X7, A64_X20));
                ops.push_back(OP(A64_IR_LSL_IMM64, A64_X10, A64_X7, 0, 0, 3));
                ops.push_back(OP(A64_IR_ADD64, A64_X7, A64_X7, A64_X10));
                ops.push_back(OP(A64_IR_SUB_IMM64, A64_X8, A64_X8, 0, 0, 1));
                ops.push_back(OP(A64_IR_CMP_IMM64, 0, A64_X8, 0, 0, 0));
                ops.push_back(OP(A64_IR_B_COND, A64_CC_NE, 0, 0, 0));
                ops.push_back(OP(A64_IR_ADDR_SYM, A64_X11, 0, 0, s_bss, 0));
                ops.push_back(OP(A64_IR_LDR64, A64_X12, A64_X11, 0, 0, 0));
                ops.push_back(OP(A64_IR_ADD64, A64_X12, A64_X12, A64_X7));
                ops.push_back(OP(A64_IR_STR64, A64_X12, A64_X11, 0, 0, 0));
                ops.push_back(OP(A64_IR_MOV_RR64, A64_X0, A64_X7));
                ops.push_back(OP(A64_IR_MOV_RR64, A64_X1, A64_X20));
                ops.push_back(OP(A64_IR_BL_SYM, 0, 0, 0, fsym[1]));
                ops.push_back(OP(A64_IR_ADD64, A64_X0, A64_X0, A64_X19));
                ops.push_back(OP(A64_IR_EPILOGUE_RET));
            }
            b.add_func(fsym[i], 1, ops);
        }
        b.end_tu(8);
    }

    GpuArm64Input in = std::move(b.in);
    printf("Built input: %u TUs, %u functions, %u IR ops, %zu symbols\n",
           (uint32_t)in.tus.size(), (uint32_t)in.funcs.size(),
           (uint32_t)in.ops.size(), in.syms.size());

    MetalMachoOutput out;
    // 3 warmup runs + 5 timed runs
    for (int w = 0; w < 3; w++) {
        run_gpu_arm64_macho_metal(in, out);
    }
    double sum_lower = 0.0, sum_macho = 0.0, sum_wall = 0.0;
    double best_lower = 1e30, best_macho = 1e30, best_wall = 1e30;
    for (int r = 0; r < 5; r++) {
        double lower = 0.0, macho = 0.0, wall = 0.0;
        run_gpu_arm64_macho_metal(in, out, &lower, &macho, &wall);
        sum_lower += lower;
        sum_macho += macho;
        sum_wall += wall;
        best_lower = std::min(best_lower, lower);
        best_macho = std::min(best_macho, macho);
        best_wall = std::min(best_wall, wall);
    }
    double avg_lower = sum_lower / 5.0;
    double avg_macho = sum_macho / 5.0;
    double avg_wall = sum_wall / 5.0;
    double avg_gpu = avg_lower + avg_macho;

    // Validate all emitted objects have valid Mach-O headers and sizes.
    bool objs_ok = (out.num_tus == NUM_TUS);
    uint32_t first_bad = UINT32_MAX;
    for (uint32_t t = 0; t < out.num_tus; t++) {
        uint32_t sz = out.obj_size(t);
        const uint8_t* p = out.obj_ptr(t);
        bool ok = (sz >= 552);
        if (ok) {
            uint32_t magic = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                             ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
            uint32_t cput = (uint32_t)p[4] | ((uint32_t)p[5] << 8) |
                            ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
            uint32_t ft = (uint32_t)p[12] | ((uint32_t)p[13] << 8) |
                          ((uint32_t)p[14] << 16) | ((uint32_t)p[15] << 24);
            ok = (magic == 0xFEEDFACFu && cput == 0x0100000Cu && ft == 1u);
        }
        if (!ok && first_bad == UINT32_MAX) first_bad = t;
        if (!ok) objs_ok = false;
    }
    check_cond(objs_ok, "benchmark: all 1000 Mach-O headers valid");

    double total_bytes = (double)out.total_obj_bytes;
    double secs = avg_wall / 1000.0;
    double gpu_secs = avg_gpu / 1000.0;
    double funcs_per_sec = (secs > 0.0) ? ((double)NUM_FUNCS / secs) : 0.0;
    double gpu_funcs_per_sec = (gpu_secs > 0.0) ? ((double)NUM_FUNCS / gpu_secs) : 0.0;
    double mb_per_sec = (secs > 0.0) ? ((total_bytes / 1e6) / secs) : 0.0;
    double gpu_mb_per_sec = (gpu_secs > 0.0) ? ((total_bytes / 1e6) / gpu_secs) : 0.0;

    printf("\n--- Benchmark results (avg of 5 timed runs, 3 warmups) ---\n");
    printf("  TUs emitted       : %u (in ONE parallel GPU pipeline call)\n", out.num_tus);
    printf("  functions         : %u\n", out.num_funcs);
    printf("  code words        : %u (%u bytes)\n", out.total_code_words, out.total_code_words * 4u);
    printf("  total object bytes: %u (%.3f MB)\n", out.total_obj_bytes, total_bytes / 1e6);
    printf("  Lower_GPU         : %.3f ms (avg), %.3f ms (best)\n", avg_lower, best_lower);
    printf("  MachO_GPU         : %.3f ms (avg), %.3f ms (best)\n", avg_macho, best_macho);
    printf("  Total_GPU         : %.3f ms (avg), %.3f ms (best)\n", avg_gpu, best_lower + best_macho);
    printf("  Total_Wall        : %.3f ms (avg), %.3f ms (best)\n", avg_wall, best_wall);
    printf("  funcs/sec         : %.1f (wall), %.1f (gpu)\n", funcs_per_sec, gpu_funcs_per_sec);
    printf("  MB/s              : %.1f (wall), %.1f (gpu)\n", mb_per_sec, gpu_mb_per_sec);

    // Sample native validation: link TU 0 and execute natively on this M4.
    std::string odir = work_dir();
    std::string obj = odir + "/bench_tu0.o";
    std::string harness = odir + "/bench_sample.c";
    std::string exe = odir + "/bench_sample";
    check_cond(write_macho_file(out, 0, obj), "benchmark: write sampled bench_tu0.o");
    uint64_t exp_val = bench_expected_tu0_fn0(17ULL, 29ULL);
    char hsrc[1024];
    snprintf(hsrc, sizeof(hsrc),
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "extern uint64_t bench_fn_0_0(uint64_t a, uint64_t b);\n"
        "int main(void) {\n"
        "    uint64_t got = bench_fn_0_0(17ULL, 29ULL);\n"
        "    uint64_t exp = %lluULL;\n"
        "    if (got != exp) { printf(\"FAIL got=%%llu exp=%%llu\\n\", (unsigned long long)got, (unsigned long long)exp); return 1; }\n"
        "    printf(\"bench sample: bench_fn_0_0(17,29) = %%llu OK\\n\", (unsigned long long)got);\n"
        "    return 0;\n"
        "}\n",
        (unsigned long long)exp_val);
    write_text(harness, hsrc);
    CmdResult link = run_cmd("/usr/bin/clang -O2 '" + harness + "' '" + obj + "' -o '" + exe + "' 2>&1");
    check_cond(link.exit_code == 0, "benchmark: sampled clang link failed: " + link.output);
    if (link.exit_code == 0) {
        CmdResult run = run_cmd("'" + exe + "' 2>&1");
        printf("  %s", run.output.c_str());
        check_cond(run.exit_code == 0, "benchmark: sampled native run failed");
    }
}

int main(int argc, char** argv) {
    bool bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    std::string odir = work_dir();
    mkdir(odir.c_str(), 0755);

    if (bench) {
        run_benchmark();
        printf("\n%s\n", g_fail == 0 ? "BENCHMARK VERIFIED: 0 failures" : "BENCHMARK FAILED");
        return g_fail == 0 ? 0 : 1;
    }

    printf("============================================================\n");
    printf("Apple Metal Phase 3A Tests: ARM64 + Mach-O 64-bit (.o) (%s)\n",
           [[metal_device() name] UTF8String]);
    printf("============================================================\n");
    run_test1_native_integer();
    run_test2_standalone();
    run_test3_fp();
    run_test4_multi_tu();
    run_test5_otool();
    run_test6_sp_cset_min();
    run_test7_shifts();
    run_test8_builder_multi_tu();
    run_test9_addend();
    run_test10_gap_hygiene();
    run_test11_negative_validation();

    printf("\n============================================================\n");
    if (g_fail == 0) {
        printf("ALL PHASE 3A TESTS PASSED (0 failures)\n");
    } else {
        printf("PHASE 3A TESTS FAILED: %d failures\n", g_fail);
    }
    printf("============================================================\n");
    return g_fail == 0 ? 0 : 1;
}
