// xcustom_test.c - directed, hazard and randomized tests for xqmac8 / xrequant.
//
// The C reference functions below transcribe patches/spike-xqmac-xrequant.patch
// (riscv/insns/xqmac8.h and xrequant.h). The same ELF is run on the patched Spike
// (checks the reference against Spike) and on CV-Wally (checks the RTL against the reference).
// Exit code 0 = all tests pass; otherwise the code identifies the first failing test group.
//
// Build: wally/run_wally.sh wally/tests/xcustom_test.c   (CONFIG=rv64imc_nn_x2)
#include <stdint.h>
#include "perf.h"

#ifndef NRAND
#define NRAND 4000
#endif

// ---------------------------------------------------------------- instructions
static inline uint64_t xqmac8(uint64_t acc, uint64_t a, uint64_t b)
{
    __asm__ volatile (".insn r 0x0b, 0, 0, %0, %1, %2" : "+r"(acc) : "r"(a), "r"(b));
    return acc;
}

static inline uint64_t xrequant(uint64_t acc, uint64_t mult)
{
    uint64_t rd;
    __asm__ volatile (".insn r 0x0b, 1, 0, %0, %1, %2" : "=r"(rd) : "r"(acc), "r"(mult));
    return rd;
}

// ---------------------------------------------------------------- reference model (Spike semantics)
static uint64_t ref_xqmac8(uint64_t rd, uint64_t a, uint64_t b)
{
    int64_t acc = (int64_t)(int32_t)rd;
    for (int i = 0; i < 8; i++)
        acc += (int32_t)(int8_t)(a >> (8 * i)) * (int32_t)(int8_t)(b >> (8 * i));
    return (uint64_t)(int64_t)(int32_t)(uint32_t)acc;
}

static uint64_t ref_xrequant(uint64_t rs1, uint64_t rs2)
{
    int64_t p = (int64_t)(int32_t)rs1 * (int64_t)(int32_t)rs2;
    uint64_t mag = (p < 0) ? (uint64_t)(-p) : (uint64_t)p;
    int64_t r = (int64_t)((mag + (1ULL << 30)) >> 31);
    if (p < 0) r = -r;
    if (r > 127) r = 127;
    if (r < -127) r = -127;
    return (uint64_t)(int64_t)(int8_t)r;
}

// ---------------------------------------------------------------- helpers
static uint64_t rng = 0x9E3779B97F4A7C15ULL;
static uint64_t rnd64(void)        // xorshift64*
{
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return rng * 0x2545F4914F6CDD1DULL;
}

#define splat(v) (0x0101010101010101ULL * (uint64_t)(uint8_t)(v))

static uint64_t checksum;
static int fails;
static void check(int group, uint64_t got, uint64_t exp)
{
    checksum = checksum * 31 + got;
    if (got != exp && fails == 0) fails = group;
}

static volatile uint64_t mem_a[4] = {0x80817F7E01FF0002ULL, 0x0123456789ABCDEFULL, 0xFFFFFFFFFFFFFFFFULL, 0x7F7F7F7F7F7F7F7FULL};
static volatile uint64_t mem_b[4] = {0x7F80817E02FE0103ULL, 0xFEDCBA9876543210ULL, 0x8080808080808080ULL, 0x8080808080808080ULL};
static volatile uint64_t sink[4];

int main(void)
{
    perf_t t0, t1;
    perf_enable();
    perf_read(&t0);

    // ---- group 1: xqmac8 directed values
    {
        static const uint64_t A[] = {0, splat(0x7F), splat(0x80), splat(0x80), splat(0xFF), 0x0102030405060708ULL,
                                     0x80817F7E01FF0002ULL, 0x00000000000000FFULL};
        static const uint64_t B[] = {0, splat(0x7F), splat(0x80), splat(0x7F), splat(0x01), 0x0807060504030201ULL,
                                     0x7F80817E02FE0103ULL, 0xFF00000000000000ULL};
        static const uint64_t C[] = {0, 0, 0, 0, 5, 0xFFFFFFFF80000000ULL /* INT32_MIN */,
                                     0x000000007FFFFFFFULL /* INT32_MAX: wraps */, 0xDEADBEEF12345678ULL /* upper bits ignored */};
        for (int i = 0; i < 8; i++)
            check(1, xqmac8(C[i], A[i], B[i]), ref_xqmac8(C[i], A[i], B[i]));
        // overflow: 127*127*8 added to INT32_MAX wraps to negative
        check(1, xqmac8(0x7FFFFFFF, splat(0x7F), splat(0x7F)), ref_xqmac8(0x7FFFFFFF, splat(0x7F), splat(0x7F)));
        check(1, xqmac8(0x80000000, splat(0x80), splat(0x7F)), ref_xqmac8(0x80000000, splat(0x80), splat(0x7F)));
    }

    // ---- group 2: xrequant directed values (ties, saturation, signs, ignored upper bits)
    {
        static const uint64_t X[] = {0, 1, 3, (uint64_t)-1, (uint64_t)-3, 255, (uint64_t)-255, 254, (uint64_t)-254,
                                     0x7FFFFFFF, 0xFFFFFFFF80000000ULL, 1000, (uint64_t)-1000, 0x123456789ULL, 0xFFFFFFFF00000001ULL};
        static const uint64_t M[] = {0x40000000 /* 0.5: odd x gives exact ties */, 0x7FFFFFFF, 0xFFFFFFFF80000000ULL,
                                     0x20000000, 0x00000001, 0xC0000000 /* -0.5 as int32 */};
        for (int i = 0; i < (int)(sizeof X / sizeof X[0]); i++)
            for (int j = 0; j < (int)(sizeof M / sizeof M[0]); j++)
                check(2, xrequant(X[i], M[j]), ref_xrequant(X[i], M[j]));
    }

    // ---- group 3: randomized xqmac8 (full 64-bit garbage in rd upper bits)
    for (int i = 0; i < NRAND; i++) {
        uint64_t a = rnd64(), b = rnd64(), c = rnd64();
        check(3, xqmac8(c, a, b), ref_xqmac8(c, a, b));
    }

    // ---- group 4: randomized xrequant, including realistic accumulator/multiplier ranges
    for (int i = 0; i < NRAND; i++) {
        uint64_t r = rnd64();
        uint64_t acc  = (i & 1) ? rnd64() : (uint64_t)(int64_t)((int32_t)r >> (r & 15));   // wide and small accumulators
        uint64_t mult = (i & 2) ? rnd64() : (uint64_t)(int64_t)(int32_t)(rnd64() >> 33);     // any / positive Q31
        check(4, xrequant(acc, mult), ref_xrequant(acc, mult));
    }

    // ---- group 5: back-to-back dependent xqmac8 on the same accumulator (MDU stall + forwarding)
    {
        uint64_t a0 = rnd64(), b0 = rnd64(), a1 = rnd64(), b1 = rnd64(), acc = 0x11;
        uint64_t exp = acc;
        for (int k = 0; k < 4; k++) { exp = ref_xqmac8(exp, a0, b0); exp = ref_xqmac8(exp, a1, b1); }
        __asm__ volatile (
            ".insn r 0x0b, 0, 0, %0, %1, %2\n\t.insn r 0x0b, 0, 0, %0, %3, %4\n\t"
            ".insn r 0x0b, 0, 0, %0, %1, %2\n\t.insn r 0x0b, 0, 0, %0, %3, %4\n\t"
            ".insn r 0x0b, 0, 0, %0, %1, %2\n\t.insn r 0x0b, 0, 0, %0, %3, %4\n\t"
            ".insn r 0x0b, 0, 0, %0, %1, %2\n\t.insn r 0x0b, 0, 0, %0, %3, %4\n\t"
            : "+r"(acc) : "r"(a0), "r"(b0), "r"(a1), "r"(b1));
        check(5, acc, exp);

        // accumulator produced by an ALU op one instruction earlier (forward from M), and two earlier (from W)
        uint64_t s, t;
        __asm__ volatile ("li %0, 1000\n\taddi %0, %0, 7\n\t.insn r 0x0b, 0, 0, %0, %2, %3\n\t"
                          "li %1, -5\n\tnop\n\t.insn r 0x0b, 0, 0, %1, %2, %3"
                          : "=&r"(s), "=&r"(t) : "r"(a0), "r"(b0));
        check(5, s, ref_xqmac8(1007, a0, b0));
        check(5, t, ref_xqmac8((uint64_t)-5, a0, b0));

        // xqmac8 result consumed immediately by addi, then by a store
        uint64_t u = 3, v;
        __asm__ volatile (".insn r 0x0b, 0, 0, %0, %2, %3\n\taddi %1, %0, 1\n\t" : "+r"(u), "=r"(v) : "r"(a1), "r"(b1));
        check(5, v, ref_xqmac8(3, a1, b1) + 1);
        uint64_t w = 9;
        __asm__ volatile (".insn r 0x0b, 0, 0, %0, %1, %2\n\tsd %0, 0(%3)" : "+r"(w) : "r"(a1), "r"(b0), "r"(&sink[0]) : "memory");
        check(5, sink[0], ref_xqmac8(9, a1, b0));

        // xrequant consuming an xqmac8 result immediately
        uint64_t q = 12345, mlt = 0x2A000000, r;
        __asm__ volatile (".insn r 0x0b, 0, 0, %0, %2, %3\n\t.insn r 0x0b, 1, 0, %1, %0, %4"
                          : "+r"(q), "=r"(r) : "r"(a0), "r"(b1), "r"(mlt));
        check(5, r, ref_xrequant(ref_xqmac8(12345, a0, b1), mlt));
    }

    // ---- group 6: register aliasing and x0 destination
    {
        uint64_t x = 0x0102030405060708ULL, y = 0x1112131415161718ULL;
        uint64_t e1 = ref_xqmac8(x, x, y);
        __asm__ volatile (".insn r 0x0b, 0, 0, %0, %0, %1" : "+r"(x) : "r"(y));          // rd == rs1
        check(6, x, e1);
        uint64_t z = 0x7F7F7F7F7F7F7F7FULL;
        uint64_t e2 = ref_xqmac8(z, z, z);
        __asm__ volatile (".insn r 0x0b, 0, 0, %0, %0, %0" : "+r"(z));                    // rd == rs1 == rs2
        check(6, z, e2);
        uint64_t keep = 77;
        __asm__ volatile (".insn r 0x0b, 0, 0, x0, %1, %1\n\tmv %0, x0" : "=r"(keep) : "r"(y)); // x0 stays 0
        check(6, keep, 0);
    }

    // ---- group 7: load-use into both multiplicand operands
    {
        uint64_t acc = 0, exp = 0;
        for (int k = 0; k < 4; k++) {
            uint64_t a, b;
            __asm__ volatile ("ld %1, 0(%3)\n\tld %2, 0(%4)\n\t.insn r 0x0b, 0, 0, %0, %1, %2"
                              : "+r"(acc), "=&r"(a), "=&r"(b) : "r"(&mem_a[k]), "r"(&mem_b[k]) : "memory");
            exp = ref_xqmac8(exp, mem_a[k], mem_b[k]);
        }
        check(7, acc, exp);
    }

    perf_read(&t1);
    puts_("[xcustom_test] checksum "); putu(checksum); putch('\n');
    puts_("[xcustom_test] first failing group "); putu((uint64_t)fails); putch('\n');
    perf_report("xcustom_test", &t0, &t1);
    return fails;
}
