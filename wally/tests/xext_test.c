// xext_test.c - directed and hazard tests for the extension instructions ld.pi and lp.setup.
//
//   ld.pi    rd, (rs1), imm   .insn i 0x2b, 3, rd, rs1, imm    rd = M64[rs1]; rs1 += sext(imm)
//   lp.setup rs1, off         .insn i 0x2b, 0, x0, rs1, off    body = next instruction .. pc + off,
//                                                              executed max(rs1, 1) times
// Run on the patched Spike (checks the expectations against the ISA model) and on CV-Wally
// rv64imc_nn_x4 (checks the RTL). Exit code 0 = pass, otherwise the first failing group.
#include <stdint.h>
#include "perf.h"

static uint64_t checksum;
static int fails;
static int nchecks;
static void check(int group, uint64_t got, uint64_t exp)
{
    checksum = checksum * 31 + got;
    nchecks++;
    if (got != exp && fails == 0) {
        fails = group;
        puts_("[xext_test] FAIL group "); putu((uint64_t)group); puts_(" check "); putu((uint64_t)nchecks);
        puts_(" got "); putu(got); puts_(" exp "); putu(exp); putch('\n');
    }
}

static uint64_t buf[64] __attribute__((aligned(64)));
static int8_t va[256] __attribute__((aligned(8))), vb[256] __attribute__((aligned(8)));

static int32_t ref_dot(const int8_t *a, const int8_t *b, int n, int32_t acc)
{
    for (int i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
}

// X4 dot-product kernel (same code as src/dot_ext.h, DOT_EXT = 4) with a selectable alignment
// shift: `pad` compressed NOPs move the loop across 64-byte I$ line boundaries.
#define DOT_X4(pad)                                                                              \
static int32_t dot_x4_##pad(const int8_t *a, const int8_t *b, int n)                             \
{                                                                                                \
    uint64_t acc0 = 0, acc1 = 0, t0, t1, t2, t3;                                                 \
    long pairs = n >> 4;                                                                         \
    __asm__ volatile (                                                                           \
        ".p2align 6\n\t.rept " #pad "\n\tc.nop\n\t.endr\n\t"                                     \
        ".insn i 0x2b, 0, x0, %[cnt], 24\n\t"                                                    \
        ".insn i 0x2b, 3, %[t0], %[pa], 8\n\t"                                                   \
        ".insn i 0x2b, 3, %[t1], %[pb], 8\n\t"                                                   \
        ".insn i 0x2b, 3, %[t2], %[pa], 8\n\t"                                                   \
        ".insn i 0x2b, 3, %[t3], %[pb], 8\n\t"                                                   \
        ".insn r 0x0b, 0, 0, %[acc0], %[t0], %[t1]\n\t"                                          \
        ".insn r 0x0b, 0, 0, %[acc1], %[t2], %[t3]\n\t"                                          \
        : [acc0] "+r"(acc0), [acc1] "+r"(acc1), [pa] "+r"(a), [pb] "+r"(b),                      \
          [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "=&r"(t3)                         \
        : [cnt] "r"(pairs) : "memory");                                                          \
    return (int32_t)((uint32_t)acc0 + (uint32_t)acc1);                                           \
}
DOT_X4(0) DOT_X4(1) DOT_X4(3) DOT_X4(7) DOT_X4(13) DOT_X4(19) DOT_X4(26) DOT_X4(31)

int main(void)
{
    perf_t t0, t1;
    perf_enable();
    perf_read(&t0);

    for (int i = 0; i < 64; i++) buf[i] = 0x0101010101010101ULL * (uint64_t)(i + 1) ^ ((uint64_t)i << 40);
    for (int i = 0; i < 256; i++) { va[i] = (int8_t)(i * 37 + 11); vb[i] = (int8_t)(i * 91 - 5); }

    // ---- group 1: ld.pi value and pointer update for several immediates
    {
        static const long imms[] = {8, -8, 0, 16, 2040, -2048};
        uint64_t *p, v;
#define LDPI(IMM) p = &buf[32]; __asm__ volatile (".insn i 0x2b, 3, %0, %1, " #IMM : "=r"(v), "+r"(p) :: "memory"); \
                  check(1, v, buf[32]); check(1, (uint64_t)p, (uint64_t)((char *)&buf[32] + (IMM)));
        LDPI(8) LDPI(-8) LDPI(0) LDPI(16) LDPI(2040) LDPI(-2048)
        (void)imms;
    }

    // ---- group 2: pointer forwarding (Memory, Writeback-second-port, register file) and to every consumer
    {
        uint64_t *p = buf, a, b, c, d, q;
        __asm__ volatile (
            ".insn i 0x2b, 3, %0, %4, 8\n\t"     // ld.pi a, (p)      p -> buf+1
            ".insn i 0x2b, 3, %1, %4, 8\n\t"     // ld.pi b, (p)      p from Memory stage (fwd 10)
            "nop\n\t"
            ".insn i 0x2b, 3, %2, %4, 8\n\t"     // ld.pi c, (p)      p from Writeback second port (fwd 11)
            "nop\n\tnop\n\t"
            ".insn i 0x2b, 3, %3, %4, 8\n\t"     // ld.pi d, (p)      p from the register file (written at W)
            : "=&r"(a), "=&r"(b), "=&r"(c), "=&r"(d), "+r"(p) :: "memory");
        check(2, a, buf[0]); check(2, b, buf[1]); check(2, c, buf[2]); check(2, d, buf[3]); check(2, (uint64_t)p, (uint64_t)&buf[4]);

        // pointer consumed by an ALU op one / two instructions later (rs1 and rs2 paths)
        uint64_t *r = buf, x, y, z;
        __asm__ volatile (".insn i 0x2b, 3, %0, %3, 24\n\tadd %1, %3, zero\n\tsub %2, zero, %3"
                          : "=&r"(x), "=&r"(y), "=&r"(z), "+r"(r) :: "memory");
        check(2, y, (uint64_t)&buf[3]); check(2, z, -(uint64_t)&buf[3]);
        r = buf;
        __asm__ volatile (".insn i 0x2b, 3, %0, %2, 16\n\tnop\n\tsub %1, zero, %2" : "=&r"(x), "=&r"(y), "+r"(r) :: "memory");
        check(2, y, -(uint64_t)&buf[2]);

        // pointer as store data (rs2 of sd) from the Writeback second port
        r = buf; q = 0;
        __asm__ volatile (".insn i 0x2b, 3, %0, %1, 8\n\tnop\n\tsd %1, 0(%2)" : "=&r"(x), "+r"(r) : "r"(&q) : "memory");
        check(2, q, (uint64_t)&buf[1]);

        // pointer register used as an xqmac8 accumulator (third read path, fwd 11)
        uint64_t acc_ptr = (uint64_t)buf, w;
        __asm__ volatile (".insn i 0x2b, 3, %0, %1, 8\n\tnop\n\t.insn r 0x0b, 0, 0, %1, x0, x0"
                          : "=&r"(w), "+r"(acc_ptr) :: "memory");
        check(2, acc_ptr, (uint64_t)(int64_t)(int32_t)(uint32_t)((uint64_t)&buf[1]));
    }

    // ---- group 3: rd == rs1 -> the loaded value wins
    {
        uint64_t *p = &buf[5];
        __asm__ volatile (".insn i 0x2b, 3, %0, %0, 8" : "+r"(p) :: "memory");
        check(3, (uint64_t)p, buf[5]);
    }

    // ---- group 4: load-use on the loaded value, and an older instruction writing the pointer in the same cycle
    {
        uint64_t *p = buf, v, s;
        __asm__ volatile (".insn i 0x2b, 3, %0, %2, 8\n\taddi %1, %0, 1" : "=&r"(v), "=&r"(s), "+r"(p) :: "memory");
        check(4, s, buf[0] + 1);
        uint64_t base = (uint64_t)buf, u;
        __asm__ volatile ("addi %1, %1, 8\n\t.insn i 0x2b, 3, %0, %1, 8" : "=&r"(u), "+r"(base) :: "memory");
        check(4, u, buf[1]); check(4, base, (uint64_t)&buf[2]);
    }

    // ---- group 5: hardware loop counts 0, 1, 2, 3, 100; 3-instruction body
    {
        static const long counts[] = {0, 1, 2, 3, 100};
        for (int i = 0; i < 5; i++) {
            uint64_t x = 0, y = 0, z = 0;
            long n = counts[i];
            __asm__ volatile (
                ".option push\n\t.option norvc\n\t"       // fixed 4-byte body: offsets are exact
                ".insn i 0x2b, 0, x0, %3, 12\n\t"
                "addi %0, %0, 1\n\t"
                "addi %1, %1, 2\n\t"
                "add  %2, %2, %0\n\t"
                ".option pop\n\t"
                : "+r"(x), "+r"(y), "+r"(z) : "r"(n));
            long it = n < 1 ? 1 : n;
            check(5, x, it); check(5, y, 2 * it); check(5, z, it * (it + 1) / 2);
        }
    }

    // ---- group 6: compressed last body instruction, count produced right before lp.setup, back-to-back loops
    {
        uint64_t x = 0, y = 0, cnt = 0, zout;
        register uint64_t z asm("a5") = 0;     // c.addi a5, 1 is encoded by hand below
        __asm__ volatile (
            ".option push\n\t.option norvc\n\t"
            "li   %3, 6\n\t"
            "addi %3, %3, 1\n\t"                  // count forwarded from Memory into lp.setup (7)
            ".insn i 0x2b, 0, x0, %3, 12\n\t"
            "addi %0, %0, 3\n\t"
            "addi %1, %1, 5\n\t"
            ".2byte 0x0785\n\t"                  // c.addi a5, 1: 2-byte last instruction at lp.setup + 12
            ".insn i 0x2b, 0, x0, %3, 12\n\t"     // second loop immediately after the first (7 more)
            "addi %0, %0, 1\n\t"
            "addi %1, %1, 1\n\t"
            "addi %2, %2, 1\n\t"
            "mv   %4, %2\n\t"                     // copy out of a5 before any call can clobber it
            ".option pop\n\t"
            : "+r"(x), "+r"(y), "+r"(z), "+r"(cnt), "=r"(zout));
        check(6, x, 7 * 3 + 7); check(6, y, 7 * 5 + 7); check(6, zout, 7 + 7);

        // a predicted-taken branch right after a loop: the branch predictor works again
        int taken = 0;
        for (int k = 0; k < 50; k++) if ((k & 3) != 1) taken++;
        check(6, taken, 37);
    }

    // ---- group 7: the X4 GEMM kernel at eight alignments (loop crossing I$ line boundaries)
    {
        int32_t (*const fns[])(const int8_t *, const int8_t *, int) =
            {dot_x4_0, dot_x4_1, dot_x4_3, dot_x4_7, dot_x4_13, dot_x4_19, dot_x4_26, dot_x4_31};
        static const int lens[] = {16, 32, 64, 192, 256};
        for (int f = 0; f < 8; f++)
            for (int l = 0; l < 5; l++)
                check(7, (uint64_t)(int64_t)fns[f](va, vb, lens[l]), (uint64_t)(int64_t)ref_dot(va, vb, lens[l], 0));
    }

    perf_read(&t1);
    puts_("[xext_test] checksum "); putu(checksum); putch('\n');
    puts_("[xext_test] first failing group "); putu((uint64_t)fails); putch('\n');
    perf_report("xext_test", &t0, &t1);
    return fails;
}
