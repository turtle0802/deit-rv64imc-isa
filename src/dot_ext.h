/*
 * dot_ext.h - INT8 dot-product kernels for the extension study.
 *
 * Included by block0_bench.c when DOT_EXT is defined (requires USE_X2=1). Selects how the
 * GEMM inner loop is written; everything else in Block0 is unchanged.
 *
 *   DOT_EXT = 20  X2-opt : X2 hardware, software-optimized loop (2x unroll, two accumulators,
 *                          loads scheduled away from their use, pointer-compare loop exit)
 *   DOT_EXT = 3   X3     : + ld.pi   (post-increment load replaces ld + addi)
 *   DOT_EXT = 4   X4     : + lp.setup (hardware loop replaces the loop branch)
 *
 * All variants compute exactly the same INT32 sum as the X2 reference loop:
 * acc + sum over k of a[k]*b[k], wrapping modulo 2^32. n must be a multiple of 8 and >= 16.
 *
 * Custom encodings (see patches/spike-*.patch and docs/EXTENSION.md):
 *   xqmac8   rd, rs1, rs2      .insn r 0x0b, 0, 0, rd, rs1, rs2
 *   ld.pi    rd, (rs1), imm    .insn i 0x2b, 3, rd, rs1, imm      rd = M64[rs1]; rs1 += imm
 *   lp.setup rs1, end          .insn i 0x2b, 0, x0, rs1, end-pc   body = next instr .. end
 */
#ifndef DOT_EXT_H
#define DOT_EXT_H

#include <stdint.h>

static inline int32_t dot_acc(int32_t acc, const int8_t *a, const int8_t *b, int n)
{
    uint64_t acc0 = (uint64_t)(int64_t)acc, acc1 = 0;
    uint64_t t0, t1, t2, t3;
    const int8_t *pa = a, *pb = b;
    long pairs = n >> 4;                 /* 16 bytes = 2 x xqmac8 per iteration */

#if DOT_EXT == 20
    const int8_t *end = a + (pairs << 4);
    __asm__ volatile (
        ".p2align 3\n"
        "1:\n\t"
        "ld   %[t0], 0(%[pa])\n\t"
        "ld   %[t1], 0(%[pb])\n\t"
        "ld   %[t2], 8(%[pa])\n\t"
        "ld   %[t3], 8(%[pb])\n\t"
        "addi %[pa], %[pa], 16\n\t"
        "addi %[pb], %[pb], 16\n\t"
        ".insn r 0x0b, 0, 0, %[acc0], %[t0], %[t1]\n\t"
        ".insn r 0x0b, 0, 0, %[acc1], %[t2], %[t3]\n\t"
        "bne  %[pa], %[end], 1b\n\t"
        : [acc0] "+r"(acc0), [acc1] "+r"(acc1), [pa] "+r"(pa), [pb] "+r"(pb),
          [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "=&r"(t3)
        : [end] "r"(end)
        : "memory");

#elif DOT_EXT == 3
    const int8_t *end = a + (pairs << 4);
    __asm__ volatile (
        ".p2align 3\n"
        "1:\n\t"
        ".insn i 0x2b, 3, %[t0], %[pa], 8\n\t"     /* ld.pi t0, (pa), 8 */
        ".insn i 0x2b, 3, %[t1], %[pb], 8\n\t"     /* ld.pi t1, (pb), 8 */
        ".insn i 0x2b, 3, %[t2], %[pa], 8\n\t"     /* ld.pi t2, (pa), 8 */
        ".insn i 0x2b, 3, %[t3], %[pb], 8\n\t"     /* ld.pi t3, (pb), 8 */
        ".insn r 0x0b, 0, 0, %[acc0], %[t0], %[t1]\n\t"
        ".insn r 0x0b, 0, 0, %[acc1], %[t2], %[t3]\n\t"
        "bne  %[pa], %[end], 1b\n\t"
        : [acc0] "+r"(acc0), [acc1] "+r"(acc1), [pa] "+r"(pa), [pb] "+r"(pb),
          [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "=&r"(t3)
        : [end] "r"(end)
        : "memory");

#elif DOT_EXT == 4
    /* lp.setup's end operand is the byte offset from lp.setup to the last body instruction.
     * Every body instruction is a 4-byte .insn, so the offset is 6 * 4 = 24. */
    __asm__ volatile (
        ".p2align 3\n\t"
        ".insn i 0x2b, 0, x0, %[cnt], 24\n\t"      /* lp.setup cnt, 2f */
        ".insn i 0x2b, 3, %[t0], %[pa], 8\n\t"
        ".insn i 0x2b, 3, %[t1], %[pb], 8\n\t"
        ".insn i 0x2b, 3, %[t2], %[pa], 8\n\t"
        ".insn i 0x2b, 3, %[t3], %[pb], 8\n\t"
        ".insn r 0x0b, 0, 0, %[acc0], %[t0], %[t1]\n"
        "2:\n\t"
        ".insn r 0x0b, 0, 0, %[acc1], %[t2], %[t3]\n\t"
        : [acc0] "+r"(acc0), [acc1] "+r"(acc1), [pa] "+r"(pa), [pb] "+r"(pb),
          [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "=&r"(t3)
        : [cnt] "r"(pairs)
        : "memory");

#else
#error "DOT_EXT must be 20, 3 or 4"
#endif

    /* odd 8-byte tail (AV uses n = 200 = 12 x 16 + 8) */
    if (n & 8) {
        uint64_t x = *(const uint64_t *)pa, y = *(const uint64_t *)pb;
        __asm__ volatile (".insn r 0x0b, 0, 0, %0, %1, %2" : "+r"(acc0) : "r"(x), "r"(y));
    }

    return (int32_t)((uint32_t)acc0 + (uint32_t)acc1);
}

#endif
