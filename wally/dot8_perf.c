// dot8_perf.c - first CV-Wally benchmark: scalar INT8 dot product (B0) with hardware counters.
// Runs unchanged on Spike (exit code only) and on Wally (exit code + counter report).
// -DUSE_XQMAC selects the Xqmac8 kernel (needs rv64imc_nn_x1 or _x2 hardware).
#include <stdint.h>
#include "perf.h"

#ifndef N
#define N 768          // FC2 inner dimension
#endif
#ifndef ROWS
#define ROWS 16        // number of output elements
#endif

static int8_t act[N] __attribute__((aligned(8)));
static int8_t wgt[ROWS][N] __attribute__((aligned(8)));
static int32_t out[ROWS];

static uint32_t lcg = 12345u;
static inline int8_t rnd8(void) { lcg = lcg * 1103515245u + 12345u; return (int8_t)(lcg >> 24); }

#ifdef USE_XQMAC
// X1 version: one xqmac8 per 8 MACs (64-bit packed loads), accumulator kept in 64 bits
__attribute__((noinline))
static int32_t dot_kernel(const int8_t *a, const int8_t *b, int n)
{
    const uint64_t *pa = (const uint64_t *)a, *pb = (const uint64_t *)b;
    uint64_t acc = 0;
    for (int k = 0; k < n / 8; k++)
        __asm__ volatile (".insn r 0x0b, 0, 0, %0, %1, %2" : "+r"(acc) : "r"(pa[k]), "r"(pb[k]));
    return (int32_t)acc;
}
#define KERNEL_NAME "dot8 xqmac8 X1"
#else
#define dot_kernel dot_scalar
#define KERNEL_NAME "dot8 scalar B0"
#endif

__attribute__((noinline))
static int32_t dot_scalar(const int8_t *a, const int8_t *b, int n)
{
    int32_t acc = 0;
    for (int k = 0; k < n; k++)
        acc += (int32_t)a[k] * (int32_t)b[k];
    return acc;
}

int main(void)
{
    for (int k = 0; k < N; k++) act[k] = rnd8();
    for (int r = 0; r < ROWS; r++)
        for (int k = 0; k < N; k++) wgt[r][k] = rnd8();

    perf_t t0, t1;
    perf_enable();
    perf_read(&t0);
    for (int r = 0; r < ROWS; r++)
        out[r] = dot_kernel(act, wgt[r], N);
    perf_read(&t1);

    // self-check with a differently structured loop
    for (int r = 0; r < ROWS; r++) {
        int32_t ref = 0;
        for (int k = N - 1; k >= 0; k--) ref += act[k] * wgt[r][k];
        if (ref != out[r]) return 2;
    }

    perf_report(KERNEL_NAME, &t0, &t1);
    puts_("  MACs        "); putu((uint64_t)ROWS * N); putch('\n');
    return 0;
}
