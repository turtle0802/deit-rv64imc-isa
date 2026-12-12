// perf_wrap.c - measure an unmodified benchmark on CV-Wally.
//
// run_wally.sh with WRAP=1 compiles every source with -Dmain=bench_main, so the benchmark's
// main() becomes bench_main(). This file undoes the rename for itself, then brackets the whole
// benchmark with hardware-counter reads. No benchmark source needs to change.
#undef main
#include "perf.h"

#ifndef BENCH_NAME
#define BENCH_NAME "bench"
#endif

int bench_main(void);

int main(void)
{
    perf_t t0, t1;
    perf_enable();
    perf_read(&t0);
    int rc = bench_main();
    perf_read(&t1);
    perf_report(BENCH_NAME, &t0, &t1);
    puts_("  exit        "); putu((uint64_t)rc); putch('\n');
    return rc;
}
