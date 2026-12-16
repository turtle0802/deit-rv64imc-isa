/*
 * phases.h - optional per-operator hardware-counter breakdown for block0_bench.c.
 *
 * Built with -DWALLY_PHASES (CV-Wally runs, see wally/bench_all.sh) it reads the counters at
 * every operator boundary and prints one line per operator. Otherwise every macro is empty,
 * so Spike builds and instruction counts are unchanged.
 */
#ifndef PHASES_H
#define PHASES_H

#ifdef WALLY_PHASES
#include "perf.h"

#define PHASE_MAX 16
static perf_t phase_t[PHASE_MAX];
static const char *phase_name[PHASE_MAX];
static int phase_n;

#define PHASE(name) do { perf_read(&phase_t[phase_n]); phase_name[phase_n] = (name); phase_n++; } while (0)

static void phase_report(void)
{
    puts_("[phase] name cycles instret xqmac8 load_stall dc_stall mdu_stall div_busy\n");
    for (int i = 0; i + 1 < phase_n; i++) {
        const perf_t *a = &phase_t[i], *b = &phase_t[i + 1];
        puts_("[phase] "); puts_(phase_name[i]);
        putch(' '); putu(b->cycle - a->cycle);
        putch(' '); putu(b->instret - a->instret);
        putch(' '); putu(b->custom0 - a->custom0);
        putch(' '); putu(b->load_stall - a->load_stall);
        putch(' '); putu(b->dc_stall - a->dc_stall);
        putch(' '); putu(b->mdu_stall - a->mdu_stall);
        putch(' '); putu(b->div_busy - a->div_busy);
        putch('\n');
    }
}
#define PHASE_REPORT() phase_report()
#else
#define PHASE(name) do { } while (0)
#define PHASE_REPORT() do { } while (0)
#endif

#endif
