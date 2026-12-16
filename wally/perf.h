// perf.h - CV-Wally hardware performance counters + HTIF console for bare-metal benchmarks
//
// Build with -march=rv64imc_zicsr (csrr/csrw need Zicsr in GCC >= 12).
//
// Wally counter i counts CounterEvent[i] in src/privileged/csrc.sv.
// Counters 3..31 only increment when mhpmevent<i> != 0, so perf_enable() writes 1 to each.
//
// Event map (cvw, src/privileged/csrc.sv):
//   mcycle  : cycles               minstret : retired instructions
//   hpm3  branch            hpm4  jump (not return)   hpm5  return
//   hpm6  branch mispredict hpm7  direction wrong     hpm8  target wrong
//   hpm11 load-use stall    hpm12 store stall
//   hpm13 D$ access         hpm14 D$ miss             hpm15 D$ stall cycles
//   hpm16 I$ access         hpm17 I$ miss             hpm18 I$ stall cycles
//   hpm24 divider busy cycles
//   hpm25 xqmac8 retired   hpm26 xrequant retired   hpm27 MDU-dependency stall
//   hpm28 ld.pi retired    hpm29 lp.setup retired   (project RTL; 0 on stock Wally)
#ifndef PERF_H
#define PERF_H

#include <stdint.h>

#define CSR_READ(name) ({ uint64_t _v; __asm__ volatile ("csrr %0, " #name : "=r"(_v)); _v; })
#define CSR_WRITE(name, v) __asm__ volatile ("csrw " #name ", %0" :: "r"((uint64_t)(v)))

typedef struct {
    uint64_t cycle, instret;
    uint64_t branch, bp_wrong;
    uint64_t load_stall, store_stall;
    uint64_t dc_access, dc_miss, dc_stall;
    uint64_t ic_miss, ic_stall;
    uint64_t div_busy;
    uint64_t custom0, custom1;   // hpm25 xqmac8 retired / hpm26 xrequant retired
    uint64_t mdu_stall;          // hpm27 stalls waiting on an MDU result
    uint64_t ldpi, lpsetup;      // hpm28 ld.pi retired / hpm29 lp.setup retired
} perf_t;

static inline void perf_enable(void)
{
    CSR_WRITE(mcountinhibit, 0);
    CSR_WRITE(mhpmevent3, 1);  CSR_WRITE(mhpmevent6, 1);
    CSR_WRITE(mhpmevent11, 1); CSR_WRITE(mhpmevent12, 1);
    CSR_WRITE(mhpmevent13, 1); CSR_WRITE(mhpmevent14, 1); CSR_WRITE(mhpmevent15, 1);
    CSR_WRITE(mhpmevent17, 1); CSR_WRITE(mhpmevent18, 1);
    CSR_WRITE(mhpmevent24, 1);
    CSR_WRITE(mhpmevent25, 1); CSR_WRITE(mhpmevent26, 1); CSR_WRITE(mhpmevent27, 1);
    CSR_WRITE(mhpmevent28, 1); CSR_WRITE(mhpmevent29, 1);
}

static inline void perf_read(perf_t *p)
{
    p->cycle       = CSR_READ(mcycle);
    p->instret     = CSR_READ(minstret);
    p->branch      = CSR_READ(mhpmcounter3);
    p->bp_wrong    = CSR_READ(mhpmcounter6);
    p->load_stall  = CSR_READ(mhpmcounter11);
    p->store_stall = CSR_READ(mhpmcounter12);
    p->dc_access   = CSR_READ(mhpmcounter13);
    p->dc_miss     = CSR_READ(mhpmcounter14);
    p->dc_stall    = CSR_READ(mhpmcounter15);
    p->ic_miss     = CSR_READ(mhpmcounter17);
    p->ic_stall    = CSR_READ(mhpmcounter18);
    p->div_busy    = CSR_READ(mhpmcounter24);
    p->custom0     = CSR_READ(mhpmcounter25);
    p->custom1     = CSR_READ(mhpmcounter26);
    p->mdu_stall   = CSR_READ(mhpmcounter27);
    p->ldpi        = CSR_READ(mhpmcounter28);
    p->lpsetup     = CSR_READ(mhpmcounter29);
}

// ---------------------------------------------------------------------------
// Console output.
// Wally's testbench prints the low byte of any SD to tohost whose bits [63:48] are 0x0101
// (HTIF device 1, command 1): enabled with -DWALLY. Spike accepts the same command one character at a time
// (wait until the host clears tohost): enabled with -DSPIKE_CONSOLE. Otherwise printing is a no-op.
// ---------------------------------------------------------------------------
extern volatile uint64_t tohost;

static inline void putch(char c)
{
#if defined(WALLY)
    tohost = (0x0101ULL << 48) | (uint8_t)c;
#elif defined(SPIKE_CONSOLE)
    // Spike HTIF console (device 1, command 1): the host clears tohost once it has taken a character
    while (tohost != 0) { }
    tohost = (0x0101ULL << 48) | (uint8_t)c;
#else
    (void)c;
#endif
}

static inline void puts_(const char *s) { while (*s) putch(*s++); }

static inline void putu(uint64_t v)
{
    char buf[21];
    int i = 0;
    do { buf[i++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (i) putch(buf[--i]);
}

static inline void perf_report(const char *tag, const perf_t *a, const perf_t *b)
{
    uint64_t cyc = b->cycle - a->cycle, ins = b->instret - a->instret;
    puts_("[perf] "); puts_(tag); putch('\n');
    puts_("  cycles      "); putu(cyc); putch('\n');
    puts_("  instret     "); putu(ins); putch('\n');
    puts_("  CPI x1000   "); putu(ins ? cyc * 1000 / ins : 0); putch('\n');
    puts_("  load_stall  "); putu(b->load_stall - a->load_stall); putch('\n');
    puts_("  store_stall "); putu(b->store_stall - a->store_stall); putch('\n');
    puts_("  branch      "); putu(b->branch - a->branch); putch('\n');
    puts_("  bp_wrong    "); putu(b->bp_wrong - a->bp_wrong); putch('\n');
    puts_("  dc_access   "); putu(b->dc_access - a->dc_access); putch('\n');
    puts_("  dc_miss     "); putu(b->dc_miss - a->dc_miss); putch('\n');
    puts_("  dc_stall    "); putu(b->dc_stall - a->dc_stall); putch('\n');
    puts_("  ic_miss     "); putu(b->ic_miss - a->ic_miss); putch('\n');
    puts_("  ic_stall    "); putu(b->ic_stall - a->ic_stall); putch('\n');
    puts_("  div_busy    "); putu(b->div_busy - a->div_busy); putch('\n');
    puts_("  custom0     "); putu(b->custom0 - a->custom0); putch('\n');
    puts_("  custom1     "); putu(b->custom1 - a->custom1); putch('\n');
    puts_("  mdu_stall   "); putu(b->mdu_stall - a->mdu_stall); putch('\n');
    puts_("  ldpi        "); putu(b->ldpi - a->ldpi); putch('\n');
    puts_("  lpsetup     "); putu(b->lpsetup - a->lpsetup); putch('\n');
}

#endif
