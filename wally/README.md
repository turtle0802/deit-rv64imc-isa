# CV-Wally harness

Runs the project's bare-metal programs on the CV-Wally RTL (Verilator) and reads the hardware
performance counters. RTL changes live in `../patches/cvw/`; design notes in `../docs/WALLY_RTL.md`.

| File | Purpose |
|---|---|
| `derivlist_rv64imc_nn.txt` | Original B0 config snippet (now part of `patches/cvw/0001-*.patch`) |
| `env.sh` | Sets `WALLY`, `RISCV`, `PATH` without touching the patched Spike |
| `perf.h` | HPM counters (cycles, instret, load/MDU stalls, D$/I$ misses, divider, xqmac8/xrequant retired) + HTIF console |
| `perf_wrap.c` | Brackets an unmodified benchmark's `main()` with counter reads (`WRAP=1`) |
| `run_wally.sh` | Builds one ELF with `baremetal/crt0.S` + `link.ld` and runs it with `wsim` |
| `bench_all.sh` | Batch runner: `verify` (all `*_verify` programs) or `bench` (B0/B1/X1/X2 benchmarks) → `results/wally/*.csv` |
| `summarize.py` | Report tables from `results/wally/bench.csv` → `results/wally/summary.md` |
| `baseline_b0.sh` | First B0/B1 baseline run on stock Wally (kept for the record; superseded by `bench_all.sh`) |
| `dot8_perf.c` | Microbenchmark: INT8 dot product, scalar (B0) or `-DUSE_XQMAC` (X1) |
| `tests/xcustom_test.c` | Directed, hazard and randomized tests of xqmac8/xrequant against the Spike semantics |
| `tests/xext_test.c` | Extension tests: `ld.pi` forwarding/hazards, `lp.setup` counts, alignment, back-to-back loops |

Configurations: `rv64imc_nn` (B0), `_x1` (+Xqmac8), `_x2` (+Xrequant), `_x3` (+`ld.pi`), `_x4` (+`lp.setup`).
`perf.h` also prints through Spike's console when built with `-DSPIKE_CONSOLE`.

```bash
source wally/env.sh
wally/run_wally.sh wally/dot8_perf.c                                   # B0 microbenchmark
CONFIG=rv64imc_nn_x2 wally/run_wally.sh wally/tests/xcustom_test.c     # instruction tests
wally/bench_all.sh verify
wally/bench_all.sh bench fc1_x2 block0_x2
python3 wally/summarize.py
```

The project's `crt0.S` writes `(exit_code << 1) | 1` to `tohost`, which is what Wally's testbench
checks, so the existing benchmarks run on Wally unchanged.
