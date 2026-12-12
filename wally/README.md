# CV-Wally harness

| File | Purpose |
|---|---|
| `derivlist_rv64imc_nn.txt` | Append to `$WALLY/config/derivlist.txt`, then run `derivgen.pl` |
| `env.sh` | Sets `WALLY`, `RISCV`, `PATH` without touching the patched Spike |
| `perf.h` | Wally HPM counters (cycles, instret, load stall, D$/I$ miss, mispredict) + HTIF console output |
| `run_wally.sh` | Builds an ELF with `baremetal/crt0.S` + `link.ld` and runs it with `wsim` |
| `dot8_perf.c` | First benchmark: scalar INT8 dot product (B0) with self-check and counter report |

```bash
source wally/env.sh
wally/run_wally.sh wally/dot8_perf.c
EXTRA="-DROWS=192" wally/run_wally.sh wally/dot8_perf.c
```

The project's `crt0.S` already writes `(exit_code << 1) | 1` to `tohost`, which is exactly
what Wally's testbench checks, so existing benchmarks need no changes to run on Wally.
