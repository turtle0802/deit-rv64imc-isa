# CV-Wally RTL Implementation: Xqmac8 and Xrequant

This document describes the RTL implementation of the project's custom instructions in CV-Wally
(cvw commit `c78e9d2` + `patches/cvw/0001`–`0002`; `0003` is the course SAED32 synthesis setup, `0004` the extension), how it was verified, and how to reproduce the
simulation and synthesis results. Measured numbers are in `results/wally/summary.md`.

## 1. Architectural semantics (unchanged from the Spike implementation)

| | `xqmac8 rd, rs1, rs2` | `xrequant rd, rs1, rs2` |
|---|---|---|
| Encoding | custom-0 `0001011`, funct3 `000`, funct7 `0000000` | custom-0 `0001011`, funct3 `001`, funct7 `0000000` |
| Sources | rs1, rs2, **rd** (accumulator) | rs1, rs2 |
| Operation | `acc = int32(rd) + Σ int8(rs1[i]) · int8(rs2[i])`, i = 0..7 | `p = int32(rs1) · int32(rs2)`; `r = sign(p)·((|p| + 2^30) >> 31)` |
| Result | `rd = sext32(acc[31:0])` (wraps modulo 2^32) | `rd = sext8(clamp(r, −127, 127))` |

Both are RV64-only and illegal unless enabled by the configuration (see §3).

## 2. Hardware configurations

| Config (simulation) | Config (synthesis) | Hardware |
|---|---|---|
| `rv64imc_nn` | `syn_sram_rv64imc_nn` | **B0**: stock Wally core, RV64IMC + Zicsr/Zicntr/Zihpm, 16 KB 4-way I$ and D$, gshare |
| `rv64imc_nn_x1` | `syn_sram_rv64imc_nn_x1` | **X1**: B0 + Xqmac8 |
| `rv64imc_nn_x2` | `syn_sram_rv64imc_nn_x2` | **X2**: B0 + Xqmac8 + Xrequant |
| `rv64imc_nn_x3` | `syn_sram_rv64imc_nn_x3` | **X3**: X2 + `ld.pi` (extension, see `docs/EXTENSION.md`) |
| `rv64imc_nn_x4` | `syn_sram_rv64imc_nn_x4` | **X4**: X3 + `lp.setup` (extension) |
| `*_lat4`, `*_lat8` | – | Same cores with `RAM_LATENCY` 4 / 8 (memory-latency study, `patches/cvw/0005`) |

Two new configuration parameters, `XQMAC_SUPPORTED` and `XREQUANT_SUPPORTED` (default 0 in every base
config), gate all new logic with `generate` blocks, so the B0 configuration synthesizes to exactly the
stock core. This keeps the area comparison fair.

## 3. Implementation

Both instructions are new operations of the existing multiply/divide unit (MDU). The MDU already has the
needed timing shape (operands in Execute, result ready in Memory, written back as `MDUResultW` with
`ResultSrc = 011`), and the hazard unit already stalls a dependent instruction for one cycle after an
MDU operation (`MDUStallD`). No new stall class or result path was needed.

| File | Change |
|---|---|
| `src/cvw.sv`, `config/shared/parameter-defs.vh`, `config/*/config.vh` | `XQMAC_SUPPORTED`, `XREQUANT_SUPPORTED` parameters |
| `src/ieu/controller.sv` | Decode row for opcode `0001011` (funct7 = 0, funct3 ∈ {000, 001}; everything else stays illegal). `XqmacE`/`XrequantE` piped to Execute. **Third forwarding path** `ForwardCE` for the accumulator. `MatchDE` includes `rd` when the Decode instruction is `xqmac8`. |
| `src/ieu/regfile.sv` | **Third read port** (`a4`/`rd4`) |
| `src/ieu/datapath.sv` | Read `rd` of the Decode instruction on port 3, `R3D → R3E` register, `fcemux` forwarding mux → `ForwardedSrcCE` |
| `src/mdu/xqmac8.sv` (new) | Eight signed 8×8 multipliers in Execute, registered; 8-input + accumulator adder in Memory |
| `src/mdu/xrequant.sv` (new) | Memory-stage rounding and saturation after the shared multiplier |
| `src/mdu/mdu.sv` | Operand mux in front of `mul.sv` (`sext32(rs1)`, `sext32(rs2)`, funct3 forced to MUL for `xrequant`); result mux selects Xqmac8 / Xrequant results |
| `src/privileged/csrc.sv`, `csr.sv`, `privileged.sv`, `src/wally/wallypipelinedcore.sv`, `src/ieu/ieu.sv` | Plumbing and three new HPM events |

### 3.1 Pipeline behaviour

```
            Decode              Execute                        Memory                     Writeback
xqmac8   read rs1, rs2, rd ─► forward A, B, C ─► 8× int8·int8 ─┤reg├─► Σ + acc, sext32 ─┤reg├─► regfile
xrequant read rs1, rs2     ─► forward A, B    ─► sext32 ─► shared 64×64 mul ─┤reg├─► Σ PP, round, sat ─┤reg├─► regfile
```

- **Latency 2** (like `mul`): an instruction that uses the result in the very next slot stalls one cycle;
  one instruction in between hides it (forwarded from Writeback).
- **Accumulator forwarding**: an ALU result one instruction earlier is forwarded from Memory, two earlier
  from Writeback. Back-to-back `xqmac8` on the same `rd` stall one cycle each (MDU result is not ready in
  time for the next Execute). The compiled kernels never hit this case.
- **Xrequant reuses the multiplier**: |p| < 2^62, so the low 64 bits of the MUL of the sign-extended
  operands are the exact product. Cost: one 2:1 mux on the multiplier inputs plus the rounding/saturation
  logic after the Memory-stage product adder.

### 3.2 Performance counters

| Counter | Event |
|---|---|
| `mhpmcounter25` | `xqmac8` retired |
| `mhpmcounter26` | `xrequant` retired |
| `mhpmcounter27` | cycles a Decode instruction is stalled waiting for an MDU result (mul/div/xqmac8/xrequant) |

`wally/perf.h` reads them as `custom0`, `custom1`, `mdu_stall`. Counters 3–31 only count when their
`mhpmevent` is non-zero; `perf_enable()` sets them.

## 4. Verification

| Level | Test | Result |
|---|---|---|
| ISA reference | `wally/tests/xcustom_test.c` contains a C transcription of the Spike instruction code. Run on the **patched Spike**: passes. Negative control: the same test with a deliberately wrong reference fails on Spike. | Reference ≡ Spike |
| RTL directed + random | Same ELF on Wally X2: 10 directed `xqmac8` (INT8 extremes, INT32 wrap, ignored upper `rd` bits), 90 directed `xrequant` (exact ±0.5 ties, saturation, negative multipliers, ignored upper bits), 4,000 random each | Pass |
| RTL hazards | Chain of 8 dependent `xqmac8` on one accumulator; accumulator from ALU one/two instructions earlier; `xqmac8` → `addi`, → `sd`, → `xrequant`; `ld` → `xqmac8` load-use; `rd = rs1`, `rd = rs1 = rs2`, `rd = x0` | Pass |
| Test strength (mutation) | Inject bugs into the RTL and re-run: (1) remove `rd` from `MatchDE` → fails group 1; (2) round half down in `xrequant` → fails group 2; (3) disable Memory-stage accumulator forwarding → fails group 5 | All mutations detected |
| Counters | `custom0` = 4,030 and `custom1` = 4,091 equal the number of custom instructions in the test | Exact |
| Kernels | Project `*_verify.c` programs (golden data from the Python integer reference) on RTL: FC1/FC2/QKᵀ X1; FC1/FC2/QKV/AV/Proj/MLP X2; **complete Block0 X2** | All 10 pass, bit-exact |
| B0 regression | dot8 on `rv64imc_nn` with the modified RTL: same cycles as stock Wally (98,882 vs 98,804; the difference is the 20 alignment NOPs and 2 extra counter accesses) | No change |

RTL instruction counts equal Spike's plus a constant 35 for the counter-reading wrapper (e.g. FC1 X2:
23,603,995 on Wally vs 23,603,960 on Spike), so ISA-level results from Spike apply directly to the RTL.

## 5. Reproducing

Simulation (WSL, see `wally/README.md`):

```bash
cd ~/cvw && git checkout config/derivlist.txt   # drop the earlier uncommitted snippet, if present
git am ~/deit-rv64imc-isa/patches/cvw/*.patch
source ~/deit-rv64imc-isa/wally/env.sh && make deriv   # generates config/deriv/* (not tracked by git)
cd ~/deit-rv64imc-isa && source wally/env.sh
CONFIG=rv64imc_nn_x2 wally/run_wally.sh wally/tests/xcustom_test.c
wally/bench_all.sh verify        # ~15 min
wally/bench_all.sh bench         # ~2 h (Block0 B0 alone ~25 min)
python3 wally/summarize.py
```

Synthesis (EE Workstation / NTHUCAD, after the course setup in `Run CVW Simulation and Synthesis Flows`):

```tcsh
cd ~/cvw            # a clone of your fork with these patches applied
make deriv
cd synthDC
foreach c (syn_sram_rv64imc_nn syn_sram_rv64imc_nn_x4)
  nohup make synth DESIGN=wallypipelinedcore CONFIG=$c TECH=saed32psyn FREQ=300 USESRAM=1 MAXOPT=0 SAIFPOWER=0 >& psyn_$c.log &
end
```

Notes from NTHUCAD (DC Y-2026.03-SP2):
- `TECH=saed32psyn FREQ=1000` crashed with an internal error during timing optimization; 300 MHz completes.
- `TECH=saed32` (non-topographical) uses `set_wire_load_mode top`, which selects the 4000000 WLM for the whole
  design; its area was inconsistent between configurations. Use topographical `saed32psyn`.
- `MAXOPT=0` keeps the hierarchy so `reports/area.rep` attributes area to `mdu`, `xqmac8`, `hwloop`, ...
- Absolute slack is dominated by wire-load and fanout-1000 estimates on the stall/flush nets; compare paths with
  `wally/synth/path_timing.tcl` and `wally/synth/estage_timing.tcl` instead of quoting an Fmax.
- tcsh: dc_shell in the background needs `< /dev/null`, otherwise it stops with "Suspended (tty input)".

Results: `results/synthesis/summary.md`.

## 6. Known limitations

- `RAM_LATENCY = 0` (inherited from `rv64gc`): D$ misses cost about one burst. Memory-stall fractions are
  therefore lower bounds.
- Data placement matters: `baremetal/link.ld` puts `.rodata` and `.bss` at fixed 64 KiB-aligned addresses so that
  code-size differences between configurations do not move the model data and change D$ conflict misses
  (before this, the same X2 binary layout varied by ±1.7% in cycles).
- Loop alignment matters: a 4-byte instruction that straddles a 64-byte I$ line costs one extra fetch cycle.
  The dot8 microbenchmark is built with `-falign-loops=8` for both B0 and X1; kernel benchmarks use the same
  flags as the Spike builds (no alignment) so that instruction counts match Spike exactly.
