# Extension: Post-Increment Load (`ld.pi`) and Zero-Overhead Hardware Loop (`lp.setup`)

Extension items from the project description: **Post-Increment Load/Store (★★)** and
**Hardware Loops (★★★)**. Both target the bottleneck that remained after Xqmac8/Xrequant.

## 1. Motivation: what X2 left behind

On CV-Wally, complete Block0 X2 takes 143.6 M cycles, of which 105.8 M (74%) are issued
instructions; `xqmac8` is only 12% of them (results/wally/summary.md §3–4). The GEMM inner loop
compiled from the X2 kernel is

```
ld  ld  xqmac8  addi  sext.w  addi  bne        7 instructions + 1 load-use stall per 8 MACs
```

Spike instruction mix of Block0 X2 (results/ext/spike_profile.md): `addi` 27.1%, branches 14.2%,
loads 26.0%, `xqmac8` 12.1%. Pointer increments and loop control together cost more than the MACs.

## 2. Methodology: separate software from ISA effects

| Config | Hardware | GEMM inner loop (16 bytes = 2 × xqmac8 per iteration) |
|---|---|---|
| X2 | Xqmac8 + Xrequant | compiler output of the original kernel |
| **X2-opt** | same as X2 | hand-scheduled: 2× unroll, two accumulators, loads moved away from their use, pointer-compare exit: `4 ld, 2 addi, 2 xqmac8, bne` = 9 |
| **X3** | X2 + `ld.pi` | `4 ld.pi, 2 xqmac8, bne` = 7 |
| **X4** | X3 + `lp.setup` | `lp.setup` once, then `4 ld.pi, 2 xqmac8` = 6 |

X2-opt is the fair baseline for the new instructions: every software trick used by X3/X4 is also
applied to X2-opt, so the X2-opt → X3 → X4 steps measure only the ISA change. The kernels are in
`src/dot_ext.h` and are selected in `src/block0_bench.c` with `-DDOT_EXT=20/3/4`; all other Block0
code is identical.

## 3. Instruction semantics

| | `ld.pi rd, (rs1), imm` | `lp.setup rs1, off` |
|---|---|---|
| Encoding | custom-1 `0101011`, I-type, funct3 `011` | custom-1 `0101011`, I-type, funct3 `000`, rd = `x0` |
| Operation | `rd = M64[rs1]; rs1 = rs1 + sext(imm)` | `lp_start = pc + 4; lp_end = pc + sext(off); lp_count = rs1` |
| Notes | Load first: a faulting access leaves rs1 unchanged (precise). If rd = rs1 the loaded value wins. | After the instruction at `lp_end` executes with `lp_count > 1`, the next PC is `lp_start` and `lp_count` is decremented; with `lp_count = 1` execution falls through. `lp_count = 0` behaves like 1. |
| Restrictions | RV64 only | Single level; body ≥ 3 instructions; no branches, jumps or trapping instructions in the body; loop state is not saved on traps |

Assembler form (no toolchain change needed): `.insn i 0x2b, 3, rd, rs1, imm` and
`.insn i 0x2b, 0, x0, rs1, off`.

Spike: `patches/spike-ext-ldpi-lpsetup.patch` (applies on top of `spike-xqmac-xrequant.patch`)
adds both instructions and a loop-back hook after each executed instruction in both of Spike's
execution loops.

## 4. RTL implementation (CV-Wally, `patches/cvw/0004-*.patch`)

Configs `rv64imc_nn_x3` (`POSTINC_SUPPORTED`) and `rv64imc_nn_x4` (+ `HWLOOP_SUPPORTED`) and their
`syn_sram_*` synthesis variants. All new logic is inside `generate` blocks gated by these parameters.

### 4.1 `ld.pi`

| Piece | Implementation |
|---|---|
| Decode | Same control word as `ld`. The ALU computes `rs1 + imm` as usual; that value becomes the pointer update. |
| Address | `IEUAdrE = PostIncE ? rs1 : ALU sum` — one 2:1 mux on the address path. |
| Second destination | `rs1` is piped to Memory/Writeback (`Rs1M`, `Rs1W`). A **second register-file write port** writes `rs1 ← IFResultW` in Writeback; the primary port (load data) is written last, so `rd = rs1` keeps the loaded value. |
| Forwarding | In Memory, `IFResultM` of an `ld.pi` already is `rs1 + imm`, so the existing path (`10`) serves both destinations. A new 4th forwarding source (`11` = `IFResultW`) covers the Writeback stage. Applied to operands A, B and the xqmac8 accumulator C. |
| Hazards | None new: the pointer update is ready at the end of Execute, so a dependent instruction never stalls. The loaded value keeps the normal load-use stall. |

### 4.2 `lp.setup` (fetch-stage zero-overhead loop, `src/ifu/hwloop.sv`)

| Piece | Implementation |
|---|---|
| Decode | Like `auipc` without a register write: the ALU computes `pc + off` = `lp_end`; `rs1` (forwarded) is the count; `PCLinkE` is `lp_start`. |
| Loop registers | Written when `lp.setup` leaves Execute (`LpSetupE & ~StallE & ~FlushM`). |
| Loop-back | In Fetch: `PCF == LpEnd && LpCount > 1` selects `LpStart` as the next fetch address (priority over the branch predictor) and decrements `LpCount` when the fetch advances (`~StallF & ~FlushD`). |
| Execute-stage check | Wally verifies every fetch decision in Execute (`BPWrongE = PCCorrectE != PCD`). A `LoopBack` bit travels with the `lp_end` instruction to Execute, where `PCCorrectE = LpStart`. Without this, every loop-back would be flushed as a misprediction. |
| Predictor | Ignored while a loop is active, so a false BTB hit inside the body can never redirect fetch. |
| Why the restrictions | ≥ 3 body instructions: when `lp.setup` is in Execute, Fetch holds body instruction 2 at most, so `lp_end` is never fetched before the registers are written. No branches/traps in the body: a loop-back decision is never squashed, so a single fetch-side counter is exact. |

### 4.3 Performance counters

`mhpmcounter28` = `ld.pi` retired, `mhpmcounter29` = `lp.setup` retired (`wally/perf.h`: `ldpi`, `lpsetup`).

## 5. Verification

| Test | Result |
|---|---|
| `wally/tests/xext_test.c` on patched Spike and on Wally X4: `ld.pi` with immediates 8, −8, 0, 16, 2040, −2048; pointer forwarded from Memory, from the Writeback second port and from the register file, to ALU rs1/rs2, store data and the xqmac8 accumulator; `rd = rs1`; load-use; ALU write of the pointer one cycle before `ld.pi`; loop counts 0/1/2/3/100; compressed last body instruction; count produced one instruction before `lp.setup`; back-to-back loops; a branch-heavy loop after a hardware loop; the X4 GEMM kernel at 8 code alignments × 5 lengths (loop crossing I$ line boundaries) | Pass on both |
| Counters | `ld.pi` 1,137, `lp.setup` 47, `xqmac8` 561 = counts in the test | Exact |
| Mutations (each must fail): M1 no Writeback pointer forwarding → group 2; M2 second write port disabled → group 1; M3 address = rs1 + imm → group 1; M4 Execute check unaware of loop-back → group 5; M5 off-by-one count → group 5; M6 pointer update wins over loaded value → group 3 | All 6 detected |
| Complete Block0 with X2-opt / X3 / X4 kernels, bit-exact against the Python golden output, on Spike and on Wally RTL | Pass |
| Regression: `xcustom_test` on X2 and X4 configs; B0 dot8 unchanged | Pass |

## 6. Results

### 6.1 ISA level (Spike, complete Block0, `scripts/profile_ext.py` → `results/ext/spike_profile.md`)

| Variant | Instructions | vs X2 | MAC / instr | `addi` share | branch share |
|---|---:|---:|---:|---:|---:|
| X2 | 105,760,001 | 1.00× | 0.965 | 27.1% | 14.2% |
| X2-opt (software) | 75,415,001 | 1.40× | 1.353 | 21.0% | 11.4% |
| X3 (+`ld.pi`) | 62,495,001 | 1.69× | 1.633 | 4.9% | 13.7% |
| X4 (+`lp.setup`) | 56,700,001 | 1.87× | 1.800 | 5.4% | 3.9% |

Loads per MAC stay at 0.270 in every variant: `ld.pi` removes the pointer arithmetic, not the loads.
Code size (`.text`) grows from 2,164 B (X2) to 2,304 B (X4) because of the hand-unrolled inner loop.

### 6.2 RTL (CV-Wally, complete Block0, `results/wally/summary.md` §5)

Data are linked at fixed 64 KiB-aligned addresses (`baremetal/link.ld`), so all configurations have the
same D$ set mapping and the same number of misses (1.46 M); the steps below measure only the code change.

| Config | Cycles | Instret | CPI | Step speedup | vs X2 | vs B0 |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 871,528,426 | 743,780,544 | 1.172 | – | – | 1.00× |
| X2 | 143,583,590 | 105,757,546 | 1.358 | 6.07× | 1.00× | 6.07× |
| X2-opt (software) | 101,717,809 | 75,301,524 | 1.351 | 1.41× | 1.41× | 8.57× |
| X3 (+`ld.pi`) | 86,918,280 | 62,376,945 | 1.393 | **1.17×** | 1.65× | 10.03× |
| X4 (+`lp.setup`) | 80,682,499 | 56,810,719 | 1.420 | **1.08×** | 1.78× | **10.80×** |

- **`ld.pi`**: −12.9 M instructions (−17%) for the same work; Block0 1.17× faster than X2-opt.
- **`lp.setup`**: −5.6 M instructions; the loop branch disappears (branches 8.53 M → 2.17 M) and so do its
  mispredictions (466 k → 85 k). Block0 1.08× faster than X3.
- The software step alone (X2 → X2-opt, 1.41×) is larger than either instruction; it removes the
  load-use stall in front of every `xqmac8` (13.7 M → 0.8 M stall cycles) and the `sext.w`.

Per-operator speedups B0 → X4 (instrumented builds, §6 of the summary): QKV 13.3×, FC1 13.3×, FC2 14.8×,
Proj 13.1×, AV 17.5×, QKᵀ+softmax only 4.0×.

### 6.2.1 Memory-latency sensitivity

Wally's RAM model delays each 8-byte bus beat by `RAM_LATENCY` cycles (configs `*_lat4`, `*_lat8`).

| Miss penalty | B0 | X2 | X4 | X2→X4 | B0→X4 | D$ share of X4 |
|---|---:|---:|---:|---:|---:|---:|
| 10 cycles (lat 0) | 871.5 M | 143.6 M | 80.7 M | 1.78× | 10.80× | 18% |
| 42 cycles (lat 4) | – | 190.7 M | 127.8 M | 1.49× | – | 48% |
| 75 cycles (lat 8) | 965.7 M | 237.8 M | 175.0 M | 1.36× | 5.52× | 62% |

### 6.3 The next bottleneck (Block0 X4, 80.7 M cycles)

| Component | Cycles | Share |
|---|---:|---:|
| Issued instructions | 56.8 M | 70.4% |
| — of which `ld.pi` (operand loads) | 25.5 M | 31.6% |
| — of which `xqmac8` | 12.8 M | 15.8% |
| D$ miss stalls (RAM_LATENCY = 0, so a lower bound; 62% at a 75-cycle miss) | 14.7 M | 18.2% |
| Divider busy (softmax, LayerNorm) | 7.0 M | 8.7% |
| Load-use + MDU stalls | 1.6 M | 2.0% |

1. **Operand bandwidth**: two 64-bit loads feed each `xqmac8` (0.27 loads/MAC). The next step is data reuse
   in registers (one activation word against several weight rows, register blocking) or a fused load+MAC.
2. **Memory**: FC weights (147 KB) do not fit the 16 KB D$ and are re-streamed for every token; a stream
   buffer / prefetcher or loop tiling would target the 18% D$ stall share, which grows with a realistic
   memory latency.
3. **Softmax**: QKᵀ+softmax is now the largest operator (22.9% of instrumented cycles) because of one 64-bit
   division per probability; a reciprocal per row would remove most of the 7.0 M divider cycles.

### 6.4 Hardware cost

Measured (SAED32, DC topographical, 300 MHz target, hierarchy preserved; details in
`results/synthesis/summary.md`): `ld.pi` + `lp.setup` cost the hardware loop (3.7 kµm²), the second
register-file write port and the 4:1 forwarding muxes (part of the +1.9 kµm² register file and +2.6 kµm² IEU
increase shared with Xqmac8). All four instructions together add 16.1 kµm², 5.0% of core logic, 0.48% of
total area. The hardware loop's PC redirect (21.1 ns in the WLM timing model) is well below the existing
critical control path (45.1 ns); the ld.pi Writeback forwarding compare adds 0.8 ns (+6.5%) to the E-stage
operand path.
