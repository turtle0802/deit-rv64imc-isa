# CV-Wally RTL Integration Plan: Xqmac8 and Xrequant

This note records the RTL design decisions for adding `Xqmac8` and `Xrequant` to CV-Wally
(cvw commit `c78e9d2`, config `rv64imc_nn`). The architectural semantics are fixed by the
Spike implementation in `patches/spike-xqmac-xrequant.patch`; the RTL must match it bit-for-bit.

## 1. Architectural semantics (from Spike, unchanged)

| | `xqmac8 rd, rs1, rs2` | `xrequant rd, rs1, rs2` |
|---|---|---|
| Encoding | custom-0 `0001011`, funct3 `000`, funct7 `0000000` | custom-0 `0001011`, funct3 `001`, funct7 `0000000` |
| Sources | rs1, rs2, **rd** (accumulator) | rs1, rs2 |
| Operation | `acc = int32(rd) + Σ int8(rs1[i]) * int8(rs2[i])`, i = 0..7 | `p = int32(rs1) * int32(rs2)` (64-bit); round half away from zero of `p / 2^31` |
| Result | `rd = sext32(acc[31:0])` (wraps) | saturate to [-127, 127], sign-extend to 64 bits |

`xqmac8` is the only instruction in the core that reads **three** integer registers.

## 2. Where the instructions live: inside the MDU

Both instructions are implemented as new operations of the existing multiply/divide unit (`src/mdu/`),
not as a separate functional unit.

Reasons:
- The MDU already has the right timing shape: operands arrive in Execute, the result is ready in
  Memory, and is written back through `MDUResultW` with `ResultSrc = 011`.
- The hazard logic already handles a 2-cycle producer: `MDUStallD = MDUE & MatchDE`
  (`src/ieu/controller.sv`) stalls a dependent instruction for one cycle. No new stall class is needed.
- `Xrequant` can reuse the existing 64×64 multiplier (see §4), which keeps area low.

## 3. Xqmac8 datapath

```
Execute                                   | Memory
rs1[63:0] ─┬─ 8 × (int8 × int8 → int16) ──┤ reg ── adder tree (8 × 16b + 32b acc) ── sext32 ── MDU result mux
rs2[63:0] ─┘                               |
rd [31:0] ──────────────────────────────── ┤ reg ──┘
```

- Split at the same E/M boundary as `mul.sv`: 8 partial products are computed in E and registered,
  then summed with the accumulator in M. This mirrors the existing multiplier's timing and keeps
  the new logic off the E-stage critical path (which already contains a 63×63 multiplier).
- Alternative to evaluate: everything in E (one fewer register stage, but longer E path). Synthesis decides.

### 3.1 Third read port

`src/ieu/regfile.sv` has two combinational read ports (`a1/rd1`, `a2/rd2`). Add `a3r/rd3` reading `RdD`.
- Cost: one more 32:1 × 64-bit read mux (visible in area report; justifies "hardware cost" discussion).
- Datapath: `R3D → R3E` pipeline register, forwarding mux `fcemux` like `faemux` (`datapath.sv` line 94).

### 3.2 Forwarding and hazards for the accumulator

- `controller.sv`: add `ForwardCE` exactly like `ForwardAE` (lines 460–468), comparing `RdE` (as a source)
  with `RdM`/`RdW`.
- `MatchDE` (line 473) must include `RdD` when the instruction in Decode is `xqmac8`:
  `MatchDE = ((Rs1D == RdE) | (Rs2D == RdE) | (UsesRdD & (RdD == RdE))) & (RdE != 0)`.
- Consequence: two back-to-back `xqmac8` with the **same** accumulator stall one cycle (the M-stage result
  cannot be forwarded to the next E stage in time). In the current dot8 loop there are always ≥4 other
  instructions between `xqmac8`s, so this never triggers. With unrolled multi-accumulator code it also
  does not trigger.
- Design-space option (report): an internal accumulator bypass in M would give 1 `xqmac8`/cycle on a single
  accumulator, at the cost of a wider M-stage adder path.

## 4. Xrequant datapath (reuses the multiplier)

- In E, feed the existing multiplier with `sext32(rs1)` and `sext32(rs2)` (a 2:1 mux in front of `mul.sv`
  inputs, selected by `XrequantE`), funct3 forced to MUL. `|p| < 2^62`, so `ProdM[63:0]` is the exact product.
- In M: `mag = |p|; r = (mag + 2^30) >> 31; r = sign ? -r : r; saturate to [-127, 127]`.
- Risk: the rounding/saturation logic sits after the M-stage product adder. If it becomes the critical
  path, move it to W (register `ProdM` first). Decide from the synthesis timing report.

## 5. Decoder

`controller.sv`, main decode `case (OpD)` (~line 240): add a row for opcode `0001011` with funct7 = 0 and
funct3 ∈ {000, 001}; every other funct3/funct7 stays illegal. Control word: `RegWrite = 1`,
`ResultSrc = 011` (MDU), `MDU = 1`, plus two new decode outputs `XqmacD`, `XrequantD` that are piped to E
for the MDU, and `UsesRdD` for the hazard unit.

## 6. Performance counters

`src/privileged/csrc.sv`: `CounterEvent[31:25]` are unused in stock Wally.
- `hpm25`: `xqmac8` retired, `hpm26`: `xrequant` retired (decoded from `InstrM`, gated by `InstrValidNotFlushedM`).
- `InstrM` must be added as an input of `csrc` and connected in `csr.sv`.
- Read by `wally/perf.h` as `custom0` / `custom1`.

## 7. Verification plan

1. **Directed tests** (bare-metal C, `.insn r 0x0b, ...`): zero, max/min INT8, all-(-128) operands,
   accumulator overflow wrap, rd = rs1 / rd = rs2 aliasing, x0 as destination; Xrequant rounding ties
   (±0.5 LSB), saturation at ±127, negative products.
2. **Back-to-back hazard tests**: dependent `xqmac8` chains on the same rd (exercises the new stall),
   `ld` → `xqmac8` load-use, `xqmac8` → `addi`/`sd` consumers.
3. **Randomized differential test**: one ELF with N random (rs1, rs2, rd) triples writes results to memory;
   run on patched Spike and on Wally, compare signatures (both must exit 0 with the same checksum).
4. **Kernel tests**: existing `*_x2_verify.c` programs must pass on Wally exactly as on Spike.

## 8. Measurement plan

| Config | RTL | Software |
|---|---|---|
| B0 | stock `rv64imc_nn` | scalar kernels |
| B1 | stock | software-optimized kernels |
| X1 | + Xqmac8 | Xqmac8 kernels, software requant |
| X2 | + Xqmac8 + Xrequant | X2 kernels |

For each: cycles, instret, CPI, load/store stalls, D$ misses and stall cycles, `xqmac8`/`xrequant` counts,
on dot8 microbenchmark, FC1, FC2, QKV, QKᵀ, AV, and complete Block0.
Synthesis (Synopsys DC, SAED32) of B0 / X1 / X2: area, critical path, Fmax → speedup/area.

**Memory model caveat**: `rv64imc_nn` inherits `RAM_LATENCY = 0` from `rv64gc`, so D$ misses are cheap
(~one burst). Before memory-system extensions are evaluated, add a variant with a realistic latency
and report results for both.

## 9. B0/B1 baseline on stock Wally (`rv64imc_nn`, RAM_LATENCY = 0)

Measured with `wally/baseline_b0.sh` (counters bracket the whole benchmark `main`). Raw data: `results/wally/baseline_b0.csv`.

| Kernel | Cycles | Instret | CPI | D$ miss | D$ stall cycles | Notes |
|---|---:|---:|---:|---:|---:|---|
| FC1 B0 | 240,954,576 | 206,369,568 | 1.168 | 482,473 | 4,824,775 (2.0%) | |
| FC1 B1 | 139,737,558 | 130,419,195 | 1.071 | 482,409 | 4,824,135 (3.5%) | 1.72× vs B0 |
| FC2 B0 | 237,955,784 | 204,100,128 | 1.166 | 461,683 | 4,616,875 (1.9%) | |
| FC2 B1 | 136,403,830 | 127,922,811 | 1.066 | 462,167 | 4,621,715 (3.4%) | 1.74× vs B0 |
| QKV B0 | 180,751,660 | 154,777,632 | 1.168 | 361,882 | 3,618,865 (2.0%) | |
| QKᵀ B0 | 68,247,446 | 60,544,475 | 1.127 | 1,739 | 17,435 (0.0%) | |
| AV B0 | 61,763,656 | 53,866,229 | 1.147 | 10,446 | 104,514 (0.2%) | |
| Softmax0 | 12,586,306 | 5,915,186 | 2.128 | 7,303 | 73,075 (0.6%) | divider busy 5,760,671 (45.8%) |
| **Block0 B0** | **873,969,042** | **743,780,538** | **1.175** | 1,695,901 | 17,152,808 (2.0%) | |

Observations:

1. **RTL instret = Spike instret + 33** for every kernel checked (FC1/FC2 B0 and B1). The 33 instructions are
   the counter-reading wrapper. The Spike ISA-level numbers therefore transfer exactly to the RTL.
2. **The B0 CPI overhead (~0.17) is mostly multiply-use stalls, not memory.** The scalar inner loop is
   `lb, lb, addi, addi, mulw, addw, bne`; `addw` consumes the `mulw` result immediately, and Wally's
   multiplier has 2-cycle latency (`MDUStallD`), so every MAC costs one stall: 7 instructions + 1 stall
   = 8 cycles/MAC (dot8: CPI 1.145 = 8/7). For FC1: 34.6M extra cycles ≈ 29.0M MUL stalls + 4.8M D$ stalls.
   No stock counter records this stall → add one (hpm27) together with the Xqmac8/Xrequant counters.
3. **D$ misses come from streaming FC weights.** FC1 weights (768×192 = 147 KB) exceed the 16 KB D$, so
   every token re-streams them: 197 × 147 KB / 64 B ≈ 454k misses (measured 482k). At RAM_LATENCY = 0 this
   costs only 2% of B0 cycles but the same 17M stall cycles will be a much larger share after X2.
4. **Softmax is divider-bound**: one 64-bit division per probability; 46% of softmax cycles are divider-busy.
   Negligible in B0 (1.4% of Block0) but grows in share after the GEMMs are accelerated. Software fix:
   one reciprocal per row, then multiply.

### 9.1 What the X2 inner loop will look like on Wally

Current X2 code (from `block0_bench.c`, GCC -O2):

```
loop: ld   a2,0(a4)
      ld   a1,0(a3)
      xqmac8 a5,a2,a1     # uses a1 the cycle after the load  -> 1 load-use stall
      addi a4,a4,8
      sext.w a5,a5        # 2 instructions after xqmac8 -> forwarded from W, no stall
      addi a3,a3,8
      bne  a4,a0,loop
```

Expected: 7 instructions + 1 load-use stall = **8 cycles per 8 MACs** (vs 8 cycles per 1 MAC in B0).
Software scheduling (load one iteration ahead, unroll, keep the accumulator in 64 bits to drop `sext.w`)
should reach ~4–5 cycles per `xqmac8` without any further hardware.
