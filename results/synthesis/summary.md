# Synthesis results (SAED32 RVT, Design Compiler Y-2026.03-SP2, NTHUCAD ic57)

Flow: `make synth DESIGN=wallypipelinedcore CONFIG=<cfg> TECH=saed32psyn FREQ=300 USESRAM=1 MAXOPT=0 SAIFPOWER=0`
(topographical mode, hierarchy preserved, course `synth.tcl`, 600 SRAM macros for caches and predictor tables).
Runs: B0 `..._syn_sram_rv64imc_nn_orig_saed32psynnm_300_MHz_2026-12-17-16-07__9982a6eae`,
X4 `..._syn_sram_rv64imc_nn_x4_orig_saed32psynnm_300_MHz_2026-12-17-16-09__9982a6eae`.

## Area (µm²)

| | B0 | X4 | Δ |
|---|---:|---:|---:|
| Combinational | 245,979.4 | 259,482.3 | +13,502.9 |
| Noncombinational | 78,568.1 | 81,179.7 | +2,611.6 |
| **Core logic** | **324,547.5** | **340,662.0** | **+16,114.5 (+4.97%)** |
| SRAM macros | 3,046,655.3 | 3,046,655.3 | 0 |
| Total cell area | 3,371,202.8 | 3,387,317.3 | +0.48% |

| Module | B0 | X4 | Δ |
|---|---:|---:|---:|
| mdu (total) | 49,873.7 | 57,440.6 | +7,566.9 |
| mdu/xqmac8 | – | 5,934.5 | +5,934.5 |
| mdu/xrequant | – | 711.9 | +711.9 |
| mdu (local muxes) | 572.1 | 1,389.7 | +817.6 |
| mdu/mul | 32,277.8 | 32,094.3 | −183.5 |
| mdu/div | 16,242.3 | 16,299.8 | +57.4 |
| ieu (total) | 49,802.3 | 54,710.6 | +4,908.3 |
| ieu/dp/regf | 31,055.6 | 32,943.4 | +1,887.8 |
| ieu/dp/alu | 6,084.7 | 6,210.8 | +126.1 |
| ieu/c | 1,718.3 | 2,148.3 | +430.0 |
| ifu/hwloop | – | 3,677.7 | +3,677.7 |
| priv/csr/counters (HPM) | 72,059.5 | 71,741.3 | −318.2 |

Speedup per core-logic area (X4 vs B0): 10.80 / 1.0497 = **10.29×**; per total area: 10.75×.

## Timing

Absolute delays are not meaningful: without a floorplan DC uses the 4000000 wire-load model on top-level nets
("Wire Load Model Mode: enclosed") and charges the stall/flush nets as fanout-1000 nets (TIM-134), so single
inverters on them show 3–11 ns. No Fmax is claimed; paths are compared under the same model.
Scripts: `wally/synth/path_timing.tcl`, `wally/synth/estage_timing.tcl` (run with `setenv TECH saed32psyn`,
`setenv RUN runs/<dir>`, `dc_shell-xg-t -64bit -topographical_mode -f <script> < /dev/null`).
They exclude SRAM-macro pins and the hazard unit (`set_false_path -through hzu/*`).

| Path (data arrival, ns) | B0 | X4 |
|---|---:|---:|
| Critical (synthesis report): `controlregW` → branch compare → BPWrongE → StallM → DivBusyE → FlushM → gshare → next PC → I$ ValidBits | 47.66 (slack −44.35) | 45.10 (slack −41.80) |
| E: forwarded operand → 64-bit mul PP regs | 12.54 (from `Rs2EReg`) | 13.36 (from `PostIncWReg`) |
| E: forwarded operand → xqmac8 product regs | – | 7.79 |
| M: mul PP → (xrequant) → MDUResultW | 4.64 | 6.12 |
| M: xqmac8 product regs → adder tree → MDUResultW | – | 4.50 |
| hwloop LoopBackE → PCCorrectE → next PC → I$ | – | 21.12 |

Findings: the critical path is the same control loop in both designs and contains no new logic. xqmac8 is
shorter than the existing multiplier in both stages. xrequant lengthens the MDU M-stage result path by 1.5 ns
(+32%); the ld.pi Writeback forwarding compare lengthens the E-stage operand path by 0.8 ns (+6.5%).

The MAXOPT=1 (flattened) runs of B0, X1–X4 and the earlier non-topographical `TECH=saed32` runs are not used:
area of the flattened runs cannot be attributed to modules, and the non-topographical runs gave
inconsistent area (X2 < X1).

## Fmax (second run, `set high_fanout_net_threshold 0` added before `set_max_fanout` in synth.tcl)

Runs `..._2026-12-17-17-08__9982a6eae` (B0, X4), same flow otherwise.

| | B0 | X4 |
|---|---:|---:|
| Core logic (µm²) | 334,291.9 | 352,347.3 (+5.4%) |
| Total cell area (µm²) | 3,380,947.2 | 3,399,002.6 (+0.53%) |
| WNS @300 MHz, topographical (ns) | −42.71 | −46.43 |
| Fmax lower bound = 1/(T−WNS) | 21.7 MHz | 20.1 MHz |
| Slack @300 MHz, zero interconnect (`zero_wire.tcl`) | +0.36 | +0.25 |
| Fmax gate level | 336 MHz | 324 MHz (−3.6%) |
| Gate-level critical path | Spill FSM → HPM counter | Rs1E → 4:1 forwarding → divider xreg |

Diagnosis (`slew_check.tcl`): on the topographical critical path the large delays are net delays at cell
input pins (10.46 ns into `ieu/dp/srcamux/U280/A`, 10.73 ns into `ifu/bpred.bpred/U748/A`); the cells have
0.02–0.03 ns input transitions and 11–16 fF loads, and only two negligible max_transition violations exist.
The virtual placement spreads the logic around 600 unfloorplanned SRAM macros (3.0 mm²) and estimates a few
millimetre-long unbuffered nets. The lower bound therefore reflects macro placement, not the pipeline.
