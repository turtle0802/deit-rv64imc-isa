# Final Presentation Outline (≈15 min, 14 slides)

Story: **measure → propose → implement → evaluate**, repeated: B0 → X1/X2 → (re-profile) → X2-opt → X3/X4 → next bottleneck.
Every number below is in `results/wally/summary.md`, `results/ext/spike_profile.md` or the report.

| # | Slide | Content | Visual |
|---|---|---|---|
| 1 | Title | Packed INT8 MAC, Requantization, Post-Increment Loads and Hardware Loops for Quantized DeiT-Tiny on RV64IMC | — |
| 2 | Goal and result | Complete DeiT-Tiny block (102 M MACs), W8A8, bare-metal RV64IMC on CV-Wally RTL. **6.07× (X2) → 10.80× (X4)**, all bit-exact | One big number + B0→X4 bar |
| 3 | Workload | DeiT-Tiny block: QKV, QKᵀ, softmax, AV, proj, LN, FC1, GELU, FC2; symmetric W8A8, Q31 requant, integer LN/softmax/GELU | Block diagram |
| 4 | Baseline bottlenecks | Spike: 7.26 instr/MAC (`lb lb addi addi mulw addw bne`). RTL: CPI 1.175, MDU-dependency stall 11.8%. Top 3: scalar mul + its stall, byte loads, address/loop overhead | Table I + B0 bar of Fig. 3 |
| 5 | ISA design | `xqmac8` (8×INT8 → INT32 acc in rd), `xrequant` (Q31, round, sat); encodings; why rd as accumulator, why 32-bit | Table II (top rows) |
| 6 | RTL design | Inside MDU (E products / M sum, like mul.sv), 3rd read port, 3rd forwarding path, hazard on rd, xrequant reuses multiplier, counters hpm25–27 | Fig. 1 |
| 7 | Verification | Spike ≡ C reference ≡ RTL; 8,000 random + directed + hazard; 3 injected bugs caught; Block0 bit-exact on RTL | Table III |
| 8 | Results X1/X2 | dot8 8.7×, FC1 7.4×, FC2 7.8×, Block0 6.07×; xrequant = 9 instr/output; why cycles < instructions (load-use + D$) | Tables VIII, VII |
| 9 | New bottleneck | X2 loop `ld ld xqmac8 addi sext.w addi bne`: xqmac8 is only 12% of instructions; addi 27%, branch 14% | Fig. 2 (X2 bar) |
| 10 | Fair baseline: X2-opt | Software alone gives 1.41× (removes 13.7 M load-use stall cycles); new instructions are measured against this | Table V |
| 11 | Extension design | `ld.pi`: 2nd write port, W-stage forwarding; `lp.setup`: fetch-stage loop-back, LoopBack bit to Execute check, restrictions | Small pipeline sketch |
| 12 | Extension results | X3 1.17×, X4 1.08×, 10.80× over B0; 6 injected bugs caught; per-operator: GEMMs 13–18×, softmax only 4× | Table IX + Fig. 4 |
| 13 | Hardware cost + memory | Area/Fmax per config, speedup/area; memory-latency sweep: at a 75-cycle miss, D$ = 62% of X4 cycles, X2→X4 1.78×→1.36×, B0→X4 10.80×→5.52× | Table X + Fig. 5 |
| 14 | Next bottleneck + conclusion | Operand loads (0.27/MAC) → register blocking / fused load-MAC; D$ → stream buffer/tiling; softmax divider → reciprocal | Fig. 3 X4 bar |

Likely questions to prepare:
- Why not a dedicated accumulator register? (third read port vs architectural state; Spike semantics)
- Why put the adder tree in Memory? (E already holds the 63×63 multiplier; dependent xqmac8 never back-to-back in compiled code; counter shows 1.1 M MDU stalls)
- Is X2-opt fair? (same hardware, same compiler; it is the baseline that makes X3/X4 gains honest)
- What happens on a trap inside a hardware loop? (not supported: documented restriction; GEMM bodies have no trapping instructions)
- Why is the cycle speedup lower than the instruction reduction? (load-use + D$ stalls, Table VII)
- Why does softmax not speed up? (one 64-bit division per probability; divider busy 7.0 M cycles)
