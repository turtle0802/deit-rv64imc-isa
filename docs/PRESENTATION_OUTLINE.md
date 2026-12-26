# Presentation

The final presentation is `final_presentation.pptx` (13 slides, about 8 minutes). Each slide carries
English speaker notes with a Chinese translation. The numbers on the slides come from
`results/wally/summary.md`, `results/ext/spike_profile.md`, `results/synthesis/summary.md` and
`results/accuracy/accuracy.md`.

Per-extension effects on the slides are measured against the previous step: `ld.pi` cuts `addi` by 81%
(X2-opt → X3, 15.8 M → 3.1 M); `lp.setup` cuts branches by 74% (X3 → X4, 8.6 M → 2.2 M) and branch
mispredictions by 82% (466 k → 85 k).
