# DeiT-Tiny accuracy, 3925 images from `imagenette2-320/val` (1000-way), calibration 64 images from `imagenette2-320/train`

Command: `python3 scripts/eval_accuracy.py --val ~/imagenette2-320/val --calib ~/imagenette2-320/train`
(torch CPU, timm `deit_tiny_patch16_224` pretrained weights). Standard error of a top-1 value ≈ 0.7 pp.

| Config | Top-1 % | Top-5 % | Δ top-1 vs FP32 | Top-1 agreement with FP32 % |
|---|---:|---:|---:|---:|
| fp32 (FP32 reference) | 75.87 | 94.70 | +0.00 | 100.00 |
| w8 (INT8 weights only) | 75.97 | 94.65 | +0.10 | 99.13 |
| w8a8_static (W8A8, static per-tensor scales (deployable)) | 73.96 | 93.58 | -1.91 | 88.76 |
| w8a8_dynamic (W8A8, per-image scales (as the Block0 export)) | 75.69 | 93.99 | -0.18 | 89.55 |
| block0_static (W8A8 static in block 0 only (the RTL-verified scope)) | 75.87 | 94.29 | +0.00 | 94.04 |
