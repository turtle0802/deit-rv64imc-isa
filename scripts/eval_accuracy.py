#!/usr/bin/env python3
"""Accuracy of the W8A8 DeiT-Tiny scheme versus FP32.

Emulates, in PyTorch, the integer pipeline used on RV64IMC/CV-Wally for every
Transformer block:
  * INT8 weights, symmetric per output channel
  * INT8 activations, symmetric per tensor, at every tensor the C code stores
    as INT8: block input, LN1/LN2 outputs, q/k/v, attention output, proj
    output, residual sums, FC1 output (GELU-LUT input), GELU output, FC2 output
  * softmax through the same 256-entry exp LUT over [-8, 0] (Q15 entries) with
    INT8 probabilities (scale 1/127), as reference/build_softmax0.py
  * GELU on an INT8 input (identical to a 256-entry LUT)
LayerNorm is computed in floating point on the INT8 input; the integer
LayerNorm (Q15) of the C code differs from it by rounding only. Patch
embedding, final norm and classifier head stay FP32 (outside the block).

Dataset: any ImageFolder whose class folders are ImageNet WordNet IDs, e.g.
Imagenette (10 ImageNet classes, public) or an ImageNet validation folder.
Predictions are 1000-way.

Usage:
  python3 scripts/eval_accuracy.py --val imagenette2-320/val --calib imagenette2-320/train
"""
import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import timm
from timm.data import resolve_data_config, create_transform
from torchvision.datasets import ImageFolder

QMAX = 127
CLIP_REAL = 8.0
LUT_SIZE = 256
EXP_MAX = 32767

# Imagenette classes (WordNet ID -> ImageNet-1k index)
IMAGENETTE = {
    "n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491,
    "n03028079": 497, "n03394916": 566, "n03417042": 569, "n03425413": 571,
    "n03445777": 574, "n03888257": 701,
}


class Quantizer:
    """Per-tensor symmetric INT8 fake quantization at named points.

    mode 'off'   : identity
    mode 'calib' : identity, records running max |x| per point
    mode 'static': quantize with calibrated scales
    mode 'dynamic': quantize with each image's own max |x| (per sample)
    """

    def __init__(self):
        self.mode = "off"
        self.amax = {}
        self.blocks = None  # None = all blocks, else set of block indices

    def active(self, b):
        return self.mode != "off" and (self.blocks is None or b in self.blocks)

    def __call__(self, x, name, b):
        if self.mode == "off" or (self.blocks is not None and b not in self.blocks):
            return x
        if self.mode == "calib":
            m = float(x.detach().abs().max())
            self.amax[name] = max(self.amax.get(name, 0.0), m)
            return x
        if self.mode == "static":
            s = max(self.amax[name], 1e-12) / QMAX
        else:  # dynamic, per sample
            s = x.detach().abs().flatten(1).amax(1).clamp_min(1e-12) / QMAX
            s = s.view(-1, *([1] * (x.dim() - 1)))
        return torch.clamp(torch.round(x / s), -QMAX, QMAX) * s


def lut_softmax(scores):
    """Softmax through the C code's exp LUT; INT8 probabilities."""
    d = scores.amax(-1, keepdim=True) - scores
    idx = torch.clamp(torch.round(d / CLIP_REAL * (LUT_SIZE - 1)), 0, LUT_SIZE - 1)
    e = torch.clamp(torch.round(torch.exp(-CLIP_REAL * idx / (LUT_SIZE - 1)) * EXP_MAX), 1, EXP_MAX)
    p = torch.floor((e * QMAX + torch.floor(e.sum(-1, keepdim=True) / 2)) / e.sum(-1, keepdim=True))
    return torch.clamp(p, 0, QMAX) / QMAX


def block_forward(blk, x, Q, b, int_softmax):
    pfx = f"b{b}."
    x = Q(x, pfx + "in", b)
    # attention
    h = Q(blk.norm1(x), pfx + "ln1", b)
    attn = blk.attn
    B, N, C = h.shape
    H = attn.num_heads
    qkv = attn.qkv(h).reshape(B, N, 3, H, C // H).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k, v = Q(q, pfx + "q", b), Q(k, pfx + "k", b), Q(v, pfx + "v", b)
    scores = (q @ k.transpose(-2, -1)) * attn.scale
    if int_softmax and Q.active(b):
        p = lut_softmax(scores)
    else:
        p = scores.softmax(-1)
    o = (p @ v).transpose(1, 2).reshape(B, N, C)
    o = Q(o, pfx + "attn_out", b)
    o = Q(attn.proj(o), pfx + "proj_out", b)
    x = Q(x + o, pfx + "res1", b)
    # MLP
    h = Q(blk.norm2(x), pfx + "ln2", b)
    h = Q(blk.mlp.fc1(h), pfx + "fc1_out", b)
    h = Q(blk.mlp.act(h), pfx + "gelu_out", b)
    h = Q(blk.mlp.fc2(h), pfx + "fc2_out", b)
    return Q(x + h, pfx + "res2", b)


def model_forward(model, img, Q, int_softmax):
    x = model.patch_embed(img)
    x = model._pos_embed(x)
    x = model.norm_pre(x)
    for b, blk in enumerate(model.blocks):
        x = block_forward(blk, x, Q, b, int_softmax)
    x = model.norm(x)
    return model.forward_head(x)


def quantize_weights(model, blocks):
    with torch.no_grad():
        for b, blk in enumerate(model.blocks):
            if blocks is not None and b not in blocks:
                continue
            for lin in (blk.attn.qkv, blk.attn.proj, blk.mlp.fc1, blk.mlp.fc2):
                w = lin.weight
                s = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / QMAX
                lin.weight.copy_(torch.clamp(torch.round(w / s), -QMAX, QMAX) * s)


def make_loader(folder, transform, n, bs, workers, seed):
    ds = ImageFolder(folder, transform=transform)
    wnids = ds.classes
    if all(w in IMAGENETTE for w in wnids):
        target_map = [IMAGENETTE[w] for w in wnids]
    elif len(wnids) == 1000:
        target_map = list(range(1000))  # ImageNet val in sorted-WNID folders
    else:
        raise SystemExit(f"unknown class folders in {folder}: {wnids[:5]} ...")
    idx = list(range(len(ds)))
    if n and n < len(idx):
        random.Random(seed).shuffle(idx)
        idx = sorted(idx[:n])
    sub = torch.utils.data.Subset(ds, idx)
    dl = torch.utils.data.DataLoader(sub, batch_size=bs, shuffle=False, num_workers=workers)
    return dl, torch.tensor(target_map), len(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--calib", required=True, help="folder for calibration images (e.g. the train split)")
    ap.add_argument("--n-val", type=int, default=0, help="limit validation images (0 = all)")
    ap.add_argument("--n-calib", type=int, default=64)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--out", default="results/accuracy")
    ap.add_argument("--random-weights", action="store_true", help="smoke test without downloading weights")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    base = timm.create_model("deit_tiny_patch16_224", pretrained=not args.random_weights).eval()
    cfg = resolve_data_config({}, model=base)
    transform = create_transform(**cfg)
    val_dl, tmap, n_val = make_loader(args.val, transform, args.n_val, args.bs, args.workers, 0)
    cal_dl, _, n_cal = make_loader(args.calib, transform, args.n_calib, args.bs, args.workers, 1)

    import copy
    configs = [
        # name, quantize weights, activation mode, blocks, LUT softmax, description
        ("fp32", False, "off", None, False, "FP32 reference"),
        ("w8", True, "off", None, False, "INT8 weights only"),
        ("w8a8_static", True, "static", None, True, "W8A8, static per-tensor scales (deployable)"),
        ("w8a8_dynamic", True, "dynamic", None, True, "W8A8, per-image scales (as the Block0 export)"),
        ("block0_static", True, "static", {0}, True, "W8A8 static in block 0 only (the RTL-verified scope)"),
    ]

    # calibration: FP32 activations of the calibration images, with INT8 weights
    calib_model = copy.deepcopy(base)
    quantize_weights(calib_model, None)
    Qc = Quantizer()
    Qc.mode = "calib"
    for img, _ in cal_dl:
        model_forward(calib_model, img, Qc, int_softmax=False)
    amax = dict(Qc.amax)

    results = []
    fp_pred = None
    for name, qw, amode, blocks, isoft, desc in configs:
        model = copy.deepcopy(base)
        if qw:
            quantize_weights(model, blocks)
        Q = Quantizer()
        Q.mode, Q.amax, Q.blocks = amode, amax, blocks
        top1 = top5 = agree = seen = 0
        preds = []
        t0 = time.time()
        for img, y in val_dl:
            logits = model_forward(model, img, Q, isoft)
            t = tmap[y]
            top = logits.topk(5, -1).indices
            top1 += int((top[:, 0] == t).sum())
            top5 += int((top == t[:, None]).any(1).sum())
            preds.append(top[:, 0])
            seen += len(y)
        preds = torch.cat(preds)
        if fp_pred is None:
            fp_pred = preds
        agree = int((preds == fp_pred).sum())
        r = dict(config=name, description=desc, images=seen,
                 top1=round(100 * top1 / seen, 2), top5=round(100 * top5 / seen, 2),
                 agree_fp32=round(100 * agree / seen, 2), seconds=round(time.time() - t0, 1))
        results.append(r)
        print(json.dumps(r), flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "accuracy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    fp = results[0]
    with open(out / "accuracy.md", "w") as f:
        f.write(f"# DeiT-Tiny accuracy, {n_val} images from `{args.val}` (1000-way), "
                f"calibration {n_cal} images from `{args.calib}`\n\n")
        f.write("| Config | Top-1 % | Top-5 % | Δ top-1 vs FP32 | Top-1 agreement with FP32 % |\n|---|---:|---:|---:|---:|\n")
        for r in results:
            f.write(f"| {r['config']} ({r['description']}) | {r['top1']:.2f} | {r['top5']:.2f} | "
                    f"{r['top1'] - fp['top1']:+.2f} | {r['agree_fp32']:.2f} |\n")
    print(f"wrote {out/'accuracy.csv'} and {out/'accuracy.md'}")


if __name__ == "__main__":
    main()
