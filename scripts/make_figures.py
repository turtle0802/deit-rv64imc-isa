#!/usr/bin/env python3
"""make_figures.py - report figures from the CV-Wally measurements.

Reads results/wally/bench.csv and the *_ph.log per-operator lines; writes PDFs to report/figures/.
Usage: python3 scripts/make_figures.py
"""
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = "results/wally"
OUT = "report/figures"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
COL = ["#2f5d8a", "#7aa6c2", "#d98c3f", "#b94a48", "#6a9a58", "#9a8fb5", "#c7c7c7"]

rows = {}
for _f in ("bench.csv", "bench_b.csv"):          # bench_b.csv: second parallel batch, if present
    if os.path.exists(os.path.join(RES, _f)):
        rows.update({r["name"]: r for r in csv.DictReader(open(os.path.join(RES, _f)))})


def v(name, field):
    s = rows[name].get(field, "")
    return int(s) if s else 0


# ---------------------------------------------------------------- Fig. 1: Block0 cycle breakdown
cfgs = [("B0", "block0_b0"), ("X2", "block0_x2"), ("X2-opt", "block0_x2opt"),
        ("X3", "block0_x3"), ("X4", "block0_x4")]
parts = [("Instructions", "instret"), ("Load-use stall", "load_stall"), ("MDU-dep. stall", "mdu_stall"),
         ("D$ miss stall", "dc_stall"), ("Divider busy", "div_busy")]
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.15), gridspec_kw={"width_ratios": [1, 4]})
for ax, sub in ((axes[0], cfgs[:1]), (axes[1], cfgs[1:])):
    x = range(len(sub))
    bottom = [0.0] * len(sub)
    for i, (label, f) in enumerate(parts):
        vals = [v(n, f) / 1e6 for _, n in sub]
        ax.bar(x, vals, 0.65, bottom=bottom, color=COL[i], label=label, linewidth=0)
        bottom = [b + w for b, w in zip(bottom, vals)]
    other = [v(n, "cycles") / 1e6 - b for (_, n), b in zip(sub, bottom)]
    ax.bar(x, other, 0.65, bottom=bottom, color=COL[6], label="Other", linewidth=0)
    for xi, (_, n) in zip(x, sub):
        ax.text(xi, v(n, "cycles") / 1e6 * 1.01, f"{v(n, 'cycles') / 1e6:.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(list(x))
    ax.set_xticklabels([c for c, _ in sub])
axes[0].set_ylabel("Mcycles")
axes[0].set_ylim(0, 1000)
axes[1].set_ylim(0, 165)
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, fontsize=6, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.0))
fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.84))
fig.savefig(os.path.join(OUT, "block0_breakdown.pdf"))
plt.close(fig)


# ---------------------------------------------------------------- Fig. 2: per-operator share
def phases(n):
    d = {}
    for line in open(os.path.join(RES, n + ".log")):
        m = re.match(r"\[phase\] (\S+) (\d+) (\d+)", line)
        if m and m.group(1) != "name":
            d[m.group(1)] = int(m.group(2))
    return d


groups = [("QKV", ["qkv"]), ("QK$^T$+softmax", ["qkt_softmax"]), ("AV", ["av"]), ("Proj", ["proj"]),
          ("FC1", ["fc1"]), ("FC2", ["fc2"]),
          ("Other", ["ln1", "vt_pad", "concat", "residual1", "ln2", "gelu", "residual2"])]
sel = [("B0", "block0_b0_ph"), ("X2", "block0_x2_ph"), ("X4", "block0_x4_ph")]
fig, ax = plt.subplots(figsize=(3.5, 1.55))
for row, (label, n) in enumerate(sel):
    ph = phases(n)
    tot = sum(ph.values())
    left = 0.0
    for i, (g, keys) in enumerate(groups):
        share = 100 * sum(ph.get(k, 0) for k in keys) / tot
        ax.barh(row, share, left=left, color=COL[i], height=0.6, label=g if row == 0 else None, linewidth=0)
        if share > 6:
            ax.text(left + share / 2, row, f"{share:.0f}", ha="center", va="center", fontsize=6, color="white")
        left += share
    ax.text(101, row, f"{tot / 1e6:.0f} M", va="center", fontsize=6)
ax.set_yticks(range(len(sel)))
ax.set_yticklabels([s for s, _ in sel])
ax.invert_yaxis()
ax.set_xlim(0, 112)
ax.set_xlabel("Share of Block0 cycles (%)")
ax.legend(fontsize=6, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.0))
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, "operator_share.pdf"))
plt.close(fig)

# ---------------------------------------------------------------- Fig. 3: memory latency sensitivity
lat_rows = {"X2": [("block0_x2", 0), ("block0_x2_lat4", 4), ("block0_x2_lat8", 8)],
            "X4": [("block0_x4", 0), ("block0_x4_lat4", 4), ("block0_x4_lat8", 8)]}
if all(n in rows for series in lat_rows.values() for n, _ in series):
    fig, ax = plt.subplots(figsize=(3.5, 1.6))
    for i, (label, series) in enumerate(lat_rows.items()):
        lats = [l for _, l in series]
        cyc = [v(n, "cycles") / 1e6 for n, _ in series]
        dcs = [v(n, "dc_stall") / 1e6 for n, _ in series]
        ax.plot(lats, cyc, "o-", color=COL[2 * i], label=f"{label} total", ms=3)
        ax.plot(lats, dcs, "s--", color=COL[2 * i + 1], label=f"{label} D\\$ stall", ms=3)
    ax.set_xlabel("RAM_LATENCY (cycles per 8-byte bus beat)")
    ax.set_ylabel("Mcycles")
    ax.set_xticks([0, 4, 8])
    ax.legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "mem_latency.pdf"))
    plt.close(fig)

print("figures written to", OUT, sorted(os.listdir(OUT)))

# ---------------------------------------------------------------- Fig. 4: Spike instruction mix X2 -> X4
prof = list(csv.DictReader(open("results/ext/spike_profile.csv")))
classes = [("load", ["load"]), ("ld.pi", ["ld.pi"]), ("addi", ["addi"]), ("branch/jump", ["branch/jump"]),
           ("xqmac8", ["xqmac8"]), ("other", ["store", "other ALU", "mul", "div", "xrequant", "lp.setup"])]
names = ["X2", "X2-opt", "X3", "X4"]
fig, ax = plt.subplots(figsize=(3.5, 1.65))
bottom = [0.0] * len(prof)
for i, (label, keys) in enumerate(classes):
    vals = [sum(int(r[k]) for k in keys) / 1e6 for r in prof]
    ax.bar(range(len(prof)), vals, 0.62, bottom=bottom, color=COL[i], label=label, linewidth=0)
    bottom = [b + w for b, w in zip(bottom, vals)]
for xi, r in enumerate(prof):
    ax.text(xi, int(r["instructions"]) / 1e6 + 1.5, f"{int(r['instructions']) / 1e6:.1f}", ha="center", fontsize=6.5)
ax.set_xticks(range(len(prof)))
ax.set_xticklabels(names)
ax.set_ylabel("M instructions")
ax.set_ylim(0, 125)
ax.legend(fontsize=6, frameon=False, ncol=3, loc="upper right")
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, "insn_mix.pdf"))
plt.close(fig)
print("insn_mix.pdf written")
