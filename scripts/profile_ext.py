#!/usr/bin/env python3
"""profile_ext.py - Spike dynamic-instruction profile of Block0 for X2 / X2-opt / X3 / X4.

Builds each variant, runs the patched Spike with a PC histogram (-g), joins it with the
disassembly and classifies every executed instruction, decoding custom .insn words.

Usage:  python3 scripts/profile_ext.py [--spike /path/to/spike]
Output: results/ext/spike_profile.md and results/ext/spike_profile.csv
"""
import argparse
import collections
import csv
import os
import re
import subprocess

MACS = 102_049_152
VARIANTS = [  # name, defines
    ("X2", "-DUSE_X2=1"),
    ("X2-opt", "-DUSE_X2=1 -DDOT_EXT=20"),
    ("X3 (+ld.pi)", "-DUSE_X2=1 -DDOT_EXT=3"),
    ("X4 (+ld.pi +lp.setup)", "-DUSE_X2=1 -DDOT_EXT=4"),
]
CFLAGS = ("-march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany -msmall-data-limit=0 -O2 -ffreestanding "
          "-fno-builtin -nostdlib -nostartfiles -fno-tree-loop-distribute-patterns -Isrc "
          "-Wl,-T,baremetal/link.ld -Wl,--no-warn-rwx-segments")

LOADS = {"lb", "lbu", "lh", "lhu", "lw", "lwu", "ld", "c.ld", "c.lw", "c.ldsp", "c.lwsp"}
STORES = {"sb", "sh", "sw", "sd", "c.sd", "c.sw", "c.sdsp", "c.swsp"}
MULS = {"mul", "mulw", "mulh", "mulhu", "mulhsu"}
DIVS = {"div", "divu", "divw", "divuw", "rem", "remu", "remw", "remuw"}
BRANCHES = {"beq", "bne", "blt", "bge", "bltu", "bgeu", "beqz", "bnez", "bltz", "bgez", "bgtz", "blez",
            "c.beqz", "c.bnez", "j", "jr", "jal", "jalr", "ret", "c.j", "c.jr", "c.jal", "c.jalr"}
ADDI = {"addi", "c.addi", "addiw", "c.addiw", "c.addi16sp", "c.addi4spn"}


def classify(mnem, word):
    if mnem == ".insn":
        op, f3 = word & 0x7F, (word >> 12) & 7
        if op == 0x0B:
            return {0: "xqmac8", 1: "xrequant"}.get(f3, "custom?")
        if op == 0x2B:
            return {3: "ld.pi", 0: "lp.setup"}.get(f3, "custom?")
        return "custom?"
    if mnem in LOADS:
        return "load"
    if mnem in STORES:
        return "store"
    if mnem in MULS:
        return "mul"
    if mnem in DIVS:
        return "div"
    if mnem in BRANCHES:
        return "branch/jump"
    if mnem in ADDI:
        return "addi"
    return "other ALU"


def profile(spike, name, defines):
    tag = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    elf = f"build/ext/block0_{tag}.elf"
    os.makedirs("build/ext", exist_ok=True)
    subprocess.run(f"riscv64-unknown-elf-gcc {CFLAGS} {defines} -DVERIFY=0 baremetal/crt0.S "
                   f"src/block0_bench.c src/generated/block0_data.c -o {elf}", shell=True, check=True)
    hist = subprocess.run([spike, "--isa=rv64imc", "-g", elf], capture_output=True, text=True)
    if hist.returncode != 0:
        raise SystemExit(f"{name}: spike exit {hist.returncode}")
    counts = {}
    for line in hist.stderr.splitlines():
        m = re.match(r"^([0-9a-f]+)\s+(\d+)$", line.strip())
        if m:
            counts[int(m.group(1), 16)] = int(m.group(2))
    dis = subprocess.run(["riscv64-unknown-elf-objdump", "-d", elf], capture_output=True, text=True).stdout
    insn = {}
    for line in dis.splitlines():
        m = re.match(r"^\s*([0-9a-f]+):\s+([0-9a-f]+)\s+(\S+)", line)
        if m:
            insn[int(m.group(1), 16)] = (m.group(3), int(m.group(2), 16))
    mix = collections.Counter()
    for pc, n in counts.items():
        mnem, word = insn.get(pc, ("?", 0))
        mix[classify(mnem, word)] += n
    text = subprocess.run(["riscv64-unknown-elf-size", "-A", elf], capture_output=True, text=True).stdout
    tsize = int(re.search(r"^\.text\s+(\d+)", text, re.M).group(1))
    return sum(counts.values()), mix, tsize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spike", default=os.path.expanduser("~/riscv/install/bin/spike"))
    args = ap.parse_args()
    os.makedirs("results/ext", exist_ok=True)
    rows = []
    for name, d in VARIANTS:
        total, mix, tsize = profile(args.spike, name, d)
        rows.append((name, total, mix, tsize))
        print(f"{name:24s} {total:>12,}")

    cats = ["load", "ld.pi", "store", "addi", "other ALU", "mul", "div", "branch/jump", "xqmac8", "xrequant", "lp.setup"]
    with open("results/ext/spike_profile.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "instructions", "text_bytes"] + cats)
        for name, total, mix, tsize in rows:
            w.writerow([name, total, tsize] + [mix.get(c, 0) for c in cats])

    base = rows[0][1]
    out = ["# Block0 dynamic instruction profile on Spike (whole program, VERIFY=0)\n",
           "| Variant | Instructions | vs X2 | MAC / instr | Loads / MAC | .text bytes |",
           "|---|---:|---:|---:|---:|---:|"]
    for name, total, mix, tsize in rows:
        loads = mix.get("load", 0) + mix.get("ld.pi", 0)
        out.append(f"| {name} | {total:,} | {base / total:.2f}× | {MACS / total:.3f} | {loads / MACS:.4f} | {tsize:,} |")
    out += ["", "Instruction mix (share of all executed instructions):", "",
            "| Class | " + " | ".join(r[0] for r in rows) + " |", "|---|" + "---:|" * len(rows)]
    for c in cats:
        out.append(f"| {c} | " + " | ".join(f"{r[2].get(c, 0):,} ({100 * r[2].get(c, 0) / r[1]:.1f}%)" for r in rows) + " |")
    open("results/ext/spike_profile.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
