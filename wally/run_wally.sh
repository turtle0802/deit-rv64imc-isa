#!/usr/bin/env bash
# run_wally.sh - build a bare-metal benchmark with the project's crt0/link.ld and run it on CV-Wally.
#
# Usage (from the repo root, after `source ~/cvw/setup.sh`):
#   wally/run_wally.sh wally/dot8_perf.c                 # default config rv64imc_nn
#   CONFIG=rv64gc wally/run_wally.sh wally/dot8_perf.c   # stock config
#   EXTRA="-DN=192 -DROWS=4" wally/run_wally.sh wally/dot8_perf.c
#   SRCS="src/generated/fc2_data.c" wally/run_wally.sh src/fc2_wally_bench.c
set -euo pipefail

SRC=${1:?usage: run_wally.sh <main.c>}
CONFIG=${CONFIG:-rv64imc_nn}
SIM=${SIM:-verilator}
EXTRA=${EXTRA:-}
SRCS=${SRCS:-}
OUT=build/wally
mkdir -p "$OUT"
NAME=$(basename "${SRC%.c}")
ELF="$OUT/$NAME.elf"

riscv64-unknown-elf-gcc \
    -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany -msmall-data-limit=0 \
    -O2 -ffreestanding -fno-builtin -nostdlib -nostartfiles \
    -fno-tree-loop-distribute-patterns \
    -DWALLY -Isrc -Iwally $EXTRA \
    -Wl,-T,baremetal/link.ld \
    baremetal/crt0.S "$SRC" $SRCS -o "$ELF"

riscv64-unknown-elf-objdump -d "$ELF" > "$OUT/$NAME.objdump"

# Fail fast if the compiler emitted floating-point instructions
if grep -qE '\b(fadd|fsub|fmul|fdiv|fsqrt|flw|fld|fsw|fsd)\b' "$OUT/$NAME.objdump"; then
    echo "error: floating-point instruction found in $ELF" >&2
    exit 1
fi

wsim --sim "$SIM" "$CONFIG" --elf "$ELF" 2>&1 | tee "$OUT/$NAME.$CONFIG.log"
