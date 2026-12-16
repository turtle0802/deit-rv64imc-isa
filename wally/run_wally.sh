#!/usr/bin/env bash
# run_wally.sh - build a bare-metal benchmark with the project's crt0/link.ld and run it on CV-Wally.
#
# Usage (from the repo root, after `source wally/env.sh`):
#   wally/run_wally.sh wally/dot8_perf.c                       # default config rv64imc_nn
#   CONFIG=rv64gc wally/run_wally.sh wally/dot8_perf.c         # stock config
#   EXTRA="-DN=192 -DROWS=4" wally/run_wally.sh wally/dot8_perf.c
#
# Unmodified project benchmarks: WRAP=1 brackets main() with hardware-counter reads.
#   WRAP=1 SRCS=src/generated/fc2_data.c wally/run_wally.sh src/fc2_baremetal_bench.c
#   WRAP=1 SRCS=src/generated/block0_data.c EXTRA="-DUSE_X2=0 -DVERIFY=0" NAME=block0_b0 \
#       wally/run_wally.sh src/block0_bench.c
set -euo pipefail

SRC=${1:?usage: run_wally.sh <main.c>}
CONFIG=${CONFIG:-rv64imc_nn}
SIM=${SIM:-verilator}
EXTRA=${EXTRA:-}
SRCS=${SRCS:-}
WRAP=${WRAP:-0}
NAME=${RUN_NAME:-$(basename "${SRC%.c}")}
OUT=build/wally
mkdir -p "$OUT"
ELF="$OUT/$NAME.elf"

CFLAGS=(-march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany -msmall-data-limit=0
        -O2 -ffreestanding -fno-builtin -nostdlib -nostartfiles
        -fno-tree-loop-distribute-patterns -DWALLY -Isrc -Iwally)

MAIN_SRC=("$SRC")
WRAP_SRC=()
if [ "$WRAP" = "1" ]; then
    # Only the benchmark's own file gets main renamed (crt0.S must still call the wrapper's main).
    riscv64-unknown-elf-gcc "${CFLAGS[@]}" $EXTRA -Dmain=bench_main -c "$SRC" -o "$OUT/$NAME.bench.o"
    MAIN_SRC=("$OUT/$NAME.bench.o")
    WRAP_SRC=("-DBENCH_NAME=\"$NAME\"" wally/perf_wrap.c)
fi

riscv64-unknown-elf-gcc "${CFLAGS[@]}" $EXTRA \
    -Wl,-T,baremetal/link.ld -Wl,--no-warn-rwx-segments \
    baremetal/crt0.S "${MAIN_SRC[@]}" $SRCS "${WRAP_SRC[@]}" -o "$ELF"

riscv64-unknown-elf-objdump -d "$ELF" > "$OUT/$NAME.objdump"

# Fail fast if the compiler emitted floating-point instructions
if grep -qE '\b(fadd|fsub|fmul|fdiv|fsqrt|flw|fld|fsw|fsd)\b' "$OUT/$NAME.objdump"; then
    echo "error: floating-point instruction found in $ELF" >&2
    exit 1
fi

wsim --sim "$SIM" "$CONFIG" --elf "$ELF" 2>&1 | tee "$OUT/$NAME.$CONFIG.log"
