#!/usr/bin/env bash
# bench_all.sh - run benchmarks / verification programs on CV-Wally and collect hardware counters.
#
# Usage (repo root, after `source wally/env.sh`):
#   wally/bench_all.sh verify              # all *_verify programs (exit code 0 = matches golden data)
#   wally/bench_all.sh bench               # all benchmarks, B0 / B1 / X1 / X2
#   wally/bench_all.sh bench fc1_x2 qkv_x2 # selected entries
# Output: results/wally/<name>.log and results/wally/<set>.csv
#
# Config per entry: rv64imc_nn = B0 hardware, _x1 = + Xqmac8, _x2 = + Xrequant, _x3 = + ld.pi, _x4 = + lp.setup.
# Block0 kernels: DOT_EXT=20 X2-opt (software only), 3 uses ld.pi, 4 uses ld.pi + lp.setup (src/dot_ext.h).
set -uo pipefail

SET=${1:?usage: bench_all.sh verify|bench [names...]}
shift

G=src/generated
B0=rv64imc_nn; X1=rv64imc_nn_x1; X2=rv64imc_nn_x2; X3=rv64imc_nn_x3; X4=rv64imc_nn_x4
PH=-DWALLY_PHASES   # per-operator counters in block0_bench.c

# name | config | main source | data sources | extra defines
VERIFY=(
  "v_fc1_x1|$X1|src/fc1_xqmac8_verify.c|$G/fc1_data.c|"
  "v_fc2_x1|$X1|src/fc2_xqmac8_verify.c|$G/fc2_data.c|"
  "v_qkt_x1|$X1|src/qkt_x1_verify.c|$G/qkt_data.c|"
  "v_fc1_x2|$X2|src/fc1_x2_verify.c|$G/fc1_data.c|"
  "v_fc2_x2|$X2|src/fc2_x2_verify.c|$G/fc2_data.c|"
  "v_qkv_x2|$X2|src/qkv_x2_verify.c|$G/qkv_data.c|"
  "v_av0_x2|$X2|src/av0_x2_verify.c|$G/av0_data.c|"
  "v_proj0_x2|$X2|src/proj0_x2_verify.c|$G/proj0_data.c|"
  "v_mlp0_x2|$X2|src/mlp0_x2_verify.c|$G/fc1_data.c $G/fc2_data.c $G/mlp0_data.c|"
  "v_block0_x2|$X2|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DVERIFY=1"
  "v_xcustom|$X2|wally/tests/xcustom_test.c||"
  "v_xcustom_x4|$X4|wally/tests/xcustom_test.c||"
  "v_xext|$X4|wally/tests/xext_test.c||"
  "v_block0_x2opt|$X2|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DDOT_EXT=20 -DVERIFY=1"
  "v_block0_x3|$X3|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DDOT_EXT=3 -DVERIFY=1"
  "v_block0_x4|$X4|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DDOT_EXT=4 -DVERIFY=1"
)

BENCH=(
  "dot8_b0|$B0|wally/dot8_perf.c||-falign-loops=8"
  "dot8_x1|$X1|wally/dot8_perf.c||-falign-loops=8 -DUSE_XQMAC"
  "fc1_b0|$B0|src/fc1_baremetal_bench.c|$G/fc1_data.c|"
  "fc1_b1|$B0|src/fc1_b1_bench.c|$G/fc1_data.c|"
  "fc1_x1|$X1|src/fc1_xqmac8_bench.c|$G/fc1_data.c|"
  "fc1_x2|$X2|src/fc1_x2_bench.c|$G/fc1_data.c|"
  "fc2_b0|$B0|src/fc2_baremetal_bench.c|$G/fc2_data.c|"
  "fc2_b1|$B0|src/fc2_b1_bench.c|$G/fc2_data.c|"
  "fc2_x1|$X1|src/fc2_xqmac8_bench.c|$G/fc2_data.c|"
  "fc2_x2|$X2|src/fc2_x2_bench.c|$G/fc2_data.c|"
  "qkv_b0|$B0|src/qkv_b0_bench.c|$G/qkv_data.c|"
  "qkv_x2|$X2|src/qkv_x2_bench.c|$G/qkv_data.c|"
  "qkt_b0|$B0|src/qkt_b0_bench.c|$G/qkt_data.c|"
  "qkt_x1|$X1|src/qkt_x1_bench.c|$G/qkt_data.c|"
  "av0_b0|$B0|src/av0_b0_bench.c|$G/av0_data.c|"
  "av0_x2|$X2|src/av0_x2_bench.c|$G/av0_data.c|"
  "softmax0|$B0|src/softmax0_bench.c|$G/qkt_data.c $G/softmax0_data.c|"
  # complete Block0, same build flags as the Spike profiles (instruction counts comparable to Spike)
  "block0_b0|$B0|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=0 -DVERIFY=0"
  "block0_x2|$X2|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DVERIFY=0"
  "block0_x2opt|$X2|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DDOT_EXT=20 -DVERIFY=0"
  "block0_x3|$X3|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DDOT_EXT=3 -DVERIFY=0"
  "block0_x4|$X4|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DDOT_EXT=4 -DVERIFY=0"
  # same with counters read at every operator boundary (per-operator breakdown; code layout differs by <1%)
  # memory-latency sensitivity (RAM_LATENCY = 4 / 8 cycles per AHB beat)
  "block0_x2_lat4|rv64imc_nn_x2_lat4|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DVERIFY=0"
  "block0_x4_lat4|rv64imc_nn_x4_lat4|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DDOT_EXT=4 -DVERIFY=0"
  "block0_x2_lat8|rv64imc_nn_x2_lat8|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DVERIFY=0"
  "block0_x4_lat8|rv64imc_nn_x4_lat8|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DDOT_EXT=4 -DVERIFY=0"
  "block0_b0_lat8|rv64imc_nn_lat8|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=0 -DVERIFY=0"
  "block0_b0_ph|$B0|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=0 -DVERIFY=0 $PH"
  "block0_x2_ph|$X2|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DVERIFY=0 $PH"
  "block0_x2opt_ph|$X2|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DDOT_EXT=20 -DVERIFY=0 $PH"
  "block0_x3_ph|$X3|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DDOT_EXT=3 -DVERIFY=0 $PH"
  "block0_x4_ph|$X4|src/block0_bench.c|$G/block0_data.c|-DUSE_X2=1 -DDOT_EXT=4 -DVERIFY=0 $PH"
)

case "$SET" in
  verify) LIST=("${VERIFY[@]}") ;;
  bench)  LIST=("${BENCH[@]}") ;;
  *) echo "unknown set $SET" >&2; exit 1 ;;
esac

RES=results/wally
mkdir -p "$RES"
CSV=${CSV:-$RES/$SET.csv}
FIELDS="cycles instret load_stall store_stall branch bp_wrong dc_access dc_miss dc_stall ic_miss ic_stall div_busy custom0 custom1 mdu_stall ldpi lpsetup exit"
[ -f "$CSV" ] || echo "name,config,status,${FIELDS// /,}" > "$CSV"

for entry in "${LIST[@]}"; do
  IFS='|' read -r name config src data extra <<< "$entry"
  if [ $# -gt 0 ] && [[ ! " $* " == *" $name "* ]]; then continue; fi

  echo "=== $name on $config  ($(date +%H:%M:%S))"
  start=$(date +%s)
  # programs that already print their own counters (dot8_perf, xcustom_test) are not wrapped
  wrap=1; case "$src" in wally/*) wrap=0 ;; esac
  CONFIG=$config WRAP=$wrap NAME=$name SRCS="$data" EXTRA="$extra" wally/run_wally.sh "$src" > "$RES/$name.log" 2>&1
  status=$(grep -q "succeeded" "$RES/$name.log" && echo pass || echo FAIL)

  row="$name,$config,$status"
  for f in $FIELDS; do
    v=$(awk -v k="$f" '$1==k {print $2; exit}' "$RES/$name.log")
    row="$row,${v:-}"
  done
  sed -i "/^$name,/d" "$CSV"
  echo "$row" >> "$CSV"
  echo "    $status  $(( $(date +%s) - start ))s"
done

echo
(command -v column >/dev/null && column -s, -t < "$CSV") || cat "$CSV"
