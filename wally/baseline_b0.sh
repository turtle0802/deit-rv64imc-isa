#!/usr/bin/env bash
# baseline_b0.sh - run every B0/B1 benchmark on stock CV-Wally (rv64imc_nn) and collect counters.
#
# Usage (repo root, after `source wally/env.sh`):
#   wally/baseline_b0.sh              # all kernels (Block0 B0 alone takes ~1 hour)
#   wally/baseline_b0.sh fc2_b0 qkv_b0
# Output: results/wally/<name>.log and results/wally/baseline_b0.csv
set -uo pipefail

# name | main source | data source | extra defines
BENCHES=(
  "fc1_b0|src/fc1_baremetal_bench.c|src/generated/fc1_data.c|"
  "fc1_b1|src/fc1_b1_bench.c|src/generated/fc1_data.c|"
  "fc2_b0|src/fc2_baremetal_bench.c|src/generated/fc2_data.c|"
  "fc2_b1|src/fc2_b1_bench.c|src/generated/fc2_data.c|"
  "qkv_b0|src/qkv_b0_bench.c|src/generated/qkv_data.c|"
  "qkt_b0|src/qkt_b0_bench.c|src/generated/qkt_data.c|"
  "av0_b0|src/av0_b0_bench.c|src/generated/av0_data.c|"
  "softmax0|src/softmax0_bench.c|src/generated/qkt_data.c src/generated/softmax0_data.c|"
  "block0_b0|src/block0_bench.c|src/generated/block0_data.c|-DUSE_X2=0 -DVERIFY=0"
)

RES=results/wally
mkdir -p "$RES"
CSV=$RES/baseline_b0.csv
FIELDS="cycles instret load_stall store_stall branch bp_wrong dc_access dc_miss dc_stall ic_miss ic_stall div_busy"
[ -f "$CSV" ] || echo "name,status,${FIELDS// /,}" > "$CSV"

for entry in "${BENCHES[@]}"; do
  IFS='|' read -r name src data extra <<< "$entry"
  if [ $# -gt 0 ] && [[ ! " $* " == *" $name "* ]]; then continue; fi

  echo "=== $name  ($(date +%H:%M:%S))"
  start=$(date +%s)
  WRAP=1 NAME=$name SRCS=$data EXTRA="$extra" wally/run_wally.sh "$src" > "$RES/$name.log" 2>&1
  status=$(grep -q "succeeded" "$RES/$name.log" && echo pass || echo FAIL)

  row="$name,$status"
  for f in $FIELDS; do
    v=$(awk -v k="$f" '$1==k {print $2; exit}' "$RES/$name.log")
    row="$row,${v:-}"
  done
  sed -i "/^$name,/d" "$CSV"
  echo "$row" >> "$CSV"
  echo "    $status  $(( $(date +%s) - start ))s  $row"
done

echo
(command -v column >/dev/null && column -s, -t < "$CSV") || cat "$CSV"
