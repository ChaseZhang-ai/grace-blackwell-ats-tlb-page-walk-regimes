#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -m) == aarch64 && $(getconf PAGESIZE) == 65536 ]] || {
  echo "Requires Grace Linux with 64 KiB pages" >&2
  exit 1
}
out=$(mktemp -d build/run-XXXXXXXX)
echo "Saving results in $out"
run() {
  echo "Running $1"
  "build/bin/$1" > "$out/$2.log" 2> "$out/$2.stderr"
  grep -qx "$3_DONE" "$out/$2.log" || { echo "Incomplete $1" >&2; exit 1; }
}
run pilot_ats_tlb round01_pilot PILOT
run diag_cliff round02_diag_cliff DIAG
run exp1_microarch_isolation round03_exp1_microarch EXP1
run exp1d_spatial_reuse round03_exp1d_spatial_reuse EXP1D
run exp2_multi_gpu_smmu_numa round04_exp2_multi_gpu_numa_zipf EXP2
run exp3_real_workloads round05_exp3_real_workloads EXP3
python3 analysis/check.py "$out"
python3 analysis/plot.py --data "$out" --out "$out/figures"
