#!/usr/bin/env bash
set -euo pipefail

# Each experiment is deliberately run exactly once with the VoxDet baseline
# seed.  Pass S0..S7, or "all" to execute the complete main matrix.
selection="${1:-all}"
seed=42
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root_dir}"

declare -A configs=(
  [S0]="configs/temporal_ablation/s0_single_frame.py"
  [S1]="configs/temporal_ablation/s1_unaligned_concat.py"
  [S2]="configs/temporal_ablation/s2_gmflow_cosine_fgfa.py"
  [S3]="configs/temporal_ablation/s3_bidirectional_2d_attention.py"
  [S4]="configs/temporal_ablation/s4_pose_3d_mean.py"
  [S5]="configs/temporal_ablation/s5_pose_3d_attention.py"
  [S6]="configs/temporal_ablation/s6_hybrid_2d_attention_3d_mean.py"
  [S7]="configs/temporal_ablation/s7_hybrid_attention.py"
)

run_one() {
  local name="$1"
  if [[ -z "${configs[${name}]+x}" ]]; then
    echo "Unknown ablation ${name}; expected S0..S7 or all" >&2
    exit 2
  fi
  python main.py \
    --config_path "${configs[${name}]}" \
    --log_folder "temporal-${name,,}-seed42" \
    --seed "${seed}" \
    --log_every_n_steps 100
}

if [[ "${selection}" == "all" ]]; then
  for name in S0 S1 S2 S3 S4 S5 S6 S7; do
    run_one "${name}"
  done
else
  run_one "${selection^^}"
fi
