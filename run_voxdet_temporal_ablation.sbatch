#!/bin/bash
#SBATCH -J voxdet_temporal
#SBATCH -o /dss/dssfs05/pn39qo/pn39qo-dss-0001/di97fer/VoxDet/slurm_logs/temporal_%A_%a.out
#SBATCH -e /dss/dssfs05/pn39qo/pn39qo-dss-0001/di97fer/VoxDet/slurm_logs/temporal_%A_%a.err
#SBATCH -p mcml-hgx-a100-80x4
#SBATCH --qos=mcml
#SBATCH --gres=gpu:2
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
#SBATCH --array=0-7%2

set -euo pipefail

TEMPORAL_WORKSPACE=${TEMPORAL_WORKSPACE:-${SLURM_SUBMIT_DIR:-}}
TEMPORAL_CONDA_ROOT=/dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/miniconda3
TEMPORAL_TASK_ID=${SLURM_ARRAY_TASK_ID:-${TEMPORAL_VARIANT_INDEX:-}}
TEMPORAL_SEED=42
TEMPORAL_OUTPUT_ROOT=${TEMPORAL_OUTPUT_ROOT:-${TEMPORAL_WORKSPACE}}
TEMPORAL_LOG_SUFFIX=${TEMPORAL_LOG_SUFFIX:-}
export TEMPORAL_OUTPUT_ROOT TEMPORAL_LOG_SUFFIX
if [[ -n "${TEMPORAL_MAX_STEPS:-}" ]]; then
    export TEMPORAL_MAX_STEPS
fi

if [[ -z "${TEMPORAL_WORKSPACE}" || ! -f "${TEMPORAL_WORKSPACE}/main.py" ]]; then
    echo "Submit this script from a VoxDet source root or export TEMPORAL_WORKSPACE" >&2
    exit 2
fi
if [[ -z "${TEMPORAL_TASK_ID}" || ! "${TEMPORAL_TASK_ID}" =~ ^[0-7]$ ]]; then
    echo "Expected an array index from 0 to 7, got: ${TEMPORAL_TASK_ID:-unset}" >&2
    exit 2
fi

TEMPORAL_VARIANT="S${TEMPORAL_TASK_ID}"
TEMPORAL_VARIANT_LOWER="s${TEMPORAL_TASK_ID}"
TEMPORAL_LOG_FOLDER=${TEMPORAL_OUTPUT_ROOT}/temporal-${TEMPORAL_VARIANT_LOWER}-seed${TEMPORAL_SEED}${TEMPORAL_LOG_SUFFIX}

if [[ -e "${TEMPORAL_LOG_FOLDER}" ]] && \
   find "${TEMPORAL_LOG_FOLDER}" -mindepth 1 -print -quit | read -r; then
    if [[ "${TEMPORAL_ALLOW_EXISTING:-0}" != "1" ]]; then
        echo "Refusing to reuse non-empty output directory: ${TEMPORAL_LOG_FOLDER}" >&2
        exit 2
    fi
fi

mkdir -p \
    /dss/dssfs05/pn39qo/pn39qo-dss-0001/di97fer/VoxDet/slurm_logs \
    "${TEMPORAL_LOG_FOLDER}"

trap 'status=$?; if (( status != 0 )); then printf "exit_code=%s\njob_id=%s\narray_task_id=%s\n" "${status}" "${SLURM_JOB_ID:-unknown}" "${TEMPORAL_TASK_ID}" > "${TEMPORAL_LOG_FOLDER}/RUN_FAILED.txt"; fi' EXIT

set +u
source "${TEMPORAL_CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate voxdet
set -u
cd "${TEMPORAL_WORKSPACE}"

TEMPORAL_VISIBLE_GPUS=$(python -c 'import torch; print(torch.cuda.device_count())')
if [[ "${TEMPORAL_VISIBLE_GPUS}" != "2" ]]; then
    echo "Expected exactly 2 visible GPUs, found ${TEMPORAL_VISIBLE_GPUS}" >&2
    exit 2
fi

{
    printf 'variant=%s\n' "${TEMPORAL_VARIANT}"
    printf 'seed=%s\n' "${TEMPORAL_SEED}"
    printf 'slurm_job_id=%s\n' "${SLURM_JOB_ID:-local}"
    printf 'slurm_array_task_id=%s\n' "${TEMPORAL_TASK_ID}"
    printf 'slurm_node=%s\n' "${SLURMD_NODENAME:-unknown}"
    printf 'visible_gpus=%s\n' "${TEMPORAL_VISIBLE_GPUS}"
    printf 'max_steps=%s\n' "${TEMPORAL_MAX_STEPS:-config_default}"
    printf 'git_commit=%s\n' "$(git rev-parse HEAD)"
    printf 'started_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "${TEMPORAL_LOG_FOLDER}/run_manifest.txt"
git status --short > "${TEMPORAL_LOG_FOLDER}/git_status.txt"

bash tools/run_temporal_ablation.sh "${TEMPORAL_VARIANT}"
printf 'completed_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "${TEMPORAL_LOG_FOLDER}/TRAINING_COMPLETE.txt"
