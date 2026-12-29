#!/usr/bin/env bash
#SBATCH --array=400000-400009
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
seed="${SLURM_ARRAY_TASK_ID}"
path="runs/dev-$seed"
.venv/bin/python -m phase2 forecast --world "$seed" --output "$path"
.venv/bin/python check_predictions.py "$path"
