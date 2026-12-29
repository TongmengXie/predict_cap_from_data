#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python=.venv/bin/python
"$python" -m unittest discover -v
mkdir -p runs
for seed in {400000..400009}; do
    "$python" -m phase2 forecast --world "$seed" --output "runs/dev-$seed"
done
"$python" check_predictions.py runs/dev-*
for seed in {400000..400009}; do
    "$python" -m phase2 score --run "runs/dev-$seed"
done
"$python" -m phase2 report --split development --root runs
"$python" verify_report.py runs
