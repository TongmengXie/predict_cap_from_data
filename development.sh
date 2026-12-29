#!/usr/bin/env bash
set -euo pipefail
out=${1:-runs/development}
mkdir -p "$out"
for seed in {200000..200009}; do
    for kind in composite original; do
        echo "$kind $seed"
        .venv/bin/python experiment.py run "$out/$kind-$seed" --kind "$kind" --seed "$seed"
    done
done
.venv/bin/python report.py "$out"
