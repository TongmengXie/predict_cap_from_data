# Reproduce the approved evaluation

Use a fresh Linux clone with uv, Python 3.12 and libseccomp.so.2. Run from
the repository root. This procedure keeps the published seal index intact
by running a copy in a new directory.

```bash
set -euo pipefail
work=$(mktemp -d)
git archive HEAD | tar -x -C "$work"
echo "Replication directory is $work"
cd "$work"
uv sync --locked --python 3.12
export OPENBLAS_NUM_THREADS=1
.venv/bin/python verify_pilot.py
.venv/bin/python -m unittest discover -v
mv final/seals.sha256 final/published-seals.sha256
.venv/bin/python final_run.py
sha256sum --quiet -c final/seals.sha256
for d in runs/final/*/; do
    (cd "$d" && sha256sum --quiet -c freeze.sha256)
done
.venv/bin/python - <<'PY'
import csv
from math import isclose

def fixed(path):
    with open(path) as f:
        return {tuple(row[:7]): list(map(float, row[7:-1]))
                for row in list(csv.reader(f))[1:] if row[6] != "time"}

a, b = fixed("final/metrics.csv"), fixed("runs/final/metrics.csv")
assert a and a.keys() == b.keys()
for key in a:
    assert all(isclose(x, y, abs_tol=1e-10)
               for x, y in zip(a[key], b[key], strict=True)), key
print("Matched fixed-budget metric rows", len(a))
PY
```

The check excludes time-matched searches and first-encounter times.
Timing affects the seals, so each run verifies against its own index.
The published index requires the original raw logs for independent verification.
The pilot check audits supplied predictions and metrics. The original pilot
training script is missing. See [methodology](METHODOLOGY.md) for the full design.
