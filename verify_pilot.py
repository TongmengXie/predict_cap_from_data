"""Recompute the available pilot evidence without modifying the supplied files."""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np


def rows(name):
    with (Path("reference") / (name + ".csv")).open() as f:
        yield from csv.DictReader(f)


def verify():
    digest = hashlib.sha256(Path("reference/scored.csv").read_bytes()).hexdigest()
    assert Path("reference/metrics.csv").read_text().split() == [digest, "forecasts.csv"]
    errors = defaultdict(list)
    hits = defaultdict(int)
    for r in rows("forecasts"):
        hits[int(r["h"]), r["method"]] += int(r["hit"])
    for frozen, scored in zip(rows("scored"), rows("history"), strict=True):
        actual = float(scored.pop("actual"))
        assert frozen == scored
        key = int(scored["h"]), scored["regime"], scored["method"], int(scored["world"])
        errors[key].append(100 * abs(float(scored["pred"]) - actual))
    assert len(errors) == 1200 and all(len(e) == 32 for e in errors.values())
    metrics = list(rows("programs"))
    assert len(metrics) == 30
    for r in metrics:
        h, regime, method = int(r["history"]), r["regime"], r["method"]
        def mae(m):
            return np.mean([errors[h, regime, m, w] for w in range(40)])
        np.testing.assert_allclose([mae(method), mae("outcome") - mae(method)],
                                   [float(r["mae_pp"]), float(r["gain_pp"])], atol=1e-10)
        assert hits[h, method] == int(r["hits"])
    print("Verified forecast SHA-256, 40 worlds, 38400 predictions, 30 MAEs, gains and hit counts")


if __name__ == "__main__":
    verify()
