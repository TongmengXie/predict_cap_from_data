"""Aggregate complete paired worlds only. All errors are in percentage points."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from experiment import verify
import numpy as np
from common import grammar, validate, write
from generator import P


def read(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def world(path, approval):
    info = verify(path, approval)
    truth = json.loads((path / "truth.json").read_text())["program"]
    programs = [json.loads(line) for line in (path / "programs.jsonl").read_text().splitlines()]
    targets = [(s, str(i)) for s in ("iid", "shift") for i in range(32)]
    scores = list(read(path / "scores.csv"))
    validate([(r["split"], r["id"]) for r in scores], targets)
    actual = {(r["split"], r["id"]): float(r["actual"]) for r in scores}
    preds = list(read(path / "forecasts.csv"))
    validate([(int(r["model"]), r["split"], r["id"]) for r in preds],
             [(m, *t) for m in range(len(programs)) for t in targets])
    residuals = defaultdict(list)
    for r in preds:
        residuals[int(r["model"]), r["split"]].append(
            100 * (float(r["prediction"]) - actual[r["split"], r["id"]]))
    space = grammar(truth[-1] + 1)
    hidden = space.index(tuple(truth))
    first = {}
    for r in read(path / "search_trace.csv"):
        if int(r["candidate"]) == hidden:
            key = int(r["h"]), int(r["degree"]), r["method"], r["mode"], int(r["rep"])
            first[key] = int(r["step"]), float(r["seconds"])
    costs = list(read(path / "cost.csv"))
    groups = defaultdict(list)
    for i, p in enumerate(programs):
        h, d, method, mode, budget, rep = p["key"]
        acquisition = 390 if method.startswith("extra") else h
        stages = {"full"}
        if method in ("guided", "shuffled", "hybrid"):
            stages.add("delete")
        if method == "error":
            stages.add("error_summary")
        cost = [r for r in costs if int(r["id"]) < acquisition and r["stage"] in stages]
        totals = [sum(float(r[field]) for r in cost) for field in ("evaluations","examples","rows","cpu")]
        key = h, d, "extra" if method == "extra6" else method, mode, rep
        step, seconds = first.get(key, (float("inf"), 0))
        found = step <= p["count"]
        length = 2 if method == "expert" else len(p["program"])
        for regime in ("iid", "shift"):
            delta = residuals[i, regime]
            groups[info["kind"], regime, h, d, method, mode, budget].append(
                [np.abs(delta).mean(), np.mean(delta), p["program"] == truth, length,
                 found, seconds if found else 0, p["count"], p["seconds"], p["cpu"], *totals])
    return info, groups


def interval(values, indices):
    return (values.mean(), *np.percentile(values[indices].mean(1), [2.5, 97.5]))


def plot(path, series, label):
    colors = ["#00796b", "#bb491f", "#435478"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="640" height="350">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="14" fill="#192b3b">',
           f'<text x="25" y="25">Composite shift · six histories · guided · {label}</text>']
    ceiling = max(max(row) for row in series) * 1.15 or 1
    for i, name in enumerate(("Uniform", "Evolution", "Exhaustive")):
        color = colors[i]
        svg.append(f'<text x="{80+170*i}" y="55" fill="{color}">{name}</text>')
        points = []
        for j, v in enumerate(series[i]):
            x, y = 110 + 205*j + (i-1)*52, 290 - 205*v/ceiling
            points.append(f"{x},{y}")
            svg.append(f'<text x="{x}" y="{y-10}" text-anchor="middle" fill="{color}">{v:.2f}</text>')
            svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
        svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')
    for j, b in enumerate(P["budgets"]):
        svg.append(f'<text x="{110+205*j}" y="325" text-anchor="middle">{b} candidates</text>')
    path.write_text("".join(svg) + "</g></svg>")


def report(root, split, approval=None):
    records, ids = defaultdict(dict), []
    for path in sorted(root.glob("*/run.json")):
        info, groups = world(path.parent, approval)
        if info["split"] != split:
            raise ValueError("split violation")
        seed = info["seed"]
        ids.append((info["kind"], seed))
        for key, rows in groups.items():
            records[key][seed] = np.array(rows, float)
    lo, hi = P[split]
    seeds = range(lo, hi+1)
    validate(ids, [(kind, s) for kind in P["worlds"] for s in seeds])
    indices = np.random.default_rng(9127).integers(len(seeds), size=(10000, len(seeds)))
    metrics, costs, data, failures = [], [], {}, []
    for key, worlds in records.items():
        validate(worlds, seeds)
        runs = np.stack([worlds[s] for s in seeds])
        means = runs.mean(1)
        data[key] = means
        n = runs.shape[0]*runs.shape[1]
        hits, found = runs[:, :, [2, 4]].sum((0, 1)).astype(int)
        first = runs[:, :, 5].sum()/found if found else ""
        metrics.append((*key, *interval(means[:, 0], indices), *means[:, 1:4].mean(0),
                        n, n-hits, found, n-found, first))
        costs.append((*key, *means[:, 6:].mean(0)))
        failures.extend((*key, s, *v[:3]) for s, v in zip(seeds, means) if v[2] < 1)
    fields = "world regime histories degree method search budget"
    write(root/"metrics.csv", fields+" mae_pp lo hi bias_pp recovery length trials misses found never_found first_seconds", metrics)
    write(root/"costs.csv", fields+" candidates seconds search_cpu evaluations examples training_rows acquisition_cpu", costs)
    write(root/"failures.csv", fields+" seed mae_pp bias_pp recovery", failures)

    def get(method, mode="all", budget=0, h=6, regime="shift", degree=3, kind="composite"):
        return data[kind, regime, h, degree, method, mode, budget]

    lines = [f"# Attribution discovery · {split}", "",
             f"{len(seeds)} seeds per world type. Positive gains favour the second method. "
             "Intervals use 10,000 paired resamples of world means after averaging targets and search seeds.",
             "", "## Forecast error on shifted composite datasets", "",
             "| Method | MAE (pp) | Bias (pp) | Recovery | Evaluations | Acquisition + search CPU (ms) |",
             "|---|---:|---:|---:|---:|---:|"]
    for method in ("mean","expert","outcome","guided","shuffled","zero","error","hybrid","oracle","extra6","extra"):
        v = get(method, degree=0 if method in ("mean","expert","oracle") else 3).mean(0)
        lines.append(f"| {method} | {v[0]:.3f} | {v[1]:+.3f} | {v[2]:.0%} | {v[9]:.0f} | {1000*(v[8]+v[12]):.2f} |")
    lines += ["", "## Paired reductions in MAE", "",
              "| Comparison | Gain (pp) | 95% interval |", "|---|---:|---:|"]

    def compare(name, a, b):
        gain, low, high = interval(a[:, 0]-b[:, 0], indices)
        lines.append(f"| {name} | {gain:.3f} | [{low:.3f}, {high:.3f}] |")
        return gain, low

    primary, lower = compare("Outcome → guided", get("outcome"), get("guided"))
    _, shuffle = compare("Shuffled → guided", get("shuffled"), get("guided"))
    for control in ("error", "extra6", "extra", "oracle"):
        compare(control+" → guided", get(control, degree=0 if control=="oracle" else 3), get("guided"))
    for label, kwargs in [("16 histories", dict(h=16)), ("familiar", dict(regime="iid")),
                          ("no triples", dict(degree=2)), ("original", dict(kind="original"))]:
        compare("Outcome → guided, "+label, get("outcome", **kwargs), get("guided", **kwargs))
    search = {}
    for b in (16,64,128,"time"):
        _, search[b] = compare(f"Uniform → evolution, {b}", get("guided","uniform",b),
                               get("guided","evolution",b))
    for filename, col, label in [("recovery",2,"exact recovery fraction"), ("forecasts",0,"MAE (pp)")]:
        series = [[get("guided", mode, b)[:, col].mean() for b in P["budgets"]]
                  for mode in ("uniform", "evolution")]
        series.append([get("guided")[:, col].mean()]*3)
        plot(root/(filename+".svg"), series, label)
    decision = primary >= 1 and lower > 0 and shuffle > 0
    evolution = min(search[64], search["time"]) > 0
    lines += ["", "## Decision checks", "",
              f"The practical threshold {'passed' if decision else 'failed'}. "
              f"The evolutionary advantage check {'passed' if evolution else 'failed'}.",
              "Development comparisons are exploratory." if split=="development" else "Secondary comparisons are exploratory.",
              "", "![Recovery](recovery.svg)", "", "![Forecast error](forecasts.svg)", "",
              "The interaction test hides the unreliable cue in a product of two marginally uninformative columns. "
              "The exhaustive line uses all 298 programs at every point. The time comparison truncates both paths "
              "at the earlier 64th completion. Timing varies with machine load.",
              "", "CPU estimates cover historical learner evaluation and selection. They exclude data acquisition, "
              "process startup, calibration and output. Historical error pays for the shared summary of all 16 histories. "
              "Analytical deletion reuses contributions. Equal evaluation counts can have different costs. "
              "No purchase recommendation follows without costs for obtaining distinct histories."]
    (root/"report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("development","final"), default="development")
    parser.add_argument("--owner-approved-revision")
    args = parser.parse_args()
    report(args.root, args.split, args.owner_approved_revision)
