import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import csv
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
from common import digest, validate, write
from generator import P, generate, stream, design, correctness

ROOT = Path(__file__).resolve().parent
FILES = ("protocol.json", "uv.lock", "common.py", "generator.py", "credit.py",
         "search.py", "worker.py", "experiment.py", "report.py")
TRACE = "h degree method mode rep step candidate fitness best seconds cpu"
SEALED = ("manifest.csv", "truth.json", "history.csv", "credits.csv", "cost.csv",
          "error.npy", "programs.jsonl", "forecasts.csv", "search_trace.csv", "run.json")


def revision():
    return digest("".join(digest((ROOT / f).read_bytes()) for f in FILES).encode())


def authorize(seed, approval):
    for split in ("development", "final"):
        lo, hi = P[split]
        if lo <= seed <= hi:
            if split == "final" and approval != revision():
                raise PermissionError("final worlds require owner approval of this revision")
            return split
    raise ValueError("split violation: seed outside protocol")


def worker(stage, *args):
    result = subprocess.run([sys.executable, str(ROOT / "worker.py"), stage],
                            input=pickle.dumps(args, protocol=5), stdout=subprocess.PIPE,
                            check=True, close_fds=True)
    return pickle.loads(result.stdout)


def manifest(data):
    validate(data, ("histories", "iid", "shift", "past", "test"))
    for split, x in data.items():
        count = {"histories": 390, "iid": 32, "shift": 32}.get(split)
        if count is None:
            x, count = [x], 1
        validate(range(len(x)), range(count))
        for i, rows in enumerate(x):
            yield split, i, digest(rows.tobytes())


def hashes(path):
    return "".join(f"{digest((path / f).read_bytes())}  {f}\n" for f in SEALED)


def freeze(path, seed, kind, approval=None):
    split = authorize(seed, approval)
    path.mkdir(parents=True, mode=0o700)
    data, truth = generate(seed, kind)
    (path / "run.json").write_text(json.dumps(dict(seed=seed, kind=kind, split=split,
                                                   revision=revision())))
    write(path / "manifest.csv", "split id sha256", manifest(data))
    histories = data["histories"]
    targets = np.concatenate((data["iid"], data["shift"]))
    y, credits, errors, costs = worker("credit", histories, data["past"],
                                      int.from_bytes(stream(seed, kind, "shuffle").bytes(16)))
    write(path / "history.csv", "id accuracy", enumerate(y))
    write(path / "credits.csv", "id row guided shuffled zero",
          ((i, j, *row) for i, block in enumerate(credits) for j, row in enumerate(block.T)))
    write(path / "cost.csv", "id stage evaluations examples rows cpu", costs)
    np.save(path / "error.npy", errors)
    seeds = stream(seed, kind, "search").integers(2**63, size=5, dtype=np.uint64)
    programs, traces, predictions = worker("search", histories, y, targets, credits, errors, seeds)
    write(path / "search_trace.csv", TRACE, traces)
    (path / "truth.json").write_text(json.dumps(truth))
    audit = worker("audit", histories[:16], y[:16], targets, truth["program"])
    for h in audit:
        programs.append(dict(key=(h, 0, "oracle", "all", 0, 0), program=truth["program"],
                             count=0, seconds=0, cpu=0))
    predictions = np.vstack([predictions, *audit.values()])
    validate([tuple(p["key"]) for p in programs], {tuple(p["key"]) for p in programs})
    with (path / "programs.jsonl").open("x") as f:
        for record in programs:
            print(json.dumps(record), file=f)
    write(path / "forecasts.csv", "model split id prediction",
          ((m, ("iid", "shift")[i//32], i%32, v)
           for m, pred in enumerate(predictions) for i, v in enumerate(pred)))
    (path / "freeze.sha256").write_text(hashes(path))


def verify(path, approval=None):
    if (path / "freeze.sha256").read_text() != hashes(path):
        raise ValueError("freeze hash mismatch")
    info = json.loads((path / "run.json").read_text())
    if authorize(info["seed"], approval) != info["split"] or revision() != info["revision"]:
        raise ValueError("split or revision mismatch")
    return info


def score(path, approval=None):
    info = verify(path, approval)
    data, truth = generate(info["seed"], info["kind"])
    with (path / "manifest.csv").open() as f:
        actual = list(csv.reader(f))[1:]
    if actual != [list(map(str, r)) for r in manifest(data)] or truth != json.loads(
            (path / "truth.json").read_text()):
        raise ValueError("dataset manifest or audit mismatch")
    challenge = design(data["test"])
    write(path / "scores.csv", "split id actual",
          ((split, i, correctness(design(x).sum(0), challenge).mean())
           for split in ("iid", "shift") for i, x in enumerate(data[split])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "score", "run", "revision"])
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--seed", type=int, default=200000)
    parser.add_argument("--kind", choices=P["worlds"], default="composite")
    parser.add_argument("--owner-approved-revision")
    args = parser.parse_args()
    if args.action == "revision":
        print(revision())
    elif not args.output:
        parser.error("output required")
    else:
        if args.action in ("freeze", "run"):
            freeze(args.output, args.seed, args.kind, args.owner_approved_revision)
        if args.action in ("score", "run"):
            score(args.output, args.owner_approved_revision)
