"""Run the approved revision only, with a global freeze before scoring."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiment import P, digest, freeze, revision, score, verify
from report import report

if __name__ == "__main__":
    approved = json.loads(Path("final/approval.json").read_text())["revision"]
    if approved != revision():
        raise SystemExit("Code or protocol differs from approved revision")
    root = Path("runs/final")
    root.mkdir(mode=0o700)
    worlds = [(root / f"{kind}-{seed}", seed, kind, approved)
              for seed in range(300000, 300050) for kind in P["worlds"]]
    with ThreadPoolExecutor(3) as pool:
        for i, _ in enumerate(pool.map(lambda args: freeze(*args), worlds), 1):
            if i % 10 == 0:
                print("Frozen", i, flush=True)
        checks = []
        for path, *_ in worlds:
            verify(path, approved)
            checks.append(f"{digest((path/'freeze.sha256').read_bytes())}  {path}/freeze.sha256\n")
        with Path("final/seals.sha256").open("x") as f:
            f.writelines(checks)
        for i, _ in enumerate(pool.map(lambda args: score(args[0], approved), worlds), 1):
            if i % 10 == 0:
                print("Scored", i, flush=True)
    report(root, "final", approved)
