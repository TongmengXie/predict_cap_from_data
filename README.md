# Attribution discovery

[Phase 2 implementation and reproduction](phase2/README.md) · [Training dynamics development report](phase2/development/report.md)

[Reproduce from a fresh clone](REPRODUCE.md)

[Implementation methodology](METHODOLOGY.md) · [Final report](final/report.md) · [Final metrics](final/metrics.csv) · [Final costs](final/costs.csv)

[Development report](development/report.md) · [Protocol](protocol.json) · [Research brief](specs/attribution_discovery.md)

## Final decision

Use exhaustive attribution when histories are scarce and exact deletions are cheap.
On shifted composite targets with six histories, guided search recovered the
hidden triple in 50/50 worlds versus 22/50 for outcomes. MAE fell from 8.720 to
2.890 pp. The paired reduction was 5.829 pp [4.082, 7.703]. Shuffling credits
raised MAE to 12.918 pp.

If 16 histories are available, outcome selection tied guided at 2.429 pp
with 16 versus 1,040 evaluations and 15.7 versus 24.9 ms measured CPU.
At 390 evaluations, six-history guided and extra6 tied at 2.890 pp
(18.5 versus 59.9 ms). Calibrating on all 390 histories lowered MAE to
2.184 pp. These measurements exclude the cost of obtaining new histories.

Evolution reduced MAE by 1.555 pp at 64 candidates but increased it by
1.029 pp at matched time. The approved search advantage criterion failed.

## Development decision

With only six histories, exact attribution recovered the hidden triple in all ten
composite worlds. Outcome search recovered it in three. The shifted MAE
reduction was 4.62 pp [2.16, 7.41]. Removing triples reduced the estimated gain
to 0.76 pp [−0.97, 2.77]. The historical correctness control recovered the
triple in zero worlds. These are exploratory results.

If extra histories are easy to obtain, start with 16 outcomes. At 16 histories,
both methods achieved 2.415 pp shifted MAE. Outcomes took 16 evaluations and
15.6 ms of measured CPU per world versus 1,040 and 24.8 ms for attribution.
At six histories, guided and extra6 tied at 3.096 pp with 390 evaluations each.
Guided used 18.3 ms versus 60.2 ms for extra6. Calibrating on all 390 reduced
MAE to 1.972 pp. This isolates an improvement from calibration in these worlds.
The accounting excludes the expense of collecting independent datasets.

At 64 candidates evolution selected the triple in 22/50 runs versus 15/50
uniform runs. At matched time these counts were 7/50 and 15/50. Keep exhaustive
search for this grammar. The current mutation implementation scans the vocabulary
to find eligible neighbours, so the timing conclusion is implementation specific.

## Pilot audit

The supplied files were preserved. The file named discover.py contains history
CSV data. Under reference/, forecasts.csv contains program choices, history.csv
contains scored predictions, metrics.csv contains the forecast checksum,
programs.csv contains metrics and scored.csv contains the frozen predictions.
Run verify_pilot.py to check the SHA-256, prediction alignment, world counts,
MAEs, gains and recovery. An exact training rerun and verification of the original
bootstrap draws require the missing source or companion ZIP.

## Running on CPU

Use Linux with libseccomp.so.2, Python 3.12 and uv. Use fresh output directories.
On this host uv is at /opt/apps/eb/software/uv/0.7.13-GCCcore-14.2.0/bin/uv.

```bash
uv sync --locked
.venv/bin/python verify_pilot.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -v
.venv/bin/python experiment.py freeze runs/one --kind composite --seed 200000
(cd runs/one && sha256sum -c freeze.sha256)
.venv/bin/python experiment.py score runs/one
bash development.sh runs/repeat
.venv/bin/python experiment.py revision
```

The development script runs both world types for ten seeds and calls report.py.
The original logs are in runs/development/ with a compact copy of the summaries
in development/. The first composite profile took about four seconds. A second
run matched all 32,896 predictions outside the wall-time comparison. Timing
fields, time-limited results and their seals can differ across runs.

## Boundaries and interpretation

The trusted runner generates arrays and saves per-dataset hashes. The credit,
search and oracle workers use separate processes with file opening disabled
after imports and trusted pipe input. Only credit receives the historical
challenge. Search receives column products indirectly for the error control
as signed correlations, plus anonymous training arrays, historical outcomes,
credits and independent search seeds. Only the audit worker receives the hidden
indices. The scorer regenerates and verifies data after checking the freeze.
The runner and reporting process have audit privileges. Keep the run directory
private. The checksums detect changes but are unsigned. Archive freeze.sha256
independently for external audit.

Program IDs are line numbers in programs.jsonl starting at zero. Column indices
start at zero and the last column is the label. The trace uses canonical grammar
indices by degree then lexicographic tuple. Budget 0 denotes unbudgeted methods.
Degree 0 denotes comparators outside search. The reduced grammar exhausts at
66 or 78 unique candidates. Costs give actual counts. Misses count failures
to select the target. Never_found counts paths that did not evaluate it.
First_seconds averages first evaluation times among successful encounters.
Search encounter statistics do not apply to the oracle, mean or expert.
Bias is forecast minus actual. The error control pays for precomputing the full
correlation table. Its search timings alone omit that cost.

## Final evaluation record

[Owner approval](final/approval.json) covers the unchanged revision
`0b675840bb8a22bb8db4ef9ec76349f1c142aebb5d6bae85a1d80c11d43ae20b`.
The [batch runner](final_run.py) froze all 100 worlds before scoring any
target. It used three concurrent single-threaded CPU runs. Full logs are
under runs/final/. The [seal index](final/seals.sha256) records every
per-world freeze checksum. From the project root, check both levels with

```bash
sha256sum --quiet -c final/seals.sha256
for d in runs/final/*/; do (cd "$d" && sha256sum --quiet -c freeze.sha256) || exit 1; done
```
