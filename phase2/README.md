# Does training time improve forecasts of final challenge accuracy?

[Executed development results](development/report.md)

For each new labelled dataset, compare forecasts of epoch-12 challenge accuracy
from separate versus summed historical loss-weight derivatives, holding the
learner, training schedule, historical datasets and calibration budget fixed.
The target classifier is trained only after sealing the forecasts.

[Protocol](protocol.json) · [Metric dictionary](metrics.json) · [Specification](../specs/training_dynamics_spec.md)

## Reproduce the development experiment

From this directory use Python 3.12 on Linux. Keep the parent generator and
protocol in place. The separate lock preserves the original experiment. Use a
fresh checkout for each full run. Each forecast directory is created once.

```bash
uv sync --locked --python 3.12
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked python -m unittest discover -v
bash development.sh
```

For individual steps, the following commands use one development world.
The report requires all ten composite worlds under the same root.

```bash
uv run --locked python -m phase2 validate --world 400000
time uv run --locked python -m phase2 forecast --world 400000 --output runs/dev-400000
uv run --locked python check_predictions.py runs/dev-400000
uv run --locked python -m phase2 score --run runs/dev-400000
uv run --locked python -m phase2 report --split development --root runs
uv run --locked python verify_report.py runs
```

The optional profiler `mkdir -p runs && uv run --locked python -m phase2.profile`
precomputes all ten historical runs. Forecast and validation reuse local
`runs/<seed>.npz` caches after checking orders, parameters and accuracies.
Use only trusted caches and pickles. Remove stale caches from the working
path after code changes. Run with one thread per numerical library.
The separate development array command is `sbatch development.sbatch` after
sync and tests. It produces forecasts only. Score and report after all tasks finish.
The array has not been submitted. No Phase 2 final run is authorized.

## Implementation recipe

1. **Data.** Use the [original generator](../METHODOLOGY.md) with seeds
   400000–400009. Keep the first 16 histories, both 32-dataset target sets,
   and separate historical and final challenge samples. For neutral, probe fit
   and probe test, respectively, use NumPy default random generators seeded by
   [world, cue count, 100 through 102]. Generate 1,024 challenge rows, then
   replace the first observed component of the unreliable cue with independent
   random signs. This makes the joint cue fair and preserves stable reliability.
   All predictors use anonymous columns. Original worlds are a debugging option.
2. **Train.** For dataset index i and replicate r in 0–2 seed the generator with
   [world, split, i, r], where histories, familiar and shifted have split codes
   0, 1 and 2. Draw input-to-hidden then hidden-to-output matrices uniformly in
   ±sqrt(6/(inputs+outputs)), zero biases and 12 permutations of 64 rows.
   Use raw cues, 16 tanh units and one logit. Minimize binary cross-entropy
   using float64 stochastic gradient descent, learning rate 0.05, 16 rows per
   update. Keep parameters before training and after epochs 4, 8 and 12.
3. **Differentiate.** Weight every occurrence of row i in window w by the same
   scalar, initially one. Windows span epochs 1–4, 5–8 and 9–12. Divide the
   weighted sum by 16 even during suppression. Utility is negative mean
   cross-entropy on the historical challenge or neutral sample. At checkpoint t
   initialize the adjoint v to the utility gradient. For each earlier update in
   reverse order, accumulate −0.05 times the dot product of v and each row loss
   gradient divided by 16 into its weight derivative S. Then replace v by
   v − 0.05 Hv, where H is the full batch-mean loss Hessian at the pre-update
   parameters. Evaluate Hv analytically by differentiating the gradient along
   v. Reverse all updates including the biases. Store future-window zeros
   with a structural mask. A tied weight sums contributions over all windows.
4. **Replay.** For each historical fit rerun 192 schedules, setting one weight
   to zero at a time. Store R = full utility minus suppressed utility. For
   example −0.40 − (−0.46) = +0.06 nats per example. Positive R means suppression
   hurts. Positive S means a local weight increase helps. For histories 0 and 1,
   replicate 0, sample eight rows without replacement per window using the
   training key extended by 87. Check central differences at 0.001 and 0.0001.
   Require at least 99% agreement within 1e−6 + 0.001 |S| at the smaller step
   on active windows. See the dictionary for sign exclusions and replay metrics.
5. **Describe datasets.** For 16 and six histories separately average final S
   across replicates. Flatten window then condition into six coordinates per row.
   Alternatives sum windows, permute windows independently per row with the
   same permutation across conditions, or shuffle profiles within each dataset.
   Use seed 87. Refit inside each leave-one-dataset-out fold. Standardize pooled
   training profiles with population standard deviations, mapping constant
   coordinates to zero. Fit four clusters by k-means with 20 starts. Assess
   stability by refitting ten whole-dataset bootstrap samples. Train a Gini tree
   of depth at most four, minimum leaf eight, on all distinct labelled-column
   products of degrees 1–3. Repeat with degrees 1–2. Use seed 87 for both fits.
   Assign held-out profiles by nearest training centroid. Compare tree recall
   averaged over present groups with the largest training group predictor.
6. **Forecast.** Average predicted leaf probabilities over rows and omit the last
   group. Use predicted summaries for calibration too. Standardize summaries
   on historical datasets and regress replicate-mean final challenge accuracy
   by ridge with unpenalized intercept and unit penalty on summed squared error.
   Clip to [0,1]. Compare historical mean, maximum cue and pair agreement with
   labels, exhaustive highest absolute outcome correlation, and the privileged
   planted tuple. Ties follow product enumeration order. The reduced maximum
   agreement comparator omits pair–label triples. Only the audit comparator
   uses role indices. A trusted orchestrator handles all inputs. The deployment
   check passes frozen models and anonymous rows alone to a separate process.
7. **Score.** Verify hashes and regenerated inputs, then average the three
   test accuracies with half credit on ties. Form 100 times forecast minus
   observed fraction. Average absolute residuals over 32 targets per regime
   then equally over worlds. For paired uncertainty resample whole worlds
   10,000 times with seed 87 and take percentile bounds 2.5 and 97.5.
   The primary contrast uses shifted composite targets, 16 histories and
   degree three. Require summed minus resolved mean absolute error at least
   one percentage point, positive lower bound and lower error than per-row
   permutation. Development comparisons are exploratory.
8. **Audit.** On each frozen checkpoint fit a logistic probe with unit L2
   penalty on standardized hidden activations and separately on raw inputs.
   Predict the planted cue sign on independent probe-test rows. Record balanced
   accuracy, mean absolute logit change and mean original-minus-flipped logit
   times original cue sign across both component flips. Gate on mean neutral
   accuracy gain ≥5 percentage points and median final mean absolute flip
   ≥0.05 logits across historical fits. Checkpoint curves alone cannot identify
   discrete transitions or a causal mechanism.

## Records

In history.npz the first axis orders histories then replicates. S and R have
remaining axes row, window, condition (challenge then neutral) and checkpoint.
The audit columns follow the checkpoint metric order in metrics.json.
Each freeze covers history, model definitions, predictions, lock, input hashes,
configuration, command and source hashes. Each run stores test scores separately.
The dictionary defines units and missing values. Tables contain raw per-world
values for paired analysis. The profile, fixed schedule, exact estimator,
tree and ridge are the only implemented design. The CLI rejects unsupported
settings. Use --aggregation for a single diagnostic arm or the default all
for complete reports. Timing and memory vary by machine.
The independent check compares regenerated primary contrasts against the committed development/gains.csv. The archived checksums identify the original local runs, which include timing data and are excluded from Git.
