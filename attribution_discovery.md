# Can attribution teach us what to measure in training data?

Research brief, tested pilot and agent specification • Synthetic classification • CPU

## 1. Scientific claim in English

Imagine six past training datasets and six model scores. Each dataset contains ten possible cues. Some cues help during training but fail in the setting we care about. We want to forecast how well a model trained on a seventh dataset will perform there, **before training that model**. What should we count in the seventh dataset?

The central conjecture is that examples which repeatedly help or hurt a particular behaviour share a structure. We may be able to discover that structure from past attributions, express it as a short program, and run the program directly on new training data. The target here is accuracy on a specified challenge, not a general measure of intelligence or latent competence.

| Claim | What would count against it? |
|---|---|
| H1. Attribution contains repeatable information about which examples matter. | Randomly reassigning credits within each dataset works equally well on new datasets. |
| H2. With few historical datasets, attribution selects a better forecasting rule than scores alone. | Outcome-only search over the same programs matches its forecast error. |
| H3. The selected rule remains useful when cue frequencies shift. | Gains disappear on held-out frequency regimes. |
| H4. Guided search finds useful composite rules faster than unguided search. | Uniform sampling performs as well at matched numbers of unique programs and wall time. Untested. |
| H5. Buying attribution is preferable to buying more historical outcomes. | Spending comparable resources on more datasets produces smaller errors. The pilot gives reason to doubt H5. |

**Three separate choices.** Top-down reasoning supplies a vocabulary of measurements and a hand-designed comparator. Bottom-up discovery starts with which rows affected behaviour and searches for a common description. Evolutionary search is a way to explore a large vocabulary. It can use either attribution or outcome feedback. Conflating search strategy with feedback would make any gain hard to interpret.

## 2. Work backwards from the desired result

1. **Decision.** Should we spend scarce evaluations on attribution, more historical datasets, or neither? Require forecast errors, uncertainty and acquisition costs.
2. **Evidence.** Compare the same held-out datasets across methods. Record the selected program, its size, time to find it, and failure cases. Distinguish few histories from equal cost.
3. **Forecast.** Freeze predictions before computing future scores. The deployed program takes labelled training rows only. No new-model weights, test examples, feature identities from the generator or future attributions.
4. **Discovery.** Fit programs using past scores, per-row credits, or shuffled credits. Give each method the same legal vocabulary and final regression model.
5. **Ground truth.** Use a synthetic world with known cue roles so that discovery can be checked separately from forecasting. Start with exhaustive enumeration to isolate the value of feedback before experimenting with search.

## 3. Executed minimal experiment

The companion archive contains the tested script and results. This experiment uses a new learner and generator. The earlier counterexample-frequency pilot supplied the correct property and is only a conceptual positive control. Its errors are not directly comparable.

### Data and learner

- Generate 40 independent worlds with different random cue roles. Within each, use 64 rows per training dataset. Each row has a random ±1 label and ten binary ±1 cues. One stable cue matches the label with probability 0.85. Each other cue gets an independent match probability drawn uniformly from 0.50 to 0.90 per dataset.
- One of those other cues always contradicts the label in the challenge evaluation. The remaining eight become independent of the label. Discovery sees anonymous columns, never the role assignments. The same challenge distribution is used throughout each world. Historical and final evaluations use independent samples of 1,024 rows.
- The deterministic classifier sums the label times each cue over training rows. It predicts by the sign of the resulting weighted sum of cues. Ties earn half credit. Removing one row subtracts that row's contribution exactly. The script checks this against explicit refits for two rows per historical dataset.
- Each world has six or sixteen historical datasets, then 32 fresh in-distribution datasets and 32 shifted datasets. Under shift, the unreliable cue matches the training label with probability 0.92–0.99. All forecasts are written and hashed before scoring. Worlds are independent replicates. Each learns its own program.

### From behaviour back to data, then forward to a forecast

For historical dataset D and challenge accuracy B, row credit is B(D) − B(D without row i). Positive credit means removing the row hurts performance. No credit is computed for a future dataset.

The grammar contains 66 programs. Take the mean of any individual column, including the label, or the mean of the product of any two distinct columns. The correct cue is hidden, but the grammar deliberately includes a useful expression. For ±1 variables, mean(cue × label) equals one minus twice their mismatch rate. Recovering it up to an affine transform is sufficient.

**Worked example.** If the selected cue disagrees on 8 of 64 rows, the program returns 0.75. A regression fitted on past datasets converts that number to a forecast. No classifier for that new dataset has yet been fitted.

| Method | What selects the program? |
|---|---|
| Mean | Historical mean score. Sample size is constant. |
| Expert | Largest observed cue–label agreement, irrespective of cue identity. A deliberately simple human heuristic. |
| Outcome | Largest absolute correlation between program means and historical scores across datasets. |
| Guided | Largest absolute value of the mean signed within-dataset correlation between a row expression and row credit. |
| Shuffled | Same guided procedure after independently permuting credit within each dataset. |
| Hybrid | Sum of the outcome and guided selection scores. |
| Oracle | Generator reveals the failing cue to this comparator alone. This is a feature oracle, not a perfect predictor. |
| Extra outcomes | Outcome search with 390 datasets, matching the model evaluation count of six full runs and 384 deletions. |

Except for the constant, fit a one-variable linear regression with intercept, clipped to [0,1]. The oracle gets the same calibration data as guided. The extra-outcomes method also gets more calibration observations. All discovery methods enumerate the same 66 programs. Equal enumeration does not imply equal acquisition cost.

### Observed forecast errors

Mean absolute error in accuracy percentage points, lower is better. Recovery counts refer to exact selection of the hidden cue–label product in 40 worlds. The extra-outcomes row uses 390 histories.

| Selection | 6 histories, familiar | 6 histories, shifted | Recovery | 16 histories, shifted |
|---|---:|---:|---:|---:|
| Mean | 6.67 | 14.86 | — | 14.50 |
| Expert | 7.26 | 14.64 | — | 13.94 |
| Outcome | 4.06 | 5.89 | 30/40 | 3.03 |
| Guided | 2.79 | 3.11 | 40/40 | 3.01 |
| Shuffled | 7.24 | 14.85 | 0/40 | 14.04 |
| Hybrid | 2.79 | 3.11 | 40/40 | 3.01 |
| Oracle | 2.79 | 3.11 | Given | 3.01 |
| Extra outcomes | 2.34 | 2.74 | 40/40 | — |

With six histories the paired reduction against outcome-only search was 1.26 pp [0.59, 2.04] on familiar datasets and 2.78 pp [1.33, 4.44] under shift. Intervals are percentile bootstraps of 40 paired world means, 10,000 resamples. At sixteen histories the shifted gain was only 0.02 pp. The extra-outcomes comparator beat guided on average. It uses more distinct datasets and the same nominal count of evaluated classifiers. Cheap analytical deletion means this is not a wall-time match.

**Interpretation.** There is a reason to study attribution when distinct historical datasets are scarce and row-level credits are cheap. There is little evidence here for paying a large premium for them. The experiment recovers a known expression from a small vocabulary. It does not show invention of a new concept, cross-world transfer, biological validity or causal sufficiency of the selected statistic. The pilot was exploratory. Reusing the same challenge distribution makes its feedback unusually informative. A strong next control is access to historical error patterns without row deletion.

## 4. Agent contracts for the next experiment

The following is unexecuted follow-up work. Implement in order. Keep the pilot immutable. The project owner signs off on the frozen protocol before final evaluation. A technically valid negative result is a completed project.

### Agent A — Benchmark and data boundaries

**Output:** protocol.json, generator.py, manifest.csv, audit-only truth.json, tests/test_generator.py.

- Reproduce the pilot first. Use 10 development worlds and 50 fresh final worlds, with disjoint seeds 200000–200009 and 300000–300049. Keep six histories as primary and sixteen as a secondary comparison. Store IDs and hashes. Generate independent random streams for roles, rows, challenge samples, search and controls.
- Add a compositional world. Replace the unreliable cue z by two observed columns u and v, with u a fresh random sign and v = u × z. The learner gets all individual cues and all pairwise cue products, excluding labels. Apply the identical expansion at evaluation. Randomise the column order once per world. Neither constituent alone reveals z. Keep the original world as a sanity check.
- Test that u and v individually have near-zero label correlation across a large calibration sample and that their product recovers z exactly. Check that the learner's score changes with the hidden cue's reliability on development worlds. Report any ceiling or floor. Lock the test regime before method comparison.
- Ensure discoveries never read truth.json, challenge rows, hidden parameters or role metadata. The feature oracle runs in a separate audit process. Use a second grammar without triple products as a misspecification control.

### Agent B — Behaviour and attribution

**Inputs:** historical datasets and historical evaluation sample. **Outputs:** history.csv, credits.csv, cost.csv, tests/test_credit.py.

- Implement exact full and leave-one-out scores. Verify every deletion against brute-force training on two development datasets. Record model evaluations, evaluation examples processed, training rows processed and CPU time separately.
- Add within-dataset shuffled credit, zero credit and a historical-error control. For the last control, rank expressions by absolute correlation with the classifier's correctness on historical challenge rows, averaged as for guided selection. No target challenge sample may enter discovery. This control tests whether failure examples alone explain the advantage.
- Provide outcomes for 390 distinct historical datasets as a cost comparator. Also compare selection with 390 but calibration with the original six, to isolate the source of any improvement. Return a clear error on missing keys, duplicate IDs or a split violation.

### Agent C — Discovery and search

**Inputs:** historical training rows and permitted feedback. **Outputs:** search.py, programs.jsonl, search_trace.csv, forecasts.csv, freeze.sha256.

- Start with canonical products of one to three distinct observed columns including the label. Use means for aggregation. Enumerate them all once as a reference. In the composite world there are 12 columns, hence 298 programs. The hidden expression is now a triple. Absolute correlation handles sign. Score constant candidates as zero. Resolve ties by shorter program then lexical order.
- Cross feedback (outcome, attribution, shuffled, historical error) with search (uniform sampling without replacement, evolutionary search). Keep identical regression, candidate grammar and budgets of 16, 64 and 128 distinct expressions. Use five paired search seeds per world. Retain all search traces.
- Evolution starts with 16 common random programs. Subsequently explore uniformly with probability 0.25. Otherwise sample one of the top four programs and add, delete or replace one column uniformly among legal unseen neighbours. If none exists, explore uniformly. Cache canonical programs. Count each evaluated expression once and record time. No test score in fitness.
- Test an interaction trap explicitly. If the constituents of a useful product have little marginal signal, selection can discard them. Compare recovery curves against random sampling and exhaustive search. Do not infer a search advantage from successful enumeration.
- Freeze forecasts and program identities before handing off to scoring. Test that predictions for a new dataset are unchanged by row permutation and by removal of audit metadata.

### Agent D — Independent test and decision

**Inputs:** sealed predictions, historical logs and withheld evaluation data. **Outputs:** metrics.csv, costs.csv, recovery.svg, forecasts.svg, report.md.

- Verify hashes before scoring. Use one test sample per world independent of discovery. Compare methods on identical target datasets. Average search seeds and datasets within each world before paired bootstrapping. Record forecast MAE, signed bias, exact recovery, program length and time to first recovery. Count non-recoveries explicitly.
- Primary comparison for H2–H3 is exhaustive guided versus exhaustive outcome-only search on shifted composite worlds with six histories. For H4 compare evolutionary versus uniform search with attribution at 64 candidates. Report the other budgets as secondary. Compare the best available non-attribution controls separately.
- Proposed practical threshold for the next run is a 1 pp reduction in primary MAE with the paired 95% lower bound above zero. Require a gain over shuffled credit too. Only claim an evolutionary advantage if its own paired comparison clears zero and the gain survives a time-matched check. Compare actual cost at equal forecast error before recommending attribution.
- If exhaustive selection works but evolution fails, retain the abstraction hypothesis and reject the search heuristic. If shuffled feedback matches real credit, check leakage or lack of information. If oracle calibration fails, revisit the forecast model. If more histories win, restrict the use case to situations where new histories are genuinely costly.

## 5. Reproduce and verify

Unpack the companion ZIP and run from its root. Python 3.12 and NumPy 2.3.5 were used. The script declares its dependency inline. The first command uses uv to resolve the pinned dependency. On an offline machine with a matching installed NumPy, use the second command instead. Use a new output path each time.

```bash
uv run --python 3.12 discover.py rerun
# Offline alternative with NumPy already installed in the selected interpreter
uv run --offline --no-project python discover.py rerun
(cd rerun && sha256sum -c freeze.sha256)
diff -u reference/metrics.csv rerun/metrics.csv
```

The offline route was tested. Tiny numeric differences across platforms are possible. Check rounded metrics, 40 worlds, 38,400 prediction records and 30 metric rows. In metrics.csv the extra method is grouped with the six-history comparison. Its gain column is relative to six-history outcome search. Program indices are zero-based and column 10 is the label. The reference code is a single-process demonstration with logical separation. Agents A–D should enforce separate read permissions for a confirmatory experiment.

No Slurm job is required for this pilot. For larger runs, first profile a single world and verify reproducibility. Keep evaluation on the CPU unless profiling justifies a change. The planned agents should supply a uv project, uv.lock, unit tests and a per-world CLI before proposing a cluster array.
