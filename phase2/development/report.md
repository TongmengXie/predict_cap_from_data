# Does retaining training windows improve forecasts?

Development only, ten composite worlds. Compare predicted epoch-12 challenge accuracy from labelled rows using separate versus summed historical loss-weight derivatives. Each world fits its own models. Transfer across worlds remains untested.

Neutral gain 11.888 percentage points. Median absolute flip 0.3378 logits. Benchmark gate passed = True. Practical timing criterion met = False.

Shifted targets, 16 histories, products up to degree three. Gain is comparator mean absolute error minus resolved error in percentage points. Intervals resample worlds.

| Comparator | Error | Gain | 95% interval |
|---|---:|---:|---:|
| resolved | 3.068 | 0.000 | [0.000, 0.000] |
| summed | 3.074 | 0.006 | [-0.277, 0.293] |
| permuted | 3.087 | 0.019 | [-0.239, 0.297] |
| shuffled | 3.474 | 0.406 | [-0.032, 0.782] |
| mean | 3.191 | 0.123 | [-0.289, 0.500] |
| outcome | 3.756 | 0.688 | [0.366, 1.018] |
| maxima | 4.110 | 1.042 | [0.427, 1.940] |
| oracle | 3.720 | 0.652 | [0.303, 1.062] |

![Checkpoint means with paired world bootstrap intervals](checkpoints.svg)

Flipping a component can change multiple interactions. The curve cannot establish a mechanism.

## Interpretation and checks

Keeping the windows separate did not meet the one-percentage-point threshold.
The comparison with row-wise window permutation also includes zero. Although
resolved profiles improved on exhaustive outcome selection, the contrast with
a simple historical mean includes zero. The data give little reason to pay
for window identity for this particular forecast.

- Held-out row assignment achieved 56.2% balanced accuracy versus 25.8% for
  predicting the largest cluster, averaging 16 folds then ten worlds. Early
  and late challenge derivatives had mean within-fit rank correlation 0.918.
  Row descriptions transferred to some extent, while preserving time added
  little to this forecast.
- All sampled central differences passed at both steps. Across active window,
  checkpoint, condition and world cells the mean Spearman correlation with
  finite suppression was 0.9998. Mean cell median absolute discrepancy was
  0.0000192 nats per example and mean sign agreement was 99.32%, excluding
  650 pairs with either magnitude below 0.000001.
- The absolute flip gate passed, but the signed cue-aligned effect at epoch 12
  was 0.00012 logits [−0.00087, 0.00111]. Hidden probe balanced accuracy was
  50.23% versus 50.22% on raw inputs. Sensitivity to individual components
  gives weak evidence of reliance on the joint cue. Investigate this before
  adopting a confirmatory protocol.
- Per world the 48 historical fits averaged 0.11 seconds, reverse passes
  0.81 seconds and 9,216 suppression replays 42.68 seconds. These timings
  exclude probe fitting, calibration and target inference.

## Execution record

Ran the historical profiler, forecast, isolated prediction check, score and
report commands in the [guide](../README.md) with one numerical thread.
All ten forecast folders were sealed before target fitting. The deployment
check reproduced 17,920 non-oracle predictions from fitted models and reversed
labelled rows. A cache-free repeat of world 400000 matched historical derivatives,
replays, audit values, schedules, forecasts, target initializations and scores.
A separate calculation from raw records reproduced the primary table and
intervals. These are local repeatability checks. No independent external
replication or final evaluation has been conducted.

[Validation](validation.csv) · [Suppression agreement](agreement.csv) ·
[Assignment](assignment.csv) · [All contrasts](gains.csv) · [Per-world results](worlds.csv) ·
[Costs](costs.csv) · [Example manifest](example_run.json) · [Checksums](checksums.sha256)
