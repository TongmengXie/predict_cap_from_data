# Attribution discovery · development

10 seeds per world type. Positive gains favour the second method. Intervals use 10,000 paired resamples of world means after averaging targets and search seeds.

## Forecast error on shifted composite datasets

| Method | MAE (pp) | Bias (pp) | Recovery | Evaluations | Acquisition + search CPU (ms) |
|---|---:|---:|---:|---:|---:|
| mean | 11.231 | +11.230 | 0% | 6 | 1.39 |
| expert | 11.189 | +11.178 | 0% | 6 | 1.39 |
| outcome | 7.717 | +5.987 | 30% | 6 | 14.53 |
| guided | 3.096 | +0.168 | 100% | 390 | 18.32 |
| shuffled | 11.586 | +11.520 | 0% | 390 | 18.28 |
| zero | 11.149 | +10.933 | 0% | 6 | 15.44 |
| error | 11.890 | +11.864 | 0% | 6 | 26.73 |
| hybrid | 3.096 | +0.168 | 100% | 390 | 26.99 |
| oracle | 3.096 | +0.168 | 100% | 6 | 1.39 |
| extra6 | 3.096 | +0.168 | 100% | 390 | 60.23 |
| extra | 1.972 | -0.103 | 100% | 390 | 60.23 |

## Paired reductions in MAE

| Comparison | Gain (pp) | 95% interval |
|---|---:|---:|
| Outcome → guided | 4.620 | [2.156, 7.409] |
| Shuffled → guided | 8.490 | [6.505, 10.245] |
| error → guided | 8.793 | [6.114, 11.542] |
| extra6 → guided | 0.000 | [0.000, 0.000] |
| extra → guided | -1.124 | [-1.974, -0.422] |
| oracle → guided | 0.000 | [0.000, 0.000] |
| Outcome → guided, 16 histories | 0.000 | [0.000, 0.000] |
| Outcome → guided, familiar | 3.075 | [1.704, 4.341] |
| Outcome → guided, no triples | 0.759 | [-0.967, 2.773] |
| Outcome → guided, original | 3.558 | [0.235, 7.043] |
| Uniform → evolution, 16 | 0.000 | [0.000, 0.000] |
| Uniform → evolution, 64 | 1.597 | [0.305, 2.991] |
| Uniform → evolution, 128 | 1.224 | [-0.581, 3.099] |
| Uniform → evolution, time | -1.048 | [-2.416, 0.289] |

## Decision checks

The practical threshold passed. The evolutionary advantage check failed.
Development comparisons are exploratory.

![Recovery](recovery.svg)

![Forecast error](forecasts.svg)

The interaction test hides the unreliable cue in a product of two marginally uninformative columns. The exhaustive line uses all 298 programs at every point. The time comparison truncates both paths at the earlier 64th completion. Timing varies with machine load.

CPU estimates cover historical learner evaluation and selection. They exclude data acquisition, process startup, calibration and output. Historical error pays for the shared summary of all 16 histories. Analytical deletion reuses contributions. Equal evaluation counts can have different costs. No purchase recommendation follows without costs for obtaining distinct histories.
