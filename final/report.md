# Attribution discovery · final

50 seeds per world type. Positive gains favour the second method. Intervals use 10,000 paired resamples of world means after averaging targets and search seeds.

## Forecast error on shifted composite datasets

| Method | MAE (pp) | Bias (pp) | Recovery | Evaluations | Acquisition + search CPU (ms) |
|---|---:|---:|---:|---:|---:|
| mean | 12.809 | +12.808 | 0% | 6 | 1.51 |
| expert | 13.043 | +12.941 | 0% | 6 | 1.51 |
| outcome | 8.720 | +5.815 | 44% | 6 | 14.73 |
| guided | 2.890 | -0.333 | 100% | 390 | 18.47 |
| shuffled | 12.918 | +12.878 | 0% | 390 | 18.39 |
| zero | 12.735 | +12.468 | 0% | 6 | 15.45 |
| error | 13.602 | +13.519 | 0% | 6 | 26.89 |
| hybrid | 2.890 | -0.333 | 100% | 390 | 27.01 |
| oracle | 2.890 | -0.333 | 100% | 6 | 1.51 |
| extra6 | 2.890 | -0.333 | 100% | 390 | 59.86 |
| extra | 2.184 | +0.014 | 100% | 390 | 59.86 |

## Paired reductions in MAE

| Comparison | Gain (pp) | 95% interval |
|---|---:|---:|
| Outcome → guided | 5.829 | [4.082, 7.703] |
| Shuffled → guided | 10.028 | [9.174, 10.912] |
| error → guided | 10.712 | [9.583, 11.882] |
| extra6 → guided | 0.000 | [0.000, 0.000] |
| extra → guided | -0.706 | [-0.977, -0.456] |
| oracle → guided | 0.000 | [0.000, 0.000] |
| Outcome → guided, 16 histories | 0.000 | [0.000, 0.000] |
| Outcome → guided, familiar | 3.446 | [2.173, 5.111] |
| Outcome → guided, no triples | 1.112 | [0.068, 2.156] |
| Outcome → guided, original | 5.979 | [4.356, 7.573] |
| Uniform → evolution, 16 | 0.000 | [0.000, 0.000] |
| Uniform → evolution, 64 | 1.555 | [0.779, 2.345] |
| Uniform → evolution, 128 | 3.674 | [3.019, 4.331] |
| Uniform → evolution, time | -1.029 | [-1.554, -0.486] |

## Decision checks

The practical threshold passed. The evolutionary advantage check failed.
Secondary comparisons are exploratory.

![Recovery](recovery.svg)

![Forecast error](forecasts.svg)

The interaction test hides the unreliable cue in a product of two marginally uninformative columns. The exhaustive line uses all 298 programs at every point. The time comparison truncates both paths at the earlier 64th completion. Timing varies with machine load.

CPU estimates cover historical learner evaluation and selection. They exclude data acquisition, process startup, calibration and output. Historical error pays for the shared summary of all 16 histories. Analytical deletion reuses contributions. Equal evaluation counts can have different costs. No purchase recommendation follows without costs for obtaining distinct histories.
