# Forecast challenge accuracy from labelled training rows

For each world, use historical datasets to select one statistic and fit a forecast.
Apply it to each target training dataset before training its classifier. Fit each
world independently. Use zero-based indices and float64 arithmetic for scoring.

## 1. Generate a world

Cross each seed (development 200000–200009, final 300000–300049, inclusive)
with each kind (0 original, 1 composite). For exact replication use NumPy 2.3.5.
For each stream initialize `default_rng([seed, kind, stream_id])` once. Stream
IDs 0–8 in order are roles, histories, familiar, shifted, historical challenge,
test challenge, search, shuffle and development diagnostics.

Draw one cue permutation from roles with `permutation(10 + kind)`. Reuse it for
every dataset. Generate 390 histories, 32 familiar targets and 32 shifted targets
of 64 rows each. Generate one independent 1,024-row sample per challenge stream.
Use the following draw order within each dataset.

```text
if shifted: q = uniform(0.92, 0.99)
y = choice([-1, 1], n)
p = ten copies of 0.5 for a challenge, otherwise uniform(0.50, 0.90, 10)
p[0] = 0.85
if shifted: p[1] = q
if challenge: p[1] = 0
X = y[:, None] * where(random((n, 10)) < p, 1, -1)
if composite:
    z = copy(X[:, 1])
    u = choice([-1, 1], n)
    X[:, 1] = u
    append column u*z to X
return permuted X with y appended last, stored as int8
```

The audit expression multiplies the label by pre-permutation cue 1 in the
original world or cues 1 and 10 in the composite world. Map these indices into
the observed order. The latter product reconstructs the hidden cue since u² = 1.

## 2. Compute historical feedback

Let φ contain all cues, plus every distinct unordered cue pair product in
composite worlds. Exclude the label. For each training row set aᵢ = yᵢφ(xᵢ).
Sum aᵢ to obtain w. On each historical challenge row compute correctness
`(1 + sign(w · (y φ(x)))) / 2`. A tie earns 0.5. Average correctness to get
the historical outcome B. Reuse this challenge across all histories.

For the first 16 histories, compute credit cᵢ = B(w) − B(w − aᵢ) on the same
challenge. Initialize a separate RNG with the big-endian unsigned integer from
16 bytes of the shuffle stream. Permute each credit vector once in history order.

## 3. Select a statistic

Use the first h histories for h = 6 and 16. Enumerate increasing tuples of
1–3 observed columns including the label as an eligible column. Repeat with
maximum degree 2. This gives 231 and 66 programs in original worlds, 298 and
78 in composite worlds. For tuple P, let f be the row product and m its dataset
mean. Set Pearson correlation to zero if either vector is constant.

| Method | Fitness to maximize |
|---|---|
| Outcome | Absolute correlation of m with B across histories |
| Guided | Absolute value of the mean of signed correlations of f with c within each history |
| Shuffled, zero | Guided with permuted or all-zero credits |
| Error | Same averaging as guided, correlating challenge f with each classifier's challenge correctness |
| Hybrid | Outcome fitness plus guided fitness |
| Extra, extra6 | Outcome fitness over all 390 histories |

Break ties by shorter tuple then ascending lexicographic order. Exhaustively
evaluate each grammar once per feedback and history setting. Run extra and
extra6 only in the six-history comparison. Additional baselines use the mean
historical score, the largest cue–label product mean per dataset (expert), or
the audit expression (oracle).

## 4. Compare search strategies

For outcome, guided, shuffled and error, draw five paired seeds once per world
using `search.integers(2**63, size=5, dtype=uint64)`. For each seed initialize
a fresh RNG per strategy and setting. Both strategies draw the same permutation
of the length-then-lexicographic program list and evaluate its first 16 entries.

- Uniform takes the next unseen permutation entry at every step.
- Evolution does the same if a uniform draw is below 0.25. Otherwise choose
  uniformly among the four best seen programs. List all unseen legal tuples
  reachable by adding, deleting or replacing one column, in grammar order.
  Choose uniformly from this list, falling back to uniform exploration if empty.

Score each tuple once per path. Record the best at 16, 64 and 128 evaluations,
capped at grammar size. For degree-3 guided search also compare the last completed
prefix of each path at the earlier of the two 64th completion times (minimum one
candidate). Start wall and CPU clocks before RNG initialization.

## 5. Calibrate, freeze and score

Fit the winning statistic by ordinary least squares with intercept. For target
mean t, use `clip(mean(B) + slope * (t - mean(m)), 0, 1)`, where slope is the
centered cross-product of m and B divided by the centered sum of squares of m.
Use slope zero for constant m. Calibrate on h histories except extra uses 390
and extra6 uses six.

Give discovery anonymous training rows and historical feedback only. Compute
error correlations in the feedback process and the oracle in a separate audit
process. Freeze program identities, predictions, traces, input hashes and logs
with SHA-256 before any target fit. Verify seals and regenerated data hashes.
Train each target once and score it on the world's shared test challenge.

## 6. Estimate effects

Within each regime compute residuals as 100 × (forecast − accuracy). Average
absolute residuals for MAE and signed residuals for bias, first over targets,
then search replicates, then worlds. Record exact tuple selection separately
from ever evaluating it. Average first encounter times only across encounters.

For each comparison subtract method MAEs within each world in ascending seed
order. Draw `default_rng(9127).integers(N, size=(10000, N))` for N worlds.
Use the 2.5th and 97.5th percentiles of resampled mean differences.

The primary setting is shifted composite, six histories, degree 3. Require
exhaustive outcome MAE minus guided MAE ≥ 1 pp and positive lower bounds
against both outcome and shuffled. For evolution require positive lower bounds
for guided uniform MAE minus evolution MAE at both 64 candidates and equal time.
Count each full fit and deletion as one evaluation of 1,024 examples. Charge
64 training rows per fit and 64 contribution subtractions per deletion batch.
Report measured feedback CPU, search CPU and search wall time separately.

## Replication check

For composite development seed 200000, SHA-256 of history 0 in row-major
int8 bytes is `bbfc577722099869b1983b2ca6bb4085e4537b4c78a0fd765d336b1853ce433c`.
Its accuracy is 0.61181640625. Row 0 has credit 0.00341796875 and shuffled
credit −0.01171875. With six histories, exhaustive degree-3 guided search
selects (8, 10, 11). Its first familiar forecast is 0.5139227281723046 and
the observed accuracy is 0.5390625.
