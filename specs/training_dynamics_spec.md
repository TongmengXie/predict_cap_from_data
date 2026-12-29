# Do training-window sensitivities improve forecasts of classifier accuracy?

Phase 2 implementation specification • Proposed experiment • No new results

## 1. End state and decision

Given a new labelled training dataset, predict a specified classifier's final accuracy on a challenge distribution before training that classifier. The learner and schedule are fixed. During discovery, use previous training trajectories to find recurring patterns of which examples help or hurt, and when. At forecast time, only labelled training rows and frozen historical models are available.

The phase ends with a reproducible answer to **whether keeping the time structure of attribution improves prediction over collapsing it**. Either sign of the result is useful. A plot of changing derivatives alone is insufficient.

Work backwards from four deliverables.

| Decision | Required evidence | Implementation dependency |
|---|---|---|
| Does timing help forecast? | Paired errors for new datasets, under matched data and calibration budgets | Frozen forecasts with and without window identity |
| Is the learned description reusable? | Out-of-sample assignment of new rows to historical profile groups | A row classifier using observed inputs and labels only |
| Do derivatives predict actual interventions? | Agreement with small perturbations and separate finite suppression results | Differentiation through training plus deterministic replay |
| What changed during learning? | Matched measurements of behaviour and hidden activations across checkpoints | An iterative learner with reproducible training order |

Read AGENTS.md alongside this spec. All proposed filenames and commands below describe work to implement. Leave the previous experiment and its seals intact.

## 2. Why change the learner?

The existing generator.py and credit.py form weights by adding signed row features. Exact leave-one-out attribution subtracts one row contribution and remeasures challenge accuracy. This is an excellent arithmetic check. The final sum is unchanged by reordering. A prefix curve can change as rows arrive, but it cannot show that presenting the same row earlier affected the final result under this rule.

Use exact differentiation through finite stochastic gradient descent (SGD) first. This asks how changing the weight of an observed training example in a specified window changes a later score along that training path. Retain replay as the reference for finite interventions. Defer local Bayesian influence functions (BIF). Those ask how a chosen local posterior expectation responds to data reweighting around a checkpoint. They can be compared across checkpoints, but require specification of the local distribution and sampling diagnostics. Neither quantity is automatically a substitute for the other.

## 3. Hypotheses in plain English

1. **Time dependence.** Giving the same training row slightly more weight early versus late can have different effects on the same final challenge loss. Compare matched rows. A global decay with time alone does not establish a change in which rows matter.
2. **Transfer of row descriptions.** Rows with similar effects across time and evaluation conditions may share observable features. A rule learned on past rows should assign new rows better than a frequency-only baseline.
3. **Incremental forecast value, primary.** Preserving window identity during discovery reduces held-out forecast error compared with using summed sensitivities. A separate comparison with outcome-only selection tests whether attribution is useful at all.
4. **Developmental interpretation, exploratory.** Changes in reliance on the planted cue may coincide with changes in its linear decodability from hidden activations. Measure both independently. Coincidence does not establish mediation or a discrete developmental transition.

## 4. Minimal benchmark

Reuse the original and composite synthetic generators and the challenge definition. Keep the original case for debugging. The primary experiment is the composite case with 11 binary input columns, one binary label, and 64 labelled rows per dataset. Two individually uninformative columns jointly encode the unreliable cue. The new learner sees raw inputs only. The existing learner explicitly supplies pairwise products, so its performance is not an architecture-matched comparison.

- These design choices and thresholds are proposals, not previously observed results. Use 10 development worlds (400000–400009) and 50 independent final worlds (500000–500049). Each world has a fixed anonymous column permutation. Fit all discovery and calibration procedures separately within a world. This tests transfer to new datasets within the same world.
- Use 16 historical datasets per world, with the first six as a scarcity analysis. Use 32 familiar and 32 shifted target datasets per world. Preserve the repository's cue frequency ranges and independent historical and final challenge draws. Add a neutral evaluation distribution where the stable cue stays 85% reliable and all other underlying cues match labels with probability 0.5. Use independent seeds and 1,024 rows per evaluation condition. No evaluation rows enter SGD.
- Train a one-hidden-layer MLP with 16 tanh units, biases, Xavier-uniform weights, zero biases and one logit. Use float64, binary cross-entropy with logits and plain SGD, learning rate 0.05, batch size 16, 12 epochs, no momentum, augmentation, dropout or weight decay. Each row appears once per epoch. Save initialisation and permutations. Use three independent learner seeds per dataset for both historical and target scores. Pair all intervention runs to the original seed. Derive streams independently from world, dataset, split and replicate IDs.
- Prespecified windows are epochs 1–4, 5–8, 9–12. Observe checkpoints at initialisation and epochs 4, 8 and 12. Call them windows and checkpoints until there is independent evidence of developmental stages.
- **Development gate:** verify learning, variation and shortcut reliance before freezing. Compare final versus initial neutral accuracy and the final effect of flipping the joint cue on matched inputs. If neutral accuracy does not improve by at least 5 pp on average or the median absolute flip effect on logits is below 0.05, diagnose the benchmark on development data. Record any changes in a new protocol version. Do not interpret a learner that ignores the cue as a failed attribution method.

## 5. Define the effect before estimating it

For row i and exposure window w, attach a scalar weight a[i,w] initially equal to one to each occurrence of that row in that window. Divide weighted minibatch loss by the original batch size. Keep the remaining examples, order, step count and learning rates unchanged. Use negative mean evaluation cross-entropy as utility U. Higher is better. Accuracy is the eventual forecast target. Its discrete derivative is unsuitable for this calculation.

For evaluation condition b and checkpoint t, compute

```text
S[i,w,b,t] = derivative of U[b,t] with respect to a[i,w], at all weights = 1
R[i,w,b,t] = U[b,t](all weights = 1) - U[b,t](only a[i,w] = 0)
```

Positive S means that increasing the row weight locally improves utility. Positive R means that suppressing its gradient contribution for that window hurts utility. R is a finite, schedule-preserving intervention. It differs from deleting a row and reshuffling the dataset. A change from −0.40 to −0.46 when suppressed gives R = +0.06 nats per evaluation example.

Implement functional SGD with reverse-mode autodifferentiation through every update, including parameter dependence of later gradients. Use PyTorch with create_graph=True or an independently tested equivalent. No Hessian approximation in the reference. A window later than t must have zero effect. Store structural zeros separately from missing observations.

**Two distinct comparisons**

- Fix t at epoch 12 and vary w. This estimates the importance of training time for final behaviour. It is the primary analysis.
- Fix w at epochs 1–4 and vary t across 4, 8 and 12. This measures persistence of an early perturbation. It cannot answer the first question alone.

**Validation.** On a fixed sample of eight historical rows per window from the first two historical datasets in each development world, seed 0, compute centred finite differences with step 0.001 and 0.0001. Require absolute error ≤ 1e−6 + 1e−3 times the absolute reference derivative at the smaller step for at least 99% of entries. Investigate every systematic sign or scaling discrepancy. Check that summed window derivatives equal the derivative under a single shared weight per row. Test future-window zeros, identity replay and seed reproducibility. Separately report Spearman correlation, median absolute discrepancy and sign agreement of S versus R, excluding values below 1e−6 in either magnitude from sign agreement and reporting excluded counts. Large finite discrepancies limit interpretation as deletion effects even when gradients pass.

## 6. Turn historical sensitivities into a measurable dataset description

This is the discovery experiment. No generator role indices enter it.

1. For each historical row average signed S over learner seeds at epoch 12. Concatenate three windows by two conditions into a six-dimensional profile. Standardise each coordinate using training-history rows only. Map zero-variance coordinates to zero.
2. Pool historical profiles within a world. Cluster using k-means with k = 4, 20 initialisations and a fixed seed. Save centroids in original units, occupancy and stability under resampling whole datasets. These are empirical groups, not established semantic concepts.
3. Fit a depth-four decision tree, minimum leaf size eight, using the raw labelled row and all distinct two- and three-column products as predictors of group ID. This retains the original bounded vocabulary. The clustering is bottom-up. The vocabulary, k, and averaging are analyst choices. Use class probabilities at the leaves. Fit the tree with Gini impurity, best-split selection and random seed 87. Use seed 87 for k-means as well.
4. Describe a new dataset by its mean predicted group probabilities. Drop the last redundant coordinate. Fit ridge regression on standardised dataset summaries, with unpenalised intercept and penalty 1 on the sum-of-squares objective. Clip predicted accuracies to [0,1]. Train the entire pipeline inside each historical leave-one-dataset-out fold for diagnostics, then refit on all histories. Never use observed group counts as forecast inputs during calibration if new data will only have predicted counts.
5. Evaluate row assignment on held-out historical datasets by assigning their true profiles to training centroids and measuring balanced accuracy over represented classes. Compare with predicting the largest training cluster. Log absent classes. Group indices are arbitrary across folds. Do not compare raw cluster numbers across worlds.

**Matched controls** use identical splits, seeds and target scores. For the primary comparison, sum S over windows before standardisation, producing two coordinates. Keep k, tree, group aggregation and ridge calibration identical. Also permute the three windows independently per row with the same permutation for both behaviours, preserving the profile values but destroying shared timing. A single global permutation is only a relabelling. Shuffle entire profiles across rows within each historical dataset as a separate negative control.

Include a historical mean and the repository's outcome-only exhaustive product selection fitted to the new learner's scores. Add a top-down comparator that uses the largest cue–label agreement and the largest pair-product–label agreement in each dataset, calibrated with the same ridge procedure. Keep a planted-expression comparator for audit only. Compare a matched design without triple products. Do not add evolutionary optimisation until the value of time information has been isolated.

## 7. Separate behavioural dynamics from representation change

An audit-only module may access planted identities. At each checkpoint use independent neutral inputs to fit an L2-regularised linear probe for the hidden cue on frozen hidden activations. Use separate probe-fit and probe-test samples of 1,024 rows, training-only standardisation, penalty 1, and report held-out balanced accuracy against raw-input and initialisation controls. For a behavioural reliance measure, flip one of the two component signs on matched examples and record mean absolute logit change, averaging across both choices. Also report the signed change aligned with the original cue. This manipulation can affect other learned interactions. It does not isolate a unique internal mechanism.

Report checkpoint curves with world-level uncertainty. Keep all audit features out of discovery. If no change is visible, report that. Claims about abrupt transitions require denser checkpoints and a separately validated change-point analysis.

## 8. Scoring, stopping rules and cost

Primary endpoint is final challenge classification accuracy, averaging three learner seeds per target dataset, with half credit for a tied logit. Primary split is shifted composite, 16 histories. Compute forecast MAE in percentage points as 100 × mean(|predicted accuracy − observed accuracy|), first over target datasets within a world and then equally over worlds. Positive gain = collapsed-window MAE minus window-resolved MAE. Use 10,000 paired bootstrap resamples of 50 worlds, seed 87, reporting the 2.5th and 97.5th percentiles. Never count rows, training seeds or target datasets as independent worlds. Stop on missing pairs or nonfinite forecasts.

- Proposed practical threshold before final data: gain at least 1 pp with lower interval bound above zero. Require lower MAE than the row-wise window permutation control to support a timing interpretation. Report paired intervals against outcome-only and shuffled-profile controls. A gain over the collapsed baseline alone does not establish superiority to outcome-only prediction.
- Show familiar versus shifted performance, signed bias, per-world distributions, training time, attribution time, replay count, memory peak, calibration time and inference cost separately. If attribution is accurate but group assignment fails, the issue is transfer from rows to profiles. If assignment succeeds but forecast gains vanish, timing may be redundant for this target.
- No claim about open-ended property invention, general capabilities, safety, biological models or causal mechanisms follows from this benchmark. A negative result with valid controls completes the phase.

## 9. Implementation handoff

Place new code in a separate phase2 package. Keep legacy results and lock reproducible. Pin Python 3.12 and dependencies with uv, recording the new lock and CPU thread count. Use a separate uv project if the existing seal includes the root lock. Respect existing final-run permission checks.

| Owner | Deliverable | Acceptance condition |
|---|---|---|
| A — benchmark | Protocol, split manifest, deterministic trainer, checkpoint and audit-only probe module | Same-seed replay, no role leakage, development gate recorded |
| B — attribution | Signed derivatives, finite interventions, validation table | Finite-difference, tied-weight and temporal tests pass |
| C — discovery | Cluster centroids, assignment rules, summary features, calibrated forecasts and controls | New-dataset forecast succeeds with learner, evaluation sets and truth unavailable |
| D — evaluation | Hash-verified scoring, paired metrics, cost report, human summary and figures | Recompute one world from raw records and reproduce aggregate scores |

Proposed command contract, from the new project directory after implementation:

```bash
uv sync --locked --python 3.12
uv run python -m unittest discover -v
uv run python -m phase2 validate --world 400000
uv run python -m phase2 forecast --world 400000 --output runs/dev-400000
uv run python -m phase2 score --run runs/dev-400000
uv run python -m phase2 report --split development --root runs
```

Expose independent options for learner, attribution estimator, exposure windows, evaluation checkpoints, profile aggregation, discovery method and calibration. Validate combinations. Forecast runs must include all controls by default. Archive protocol, environment, revision, raw forecasts, program or tree definitions and hashes before target training. Prove that held-out scores or generator roles cannot change predictions. Only after profiling a development world should an agent supply a Slurm array script and submission command for long runs. No cluster run is required to review this specification.

## 10. Method references

- [Existing implementation](https://github.com/TongmengXie/predict_cap_from_data) — generator.py, credit.py, search.py and report.py.
- [Iliad B.5, sections 1, 3 and 4](https://iliad-intensive.org/learning/data-attribution/) — counterfactuals, Bayesian influence and training unrolling.
- [Lee et al., Influence Dynamics and Stagewise Data Attribution](https://arxiv.org/abs/2510.12071) — motivates tracking changes in influence over learning.
- [Kreer et al., Bayesian Influence Functions for Hessian-Free Data Attribution](https://arxiv.org/abs/2509.26544) — local posterior alternative.
- [Bae et al., Training Data Attribution via Approximate Unrolled Differentiation](https://arxiv.org/abs/2405.12186) — potential later approximation for longer trajectories.
