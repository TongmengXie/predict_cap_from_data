# Research conventions for coding agents

Apply these rules to every new experiment, CLI, configuration, table, figure, commit summary and explanation in this repository. Preserve existing sealed results. Translate legacy names in a versioned export or glossary instead of changing historical files.

## State the measurement before naming it

Before writing code, write one sentence specifying the observational unit, what changes, what stays fixed, what is measured, the comparison and the time of measurement. If a name could describe two distinct quantities in that sentence, change it. Use established terms from the relevant field. Define every abbreviation on first use in prose.

- Separate the **intervention** from its **estimator**. A derivative at weight one and a replay at weight zero are different measurements. Give each its own column, sign convention and test.
- Separate the **time of intervention** from the **time of evaluation**. Use explicit units such as epoch or optimiser update. Reserve developmental stage for evidence of a change in learned behaviour or representation, supported by a specified detection rule.
- Separate **what is learned**, **how candidates are generated**, **how candidates are ranked**, and **what is forecast**. Store these as independent fields. Calling a search evolutionary requires a population or parent-selection rule, variation operator, budget and comparator.
- Use the narrowest supported claim. A classifier's accuracy under one synthetic shift is an observed task score. A recovered index tuple is an exact match to a planted expression. Neither establishes general capability, a unique mechanism, safety or transfer.
- Define every metric with its formula, units, direction, denominator, averaging order, missing-value policy and independent uncertainty unit. Use fractions for stored accuracies and percentage points for differences multiplied by 100. Distinguish percentage changes from percentage-point differences.
- Name code by the operation and data it consumes. In narrow scopes conventional symbols are fine. Put long combinations of experimental factors in typed configuration fields instead of encoding them in filenames.

## Examples to generalise

| Ambiguous wording | Precise alternative | Required qualification |
|---|---|---|
| correct property discovered | exact planted-expression recovery rate | Fraction of synthetic worlds selecting the generator's index tuple. Other predictive rules can exist. |
| prediction error | mean absolute error of final challenge accuracy (pp) | State the target split, weighting and number of independent worlds. |
| influence | derivative of final challenge utility with respect to one training loss weight | State the operating weight and the training window. |
| credit | change in accuracy after leaving one row out | Full minus omitted, exact for the additive learner only. |
| guided, better, SOTA | selection by within-dataset correlation with leave-one-out effects | Name the comparator, resource budget and uncertainty for any improvement. |
| stage effect | difference between early and late loss-weight derivatives | Give both epoch ranges and the fixed endpoint. |
| bottom-up discovery | clustering rows by training-window sensitivity profiles | State the inputs, clustering method and how new rows are assigned. |

## Completion checks

1. Deliver a machine-readable metric dictionary and validate result-table headers against it. Use separate columns for protocol version, data split, learner, history count, intervention, estimator, window, endpoint, feature construction, search strategy, calibration and budget. Use explicit nulls for inapplicable fields.
2. Include a hand-checkable example with an expected sign and units. Inspect one generated table and figure for the same names as the code. Report discrepancies before interpreting results.
3. Label proposed, executed and independently reproduced work separately. Record commands, revision, environment lock, seeds, data hashes and whether forecasts were frozen before scoring. Report failed checks and negative results.
4. In a human summary, lead with the scientific question, concrete operation, comparison and limitation. Replace unsupported phrases such as “discovers structure” with the actual operation. A reader should be able to tell what the program knew before prediction.
5. Use uv and the project lock. Run tests before long runs. Produce a profiled one-world command before recommending Slurm. Do not change approved protocols or launch restricted final runs without satisfying the repository's approval checks.
