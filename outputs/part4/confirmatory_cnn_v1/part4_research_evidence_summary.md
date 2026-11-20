# Part 4 — Research Evidence Summary

Generated from saved Part 3 predictions and metrics and Part 4 analysis outputs. **Not an IEEE manuscript.**

## RQ1 — Random versus unseen-run score gaps

Numbers are mean random-minus-run **accuracy differences in percentage points**, over three seeds. Positive values indicate higher random-split accuracy.

| target | RandomForest | XGBoost | MiniRocket | CNN_V1 |
|---|---|---|---|---|
| cooler | -0.1 | 2.5 | 1.73 | -0.1 |
| valve | 42.58 | 15.1 | 2.21 | 12.23 |
| pump | -0.11 | -0.46 | 1.38 | 1.74 |
| accumulator | 36.12 | 33.84 | 15.51 | 27.29 |

Interpretation: Some fault/model combinations show large positive gaps, especially Valve and Accumulator. Others show small or negative gaps. Because train/test cohorts differ across protocols, these gaps quantify protocol sensitivity, not a causal leakage percentage.

## RQ2 — Neighbor similarity, temperature, and temporal exclusion

# RQ2 — Mechanisms behind evaluation-protocol sensitivity

- **Neighbor availability:** In internal validation, 69.1% of random-split nearest training neighbors belonged to the same derived run, compared with 0% under run separation (by construction). Nearest neighbors within five cycles occurred in 53.1% versus 9.8% of validation examples. This demonstrates increased access to nearby/same-run observations, **not proven memorization**.
- **Temperature features:** Removing temperature features changed run-separated RF validation Macro F1 by +2.85 percentage points for Valve and -3.62 points for Accumulator. The mixed pattern does not support a universal acquisition-time temperature shortcut.
- **Temporal exclusion, size-matched control:** Embargo-minus-control Macro F1 differences were -1.48 points for Valve and -1.33 points for Accumulator. These provide limited additional evidence consistent with local dependence under the tested validation protocol; they do not isolate a single causal mechanism.
- **Near/far correctness:** Descriptive associations depend on fault target and split. They can reflect operating-condition or class-composition differences.

**Answer:** Random splitting exposes models to more observations from the same run and nearby acquisition cycles. Some controlled evidence is consistent with local dependence, especially for Valve and Accumulator. The evidence does not conclusively establish memorization, and temperature-related shortcuts are not a universal explanation.

**Scope:** The mechanistic analyses use Part 3 internal-development Random Forest diagnostics. They are not tests of CNN V1, MiniRocket, or XGBoost shortcut reliance. No new hyperparameter tuning or training was performed here.


## RQ3 — Unseen-combination held-out Macro F1

| target | RandomForest | XGBoost | MiniRocket | CNN_V1 |
|---|---|---|---|---|
| cooler | 0.997 | 0.899 | 0.998 | 0.998 |
| valve | 0.463 | 0.747 | 0.96 | 0.751 |
| pump | 0.995 | 0.99 | 0.93 | 0.934 |
| accumulator | 0.885 | 0.885 | 0.865 | 0.554 |

Interpretation: Combination-grouped testing measures generalization to unseen **joint component-condition tuples**, not necessarily unseen target classes. The evaluation partitions differ from random testing. The primary CNN is the original fixed CNN V1; tuned CNN V2 remains exploratory.

## RQ4 — Later-period held-out Macro F1

| target | RandomForest | XGBoost | MiniRocket | CNN_V1 |
|---|---|---|---|---|
| cooler | N/A | N/A | N/A | N/A |
| valve | 0.579 | 0.719 | 0.919 | 0.785 |
| pump | 1.0 | 1.0 | 0.85 | 0.835 |
| accumulator | 0.117 | 0.101 | 0.272 | 0.033 |

Interpretation: Chronological Accumulator remains difficult, but Cooler has only one test class, so full-class Cooler Macro F1 is N/A. The same chronological test period is reused for three seeds, not three independent time windows.

## Methodological safeguards and limitations

- Random/Run/Combination/Time refer to **different test-cohort definitions**; differences can reflect class and run difficulty in addition to temporal dependence.
- Run IDs are consecutive constant-label segments, not independently verified machine-run recording sessions.
- Three seeds characterize sensitivity to splits and model randomness; they are **not independent dataset replications**.
- RQ2 controls are mainly Random Forest internal-development analyses and cannot demonstrate how other model families use shortcuts.
- No models were trained or retuned in Part 4.
- The original fixed CNN V1 baseline now has all 48 experiments; however, its full grid was completed after earlier exploratory CNN V2 results were observed. Report this chronology honestly. CNN V2 remains supplementary/exploratory.
- The reported analyses address the four RQs but do not themselves validate a deployed industrial diagnostic system.

## Next stage

Use this evidence summary and the generated tables/figures to draft the IEEE-format paper **after reviewing the confirmed main CNN V1 comparison and obtaining the manuscript template**.
