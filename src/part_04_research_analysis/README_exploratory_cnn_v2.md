# Part 4 — Research Analysis and Scientific Conclusions

This stage consolidates the previously generated experimental
evidence for four research questions.

- **Notebook:** `notebooks/04_research_analysis.ipynb`
- **Results:** `outputs/part4/tables/`
- **Figures:** `outputs/part4/figures/`
- **Audit:** `outputs/part4/audits/`
- **Method:** Analysis of saved results; no model retraining

The final audit verified 192 saved prediction files against
the recorded test metrics and 12 split configurations.

## Research findings

Generated from saved Part 3 predictions and metrics and Part 4 analysis outputs. **Not an IEEE manuscript.**

## RQ1 — Random versus unseen-run score gaps

Numbers are mean random-minus-run **accuracy differences in percentage points**, over three seeds. Positive values indicate higher random-split accuracy.

| target | RandomForest | XGBoost | MiniRocket | CNN_V2 |
|---|---|---|---|---|
| cooler | -0.1 | 2.5 | 1.73 | 0.63 |
| valve | 42.58 | 15.1 | 2.21 | 0.0 |
| pump | -0.11 | -0.46 | 1.38 | -0.68 |
| accumulator | 36.12 | 33.84 | 15.51 | 47.38 |

Interpretation: Some fault/model combinations show large positive gaps, especially Valve and Accumulator. Others show small or negative gaps. Because train/test cohorts differ across protocols, these gaps quantify protocol sensitivity, not a causal leakage percentage.

## RQ2 — Neighbor similarity, temperature, and temporal exclusion

# RQ2 — Mechanisms behind evaluation-protocol sensitivity

- **Neighbor availability:** In internal validation, 69.1% of random-split nearest training neighbors belonged to the same derived run, compared with 0% under run separation (by construction). Nearest neighbors within five cycles occurred in 53.1% versus 9.8% of validation examples. This demonstrates increased access to nearby/same-run observations, **not proven memorization**.
- **Temperature features:** Removing temperature features changed run-separated RF validation Macro F1 by +2.85 percentage points for Valve and -3.62 points for Accumulator. The mixed pattern does not support a universal acquisition-time temperature shortcut.
- **Temporal exclusion, size-matched control:** Embargo-minus-control Macro F1 differences were -1.48 points for Valve and -1.33 points for Accumulator. These provide limited additional evidence consistent with local dependence under the tested validation protocol; they do not isolate a single causal mechanism.
- **Near/far correctness:** Descriptive associations depend on fault target and split. They can reflect operating-condition or class-composition differences.

**Answer:** Random splitting exposes models to more observations from the same run and nearby acquisition cycles. Some controlled evidence is consistent with local dependence, especially for Valve and Accumulator. The evidence does not conclusively establish memorization, and temperature-related shortcuts are not a universal explanation.

**Scope:** The mechanistic analyses use Part 3 internal-development Random Forest diagnostics. They are not tests of CNN V2, MiniRocket, or XGBoost shortcut reliance. No new hyperparameter tuning or training was performed here.


## RQ3 — Unseen-combination held-out Macro F1

| target | RandomForest | XGBoost | MiniRocket | CNN_V2 |
|---|---|---|---|---|
| cooler | 0.997 | 0.899 | 0.998 | 0.998 |
| valve | 0.463 | 0.747 | 0.96 | 0.998 |
| pump | 0.995 | 0.99 | 0.93 | 0.95 |
| accumulator | 0.885 | 0.885 | 0.865 | 0.668 |

Interpretation: Combination-grouped testing measures generalization to unseen **joint component-condition tuples**, not necessarily unseen target classes. The evaluation partitions differ from random testing. CNN V2 is exploratory.

## RQ4 — Later-period held-out Macro F1

| target | RandomForest | XGBoost | MiniRocket | CNN_V2 |
|---|---|---|---|---|
| cooler | N/A | N/A | N/A | N/A |
| valve | 0.579 | 0.719 | 0.919 | 0.973 |
| pump | 1.0 | 1.0 | 0.85 | 1.0 |
| accumulator | 0.117 | 0.101 | 0.272 | 0.033 |

Interpretation: Chronological Accumulator remains difficult, but Cooler has only one test class, so full-class Cooler Macro F1 is N/A. The same chronological test period is reused for three seeds, not three independent time windows.

## Methodological safeguards and limitations

- Random/Run/Combination/Time refer to **different test-cohort definitions**; differences can reflect class and run difficulty in addition to temporal dependence.
- Run IDs are consecutive constant-label segments, not independently verified machine-run recording sessions.
- Three seeds characterize sensitivity to splits and model randomness; they are **not independent dataset replications**.
- RQ2 controls are mainly Random Forest internal-development analyses and cannot demonstrate how other model families use shortcuts.
- No models were trained or retuned in Part 4.
- The CNN V2 grid was produced by a post-hoc exploratory refinement and must not be presented as a fully pre-specified, untuned CNN comparison. Obtain supervisor approval or run the original frozen CNN V1 protocol where required.
- The reported analyses address the four RQs but do not themselves validate a deployed industrial diagnostic system.

## Next stage

Use this evidence summary and the generated tables/figures to draft the IEEE-format paper **after the manuscript template and protocol compliance question are resolved**.

## Figures

### RQ1 — Random vs Run
![RQ1 — Random vs Run](../../outputs/part4/figures/rq1_accuracy_gaps_with_variability.png)

### RQ2 — Neighbor Similarity
![RQ2 — Neighbor Similarity](../../outputs/part4/figures/rq2_nearest_neighbor_proximity.png)

### RQ2 — Temperature Ablation
![RQ2 — Temperature Ablation](../../outputs/part4/figures/rq2_temperature_comparison.png)

### RQ2 — Temporal Exclusion
![RQ2 — Temporal Exclusion](../../outputs/part4/figures/rq2_temporal_exclusion_comparison.png)

### RQ2 — Proximity and Correctness
![RQ2 — Proximity and Correctness](../../outputs/part4/figures/rq2_proximity_accuracy_comparison.png)

### RQ3 — Unseen Combinations
![RQ3 — Unseen Combinations](../../outputs/part4/figures/rq3_unseen_combination_macro_f1.png)

### RQ4 — Chronological Accuracy
![RQ4 — Chronological Accuracy](../../outputs/part4/figures/rq4_chronological_accuracy.png)

### RQ4 — Chronological Macro F1
![RQ4 — Chronological Macro F1](../../outputs/part4/figures/rq4_chronological_macro_f1.png)

### Model Robustness — Run-Based Macro F1
![Model Robustness — Run-Based Macro F1](../../outputs/part4/figures/run_macro_f1_heatmap.png)
