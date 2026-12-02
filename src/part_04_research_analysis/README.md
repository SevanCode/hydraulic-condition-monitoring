# Part 4 — Research Analysis (primary comparison: frozen CNN V1)

**Project:** Hydraulic System Condition Monitoring  
**Analysis notebook:** [`06_part4_refresh_with_cnn_v1.ipynb`](../../notebooks/06_part4_refresh_with_cnn_v1.ipynb)  
**Outputs:** [`outputs/part4/confirmatory_cnn_v1/`](../../outputs/part4/confirmatory_cnn_v1/)  
**Prediction-level source:** [`confirmatory_four_model_test_metrics.csv`](../../outputs/part3/cnn_v1_confirmatory/tables/confirmatory_four_model_test_metrics.csv)

> This is the **updated main four-model comparison**: Random Forest, XGBoost, MiniRocket, and **original frozen CNN V1**. CNN V2 is retained as **supplementary exploratory work**. The V1 settings were documented in the original frozen protocol, but the full V1 grid was completed *after* exploratory V2 results had been observed. Do not present this as a wholly prospective, blinded study.

## What changed from the earlier Part 4 report?

The initial Part 4 analysis used CNN V2 as the fourth model. We subsequently completed CNN V1 across all 48 target/split/seed configurations using the original, untuned fixed settings (20 epochs, no early stopping or Optuna). This report recomputes the main 192-experiment analysis with **CNN V1 replacing V2 only in the primary comparison**. The other three model families and their saved predictions were not retrained. The original RQ2 Random Forest development analyses were preserved. The previous V2-era report and outputs remain available for exploratory context.

## Evaluation design

| Dimension | Settings |
|---|---|
| Model families | RandomForest, XGBoost, MiniRocket, CNN_V1 |
| Targets | Cooler, Valve, Pump, Accumulator |
| Splits | Random, group by derived run, group by full fault combination, chronological |
| Seeds | 101, 202, 303 |
| Main evaluation rows | **192** (4 × 4 × 4 × 3) |
| Primary metrics | Accuracy, Macro F1, class coverage, mean and standard deviation across seeds |

The run identifier is a consecutively unchanged four-component label tuple, not an independently identified physical session. Different evaluation splits have different test cohorts; changes between them cannot be interpreted as an isolated causal amount of leakage.

## RQ1 — Does random splitting give optimistic scores?

Mean **random minus run-based accuracy**, in percentage points:

| Target | RandomForest | XGBoost | MiniRocket | CNN V1 |
|---|---:|---:|---:|---:|
| Cooler | −0.10 | +2.50 | +1.73 | −0.10 |
| Valve | **+42.58** | +15.10 | +2.21 | +12.23 |
| Pump | −0.11 | −0.46 | +1.38 | +1.74 |
| Accumulator | **+36.12** | **+33.84** | +15.51 | **+27.29** |

The main gaps remain pronounced for Valve and Accumulator in several model families. Cooler and Pump differences are usually small. Error bars in the plot are standard deviations over three seeds, *not* confidence intervals over independent datasets.

![RQ1 random-minus-run accuracy gaps](../../outputs/part4/confirmatory_cnn_v1/figures/rq1_accuracy_gaps_with_variability.png)

Source: [`rq1_model_target_summary.csv`](../../outputs/part4/confirmatory_cnn_v1/tables/rq1_model_target_summary.csv).

## RQ2 — What might explain evaluation optimism?

The internal development diagnostics are based primarily on **Random Forest**, so these are not direct tests of how CNN V1, MiniRocket, or XGBoost exploit neighboring cycles.

### Neighbor similarity

About **69.1%** of random-split validation observations had their nearest training neighbor in the same derived run, versus **0%** with run-based separation (the latter is guaranteed by grouping). Within-five-cycle nearest neighbors were approximately **53.1%** versus **9.8%**. This establishes much greater proximity under random splitting; it does not prove a classifier memorized its neighbors.

![RQ2 nearest-neighbor structure](../../outputs/part4/confirmatory_cnn_v1/figures/rq2_nearest_neighbor_proximity.png)

### Temperature-feature ablation

Removing temperature features changed run-separated Random Forest validation Macro F1 by approximately **+2.85 percentage points for Valve** and **−3.62 points for Accumulator**. These mixed results do not support a universal oil-temperature shortcut; temperature may also contain legitimate hydraulic information.

![RQ2 temperature-feature ablation](../../outputs/part4/confirmatory_cnn_v1/figures/rq2_temperature_comparison.png)

### Controlled temporal exclusion

Removing training observations immediately adjacent to validation cycles hurt Valve and Accumulator Macro F1 by an additional ~**1.48** and ~**1.33** percentage points, respectively, relative to a size-matched removal control. This is limited evidence consistent with local dependence, not definitive proof of memorization or of the complete cause of the RQ1 gaps.

![RQ2 temporal-exclusion control](../../outputs/part4/confirmatory_cnn_v1/figures/rq2_temporal_exclusion_comparison.png)

A separate proximity-versus-correctness diagnostic is saved as [`rq2_proximity_accuracy_comparison.png`](../../outputs/part4/confirmatory_cnn_v1/figures/rq2_proximity_accuracy_comparison.png).

## RQ3 — Unseen combinations of the four component conditions

Held-out **Macro F1**, three-seed means:

| Target | RandomForest | XGBoost | MiniRocket | CNN V1 |
|---|---:|---:|---:|---:|
| Cooler | 0.997 | 0.899 | 0.998 | 0.998 |
| Valve | 0.463 | 0.747 | **0.960** | 0.751 |
| Pump | **0.995** | 0.990 | 0.930 | 0.934 |
| Accumulator | **0.885** | 0.885 | 0.865 | 0.554 |

A fault-combination split withholds entire four-component label tuples. It tests known component classes in new **joint configurations**, not wholly new fault classes. MiniRocket is strongest on Valve here; CNN V1 is weaker on Accumulator.

![RQ3 unseen combinations Macro F1](../../outputs/part4/confirmatory_cnn_v1/figures/rq3_unseen_combination_macro_f1.png)

## RQ4 — Later recording-period generalization

Held-out chronological **Macro F1**, three-seed means:

| Target | RandomForest | XGBoost | MiniRocket | CNN V1 |
|---|---:|---:|---:|---:|
| Cooler | N/A | N/A | N/A | N/A |
| Valve | 0.579 | 0.719 | **0.919** | 0.785 |
| Pump | **1.000** | **1.000** | 0.850 | 0.835 |
| Accumulator | 0.117 | 0.101 | **0.272** | 0.033 |

The later-period Accumulator test is difficult for all model families. **Cooler has only one test class**, so full-class Cooler Macro F1 is intentionally unavailable despite 100% accuracy on that one class. The same time-period partition is reused for three seeds, not three independent future windows.

![RQ4 chronological Macro F1](../../outputs/part4/confirmatory_cnn_v1/figures/rq4_chronological_macro_f1.png)

The additional accuracy plot is [`rq4_chronological_accuracy.png`](../../outputs/part4/confirmatory_cnn_v1/figures/rq4_chronological_accuracy.png).

## Audit and reproducibility

The refresh notebook reopens **all 192 primary held-out prediction CSVs**, this time using the 48 CNN V1 files rather than the V2 files, checks their correspondence to the saved splits and labels, and recomputes accuracy and full-coverage Macro F1. **Recorded audit: passed (2026-11-20).** The saved audit reports 192 verified prediction files and 192 unique model–target–split–seed groups, with 12 split definitions checked, zero accuracy mismatches and zero eligible Macro F1 mismatches. This is a recorded artifact audit, not an independent retraining.

The completed audit and evidence are available here:

- [`part4_prediction_audit.json`](../../outputs/part4/confirmatory_cnn_v1/audits/part4_prediction_audit.json)
- [`all_192_prediction_checks.csv`](../../outputs/part4/confirmatory_cnn_v1/audits/all_192_prediction_checks.csv)
- [`part4_research_evidence_summary.md`](../../outputs/part4/confirmatory_cnn_v1/part4_research_evidence_summary.md)
- [`run_macro_f1_heatmap.png`](../../outputs/part4/confirmatory_cnn_v1/figures/run_macro_f1_heatmap.png)

## Interpretation safeguards

1. **No universal leakage percentage:** Different split strategies test different observations, not an otherwise identical counterfactual experiment.
2. **RQ2 mechanisms remain partially unresolved:** Neighbor availability and modest exclusion effects are not definitive evidence of memorization, and temperature was not a universal shortcut.
3. **Different input representations:** Random Forest/XGBoost use statistical features; MiniRocket/CNN use raw resampled signals.
4. **Three seeds are not independent dataset replications.** The chronological test partition is fixed.
5. **Model-history disclosure:** The complete fixed CNN V1 grid was finished after examining exploratory V2 results. V2 must remain clearly distinguished from the main fixed-baseline comparison.
6. **Prediction audits are consistency checks**, not evidence of field-deployment performance or independent exact retraining.

## Conclusion and relationship to the final extension

The study demonstrates that evaluation design strongly affects the reported accuracy of several hydraulic fault classifiers, particularly for Valve and Accumulator. Fairer assessment requires stating the intended generalization target and evaluating unseen runs, unseen fault combinations, and later recording periods when relevant. The completed primary comparison is the baseline for the [retrospective Optuna sensitivity extension](../part_06_hyperparameter_sensitivity/README.md). The extension adds 192 optimized main fits on the same evaluation partitions and compares them with the 192 original fits; it does not replace the fixed baseline or convert the historical study into a prospective one. See the [main README](../../README.md) for the final findings, release archive, and step-by-step reproduction and verification instructions. The [read-only verifier](../../scripts/verify_release.py) checks the distributed archive without model training.
