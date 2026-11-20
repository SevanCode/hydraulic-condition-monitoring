# CNN V1 — Original Frozen CNN Baseline

**Study:** Hydraulic System Condition Monitoring • **Status:** 48/48 completed and prediction-audited  
**Notebook:** [`notebooks/05_cnn_v1_original_frozen_baseline.ipynb`](../../notebooks/05_cnn_v1_original_frozen_baseline.ipynb)  
**Output folder:** [`outputs/part3/cnn_v1_confirmatory/`](../../outputs/part3/cnn_v1_confirmatory/)  
**Purpose:** Complete the original fixed CNN baseline across the same held-out partitions used by Random Forest, XGBoost, and MiniRocket. Preserve the previously developed CNN V2 as a separate exploratory result.

> **Study-status qualification:** The settings below were documented in the original fixed Part 3 protocol, but the full 48-run CNN V1 grid was completed *after* exploratory analyses (including CNN V2) had already been observed. This is a retrospectively completed, protocol-fixed baseline; do not imply that the entire research process was prospective or blinded to earlier test results.

## 1. Why we ran CNN V1

The professor requested **fixed hyperparameters and no tuning** in the main evaluation, so differences between evaluation protocols would not be mixed with differences in model optimization. The complete original four-model grid had used an exploratory CNN V2. CNN V1 supplies the originally specified, untuned CNN procedure for the main four-model comparison. CNN V2 remains available as supplementary exploratory development and is not discarded.

## 2. Data, model, and frozen settings

- **Dataset:** 2,205 60-second measurement cycles, each with 17 sensor channels resampled to **10 Hz**, so the raw tensor has shape `(2205, 17, 600)`.
- **Classification targets:** Cooler (3 classes), Valve (4), Pump (3), and Accumulator (4).
- **Input processing:** For *each outer training/test partition*, calculate per-channel mean and standard deviation from **training rows only**. Apply those training-derived values to both train and test. A scaler file is saved for each experiment.
- **Architecture:** 1-D Conv(17→32, kernel=5, padding=2) → ReLU → MaxPool(2) → Conv(32→64, kernel=5, padding=2) → ReLU → MaxPool(2) → AdaptiveAvgPool(1) → Flatten → Dropout(0.2) → final linear classifier.
- **Optimization:** Adam, learning rate `0.001`, weight decay `0.0`; cross-entropy loss; batch size `32`; **exactly 20 epochs**, final epoch only.
- **No** Optuna, architecture search, adaptive early stopping, test-based checkpoint selection, or test-derived normalization in the V1 training loop.
- **Provenance:** The notebook reads and hashes the original `config/frozen_protocol_v1.json` and `config/cnn_implementation_v1.json`. It stops if the expected frozen settings have changed.

The model's **learned weights** are naturally different after training in each partition. “Frozen settings” refers to the *learning procedure and hyperparameters*, not to freezing model weights or pretending the model is already trained.

## 3. Evaluation design

| Axis | Values |
|---|---|
| Model | CNN V1 |
| Targets | Cooler, Valve, Pump, Accumulator |
| Splits | Random, group-by-run, group-by-fault-combination, chronological |
| Seeds | `101`, `202`, `303` |
| Number of saved evaluations | **4 × 4 × 3 = 48** |

The notebook reuses the saved Part 2 split CSVs; it does **not** regenerate the partitions. The chronological test period is fixed and reused for all three training seeds; these are not three independent future periods. Runs are consecutive constant-label segments, not independently verified physical sessions. For the run and combination evaluations, group separation is verified before fitting.

## 4. Training, saving, and auditing

For each target/split/seed:

1. Load the corresponding, previously saved training/test partition.
2. Compute per-channel normalization **using training data only**.
3. Initialize a fresh CNN V1 with the frozen architecture and random seed.
4. Train for **exactly 20 epochs**; save the 20-row training history.
5. Predict the held-out test rows **once after training**, preserving row IDs, true labels, predictions, class probabilities, and protocol hashes.
6. Save the `.pt` model, `.npz` training-derived scaler, and prediction CSV. The prediction CSV acts as the completion marker for resumability.
7. Reopen the saved predictions and recalculate test accuracy and Macro F1 when all expected classes are present; verify rows, classes, probabilities, and metadata.

**Audit:** [`cnn_v1_audit_summary.json`](../../outputs/part3/cnn_v1_confirmatory/audits/cnn_v1_audit_summary.json) reports **48/48 prediction files verified**, 20 epochs per run, and no test-based model selection. Chronological **Cooler** has only one test class, so full-class Macro F1 is deliberately `N/A`; do not interpret 100% accuracy as proof of recognizing all Cooler conditions.

**Storage policy:** The complete model weights and scaler binaries are stored in private Google Drive, not ordinary Git. GitHub contains the notebook, configuration, prediction CSVs, training-history CSVs, audit files, summaries, and plots.

## 5. Main CNN V1 results

Three-seed mean **held-out Macro F1** (higher is better):

| Target | Random | Unseen run | Unseen combination | Chronological |
|---|---:|---:|---:|---:|
| Cooler | 0.998 | 0.999 | 0.998 | N/A |
| Valve | 0.905 | 0.754 | 0.751 | 0.785 |
| Pump | 0.990 | 0.962 | 0.934 | 0.835 |
| Accumulator | 0.640 | 0.416 | 0.554 | 0.033 |

These are rounded from [`cnn_v1_main_three_seed_summary.csv`](../../outputs/part3/cnn_v1_confirmatory/tables/cnn_v1_main_three_seed_summary.csv). Full-precision data and seed-level metrics are in [`cnn_v1_main_test_metrics.csv`](../../outputs/part3/cnn_v1_confirmatory/tables/cnn_v1_main_test_metrics.csv).

### RQ1: Random versus run evaluation

Random-minus-run **accuracy gap**, in percentage points:

| Target | CNN V1 gap |
|---|---:|
| Cooler | −0.10 |
| Valve | +12.23 |
| Pump | +1.74 |
| Accumulator | +27.29 |

These gaps measure sensitivity to evaluation **protocol**. Because random and run-grouped testing use different test cohorts, they should not be represented as a directly measured causal “leakage percentage.”

![Random versus run accuracy gaps for frozen baseline models](../../outputs/part3/cnn_v1_confirmatory/figures/confirmatory_random_run_accuracy_gaps.png)

### Generalization to unseen runs

The plot compares all four **fixed** main-model procedures on run-separated testing.

![Run-separated Macro F1](../../outputs/part3/cnn_v1_confirmatory/figures/confirmatory_run_macro_f1.png)

### RQ3: Unseen joint fault combinations

Holding out entire four-component condition tuples tests known fault classes in unseen joint configurations. CNN V1 Valve mean Macro F1 ≈ `0.751` and Accumulator ≈ `0.554`. This is **not** a test of wholly unseen individual fault classes.

![Combination-held-out Macro F1](../../outputs/part3/cnn_v1_confirmatory/figures/confirmatory_combination_macro_f1.png)

### RQ4: Later recording period

CNN V1 Accumulator chronological Macro F1 ≈ `0.033`; Cooler full-class Macro F1 is unavailable because the later test set lacks two Cooler classes.

![Chronological Macro F1](../../outputs/part3/cnn_v1_confirmatory/figures/confirmatory_time_macro_f1.png)

## 6. Main four-model comparison versus exploratory CNN V2

The **main comparison** includes `RandomForest`, `XGBoost`, `MiniRocket`, and **`CNN_V1`**:

- [`confirmatory_four_model_test_metrics.csv`](../../outputs/part3/cnn_v1_confirmatory/tables/confirmatory_four_model_test_metrics.csv): 192 model/target/split/seed evaluations.
- [`confirmatory_four_model_summary.csv`](../../outputs/part3/cnn_v1_confirmatory/tables/confirmatory_four_model_summary.csv): 64 mean/SD groups.
- [`confirmatory_random_run_accuracy_gaps.csv`](../../outputs/part3/cnn_v1_confirmatory/tables/confirmatory_random_run_accuracy_gaps.csv): the revised RQ1 table.

The **supplementary** comparison with tuned CNN V2 is saved in [`cnn_v1_vs_cnn_v2_exploratory_summary.csv`](../../outputs/part3/cnn_v1_confirmatory/tables/cnn_v1_vs_cnn_v2_exploratory_summary.csv). This is descriptive and must not be used to retroactively select CNN V2 for the fixed baseline.

## 7. Limitations and interpretation safeguards

- V1 was trained with frozen original settings, but its full grid was completed after V2 exploration; this historical fact should be reported honestly.
- For different splits, the test observations and sometimes the class mixes differ. This limits causal attribution of split-performance gaps.
- Three seeds characterize partition/training variability on one dataset, not confidence intervals over new machines.
- Input representations differ across model families (tabular statistics versus raw time series), so model-family comparisons also reflect representation choices.
- Chronological Cooler has incomplete class coverage. Do not present its perfect accuracy as an all-class generalization result.
- Saved-prediction audits establish traceability and internal consistency, not independent replication or deployed-system performance.

## 8. Reproduction and source files

1. Mount the same Drive project and run [`05_cnn_v1_original_frozen_baseline.ipynb`](../../notebooks/05_cnn_v1_original_frozen_baseline.ipynb) with a GPU-enabled Colab runtime.
2. Verify original input and protocol hashes; ensure the processed 10-Hz raw array and saved split CSVs exist. The notebook stops if the frozen settings change.
3. The 48 experiments are resumable; existing completed runs are checked and skipped.
4. Rerun the prediction audit and the fixed-model summary sections to regenerate tables and plots.
5. Keep original V2 outputs separately. The follow-up Part 4 refresh should read `confirmatory_four_model_test_metrics.csv` as its *primary* input.
