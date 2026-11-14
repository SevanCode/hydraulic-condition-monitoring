# Part 2 — Data Preparation and First Random Forest Evaluation

**Project:** Hydraulic Condition Monitoring  
**Dataset:** [UCI Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)  
**Implementation:** [`notebooks/02_preparation.ipynb`](../../notebooks/02_preparation.ipynb), sections **2.1–2.13**  
**Previous stage:** [Part 1 — Dataset Groundwork and Exploratory Analysis](../part_01_dataset_groundwork/README.md)  
**Status:** Step 2 preparation, first Random Forest experiments, and saved-output verification completed; supervisor review pending.

## 1. Purpose

This project examines **whether the train/test splitting strategy changes the reported accuracy of hydraulic fault-diagnosis models**. In the original dataset, consecutive 60-second cycles often share the same component conditions. A random cycle-level split can put cycles from the same consecutive run in both training and testing, which may make evaluation easier than testing on unseen runs.

Part 1 established that the data contain **2,205 cycles, 17 sensor channels, 144 unique four-component fault combinations, and 194 consecutive runs**. Part 2 uses that groundwork to prepare model inputs, save four controlled evaluation splits, and compare Random Forest performance under **random** and **run-based** evaluation.

The main objective of this first experiment is **not to maximize accuracy**. It is to assess how sensitive reported performance is to the evaluation design, especially for **RQ1 (random versus run-based evaluation)**.

### Professor's Step 2 requirements

| Requirement | Completed work |
|---|---|
| Statistical input for Random Forest and XGBoost | 136 features per cycle, saved to CSV |
| Common-rate time-series input for MiniRocket and CNN | 10 Hz array of shape `(2205, 17, 600)`, saved to NumPy format |
| Four train/test methods, reused across models | Random, run-based, fault-combination-based, and chronological splits; saved as CSV |
| First test: Random Forest on random and run splits | Eight experiments (four targets × two splits), with predictions and metrics saved |
| First comparison for supervisor discussion | Tables, class diagnostics, two figures, and reproducibility checks completed |

**Only Random Forest was trained in Step 2.** Training XGBoost, MiniRocket, and CNN is planned for later experiments.

---

## 2. Inputs prepared for machine learning

### 2.1 Statistical features — Random Forest and XGBoost

Each original sensor file contains **2,205 rows**, one per 60-second cycle. The number of measurements per row varies by sampling frequency. For conventional tabular models, the notebook calculates **eight statistics independently for each sensor within each cycle**:

1. Mean — typical level of the signal.
2. Standard deviation — variability within the cycle.
3. Minimum — lowest recorded value.
4. Maximum — highest recorded value.
5. Root Mean Square (RMS) — overall signal magnitude.
6. Median — middle value, less sensitive to extremes.
7. 25th percentile — lower part of the measurement distribution.
8. 75th percentile — upper part of the measurement distribution.

With **17 sensors × 8 statistics**, the resulting input contains **136 actual model features per cycle**. The CSV also includes a `cycle` identifier, making its stored shape **`(2205, 137)`**. The `cycle` column is **excluded from model training**, as it could expose acquisition-order information. Likewise, fault labels, `run_id`, and `combination_id` are not included in `X`.

**Validation results:** No missing (`NaN`) or infinite feature values were found.

- **File:** [`data/processed/summary_features_136.csv`](../../data/processed/summary_features_136.csv)
- **Use:** Fixed tabular input for Random Forest and the planned XGBoost experiments.

### 2.2 Resampled time series — MiniRocket and CNN

To preserve the order of measurements within each cycle, the notebook also prepares a three-dimensional sensor array. The original sensor sampling rates are:

| Channels | Original rate | Samples per 60-second cycle |
|---|---:|---:|
| PS1–PS6, EPS1 | 100 Hz | 6,000 |
| FS1–FS2 | 10 Hz | 600 |
| TS1–TS4, VS1, CE, CP, SE | 1 Hz | 60 |

The notebook uses SciPy's `resample_poly()` to represent all channels at a common **10 Hz**. Each 60-second cycle therefore has **600 time points per channel**. The resulting array has shape:

```text
(2205 cycles, 17 channels, 600 time points)
```

Signals originally sampled at 100 Hz are downsampled, 10 Hz signals remain unchanged, and 1 Hz signals are upsampled. **Upsampling does not create new physical observations**, and downsampling can remove useful high-frequency information. The chosen 10 Hz rate is a practical computational compromise to review before the main time-series model experiments.

- **Drive-only file:** `MyDrive/hydraulic_project_outputs/processed/raw_resampled_10hz.npy` (large array, intentionally not committed to GitHub).
- **Repository file:** [`data/processed/raw_resampled_10hz_channels.csv`](../../data/processed/raw_resampled_10hz_channels.csv) (channel order and frequencies).
- **Use:** Planned MiniRocket and small CNN experiments.

**Important:** Both representations describe the **same 2,205 cycles**, not two independent datasets.

---

## 3. Four fixed train/test strategies

All splits are defined using the cycle metadata produced in Part 1. They assign **original row indices** to training or testing; thus, each model can reuse the **same exact cycles** for any given saved split.

| Split | Train cycles | Test cycles | Shared runs | Shared combinations | Purpose |
|---|---:|---:|---:|---:|---|
| **Random** | 1,764 (80.0%) | 441 (20.0%) | 157 | 144 | Conventional cycle-level baseline |
| **Run-based** | 1,860 (84.4%) | 345 (15.6%) | 0 | 10 | RQ1: hold out whole consecutive runs |
| **Combination-based** | 1,878 (85.2%) | 327 (14.8%) | 0 | 0 | RQ3: hold out complete four-component combinations |
| **Chronological** | 1,767 (80.1%) | 438 (19.9%) | 0 | 2 | RQ4: train on earlier cycles, test on later cycles |

**All four splits have zero overlap of individual cycle rows.** The “shared runs” and “shared combinations” columns count *group IDs appearing on both sides*, not duplicated observations.

### 3.1 Random cycle split

Uses `train_test_split(test_size=0.20, random_state=42)` with **stratification by `combination_id`**, helping preserve the overall distribution of four-component conditions. It does **not** prevent cycles from the same run appearing in both training and testing. The audit found **157 shared runs** and **144 shared combinations**.

### 3.2 Run-based split

Uses `GroupShuffleSplit(test_size=0.20, random_state=42)` with **`run_id` as the group**. A run is a consecutive segment during which the four component-condition labels remain unchanged. All cycles from one run stay together.

The notebook assigned **155 of the 194 runs to training** and **39 to testing**. Because runs have different lengths, this became **1,860 training cycles** and **345 test cycles**. In other words, **80/20 applies to the number of runs, not necessarily to the number of cycles**. No run ID is shared, although 10 fault-combination IDs recur across the partitions.

### 3.3 Fault-combination split

Also uses `GroupShuffleSplit`, but groups by **`combination_id`**: the exact `(cooler, valve, pump, accumulator)` tuple. It assigns **115 combinations to training** and **29 to testing**; no complete combination appears on both sides. This evaluates prediction on **unseen complete combinations**, not simply unseen consecutive runs.

### 3.4 Chronological split

Uses original recording order, with the split placed at the **nearest run boundary to 80%** of all cycles. Training covers **cycles 1–1,767**; testing covers **1,768–2,205**. Neither run IDs nor individual cycle rows overlap.

**Caution for RQ4:** The chronological test set contains **only Cooler class 100**. That evaluation cannot measure performance on all three Cooler classes in the later recording period.

### 3.5 Why save the split CSV files?

Each file records `row_index`, `cycle`, the known labels and IDs, and `partition` (`train` or `test`). This prevents Random Forest, XGBoost, MiniRocket, and CNN from accidentally using different test examples when comparing a given split.

- [`splits/random_split_seed42.csv`](../../splits/random_split_seed42.csv)
- [`splits/run_split_seed42.csv`](../../splits/run_split_seed42.csv)
- [`splits/combination_split_seed42.csv`](../../splits/combination_split_seed42.csv)
- [`splits/time_split_seed42.csv`](../../splits/time_split_seed42.csv)

These are the **seed-42 definitions**. Repeated experiments with other seeds will need their own saved splits.

---

## 4. Optuna: selecting the Random Forest criterion

Before final Random Forest training, the notebook compares **Gini impurity** and **entropy (information gain)** as decision-tree splitting criteria. Both seek useful class separation, but use different impurity measures.

To avoid choosing a criterion based on final test performance, criterion selection uses an **internal development subset of 1,489 cycles**, defined as the **intersection of the random-training and run-training cycles**. These cycles are absent from **both final test sets**.

For each target, the two criteria are evaluated with:

- **3-fold `GroupKFold`**, grouping by consecutive `run_id` so validation does not share runs with its training fold.
- **500 trees**, `random_state=42`, and all other RF settings fixed.
- **Macro F1** averaged over the three validation folds as the selection metric.
- An Optuna `GridSampler` to evaluate both specified criteria; it changes **only** `criterion`.

| Target | Gini CV Macro F1 | Entropy CV Macro F1 | Frozen choice |
|---|---:|---:|---|
| Cooler | 0.992389 | 0.992389 | Entropy (**tie**, not superiority) |
| Valve | 0.396015 | 0.398328 | Entropy |
| Pump | 0.991637 | 0.992962 | Entropy |
| Accumulator | 0.761305 | 0.776652 | Entropy |

The validation-fold diagnostic verified that **all target classes appeared in every internal training and validation fold**, although class proportions varied between folds.

**Interpretation:** Entropy tied for Cooler and scored higher for the other three targets in this particular development setup. The differences for Valve and Pump were small. These are **validation scores, not final test scores**; they do not prove entropy is universally superior to Gini.

- **Saved selection table:** [`outputs/tables/rf_criterion_selection.csv`](../../outputs/tables/rf_criterion_selection.csv)

---

## 5. First Random Forest experiment

With criterion selection complete, the notebook trains **separate Random Forest classifiers for each of the four targets**, once under the random split and once under the run-based split:

```text
4 component targets × 2 evaluation splits = 8 trained classifiers
```

All use the **same 136 statistical features**, **500 trees**, **entropy**, and **random seed 42**. The intended comparison varies the training/test partition while keeping model settings fixed.

Each classifier trains **only on its assigned training cycles**. For held-out test cycles, it saves:

- Cycle and original row index
- Run and fault-combination IDs
- Target, split, model name, seed, and selected criterion
- True label (`y_true`) and predicted label (`y_pred`)
- Model-estimated probability for each class

The eight prediction CSVs appear in [`predictions/`](../../predictions/) and are named `rf_<target>_<split>_seed42.csv` (for example, [`rf_valve_run_seed42.csv`](../../predictions/rf_valve_run_seed42.csv)).

**Why save individual predictions?** They allow metrics, error counts, class-wise reports, and confusion matrices to be checked **without retraining**.

---

## 6. Evaluation measures and results

Scores were calculated from the **saved test prediction files**, not manually entered from model output.

- **Accuracy:** Fraction of test cycles predicted correctly.
- **Macro F1:** Average per-class F1 score, weighting each class equally; useful because class frequencies differ.
- **Balanced accuracy:** Average recall over the classes; reduces the effect of unequal class frequencies.

### 6.1 Actual held-out results (seed 42)

| Target | Split | Test cycles | Accuracy | Macro F1 | Balanced accuracy |
|---|---|---:|---:|---:|---:|
| Cooler | Random | 441 | **100.00%** | 1.0000 | 1.0000 |
| Cooler | Run | 345 | **100.00%** | 1.0000 | 1.0000 |
| Valve | Random | 441 | **97.96%** | 0.9762 | 0.9806 |
| Valve | Run | 345 | **51.30%** | 0.4695 | 0.4883 |
| Pump | Random | 441 | **99.77%** | 0.9976 | 0.9986 |
| Pump | Run | 345 | **100.00%** | 1.0000 | 1.0000 |
| Accumulator | Random | 441 | **99.55%** | 0.9946 | 0.9954 |
| Accumulator | Run | 345 | **79.13%** | 0.7804 | 0.7860 |

- **Full metrics:** [`outputs/tables/rf_random_vs_run_results.csv`](../../outputs/tables/rf_random_vs_run_results.csv)

### 6.2 Random minus run-based performance

A **positive difference** means the random split scored higher. The values below are **percentage points**, not relative percent changes.

| Target | Accuracy difference | Macro F1 difference | Balanced accuracy difference |
|---|---:|---:|---:|
| Cooler | 0.00 pp | 0.00 pp | 0.00 pp |
| Valve | **+46.65 pp** | **+50.67 pp** | **+49.23 pp** |
| Pump | −0.23 pp | −0.24 pp | −0.14 pp |
| Accumulator | **+20.42 pp** | **+21.41 pp** | **+20.95 pp** |

- **Full comparison:** [`outputs/tables/rf_random_vs_run_comparison.csv`](../../outputs/tables/rf_random_vs_run_comparison.csv)

### 6.3 Figures

**Accuracy — random versus run-based split**

![Random Forest accuracy comparison](../../outputs/figures/rf_random_vs_run_accuracy.png)

**Macro F1 — random versus run-based split**

![Random Forest Macro F1 comparison](../../outputs/figures/rf_random_vs_run_macro_f1.png)

### 6.4 Class-level error analysis

The notebook also reads the saved predictions to produce confusion matrices and classification reports for **Valve** and **Accumulator**, the two targets with the largest declines.

- **Valve, run-based:** 177 of 345 predictions correct (**51.30%**). The model especially confused true **80 → 90** (47 cycles) and **90 → 100** (56 cycles). Class-80 and class-90 recall were approximately **0.16–0.17**.
- **Accumulator, run-based:** 273 of 345 predictions correct (**79.13%**). Common confusions included **90 → 100** (31 cycles) and **115 → 130** (23 cycles). Class 130 was recognized in **90 of 91** test examples.

A diagnostic also reports the frequency of the largest class in each test set. This is a **descriptive test-label reference**, not a separately trained majority-class model (a proper baseline would select the majority class using training labels only).

**Key finding:** The evaluation-method effect was **not uniform**. Valve and Accumulator declined sharply under run-based evaluation, while Cooler and Pump stayed nearly perfect. The results support investigating the sensitivity of fault-diagnosis conclusions to train/test splitting, but do not by themselves establish the reason for the differences.

---

## 7. Verification and reproducibility

The notebook performs two final checks:

1. **File verification (Section 2.12):** Confirms that the Optuna table, eight prediction CSVs, two evaluation tables, and two figures exist.
2. **Prediction-based metric check (Section 2.13):** Reloads all eight prediction files and recalculates **accuracy** and **Macro F1**. All recalculated values matched the saved results table within numerical tolerance.

This verifies the saved results can be reproduced **from the recorded predictions**; it does not independently establish that the entire experiment would be identical on every environment or that its conclusions generalize outside the current dataset.

### Files relevant to Part 2

| Repository location | Files |
|---|---|
| [`data/processed/`](../../data/processed/) | `summary_features_136.csv`, `raw_resampled_10hz_channels.csv` (and the Part 1 cycle metadata) |
| [`splits/`](../../splits/) | Four `*_split_seed42.csv` files |
| [`predictions/`](../../predictions/) | Eight `rf_<target>_<split>_seed42.csv` files |
| [`outputs/tables/`](../../outputs/tables/) | `rf_criterion_selection.csv`, `rf_random_vs_run_results.csv`, `rf_random_vs_run_comparison.csv` |
| [`outputs/figures/`](../../outputs/figures/) | `rf_random_vs_run_accuracy.png`, `rf_random_vs_run_macro_f1.png` |
| Google Drive only | `processed/raw_resampled_10hz.npy` |

---

## 8. Limitations and interpretation safeguards

1. **One split seed:** The first comparison uses seed 42 and is a preliminary baseline. Repeated, carefully designed evaluations are needed before making general claims.
2. **Different test sizes and composition:** Random testing uses **441 cycles (20.0%)**; run-based testing uses **345 cycles (15.6%)** because `GroupShuffleSplit` samples **runs**, not cycles. The class distributions and underlying difficulty also differ. These are potential contributors to the observed performance gaps.
3. **No proof of the mechanism yet:** The label-block structure and score differences are consistent with concern about related recordings, but they do **not alone prove** that the model memorized neighboring cycles. RQ2 must investigate sensor similarity and possible acquisition-time shortcuts.
4. **Run-based does not mean combination-disjoint:** Ten complete combinations still occur in both partitions of the run-based split. The combination-based split is needed to test unseen complete combinations.
5. **Chronological Cooler coverage:** Only Cooler class **100** appears in the chronological test set, so that split cannot assess generalization across all three Cooler classes.
6. **10 Hz resampling trade-off:** Reducing 100 Hz signals to 10 Hz may lose information; upsampling 1 Hz signals creates estimated intermediate points, not additional physical measurements.
7. **Perfect performance is not sufficient evidence of generalization or overfitting:** The 100% Cooler and Pump test scores reflect the selected held-out sets and should not be extended to every operating condition.

These points should be discussed when interpreting the first results, rather than modifying final test splits or model parameters after seeing the scores.

---

## 9. Reproducing this stage

1. Download the original dataset from the [UCI repository](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) and place the sensor files and `profile.txt` under `MyDrive/hydraulic_dataset/`.
2. Open [`notebooks/02_preparation.ipynb`](../../notebooks/02_preparation.ipynb) in Google Colab and mount Google Drive. The notebook uses temporary Colab storage to process a copy of the raw files.
3. Execute the setup and Part 1 cells to construct and save the cycle metadata, followed by **Part 2, Sections 2.1–2.5**, to generate the two input representations and four split CSVs.
4. Run **Sections 2.6–2.7** for Optuna criterion selection and validation-fold class checks. With the saved seed-42 results, entropy is selected for all four targets (Cooler tied with Gini).
5. Run **Sections 2.8–2.13** to train the eight RF configurations, save predictions, calculate the metrics, create comparison figures, and perform reproducibility checks.
6. Compare the results with the versioned CSVs and figures in this repository. The final Colab utility cell optionally packages small outputs for GitHub upload; it does not run additional experiments.

**Note:** Original sensor files and the full `raw_resampled_10hz.npy` array are not committed to the Git repository; regenerate them from the original UCI files and the notebook.

---

## 10. Conclusion and next step

The Step 2 baseline shows a **large random-versus-run performance gap for Valve (about 46.65 accuracy percentage points) and Accumulator (about 20.42 points)**, while Cooler and Pump show little or no decrease. The direction and size of the gap therefore depend on the component being predicted.

The next action is to **share the initial Random Forest results with the supervisor** and agree on the paper's framing. Subsequent work will evaluate **Random Forest, XGBoost, MiniRocket, and a small CNN** across the saved evaluation strategies and investigate **why** the observed differences occur.

**Main takeaway:** High scores under random splitting are not sufficient evidence of robust fault recognition; evaluation design must be examined and reported alongside classification metrics.
