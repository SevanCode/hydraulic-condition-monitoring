# Part 2 — Data Preparation and Pilot Evaluations

**Project:** Hydraulic Condition Monitoring  
**Dataset:** [UCI Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)  
**Implementation:** [`notebooks/01_and_02_preparation.ipynb`](../../notebooks/01_and_02_preparation.ipynb), sections **2.1–2.23**  
**Previous stage:** [Part 1 — Dataset Groundwork and Exploratory Analysis](../part_01_dataset_groundwork/README.md)  
**Status:** Completed preparation, seed-42 baseline, three-seed Random Forest evaluation, MiniRocket frequency pilot, and final reproducibility audit (November 2026).

## 1. Purpose

This project examines **whether the train/test splitting strategy changes the reported accuracy of hydraulic fault-diagnosis models**. In the original dataset, consecutive 60-second cycles often share the same component conditions. A random cycle-level split can put cycles from the same consecutive run in both training and testing, which may make evaluation easier than testing on unseen runs.

Part 1 established that the data contain **2,205 cycles, 17 sensor channels, 144 unique four-component fault combinations, and 194 consecutive runs**. Part 2 uses that groundwork to prepare model inputs, save four evaluation strategies, and compare Random Forest performance under **random** and **run-based** evaluation. It begins with the seed-42 pilot and then extends the analysis to three additional seeds, hyperparameter and regularization experiments, and a limited MiniRocket sampling-frequency pilot.

The main objective of this first experiment is **not to maximize accuracy**. It is to assess how sensitive reported performance is to the evaluation design, especially for **RQ1 (random versus run-based evaluation)**.

### Professor's Step 2 requirements

| Requirement | Completed work |
|---|---|
| Statistical input for Random Forest and XGBoost | 136 features per cycle, saved to CSV |
| Common-rate time-series input for MiniRocket and CNN | 10 Hz array of shape `(2205, 17, 600)`, saved to NumPy format |
| Four train/test methods, reused across models | Random, run-based, fault-combination-based, and chronological splits; saved as CSV |
| First test: Random Forest on random and run splits | Eight experiments (four targets × two splits), with predictions and metrics saved |
| Seed-42 first comparison for supervisor discussion | Eight RF test evaluations, tables, class diagnostics, figures, and reproducibility checks completed |
| Follow-up analysis | 24 three-seed RF test evaluations, 12 additional regularization studies, MiniRocket frequency pilot, and final audit |

**Model scope:** Part 2 reports Random Forest test evaluations and a **MiniRocket + RidgeClassifier training-only validation pilot for Valve**. Full XGBoost, MiniRocket, and CNN comparisons across all four targets and four splits belong to the later main experiments.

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

Signals originally sampled at 100 Hz are downsampled, 10 Hz signals remain unchanged, and 1 Hz signals are upsampled. **Upsampling does not create new physical observations**, and downsampling can remove useful high-frequency information. The initial 10 Hz rate was a practical computational compromise. It was later examined through a limited MiniRocket + Ridge validation pilot (Section 8).

- **Drive-only file:** `MyDrive/hydraulic_project_outputs/processed/raw_resampled_10hz.npy` (large array, intentionally not committed to GitHub).
- **Repository file:** [`data/processed/raw_resampled_10hz_channels.csv`](../../data/processed/raw_resampled_10hz_channels.csv) (channel order and frequencies).
- **Use:** MiniRocket frequency pilot in this stage and planned CNN experiments in the main study.

**Important:** Both representations describe the **same 2,205 cycles**, not two independent datasets.

---

## 3. Four initial train/test strategies (seed 42)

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

## 4. Original seed-42 Optuna criterion selection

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

## 5. First Random Forest experiment (seed 42)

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

## 6. Original seed-42 test results

Scores were calculated from the **saved test prediction files**, not manually entered from model output.

- **Accuracy:** Fraction of test cycles predicted correctly.
- **Macro F1:** Average per-class F1 score, weighting each class equally; useful because class frequencies differ.
- **Balanced accuracy:** Average recall over the classes; reduces the effect of unequal class frequencies.

### 6.1 Actual held-out results (seed 42; exploratory pilot)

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

---

## 7. Follow-up three-seed Random Forest study (Sections 2.14–2.21)

The original seed-42 results above were already examined when the follow-up was designed. **They are retained as a separate exploratory pilot**, not pooled with the later three-seed results. The follow-up uses seeds **101, 202, and 303** and saves each experiment's training/test assignments, Optuna records, predictions, and figures.

### 7.1 Additional split protocol and separation audits

The extension saved **10 outer partitions**: random, run-based, and combination-based splits at each of three seeds, plus one fixed chronological split. Every saved split was audited for test/train row overlap; none had overlapping cycle indices. The audit found no exactly identical 136-feature rows across train/test boundaries. Run-based splits had no shared `run_id`s; combination-based splits had neither shared complete fault combinations nor shared runs. However, a lack of exact duplicates **does not prove statistical independence** or rule out all information leakage.

| Split | Seeds | Main question | Limitation |
|---|---|---|---|
| Random cycle-level | 101, 202, 303 | Conventional cycle-level assessment | Entire runs and combinations may appear in both partitions |
| Run-based | 101, 202, 303 | Generalization to withheld contiguous unchanged-label runs | Runs are not verified independent physical recording sessions |
| Fault-combination-based | 101, 202, 303 | Generalization to unseen complete four-target fault combinations | Prepared, not part of the 24 RF test evaluations |
| Chronological | One fixed boundary | Performance on later cycles | Cooler test data contain only condition class 100; no full three-class Cooler assessment |

The run-based `GroupShuffleSplit` is based on **whole runs**, not an exactly fixed number of cycles. Because runs vary in length, run-based partitions have different test sizes and class compositions across seeds. The `run_id` denotes a contiguous stretch with unchanged four-component condition labels, **not an independently documented acquisition session**.

Saved split audit: `part2_extension/tables/three_seed_split_audit.csv` and class coverage: `part2_extension/tables/three_seed_class_counts.csv` in the Google Drive output directory.

### 7.2 Optuna and training-only model selection

For each of the **four targets × two reported split types × three seeds = 24 configurations**, the extension optimized Random Forest on the corresponding **outer training data only**. Optuna used three-fold `GroupKFold` by `run_id`, maximizing validation **Macro F1**. The search considered seven hyperparameters: `n_estimators`, `max_depth`, `min_samples_leaf`, `min_samples_split`, `max_features`, `criterion`, and `class_weight`. It used **12 trials per configuration (288 original RF tuning trials)**. The fold class-coverage audit found no missing classes in the internal RF folds.

After tuning, each selected model was refit on its entire outer training partition and evaluated on its held-out outer test partition. Training, tuning, standardization, and model selection did not use the corresponding outer test rows. The actual test predictions and class probabilities are saved individually with a `_regreview.csv` suffix; selected hyperparameters and test row identifiers are retained in the model manifest.

**Regularization follow-up.** The training-versus-grouped-validation Macro F1 gaps were especially large for Valve and Accumulator. We therefore ran **12 further Optuna studies** (two targets × two splits × three seeds) with stronger controls on tree depth, leaf size, split size, leaf-node count, and bootstrap sample size. **None of the 12 configurations improved validation Macro F1** over the previously selected RF settings, so all 24 original Optuna configurations were retained. A smaller train/validation gap by itself was not used as a selection criterion.

| Target | Random-split original validation Macro F1 | Run-split original validation Macro F1 | Random-split stronger-reg. validation Macro F1 | Run-split stronger-reg. validation Macro F1 |
|---|---:|---:|---:|---:|
| Valve | 0.7020 | 0.6547 | 0.6978 | 0.6355 |
| Accumulator | 0.7755 | 0.7883 | 0.7611 | 0.7629 |

These are averages of the three seeds' **internal validation scores**, not the final test metrics. A persistent gap may reflect differences between runs and cannot be assigned solely to overfitting from these diagnostics.

### 7.3 Final held-out RF test results: means across three seeds

**The following table reports actual held-out test results**, recalculated from the 24 saved prediction files. Random and run-based test sets differ, so a score gap is **not itself a causal estimate of leakage**.

| Target | Random test accuracy | Run-based test accuracy | Random test Macro F1 | Run-based test Macro F1 |
|---|---:|---:|---:|---:|
| Cooler | **99.77%** | **99.49%** | 0.9977 | 0.9942 |
| Valve | **97.66%** | **73.89%** | 0.9713 | 0.6916 |
| Pump | **99.62%** | **99.74%** | 0.9954 | 0.9949 |
| Accumulator | **98.26%** | **61.78%** | 0.9798 | 0.6612 |

The mean random-minus-run test-accuracy difference is approximately **+23.77 percentage points for Valve** and **+36.48 points for Accumulator**. Cooler and Pump remain high under both methods. Run-based scores vary substantially across seeds; the groups selected for testing differ in composition and difficulty, not just in number.

**Class-specific problems.** In the three-seed evaluation, Valve class **90** had mean recall about **34.95%** under run-based splitting versus **94.44%** under random splitting. Accumulator class **90** had mean recall about **37.03%** under run-based splitting versus **97.73%** under random splitting. The per-seed confusion matrices provide detailed evidence about which conditions were confused.

Key files in Google Drive:

- `part2_extension/tables/rf_final_test_metrics_regreview.csv` — all 24 test evaluations.
- `part2_extension/tables/rf_final_three_seed_summary.csv` — mean and standard deviation by target/split.
- `part2_extension/tables/rf_final_random_minus_run_regreview.csv` — seed-specific differences.
- `part2_extension/tables/rf_final_class_metrics_regreview.csv` — class precision, recall, F1, and support.
- `part2_extension/tables/rf_final_model_manifest.csv` — model configuration and prediction provenance.
- `part2_extension/predictions/rf_{target}_{split}_seed{seed}_regreview.csv` — test rows and predictions.
- `part2_extension/figures/` — 48 count/normalized confusion matrices, three-seed accuracy and Macro F1 figures, class-recall heatmaps, and regularization diagnostics.

---

## 8. MiniRocket + Ridge sampling-frequency pilot (Sections 2.22–2.22.8)

A limited training-only pilot addressed the professor's question about **why 10 Hz** was used for the time-series representation. This was **not a held-out MiniRocket test experiment** and cannot determine the optimal sampling rate for all targets or for the CNN.

- **Target:** Valve only.
- **Subset:** **785 cycles from 73 contiguous runs**, drawn exclusively from the run-based **seed-101 outer training** partition. Outer test cycles were excluded.
- **Validation:** two fixed, run-separated folds, with 401/384 and 384/401 train/validation cycles. All four Valve classes are present in both folds, but class distributions remain imperfectly balanced.
- **Source:** all 17 original sensor files, resampled to 10, 20, 50, or 100 Hz using `resample_poly`, rather than upsampling an already downsampled 10 Hz tensor. The newly built 10 Hz tensor was checked against the original saved representation.
- **Preprocessing:** channel normalization calculated exclusively on each training fold; MiniRocket transformation fit on training folds; `StandardScaler` fit on training-derived MiniRocket features; `RidgeClassifier` fit on the transformed training fold.
- **Search:** **12 Optuna trials** over frequency `{10,20,50,100}`, `n_kernels` `{840,1680}`, and logarithmically sampled Ridge `alpha` in `[0.01, 100]`. Selection objective: average **validation Macro F1** across the two folds.

### 8.1 Controlled frequency comparison

For the first four trials, kernels were fixed at **840** and Ridge alpha at **1.0**, so the frequency was the only changed hyperparameter:

| Frequency | Fold 1 validation Macro F1 | Fold 2 validation Macro F1 | Mean validation Macro F1 |
|---|---:|---:|---:|
| **10 Hz** | 0.6584 | 0.5543 | **0.6064** |
| 20 Hz | 0.4681 | 0.5001 | 0.4841 |
| 50 Hz | 0.4817 | 0.4290 | 0.4554 |
| 100 Hz | 0.5301 | 0.3887 | 0.4594 |

This controlled comparison supports **10 Hz as a reasonable frequency in this Valve/MiniRocket pilot**, not as a globally optimal frequency.

### 8.2 Best of all 12 Optuna trials

| Setting/result | Value |
|---|---:|
| Best trial | **11** |
| Sampling frequency | **10 Hz** |
| MiniRocket kernel count | **1,680** |
| Ridge alpha | **24.3278** |
| Fold 1 validation Macro F1 | 0.7380 |
| Fold 2 validation Macro F1 | 0.5567 |
| **Mean validation Macro F1** | **0.6474** |
| Improvement over initial fixed-settings trial | **+0.0410** (4.10 percentage points) |

The two validation folds still differ considerably, and the best value was selected after comparing multiple trials; it may be optimistic. **Do not report 0.6474 as an independent MiniRocket test score.**

Key files in Google Drive: `part2_extension/tables/minirocket_final_12_trials.csv`, `part2_extension/studies/minirocket_final_selection.json`, the verified 12-trial SQLite study `part2_extension/studies/minirocket_valve_hz_verified12.sqlite3`, and `part2_extension/figures/minirocket_frequency_comparison.png` and `minirocket_optuna_trial_history.png`.

---

## 9. Reproducibility and final verification

### 9.1 Original seed-42 pilot audit

Original notebook Sections **2.12–2.13** checked the existence of the seed-42 criterion table, eight RF prediction CSVs, two evaluation tables, and figures, and then recalculated held-out accuracy and Macro F1 directly from the saved predictions. Those comparisons matched the saved scores. The original repository paths are documented in Sections 2–6 above.

### 9.2 Final extended study audit (Sections 2.23.1–2.23.3)

The final audit independently verified:

- **167 required output files checked; 0 missing.**
- **24 RF test evaluations recalculated from saved predictions; 0 metric mismatches.**
- Test-row identifiers and actual labels agreed with the saved outer splits; all outer train/test cycle indices were disjoint.
- Run-based training and test partitions had no shared contiguous-run identifiers.
- Class-probability columns contained finite values and summed to approximately one.
- **12 completed MiniRocket Optuna trials**, including the selected trial, in the verified SQLite database.
- The MiniRocket pilot cycles were disjoint from the outer test set, and its validation folds had no shared runs or missing Valve classes.

The notebook reports **`Final Part 2 audit: PASSED`** and saves `part2_extension/tables/part2_final_audit.json` plus `rf_final_independent_audit.csv`.

These checks verify **the consistency of the saved artifacts and recorded predictions**; they do not establish external generalizability or ensure exact numerical rerun equivalence on another software/hardware environment.

### 9.3 Output locations

**Repository-backed original pilot files:**

| Path relative to repository root | Contents |
|---|---|
| [`data/processed/`](../../data/processed/) | Tabular features, channel metadata, cycle metadata |
| [`splits/`](../../splits/) | Four seed-42 train/test splits |
| [`predictions/`](../../predictions/) | Eight seed-42 RF prediction files |
| [`outputs/tables/`](../../outputs/tables/) | Seed-42 criterion selection, test metrics, random-versus-run comparison |
| [`outputs/figures/`](../../outputs/figures/) | Seed-42 accuracy and Macro F1 figures |

**Google Drive extended-study directory** (the larger experiment output collection):

```text
MyDrive/hydraulic_project_outputs/
├── processed/
│   ├── cycle_metadata.csv
│   ├── summary_features_136.csv
│   ├── raw_resampled_10hz.npy
│   └── raw_resampled_10hz_channels.csv
└── part2_extension/
    ├── frozen_protocol.json
    ├── regularization_protocol_v1.json
    ├── splits/        # 10 outer splits + MiniRocket fold assignments
    ├── studies/       # 24 RF tuning studies, 12 reg. studies, 12-trial MiniRocket backup
    ├── predictions/   # 24 final RF test prediction CSVs
    ├── tables/        # diagnostics, test metrics, summaries, audit records
    └── figures/       # confusion matrices, test comparisons, MiniRocket figures
```

The original large `.npy` tensor and much of the extended experimental evidence are maintained in Google Drive rather than committed to the repository; the README describes their **source locations** and does not assert they have been pushed to GitHub.

---

## 10. Limitations and interpretation safeguards

1. **Operational run grouping:** `run_id` denotes contiguous cycles sharing an unchanged label vector, not independently verified physical recording sessions. Run-based isolation therefore does not guarantee full independence between recordings.
2. **Different test compositions:** Random and run-based partitions differ in test sample counts, class distributions, and run difficulty. Their score differences cannot be wholly attributed to within-run similarity.
3. **Exploratory development:** The seed-42 pilot results influenced subsequent experimentation; later seeds are a sensitivity analysis, not a fully blinded independent replication.
4. **Unseen-combination/chronological splits:** These were prepared and audited, not used in the 24 final RF test evaluations. The chronological Cooler test subset contains only class 100.
5. **Regularization follow-up:** The more restrictive tree settings failed to improve training-only validation Macro F1; this does not prove that overfitting or distribution shift is absent.
6. **Time-series resampling:** 100 Hz to 10 Hz loses high-frequency detail; upsampling 1 Hz channels creates interpolated values, not additional measurements.
7. **Limited MiniRocket scope:** One target, 785 cycles, two fold assignments, a 12-trial budget, imperfect class balance, and no held-out MiniRocket test. Its selected validation performance is not a general-purpose test estimate.
8. **Perfect classification on some partitions:** Near-100% Cooler/Pump scores must not be interpreted as proof of robust deployment performance across operating regimes.

---

## 11. Reproducing Part 2

1. Download the source dataset from the [UCI repository](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) and place all original `*.txt` sensor files plus `profile.txt` in `MyDrive/hydraulic_dataset/`. Keep the same cycle row ordering.
2. Open [`notebooks/01_and_02_preparation.ipynb`](../../notebooks/01_and_02_preparation.ipynb) in Google Colab and mount the correct Google Drive account. The notebook expects `MyDrive/hydraulic_project_outputs/` for saved outputs.
3. Execute **Sections 2.1–2.5** to generate the feature matrix, 10 Hz tensor, metadata, and initial splits. Then use **Sections 2.6–2.13** for the original seed-42 criterion-selection pilot, eight model tests, figures, and verification.
4. For the follow-up, execute **Sections 2.14–2.21** in notebook order. These construct/freeze seeds 101, 202, 303, tune RF using training-only folds, inspect training/validation gaps, perform the targeted regularization follow-up, and save the 24 final RF test predictions, metrics, and figures.
5. For the MiniRocket frequency pilot, use **Sections 2.22–2.22.8**, keeping the same 785-cycle training-only subset and saved run-separated folds. The tested dependency setup used `numpy==2.3.5`, `numba==0.63.1`, `aeon==1.6.0`, and Optuna 4.x. A Colab restart after installing incompatible dependencies is sometimes necessary. Restore variables from the saved metadata/folds, rather than rerunning expensive RF experiments after a restart.
6. Completed Optuna studies and prediction files are saved, so **inspection and auditing need not retrain the models**. To verify the existing outputs, execute **Sections 2.23.1–2.23.3** with the correct path variables. Keep saved seed/test partitions fixed and never select hyperparameters using outer test performance.

Environment/library versions may influence exact numerical reproducibility; the saved per-trial and per-prediction artifacts are the reference for the reported results.

---

## 12. Conclusion and next stage

The original seed-42 Random Forest pilot showed a large random-versus-run test gap for Valve and Accumulator. The follow-up three-seed experiment found the same **qualitative sensitivity**, with mean accuracy changing from **97.66% to 73.89% for Valve** and **98.26% to 61.78% for Accumulator** when switching from random to run-based evaluation. Cooler and Pump remained near-perfect under both protocols. Stronger RF tree constraints did not improve validation Macro F1 in the targeted follow-up.

The MiniRocket pilot made the initial 10 Hz choice testable: with fixed settings, 10 Hz performed best among 10/20/50/100 Hz; after 12 Optuna trials, its best observed run-separated **validation** Macro F1 was **0.6474** at 10 Hz with 1,680 kernels and Ridge alpha approximately 24.33.

**Part 2 is completed as a preparation-and-pilot stage, not as the full answer to the scientific paper.** The subsequent completed stages compare Random Forest, XGBoost, MiniRocket, and CNN under appropriate held-out protocols and investigate the causes of differences between splitting methods, including neighboring-cycle similarity, acquisition-order or temperature-related shortcuts, unseen complete fault combinations, and chronological generalization.


For the completed primary comparison and retrospective sensitivity extension, see the [main project guide](../../README.md), [updated Part 4](../part_04_research_analysis/README.md), and [Part 6](../part_06_hyperparameter_sensitivity/README.md).
