# Part 3 — Main Experiments: Split-Sensitive Hydraulic Fault Diagnosis

**Project:** Hydraulic Condition Monitoring  
**Dataset:** [UCI Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)  
**Main implementation:** [`notebooks/03_main_experiments.ipynb`](../../notebooks/03_main_experiments.ipynb) (Sections **3.1–3.9**)  
**CNN V2 GPU-resume implementation:** [`notebooks/03_cnn_v2_kaggle_resume.ipynb`](../../notebooks/03_cnn_v2_kaggle_resume.ipynb) ([Kaggle notebook](https://www.kaggle.com/code/sevanrrostami/notebook34777de66c))  
**Status (19 November 2026):** All four-model held-out comparison artifacts are saved; the 48 CNN V2 checkpoints, predictions, scalers and histories have been synchronized to Google Drive. Research-question interpretation is supported by Part 3 analyses, with the qualifications below. Formal final paper synthesis and additional independent reproducibility review remain separate tasks.

> **Final status update (December 2026):** The later fixed CNN V1 grid is now complete and replaces CNN V2 in the primary analysis. See [CNN V1](../part_05_cnn_v1_frozen_baseline/README.md), [updated Part 4](../part_04_research_analysis/README.md), and [Part 6 sensitivity analysis](../part_06_hyperparameter_sensitivity/README.md). The following report records the historical Part 3 state, not the final project status.

> **Historical interpretation boundary (November 2026).** The Random Forest, XGBoost and MiniRocket main protocols use fixed settings. The complete 48-experiment CNN comparison uses **CNN V2**, an **exploratory, post-hoc refined** architecture/policy following Optuna and training-policy analysis. The earlier **untuned, fixed CNN V1** is preserved as a protocol and smoke test, but it is **not** a full 48-experiment grid. Thus, the entire study must **not** be described as four completely untuned model families. Ask the supervisor whether a complete frozen CNN V1 comparison is required for strict protocol compliance.

## Visual evidence index

These are **actual Part 3-generated figures**, not stock illustrations. Each visual is accompanied by a result table and the underlying CSV in the sections below. They render on GitHub **after** the corresponding PNG files are pushed to `outputs/part3/figures/`.

| Split sensitivity (RQ1) | Nearest-neighbor structure (RQ2) |
|---|---|
| ![Random-minus-run accuracy gap](../../outputs/part3/figures/four_model_random_run_gap.png) | ![Nearest-neighbor distance by split](../../outputs/part3/figures/rq2_neighbor_similarity.png) |

| New fault combinations (RQ3) | Future-period generalization (RQ4) |
|---|---|
| ![Combination split Macro F1](../../outputs/part3/figures/four_model_combination_macro_f1.png) | ![Chronological Macro F1](../../outputs/part3/figures/four_model_time_macro_f1.png) |

**Figure interpretation:** The new RQ1 gap chart is regenerated from the saved `four_model_random_run_gaps.csv` during documentation packaging. Other graphs are the original artifacts from the Part 3 Drive folder. These four charts summarize held-out test evaluations except the RQ2 nearest-neighbor panel, which uses **training-only internal validation**.

---

## 1. Purpose

The central question is whether machine-learning accuracy for hydraulic fault diagnosis depends on the way observations are divided between training and testing. A single 60-second cycle is not necessarily an independent sample: consecutive cycles often share operating conditions and closely related sensor patterns. If individual cycles are randomly assigned to train and test, predictions may be easier than they would be on new operating runs, new fault combinations, or a future recording period.

**Part 3 is the original empirical stage.** It executes the full main-experiment grid, holds the recorded train/test assignments fixed across model families, saves predictions before computing metrics, and tests specific explanations for differences between evaluation protocols. Input preparation and exploratory groundwork are documented separately in [Part 1](../part_01_dataset_groundwork/README.md) and [Part 2](../part_02_preparation_and_first_test/README.md).

This stage is an **evaluation-design study**, not a model-accuracy competition. We report unfavorable results as well as favorable ones. Score differences between two different test partitions are an observed **evaluation-protocol gap**, not automatically a causal estimate of leakage.

### Supervisor's main-experiment checklist

| Requirement | What Part 3 contains | Assessment |
|---|---|---|
| Four models × four targets × four splits × three seeds | 192 saved held-out model evaluations: 48 each for Random Forest, XGBoost, MiniRocket and **CNN V2** | **Completed numerically**, with the CNN V2 protocol qualification above |
| Save every prediction and derive metrics from those files | Per-experiment prediction CSVs; independent held-out test evaluations; 192-row metric table and 64-row aggregate | **Completed** |
| Fixed comparable train/test partitions | Reuses saved Part 2 split CSVs; within each target/split/seed the four model results have matching train/test sizes and class coverage | **Completed**; full row alignment is checked in individual model evaluation cells |
| RQ1 random versus run evaluation | Mean and seed-level accuracy gaps for all four models and targets | **Answered descriptively**, not causally |
| RQ2 possible neighboring-cycle memorization and temperature shortcut | Nearest-neighbor/proximity, temperature ablation, prediction correctness, matched temporal-exclusion experiments on training-only partitions | **Substantial diagnostic evidence**; a definitive memorization/shortcut claim is **not** justified |
| RQ3 unseen complete fault combinations | Combination-based held-out metrics, per-combination analysis for the earlier three families, four-model Macro F1 comparison | **Answered at the dataset/protocol level** |
| RQ4 a later recording period | Common fixed chronological test period, class-level diagnostics for first three families, four-model held-out metrics | **Answered with major class-coverage and period-independence limitations** |
| No test-based tuning or early stopping | Baseline protocols frozen; CNN V2 validation/epoch selection is restricted to inner training partitions | **Safeguard documented**, but post-hoc exploratory CNN V2 does not satisfy a literal *no hyperparameter tuning at all* rule |

---

## 2. Part 3 experimental contract

The experiments use **2,205 existing 60-second cycles** and four component targets (**Cooler, Valve, Pump, Accumulator**) from the [UCI Hydraulic Condition Monitoring dataset](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems). Input matrices were frozen before the main comparisons: **136 within-cycle statistics** for Random Forest/XGBoost and the **17-channel 10-Hz tensor `(2205, 17, 600)`** for MiniRocket/CNN. Cycle order, target labels, `run_id`, and `combination_id` are metadata, not predictive features.

| Split | What the held-out set tests | Main caveat |
|---|---|---|
| **Random** | New cycles sampled across the recording | Same consecutive runs and complete fault combinations can appear in train and test |
| **Run** | Different contiguous unchanged-condition runs (`run_id`) | Run IDs are label-derived, not independently certified physical sessions |
| **Combination** | Entirely unseen four-component joint condition tuples (`combination_id`) | Individual fault levels may still occur in training |
| **Time** | Later recording cycles after training on earlier cycles | One fixed period, with missing Cooler classes in the test interval |

All experiments use seeds **101, 202, 303**. The chronological test period (cycles **1,768–2,205**) is identical across the three seeds; its repeated model scores are **not** three independent future periods. Exact saved splits reside in `MyDrive/hydraulic_project_outputs/part2_extension/splits/` and should be committed to `splits/part3/`.

## 3. Methods and experimental safeguards

### 3.1 The four model families

**Random Forest (Sections 3.4–3.4.10).** Uses the 136 statistical features, with 500 trees, Gini splitting, square-root feature sampling, bootstrap sampling, and other fixed settings from `frozen_protocol_v1.json`. Part 3 also includes run-separated learning curves, grouped-validation diagnostics, class-level error studies, and the RQ2 controlled experiments.

**XGBoost (Section 3.5).** Uses the same 136 statistics with a fixed boosting protocol (300 estimators, depth 4, learning rate 0.05, row/feature subsampling 0.8, regularization). Its training, held-out predictions and grouped-validation diagnostics are saved separately from Random Forest.

**MiniRocket + Ridge classifier (Section 3.6).** Uses the 17-channel 10-Hz signals, 840 MiniRocket kernel features and fixed Ridge alpha 1.0 in the main experiments. The MiniRocket transformation, scaling and classifier are fitted on the training partition. The Ridge classifier is not reported as yielding calibrated class probabilities.

**1D CNN and exploratory CNN V2 (Section 3.7).** The original frozen CNN V1 uses two convolutional layers with 32/64 filters, kernel size 5, dropout 0.2, Adam learning rate 0.001 and 20 fixed epochs, without early stopping. This is preserved as the original protocol and smoke-test implementation. After examining earlier benchmark outcomes, the project developed **CNN V2** via inner-development Optuna and training-policy sensitivity studies. CNN V2 was subsequently frozen across the 48 outer experiments. For each outer fit, two run-disjoint **inner training-only** folds select the number of epochs; a fresh model is then trained on the full assigned outer-training data, and the outer test predictions are saved once. Its weights, scalers, inner histories and final histories are archived.


![CNN V2 exploratory inner-validation study](../../outputs/part3/figures/cnn_v2_optuna_trial_scores.png)

*Figure: CNN V2 exploratory Optuna inner-validation trial scores; shown to disclose post-hoc model development, not as independent test evidence. Source: `part3_main_experiments/figures/cnn_v2_optuna_trial_scores.png`.*

### 3.2 Leakage and provenance controls

1. **Saved split files** define membership. Observations are disjoint across training/test partitions; run and combination group isolation is checked when appropriate.
2. **Training-only preprocessing.** Tree-model feature extraction is per cycle; the CNN's sensor normalization parameters are computed from the assigned outer-training data and are applied unchanged to outer test cycles. MiniRocket/Ridge fitting occurs on training data.
3. **Training-only validation.** Grouped diagnostics and CNN V2 training-duration selection do not use outer test observations. CNN V2 development uses an intersection of available outer-training partitions; it is explicitly an exploratory step.
4. **Frozen test evaluation.** Predictions are stored with row/cycle identifiers, true labels, predictions and applicable metadata/hashes. Later metric cells read these files rather than generating fresh test predictions.
5. **Reproducibility.** Configuration JSONs, split files, seed identifiers, training histories and predictions are retained. The tests check output-file coverage, IDs, label alignment, class probabilities where applicable, and the expected number of metric rows.

**Caveat:** These checks give evidence of correct bookkeeping and separation under the implemented protocol. They do not constitute an independent external code audit, prove the absence of *every* leakage mechanism, or ensure identical reruns across different library/hardware versions.

### 3.3 Experiment count

For each model family:

`4 targets × 4 split strategies × 3 seeds = 48 held-out experiments`

For four model families: **192 total held-out evaluations**. The test-metric CSV has **192 rows**, one per experiment; the model/target/split summary has **64 rows**, each summarizing three training seeds. **These are not 192 statistically independent test datasets.**

---

## 4. Results for RQ1 — Does a random split overestimate performance, and by how much?

**Answer: Sometimes dramatically, especially for Valve and Accumulator, but not universally.** The measured quantity below is **mean random-split accuracy minus mean run-based accuracy**, across the three seeds, in **percentage points (pp)**. Positive values mean the random-split evaluation produced the higher score; negative values mean the run-based evaluation was slightly higher.

| Target | Random Forest | XGBoost | MiniRocket | CNN V2 (exploratory) |
|---|---:|---:|---:|---:|
| Cooler | **−0.10 pp** | +2.50 pp | +1.73 pp | +0.63 pp |
| Valve | **+42.58 pp** | +15.10 pp | +2.21 pp | +0.00 pp |
| Pump | −0.11 pp | −0.46 pp | +1.38 pp | −0.68 pp |
| Accumulator | **+36.12 pp** | **+33.84 pp** | +15.51 pp | **+47.38 pp** |

Source: `part3_main_experiments/tables/four_model_random_run_gaps.csv`. Values are displayed rounded; the CSV is authoritative.


![Held-out Macro F1 on unseen runs by model](../../outputs/part3/figures/four_model_run_macro_f1.png)

*Figure: Held-out Macro F1 by model and target under run-separated evaluation; values come from the 64-row model summary. Source: `part3_main_experiments/figures/four_model_run_macro_f1.png`.*

**What the evidence means.** Random Forest Valve accuracy averages **98.49% random** versus **55.90% run-separated**; for Accumulator, **99.02%** versus **62.89%**. CNN V2 Accumulator accuracy averages **83.60% random** versus **36.22% run-separated**. Large changes make a random-split result a poor stand-alone indicator of performance on unseen runs for those model-target combinations. Conversely, Cooler and Pump often remain high with either strategy, and CNN V2 Valve does not show a random-to-run degradation. The hypothesis of overoptimistic random-split evaluation is therefore **strongly supported for some targets/models but rejected as a universal claim**.

**What it cannot establish.** Random and run-separated test sets differ in group composition, class balance, difficulty, and sometimes size. The score gap therefore **does not measure a pure causal leakage effect**. Report it as an **evaluation protocol gap**; investigate mechanisms in RQ2 and use more than one split to communicate uncertainty.

For a second view, the held-out **run-based Macro F1** scores are:

| Target | Random Forest | XGBoost | MiniRocket | CNN V2 (exploratory) |
|---|---:|---:|---:|---:|
| Cooler | **0.9987** | 0.9689 | 0.9820 | 0.9909 |
| Valve | 0.4299 | 0.7907 | 0.9607 | **1.0000** |
| Pump | 0.9949 | **0.9955** | 0.9531 | 0.9820 |
| Accumulator | 0.6757 | 0.6951 | **0.7959** | 0.3712 |

Source: `four_model_test_summary.csv`. These results illustrate that no single model is consistently strongest over every target.

---

## 5. Results for RQ2 — Why can random evaluation be optimistic?

The notebook studies **three related hypotheses**: nearby training/validation cycles, dependence of correctness on proximity, and whether temperature signals encode run-specific contextual information. These experiments use **inner development/validation data from the outer training partitions only**, preserving the held-out tests.

### 5.1 Neighboring-cycle similarity: meaningful proximity differences

Across three outer seeds, the nearest feature-space training neighbor for a validation cycle belonged to the **same run about 68–70% of the time under inner random splitting**, compared with **0% under inner run-separated splitting**. The fraction whose nearest feature-space neighbor was within five acquisition cycles was approximately:

| Internal strategy | Within-five-cycle share across seeds | Same-run nearest-neighbor share |
|---|---:|---:|
| Random | **50.0%–55.4%** (about 53.1% average) | **68.4%–69.9%** |
| Run-separated | **7.3%–11.8%** (about 9.8% average) | **0%** |

Source: `rq2_neighbor_similarity_summary.csv`. Median temporal gaps to the closest feature-space training neighbor were around **5–5.5 cycles** under random splitting versus **15.5–31 cycles** with run separation. This is **direct evidence that random splitting mixes substantially more temporally adjacent and same-run observations**. Feature-space similarity alone is not proof of memorization or a causal explanation of every test-score gap.


![Training-only nearest-neighbor distances](../../outputs/part3/figures/rq2_neighbor_similarity.png)

*Figure: Median feature-space nearest-neighbor distance under random versus run-separated internal validation (not an outer held-out test). Source: `part3_main_experiments/figures/rq2_neighbor_similarity.png`.*

### 5.2 Prediction correctness versus proximity: informative, not uniform

Random-split observations with feature-space neighbors within five cycles were modestly more accurate than those with more distant neighbors: the reported mean **near-minus-far accuracy gap** was approximately **+0.21 pp Cooler**, **+2.25 pp Valve**, **+1.62 pp Pump**, and **+1.84 pp Accumulator**. Run-separated associations were heterogeneous (including a **negative** Valve near-minus-far gap). These contrasts are descriptive and may be affected by fault class, run difficulty, and class distributions.

Source: `rq2_proximity_accuracy_summary.csv` and `rq2_correctness_all_predictions.csv`.


![Validation accuracy by temporal proximity](../../outputs/part3/figures/rq2_proximity_vs_correctness.png)

*Figure: Internal validation accuracy contrasts near versus far training neighbors; associations vary by target and cannot establish causality. Source: `part3_main_experiments/figures/rq2_proximity_vs_correctness.png`.*

### 5.3 Temperature features: evidence of information, not proof of a shortcut

Run-separated GroupKFold evaluation of Random Forest compared **all 136 features**, **104 excluding TS1–TS4**, and **32 temperature-only statistics**. Mean validation Macro F1 across outer seeds was:

| Target | All features | Without temperature | Temperature only |
|---|---:|---:|---:|
| Cooler | 0.9831 | 0.9842 | 0.9277 |
| Valve | 0.4219 | **0.4504** | 0.1858 |
| Pump | 0.9935 | 0.9916 | 0.6178 |
| Accumulator | **0.7713** | 0.7351 | 0.6042 |

Source: `rq2_temperature_ablation_summary.csv` and `rq2_temperature_ablation_paired.csv`.

Temperature features carry useful information for some targets, particularly Accumulator, but for Valve the temperature-only model performs poorly and removing temperature **slightly improves** Macro F1. Consequently the initial expectation that temperature alone acts as a dominant acquisition-time shortcut is **not convincingly demonstrated** by these tests. Retraining after removing sensors also changes Random Forest's effective feature-sampling behavior, so differences are not isolated causal effects of sensor information.


![Temperature ablation across fault targets](../../outputs/part3/figures/rq2_temperature_ablation.png)

*Figure: Run-separated internal-validation Macro F1 using all features, without temperature channels, or temperature channels only. Source: `part3_main_experiments/figures/rq2_temperature_ablation.png`.*

### 5.4 Controlled temporal-exclusion test: stronger, still limited evidence

A targeted internal Random Forest experiment kept the same validation cycles and compared (1) the original training set, (2) removal of training cycles within **±1 acquisition cycle** of any validation observation, and (3) three **matched random-removal** controls retaining exactly the same number of cycles from each run. The protocol was frozen before examining resulting performance; all outer test data were excluded.

The difference in **Macro F1 between temporal exclusion and the matched removal controls** was:

| Target | Exclusion minus matched control |
|---|---:|
| Cooler | −0.0037 (−0.37 pp) |
| Valve | **−0.0148 (−1.48 pp)** |
| Pump | approximately 0.0000 |
| Accumulator | **−0.0133 (−1.33 pp)** |

Source: `rq2_temporal_exclusion_summary.csv` and `rq2_temporal_exclusion_paired.csv`. A ±1-cycle exclusion retains only about **64–65%** of the original inner training set; matched controls mitigate the data-volume confound but cannot remove every distributional confound. A ±5-cycle exclusion would retain only about **11–13%** and was therefore not adopted as the primary comparison. Valve and Accumulator show a small additional performance loss when *adjacent* cycles are removed, consistent with a degree of local temporal dependence; Pump does not. Three overlapping seeds and small effects mean **this is suggestive evidence, not proof of memorization or a population-level causal effect**.


![Controlled temporal-exclusion difference to matched controls](../../outputs/part3/figures/rq2_temporal_exclusion_controlled.png)

*Figure: Macro F1 change when ±1-cycle neighbors are excluded versus same-size matched removal controls, measured within outer training data. Source: `part3_main_experiments/figures/rq2_temporal_exclusion_controlled.png`.*

**RQ2 verdict:** The project **demonstrates substantially greater same-run/temporal proximity under random partitioning**, and the matched-exclusion experiment provides qualified evidence that temporal adjacency can matter. It **does not prove that the models simply memorize near-duplicates**, nor establish a decisive temperature-based shortcut. This nuanced outcome is important and should remain visible in the paper.


### 5.5 Class-level confusion-matrix evidence (Random Forest)

The following are **row-normalized confusion matrices with raw counts in parentheses** from **run-separated development validation, outer seed 101**. Their purpose is to reveal which component states the tree baseline confuses under group separation; **they are not the outer held-out test confusion matrices**. For the paper's held-out claims, use the prediction CSVs and independent test-metric tables.

![Valve class confusion matrix under run-separated validation](../../outputs/part3/figures/rf_valve_run_seed101_confusion.png)

*Valve: class 90 is frequently confused with classes 80 and 100 in the internal run-separated folds; only about 15% of actual class-90 examples lie on the matrix diagonal.*

![Accumulator class confusion matrix under run-separated validation](../../outputs/part3/figures/rf_accumulator_run_seed101_confusion.png)

*Accumulator: run-separated validation shows class-specific recall differences (e.g., the diagonal is approximately 0.66 for class 100 and 0.93 for class 130), even when aggregate metrics are high.*

---

## 6. Results for RQ3 — Can models classify unseen fault combinations?

The combination-based split excludes entire **complete tuples** `(cooler, valve, pump, accumulator)` from training. These are unseen **joint configurations**, not necessarily unseen *individual levels* of a component label. Macro F1 (means over three seeds) is:

| Target | Random Forest | XGBoost | MiniRocket | CNN V2 (exploratory) |
|---|---:|---:|---:|---:|
| Cooler | 0.9965 | 0.8992 | **0.9982** | 0.9979 |
| Valve | 0.4631 | 0.7470 | 0.9601 | **0.9978** |
| Pump | **0.9950** | 0.9896 | 0.9300 | 0.9498 |
| Accumulator | **0.8854** | 0.8849 | 0.8647 | 0.6680 |

Source: `four_model_combination_macro_f1.csv`. Earlier three-model supplementary analysis in `three_model_unseen_combination_summary.csv` reports **mean per-combination accuracy** over **87 combination evaluations per model/target**, which is a *different averaging convention* from the cycle-level Macro F1 above; do not mix the two measures.


![Unseen complete fault combinations held-out Macro F1](../../outputs/part3/figures/four_model_combination_macro_f1.png)

*Figure: Held-out complete-combination test Macro F1 means across seeds; full joint tuples were excluded from training. Source: `part3_main_experiments/figures/four_model_combination_macro_f1.png`.*

**Answer:** Generalization to unseen complete fault combinations is **possible for several targets and models**, but differs sharply by algorithm. For example, Random Forest Valve Macro F1 falls to **0.4631**, whereas MiniRocket obtains **0.9601** and exploratory CNN V2 **0.9978**. Accumulator is comparatively difficult for CNN V2 (**0.6680**) despite strong performance by the other three methods. Because specific held-out configurations and class proportions vary, even high scores do not establish independent identification of each physical fault in arbitrary new environments.

---

## 7. Results for RQ4 — Can models handle a later recording period?

The fixed chronological protocol trains on **cycles 1–1,767** and tests on **cycles 1,768–2,205**, using the acquisition order established in Part 1. Mean held-out chronological Macro F1 is:

| Target | Random Forest | XGBoost | MiniRocket | CNN V2 (exploratory) |
|---|---:|---:|---:|---:|
| Cooler | **Not estimable** | **Not estimable** | **Not estimable** | **Not estimable** |
| Valve | 0.5794 | 0.7190 | 0.9189 | **0.9734** |
| Pump | **1.0000** | **1.0000** | 0.8501 | **1.0000** |
| Accumulator | 0.1171 | 0.1010 | **0.2719** | 0.0331 |

Source: `four_model_time_macro_f1.csv` and `four_model_test_summary.csv`.


![Later-recording chronological Macro F1](../../outputs/part3/figures/four_model_time_macro_f1.png)

*Figure: Held-out fixed chronological test Macro F1; Cooler missing values indicate incomplete class coverage, not zeros. Source: `part3_main_experiments/figures/four_model_time_macro_f1.png`.*

The most challenging chronological target is **Accumulator**: even the highest Macro F1, MiniRocket **0.2719**, is poor. Valve spans much better to worse outcomes depending on model family. Pump remains highly predictable for most methods. The test period contains **only Cooler class 100**, so a perfect Cooler *accuracy* cannot show recognition of all three Cooler classes; consequently full-class Macro F1 and balanced accuracy are **not reported**. This is **not** a missing-code error.

**Answer:** Model robustness to a later time period is **highly target- and model-dependent**, and severe degradation is apparent for Accumulator. All three seed runs use **the same chronological test observations**, so the three scores quantify training randomness, **not three independent forward-time replications**. This chronological protocol approximates a forward-in-recording question but is not a field deployment or repeated multi-period validation study.

---

## 8. General findings and how to frame the paper

1. **Random cycle-level evaluation can substantially inflate the apparent performance of specific models and fault targets.** Large Valve and Accumulator random-to-run gaps demonstrate why this dataset should not be reported from random test scores alone. The effect is not universal.
2. **Run/combination/time group definitions test different aspects of generalization.** A model may classify unseen combinations well but struggle with unseen consecutive runs or a later period; one protocol cannot substitute for all the others.
3. **Mechanistic evidence is mixed, which strengthens the honesty of the contribution.** Random splitting produces many near-in-time same-run neighbors; controlled exclusion suggests a modest local dependence for Valve and Accumulator. Temperature ablation does *not* support a simple universal temperature-shortcut explanation.
4. **More complex models are not consistently superior.** Exploratory CNN V2 is strongest for several Valve evaluations but weak on Accumulator; MiniRocket often provides more stable Accumulator performance; Random Forest/XGBoost are excellent for other target/protocol combinations.
5. **Accuracy without coverage is misleading.** Chronological Cooler contains just one class; class support, Macro F1 and class-level diagnostics must accompany high accuracy.
6. **Paper contribution:** a reproducible, protocol-controlled, multi-model demonstration of how evaluation design changes measured hydraulic-fault performance, supplemented by mechanisms and an operationally relevant recommendation to report run-held-out, unseen-combination and chronological tests alongside the conventional random split.

These are observational findings from one public benchmark. Avoid statements such as “data leakage definitely explains every difference,” “temperature uniquely reveals the recording period,” “CNN V2 is the objectively best model,” or “100% chronological Cooler accuracy proves generalization.”

## 9. Recommended fairer evaluation protocol

A stronger future report or replication should:

1. Define the intended deployment scenario before splitting. For *new runs*, hold out whole `run_id` groups. For *new configurations*, hold out complete `combination_id` groups. For *later recorded conditions*, use chronological cutoffs with explicit per-class coverage.
2. Keep a **separate final held-out test partition**. Conduct all hyperparameter selection, preprocessing fits, feature selection and early stopping inside appropriately grouped **training-only** validation folds.
3. Freeze one configuration per model before any **confirmatory** comparison. Treat post-hoc experiments like CNN V2 as explicitly labeled exploratory supplements or reproduce an additional untouched fixed CNN V1 main grid if the supervisor requires it.
4. Reuse exactly the same saved test rows across models within a given protocol/seed, save every prediction with cycle ID and labels, and derive every table/plot programmatically.
5. Report **per-target/per-class support**, accuracy, Macro F1, balanced accuracy, **seed variability**, and unusable/undefined metrics caused by missing classes; explicitly report differences in test sizes and compositions.
6. Prefer several disjoint run/configuration/time evaluation folds or additional datasets before making population-level causal or deployment claims.

---

## 10. Saved evidence, images, and figure provenance

**Visual audit:** Every image referenced above is a distinct local PNG included with the new GitHub bundle; the publisher also copies **all** PNGs present in the Part 3 Drive figures folder, including diagnostic/learning-curve plots not embedded here. The six main graphics are `four_model_random_run_gap.png`, `four_model_run_macro_f1.png`, `rq2_neighbor_similarity.png`, `rq2_temperature_ablation.png`, `four_model_combination_macro_f1.png`, and `four_model_time_macro_f1.png`. Additional RQ2 images and the two confusion matrices support the mechanism discussion. The confusion matrices are **internal run-separated validation**, not externally held-out test confusion matrices. The CNN Optuna figure documents model selection and should not be used to claim test performance.

The **data evidence is the saved CSV and test-row identity checks, not merely the existence of a PNG**. All score tables and images should be reproducible from the saved files and scripts.



The authoritative complete Part 3 output collection is currently in **Google Drive**, not automatically in GitHub. The following paths are **source paths**, not claims that all artifacts are committed to the repository:

```text
MyDrive/hydraulic_project_outputs/
└── part3_main_experiments/
    ├── config/
    │   ├── frozen_protocol_v1.json
    │   ├── cnn_implementation_v1.json
    │   ├── cnn_v2_optuna_candidate.json
    │   ├── cnn_v2_policy_sensitivity_v1.json
    │   └── cnn_v2_frozen_protocol.json
    ├── predictions/
    │   ├── rf_{target}_{split}_seed{seed}.csv      # 48 RF files
    │   ├── xgboost/                            # 48 XGBoost prediction CSVs
    │   ├── minirocket/                         # 48 MiniRocket prediction CSVs
    │   └── cnn_v2/                             # 48 CNN V2 prediction CSVs
    ├── tables/
    │   ├── rf_main_test_metrics.csv
    │   ├── xgb_main_test_metrics.csv
    │   ├── mr_main_test_metrics.csv
    │   ├── cnn_v2_main_test_metrics.csv
    │   ├── four_model_test_metrics.csv          # 192 rows
    │   ├── four_model_test_summary.csv          # 64 rows
    │   ├── four_model_random_run_gaps.csv
    │   ├── four_model_combination_macro_f1.csv
    │   ├── four_model_time_macro_f1.csv
    │   ├── rq2_neighbor_similarity_summary.csv
    │   ├── rq2_temperature_ablation_summary.csv
    │   ├── rq2_proximity_accuracy_summary.csv
    │   ├── rq2_temporal_exclusion_summary.csv
    │   └── ... additional class/seed/diagnostic manifests and CSVs
    ├── figures/
    │   ├── four_model_run_macro_f1.png
    │   ├── four_model_combination_macro_f1.png
    │   ├── four_model_time_macro_f1.png
    │   ├── rq2_temperature_ablation.png
    │   ├── rq2_proximity_vs_correctness.png
    │   ├── rq2_temporal_exclusion_controlled.png
    │   └── ... other training/diagnostic plots
    ├── diagnostics/
    │   ├── rf_group_cv/
    │   ├── rf_temporal_correctness/
    │   ├── rf_temporal_exclusion/
    │   ├── cnn_v2_main_inner/
    │   └── cnn_v2_main_history/                  # 48 final histories
    ├── models/cnn_v2/                           # 48 .pt checkpoints
    └── scalers/cnn_v2/                          # 48 .npz scalers
```

**Naming note:** The Random Forest predictions live directly within `predictions/`; XGBoost uses the `xgboost/` folder and MiniRocket the `minirocket/` folder. See the actual file tree when copying into the repository. Original untuned-CNN smoke-test outputs are distinct from the final CNN V2 grid.

### Kaggle GPU migration and provenance

The original Colab session stopped during the exploratory CNN V2 main grid after **21 completed experiments**. The project used a **private Kaggle dataset** (`hydraulic-cnn-v2-transfer`) containing a transfer copy of processed inputs, original splits, protocol files and saved results. The Kaggle notebook re-staged those files under `/kaggle/working/`, verified already saved experiment artifacts and trained only missing CNN V2 configurations on GPU in short, checkpointed batches.

Kaggle ultimately reported **48/48 saved models, predictions, scalers and histories**, after which `cnn_v2_checkpoint_after_batch.zip` was exported and its contents copied into the original Google Drive `part3_main_experiments/` tree. The original Colab notebook then **independently recalculated 48 CNN V2 held-out test metrics** from those saved predictions and performed the common four-model comparison. The **private Kaggle dataset is not itself a GitHub commit**, nor is a Kaggle notebook session a durable replacement for source control. Save a Kaggle notebook version and preserve the final checkpoint archive in private storage.

### Main figures to present

- **Run-based Macro F1:** `four_model_run_macro_f1.png` — compare models where consecutive runs are unseen.
- **Combination-based Macro F1:** `four_model_combination_macro_f1.png` — quantify recognition on unseen complete joint fault configurations.
- **Chronological Macro F1:** `four_model_time_macro_f1.png` — highlight severe Accumulator degradation and omitted Cooler Macro F1.
- **Proximity/correctness and controlled exclusion:** `rq2_proximity_vs_correctness.png`, `rq2_temporal_exclusion_controlled.png` — show how temporal adjacency may matter.
- **Temperature ablation:** `rq2_temperature_ablation.png` — explicitly documents that the proposed temperature shortcut is not a simple universal explanation.

If the associated files are uploaded to `outputs/part3/figures/` in GitHub, the README can embed them as relative Markdown images. Do not embed paths to files that have not yet been committed.

---

## 11. Reproduce or audit Part 3

1. Obtain the original public [UCI dataset](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems); do **not** commit duplicated raw sensor files to GitHub. Use Part 1/2 instructions to create `MyDrive/hydraulic_project_outputs/processed/` and the saved split CSVs in `part2_extension/splits/`.
2. Open `notebooks/03_main_experiments.ipynb` in Colab. Sections 3.1–3.3 load and audit the prepared inputs/splits and frozen protocols. RF, XGBoost and MiniRocket experiments are in Sections 3.4–3.6; CNN and the clearly labeled exploratory V2 are in 3.7.
3. **For verification, do not rerun the expensive training cells** if their prediction files already exist. Run their evaluation/summary cells from the saved predictions; Sections **3.7.6, 3.8, 3.8.1** create the final CNN and four-model tables and figures. Section **3.9** records interpretation and limitations.
4. For a fresh *full* CNN V2 rerun, use the saved frozen V2 protocol, inner training-only folds and `notebooks/03_cnn_v2_kaggle_resume.ipynb`. In Kaggle, attach the **private** dataset, select a GPU, verify the previously saved outputs, run controlled batches and preserve checkpoint archives. The original model checkpoints are not required to recalculate already saved prediction metrics.
5. The optional repository script `src/part_03_main_experiments/part3_generate_report.py` reads the saved Part 3 CSV tables and **regenerates numerical comparisons** without modifying models. Example after copying selected small tables from Google Drive:

   ```bash
   python src/part_03_main_experiments/part3_generate_report.py \
       --tables outputs/part3/tables
   ```

6. Confirm that RF, XGBoost, MiniRocket and CNN V2 each contain **48 distinct** target/split/seed metric records, the combined table has **192 distinct** records, the summary has **64 groups**, and the four-model tables are consistent with values computed from the 192 held-out records.

**Environment note:** The saved model protocols, dependency installs and runtime configuration in the notebooks are the precise implementation reference. Hardware, library changes and stochastic kernels can affect bitwise retraining reproducibility even when all saved-prediction metrics reproduce exactly.

## 12. Repository and artifact policy

GitHub tracks this README, the exact Part 3 notebook, the Kaggle resume code, split CSVs, **all saved held-out prediction CSVs**, summary and diagnostic CSVs, configuration JSONs, and the Part 3 figures linked above. The repository upload command is documented separately in `src/part_03_main_experiments/COLAB_TO_GITHUB.md`. **Do not commit** raw sensor files, the large `.npy` tensor, model `.pt` checkpoints, scaler archives, transfer ZIPs, or credentials; keep those private in Drive and/or Kaggle.

---

## 13. Remaining scientific limitations before conference-paper submission

- **Strict tuning rule:** CNN V2 was optimized in an exploratory phase. The strict requirement of one *untuned* CNN model compared with RF/XGBoost/MiniRocket remains only partially met. Either complete and report the original fixed CNN V1 48-run grid as the confirmatory CNN, or obtain explicit supervisory agreement that CNN V2 is an exploratory supplementary result. Do not present V2 as pre-registered or untuned.
- **Causal language:** A random-minus-run accuracy gap by itself confounds sampling dependence with test-composition differences. Temporal-exclusion controls strengthen mechanism analysis but do not prove model memorization.
- **Temperature shortcut hypothesis:** Temperature ablation provides mixed evidence and does not justify a categorical claim of shortcut learning.
- **Grouped independence:** `run_id` groups are based on stable label sequences, not externally verified acquisition sessions; shared environmental effects can persist across them.
- **Chronological data:** Only one forward-time test interval exists; the three seeds are repeated training initializations on the *same* period. The Cooler chronological test has **one** of three target classes, making full-class Macro F1 undefined.
- **Comparing model families:** RF/XGBoost use statistics while MiniRocket/CNN use 10-Hz raw signals, so a model-family difference also includes a representation difference.
- **Limited external validity:** Results are confined to one dataset and these fixed partitions. There are no independent plant deployments, repeated forward-time windows, or independently gathered hydraulic systems.
- **Unfinished final deliverable:** The IEEE conference-format manuscript is a later stage, with related-work verification, methods, correctly referenced tables/figures, uncertainty reporting, supervisor review and final reproducibility package.

## 14. Conclusion and next stage

**Part 3 achieved the complete 192-evaluation comparison using RF, XGBoost, MiniRocket and exploratory CNN V2, saved the predictions, independently recalculated metrics, and produced substantive evidence for RQ1–RQ4.** For RQ1, large random-to-run evaluation gaps occur in some model/target pairs, especially Valve and Accumulator. For RQ2, random validation examples are much more likely to share a run or be temporally near training examples, and controlled exclusions yield limited additional evidence; neither memorization nor a temperature shortcut is conclusively demonstrated. For RQ3, accuracy on previously unseen complete fault combinations varies substantially by model and component. For RQ4, forward-period performance is especially weak for Accumulator and cannot be fully assessed for Cooler because of missing classes.

**Part 4 — Research Analysis** will turn these saved results into a careful paper narrative, with reproducible figures, model/protocol-specific evidence, qualified causal language, and a transparent disclosure of CNN V2's exploratory development. The original Part 3 training outputs must remain unchanged when interpreting the evidence.
