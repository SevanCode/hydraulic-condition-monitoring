# Evaluating Machine Learning Generalization for Hydraulic Condition Monitoring

Research repository for a comparative study of Random Forest (RF), XGBoost, MiniRocket and Convolutional Neural Networks (CNNs) on the UCI Condition Monitoring of Hydraulic Systems dataset. The aim is to determine whether high classification scores under random splitting remain reliable when the evaluation involves unseen operating runs, unseen joint fault combinations or later recordings.

This repository preserves the full research process, including exploratory experiments, fixed-baseline comparisons, diagnostic analyses, retrospective hyperparameter selection a supplementary controlled Random Forest complexity analysis, and a comparative Optuna-only learning-curve analysis. **The evidence used in the study comes from the executed research notebooks and their generated predictions, CSV tables, figures, configuration files and integrity audits.** The exploratory CNN V2 results are retained for transparency, but the primary original four-model comparison uses CNN V1. The retrospective extensions are reported separately.

> **IMPORTANT — Reproducing the study: cloning this repository or opening the saved figures does not train the models. To reproduce the experiments, execute the code cells in the research notebooks in the order described in the Full notebook reproduction guide, using the original data, saved partitions and recorded configurations. The saved predictions and verification scripts are a separate way to verify the published numbers without retraining. Fresh training may differ numerically across software and hardware.**

## Contents

- [Research questions](#research-questions)
- [Dataset and representations](#dataset-and-representations)
- [Experimental design](#experimental-design)
- [All nine notebooks](#all-nine-notebooks)
- [Main results](#main-results)
- [Random Forest complexity and overfitting](#random-forest-complexity-and-overfitting)
- [Comparative Optuna-only learning curves](#comparative-optuna-only-learning-curves)
- [Evidence and output locations](#evidence-and-output-locations)
- [Quick verification without retraining](#quick-verification-without-retraining)
- [Full notebook reproduction guide](#full-notebook-reproduction-guide)
- [Reproduce Notebook 08 independently](#reproduce-notebook-08-independently)
- [Reproduce Notebook 09 independently](#reproduce-notebook-09-independently)
- [Expected completion checks](#expected-completion-checks)
- [Limitations and citation](#limitations-and-citation)

## Research questions

| Question | Objective |
|---|---|
| RQ1 — Random versus run-based evaluation | Determine whether high random-split performance transfers to unseen consecutive operating runs. |
| RQ2 — Possible reasons for performance differences | Investigate temporal proximity, nearest-neighbor similarity, temperature features, controlled temporal exclusion, class-level errors and learning behavior across the four model families (with RF complexity retained as supplementary evidence). |
| RQ3 — Unseen fault combinations | Examine classification of known component conditions when their joint four-component combination is absent from training. |
| RQ4 — Chronological generalization | Evaluate models trained on earlier observations and tested on later observations. |
| Hyperparameter sensitivity | Determine whether the observed conclusions depend on the original model configurations and whether selected configurations mitigate generalization difficulties. |

The contribution is the systematic comparison of evaluation strategies on the same benchmark, supported by diagnostic experiments and retrospective model-configuration analysis. We do not claim that differences between test cohorts are a causal measurement of leakage or that these experiments establish deployment reliability on other machines.

## Dataset and representations

Source: [UCI Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems), DOI [10.24432/C5CW21](https://doi.org/10.24432/C5CW21), Helwig, Pignanelli and Schütze.

| Property | Value |
|---|---|
| Operating cycles | 2,205 |
| Recording duration | 60 seconds per cycle |
| Sensor channels | 17 |
| Derived consecutive runs | 194 |
| Unique joint fault combinations | 144 |
| Classification targets | 4 |

| Target | Conditions |
|---|---|
| Cooler | 3, 20, 100% cooling efficiency |
| Valve | 73, 80, 90, 100% switching condition |
| Pump | 0, 1, 2 internal leakage severity codes |
| Accumulator | 90, 100, 115, 130 bar |

Channels: PS1–PS6 and EPS1 at 100 Hz; FS1–FS2 at 10 Hz; TS1–TS4, VS1, CE, CP and SE at 1 Hz. A joint fault combination is the tuple of all four component labels. A run is a maximal consecutive sequence of cycles with an unchanged tuple. The run IDs are derived from labels, not independently observed physical session identifiers.

![Fault conditions in recording order](outputs/figures/all_fault_labels_vs_cycle.png)

**Tabular representation:** mean, standard deviation, minimum, maximum, RMS, median, 25th and 75th percentiles for each of the 17 channels. The result is 136 features per cycle. RF and XGBoost use these statistical features.

**Time-series representation:** the 17 channels are resampled to 10 Hz, giving 600 samples per channel per cycle. MiniRocket and CNN use a tensor with shape `(2205, 17, 600)`. See [channel order](data/processed/raw_resampled_10hz_channels.csv). The original sensor files and large resampled tensor are not included in Git; regenerate them from the dataset.

Cycle ID, run ID, combination ID, target values and stability metadata are not predictive features. Any fitted transformations and CNN normalization parameters are estimated from training data only.

## Experimental design

### Evaluation strategies

| Strategy | Separation | Interpretation |
|---|---|---|
| Random | Random cycle-level split, approximately 80/20 | New cycles within the dataset; runs may overlap. |
| Run-based | Complete derived runs assigned to train or test | Generalization to unseen consecutive runs. |
| Combination-based | Complete joint fault tuples assigned to train or test | Known classes in unseen joint combinations. |
| Chronological (`time`) | Cycles 1–1767 train; 1768–2205 test | Generalization to a later recording period. |

Seeds **101, 202 and 303** are used for the randomized partitions and model randomness. There are ten distinct outer partitions: three random, three run, three combination and one fixed chronological partition. Grouped test sizes may deviate from exactly 20%. The chronological partition remains identical for all three seeds and contains 1,767 training and 438 test cycles. Do not substitute the preliminary seed-42 splits.

The original and selected model configurations are evaluated using the same saved partitions. Train and test membership, feature alignment, class coverage and relevant data/configuration hashes are audited. Random splitting permits related observations across the boundary by design; the grouped strategies address the corresponding overlap. Different strategies also have different test cohorts.

### Original fixed configurations

| Model | Main settings and rationale |
|---|---|
| Random Forest | 500 trees, Gini, unlimited depth, min split 2, min leaf 1, square-root feature sampling, bootstrap. Bagging baseline on statistical features. |
| XGBoost | 300 estimators, depth 4, learning rate 0.05, row/column subsampling 0.8. Boosted trees on the same features. |
| MiniRocket + Ridge | 840 requested kernels/features, Ridge alpha 1.0. Temporal representation without a deep trainable CNN. |
| CNN V1 | Two Conv1D layers (32/64 filters), kernel 5, ReLU, max pooling, adaptive average pooling, dropout 0.2, Adam learning rate 0.001, batch 32, exactly 20 epochs and a linear classifier. Cross-entropy, final epoch, training-only normalization. |

Exact settings are recorded in [frozen_protocol_v1.json](outputs/part3/config/frozen_protocol_v1.json) and [cnn_implementation_v1.json](outputs/part3/config/cnn_implementation_v1.json). These files, rather than the rounded summary, define the configurations. CNN V1 was originally specified with fixed settings; its full grid was completed after exploratory CNN V2 outcomes had been examined. The study is not wholly prospective or blinded.

### Metrics and experiment counts

Each configuration has 4 targets × 4 strategies × 3 seeds = 48 fits per model, giving **192 original and 192 selected/optimized main experiments**. The 384 main fits exclude pilot studies, Optuna trials, diagnostic fits and the later RF and comparative learning-curve follow-ups. Accuracy, precision, recall, Macro F1 and balanced accuracy are evaluated; class coverage is recorded. Macro F1 averages class-level F1 equally and is the principal metric. Full-class Macro F1 and balanced accuracy are reported as unavailable when expected test classes are absent. For chronological Cooler only class 100 is present, so its 100% accuracy cannot assess all three conditions.

Predictions are saved before metric aggregation. Main results are averaged across three seeds; the seeds are not independent datasets. A random-versus-nonrandom score gap is random score minus the corresponding nonrandom score, expressed in percentage points. This differs from the training–validation gap (training F1 minus internal validation F1).

### Diagnostic experiments

- Nearest neighbors: Euclidean distance on training-standardized statistical features; compare same-run membership, joint-combination membership and distance in acquisition order (within five cycles).
- Proximity versus correctness: compare near and distant neighbor groups; these are observational comparisons, not causal experiments.
- Temperature ablation: compare all 136 features, 104 non-temperature features and 32 temperature-only features under run-separated RF validation.
- Controlled temporal exclusion: compare full training, exclusion of training cycles within ±1 recording cycle of validation observations, and three random-removal repetitions matched to the number removed per operating run. The optimized RF extension repeats this procedure (60 fits).
- Training versus validation: Notebook 09 compares all four models and targets using the best non-reference Optuna trials, matched training fractions and run-separated validation. Notebook 08 retains the earlier RF-only depth analysis as supplementary evidence.
- Class-level errors: four RF confusion matrices from three-fold run-separated internal validation at outer seed 101; later class recall, chronological class-distribution shift and unseen-combination analysis.

### Retrospective hyperparameter selection

The intersection of the training memberships of all ten outer partitions contains **222 cycles, 27 runs and 25 joint combinations**. None belongs to any original outer test partition. Three combination-disjoint development folds (validation sizes 41, 35 and 146) contain every class of every target in training and validation. The objective is the equally weighted mean of 12 Macro F1 scores (four targets, three folds). TPE, seed 101, 30 completed Optuna trials per family (120 total), original reference settings and applicable library-default comparisons are recorded.

| Family | Selected configuration |
|---|---|
| RF | 600 trees, max depth 10, min split 11, min leaf 1, feature fraction 0.5, Gini |
| XGBoost | Library defaults with recorded objective and execution settings; higher development Macro F1 than the best Optuna configuration |
| MiniRocket | 3360 requested kernels, Ridge alpha approximately 0.00712239; SVD after a solver audit with identical predictions on all 12 development comparisons |
| CNN | 64/64 filters, kernel 5, dropout 0.3, batch 16, 50 epochs, learning rate approximately 0.00664798, weight decay 0.0001 |

One configuration per family is frozen before the 192 additional outer fits. Exact search spaces, trial records, settings and software versions are included in the original release archive. The small, uneven development folds and previous observation of baseline results limit interpretation. See [Part 6 documentation](src/part_06_hyperparameter_sensitivity/README.md).

## All nine notebooks

The nine notebooks are the reproducible record of our research. Notebooks 03 (Kaggle) and 04 are historical/exploratory, not alternative final baselines. The first notebook combines Parts 1 and 2. Notebook numbering and research-part numbering therefore differ.

| Notebook | Purpose and generated evidence |
|---|---|
| [01_and_02_preparation.ipynb](notebooks/01_and_02_preparation.ipynb) | Dataset inspection, exploratory plots, run/combination definitions, statistical features, 10 Hz resampling, pilot seed-42 experiments, exploratory RF/MiniRocket and sampling-frequency/regularization studies, final partition construction and audits. |
| [03_main_experiments.ipynb](notebooks/03_main_experiments.ipynb) | Frozen protocol, 48 fits each for RF/XGBoost/MiniRocket, grouped-validation scores, RF learning curve, confusion matrices, RQ2 diagnostics and the original CNN architecture plus exploratory CNN V2 workflow. |
| [03_cnn_v2_kaggle_resume.ipynb](notebooks/03_cnn_v2_kaggle_resume.ipynb) | GPU checkpoint/resume of the exploratory CNN V2 grid when Colab resources were limited. Preserves original splits and checks completed results. |
| [04_research_analysis.ipynb](notebooks/04_research_analysis.ipynb) | Historical V2-era RQ1–RQ4 analysis, tables, plots and prediction-level audit of 192 historical predictions. No model retraining. |
| [05_cnn_v1_original_frozen_baseline.ipynb](notebooks/05_cnn_v1_original_frozen_baseline.ipynb) | Completes all 48 fixed CNN V1 fits, saves predictions, histories, checkpoints/scalers and produces the primary four-model comparison. |
| [06_part4_refresh_with_cnn_v1.ipynb](notebooks/06_part4_refresh_with_cnn_v1.ipynb) | Authoritative original RQ1–RQ4 analysis using CNN V1; regenerated tables/figures, class coverage and 192-prediction audit. |
| [07_optuna_hyperparameter_sensitivity_stage1-2.ipynb](notebooks/07_optuna_hyperparameter_sensitivity_stage1-2.ipynb) | Common development set, 120 Optuna trials, selected configurations, 192 additional fits, paired comparisons, optimized RF temporal-exclusion analysis, detailed errors, 71-check audit and original final archive. |
| [08_random_forest_overfitting_analysis.ipynb](notebooks/08_random_forest_overfitting_analysis.ipynb) | Controlled RF depth sensitivity, matched learning curves, prediction-level evidence, development-overlap analysis, 22-check audit and separate Colab-generated results package. |
| [09_learning_curves_optuna.ipynb](notebooks/09_learning_curves_optuna.ipynb) | Primary comparative learning-behavior diagnostic: 576 fits, four models and targets, four training fractions, three seeds and grouped folds; prediction-derived losses, 16 endpoint comparisons, 12-check audit and a separate evidence archive. |

Research-stage documentation: [Part 1](src/part_01_dataset_groundwork/README.md), [Part 2](src/part_02_preparation_and_first_test/README.md), [Part 3](src/part_03_main_experiments/README.md), [Part 4 primary analysis](src/part_04_research_analysis/README.md), [exploratory CNN V2 analysis](src/part_04_research_analysis/README_exploratory_cnn_v2.md), [CNN V1](src/part_05_cnn_v1_frozen_baseline/README.md), [Part 6](src/part_06_hyperparameter_sensitivity/README.md) and [Part 7 RF outputs](outputs/rf_depth_followup/README.md). [ROC/PR notes](src/part_04_research_analysis/README_ROC_PR.md) are supplementary. Older stage documentation describes the state of the research at that point, not necessarily the final comparison.

## Main results

### Overall held-out Macro F1

The values are equal-weight averages over the 15 evaluable target–strategy conditions per model (chronological Cooler excluded), not pooled F1 scores.

| Model | Original | Selected | Held-out change (pp) | Development change (pp) |
|---|---:|---:|---:|---:|
| RF | 80.66% | 84.49% | +3.83 | +8.80 |
| XGBoost | 85.00% | 84.65% | −0.35 | +1.50 |
| MiniRocket | 89.42% | **90.45%** | +1.02 | +2.23 |
| CNN | 77.01% | 78.77% | +1.76 | +11.94 |

Across 60 evaluable comparisons, 25 improved, 30 worsened and 5 were unchanged. Development improvements did not uniformly transfer to held-out testing.

### Complete Macro F1 comparison

Values are mean percentages across three seeds, original → selected. For full precision use the saved publication CSVs.

| Model | Target | Random | Run | Combination | Time |
|---|---|---:|---:|---:|---:|
| RF | Cooler | 99.77 → 99.77 | 99.87 → 99.05 | 99.65 → 99.70 | N/A |
| RF | Valve | 98.16 → 96.99 | 42.99 → 73.84 | 46.31 → 69.34 | 57.94 → 68.49 |
| RF | Pump | 99.54 → 98.87 | 99.49 → 98.94 | 99.50 → 98.22 | 100 → 100 |
| RF | Accumulator | 98.85 → 98.23 | 67.57 → 70.82 | 88.54 → 85.23 | 11.71 → 9.78 |
| XGBoost | Cooler | 99.62 → 99.62 | 96.89 → 97.68 | 89.92 → 89.94 | N/A |
| XGBoost | Valve | 98.23 → 98.01 | 79.07 → 78.28 | 74.70 → 73.14 | 71.90 → 73.50 |
| XGBoost | Pump | 99.05 → 98.90 | 99.55 → 99.07 | 98.96 → 98.78 | 100 → 100 |
| XGBoost | Accumulator | 99.04 → 98.64 | 69.51 → 69.55 | 88.49 → 86.02 | 10.10 → 8.66 |
| MiniRocket | Cooler | 99.85 → 99.77 | 98.20 → 98.07 | 99.82 → 97.72 | N/A |
| MiniRocket | Valve | 99.04 → 99.61 | 96.07 → 96.81 | 96.01 → 97.85 | 91.89 → 96.60 |
| MiniRocket | Pump | 97.30 → 99.33 | 95.31 → 96.51 | 93.00 → 94.48 | 85.01 → 87.41 |
| MiniRocket | Accumulator | 96.63 → 93.58 | 79.59 → 84.79 | 86.47 → 86.35 | 27.19 → 27.81 |
| CNN | Cooler | 99.77 → 99.77 | 99.87 → 97.39 | 99.79 → 99.71 | N/A |
| CNN | Valve | 90.45 → 100 | 75.41 → 100 | 75.10 → 100 | 78.47 → 96.69 |
| CNN | Pump | 98.99 → 98.76 | 96.15 → 88.88 | 93.44 → 86.68 | 83.52 → 47.62 |
| CNN | Accumulator | 63.95 → 63.71 | 41.60 → 45.00 | 55.35 → 53.99 | 3.29 → 3.31 |

### RQ1–RQ4 findings

- **RQ1:** random splitting yielded higher accuracy in 12 of 16 original model–target comparisons. RF Valve Macro F1 fell from 98.16% to 42.99% under run separation. Optimization improved run-based Valve to 73.84%, reducing its random–run gap from 55.17 to 23.15 pp. MiniRocket generally handled Valve more reliably. Cooler and Pump often performed well, while Accumulator frequently showed large reductions. The test partitions differ, so the gaps cannot be attributed exclusively to temporal dependence or overfitting.
- **RQ2:** same-run nearest training neighbors occurred in 69.12% of random validation cycles versus 0% under run separation. Neighbors within five cycles occurred in 53.06% versus 9.77%. Removing temperature features improved Valve by about 2.85 pp but reduced Accumulator by 3.62 pp. Near/far correctness was inconsistent. Original exclusion-minus-random-control effects for Valve and Accumulator were −1.48 and −1.33 pp; optimized effects were −0.75 and −1.64 pp. These effects do not fully explain the much larger RQ1 gaps. Notebook 09 shows large persistent valve gaps for the tree ensembles, high training and validation losses for CNN accumulator classification, and generally small cooler/pump gaps. Notebook 08 is supplementary.
- **RQ3:** all original models achieved higher Accumulator Macro F1 on the combination-based partitions than on the run-based partitions. RF Valve improved from 46.31% to 69.34% after selection; original MiniRocket achieved 96.01%. Joint conditions and partition composition matter, not simply the restrictiveness of the split.
- **RQ4:** original Accumulator Macro F1 ranged from 3.29% (CNN) to 27.19% (MiniRocket); after selection it remained low. All optimized models struggled with the 100 and 115 bar conditions, together 266 of 438 chronological test cycles. Cooler has one test class only. Distribution differences and error patterns are descriptive evidence, not a proven physical explanation.

### Class-level evidence

The four original RF confusion matrices are derived from internal run-separated validation with outer seed 101. Cooler and Pump exhibit strong performance. Valve frequently confuses 80% and 90% conditions and misclassifies 90% as optimal. Accumulator frequently confuses 100 bar with 90 and 115 bar. The images are linked individually below, along with their corresponding counts (not reconstructed illustrations).

| Target | Matrix | Counts |
|---|---|---|
| Cooler | [PNG](outputs/part3/figures/rf_cooler_run_seed101_confusion.png) | [CSV](outputs/part3/tables/rf_cooler_run_seed101_confusion_counts.csv) |
| Valve | [PNG](outputs/part3/figures/rf_valve_run_seed101_confusion.png) | [CSV](outputs/part3/tables/rf_valve_run_seed101_confusion_counts.csv) |
| Pump | [PNG](outputs/part3/figures/rf_pump_run_seed101_confusion.png) | [CSV](outputs/part3/tables/rf_pump_run_seed101_confusion_counts.csv) |
| Accumulator | [PNG](outputs/part3/figures/rf_accumulator_run_seed101_confusion.png) | [CSV](outputs/part3/tables/rf_accumulator_run_seed101_confusion_counts.csv) |

## Random Forest complexity and overfitting

The supplementary RF follow-up (Notebook 08) directly investigates the concern that the original unlimited tree depth may explain poor generalization. This is a retrospective diagnostic, not new outer-test tuning. All other original hyperparameters are fixed for depth-only configurations (3, 5, 10, 15, 20 and unlimited); the fully selected configuration is compared separately. Two targets, seven configurations, three seeds and three grouped folds produce **126 fits**. A further 36 learning-curve fits compare three configurations at four matched training sizes and seed 101. The development-overlap analysis reuses predictions from the 126 fits (36 comparisons, no additional training). Total: **162 new fits**, separate from the 384 main fits.

The executed Colab notebook used Python 3.13.16, NumPy 2.4.6, pandas 2.2.3 and scikit-learn 1.6.1. It verified eight original input Git blob hashes, nine grouped folds, zero shared runs, zero corresponding outer-test overlap and all expected classes. The original learning curve was reproduced to floating-point precision (maximum difference about 5.6e-15 percentage points).

### Depth-sweep results

Mean percentages over the three seeds and their three folds. Gap = training minus internal validation Macro F1, in percentage points. Values below come from the Notebook 08 Colab-generated CSV, not the earlier preliminary external execution.

| Depth/configuration | Valve train | Valve validation | Valve gap | Accumulator train | Accumulator validation | Accumulator gap |
|---|---:|---:|---:|---:|---:|---:|
| Unlimited (original) | 100.00 | 42.19 | 57.81 | 100.00 | 77.13 | 22.87 |
| 3 | 67.01 | 34.80 | 32.21 | 77.95 | 53.70 | 24.24 |
| 5 | 94.35 | 42.35 | 52.00 | 95.22 | 70.31 | 24.91 |
| 10 | 100.00 | 42.31 | 57.69 | 99.98 | 76.90 | 23.08 |
| 15 | 100.00 | 42.13 | 57.87 | 100.00 | 77.22 | 22.78 |
| 20 | 100.00 | 42.12 | 57.88 | 100.00 | 77.13 | 22.87 |
| Fully selected | 99.96 | 57.57 | 42.39 | 99.93 | 73.62 | 26.31 |

![Controlled depth sensitivity](outputs/rf_depth_followup/rf_depth_sensitivity.png)

The Valve depth-10-only improvement is about 0.13 pp, while depth 3 worsens validation performance despite narrowing the gap. Full selection improves Valve validation by 15.38 pp and reduces the gap by 15.42 pp. Accumulator validation decreases by 3.51 pp, and its gap increases by 3.44 pp. Restricting depth alone is insufficient; the full selected configuration mitigates the Valve generalization problem but does not eliminate it. The experiment does not isolate all other changed hyperparameters individually.

### Comparative learning curves (Valve, seed 101)

| Training cycles | Original validation F1 (%) | Depth 10 only (%) | Fully selected (%) |
|---|---:|---:|---:|
| 279 | 36.04 | 35.36 | 47.91 |
| 559 | 39.87 | 40.02 | 53.54 |
| 839 | 45.57 | 45.50 | 56.00 |
| 1119 | 46.78 | 46.76 | 57.87 |

At 1,119 cycles the training–validation gap is 53.22 pp for the original RF, 53.24 pp for depth 10 alone, and 42.07 pp for the fully selected RF (99.94% training F1). The learning curve uses matched shuffled subsets and grouped validation; its results are not identical to the all-three-seed depth sweep. Fold standard deviations are descriptive, not confidence intervals.

![Comparative learning curves](outputs/rf_depth_followup/rf_valve_comparative_learning_curve.png)

### Development-overlap sensitivity

Excluding the 222 development observations from internal validation scoring where present leaves all expected classes represented. Valve original/selected validation F1 becomes 42.38%/58.86%; Accumulator becomes 77.69%/75.17%. This is a sensitivity check, not independent replication: training remains unchanged and related development runs can still occur. The contrasting result persists.

The output directory contains the actual Colab-generated summaries, figures, configuration, fold assignments, 220,290 prediction records, 22 successful checks and a manifest of 21 payload files. The original main experiments and the v1 release archive are unchanged. The RF follow-up is a separate package.

## Comparative Optuna-only learning curves

Notebook 09 is the primary learning-behavior diagnostic for RQ2. It asks whether difficulties persist after parameter search, not whether tuning caused an improvement (the original-versus-selected outer experiments address that separate question). No new Optuna trials were run. Only the best non-reference completed trials were used; the original reference and duplicates of its searched parameters were excluded. All trial selection used the earlier development scores, not the new learning-curve results.

| Model | Trial | Development Macro F1 (%) | Diagnostic settings |
|---|---:|---:|---|
| RF | 26 | 68.00 | 600 trees, depth 10, min split 11, min leaf 1, feature fraction 0.5 |
| XGBoost | 26 | 60.04 | 400 trees, depth 2, learning rate 0.025, subsample 0.5, colsample 0.7, min child weight 3, gamma 0, L1 0, L2 5 |
| MiniRocket | 15 | 65.97 | 3360 requested kernels, Ridge alpha 0.007122389885889827, audited SVD solver |
| CNN | 14 | 53.08 | 64/64 filters, kernel 5, dropout 0.3, batch 16, 50 epochs, learning rate 0.0066479809827067575, weight decay 0.0001 |

**Configuration distinction:** XGBoost's overall best Optuna trial was the original reference (trial 0, 61.07% development Macro F1). The earlier main optimized comparison used library defaults. Notebook 09 instead uses trial 26, the best non-reference Optuna candidate. The main tables are unchanged; their XGBoost scores are not the results of this diagnostic configuration. The MiniRocket solver is the previously audited SVD choice, not a new Optuna search dimension.

### Matched experimental design

- Four models × four targets × three seeds (101, 202, 303) × three inner GroupKFold folds × four nested training fractions (25%, 50%, 75%, 100%) = **576 model fits**. Four smoke tests are included, not additional fits. The 100% fraction means all eligible inner-fold training cycles, not the complete 2,205-cycle dataset.
- The corresponding saved run-based outer training set is the source of each seed's folds. Every model and target receives identical row memberships at each seed/fold/size; validation remains fixed across training fractions. Subsets are nested cycle-level samples of the inner training rows, not whole-run subsamples. No shared derived runs across inner train/validation; no corresponding outer test rows used for fitting or scoring. Every subset includes every expected class for every target.
- The 222 earlier development rows are excluded from primary validation scoring wherever present. Full validation results are retained. Related runs may still overlap the previous development study, and the study is retrospective. This is not a new independent test set.
- RF and XGBoost use 136 statistical features; MiniRocket and CNN use the original 17 × 600 time-series representation. CNN normalization is fitted only on the actual training subset, with 50 fixed epochs and no validation-based checkpoint selection.
- All scores are computed from predictions. Primary evaluation loss = 1 − Macro F1; secondary loss = 1 − accuracy (zero-one classification error). These are comparable classification metrics, not the models' native optimization losses. Fold scores are averaged within seeds, then across seeds. SDs are descriptive, not independent confidence intervals.

### Results at the largest training fraction

Percentages; gap is training Macro F1 minus development-excluded internal validation Macro F1 (percentage points). The change is validation F1 at 100% minus 25%. These are internal diagnostic scores, not outer test scores.

| Component | Model | Training F1 (%) | Validation F1 (%) | Gap (pp) | Validation change 25–100% (pp) |
|---|---|---:|---:|---:|---:|
| Cooler | RF | 100.00 | 98.31 | 1.69 | -0.11 |
| Cooler | XGBoost | 99.99 | 94.37 | 5.62 | +1.33 |
| Cooler | MiniRocket | 100.00 | 97.54 | 2.46 | -0.17 |
| Cooler | CNN | 99.97 | 96.78 | 3.19 | -1.27 |
| Valve | RF | 99.97 | 59.38 | 40.59 | +7.51 |
| Valve | XGBoost | 98.40 | 57.33 | 41.07 | +6.71 |
| Valve | MiniRocket | 100.00 | 97.20 | 2.80 | +7.43 |
| Valve | CNN | 100.00 | 99.91 | 0.09 | +0.88 |
| Pump | RF | 99.92 | 98.15 | 1.77 | +1.35 |
| Pump | XGBoost | 99.54 | 98.16 | 1.38 | +0.37 |
| Pump | MiniRocket | 100.00 | 94.93 | 5.07 | +12.08 |
| Pump | CNN | 95.99 | 89.67 | 6.32 | +7.11 |
| Accumulator | RF | 99.93 | 74.92 | 25.01 | +8.53 |
| Accumulator | XGBoost | 98.64 | 70.60 | 28.04 | +8.75 |
| Accumulator | MiniRocket | 100.00 | 81.94 | 18.06 | +7.90 |
| Accumulator | CNN | 68.27 | 49.72 | 18.55 | +14.19 |

![Comparative learning curves](outputs/optuna_learning_curves/learning_curves/all_components_macro_f1_loss_2x2.png)

The cooler generally has small training–validation gaps and high validation scores even at 25%. The pump also performs well, with validation gains of 12.08 pp for MiniRocket and 7.11 pp for CNN from 25% to 100%. For valve classification, RF and XGBoost achieve nearly perfect training F1 but only 59.38% and 57.33% validation F1 at full size (gaps of 40.59 and 41.07 pp). MiniRocket and CNN attain 97.20% and 99.91% validation F1 respectively. For accumulator classification, every model has a substantial gap (18.06–28.04 pp), and CNN has particularly low training and validation F1 (68.27% and 49.72%). Validation F1 improves from 25% to 100% for all accumulator models, although the curves need not be monotonic. Similar patterns occur when scoring the complete validation folds. The results distinguish a training-to-new-run generalization deficit from difficulty fitting the training data itself. They are consistent with overfitting, distribution differences and/or representation or optimization limitations, but cannot establish a single causal explanation.

Evidence: [configuration selection](outputs/optuna_learning_curves/learning_curves/optuna_trial_selection.csv), [exact parameters](outputs/optuna_learning_curves/learning_curves/model_configurations.json), [fold scores](outputs/optuna_learning_curves/learning_curves/learning_curve_folds.csv), [summary](outputs/optuna_learning_curves/learning_curves/learning_curve_summary.csv), [endpoint comparison](outputs/optuna_learning_curves/learning_curves/largest_training_size_comparison.csv), [all predictions](outputs/optuna_learning_curves/predictions/), [audit](outputs/optuna_learning_curves/learning_curves/integrity_audit.csv), [manifest](outputs/optuna_learning_curves/learning_curves/manifest.csv). The individual component plots and model-facet views resolve coincident lines without shifting results. The original study release and Notebook 08 evidence remain unchanged.

## Evidence and output locations

| Evidence | Location |
|---|---|
| Processed metadata and statistical features | [data/processed/](data/processed/) |
| Final outer splits | [splits/part3/](splits/part3/) |
| Original configurations | [outputs/part3/config/](outputs/part3/config/) |
| Original diagnostics and confusion counts | [outputs/part3/tables/](outputs/part3/tables/) |
| Original diagnostic figures | [outputs/part3/figures/](outputs/part3/figures/) |
| Original primary per-seed results | [confirmatory_four_model_test_metrics.csv](outputs/part3/cnn_v1_confirmatory/tables/confirmatory_four_model_test_metrics.csv) |
| Original primary summaries | [confirmatory_four_model_summary.csv](outputs/part3/cnn_v1_confirmatory/tables/confirmatory_four_model_summary.csv) |
| RQ1–RQ4 refreshed evidence | [outputs/part4/confirmatory_cnn_v1/](outputs/part4/confirmatory_cnn_v1/) |
| Historical CNN V2 evidence | [outputs/part4/](outputs/part4/) (exclude from final baseline) |
| Hyperparameter and full original/selected predictions | [hydraulic_research_final_release_v1.zip](outputs/hydraulic_research_final_release_v1.zip) |
| Notebook 08 results | [outputs/rf_depth_followup/](outputs/rf_depth_followup/) (supplementary) |
| Notebook 09 results | [outputs/optuna_learning_curves/](outputs/optuna_learning_curves/) |
| Literature and references | [references/](references/) |

Important original diagnostic files: [nearest-neighbor summaries](outputs/part3/tables/rq2_neighbor_similarity_summary.csv), [temperature ablation](outputs/part3/tables/rq2_temperature_ablation_summary.csv), [proximity and accuracy](outputs/part3/tables/rq2_proximity_accuracy_summary.csv), [temporal exclusion](outputs/part3/tables/rq2_temporal_exclusion_summary.csv), [original learning curve](outputs/part3/tables/rf_valve_run_learning_curve.csv).

After extracting the v1 archive, the publication output root is `part5_optuna_sensitivity_v1/optimized_main_experiments/publication/`. Its `tables/` folder contains:

| File | Evidence |
|---|---|
| table_01_hyperparameter_selection.csv | Original, default and selected development scores |
| table_02_overall_model_comparison.csv | Overall held-out scores and development improvements |
| table_03_main_macro_f1_results.csv | Original and selected mean ± SD for all 16 model–target rows |
| table_04_generalization_gaps.csv | Evaluation-strategy gaps |
| table_05_temporal_exclusion.csv | Original and optimized RF removal diagnostics |
| table_06_chronological_distribution.csv | Train/test class shares |
| table_07_chronological_class_recall.csv | Chronological class-level errors |
| table_08_unseen_combinations.csv | Individual combination comparisons |

Six publication figures are available in PNG and PDF. The same root includes `final_reproducibility_audit.csv`, `main_prediction_inventory.csv` and `rq2_prediction_inventory.csv`. Full per-seed metrics and paired results are in `optimized_main_experiments/comparison/`; predictions and exclusion evidence are in their corresponding folders. These are the original archive's deliverables, not a count of figures actually included in the six-page manuscript.

Notebook 08's output folder contains:

- `protocol.json`, `configurations.csv`, `fold_audit.csv`, `fold_assignments.csv` — settings and data separation.
- `depth_folds.csv`, `depth_by_seed.csv`, `depth_summary.csv`, `depth_comparison.csv`, `depth_predictions.csv.gz` — controlled experiment records and row-level evidence.
- `curve_folds.csv`, `curve_summary.csv`, `original_curve_reproduction.csv` — matched curves and original-result check.
- `nondevelopment_folds.csv`, `nondevelopment_summary.csv`, `final_rf_comparison_percent.csv` — sensitivity and final comparisons.
- `rf_depth_sensitivity.png/.svg`, `rf_valve_comparative_learning_curve.png/.svg` — notebook-generated figures.
- `integrity_audit.csv`, `manifest.csv`, `README.md` — audit, file hashes and generated documentation.

## Quick verification without retraining

This is the recommended first step for a reviewer. It verifies and recalculates evidence from the released predictions, rather than rerunning hundreds of fits. It is not independent retraining.

### 1. Clone and set up a lightweight Python environment

macOS/Linux:

```bash
git clone https://github.com/SevanCode/hydraulic-condition-monitoring.git
cd hydraulic-condition-monitoring
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-verify.txt
```

Windows PowerShell:

```powershell
git clone https://github.com/SevanCode/hydraulic-condition-monitoring.git
cd hydraulic-condition-monitoring
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-verify.txt
```

If cloning is not permitted, obtain repository access or use GitHub's Code → Download ZIP when authorized. Use the extracted repository root. The minimal requirements are for verification only, not full training.

### 2. Verify the original v1 archive

macOS/Linux (activated environment):

```bash
python scripts/verify_release.py
```

Windows:

```powershell
.\.venv\Scripts\python.exe scripts/verify_release.py
```

Expected message:

```text
Archive integrity, 384 main predictions/metrics and 60 diagnostic file hashes verified.
```

The [verification script](scripts/verify_release.py) checks the distributed ZIP SHA-256, all 612 manifest payload entries (613 ZIP files including the manifest), recorded 71-check audit, all 384 main predictions against split IDs and true labels, recalculated metrics and 60 optimized diagnostic file hashes. It extracts temporarily and does not modify the archive. Do not run Python with `-O` because checks use assertions. The author successfully ran this verifier on a fresh macOS clone on December 3, 2026; other platforms and full retraining have not been independently tested.

Original v1 ZIP SHA-256: `3e3e2d708462f95a709e1013d57664b6f72bc9096ba1b910bace46090df458ce`.

To browse the archived outputs:

```bash
python -m zipfile -e outputs/hydraulic_research_final_release_v1.zip release
```

On Windows use the virtual-environment Python executable above in place of `python`. The archive does not contain the raw sensor files, large resampled tensor, Optuna SQLite databases or trained model binaries. It includes the trial CSVs, exact settings, predictions and publication artifacts.

### 3. Verify the separate Notebook 08 evidence

From the repository root, with the verification environment active, save the following as a temporary Python file (e.g. `check_rf_followup.py`) and execute it with Python. It verifies the exported manifest and recalculates training and validation Macro F1 and accuracy from the saved prediction records; it also checks summary aggregation and the recorded 22-check audit. It does not train any models.

```python
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

root = Path('outputs/rf_depth_followup')
manifest = pd.read_csv(root / 'manifest.csv')
assert len(manifest) == 21 and manifest.filename.is_unique
assert set(manifest.filename) == {p.name for p in root.iterdir()
                                  if p.is_file() and p.name != 'manifest.csv'}
for r in manifest.itertuples(index=False):
    p = root / r.filename
    assert p.is_file() and p.stat().st_size == r.size_bytes
    assert hashlib.sha256(p.read_bytes()).hexdigest() == r.sha256, p

keys = ['target', 'seed', 'fold', 'config']
folds = pd.read_csv(root / 'depth_folds.csv').set_index(keys)
pred = pd.read_csv(root / 'depth_predictions.csv.gz')
assert len(folds) == 126 and folds.index.is_unique
assert len(pred) == 220290
assert pred.groupby(keys).ngroups == 126
for key, group in pred.groupby(keys):
    r = folds.loc[key]
    labels = sorted(group.y_true.unique())
    for subset, f1_col, acc_col in [
        ('train', 'train_macro_f1', 'train_accuracy'),
        ('validation', 'validation_macro_f1', 'validation_accuracy')]:
        a = group[group.subset == subset]
        f1 = f1_score(a.y_true, a.y_pred, labels=labels,
                      average='macro', zero_division=0)
        assert np.isclose(f1, r[f1_col], atol=1e-10, rtol=0)
        assert np.isclose(accuracy_score(a.y_true, a.y_pred),
                          r[acc_col], atol=1e-10, rtol=0)
    assert np.isclose(r.gap, r.train_macro_f1-r.validation_macro_f1,
                      atol=1e-10, rtol=0)

means = (folds.reset_index().groupby(['target','config','seed'])
         [['train_macro_f1','validation_macro_f1','gap']].mean()
         .groupby(['target','config']).mean().sort_index())
summary = pd.read_csv(root/'depth_summary.csv').set_index(['target','config']).sort_index()
assert means.index.equals(summary.index)
assert np.allclose(means.to_numpy(), summary[['train_f1','validation_f1','gap']].to_numpy(), atol=1e-10, rtol=0)
audit = pd.read_csv(root/'integrity_audit.csv')
assert len(audit) == 22 and audit.passed.eq(True).all()
curve = pd.read_csv(root/'curve_folds.csv')
assert len(curve) == 36
assert not curve.duplicated(['config','training_samples','fold']).any()
ref = pd.read_csv(root/'original_curve_reproduction.csv')
assert ref.validation_difference_pp.abs().max() <= 1.0
print('RF follow-up manifest, 126 prediction-derived scores, summaries and recorded audit verified.')
```

The original Colab-generated RF ZIP has SHA-256 `8fd355f807de91610b27be6763885679ba339145bfe2975154fdfeb94bb2c44e` before extraction. The exact generated files should be retained; changing an output file (including its generated README) requires regenerating its manifest. The root project README is outside that manifest.

## Full notebook reproduction guide

The notebooks are historical research notebooks, not a single executable script. Use the same data, saved partitions, model settings and package versions. A fresh full training run can differ numerically across CPU/GPU hardware and package versions; do not promise bit-identical retraining. For exact published numbers use the archived prediction verification above.

### Step 1 — Prepare Google Drive and Colab

1. Download and extract the dataset from the UCI page. Create `MyDrive/hydraulic_dataset/` and put the original sensor `.txt` files and `profile.txt` directly inside it.
2. Create a fresh `MyDrive/hydraulic_project_outputs/` directory. Back up existing results. If the name differs, update the notebook root variables consistently across all stages.
3. In Colab select File → Open notebook → GitHub, enter the repository URL, then select the required `.ipynb`. Alternatively download/upload the file. Save a working copy in Drive. Mount Drive using the notebook setup.
4. Use CPU for RF and ordinary analysis; GPU for CNN and the CNN Optuna stages. A runtime restart clears memory, not the files on Drive. Restore imports, paths and definitions before resuming training.
5. Use archived `export_environment.json` and model-specific `*_search_protocol.json` as package-version references. Dependencies include NumPy, pandas, SciPy, scikit-learn, XGBoost, aeon, Numba, PyTorch, Optuna and Matplotlib. Preparation pins NumPy 2.3.5, Numba 0.63.1 and aeon 1.6.0 in its relevant setup cell. Notebook 08 separately pins scikit-learn 1.6.1. Do not assume the newest packages are compatible with all stages.

Expected Drive organization:

```text
MyDrive/
  hydraulic_dataset/
    profile.txt
    PS1.txt ... PS6.txt
    EPS1.txt FS1.txt FS2.txt
    TS1.txt ... TS4.txt
    VS1.txt CE.txt CP.txt SE.txt
  hydraulic_project_outputs/
    processed/
    part2_extension/splits/
    part3_main_experiments/
    part4_research_analysis/
    part5_optuna_sensitivity_v1/
    hydraulic_research_final_release_v1.zip
    part7_rf_depth_followup_colab/
    part8_optuna_learning_curves_v1/
```

### Step 2 — Notebook 01_and_02_preparation.ipynb

[Open notebook](https://colab.research.google.com/github/SevanCode/hydraulic-condition-monitoring/blob/main/notebooks/01_and_02_preparation.ipynb)

- Run dataset exploration and Part 2 Sections 2.1–2.5: load labels and sensor files, construct run/combination metadata, calculate features, resample all channels to 10 Hz and export artifacts.
- Confirm `processed/cycle_metadata.csv`, `summary_features_136.csv`, `raw_resampled_10hz.npy` and `raw_resampled_10hz_channels.csv`. Expected shapes: 2,205 rows, 2,205 × 136 model features and 2,205 × 17 × 600 tensor.
- To reproduce the historical exploratory studies, run the seed-42 pilot, earlier RF/regularization and MiniRocket/sampling-frequency analyses in the notebook's order. These are preliminary experiments, not the main frozen-model grid.
- Use Section 2.16 and its audit for the final partitions. For reproduction of the published comparison use the exact ten CSV files from `splits/part3/` or the v1 release's `part2_extension/splits/` in Drive's `part2_extension/splits/`. Validate row membership, grouped isolation, chronological boundary and recorded hashes. Do not regenerate different splits or replace them with seed-42 pilot splits.
- Compare regenerated inputs to the recorded hashes. Investigate mismatches instead of suppressing assertions. For published reference metrics, use the distributed processed CSVs and the saved partitions.

### Step 3 — Notebook 03_main_experiments.ipynb

[Open notebook](https://colab.research.google.com/github/SevanCode/hydraulic-condition-monitoring/blob/main/notebooks/03_main_experiments.ipynb)

- Sections 3.1–3.3: load verified inputs and the final splits, freeze the original protocol and check input/partition integrity.
- Section 3.4: run the 48 RF main fits; complete grouped-validation diagnostics, learning curve, confusion/error analyses, nearest neighbors, temperature ablation, proximity-correctness and controlled temporal exclusion.
- Section 3.5: run 48 XGBoost fits and diagnostics.
- Section 3.6: run 48 MiniRocket fits and diagnostics.
- Section 3.7.1: preserve the original CNN V1 implementation. The subsequent CNN V2 sections are exploratory; use them only for the historical reconstruction. Enable GPU for CNN.
- Verify saved prediction files and summaries. Original RF/XGB/MiniRocket predictions are written to `part3_main_experiments/predictions/`; RF diagnostic data and figures are in `diagnostics/`, `tables/` and `figures/` under the same root.

### Step 4 — Notebook 03_cnn_v2_kaggle_resume.ipynb (historical branch)

This is an optional GPU-resume path if the exploratory CNN V2 experiment in Notebook 03 was interrupted. It is not needed to train the final CNN V1.

1. Use the companion Colab export in Notebook 03 to produce `kaggle_cnn_v2_transfer.zip` containing the prepared inputs, split and configuration files and any saved CNN V2 checkpoint/results needed by the resume workflow.
2. Create a Kaggle notebook, import `03_cnn_v2_kaggle_resume.ipynb`, enable GPU via Settings → Accelerator, attach the transfer ZIP as a Kaggle Dataset with Add Input. Alternatively attach an already extracted matching input tree. The notebook copies inputs from read-only `/kaggle/input/` to `/kaggle/working/hydraulic_project_outputs/`.
3. Run the initialization, input/configuration and checkpoint-verification cells. Set `MAX_NEW_EXPERIMENTS` to 2 initially; completed verified runs are skipped.
4. Run new batches, then Save Version → Quick Save with outputs enabled. Check the output contains `cnn_v2_checkpoint_after_batch.zip`. Attach the latest checkpoint ZIP for later sessions and resume without overwriting verified predictions.
5. Transfer completed historical CNN V2 results back to the matching Drive paths; complete the Part 3 historical four-model summaries and audits. Do not label V2 as the original fixed CNN in the primary comparison.

### Step 5 — Notebook 04_research_analysis.ipynb (historical analysis)

[Open notebook](https://colab.research.google.com/github/SevanCode/hydraulic-condition-monitoring/blob/main/notebooks/04_research_analysis.ipynb)

This notebook requires the historical Part 3 four-model results with `CNN_V2`, including `four_model_test_metrics.csv`, `four_model_test_summary.csv`, `four_model_random_run_gaps.csv`, diagnostic tables and prediction files. These belong under the Part 3 Drive folders, with the recorded split files.

Run initialization and Sections 4.2–4.8 in order: random/run gaps, nearest-neighbor analysis, temperature ablation, exclusion, proximity-correctness, unseen combinations, chronological results, robustness, prediction-level audit, evidence summary and deliverable manifest. It expects 192 historical prediction files and 64 model–target–strategy summary groups. Outputs go to `part4_research_analysis/`. No models are trained here. Skip this historical branch for the primary-only workflow; do not mix V2 metrics with V1 predictions.

### Step 6 — Notebook 05_cnn_v1_original_frozen_baseline.ipynb

[Open notebook](https://colab.research.google.com/github/SevanCode/hydraulic-condition-monitoring/blob/main/notebooks/05_cnn_v1_original_frozen_baseline.ipynb)

Use GPU. Load the original prepared data, tensor, ten splits, protocol and original implementation. Execute the fixed 48 CNN V1 fits (20 epochs, final epoch, training-only normalization), save predictions, histories, model/scaler files and verify completion. Generate the primary four-model summaries with the original RF/XGB/MiniRocket results and CNN V1.

The combined-summary cell expects historical `part3_main_experiments/tables/four_model_test_metrics.csv`. For full reconstruction generate it via Steps 3–4. If skipping V2, use the saved [historical metrics CSV](outputs/part3/tables/four_model_test_metrics.csv) in that Drive location only if its fixed RF/XGB/MiniRocket metrics agree with the predictions used; otherwise recompute those entries from the new predictions in a separate workflow. Do not combine incompatible outputs. Original V1 results are written to `part3_main_experiments/cnn_v1_confirmatory/`.

### Step 7 — Notebook 06_part4_refresh_with_cnn_v1.ipynb

[Open notebook](https://colab.research.google.com/github/SevanCode/hydraulic-condition-monitoring/blob/main/notebooks/06_part4_refresh_with_cnn_v1.ipynb)

Load the primary `confirmatory_four_model_test_metrics.csv`, `confirmatory_four_model_summary.csv` and `confirmatory_random_run_accuracy_gaps.csv` from `part3_main_experiments/cnn_v1_confirmatory/tables/`. Verify CNN V1 is present and CNN V2 is absent. Re-run Sections 4.2–4.8, including all diagnostic syntheses, RQ1–RQ4 analysis and the 192-prediction audit. Outputs go to `part4_research_analysis/confirmatory_cnn_v1/`. These are the authoritative original model results and analyses, not the earlier Notebook 04 figures.

### Step 8 — Notebook 07_optuna_hyperparameter_sensitivity_stage1-2.ipynb

[Open notebook](https://colab.research.google.com/github/SevanCode/hydraulic-condition-monitoring/blob/main/notebooks/07_optuna_hyperparameter_sensitivity_stage1-2.ipynb)

For a fresh extension, retain the original verified inputs, splits, configurations, baseline predictions and diagnostics but use a fresh `part5_optuna_sensitivity_v1` output directory. Do not populate it with old optimized prediction files or assume the distributed ZIP restores live Optuna SQLite databases.

1. Sections 7.1–7.3: source hashes, common development membership, combination-disjoint folds, complete class coverage, zero outer-test overlap.
2. Run four Optuna searches (30 completed trials per family), reference/default comparisons and MiniRocket SVD audit. Preserve search spaces, TPE seed and trial budget. Use GPU for CNN.
3. Freeze one selected configuration per family. Execute the four optimized trainers, smoke tests and 48-fit grids; verify all manifests.
4. Sections 7.13–7.15: audit 384 original/optimized main predictions and compute paired scores, summaries and generalization gaps.
5. Section 7.16: optimized RF controlled temporal exclusion (60 fits), including matched random controls and development-overlap sensitivity.
6. Sections 7.17–7.19: class-level error, confusion counts, chronological distribution shift and unseen-combination analyses.
7. Sections 7.20–7.22: run the final audit, publication tables/figures, file inventories and ZIP export. Include the RF comparison-table recovery cell before the publication export if following the historical notebook.

Expected: 222 development rows; 120 completed trials; 192 selected main fits; 384 audited main predictions; 60 optimized exclusion fits; 71 checks passed; 8 publication tables; 6 figures in PNG/PDF; 613 files in the v1 archive. The notebook writes the archive to `MyDrive/hydraulic_project_outputs/hydraulic_research_final_release_v1.zip`. A fresh export can differ from the distributed ZIP (timestamps, environment and potentially scores); retain the reference archive unchanged.

When resuming, keep verified predictions and live SQLite studies from the same protocol. Do not reset studies or increase the search budget. The archive contains CSV trial records, not the live databases.

### Step 9 — Notebook 08_random_forest_overfitting_analysis.ipynb

[Open notebook](https://colab.research.google.com/github/SevanCode/hydraulic-condition-monitoring/blob/main/notebooks/08_random_forest_overfitting_analysis.ipynb)

Run the procedure in the Notebook 08 independent reproduction section. It requires only the original tabular inputs, saved run-based splits, original RF configuration, original learning-curve reference and original v1 ZIP containing the selected RF and development rows. It does not require CNN training, raw time-series data or Optuna reruns.

### Step 10 — Notebook 09_learning_curves_optuna.ipynb

[Open notebook in Colab](https://colab.research.google.com/github/SevanCode/hydraulic-condition-monitoring/blob/main/notebooks/09_learning_curves_optuna.ipynb)

Run the procedure in the Notebook 09 independent reproduction section below. It uses the verified 10 Hz tensor generated in Notebook 01/02 and the immutable v1 archive generated in Notebook 07 (use the distributed original archive for exact configuration recovery). Notebook 08 is not a computational dependency of Notebook 09. Use a GPU runtime and execute the complete grid, not merely the plotting cells.

## Reproduce Notebook 08 independently

This path reproduces the RF follow-up using the distributed reference inputs even if the earlier notebooks have not been rerun on the reader's Drive. It is also the recommended way to reproduce the exact study settings rather than using newly selected hyperparameters.

### 1. Stage the eight original inputs

Clone/download the repository to Colab (authorized access if needed), or upload the repository files. The Notebook 08 input-verification cell expects the following Drive-relative paths. Copy the exact files, not just similarly named output files.

| Repository path | Relative to `MyDrive/hydraulic_project_outputs/` |
|---|---|
| data/processed/cycle_metadata.csv | processed/cycle_metadata.csv |
| data/processed/summary_features_136.csv | processed/summary_features_136.csv |
| splits/part3/run_seed101.csv | part2_extension/splits/run_seed101.csv |
| splits/part3/run_seed202.csv | part2_extension/splits/run_seed202.csv |
| splits/part3/run_seed303.csv | part2_extension/splits/run_seed303.csv |
| outputs/part3/config/frozen_protocol_v1.json | part3_main_experiments/config/frozen_protocol_v1.json |
| outputs/part3/tables/rf_valve_run_learning_curve.csv | part3_main_experiments/tables/rf_valve_run_learning_curve.csv |
| outputs/hydraulic_research_final_release_v1.zip | hydraulic_research_final_release_v1.zip |

For a new Colab workspace, the following setup can be run in a separate temporary notebook before opening Notebook 08. Use a downloaded repository ZIP or an authorized clone if the normal GitHub clone is unavailable. Never embed an access token in a public notebook.

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
!git clone https://github.com/SevanCode/hydraulic-condition-monitoring.git /content/hydraulic-condition-monitoring
```

```python
from pathlib import Path
import shutil
repo = Path('/content/hydraulic-condition-monitoring')
root = Path('/content/drive/MyDrive/hydraulic_project_outputs')
files = {
    'data/processed/cycle_metadata.csv': 'processed/cycle_metadata.csv',
    'data/processed/summary_features_136.csv': 'processed/summary_features_136.csv',
    **{f'splits/part3/run_seed{s}.csv': f'part2_extension/splits/run_seed{s}.csv'
       for s in (101, 202, 303)},
    'outputs/part3/config/frozen_protocol_v1.json': 'part3_main_experiments/config/frozen_protocol_v1.json',
    'outputs/part3/tables/rf_valve_run_learning_curve.csv': 'part3_main_experiments/tables/rf_valve_run_learning_curve.csv',
    'outputs/hydraulic_research_final_release_v1.zip': 'hydraulic_research_final_release_v1.zip',
}
for src, dst in files.items():
    source, dest = repo/src, root/dst
    assert source.is_file(), source
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        assert source.read_bytes() == dest.read_bytes(), f'Existing input differs: {dest}'
    else:
        shutil.copy2(source, dest)
    print('Staged:', dst)
```

The notebook independently checks Git blob SHA-1 hashes recorded from source commit `32d1e576de6e8a4bc095f78f07a9ff825f025931`. Use the matching files from the current repository or an authorized copy of the frozen inputs. If a file hash differs, stop and investigate rather than bypassing the check. The source commit is a provenance identifier, not a requirement to download each file through a raw URL. The original released ZIP is needed intact, not a newly repacked archive.

### 2. Execute the RF notebook in sequence

Use a CPU runtime. For a close environment match, use the recorded scikit-learn 1.6.1, Python 3.13.16, NumPy 2.4.6 and pandas 2.2.3 where available. Restart the runtime after dependency installation if needed. The notebook checks the scikit-learn version explicitly.

- Initialization: mount Drive, create `part7_rf_depth_followup_colab/{inputs,checkpoints,rf_depth_followup}`, verify eight original files and recover exact original/selected RF parameters and the 222 development row IDs.
- Section 8.2: load seed-101, 202 and 303 run splits. Construct three GroupKFold folds per seed using run IDs. Expect outer train/test sizes 1679/526, 1706/499 and 1860/345. Audit zero shared runs, zero corresponding outer-test rows and complete class coverage for both targets.
- Section 8.3: freeze all seven configurations and run the 126 fits. Only `max_depth` changes in the five depth-only variants; the fully selected configuration is separate. Save row-level training and validation predictions to checkpoints and export `depth_predictions.csv.gz`.
- Section 8.4: aggregate folds within seeds and then across seeds; generate depth comparisons and the depth figure.
- Section 8.5: reproduce the original seed-101 Valve learning curve using the same four training sizes (279, 559, 839, 1119), grouped folds and shuffled subsets. Run 36 fits. Compare the original reference curve and generate the comparative figure.
- Section 8.6: reuse original/selected validation predictions, exclude development row IDs from scoring and verify class coverage. This produces 36 comparisons without additional fits.
- Sections 8.7–8.8: final comparison and all 22 integrity checks. Generate the README, SHA-256 manifest and ZIP. Export the executed notebook with its outputs preserved and the complete results package.

The notebook saves checkpoints and checks its frozen protocol before reuse. For a genuinely fresh rerun use a new empty workspace (change `WORK` consistently); do not start with previously generated checkpoints. On interruption, remount Drive and restore imports, paths, folds, configurations and function definitions before rerunning the training cell. Do not delete completed valid checkpoints or change model parameters to force a match. The original reproduced curve should match at the recorded precision; the notebook flags a difference greater than 1 pp for investigation. This threshold is a diagnostic tolerance, not a statistical test.

Generated output: `MyDrive/hydraulic_project_outputs/part7_rf_depth_followup_colab/RF_Overfitting_Colab_Results.zip`, containing `rf_depth_followup/`. Extract and compare the CSVs and figures with the repository's Notebook 08 outputs. The package is separate from the original v1 archive.

## Reproduce Notebook 09 independently

**To regenerate the learning-curve results, run all 15 numbered code cells in Notebook 09; do not just download the figures or copy the previous prediction checkpoints.** Use the published reference inputs and a new empty output workspace. The four smoke tests are included in the 576 scheduled fits.

### 1. Stage the required original inputs

The notebook needs exactly these two files at the following Drive locations:

| Input | Location relative to `MyDrive/hydraulic_project_outputs/` |
|---|---|
| Original v1 archive (distributed at `outputs/hydraulic_research_final_release_v1.zip`) | `hydraulic_research_final_release_v1.zip` |
| Original 10 Hz time-series tensor generated in Notebook 01/02 | `processed/raw_resampled_10hz.npy` |

The large raw tensor is not included in Git. Download the original UCI data and execute Notebook 01/02's preprocessing and 10 Hz resampling cells with the recorded package versions. The resulting tensor must match the SHA-256 recorded in the development protocol. Use the original reference archive unchanged: a fresh Notebook 07 export is not guaranteed byte-identical even if its results agree. The notebook reads the metadata, features, saved run splits and Optuna trials directly from the archive. It does not need the output of Notebook 08.

If the repository is cloned in Colab, run the following in a separate setup notebook before starting Notebook 09 (mount Drive first):

```python
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import shutil, hashlib
repo = Path('/content/hydraulic-condition-monitoring')
root = Path('/content/drive/MyDrive/hydraulic_project_outputs')
root.mkdir(parents=True, exist_ok=True)
source = repo/'outputs/hydraulic_research_final_release_v1.zip'
dest = root/'hydraulic_research_final_release_v1.zip'
assert source.is_file(), source
if not dest.exists():
    shutil.copy2(source, dest)
assert hashlib.sha256(dest.read_bytes()).hexdigest() == '3e3e2d708462f95a709e1013d57664b6f72bc9096ba1b910bace46090df458ce'
assert (root/'processed/raw_resampled_10hz.npy').is_file(), 'Run Notebook 01/02 preprocessing first.'
```

The required tensor SHA-256 is `6c8bae5e30f3119f35c0e07d0b6a2d6d84598a278b1c4d51f01dc8357bfb83cf`. Do not disable input assertions or silently use different data. If exact regeneration fails, investigate package versions, resampling and channel order; do not claim exact replication of the published input.

### 2. Configure the environment

Select Runtime → Change runtime type → GPU in Colab. Run code cell 1 to install NumPy 2.3.5, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, XGBoost 3.4.1, aeon 1.6.0 and Numba 0.63.1. Restart the session after installation; do not repeatedly rerun installation after restarting if versions already match. The recorded execution used Python 3.13.16, PyTorch 2.14.1+cu130 and Matplotlib 3.10.0. The notebook's environment check requires CUDA for CNN. Different GPU/driver/PyTorch versions can cause numerical differences. Record the actual versions, and use a new versioned workspace if the frozen protocol changes. Installation may warn about unrelated Colab packages; verify the required imports and versions instead of ignoring dependency errors.

### 3. Execute the numbered code cells

| Cell | What to run and verify |
|---:|---|
| 1–2 | Install packages, restart if necessary, mount Drive and verify imports and GPU. Set the root path consistently. |
| 3 | Verify original v1 archive and raw tensor hashes, align all 2,205 cycles and 136 features, recover the 222 development rows. |
| 4 | Recover the four actual non-reference Optuna configurations (RF 26, XGBoost 26, MiniRocket 15, CNN 14). No new tuning. |
| 5 | Construct the 36 matched training subsets, with full and development-excluded validation memberships. Confirm complete class coverage, no shared runs and no corresponding outer test rows. |
| 6 | Freeze the protocol and membership hash before model fitting. |
| 7–8 | Define model training, prediction and verified checkpoint functions. |
| 9 | Train the four scheduled smoke-test fits; these count toward 576. |
| 10 | Set `MAX_NEW_FITS = None` to run all remaining fits, or use a finite number for batches. Confirm 576/576. |
| 11 | Recompute 1,728 fold scores (train, full validation and nondevelopment validation), aggregate 192 summary rows and save prediction inventory. |
| 12 | Compute all 64 size/model/target gap rows and 16 largest-size comparisons. |
| 13 | Generate the four component curves, 2×2 publication figure, model-specific facets and classification-error plots. |
| 14 | Pass all 12 checks, create manifest and export the results ZIP. |
| 15 | Download the ZIP; separately download the executed `.ipynb` with outputs. |

The notebook saves every prediction checkpoint to `part8_optuna_learning_curves_v1/checkpoints/`. On interruption, restore cells 2–8 and continue with cell 10 under the same protocol. For a fresh replication, use a new empty `WORK` folder; do not seed it with the published predictions. A changed protocol must not reuse the old checkpoints. Keep the fixed 50 CNN epochs and all four fractions unchanged. Results are written to `part8_optuna_learning_curves_v1/learning_curves/`; the export `Optuna_Learning_Curves_Results.zip` includes `learning_curves/` and `predictions/`. Compare your newly generated CSVs against the distributed results, and document any differences rather than overwriting them to force agreement.

### 4. Verify published Notebook 09 evidence without retraining

This is an integrity and metric-recalculation check, **not a substitute for running the notebook**. From the cloned repository, after installing `requirements-verify.txt`, run the following in Python (or a Jupyter cell with the working directory set to the repository root):

```python
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, accuracy_score

root = Path('outputs/optuna_learning_curves')
results = root/'learning_curves'
manifest = pd.read_csv(results/'manifest.csv')
assert len(manifest) == 617
for row in manifest.itertuples():
    p = root/row.file
    assert p.stat().st_size == row.size_bytes, row.file
    assert hashlib.sha256(p.read_bytes()).hexdigest() == row.sha256, row.file
inventory = pd.read_csv(results/'prediction_inventory.csv')
assert len(inventory) == 576
keys = ['model','target','seed','fold','training_percent','subset']
scores = pd.read_csv(results/'learning_curve_folds.csv').set_index(keys)
assert len(scores) == 1728 and scores.index.is_unique
meta = pd.read_csv('data/processed/cycle_metadata.csv')
count = 0
for row in inventory.itertuples():
    p = root/'predictions'/row.filename
    assert hashlib.sha256(p.read_bytes()).hexdigest() == row.sha256
    d = pd.read_csv(p)
    assert len(d) == row.rows
    labels = sorted(meta[row.target].unique())
    tr = d[d.subset == 'train']
    va = d[d.subset == 'validation']
    assert set(tr.run_id).isdisjoint(va.run_id)
    for sub, part in [('train', tr), ('validation_full', va),
                      ('validation_nondev', va[~va.in_optuna_development])]:
        assert set(part.y_true) == set(labels)
        assert np.array_equal(part.y_true.to_numpy(),
                              meta.iloc[part.row_index][row.target].to_numpy())
        f1 = f1_score(part.y_true, part.y_pred, labels=labels,
                      average='macro', zero_division=0)
        acc = accuracy_score(part.y_true, part.y_pred)
        ref = scores.loc[(row.model,row.target,row.seed,row.fold,
                          row.training_percent,sub)]
        assert np.allclose([f1,acc,1-f1,1-acc],
            [ref.macro_f1,ref.accuracy,ref.macro_f1_loss,ref.zero_one_loss],
            rtol=0,atol=1e-12)
        count += 1
assert count == 1728
assert pd.read_csv(results/'integrity_audit.csv').passed.all()
print('Verified 617 payload hashes and 1,728 prediction-derived scores.')
```

The actual exported reference ZIP has SHA-256 `d8897e3243b4d13d773ee1b9c49e65884e21ef7ee322bc72b4117bcdf07c67d7`. Its manifest covers 617 payload files (576 predictions and 41 other files); the manifest itself is the 618th ZIP entry. Fresh archives may have different binary hashes. Compare their metrics and recorded protocols, not only their ZIP hash.

## Expected completion checks

| Checkpoint | Recorded evidence |
|---|---:|
| Cycles / statistical features | 2,205 / 136 |
| Distinct outer partitions | 10 |
| Development rows / runs / combinations | 222 / 27 / 25 |
| Optuna trials | 120 |
| Original / selected main fits | 192 / 192 |
| Original + selected main prediction files audited | 384 |
| Optimized temporal-exclusion fits | 60 |
| Paired summary conditions / gap rows | 64 / 96 |
| Class / combination / confusion rows (Notebook 07) | 1,344 / 2,784 / 4,800 |
| Notebook 07 final audit / archive files | 71 / 613 |
| Notebook 08 verified inputs / grouped folds | 8 / 9 |
| Notebook 08 depth fits / aggregated conditions | 126 / 14 |
| Notebook 08 saved prediction rows | 220,290 |
| Notebook 08 curve fits / curve summary rows | 36 / 12 |
| Notebook 08 development-excluded comparisons | 36 |
| Notebook 08 integrity checks | 22/22 |
| Notebook 08 manifest payload files | 21 |
| Notebook 08 original-curve reproduction | 0.00 pp at reported precision |
| Notebook 09 fitted tasks / audited training subsets | 576 / 36 |
| Notebook 09 prediction rows / fold scores | 755,168 / 1,728 |
| Notebook 09 aggregate rows / endpoint comparisons | 192 / 16 |
| Notebook 09 integrity checks / manifest payloads | 12/12 / 617 |

## Limitations and citation

The dataset comes from one controlled hydraulic test system. Run IDs are derived from constant label tuples, not independently recorded machine sessions. The three seeds do not represent independent replications and the single chronological boundary does not assess alternative future periods. Incomplete chronological Cooler class coverage prevents full-class metrics. Model differences also reflect input representation differences. The small common development set and retrospective experimental history limit independent inference. The RF diagnostics are specific to RF; the comparative curves cover all models but only run-separated internal validation. Notebook 09 uses a distinct XGBoost candidate and does not compare original with optimized training behavior; the depth sweep does not identify every individual hyperparameter effect. Development-overlap checks exclude rows from scoring, not all related runs or prior knowledge. Neighbor proximity, temperature effects and class distribution shifts do not establish a causal physical mechanism. A smaller training–validation gap alone is not evidence of improved generalization.

The notebook outputs and released prediction files support the reported results and allow independent verification of scores. They are not evidence of independent external deployment validation, and the verification scripts do not establish that every training procedure has been independently rerun on all platforms. Match source inputs and software versions for replication; record any discrepancies and retain newly generated artifacts separately.

Overall, high random-split scores do not necessarily transfer to unfamiliar conditions. Cooler and Pump generally perform well, Valve and Accumulator are more challenging, and MiniRocket has the highest descriptive average Macro F1 both before and after selection. Hyperparameter selection can mitigate particular problems but does not resolve them consistently. Restricting RF depth alone did not substantially improve validation, while the full selected configuration improved Valve and worsened Accumulator. The four-model learning curves show persistent valve gaps for tree ensembles and low CNN training and validation scores for accumulator classification. Reliable assessment therefore requires evaluation strategies appropriate to the intended application, class-level error analysis and clear reporting of limitations.

Dataset citation: N. Helwig, E. Pignanelli and A. Schütze, *Condition Monitoring of Hydraulic Systems*, UCI Machine Learning Repository, DOI: [10.24432/C5CW21](https://doi.org/10.24432/C5CW21). See [references/README.md](references/README.md) and [literature_review.xlsx](references/literature_review.xlsx) for the project's literature and model references. When citing this work, identify the repository commit, original v1 archive and separate Notebook 08/09 follow-ups used. Respect the dataset's terms and the university's research-integrity and assistance-disclosure requirements.
