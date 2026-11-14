# Hydraulic Condition Monitoring Project

This repository contains the code, processed data, experimental split definitions, figures, tables, and literature review for a machine learning project using the **UCI Condition Monitoring of Hydraulic Systems** dataset.

The main goal of the project is to investigate how different train/test splitting strategies affect reported fault-diagnosis performance.

Many previous studies using this dataset report very high classification performance. However, the dataset was recorded sequentially, and neighboring cycles can belong to the same operating condition and may be highly similar. A conventional random split may therefore place very similar cycles in both the training and test sets.

This project compares several evaluation strategies to study whether this produces overly optimistic results.

---

## Dataset

The project uses the:

**Condition Monitoring of Hydraulic Systems** dataset  
UCI Machine Learning Repository

Helwig, N., Pignanelli, E., & Schütze, A.

DOI: `10.24432/C5CW21`

Official dataset page:

https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems

The original raw sensor files are **not stored in this repository**. They should be downloaded directly from the official UCI source.

The dataset contains:

- **2,205 operating cycles**
- **60 seconds per cycle**
- **17 sensor channels**
- Four main component-condition targets:
  - cooler condition
  - valve condition
  - pump leakage
  - accumulator condition
- One additional stability flag

The sensor channels are recorded at different sampling frequencies:

- PS1–PS6: 100 Hz
- EPS1: 100 Hz
- FS1–FS2: 10 Hz
- TS1–TS4: 1 Hz
- VS1: 1 Hz
- CE, CP, SE: 1 Hz

---

## Dataset Structure Identified

During the initial groundwork, the dataset was analyzed to identify its sequential structure.

The following were found:

- **2,205 cycles**
- **17 sensor channels**
- **144 unique fault combinations**
- **194 consecutive runs**

A **fault combination** is the combination of the four component states:

`(cooler, valve, pump, accumulator)`

A **run** is a consecutive sequence of cycles during which these four component conditions remain unchanged.

These identifiers are important because they are later used to create the run-based and fault-combination-based evaluation splits.

---

## Research Questions

The project investigates four main questions.

### RQ1 – Random split vs run-based split

Does a conventional random split overestimate fault-classification performance compared with a split that keeps complete consecutive runs together?

### RQ2 – Why does performance change?

Investigate whether models benefit from near-identical neighboring cycles or slowly changing signals that may encode acquisition time or experimental block identity.

### RQ3 – Unseen fault combinations

Can a model correctly identify component conditions when the complete four-component fault combination was never observed during training?

### RQ4 – Different recording periods

Can a model trained on earlier recording periods generalize to a later period?

---

# Repository Structure

```text
hydraulic-condition-monitoring/
│
├── data/
│   └── processed/
│       ├── cycle_metadata.csv
│       ├── raw_resampled_10hz_channels.csv
│       └── summary_features_136.csv
│
├── notebooks/
│   └── 02_preparation.ipynb
│
├── outputs/
│   ├── figures/
│   │   ├── accumulator_vs_cycle.png
│   │   ├── all_fault_labels_vs_cycle.png
│   │   ├── cooler_vs_cycle.png
│   │   ├── pump_vs_cycle.png
│   │   └── valve_vs_cycle.png
│   │
│   └── tables/
│       ├── dataset_shapes.csv
│       └── dataset_summary.csv
│
├── predictions/
│
├── references/
│   ├── README.md
│   └── literature_review.csv
│
├── splits/
│   ├── combination_split_seed42.csv
│   ├── random_split_seed42.csv
│   ├── run_split_seed42.csv
│   └── time_split_seed42.csv
│
├── src/
│
├── .gitignore
└── README.md
```

---

# Folder Descriptions

## `data/processed/`

Contains data derived from the original UCI files and prepared for machine learning.

### `cycle_metadata.csv`

Contains one row for each of the 2,205 cycles and includes:

- cycle number
- cooler label
- valve label
- pump label
- accumulator label
- stability flag
- run ID
- fault-combination ID

This file acts as the main reference table connecting each cycle to its labels and experimental structure.

### `summary_features_136.csv`

Contains the tabular input prepared for **Random Forest and XGBoost**.

For each of the 17 sensor channels, eight statistical descriptors are calculated:

- mean
- standard deviation
- minimum
- maximum
- RMS
- median
- 25th percentile
- 75th percentile

Therefore:

`17 sensors × 8 statistics = 136 features`

The stored table also contains the cycle identifier, so the CSV has 137 columns, but only 136 columns are machine-learning features.

The cycle number is used only as an identifier and is not used as a model input.

### `raw_resampled_10hz_channels.csv`

Documents the channel order used in the resampled time-series representation.

It records:

- channel index
- sensor name
- original sampling frequency
- resampled frequency

The full resampled array is stored separately as a NumPy `.npy` file and is not committed to GitHub because of its larger size.

---

## Time-Series Representation

For MiniRocket and CNN, the temporal structure of the sensor signals is preserved.

All 17 channels are resampled to a common frequency of **10 Hz**.

Since each operating cycle lasts 60 seconds:

`60 seconds × 10 measurements/second = 600 time points`

The resulting array has shape:

```text
(2205, 17, 600)
```

where:

- `2205` = operating cycles
- `17` = sensor channels
- `600` = time points for each sensor in one cycle

This representation is intended for:

- MiniRocket
- small CNN

The large `raw_resampled_10hz.npy` file is not stored in the Git repository and can be regenerated using the preparation notebook.

---

## `notebooks/`

Contains the Google Colab / Jupyter notebooks used for data preparation and experiments.

### `02_preparation.ipynb`

Currently contains:

- Google Drive/data setup
- dataset loading
- dataset shape checks
- class-distribution checks
- creation of cycle IDs
- creation of run IDs
- creation of fault-combination IDs
- block-structure plots
- summary-statistics feature extraction
- time-series resampling
- creation of the four evaluation splits
- split validation
- saving processed data and split definitions

The Random Forest first experiment will continue from this notebook after the preparation stage.

---

## `outputs/figures/`

Contains generated figures.

Current figures include:

### `cooler_vs_cycle.png`

Shows cooler condition against cycle number.

### `valve_vs_cycle.png`

Shows valve condition against cycle number.

### `pump_vs_cycle.png`

Shows pump leakage condition against cycle number.

### `accumulator_vs_cycle.png`

Shows accumulator condition against cycle number.

### `all_fault_labels_vs_cycle.png`

Shows all four fault labels aligned against the recording cycle number.

These plots demonstrate the strong block structure present in the dataset.

---

## `outputs/tables/`

Contains automatically generated summary tables.

### `dataset_shapes.csv`

Stores the number of cycles and measurements per cycle for each sensor file.

### `dataset_summary.csv`

Stores key dataset statistics, including:

- number of cycles
- number of sensor channels
- number of targets
- number of fault combinations
- number of runs
- number of classes for each target

---

## `splits/`

Contains the fixed train/test definitions used for model evaluation.

Saving these split files ensures that all models later use **exactly the same training and testing cycles**.

This allows fair comparison between:

- Random Forest
- XGBoost
- MiniRocket
- CNN

A fixed random seed of `42` is used for the current split definitions.

### `random_split_seed42.csv`

Uses an 80/20 random cycle-level split.

The split is stratified by fault-combination ID.

Cycles belonging to the same run may occur in both training and testing.

This represents the conventional evaluation method used as the baseline for RQ1.

### `run_split_seed42.csv`

Uses `run_id` as the grouping variable.

All cycles belonging to one consecutive run remain together in either training or testing.

There is no run overlap between training and testing.

This split is the main comparison against the random split for RQ1.

### `combination_split_seed42.csv`

Uses `combination_id` as the grouping variable.

A complete four-component fault combination appears either in training or testing, but never both.

This split is intended for RQ3.

### `time_split_seed42.csv`

Uses the original acquisition order.

Earlier cycles are used for training and later cycles for testing.

The boundary is placed near 80% of the dataset while avoiding the division of one run between training and testing.

This split is intended for RQ4.

---

## Split Summary

The current split definitions produce approximately:

| Split | Train cycles | Test cycles | Run overlap | Combination overlap |
|---|---:|---:|---:|---:|
| Random | 1764 | 441 | 157 | 144 |
| Run-based | 1860 | 345 | 0 | 10 |
| Combination-based | 1878 | 327 | 0 | 0 |
| Time-based | 1767 | 438 | 0 | 2 |

The high run overlap in the random split is one of the main motivations for the project.

---

## `references/`

Contains the literature review and reference information used for the project.

### `README.md`

Contains citations, links, and short relevance notes for papers using the same hydraulic dataset or directly related evaluation methods.

### `literature_review.csv`

Contains a structured comparison of the reviewed papers, including:

- publication
- year
- model
- prediction target
- main result
- train/test splitting method
- whether the evaluation is run/block aware
- relevance to the current research questions

The reviewed literature is used both for the related-work section and to determine how the current evaluation design differs from previous studies.

---

## `predictions/`

This folder will contain the prediction output from every model experiment.

For each experiment, predictions will later be saved with information such as:

- cycle
- target
- split method
- true label
- predicted label
- model
- random seed

All final performance metrics will be calculated from these saved prediction files.

This prevents manually copying results and improves reproducibility.

---

## `src/`

This folder is reserved for reusable Python source code.

As the experimental pipeline becomes stable, reusable code may be moved from the notebooks into modules for:

- feature extraction
- time-series resampling
- split creation
- split validation
- model training
- prediction saving
- metric calculation

At the current stage, most project logic is still implemented in the preparation notebook.

---

## `.gitignore`

Prevents large or unnecessary files from being committed to GitHub.

Examples include:

```text
data/raw/
*.npy
*.npz
__pycache__/
.ipynb_checkpoints/
.DS_Store
```

The original UCI sensor files and the large resampled NumPy array are therefore kept outside normal Git history.

---

# Current Project Status

## Step 1 – Groundwork

Completed:

- literature review of papers using the same dataset
- loaded and checked dataset structure
- identified 144 unique fault combinations
- identified 194 consecutive runs
- plotted all four fault targets against cycle number
- documented the block structure

## Step 2 – Preparation

Completed so far:

- generated 136 summary-statistics features for Random Forest and XGBoost
- generated a 10 Hz multivariate time-series representation for MiniRocket and CNN
- created random split
- created run-based split
- created fault-combination split
- created chronological/time-period split
- validated split overlap and class coverage
- saved all split definitions

Next:

- train Random Forest using the random split
- train the same Random Forest using the run-based split
- compare accuracy, macro F1, and balanced accuracy
- save every prediction
- report the first comparison to the project supervisor

---

# Planned Models

The final experimental study will include:

1. Random Forest
2. XGBoost
3. MiniRocket
4. Small CNN

The models will be evaluated across:

- four component targets
- four train/test splitting strategies
- multiple random seeds

The goal is to determine how reported hydraulic fault-classification performance changes when evaluation becomes more realistic and prevents different forms of information overlap.



## Project Documentation

- [Part 1 — Dataset Groundwork and Exploratory Analysis](src/part_01_dataset_groundwork/README.md)
- [Part 2 — Data Preparation and First Random Forest Evaluation](src/part_02_preparation_and_first_test/README.md)
