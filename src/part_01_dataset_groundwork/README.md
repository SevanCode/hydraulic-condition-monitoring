# Part 1 — Dataset Groundwork and Exploratory Analysis

**Project:** Hydraulic Condition Monitoring  
**Dataset:** [UCI Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)  
**Implementation:** [Google Colab notebook — `01_and_02_preparation.ipynb`](../../notebooks/01_and_02_preparation.ipynb) (cells from `# PART 1` through the combined fault-label plot)

## 1. Purpose

This project investigates **how train/test splitting affects the reported accuracy of machine-learning models for hydraulic fault diagnosis**.

Each observation is a 60-second operating cycle. In a conventional random split, consecutive cycles from the same operating conditions can appear in both training and testing. Because these cycles may be similar, random splitting might give an overly optimistic estimate of how well a model generalizes.

Before training models, Part 1 examines the dataset, preserves recording order, identifies consecutive runs and complete fault combinations, and documents how component conditions change across the recording. These results provide the basis for the four splitting strategies developed in Part 2.

**Scope:** Part 1 is dataset groundwork, not model training or a test of data leakage.

## 2. Dataset overview

| Property | Finding |
|---|---|
| Recording cycles | **2,205** |
| Duration of each cycle | **60 seconds** |
| Sensor channels | **17** |
| Condition columns in `profile.txt` | Cooler, valve, pump, accumulator, stability |
| Main prediction targets in this project | **4**: cooler, valve, pump, accumulator |
| Unique four-component condition combinations | **144** |
| Consecutive runs of unchanged four-component conditions | **194** |

The original `profile.txt` has shape **(2205, 5)**. Its rows align with the 2,205 rows in each sensor file. The stability label is retained in the metadata but is not one of the four main component targets in the first experiments.

### Sensor sampling rates

| Channels | Sampling rate | Values per 60-second cycle |
|---|---:|---:|
| PS1–PS6 and EPS1 | 100 Hz | 6,000 |
| FS1–FS2 | 10 Hz | 600 |
| TS1–TS4, VS1, CE, CP, SE | 1 Hz | 60 |

All 17 sensor files contain 2,205 rows. The different numbers of measurements per row explain why Part 2 prepares two forms of input: statistical features for Random Forest/XGBoost and a common-rate time-series array for MiniRocket/CNN.

### Distribution of condition labels

| Target | Class counts |
|---|---|
| Cooler | 3: 732; 20: 732; 100: 741 |
| Valve | 73: 360; 80: 360; 90: 360; 100: 1,125 |
| Pump | 0: 1,221; 1: 492; 2: 492 |
| Accumulator | 90: 808; 100: 399; 115: 399; 130: 599 |
| Stability (retained as metadata) | 0: 1,449; 1: 756 |

The class distributions are unequal, particularly for valve, pump, and accumulator. Therefore, later model comparisons include **macro F1** and **balanced accuracy** alongside ordinary accuracy.

## 3. What the Part 1 code does

### A. Load the dataset and preserve recording order

The notebook mounts Google Drive, copies the raw dataset into temporary Colab storage for processing, and loads `profile.txt` with pandas.

It creates a `cycle` column numbered from **1 to 2,205**. This preserves acquisition order so we can plot conditions through time and later train on earlier cycles and test on later cycles. The cycle ID is **metadata, not a model input feature**.

### B. Identify complete fault combinations — `combination_id`

For each cycle, the four component labels form a tuple:

`(cooler, valve, pump, accumulator)`

Cycles with the same tuple receive the same `combination_id`, even if they were recorded far apart. The notebook finds **144 distinct combinations**.

**Why it matters:** Part 2 uses these IDs to create a *combination-based split*, where a complete combination is assigned to either training or testing, never both. This is designed to test prediction on previously unseen complete component-condition combinations.

### C. Identify consecutive runs — `run_id`

A run is a **consecutive series of cycles for which all four component labels remain unchanged**. The notebook compares each row with the previous row and starts a new run when any of the four labels changes. This produces **194 runs**.

A run is derived from the sequence of labels; it is **not an independently supplied physical test-session identifier**. The same combination may occur in multiple separate runs.

**Why it matters:** Part 2 uses `run_id` to keep entire consecutive runs on one side of the train/test split. This prevents cycles from the *same run* appearing in both partitions, although the same combination can still occur in different runs.

| Identifier | Meaning | Used for |
|---|---|---|
| `cycle` | Position in the original recording | Chronological split and tracing observations |
| `run_id` | Consecutive segment with unchanged conditions | Run-based split |
| `combination_id` | Exact set of four component conditions, regardless of recording position | Combination-based split |

### D. Verify sensor-file dimensions

A helper function reads each sensor text file line by line and counts nonempty rows and the number of values in its first nonempty row. The resulting table confirms that all 17 sensors have 2,205 cycles, recorded at three different sampling frequencies.

**Why it matters:** It verifies alignment with `profile.txt` and establishes the required preprocessing for each model family.

### E. Plot component labels versus cycle number

The notebook creates four individual step plots and one combined figure. Step plots are appropriate because the labels represent discrete conditions, not continuously changing measurements.

The plots show **structured blocks of repeated conditions**, not randomly ordered labels. For example, the cooler conditions occur in three large consecutive blocks:

- Cycles 1–732: cooler = 3
- Cycles 733–1,464: cooler = 20
- Cycles 1,465–2,205: cooler = 100

Valve, pump, and accumulator also show repeated consecutive condition segments, with different patterns and block lengths.

**Why it matters:** These observations motivate comparing random-cycle splits with run-based, combination-based, and chronological splits. The label plots do **not** establish that sensor signals are nearly identical or prove leakage by themselves; those are questions for later experiments and analysis.

## 4. Generated outputs

The notebook saves outputs in `MyDrive/hydraulic_project_outputs/`. The corresponding small files are tracked in this GitHub repository.

| File | Contents | Purpose |
|---|---|---|
| [`data/processed/cycle_metadata.csv`](../../data/processed/cycle_metadata.csv) | Cycle, five original labels, `run_id`, `combination_id` | Reference table for splitting and later prediction analysis |
| [`outputs/tables/dataset_shapes.csv`](../../outputs/tables/dataset_shapes.csv) | Dimensions of the 17 sensor files and `profile.txt` | Verify source-file structure |
| [`outputs/tables/dataset_summary.csv`](../../outputs/tables/dataset_summary.csv) | Cycles, sensors, targets, classes, combinations, runs | Quick overview of dataset characteristics |
| [`outputs/figures/cooler_vs_cycle.png`](../../outputs/figures/cooler_vs_cycle.png) | Cooler conditions by cycle | Reveal large recording blocks |
| [`outputs/figures/valve_vs_cycle.png`](../../outputs/figures/valve_vs_cycle.png) | Valve conditions by cycle | Examine shorter and repeated condition segments |
| [`outputs/figures/pump_vs_cycle.png`](../../outputs/figures/pump_vs_cycle.png) | Pump conditions by cycle | Examine recurring leakage-condition blocks |
| [`outputs/figures/accumulator_vs_cycle.png`](../../outputs/figures/accumulator_vs_cycle.png) | Accumulator conditions by cycle | Examine stepwise condition segments |
| [`outputs/figures/all_fault_labels_vs_cycle.png`](../../outputs/figures/all_fault_labels_vs_cycle.png) | All four component labels on a shared cycle axis | Compare how condition blocks overlap |

### Combined condition plot

![Component-condition labels across the 2,205 cycles](../../outputs/figures/all_fault_labels_vs_cycle.png)

## 5. Findings and research implications

**Finding 1 — The recordings have an ordered block structure.** Many consecutive cycles share component conditions. Randomly mixing cycles into train and test sets may put closely related observations on both sides.

**Finding 2 — Runs and combinations are different units.** We identified 194 consecutive runs but 144 distinct complete condition combinations. This matters because holding out runs is **not equivalent** to holding out combinations.

**Finding 3 — Different components have different label patterns and class frequencies.** The evaluation should therefore report per-target metrics and avoid relying only on overall accuracy.

**Finding 4 — Chronological evaluation needs careful interpretation.** The cooler labels form three long recording blocks, so a simple holdout of the final recording period does not represent all cooler classes.

**Research implication:** Part 1 provides the motivation and metadata for the controlled evaluation in Part 2. It does **not yet prove** that a random split causes overoptimistic performance or that any model memorizes neighboring cycles.

## 6. Connection to the next part

The next stage uses this groundwork to:

1. Create **136 summary-statistics features** (8 statistics × 17 sensors) for Random Forest and XGBoost.
2. Resample signals to a common rate for MiniRocket and a small CNN.
3. Save four fixed evaluation partitions: **random, run-based, combination-based, and chronological**.
4. Train a Random Forest on the **random** and **run-based** splits, keeping model settings fixed, and compare its test results.

The central research goal remains the same: **determine whether high fault-classification scores reflect robust generalization or depend strongly on how the dataset is split**.

## 7. Reproducing Part 1

1. Obtain the original dataset from the [UCI repository](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems).
2. Place the raw sensor files and `profile.txt` in the Google Drive folder expected by the notebook: `MyDrive/hydraulic_dataset/`.
3. Open [`notebooks/01_and_02_preparation.ipynb`](../../notebooks/01_and_02_preparation.ipynb) in Google Colab.
4. Run the setup and **Part 1** cells through the combined fault-label plot, stopping before the `Step 2 – Preparation and a First Test` heading.
5. Check the saved metadata CSV, tables, and figures under `MyDrive/hydraulic_project_outputs/`.

Raw sensor files are not committed to this GitHub repository. The figures and summary tables shown here are generated from those files.

---

**Part 1 conclusion:** The dataset contains 2,205 time-ordered cycles, 17 sensor channels, 144 complete component-condition combinations, and 194 consecutive runs. Its structured recording order motivates evaluation protocols that separate related observations rather than relying exclusively on random splitting.
