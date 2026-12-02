# Hydraulic Condition Monitoring — Evaluation Design and Generalization

**Research code, data preparation, fixed-baseline experiments, retrospective hyperparameter sensitivity analysis, diagnostic studies, and reproducibility artifacts.**

This project investigates whether high fault-classification scores on the UCI hydraulic-system dataset remain reliable when models are evaluated on unseen operating runs, unseen joint fault combinations, or a later recording period. The central contribution is a controlled comparison of evaluation protocols, not simply the construction of a classifier with the highest random-split accuracy.

**Status:** Experimental pipeline and internal artifact audit completed (December 2026); archived-result verification also passed on a fresh local macOS clone on December 3, 2026. The final release contains 613 files, including predictions, configurations, split definitions, eight publication tables and six publication figures in PNG and PDF formats. Independent retraining and external deployment validation have not been performed.

- [Final research archive](outputs/hydraulic_research_final_release_v1.zip)
- [Final sensitivity-analysis notebook](notebooks/07_optuna_hyperparameter_sensitivity_stage1-2.ipynb)
- [Primary fixed-baseline research analysis](src/part_04_research_analysis/README.md)
- [Literature review and references](references/README.md)

## Contents

1. [Research motivation and questions](#research-motivation-and-questions)
2. [Dataset and input representations](#dataset-and-input-representations)
3. [Experimental methodology](#experimental-methodology)
4. [Research workflow and notebook guide](#research-workflow-and-notebook-guide)
5. [Retrospective hyperparameter sensitivity](#retrospective-hyperparameter-sensitivity)
6. [Results and findings](#results-and-findings)
7. [Reproduce the published artifacts](#reproduce-the-published-artifacts)
8. [Retrain the experiments in Google Colab](#retrain-the-experiments-in-google-colab)
9. [Repository and release structure](#repository-and-release-structure)
10. [Limitations and interpretation](#limitations-and-interpretation)
11. [Citation and acknowledgments](#citation-and-acknowledgments)

## Research motivation and questions

Industrial condition monitoring aims to recognize component degradation from sensor signals. The hydraulic dataset is sequential: consecutive cycles may share the same component conditions and highly related signals. A conventional random cycle split can place observations from the same consecutive run into both training and testing. This may produce an optimistic estimate of performance for deployment settings where conditions or recording periods differ.

We therefore investigate four questions:

| Question | Objective |
| --- | --- |
| **RQ1 — Unseen runs** | How do conventional random-split scores compare with scores when complete consecutive runs are held out? |
| **RQ2 — Temporal dependence** | Are neighboring observations, slowly varying sensor channels or other run-associated patterns plausible contributors to evaluation optimism? |
| **RQ3 — Unseen fault combinations** | Can classifiers recognize known individual fault classes in four-component combinations not encountered during training? |
| **RQ4 — Later recording periods** | How well do models trained on earlier acquisition cycles generalize to a later period? |

The study also tests whether these conclusions are sensitive to the chosen model hyperparameters. Importantly, the differences between evaluation strategies describe performance on different test cohorts; they are not a causal measure of leakage.

## Dataset and input representations

### Data source

**UCI Condition Monitoring of Hydraulic Systems** — Helwig, Pignanelli and Schütze. [Official dataset page](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) · [DOI: 10.24432/C5CW21](https://doi.org/10.24432/C5CW21).

| Property | Value |
| --- | --- |
| Operating cycles | 2,205 |
| Duration per cycle | 60 seconds |
| Sensor channels | 17 |
| Unique joint fault combinations | 144 |
| Derived consecutive runs | 194 |
| Classification targets | 4 |
| Additional metadata | Stability flag, cycle ID, run ID, combination ID |

The four target labels are taken directly from the source profile file:

| Component | Class values | Meaning |
| --- | --- | --- |
| Cooler | 3, 20, 100 | Cooling efficiency (%) |
| Valve | 73, 80, 90, 100 | Valve switching condition (%) |
| Pump | 0, 1, 2 | Internal leakage severity codes |
| Accumulator | 90, 100, 115, 130 | Accumulator pressure condition (bar) |

A **fault combination** is the complete tuple (cooler, valve, pump, accumulator). A **run** is a consecutive sequence of cycles for which that tuple remains unchanged. Runs are derived from labels; they are not independently identified physical sessions.

The dataset's acquisition structure is illustrated by the original exploratory plot:

![Fault labels along acquisition order](outputs/figures/all_fault_labels_vs_cycle.png)

### Sensor channels

| Frequency | Channels |
| --- | --- |
| 100 Hz | PS1–PS6 (pressure), EPS1 (motor power) |
| 10 Hz | FS1–FS2 (flow) |
| 1 Hz | TS1–TS4 (temperature), VS1 (vibration), CE, CP, SE (derived system quantities) |

### Preparation and representations

**Tabular input — Random Forest and XGBoost.** For each cycle and sensor, eight descriptors are calculated: mean, standard deviation, minimum, maximum, RMS, median, 25th percentile and 75th percentile. This yields 17 × 8 = **136 features**. The saved CSV has an additional cycle identifier; it is not a model input.

**Time-series input — MiniRocket and CNN.** The 17 signals are resampled to a common 10 Hz frequency. Each 60-second cycle then contains 600 samples per channel, producing a NumPy tensor of shape **(2205, 17, 600)**. The channel order is documented in [raw_resampled_10hz_channels.csv](data/processed/raw_resampled_10hz_channels.csv). The large tensor and original raw sensor files are excluded from Git and must be regenerated/downloaded.

Cycle ID, run ID, combination ID, target labels and stability metadata are not included in the predictive feature matrices. Train-dependent transformations are fitted only on the assigned training data; CNN normalization uses training-only per-channel means and standard deviations.

## Experimental methodology

### Four evaluation protocols

| Protocol | Training and test separation | Intended generalization |
| --- | --- | --- |
| Random | Random cycle-level split, approximately 80/20; runs and combinations may overlap | New cycles from the same experimental recording |
| Run | Group by derived run ID; no run overlap | Unseen consecutive operating runs |
| Combination | Group by complete four-component condition tuple; no combination overlap | Known component classes in new joint configurations |
| Time | Earlier cycles 1–1767 train; later cycles 1768–2205 test; run boundary respected | Later acquisition period |

The final protocol uses **101, 202 and 303** for the randomized partitions and model seeds. There are **10 distinct outer split files**: three random, three run, three combination, and one fixed chronological partition. All model families and both configurations use the same saved assignments within each target/split/seed comparison. The older seed-42 files belong to preliminary pilot work and must not be substituted for the final partitions.

The chronological partition contains 1,767 training and 438 testing cycles. Its three scores measure model-seed variation on the same future period, not three independent future periods. Some other group-based test sizes differ from exactly 20%.

### Original fixed model configurations

| Model | Input | Main fixed settings |
| --- | --- | --- |
| Random Forest | 136 statistical features | 500 trees, Gini, square-root feature sampling, bootstrap |
| XGBoost | 136 statistical features | 300 estimators, depth 4, learning rate 0.05, row and column subsampling 0.8 |
| MiniRocket + Ridge | 17 × 600 time series | 840 kernel features, Ridge alpha 1.0 |
| CNN V1 | 17 × 600 time series | Two Conv1D layers (32/64 filters), kernel 5, dropout 0.2, Adam 0.001, batch 32, exactly 20 epochs |

The exact original model settings are in [frozen_protocol_v1.json](outputs/part3/config/frozen_protocol_v1.json); the CNN implementation details are in [cnn_implementation_v1.json](outputs/part3/config/cnn_implementation_v1.json). The CNN uses ReLU, max pooling, adaptive average pooling and a linear classifier, cross-entropy loss and the final epoch only. No early stopping or checkpoint selection using outer test data is permitted.

### Experiment count and metrics

For each configuration and model family:

`4 targets × 4 split strategies × 3 seeds = 48 experiments`

Across the four model families: **192 original main experiments** and **192 optimized main experiments**. These are distinct fitted/evaluated model configurations, not independent datasets.

Metrics include accuracy, Macro F1, balanced accuracy, class recall, precision and class coverage. Macro F1 gives each class equal weight. Full-class Macro F1 and balanced accuracy are marked unavailable when an expected test class is absent. In particular, chronological Cooler contains only class 100: perfect accuracy there does not establish performance on all Cooler conditions.

Each experiment saves predictions before metric calculation. Row IDs, true labels, split hashes, configuration hashes and applicable probability columns are checked. MiniRocket's Ridge predictions are class labels, not calibrated probabilities. Earlier ROC/PR analyses are retained as supplementary work for models with appropriate scores.

## Research workflow and notebook guide

The repository preserves the actual research history. Historical notebooks and their results are not silently overwritten.

| Stage | Notebook | Purpose |
| --- | --- | --- |
| 1–2 | [01_and_02_preparation.ipynb](notebooks/01_and_02_preparation.ipynb) | Raw data inspection, sequential structure, feature extraction, 10 Hz resampling, seed-42 pilot, final three-seed splits, exploratory RF and sampling-frequency studies |
| 3 | [03_main_experiments.ipynb](notebooks/03_main_experiments.ipynb) | Fixed RF/XGBoost/MiniRocket grids, grouped-validation and learning-curve diagnostics, RQ2 experiments, original CNN implementation and exploratory CNN V2 |
| 3 supplementary | [03_cnn_v2_kaggle_resume.ipynb](notebooks/03_cnn_v2_kaggle_resume.ipynb) | GPU-resume workflow for exploratory CNN V2 |
| 4 historical | [04_research_analysis.ipynb](notebooks/04_research_analysis.ipynb) | Earlier research synthesis using the V2-era comparison |
| 5 | [05_cnn_v1_original_frozen_baseline.ipynb](notebooks/05_cnn_v1_original_frozen_baseline.ipynb) | Full 48-experiment original fixed CNN V1 grid, independent prediction evaluation and four-model comparison |
| 6 | [06_part4_refresh_with_cnn_v1.ipynb](notebooks/06_part4_refresh_with_cnn_v1.ipynb) | Refreshed primary RQ1–RQ4 analysis using CNN V1 |
| 7 | [07_optuna_hyperparameter_sensitivity_stage1-2.ipynb](notebooks/07_optuna_hyperparameter_sensitivity_stage1-2.ipynb) | Common-development Optuna studies, optimized model fits, paired comparisons, RQ2 robustness, error analysis, final audit and export |

**Important distinction:** CNN V2 was developed after preliminary outcomes had been observed and remains exploratory. CNN V1 was originally specified with fixed hyperparameters, but its full grid was completed after V2 exploration. The primary analysis uses RF, XGBoost, MiniRocket and CNN V1; the final optimized CNN belongs to the separate retrospective sensitivity extension. The study is not a wholly prospective or blinded experiment.

### Mechanism diagnostics (RQ2)

The original investigation includes:

- Grouped training-versus-validation comparisons and learning curves.
- Nearest-neighbor analysis using training-standardized statistical features: feature distance, acquisition-cycle distance, same-run membership and same-combination membership.
- Temperature ablation: full 136 features, 104 without TS1–TS4, and 32 temperature-only features, with matched run-separated validation.
- Prediction correctness for near and far feature-space neighbors.
- Controlled temporal exclusion: remove training cycles within ±1 acquisition cycle of validation cycles; compare with three random-removal controls that preserve the number of retained observations per run.
- The final extension repeats the controlled exclusion with optimized RF (12 full-training, 12 exclusion and 36 control fits), and separately evaluates validation rows outside the Optuna development subset.

These diagnostics distinguish structural similarity from classifier behavior. They cannot establish a universal shortcut-learning mechanism or causally explain the entire split gap.

## Retrospective hyperparameter sensitivity

The original fixed comparison remains the main study. The final extension examines whether its conclusions are robust to changes in model settings.

### Shared development protocol

- Intersect the training memberships of all ten outer partitions: **222 cycles**, 27 derived runs and 25 fault combinations.
- No development observation belongs to any original outer test set.
- Three combination-disjoint development folds (validation sizes 41, 35 and 146), all containing every target class.
- Optimize the equally weighted mean Macro F1 over the four targets and three folds, with tuning seed 101.
- 30 completed Optuna trials per family, **120 total**. Original settings are included as reference trials; library defaults are considered for the three applicable conventional model families. CNN has no meaningful library-default architecture comparison.
- Freeze one selected configuration per family before executing the new 192 outer fits. No per-test-split tuning or test-based checkpoint selection is used.

The small, uneven development set is a deliberate trade-off for keeping every outer test observation outside selection.

| Family | Selected settings (summary) |
| --- | --- |
| RF | 600 trees, depth 10, min split 11, min leaf 1, feature fraction 0.5, Gini |
| XGBoost | Library-default estimator settings with recorded multiclass objective, evaluation metric and execution settings |
| MiniRocket | 3360 requested kernels, Ridge alpha approximately 0.00712239, SVD solver |
| CNN | 64/64 filters, kernel 5, dropout 0.3, batch 16, 50 epochs, learning rate approximately 0.00664798, weight decay 0.0001 |

The exact parameter values, search spaces and software versions are stored in the release JSONs. MiniRocket's SVD solver was selected after a numerical-stability audit: predictions matched the original solver across the 12 checked development comparisons, while warnings were eliminated. The solver change is documented rather than treated as an unrecorded alteration.

## Results and findings

### Overall performance

The following averages weight each of the 15 evaluable target–split conditions equally; chronological Cooler is excluded. These are descriptive aggregates, not a single pooled F1 score.

| Model | Original Macro F1 | Selected/optimized Macro F1 | Held-out change (pp) | Development change (pp) |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 80.66% | 84.49% | +3.83 | +8.80 |
| XGBoost | 85.00% | 84.65% | −0.35 | +1.50 |
| MiniRocket | 89.42% | **90.45%** | +1.02 | +2.23 |
| CNN | 77.01% | 78.77% | +1.76 | +11.94 |

Of 60 evaluable model–target–split conditions, **25 improved, 30 worsened and 5 were unchanged**. Development gains do not reliably transfer to all held-out conditions. MiniRocket had the best descriptive average in both configurations; this is not a claim of statistical superiority on new machines.

### Complete mean Macro F1 comparison

Values are percentages, original → optimized, across the three seeds. The full-precision per-seed data and mean ± standard deviation are in the final archive.

| Model | Target | Random | Run | Combination | Time |
| --- | --- | ---: | ---: | ---: | ---: |
| RF | Cooler | 99.77 → 99.77 | 99.87 → 99.05 | 99.65 → 99.70 | N/A |
| RF | Valve | 98.16 → 96.99 | 42.99 → 73.84 | 46.31 → 69.34 | 57.94 → 68.49 |
| RF | Pump | 99.54 → 98.87 | 99.49 → 98.94 | 99.50 → 98.22 | 100 → 100 |
| RF | Accumulator | 98.85 → 98.23 | 67.57 → 70.82 | 88.54 → 85.23 | 11.71 → 9.78 |
| XGB | Cooler | 99.62 → 99.62 | 96.89 → 97.68 | 89.92 → 89.94 | N/A |
| XGB | Valve | 98.23 → 98.01 | 79.07 → 78.28 | 74.70 → 73.14 | 71.90 → 73.50 |
| XGB | Pump | 99.05 → 98.90 | 99.55 → 99.07 | 98.96 → 98.78 | 100 → 100 |
| XGB | Accumulator | 99.04 → 98.64 | 69.51 → 69.55 | 88.49 → 86.02 | 10.10 → 8.66 |
| MiniRocket | Cooler | 99.85 → 99.77 | 98.20 → 98.07 | 99.82 → 97.72 | N/A |
| MiniRocket | Valve | 99.04 → 99.61 | 96.07 → 96.81 | 96.01 → 97.85 | 91.89 → 96.60 |
| MiniRocket | Pump | 97.30 → 99.33 | 95.31 → 96.51 | 93.00 → 94.48 | 85.01 → 87.41 |
| MiniRocket | Accumulator | 96.63 → 93.58 | 79.59 → 84.79 | 86.47 → 86.35 | 27.19 → 27.81 |
| CNN | Cooler | 99.77 → 99.77 | 99.87 → 97.39 | 99.79 → 99.71 | N/A |
| CNN | Valve | 90.45 → 100 | 75.41 → 100 | 75.10 → 100 | 78.47 → 96.69 |
| CNN | Pump | 98.99 → 98.76 | 96.15 → 88.88 | 93.44 → 86.68 | 83.52 → 47.62 |
| CNN | Accumulator | 63.95 → 63.71 | 41.60 → 45.00 | 55.35 → 53.99 | 3.29 → 3.31 |

Rounded display values are illustrative; the archived publication tables are the authoritative numeric source.

### RQ1 — Random versus run-based testing

Random-split performance is often optimistic, especially for Valve and Accumulator. RF Valve's Macro F1 gap falls from 55.17 to 23.15 percentage points after optimization; MiniRocket Accumulator falls from 17.04 to 8.79 points. CNN Valve's gap disappears, but CNN Pump's gap increases. Cooler and Pump often generalize well under tree models. Therefore, random-split optimism is target- and model-dependent rather than universal.

![Primary random-minus-run accuracy gaps](outputs/part4/confirmatory_cnn_v1/figures/rq1_accuracy_gaps_with_variability.png)

*This historical primary figure reports accuracy gaps; the text above reports Macro F1 gaps. They are distinct metrics.*

### RQ2 — Temporal dependence and possible shortcuts

In the original nearest-neighbor analysis, approximately 69.1% of random validation observations had a nearest training neighbor from the same run, versus 0% by construction under run separation. The within-five-cycle shares were approximately 53.1% and 9.8%.

Removing temperature features improved Valve grouped-validation Macro F1 by about 2.85 pp, but reduced Accumulator by 3.62 pp. Temperature is therefore not a universally harmful shortcut.

The controlled temporal exclusion results below compare exclusion against matched random removal (Macro F1 percentage points). Negative values mean excluding neighboring cycles reduced performance more than the control.

| Target | Original RF | Optimized RF |
| --- | ---: | ---: |
| Cooler | −0.37 | −0.34 |
| Valve | −1.48 | −0.75 |
| Pump | +0.004 | +0.07 |
| Accumulator | −1.33 | −1.64 |

A secondary analysis excluding Optuna-development validation observations produces the same broad pattern. These small effects are consistent with temporal dependence but do not fully explain the much larger protocol gaps or prove memorization. The controlled experiment is specific to RF.

![Original temporal-exclusion diagnostic](outputs/part4/confirmatory_cnn_v1/figures/rq2_temporal_exclusion_comparison.png)

### RQ3 — Unseen joint combinations

Optimization does not have a uniform effect on new combinations. RF Valve improves from about 46.31% to 69.34% Macro F1; CNN Valve reaches 100% in the evaluated combination partitions. XGBoost Valve decreases slightly and CNN Pump falls from roughly 93.44% to 86.68%. Individual combination errors also vary widely, and many combinations have only 10–21 observations in one test partition.

This evaluation tests known individual fault classes in unseen joint configurations, not recognition of fault classes that were entirely absent from training.

![Original unseen-combination results](outputs/part4/confirmatory_cnn_v1/figures/rq3_unseen_combination_macro_f1.png)

### RQ4 — Chronological generalization

Accumulator remains difficult across all four models. The optimized chronological Macro F1 values are approximately 9.78% (RF), 8.66% (XGB), 27.81% (MiniRocket) and 3.31% (CNN). In the later period, the 100 and 115 bar classes jointly account for 266/438 observations (60.73%), but every model has near-zero or zero recall on those classes.

Chronological class-proportion shift, measured by total variation distance, is 0.8285 for Cooler, 0.3062 for Accumulator, 0.2150 for Valve and 0.1440 for Pump. These shifts coexist with systematic classification errors, but class proportions alone do not establish their cause. Cooler lacks two test classes and cannot be assessed with full-class Macro F1.

![Original chronological evaluation](outputs/part4/confirmatory_cnn_v1/figures/rq4_chronological_macro_f1.png)

### Main conclusion

Evaluation design matters: optimization can narrow, increase or eliminate particular performance gaps, but it does not consistently resolve generalization to unseen runs, fault combinations or later periods. Claims of reliable hydraulic fault diagnosis should state which generalization setting was evaluated and report class-level failures, not only random-split accuracy.

## Reproduce the published artifacts

**Recommended first step:** use the final release instead of retraining hundreds of models. This reproduces the reported metrics from saved predictions and checks artifact integrity. It does not independently reproduce learned model weights.

### 1. Obtain the repository and set up Python

Prerequisites: Git, Python 3 with pip and virtual-environment support, and internet access for dependency installation. If the repository is private, authenticate with an authorized GitHub account before cloning; otherwise GitHub may report `Repository not found`. Alternatively, use GitHub's Code → Download ZIP option and open a terminal in the extracted repository root.

**macOS / Linux (Terminal):**

~~~bash
git clone https://github.com/SevanCode/hydraulic-condition-monitoring.git
cd hydraulic-condition-monitoring
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-verify.txt
~~~

On macOS, the system may expose `python3` but not `python` or `pip`. Create and activate the virtual environment first, then use `python -m pip` to install into that environment. The terminal prompt should show `(.venv)`.

**Windows (PowerShell):**

~~~powershell
git clone https://github.com/SevanCode/hydraulic-condition-monitoring.git
cd hydraulic-condition-monitoring
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-verify.txt
~~~

The Windows commands use the virtual environment's Python executable directly, so PowerShell activation is not required. If the Python launcher `py` is unavailable but `python` is installed, use `python -m venv .venv` instead.

The final archive's recorded SHA-256 is:

`3e3e2d708462f95a709e1013d57664b6f72bc9096ba1b910bace46090df458ce`

The archive includes 613 files, including the manifest itself. The raw sensor files, large raw tensor, Optuna SQLite databases and trained model binaries are not included. CSV trial records, selected configurations and predictions are included.

### 2. Verify and inspect the archived results

Run from the repository root, after completing the platform-specific setup above.

**macOS / Linux (with the virtual environment active):**

~~~bash
python scripts/verify_release.py
~~~

**Windows (PowerShell):**

~~~powershell
.\.venv\Scripts\python.exe scripts/verify_release.py
~~~

Expected success message:

~~~text
Archive integrity, 384 main predictions/metrics and 60 diagnostic file hashes verified.
~~~

The script then displays a four-row, nine-column overall model comparison table. Pandas may abbreviate the displayed columns with `...` on narrow terminals; this is normal. The full table is available in the archive. To check the exit status immediately after running the script, use `echo $?` on macOS/Linux or `$LASTEXITCODE` in PowerShell; zero indicates success.

**Local verification status (December 3, 2026):** The project author successfully cloned the repository on an Apple Silicon Mac, created a Python 3.13 virtual environment, installed the lightweight dependencies and ran the verification script. The expected success message and four-model comparison table were displayed without visible errors. This establishes a successful local archived-result verification, not independent model retraining. Linux and Windows commands are provided as platform-specific instructions; they have not been separately tested here.

See [the verification script](scripts/verify_release.py) and [minimal verification dependencies](requirements-verify.txt). The script verifies the ZIP checksum, all 612 manifest entries, the recorded 71-check audit status, the split/label alignment and recalculated metrics for all 384 main prediction files, and the hashes of the 60 optimized diagnostic files. It extracts to a temporary directory automatically; manual extraction is not needed for verification. Do not use Python's `-O` option, which disables assertions. No GPU, raw sensor data, Optuna search or model training is required.

**Optional: extract the archive to browse the publication files or run the manual example below.**

macOS/Linux (active virtual environment):

~~~bash
python -m zipfile -e outputs/hydraulic_research_final_release_v1.zip release
~~~

Windows (PowerShell):

~~~powershell
.\.venv\Scripts\python.exe -m zipfile -e outputs/hydraulic_research_final_release_v1.zip release
~~~

From the repository root, open a Python interpreter or save the following as a temporary script and run it. It verifies every manifest entry, checks original/optimized test alignment and recalculates the 192 paired main metrics. It uses the release directory directly, without requiring Colab, a GPU or raw signals.

~~~python
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

root = Path("release")
archive = Path("outputs/hydraulic_research_final_release_v1.zip")
expected_zip = "3e3e2d708462f95a709e1013d57664b6f72bc9096ba1b910bace46090df458ce"

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

assert sha(archive) == expected_zip
manifest = pd.read_csv(root / "release_manifest.csv")
assert len(manifest) == 612
for row in manifest.itertuples(index=False):
    p = root / row.file
    assert p.is_file() and p.stat().st_size == row.size_bytes
    assert sha(p) == row.sha256, p

final = root / "part5_optuna_sensitivity_v1" / "optimized_main_experiments"
pub = final / "publication"
audit = pd.read_csv(pub / "final_reproducibility_audit.csv")
assert len(audit) == 71 and audit.status.eq("PASS").all()
meta = pd.read_csv(root / "processed/cycle_metadata.csv")
inventory = pd.read_csv(pub / "main_prediction_inventory.csv")
paired = pd.read_csv(final / "comparison/paired_original_optimized_metrics.csv")
keys = ["model", "target", "split", "seed"]
assert len(inventory) == 384 and len(paired) == 192
assert not paired.duplicated(keys).any()
assert not inventory.duplicated(keys + ["configuration"]).any()

for key, group in inventory.groupby(keys):
    model, target, split, seed = key
    split_name = "time_fixed" if split == "time" else f"{split}_seed{seed}"
    split_file = root / "part2_extension/splits" / f"{split_name}.csv"
    assignments = pd.read_csv(split_file).sort_values("row_index")
    test = assignments.loc[assignments.partition.eq("test"), "row_index"].to_numpy()
    labels = np.sort(meta[target].unique())
    ref = paired.loc[
        paired.model.eq(model) & paired.target.eq(target)
        & paired.split.eq(split) & paired.seed.eq(seed)
    ].iloc[0]
    assert set(group.configuration) == {"original", "optimized"}
    for row in group.itertuples(index=False):
        path = root / row.file
        assert sha(path) == row.sha256
        d = pd.read_csv(path)
        assert np.array_equal(d.row_index.to_numpy(), test)
        assert np.array_equal(d.y_true.to_numpy(), meta.iloc[test][target].to_numpy())
        assert d.split_sha256.eq(sha(split_file)).all()
        full = set(d.y_true.unique()) == set(labels)
        scores = {
            "accuracy": accuracy_score(d.y_true, d.y_pred),
            "macro_f1": f1_score(d.y_true, d.y_pred, labels=labels,
                                 average="macro", zero_division=0) if full else np.nan,
            "balanced_accuracy": balanced_accuracy_score(d.y_true, d.y_pred)
                                 if full else np.nan,
        }
        for metric, value in scores.items():
            assert np.isclose(value, ref[f"{row.configuration}_{metric}"],
                              atol=1e-10, rtol=0, equal_nan=True)

print("Archive integrity and all 384 saved main predictions verified.")
print(pd.read_csv(pub / "tables/table_02_overall_model_comparison.csv"))
~~~

The original Colab audit additionally verifies input and configuration hashes, development folds, all 120 trial records and 60 optimized diagnostic predictions. See the saved notebook and its full audit implementation.

### 3. Find the paper-ready outputs

Inside the extracted archive:

`part5_optuna_sensitivity_v1/optimized_main_experiments/publication/`

- `tables/table_01_hyperparameter_selection.csv` — original/default/selected development scores.
- `table_02_overall_model_comparison.csv` — overall held-out and development improvements.
- `table_03_main_macro_f1_results.csv` — all 16 model–target rows, original/optimized mean ± SD across four strategies.
- `table_04_generalization_gaps.csv` — RQ1, RQ3 and RQ4 signed gaps.
- `table_05_temporal_exclusion.csv` — full and development-excluded RF robustness.
- `table_06_chronological_distribution.csv` — training/test class shares.
- `table_07_chronological_class_recall.csv` — class-level chronological errors.
- `table_08_unseen_combinations.csv` — per-combination comparison.
- `figures/` — six figures, each available as PNG and PDF.
- `final_reproducibility_audit.csv`, `main_prediction_inventory.csv`, `rq2_prediction_inventory.csv` — recorded verification and provenance.

The tables listed after the first are also in the `tables/` subdirectory. Intermediate per-seed results are under `comparison/`, optimized diagnostic outputs under `rq2_temporal_exclusion/`, and predictions under `predictions/`.

## Retrain the experiments in Google Colab

The historical notebooks were developed in Colab with persistent Google Drive storage and some runtime restarts. They are research notebooks, not a single turnkey command-line pipeline. Use the following order and checkpoints rather than blindly running all historical cells. Exact byte-for-byte retraining is not guaranteed across software versions or GPU hardware.

### Step 1 — Set up Drive and download the dataset

1. Download the original dataset from the UCI page above and extract its text files.
2. In Google Drive create `MyDrive/hydraulic_dataset/`. Place the original sensor text files and `profile.txt` directly in this folder, not in an additional nested folder.
3. Create or reserve `MyDrive/hydraulic_project_outputs/` for generated artifacts. Use a fresh workspace for full retraining; back up or rename existing outputs before starting. Never overwrite the supplied reference results.
4. Open the notebooks in Colab from GitHub or upload the downloaded notebook files. Mount Drive using each notebook's setup cell.

Expected Drive layout:

~~~text
MyDrive/
  hydraulic_dataset/
    profile.txt
    PS1.txt ... PS6.txt
    EPS1.txt
    FS1.txt FS2.txt
    TS1.txt ... TS4.txt
    VS1.txt CE.txt CP.txt SE.txt
  hydraulic_project_outputs/
    processed/
    part2_extension/splits/
    part3_main_experiments/
    part5_optuna_sensitivity_v1/
~~~

### Step 2 — Match the recorded environment

Use the archived `export_environment.json` and model-specific `*_search_protocol.json` files as version references. Dependencies include NumPy, pandas, SciPy, scikit-learn, XGBoost, aeon, Numba, PyTorch, Optuna and Matplotlib.

The historical preparation notebook explicitly pins NumPy 2.3.5, Numba 0.63.1 and aeon 1.6.0 in one setup cell. Later notebook sections also record exact package versions and assert compatibility. Use those recorded versions for the corresponding stage rather than assuming the latest Colab packages are compatible.

Enable a GPU runtime (Runtime → Change runtime type → GPU) for CNN and the final CNN tuning/fit stages. After package changes that require a runtime restart, remount Drive and re-execute the necessary initialization/import/function-definition cells. Avoid reinstalling packages after a working environment is established. The search and main-fit cells can be resource intensive.

### Step 3 — Prepare inputs and freeze partitions

Open [01_and_02_preparation.ipynb](notebooks/01_and_02_preparation.ipynb).

- Run the initial imports and Drive setup, then Parts 1–2 through data preparation and resampling (Sections 2.1–2.5).
- Confirm `processed/cycle_metadata.csv`, `summary_features_136.csv`, `raw_resampled_10hz.npy` and channel metadata exist. Expected shapes are 2,205 metadata rows, 2,205 × 136 model features and 2,205 × 17 × 600 raw values.
- The initial seed-42 experiments and subsequent RF/MiniRocket exploratory searches are historical sensitivity studies. Run them only if reproducing that history; they do not determine the final primary settings.
- For the final partitions, use the exact ten saved CSVs from the release (or `splits/part3/` in Git) in Drive's `part2_extension/splits/` folder. Section 2.16 describes their construction and audit. Do not substitute the initial seed-42 splits or optional frequency-CV fold files.
- Confirm all rows are assigned exactly once, run/combination isolation is respected, and the chronological boundary is unchanged.

The release preserves hashes for the final data and partitions. If regenerating inputs yields a different hash, investigate the preparation/environment difference rather than disabling the assertions.

### Step 4 — Reproduce the original model experiments and diagnostics

Open [03_main_experiments.ipynb](notebooks/03_main_experiments.ipynb).

- Run Sections 3.1–3.3 to load and audit data, reuse the fixed splits, and freeze/check the original configuration.
- Section 3.4: train and evaluate 48 RF fits; run its grouped validation, learning curves, class errors, nearest neighbors, temperature ablation, proximity-correctness and controlled exclusion.
- Section 3.5: run the 48 fixed XGBoost fits and diagnostics.
- Section 3.6: run the 48 fixed MiniRocket fits and diagnostics.
- Section 3.7.1 records the original CNN implementation. Later Section 3.7 and the supplementary Kaggle notebook reproduce the historical exploratory CNN V2, not the primary CNN V1.

The historical CNN V1 notebook's combined-summary cell expects `part3_main_experiments/tables/four_model_test_metrics.csv` (including earlier V2 entries). For a full historical reconstruction, generate it using the remaining Part 3 sections. To avoid repeating exploratory V2 when only the primary fixed comparison is required, use the existing verified [historical metrics CSV](outputs/part3/tables/four_model_test_metrics.csv) in that exact Drive location, provided its three fixed-model results agree with the predictions being analyzed. Do not mix independently retrained predictions with stale metrics; the downstream prediction audit must agree. If they differ, regenerate the corresponding metrics from the new predictions in a separate versioned workflow.

Original RF/XGB/MiniRocket predictions are written to `part3_main_experiments/predictions/`. Diagnostic predictions and summary files are written to its `diagnostics/` and `tables/` folders.

### Step 5 — Reproduce CNN V1 and the primary analysis

Open [05_cnn_v1_original_frozen_baseline.ipynb](notebooks/05_cnn_v1_original_frozen_baseline.ipynb) with GPU enabled. Execute the setup and 48 fits with the original architecture and exactly 20 epochs. Verify predictions, histories, model/scaler files and the four-model summary. Original CNN V1 artifacts live in `part3_main_experiments/cnn_v1_confirmatory/`. The original checkpoints and scalers are not distributed in the release; full retraining generates them.

Then run [06_part4_refresh_with_cnn_v1.ipynb](notebooks/06_part4_refresh_with_cnn_v1.ipynb), including Sections 4.7–4.8. This is the authoritative original RQ analysis. It checks 192 primary predictions. Notebook 04 is the historical V2-era analysis and is optional for reproducing the final study.

### Step 6 — Reproduce the retrospective extension

Open [07_optuna_hyperparameter_sensitivity_stage1-2.ipynb](notebooks/07_optuna_hyperparameter_sensitivity_stage1-2.ipynb).

For **fresh training**, keep the original inputs and baseline outputs, but use a fresh extension output directory (the notebook's expected name is `part5_optuna_sensitivity_v1`); do not populate it with frozen results from another run. The archive contains trial CSVs and final configs but not the SQLite study databases, so extracting the release is not equivalent to restoring an interrupted Optuna run.

Execute in order:

1. Sections 7.1–7.3: source hashes, common development membership, three feasible combination-disjoint folds. Check 222 development cycles and zero outer-test overlap.
2. Model searches: RF, XGBoost, MiniRocket, CNN; 30 completed trials each. Preserve the recorded search budgets and selection rules. Include the MiniRocket solver audit.
3. Freeze the selected configurations. Check four selected models and 192 planned experiments.
4. Execute the four optimized trainers, their smoke tests and 48-fit grids. Verify the four manifests and completion audit.
5. Sections 7.13–7.15: paired 384-file audit, original-versus-optimized summaries and generalization gaps.
6. Section 7.16: controlled RF temporal-exclusion robustness (60 new fits).
7. Sections 7.17–7.19: class errors, confusion counts, chronological distribution shift and unseen-combination analysis.
8. Sections 7.20–7.22: final audit, eight publication tables, six publication figures, release manifest and ZIP export.

The notebook saves individual prediction files atomically and verifies existing completed runs before skipping them. If Colab disconnects, restore imports, paths, frozen settings and function definitions in order; reuse valid saved results and the persistent SQLite studies rather than deleting them or expanding the budget.

For **archived-result verification**, use the lightweight local procedure above; it is faster and avoids executing tuning cells against a release that lacks live study databases.

### Step 7 — Expected completion checkpoints

| Checkpoint | Recorded result |
| --- | ---: |
| Distinct outer splits | 10 |
| Development cycles | 222 |
| Completed Optuna trials | 120 |
| Original / optimized main experiments | 192 / 192 |
| Main prediction CSVs audited | 384 |
| Optimized temporal-exclusion diagnostics | 60 |
| Paired summary conditions | 64 |
| Generalization gap rows (accuracy and Macro F1) | 96 |
| Class-level / combination-level / confusion rows | 1344 / 2784 / 4800 |
| Final artifact audit | 71 checks passed |
| Publication tables / figures | 8 / 6 |
| Release ZIP entries | 613 |

The notebook saves the final archive under `MyDrive/hydraulic_project_outputs/hydraulic_research_final_release_v1.zip`. The historical ZIP hash applies to the distributed archive, not to a newly generated ZIP, which may differ in timestamps, environment metadata and results.

## Repository and release structure

~~~text
hydraulic-condition-monitoring/
  data/processed/             # Metadata, 136 features, channel definitions
  notebooks/                  # Complete research workflow, stages 1–7
  outputs/
    figures/                  # Initial exploration
    tables/                   # Initial summaries
    part3/                    # Original model, V1 and exploratory diagnostics
    part4/                    # Research analyses, including primary V1 refresh
    hydraulic_research_final_release_v1.zip
  predictions/                # Historical and original prediction artifacts
  splits/
    part3/                    # Final ten outer split files plus diagnostic folds
    ...                       # Preliminary seed-42 splits
  references/                 # Literature review and citations
  scripts/verify_release.py   # Read-only archive verifier
  requirements-verify.txt     # Minimal verification dependencies
  src/                        # Stage-specific methodology documentation
  README.md
~~~

The archive preserves the Drive-relative paths rather than Git's historical output layout:

~~~text
release/
  processed/
  part2_extension/splits/
  part3_main_experiments/
    config/
    predictions/
    diagnostics/
    cnn_v1_confirmatory/predictions/
    tables/
  part5_optuna_sensitivity_v1/
    development_protocol.json
    development_membership.csv
    development_folds.csv
    *_optuna_trials.csv
    *_search_protocol.json
    *_selected_configuration.json
    mr_final_configuration.json
    optimized_main_experiments/
      frozen_optimized_protocol.json
      predictions/
      tables/
      comparison/
      rq2_temporal_exclusion/
      publication/
  export_environment.json
  release_manifest.csv
  REPRODUCIBILITY.md
~~~

For detailed historical methods, see [Part 1](src/part_01_dataset_groundwork/README.md), [Part 2](src/part_02_preparation_and_first_test/README.md), [Part 3](src/part_03_main_experiments/README.md), [primary Part 4](src/part_04_research_analysis/README.md), [CNN V1](src/part_05_cnn_v1_frozen_baseline/README.md), and [Part 6 — retrospective hyperparameter sensitivity](src/part_06_hyperparameter_sensitivity/README.md). Older documentation describes the status at its respective stage; this README and the final archive take precedence for the final primary/sensitivity distinction. The [exploratory V2 report](src/part_04_research_analysis/README_exploratory_cnn_v2.md) and [ROC/PR notes](src/part_04_research_analysis/README_ROC_PR.md) are supplementary.

## Limitations and interpretation

- A single laboratory dataset cannot establish generalization across independent hydraulic machines, facilities, environments or real-world deployment.
- Different evaluation protocols have different test cohorts and class mixes; a score difference is not an isolated causal leakage estimate.
- Run IDs are derived from constant label tuples; they are not independent physical-session identifiers.
- Three seeds quantify variability under this dataset/protocol, not independent replications or population confidence intervals.
- Chronological evaluation has one fixed future period and incomplete Cooler test-class coverage.
- Model comparisons also reflect input representation differences (statistics versus raw time series).
- The 222-cycle common development subset is small and its folds are imbalanced in size. It excludes every outer test observation, but the extension is retrospective and does not undo earlier observation of baseline outcomes.
- The full original CNN V1 grid was completed after exploratory CNN V2 development.
- RQ2 temporal exclusion robustness is limited to RF. Some inner diagnostic validation rows were in the tuning development subset; the secondary exclusion analysis addresses this specific overlap, not every source of retrospective bias.
- Class-proportion shift, neighbor similarity and ablation effects are descriptive and do not prove causal shortcut learning.
- Optimized predictions and configuration provenance are retained, not optimized learned weights. The audit verifies saved artifacts and metrics; it does not constitute an independently executed full retraining or guarantee identical results across platforms.

## Citation and acknowledgments

Dataset: Helwig, N., Pignanelli, E., & Schütze, A. (2015). *Condition monitoring of hydraulic systems* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CW21

For the project literature and associated methods, see [references/README.md](references/README.md) and [literature_review.xlsx](references/literature_review.xlsx).

When referring to this work, distinguish the original fixed-baseline comparison, the historical exploratory CNN V2 and the retrospective Optuna sensitivity extension, and identify the specific repository commit or release archive used.
