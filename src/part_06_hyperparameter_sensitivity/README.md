# Part 6 — Retrospective Hyperparameter Sensitivity and Final Release

[Main project and reproduction guide](../../README.md) · [Executed notebook](../../notebooks/07_optuna_hyperparameter_sensitivity_stage1-2.ipynb) · [Final archive](../../outputs/hydraulic_research_final_release_v1.zip)

## Purpose and interpretation

This extension tests whether the conclusions of the original fixed four-model comparison depend on the chosen hyperparameters. It does not replace the primary RF, XGBoost, MiniRocket and CNN V1 baseline. It is retrospective: original outcomes and exploratory CNN V2 had already been observed. The optimized outer test observations were excluded from hyperparameter selection, but the study is not a new blinded replication.

## Development and model selection

The intersection of all ten outer training sets contains 222 cycles from 27 derived runs and 25 joint combinations. Its three combination-disjoint validation folds contain 41, 35 and 146 cycles, respectively. Every class of every target occurs in each training and validation fold. The development objective is the equally weighted mean of twelve Macro F1 scores (four targets by three folds), with tuning seed 101. Each family has 30 completed Optuna trials, including an original-configuration reference. Library defaults are also evaluated for RF, XGB and MiniRocket. The selected configuration is frozen before new outer fits.

| Family | Original development F1 | Library default | Best Optuna | Selected |
| --- | ---: | ---: | ---: | --- |
| RF | 0.592001 | 0.589633 | 0.679998 | Optuna best |
| XGBoost | 0.610670 | 0.625643 | 0.610670 | Library default |
| MiniRocket | 0.637414 | 0.638777 | 0.659740 | Optuna best |
| CNN | 0.411398 | N/A | 0.530793 | Optuna best |

The selected RF uses 600 trees, depth 10, minimum split 11, minimum leaf 1, feature fraction 0.5 and Gini. XGB uses the library defaults with recorded multiclass objective and execution settings. MiniRocket uses 3360 requested kernels and Ridge alpha approximately 0.00712239; its final SVD solver was checked against the original solver on all twelve development comparisons, with identical predicted labels and no solver warnings. CNN uses 64/64 filters, kernel 5, dropout 0.3, batch 16, 50 epochs, learning rate approximately 0.00664798 and weight decay 0.0001. Exact settings and software versions are in the archive's configuration JSONs; do not reconstruct parameters from rounded numbers.

## Outer evaluation and paired comparison

Each family is evaluated for four targets, four split strategies and three seeds (48 per family, 192 total). All outer partitions match the original fixed experiments. The chronological partition is shared by the three seeds. Train-dependent preprocessing is fitted on training data only. The original and optimized prediction files are checked against the same test IDs and labels, and accuracy, full-class Macro F1 and balanced accuracy are recalculated consistently.

| Model | Original mean Macro F1 | Optimized mean Macro F1 | Difference (pp) |
| --- | ---: | ---: | ---: |
| RF | 80.66% | 84.49% | +3.83 |
| XGB | 85.00% | 84.65% | −0.35 |
| MiniRocket | 89.42% | 90.45% | +1.02 |
| CNN | 77.01% | 78.77% | +1.76 |

These averages weight the 15 evaluable target–split conditions equally. Chronological Cooler lacks full class coverage and is excluded from these averages. Across 60 evaluable conditions, 25 improve, 30 worsen, and 5 are unchanged. Development improvements do not ensure held-out improvements.

## Research question robustness

- **RQ1:** RF Valve's random-minus-run Macro F1 gap decreases from 55.17 to 23.15 pp. CNN Valve's gap disappears; CNN Pump's gap increases. Effects depend on model and target.
- **RQ2:** Repeat the original RF temporal exclusion using ±1 cycle and three per-run count-matched random controls, within each outer run-training partition. There are 60 optimized fits. Original and optimized exclusion-minus-control effects are −1.48 and −0.75 pp for Valve; −1.33 and −1.64 pp for Accumulator. Excluding Optuna-development validation rows produces similar patterns. These effects are modest relative to the RQ1 gaps; they do not prove shortcut learning.
- **RQ3:** CNN Valve reaches 100% Macro F1 on the evaluated unseen joint combinations; RF Valve improves from 46.31% to 69.34%. XGB Valve and CNN Pump worsen. Combination-level accuracy is descriptive, often supported by only 10–21 observations.
- **RQ4:** Optimized Accumulator chronological Macro F1 is 9.78%, 8.66%, 27.81% and 3.31% for RF, XGB, MiniRocket and CNN. All four struggle on the 100 and 115 bar conditions, which make up 266 of 438 test cycles. Class distribution shift and class-level errors are documented without causal attribution.

## Notebook execution guide

For the complete initial dataset and baseline setup, follow the [main README](../../README.md). The extension requires processed metadata, 136-feature CSV, resampled NumPy tensor, ten fixed splits, original frozen protocol and CNN implementation, all original prediction files and original RF diagnostic artifacts. Use the exact source hashes and recorded software versions.

1. Load and verify inputs; freeze common development membership and folds (7.1–7.3).
2. Run the four 30-trial Optuna searches and reference/default comparisons; complete the MiniRocket numerical-stability audit. Use a GPU for CNN.
3. Freeze configurations; execute and verify each 48-fit optimized grid.
4. Recalculate paired metrics and evaluation gaps (7.13–7.15).
5. Reproduce the optimized RF temporal-exclusion diagnostics (7.16).
6. Analyze class recall, confusion counts, chronological class shift and individual unseen combinations (7.17–7.19).
7. Run the final integrity audit and publication export (7.20–7.22). The RF comparison-table recovery cell is included before the publication table cell.

When resuming interrupted training, restore the initialization and function definitions, keep the original SQLite study databases, and reuse verified prediction files. The distributed archive includes trial CSVs but not SQLite databases or optimized weights. Do not use an extracted release as a fresh Optuna training directory.

## Artifact index

Extract the ZIP into a separate directory. Paths below are relative to that extracted root, not Git's original layout.

| Location | Contents |
| --- | --- |
| part5_optuna_sensitivity_v1/development_protocol.json | Source hashes and development selection rule |
| part5_optuna_sensitivity_v1/development_membership.csv and development_folds.csv | Shared development rows and fold assignments |
| part5_optuna_sensitivity_v1/*_optuna_trials.csv | Completed and any interrupted trial records |
| part5_optuna_sensitivity_v1/*_search_protocol.json | Search spaces, versions and budgets |
| part5_optuna_sensitivity_v1/*_selected_configuration.json and mr_final_configuration.json | Exact selected parameters |
| optimized_main_experiments/frozen_optimized_protocol.json | Frozen outer experiment contract |
| optimized_main_experiments/predictions/ and tables/ | Optimized main predictions and summaries |
| optimized_main_experiments/comparison/ | Paired metrics, gap tables, class and combination analyses |
| optimized_main_experiments/rq2_temporal_exclusion/ | Diagnostic predictions, paired effects and partition audit |
| optimized_main_experiments/publication/ | Eight tables, six figures in two formats, 71-check audit and inventories |
| release_manifest.csv | SHA-256 and size for each payload file |
| export_environment.json | Export-time package versions |
| REPRODUCIBILITY.md | Scope, reproduction instructions and limitations |

The optimized_main_experiments paths above are inside part5_optuna_sensitivity_v1.

## Fast verification without training

From the repository root, install NumPy, pandas and scikit-learn, then run:

```bash
python -m pip install -r requirements-verify.txt
python scripts/verify_release.py
```

The script verifies the distributed ZIP hash and manifest, recomputes the main metrics from 384 prediction files and checks the 60 optimized diagnostic file hashes. It is read-only and uses a temporary extraction folder. The full original notebook audit reports 71 successful checks; the new script is a complementary verifier rather than a rerun of all notebook checks or a model-training replication.

## Final completion and limitations

The executed notebook records 120 completed Optuna trials, 192 optimized main fits, 384 audited main predictions, 60 optimized diagnostic fits, 1344 class-level rows, 2784 combination rows, 4800 confusion-count rows, eight tables, six figures and a 613-entry release ZIP.

The small, uneven development folds, derived run labels, one fixed chronological test period, incomplete Cooler coverage, retrospective study history and RF-only mechanism experiment limit inference. Three seeds are not independent datasets. The archive preserves outputs and settings, not all trained weights or raw signals. A fresh environment and compatible software are necessary for retraining; numerical identity is not guaranteed.
