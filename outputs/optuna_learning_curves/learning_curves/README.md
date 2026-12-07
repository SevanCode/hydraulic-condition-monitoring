# Optuna-only comparative learning curves

Retrospective run-separated learning-curve diagnostic across four models and four targets.
576 fits, 3 seeds, 3 inner folds and 4 training sizes. All figures use actual prediction-derived metrics.
Primary validation excludes the Optuna development rows from scoring. Full validation scores are retained.
XGBoost uses best non-reference trial 26, not the selected library default or overall best reference trial 0. Other models retain their saved best Optuna parameters; MiniRocket uses the audited SVD solver.
Losses are evaluation measures (1 − Macro F1 and 0–1 error), not native optimization objectives.
No new hyperparameter searches or validation-based checkpoint selection. No corresponding outer test observations used for fitting or scoring.
This analysis cannot isolate the causes of a validation gap or establish independent replication.

## Evidence files
See protocol.json, optuna_trial_selection.csv, fold_audit.csv, fold_assignments.csv.gz, learning_curve_folds.csv, learning_curve_summary.csv, largest_training_size_comparison.csv and prediction_inventory.csv.

![Comparative learning curves](all_components_macro_f1_loss_2x2.png)

All 12 final checks passed.
