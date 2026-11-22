# ROC/PR analysis: Random Forest Valve, seed 101

Source: saved held-out test predictions, not retrained models.

Inputs (Google Drive):
- `hydraulic_project_outputs/part3_main_experiments/predictions/rf_valve_random_seed101.csv`
- `hydraulic_project_outputs/part3_main_experiments/predictions/rf_valve_run_seed101.csv`

Reproduce after obtaining those two prediction CSV files:

```bash
python src/part_04_research_analysis/analyze_valve_roc_pr.py \
  --random rf_valve_random_seed101.csv \
  --run rf_valve_run_seed101.csv \
  --outdir outputs/part4/roc_pr_valve_seed101
```

Outputs: one-vs-rest ROC curves, precision-recall curves, saved per-class precision/recall/F1, ROC AUC, average precision, summary, and audit.
No model training, model tuning, or new thresholds. The Random and Run test cohorts differ; AP depends on class frequency. This analysis is illustrative (one model, one seed), while the primary paper results use all seeds.
