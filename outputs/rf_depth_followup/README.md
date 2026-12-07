# Retrospective Random Forest complexity follow-up (2026-12-07)

This is an additional, internal-validation-only analysis. Original predictions, baseline and optimized held-out results are not overwritten.

- 126 full-fold fits: two targets × seven configurations × three outer seeds × three inner folds.
- 36 learning-curve fits: Valve, seed 101, three configurations × four matched sizes × three folds.
- Original RF is the frozen 500-tree baseline. Depth-only variants change maximum depth and nothing else. Fully optimized RF uses 600 trees, depth 10, min_samples_split 11, min_samples_leaf 1, max_features 0.5.
- All five input CSVs match the frozen repository Git blob hashes. See protocol.json. The current environment is scikit-learn 1.8.0; the original notebook used 1.6.1. The original curve is closely reproduced (maximum validation difference 0.37 percentage points), not bit-identical.
- Full-fold class coverage is complete; run overlap and outer test row overlap are zero. F1 is on the 0–1 scale. Seed SD is calculated across the three per-seed fold means; curve SD is population SD across the three folds. Seeds/folds overlap, so SD is descriptive, not a confidence interval.
- Depth-only constraints do not materially improve validation F1. Depth 3 worsens Valve validation despite reducing its gap. The fully optimized configuration improves Valve internal validation from 42.22% to 57.57% and reduces the training–validation gap from 57.78 to 42.39 pp. Accumulator validation decreases from 77.11% to 73.61%. This supports mitigation for Valve, not elimination of overfitting or a universal benefit of tuning.
- The optimized configuration was previously selected on common development rows. Some may overlap the diagnostic validation folds. This retrospective analysis is not independent confirmation. Existing matched held-out comparisons are separate evidence.

## Figures

![Depth sensitivity](rf_depth_sensitivity.svg)

![Matched learning curves](rf_valve_comparative_learning_curve.svg)

CSV summaries are direct numerical experiment outputs; fold tables retain ten decimal places. SVGs are generated from the summary data. See the reproducibility protocol for the source inputs and configuration. No outer test predictions are newly generated.
