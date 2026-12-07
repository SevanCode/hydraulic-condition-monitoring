# Part 7 — Random Forest Overfitting Analysis

## Objective
Investigate whether the original Random Forest generalization problems can be explained by unlimited maximum tree depth, and whether the selected hyperparameters reduce the training-validation gap.

## Experimental design
- Two targets: valve and accumulator.
- Three outer seeds: 101, 202 and 303.
- Three-fold GroupKFold using operating run IDs.
- Seven Random Forest configurations.
- 126 complexity experiment results.
- 36 comparative learning-curve results.
- 36 development-overlap comparisons using saved predictions.
- No outer test observations used for fitting.
- Original main results preserved.

## Software
- Python: 3.13.16
- Scikit-learn: 1.6.1
- NumPy: 2.4.6
- Pandas: 2.2.3

## Experimental results
| Target | Configuration | Training F1 (%) | Validation F1 (%) | Gap (pp) |
|---|---|---:|---:|---:|
| accumulator | depth_10 | 99.98 | 76.90 | 23.08 |
| accumulator | depth_15 | 100.00 | 77.22 | 22.78 |
| accumulator | depth_20 | 100.00 | 77.13 | 22.87 |
| accumulator | depth_3 | 77.95 | 53.70 | 24.24 |
| accumulator | depth_5 | 95.22 | 70.31 | 24.91 |
| accumulator | optimized | 99.93 | 73.62 | 26.31 |
| accumulator | original | 100.00 | 77.13 | 22.87 |
| valve | depth_10 | 100.00 | 42.31 | 57.69 |
| valve | depth_15 | 100.00 | 42.13 | 57.87 |
| valve | depth_20 | 100.00 | 42.12 | 57.88 |
| valve | depth_3 | 67.01 | 34.80 | 32.21 |
| valve | depth_5 | 94.35 | 42.35 | 52.00 |
| valve | optimized | 99.96 | 57.57 | 42.39 |
| valve | original | 100.00 | 42.19 | 57.81 |

## Figures
![Maximum-depth sensitivity](rf_depth_sensitivity.png)

![Comparative learning curves](rf_valve_comparative_learning_curve.png)

## Reproducibility
Source repository commit: `32d1e576de6e8a4bc095f78f07a9ff825f025931`

The notebook records experimental procedures, predictions, scores, figures and integrity checks.

## Limitations
This is a retrospective diagnostic analysis. The selected configuration was obtained in an earlier study. A smaller training-validation gap alone does not establish improved generalization. The three outer seeds are not independent datasets. The analysis does not isolate the effects of all individual optimized hyperparameters.

Integrity checks passed: 22/22.
