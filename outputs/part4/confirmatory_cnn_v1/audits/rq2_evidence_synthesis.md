# RQ2 — Mechanisms behind evaluation-protocol sensitivity

- **Neighbor availability:** In internal validation, 69.1% of random-split nearest training neighbors belonged to the same derived run, compared with 0% under run separation (by construction). Nearest neighbors within five cycles occurred in 53.1% versus 9.8% of validation examples. This demonstrates increased access to nearby/same-run observations, **not proven memorization**.
- **Temperature features:** Removing temperature features changed run-separated RF validation Macro F1 by +2.85 percentage points for Valve and -3.62 points for Accumulator. The mixed pattern does not support a universal acquisition-time temperature shortcut.
- **Temporal exclusion, size-matched control:** Embargo-minus-control Macro F1 differences were -1.48 points for Valve and -1.33 points for Accumulator. These provide limited additional evidence consistent with local dependence under the tested validation protocol; they do not isolate a single causal mechanism.
- **Near/far correctness:** Descriptive associations depend on fault target and split. They can reflect operating-condition or class-composition differences.

**Answer:** Random splitting exposes models to more observations from the same run and nearby acquisition cycles. Some controlled evidence is consistent with local dependence, especially for Valve and Accumulator. The evidence does not conclusively establish memorization, and temperature-related shortcuts are not a universal explanation.

**Scope:** The mechanistic analyses use Part 3 internal-development Random Forest diagnostics. They are not tests of CNN V1, MiniRocket, or XGBoost shortcut reliance. No new hyperparameter tuning or training was performed here.
