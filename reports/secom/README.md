# Week 0 warm-up — UCI SECOM (semiconductor fab process data)

Reproduce: `python -m src.warmup_secom` (config: `configs/secom.yaml`, seed 42, ~2 min on a laptop).
Generated files in this folder: `results.csv`, `results_table.md`, `random_vs_time_split.csv`,
`wefr_ranking_top40.csv`, `summary.json`, `figures/`.

## Data
1,567 wafer production runs (2008-07-19 → 2008-10-17), 590 anonymous in-line sensor readings,
104 fails (6.6%). 4.5% of readings missing. After cleaning (fit on training runs only):
24 sensors dropped as >50% missing, 122 dropped as constant → **444 sensors kept**.

| Split (by time) | Runs | Fails | Fail rate | Dates |
|---|---|---|---|---|
| Train | 940 | 76 | 8.1% | 07-19 → 09-20 |
| Validation | 313 | 11 | 3.5% | 09-20 → 10-02 |
| Test | 314 | 17 | 5.4% | 10-02 → 10-17 |

![fail rate drifts over time](figures/fail_rate_timeline.png)

## Results (test period, threshold set on validation for ≤10% false alarms)

| Model | PR-AUC | ROC-AUC | Recall | Precision | False-alarm rate | Caught / missed |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.087 | 0.640 | 0.00 | 0.00 | 3.7% | 0 / 17 |
| Random Forest | 0.070 | 0.524 | 0.18 | 0.05 | 17.8% | 3 / 14 |
| XGBoost | 0.082 | 0.626 | 0.12 | 0.07 | 9.1% | 2 / 15 |
| LightGBM | 0.068 | 0.594 | 0.06 | 0.03 | 11.8% | 1 / 16 |
| *Random guess* | *0.054* | *0.50* | | | | |

Model selected on validation PR-AUC: Random Forest, all 444 sensors. Its test ROC-AUC 95% bootstrap
interval is **0.38 – 0.67**, which includes 0.5 — **on this test window it is not reliably better than chance.**
WEFR top-40 selection did not help consistently (best test ROC-AUC 0.63 vs 0.64).

![PR curves](figures/pr_curves_test.png)

## The key finding: a random split flatters the score

| Model | ROC-AUC, random 5-fold | ROC-AUC, time-ordered (mean of 4 folds) | Time folds range |
|---|---|---|---|
| Logistic Regression | 0.663 | 0.617 | 0.51 – 0.83 |
| Random Forest | **0.735** | 0.657 | 0.56 – 0.81 |
| XGBoost | 0.700 | 0.609 | 0.50 – 0.79 |
| LightGBM | 0.698 | 0.676 | 0.57 – 0.81 |

Most SECOM tutorials shuffle the rows and report ~0.70–0.75. Evaluated the way a fab would actually use
the model — trained on the past, scoring the future — the same models drop by 0.02–0.09 ROC-AUC, and
individual months swing from chance (0.50) to useful (0.83). Two reasons:
1. **Drift.** The fail rate falls from ~20% in July to ~3% in late September (chart above): the process
   changed, so July's failure patterns are a weak guide to October's.
2. **Tiny positive counts.** 11 validation and 17 test failures: one extra caught wafer moves recall by
   6 points. That is why every number here carries a bootstrap interval.

## Explainability
Sensor **s60** dominates both the WEFR ranking (rank 1) and the Random Forest SHAP importance
(~4× the next sensor). On a real line this is the first thing to take to the process engineer: which
tool/step s60 measures, and whether it moved when the fail rate did.

![SHAP](figures/shap_top15.png)

## What carries over to the SSD project
- Time-based split + forward-chaining CV is **non-negotiable** — the warm-up shows a random split
  inflates ROC-AUC by up to ~0.08 even on 3 months of data. SSD data spans 2 years, so drift
  (firmware updates, new workloads) will matter more.
- Pick model and threshold on validation; touch test once; report intervals.
- Report recall *at a fixed false-alarm rate*, not accuracy (here: 93% accuracy = "predict pass always").
- SECOM is small (1.5K rows) and anonymous, so there is a ceiling on what any model can do. The SSD
  data (500K+ drives, daily history, named SMART attributes) allows lead-time features that SECOM
  cannot have — expect clearly better and more stable numbers there.

## Limitations
Single 3-month window; hyper-parameters set by hand (no tuning, to avoid overfitting 11 validation
fails); sensors are anonymous, so physical interpretation is impossible; no re-training on
train+validation before testing.
