Feature set chosen on validation: **all**  
Alarm threshold per model: set on validation so ≤10% of good runs are flagged.

| model | valid_pr_auc | test_pr_auc | test_roc_auc | test_recall | test_precision | test_false_alarm_rate | test_tp | test_fp | test_fn |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.030 | 0.087 | 0.640 | 0.000 | 0.000 | 0.037 | 0 | 11 | 17 |
| Random Forest | 0.061 | 0.070 | 0.524 | 0.176 | 0.054 | 0.178 | 3 | 53 | 14 |
| XGBoost | 0.043 | 0.082 | 0.626 | 0.118 | 0.069 | 0.091 | 2 | 27 | 15 |
| LightGBM | 0.039 | 0.068 | 0.594 | 0.059 | 0.028 | 0.118 | 1 | 35 | 16 |

**Random vs time-based evaluation (ROC-AUC):**

| model | random_5fold_roc_auc | time_forward_chain_roc_auc_mean | time_fold_min | time_fold_max |
|---|---|---|---|---|
| Logistic Regression | 0.663 | 0.617 | 0.51 | 0.83 |
| Random Forest | 0.735 | 0.657 | 0.56 | 0.81 |
| XGBoost | 0.7 | 0.609 | 0.5 | 0.79 |
| LightGBM | 0.698 | 0.676 | 0.57 | 0.81 |
