# Project plan — SSD failure prediction from fleet SMART telemetry

*Format of a semiconductor-AI intern project: problem → approach → timeline → risks. Written as the plan,
with the outcome of each risk noted after the project ran.*

## 1. Problem statement
Data-center SSDs fail rarely (≈ 0.5–5% per drive model over two years) but each failure costs data
rebuild time, service risk and a replacement. Operators want a **short list of drives to act on**:
- **high precision** — every alarm costs an engineer's time or an unnecessary replacement;
- **useful recall** — catch a meaningful share of failures;
- **enough warning** — at least the time needed to move data off the drive;
- **explanations** — why a drive was flagged, in terms an engineer can check.

Success criteria: reproduce the published result (Alibaba / DSN'21 WEFR) on the public data within a few
points where the data allows; measure lead time honestly; deliver a one-command monthly process.

## 2. Data
Alibaba public daily SMART dataset (Tianchi 95044): 2018-01-01 → 2019-12-31, 273M daily rows,
475K drives, 6 drive models from 3 vendors (MLC: MA1/MA2/MB1/MB2, TLC: MC1/MC2), 16.3K failure tickets.

## 3. Approach
| Stage | Choice | Why |
|---|---|---|
| Label | fails within 30 days; rows after failure dropped | paper setting; post-failure rows leak the answer |
| Split | **by time** (paper protocol: test Sep/Oct/Nov 2019, retrain per month, 8:2 train/valid, 30-day purge gaps) and **by drive** for healthy drives (held-out pool) | limit future information (training-set construction still uses the full period), no memorised drives |
| Sampling | all failed drives + 12,000 healthy per model, re-weighted to the fleet | 273M rows do not fit in 16 GB RAM |
| Features | raw + normalised SMART, 1/7/30-day changes, 7-day max jump | NAND error counters *accelerate* before failure |
| Selection | WEFR rank aggregation (Pearson, Spearman, RF, XGBoost), top 30 | paper method |
| Models | LR → Random Forest (paper) → XGBoost / LightGBM, one per drive model | vendors report SMART differently |
| Metric | drive-level first-alarm precision / recall / F0.5, false alarms per month | what operators act on; never accuracy |
| Explain | SHAP per drive; k-means on SHAP vectors of failed drives | failure modes, engineer-checkable reasons |
| Deliver | `python run.py --month YYYY-MM` → whole-fleet scores + HTML report | automation, reduce manual work |

## 4. Timeline (as run)
| Week | Plan | Outcome |
|---|---|---|
| 0 | warm-up on UCI SECOM | random vs. time split: ROC-AUC 0.735 vs 0.657 → time split is mandatory |
| 1 | repo, data download, EDA, labels | 273M rows → partitioned Parquet; EDA in `reports/eda` |
| 2 | features, WEFR, 4 models, paper comparison | MB1 matches the paper; other models limited by SMART visibility |
| 3 | lead-time analysis, SHAP failure modes | 1-day warning, not 30; MC1 2019 surge = early wear-out mode |
| 4 | one-command monthly report, readout | whole-fleet scoring exposed a drive-identity leak → fixed |

## 5. Risks and what happened
| Risk | Mitigation planned | What happened |
|---|---|---|
| Data access (Tianchi account, 9 GB) | download once, resumable conversion | worked; conversion is resumable via a manifest |
| Memory (273M rows, 16 GB RAM) | sample drives not rows, chunked features | worked; full-fleet scoring chunked by 20K drives |
| Leakage through time | time split, purge gaps, drop post-failure rows | in place from Week 2 |
| **Leakage through drive identity** | *not foreseen* | found in Week 4: healthy test drives had been trained on; false alarms under-counted ~3.5× → held-out healthy pool |
| Thresholds not transferring between months | choose on validation only | precision-first threshold at the curve edge failed (35%) → stricter ALARM rule |
| Results below the paper | document why | explained by "SMART visibility" per drive model (Week 2) |
| Ticket labels ≠ physical failure | interpret carefully | lead time showed tickets often follow the very SMART burst the model detects |
