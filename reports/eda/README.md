# Week 1 EDA — Alibaba daily SMART SSD dataset (Tianchi 95044, DSN'21)

Reproduce: `python -m src.load` (≈25 min, 82 GB CSV streamed → 7.4 GB Parquet) then `python -m src.eda` (≈10 min).
Machine-readable outputs in this folder: `eda_summary.json`, `per_model_summary.csv`,
`failures_by_month.csv`, `column_missing_by_model.csv`, `daily_drive_counts.csv`.

## Size
| | |
|---|---|
| Daily SMART records | 273,112,284 |
| Drives (model, disk_id) | 475,056 |
| Failed drives (first ticket) | 16,305 — every one has SMART logs |
| Period | 2018-01-01 → 2019-12-31; 716 of 730 days present |
| Missing days | 2018-11-09..12, 2019-06-13, 2019-11-09..12, 2019-12-08..12 |

## Per drive model
| Model | Drives | Drives/day (median) | Failed | 2-yr failure % | Failed w/ log ≤30 d before failure | Positive rows (30-day label) | Positive share of rows |
|---|---|---|---|---|---|---|---|
| MA1 | 39,962 | 28,661 | 1,370 | 3.4% | 1,361 (99%) | 34,818 | 0.17% |
| MA2 | 118,417 | 102,534 | 883 | 0.7% | 789 (89%) | 16,192 | 0.02% |
| MB1 | 44,401 | 38,380 | 1,807 | 4.1% | 1,803 (100%) | 50,512 | 0.19% |
| MB2 | 48,811 | 43,451 | 604 | 1.2% | 597 (99%) | 16,484 | 0.05% |
| MC1 | 199,662 | 170,368 | 10,510 | 5.3% | 10,415 (99%) | 294,278 | 0.26% |
| MC2 | 23,803 | 19,134 | 1,131 | 4.8% | 1,122 (99%) | 30,418 | 0.29% |

## Findings that shape the design
1. **The 30-day label is viable.** 99% of failed drives (89% for MA2) have SMART logs inside the 30 days
   before failure; the median gap between the last log and the failure is 0–2 days.
2. **Extreme imbalance:** only 0.02–0.29% of rows are positive → class weights / healthy-drive
   downsampling in training, and metrics at a fixed false-alarm rate. Accuracy would be ~99.8% for "never fails".
3. **Many drives keep logging after their failure ticket** (MA1: 1,308 of 1,370; 7,260 drives overall).
   A ticket does not mean the drive vanished (repaired, kept in service, or re-used). `src/label.py`
   drops every row after the first failure, otherwise the model would learn from post-failure data.
4. **Vendors report different SMART sets.** Of 102 SMART columns, 58–66 are completely empty for each
   model; only 7 attributes (14 columns) are populated for all six models: 5 (reallocated sectors),
   9 (power-on hours), 12 (power cycles), 184 (end-to-end errors), 187 (uncorrectable errors),
   197 (pending sectors), 199 (CRC errors). → features must be chosen **per model**, and a single
   cross-model model can only use the shared 7.
5. **Failures come in bursts and drift over time** (see `failures_by_month.csv`): MB1 May-2018 (395),
   MA1 Aug-2018 (473), MC1 Nov-2018 (521), MA2 Mar-2019 (307) are 3–10× the usual month — likely batch
   or correlated failures (the FAST'21 paper studies exactly this). MC1 rises from ~150/month (2018) to
   ~1,200/month (mid-2019) as the fleet ages; MA1 failures stop after June 2019.
   → time-based split is essential, results must be reported per model, and a test window that
   contains a burst will look very different from one that does not.
6. **Gaps in days** (up to 5 in a row) → time-window features must use calendar dates, not "previous row".
7. **MC1 dominates** (42% of rows, 64% of failures). Pooled metrics would mostly describe MC1, so
   every result table is per model.
