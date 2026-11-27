# Week 4 — One-command monthly fleet report (innovation 3)

```
python run.py --month 2019-11        # ~5 min on a laptop (16 cores), all 6 drive models
python run.py --month 2019-12 --models MB1 --retrain
```
Each run writes `reports/monthly/<month>/`:

| File | What it is | Who uses it |
|---|---|---|
| `report.html` | self-contained report: headline numbers, per-model table, figures, alert list with reasons | engineers / managers |
| `alerts.csv` | every flagged drive: level, first alert day, max score, top-3 SHAP reasons | the work list (replace / drain) |
| `scored_drives.csv` | every drive in the fleet with its max score and level (~400K rows) | dashboards, follow-up analysis |
| `backfill.csv` | alerted + failing drives with the real outcome (only when known) | measuring the system |
| `summary.json` | thresholds, selected features, validation promise, backfill metrics | audit / reproducibility |

## What happens inside (rows, labels and features are time-separated)
*Caveat:* the healthy pool, the failed-drive history kept (last 120 days) and the SMART columns used were chosen
from the whole 2018–2019 period, so training-set construction is not strictly free of future information.

1. **Train** per drive model on data **before** the month (Week-2 protocol: 8:2 train/validation by day,
   30-day purge gaps, WEFR top-30, Random Forest 100 trees / depth 13). Cached in `models/<month>/`.
2. **Two alert levels**, thresholds chosen on validation:
   - **ALARM** ("pull / drain the drive"): ≥ 50% drive-level precision on validation **and** no looser
     than the best-F0.5 threshold. A drive model where no threshold reaches 50% gets **no ALARMs**.
   - **WATCH** ("check it, move data off first"): ≥ 20% precision on validation.
3. **Score every drive** that logged in the month (not just the 6,000-drive training sample): read the
   month + 36 days of look-back, build the same window features in chunks of 20,000 drives.
4. **Explain** each flagged drive: Random Forest SHAP on its first alert day → top 3 reasons in words,
   e.g. *"reallocated sectors (raw, 5) = 2; runtime bad blocks (raw, 183) = 2"*.
5. **Backfill check** when the 30 days after the month are in the data (Sep–Nov 2019): every alert is
   compared with the real failure tickets. Because the whole fleet is scored, these numbers are **exact**.

## Results — whole fleet, exact (every alert checked against the real failure tickets)
Sep–Nov 2019 (the Week-2 test months):

| Drive model | Failing drive-months | ALARMs (Sep / Oct / Nov) | ALARM precision | ALARM recall | Median warning | Paper P / R |
|---|---|---|---|---|---|---|
| **MB1** | 512 | 226 (62 / 59 / 105) | **73%** (71 / 80 / 70%) | **32%** | 1 day | 75% / 34% |
| MC1 | 5,264 | 55 (17 / 0 / 38) | 20% | 0.2% | 1–13 days | 49% / 18% |
| MA1 | 3 | 0 | — | — | — | 63% / 37% |
| MA2, MB2, MC2 | 62 / 111 / 219 | 0 | — | 0% | — | 57–85% / 19–32% |

MA1 on an earlier window (its failures stopped after June 2019), `--models MA1 --month 2019-04/05/06`:

| Month | Failing drives (that month) | ALARMs | Precision | Recall |
|---|---|---|---|---|
| 2019-04 | 82 | 30 | 60% | 22% |
| 2019-05 | 49 | 27 | 52% | 29% |
| 2019-06 | 11 | 18 | 6% | 9% |
| **pooled** | 142 | 75 | **44%** (Apr–May: 56%) | **23%** |

- **These are drive-months**: a drive can fail or alarm in two monthly tests. Counting each MB1 drive once
  (`python -m src.drive_counts` → `drive_counts.csv`): 354 failing drives, 194 alarmed, **83% precision
  (161 / 194), 46% recall (162 / 354)**. Monthly recall is lower because a drive failing early next month
  already counts as failing this month, while the signal usually appears only one day before.
- **MB1 reproduces the paper on exact whole-fleet numbers**: 73% vs 75% precision, 32% vs 34% recall.
  That is ~75 ALARMs a month in a fleet of ~41,000 drives, ~20 of them false (0.05% of healthy drives).
- **MA1** works where it has failures to learn from (Apr–May 56% / 24%); in June its failures dried up
  (11) and the alarms became mostly false — a reminder that thresholds age when the failure mix changes.
- Other drive models: validation shows SMART does not separate their failures (Week 2), so the system stays
  silent (or WATCH only) instead of raising thousands of false alarms — the intended behaviour.

## Two honest findings that only the whole-fleet run could show
**1. Sampled precision estimates are noisy in exactly the place that matters.** Week 2 estimated false
alarms on a sample of healthy drives (re-weighted to the fleet). Scoring every drive showed the sample
under-counted them (first run: MB1 84.5% sampled vs 65% exact). Investigation:
- First hypothesis — the model memorises the healthy drives it trained on. **Tested and rejected**: after
  splitting the sample into train-only and held-out drives (`sample.holdout_healthy_frac`), held-out
  drives get false ALARMs as rarely as trained-on ones (MB1: 1 of 17,207 vs 5 of 17,168 drive-months),
  and the score distributions of trained / held-out / never-sampled drives are identical up to the
  99th percentile.
- Real cause: the ALARM threshold sits in the **top 0.1% of scores**, and false alarms there are
  **clustered on a few chronic drives** — 7 healthy MB1 drives raised an ALARM in all three months, 14 in
  two. 59 false ALARM-months come from only 31 drives. A 6–12K-drive sample contains a handful of them or
  none, so its estimate swings widely.
- Lesson: **evaluate rare-event alarms on the whole population** (cheap here: ~5 min per month) and
  report the sampled estimate only as a guide. Engineering by-product: the chronic drives are a natural
  "inspect once, then suppress" list.

**2. "Lowest threshold with ≥ 50% precision on validation" did not transfer.** It sits right at the edge
of the validation curve; on MB1 Nov 2019 (first run) it gave 35% precision (73 true / 133 false alarms) where
the best-F0.5 threshold gave 58% (72 / 53) for the same recall. The ALARM rule therefore takes the
stricter of the two. *Disclosure:* this was noticed on a test month (Nov); the Week-2 results show the same
pattern in Sep (43 / 1 vs 46 / 16, weighted) and Oct (51 / 7 vs 54 / 48), but Sep and Oct are also test
months, so this is support, not a clean holdout.

## Limitations
- Validation precision comes from the (held-out) sample, so it is noisy: MB1 promised 83–91%,
  delivered 70–80%.
- Warning time is short (Week 3): ALARM means "failing now", not a 30-day forecast.
- One Random Forest per drive model per month, no hyper-parameter search.
