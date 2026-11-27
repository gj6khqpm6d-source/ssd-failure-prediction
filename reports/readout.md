# Technical readout — SSD failure prediction on 475K Alibaba SSDs

*Short write-up to go with the 5-slide deck. Plan: [project_plan.md](project_plan.md). Details per stage:
[EDA](eda/README.md) · [reproduction](week2/README.md) · [lead time & failure modes](week3/README.md) ·
[monthly automation](monthly/README.md).*

## 1. Problem
SSD failures are rare (0.02–0.29% of daily records are within 30 days of a failure) but costly. An
operator needs a short, trustworthy list: **which drives to act on, how sure we are, how much warning
we have, and why each drive was flagged.** Accuracy is meaningless here ("always healthy" is > 99.7%
accurate), so everything is measured at the **drive level**: precision of alarms, recall of failing
drives, false alarms per month, and lead time.

## 2. Method
- **Data**: Alibaba daily SMART (DSN'21), 2018–2019, 273M rows, 475K drives, 6 drive models, 3 vendors.
- **Label**: fails within 30 days; records after failure removed (they leak the answer).
- **Features**: raw + normalised SMART, 1/7/30-day changes, 7-day largest jump — NAND error counters
  *accelerate* before failure, so change matters more than level.
- **Selection / model**: WEFR rank aggregation (top 30) → Random Forest (paper settings); LR, XGBoost,
  LightGBM compared. One model per drive model, because vendors report SMART differently.
- **Validation**: strictly by time (train on the past, purge 30 days, test each of Sep/Oct/Nov 2019 with a
  retrained model); healthy drives also split by drive (held-out pool).
- **Explain**: SHAP per drive; k-means on SHAP vectors of failed drives → failure modes.
- **Automate**: `python run.py --month YYYY-MM` → whole-fleet scores, ALARM / WATCH list with reasons,
  HTML report, and an exact check against real failures when the outcome is known.

## 3. Results
| Drive model | Exact precision / recall (whole fleet, drive-months) | Paper |
|---|---|---|
| **MB1** | **73% / 32%**, ~20 false alarms per month in ~41K drives | 75% / 34% |
| MA1 (Apr–May 2019) | 56% / 24% | 63% / 37% |
| MC1 | 20% / 0.2% | 49% / 18% |
| MB2, MA2, MC2 | no alarms (no reliable threshold) | 52–85% / 19–32% |

Counts are summed over three monthly tests, so a drive can appear in two months. Counting each MB1 drive once:
83% precision (161 of 194) and 46% recall (162 of 354); see `python -m src.drive_counts`.

**Why only some drive models work — "SMART visibility".** Share of drives whose NAND error counters
changed in the 30 days before: MB1 49% of failing vs 0.2% of healthy drives; MB2 21% vs 0.8%; MA2 15% vs
0.9%; MC2 7% vs 0.7%; MC1 5% vs 4%. Precision is bounded by this, not by the classifier — five ideas to
raise MC2 precision (fewer static features, regularisation, smoothing, retraining, re-weighting) did not
move it, and adding the paper's 3/7-day window statistics left every weak model far below 50% (MB2 3% → 8%,
MC2 2% → 1%; `week2/experiment_window.csv`).

**Lead time (innovation 1).** MB1's alarms fire **1 day** before the failure ticket (median); only 1.2%
of failures are caught ≥ 3 days ahead (167 drives failing Oct–Nov 2019, sampled run). On the last day, 64% of failing MB1 drives show a simultaneous
jump in reallocated sectors, reserved blocks and runtime bad blocks (healthy drives: 0%). This is
excellent *detection* of a failure in progress — enough to drain a replicated drive — not a 30-day forecast.

**Failure modes (innovation 2).** SHAP clusters are vendor-specific: bad-block bursts (MB1, 78%),
power-loss-protection faults and wear (vendor A), offline-uncorrectable bursts, heat-related media errors
and wear (vendor C). **MC1's 2019 failure surge is mostly one mode** (81% of failures from May 2019; 67% over
both years): drives with 1.2–5× the erase count of healthy drives of the same age (one-off check, not yet
scripted), failing with ~95% of rated endurance left, which suggests early wear-out under heavy
program/erase cycling in TLC NAND. Its Nov-2018 burst is almost all offline-uncorrectable errors (batch /
firmware suspect). A per-mode monthly count is a dashboard for batch problems.

**Automation (innovation 3).** ~5 minutes per month for ~400K drives on a laptop. Two things only the
whole-fleet run revealed: (1) sampled precision estimates were optimistic (false alarms sit in the top
0.1% of scores and cluster on a few chronic drives; *not* memorisation — tested with held-out drives);
(2) the "lowest threshold with ≥ 50% precision" rule did not transfer between months, so ALARM now also
requires the best-F0.5 threshold.

## 4. Recommendations
1. **Deploy for MB1-like populations as a 1-day detector**: ALARM = drain and replace today (73% right by drive-month).
2. **Do not alarm on MC1/MC2/MB2/MA2 from SMART alone**; add controller/firmware logs, latency (fail-slow)
   or workload data. Measure "SMART visibility" first — it predicts where prediction can work before any model.
3. **Use failure modes for engineering, not just alarms**: track per-mode counts monthly; investigate MC1's
   wear mode (endurance distribution, write amplification, wear-levelling) and offline-error bursts (batch).
4. **Evaluate rare alarms on the whole population**; keep a "chronic false alarm" inspect-then-suppress list.

## 5. Limitations
Training-set construction (healthy pool, failed-drive history, column choice) uses full-period information,
and the ALARM rule was tightened after seeing Nov 2019; neither effect is measured.
Drive-level field SMART, not die/block test data; anonymised vendors (attribute meanings are
interpretations); failure tickets ≠ physical failure analysis; thresholds set on sampled validation data.

## 6. Link to NAND device engineering
The same workflow — time-honest validation, precision-first alerting, SHAP explanations, unsupervised
mode discovery, one-command reporting — transfers to die/block-level characterisation data: predicting
early-life endurance failures from test-time measurements, clustering failure signatures, and automating
the monthly reliability readout.

---

## CV bullet
> Reproduced Alibaba/DSN'21 (WEFR) SSD failure prediction on 475K SSDs (273M daily SMART records, 2 years)
> with Random Forest/XGBoost and strict time-based validation, reaching **73% precision at 32% recall**
> (paper: 75% / 34%) on exact whole-fleet evaluation; showed via lead-time analysis that SMART gives a
> 1-day (not 30-day) warning; discovered **4 failure modes** in a TLC drive model with SHAP clustering,
> including an early wear-out mode behind 67% of its failures; automated a one-command monthly pipeline
> that scores ~400K drives in 5 minutes and generates an explained HTML alert report; built a daily
> report agent in which code picks each drive's suggestion and cites every number while an LLM writes the
> explanations, guarded by a checker that blocked **414 / 414** planted mistakes, with **0 wrong numbers**
> among 236 independently verified across 24 report days.

Short version: *SSD failure prediction on 475K drives — 73% precision / 32% recall (paper 75/34), SHAP
failure-mode discovery (early TLC wear-out), one-command monthly reporting, guarded LLM report agent
(0 wrong numbers, 414/414 planted mistakes blocked).*

Before using the agent numbers: they come from the evaluation with the fixed-template writer (the checker and
the number pipeline are the same for the LLM). Run `python -m src.agent.eval_summary --writer model` to get the
LLM's own numbers, or say "measured on the template baseline" if asked.

## Interview story (≈ 2 minutes)
1. **Problem** — SSD failures are rare and expensive; operators need a short list they can trust.
   Accuracy is useless at 0.2% positives, so I measured drive-level precision, recall and lead time.
2. **Data challenges** — 273M rows on a 16 GB laptop (streamed to Parquet, sampled drives not rows);
   missing days; vendors reporting different SMART; leakage through time (strict monthly retraining with
   30-day purge gaps).
3. **Reproduction** — on MB1 I match the paper (73% / 32% vs 75% / 34%). On other models I don't — and I
   showed why: only 5–21% of their failures move any NAND error counter beforehand, so no classifier can
   be precise. My system stays silent there instead of flooding engineers.
4. **Innovation 1, lead time** — the honest finding is a 1-day warning: a burst of bad blocks appears and
   the ticket follows. Useful for draining a drive, but not the 30-day forecast the label suggests.
5. **Innovation 2, failure modes** — clustering SHAP vectors found that one TLC model's failure surge was
   mostly one early wear-out pattern: drives cycled harder than same-age peers, failing with 95% of
   rated endurance left.
6. **Innovation 3, automation** — one command scores the whole fleet and writes the report. Scoring every
   drive exposed that my sampled precision was optimistic, so I corrected my own headline.
7. **Link to Micron** — with die/block-level test data, the same approach applies to early-life NAND
   reliability: predict endurance failures from characterisation data, cluster failure signatures, and
   automate the analysis engineers do by hand.
