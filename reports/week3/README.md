# Week 3 — Lead time and SHAP failure-mode discovery

Reproduce (after Week 2):
```
python -m src.leadtime   # innovation 1 -> leadtime_summary.csv, figures/leadtime_<model>.png
python -m src.explain    # innovation 2 -> failure_modes_<model>.csv, failure_modes_summary.json, figures/
```

## Innovation 1 — "How early can we trust the alarm?"
Alarms exactly as deployed in Week 2: Random Forest, one model per test month, threshold chosen on
validation. Only drives failing 2019-10-01 … 11-30 are used, so each has its full 30-day run-up in the test period.

| Drive model | Failing drives | Alarmed in time (≤30 d before) | Median lead | Caught with ≥ 3 days warning | Precision (fails ≤ 30 d) | Precision (fails ≤ 90 d) |
|---|---|---|---|---|---|---|
| **MB1** | 167 | 113 (68%) | **1 day** | **1.2%** | 87% | 88% |
| MB2 | 34 | 6 | 1.5 days | 5.9% | 3% | 3% |
| MA2 | 23 | 8 (+4 alarmed > 30 d early) | 18 days | 30% | 0.1% | 0.2% |
| MC1 | 1,857 | 26 (+17 too early) | 11.5 days | 1.0% | 3% | 7% |
| MC2 | 75 | 2 | 1 day | 0% | 2% | 2% |

![MB1 lead time](figures/leadtime_MB1.png)

**Finding: in this data SMART gives a 1-day warning, not a 30-day one.** On the day before failure, 64% of
failing MB1 drives show a simultaneous jump in reallocated sectors (5), unused reserved blocks (180) and
runtime bad blocks (183); two days before, 0.5% do; healthy drives: 0%. The score (right panel) is flat
for 90 days and spikes on the last day. A burst of bad blocks appears and the trouble ticket follows the
next day — the ticket is probably *triggered* by that burst.
- So MB1's 73–82% precision (Weeks 2/4) is excellent **detection** of a failure that has started, not
  **prediction** weeks ahead. Still useful: with replicated storage, 24 h is enough to drain a drive
  before it dies, and 73% precision (drive-months, whole fleet) means few needless replacements.
- Accepting a longer horizon barely raises precision (MB1 87% → 88%; MC1 3% → 7%): most false alarms
  are not "early true alarms" but drives that never fail.
- A 30-day-ahead claim on this data would be misleading; the honest headline is "1-day detection at
  73% precision for MB1".

## Innovation 2 — Failure modes from SHAP vectors
For every failed drive: SHAP vector of a descriptive LightGBM (whole period, WEFR top-30 features) at
its last log before failure → k-means, k chosen by silhouette. Mode 0 = highest typical score.

![MC1 failure modes](figures/failure_modes_MC1.png)

| Drive model (flash) | Mode | Drives | What drives it (top SHAP) | When | Reading |
|---|---|---|---|---|---|
| **MC1** (TLC) | 0 | 1,119 (11%) | reserved blocks ↓, uncorrectable errors ↑ | 2018 H1 | **media errors**: bad blocks consume spares |
| | 1 | 1,357 (13%) | **offline uncorrectable** errors, reserved blocks | **Nov-2018 & May-2019 bursts** | read-failure burst → batch / firmware suspect |
| | 2 | **7,018 (67%)** | **erase count** (level and 7/30-day growth) | **the 2019 surge** | **accelerated wear** (see below) |
| | 3 | 963 (9%) | nothing | spread out | **silent**: SMART does not see it |
| **MB1** (MLC) | 0 | 1,412 (78%) | reallocated sectors, unused reserved blocks | 2018-05 burst + steady | **bad-block burst** (the 1-day signal) |
| | 1 | 393 (22%) | nothing | spread out | silent |
| **MB2** (MLC) | 0 | 110 (18%) | reallocated sectors, uncorrectable errors | | media errors |
| | 1 | 491 (82%) | workload (LBAs read, power cycles) only | | silent |
| **MA1** (MLC) | 0 | 187 (14%) | power-loss protection | 2018-08 | PLP / capacitor fault |
| | 1 | 978 (72%) | normalised erase count (wear) | 2018-08 | wear-out |
| | 2 | 199 (15%) | nothing | | silent |
| **MA2** (MLC) | 0–2 | 141 (16%) | power-loss protection; media wear-out indicator; CRC errors | 2018-08/09, 2019-01 | PLP, wear-out, interface/cable |
| | 3 | 716 (84%) | weak (workload) | 2019-03 burst | mostly silent |
| **MC2** (TLC) | 0–2 | 703 (62%) | temperature + reallocated sectors; offline uncorrectable; temperature + age | 2018-09/11 | **heat-related** media errors; read-failure burst |
| | 3 | 296 (26%) | erase count growth | 2019 | accelerated wear |
| | 4 | 128 (11%) | nothing | | silent |

**Is MC1's "wear" mode really wear, or just age?** Age-matched check (Jul–Oct 2019, same power-on-hour
quartile): failing mode-2 drives have **1.2–5× the erase count** of healthy drives of the same age
(e.g. 197 vs 41, 369 vs 176; one-off check, not yet reproducible from a script). They were cycled harder. Yet their normalised wear is ~95 (100 = new):
they failed with **~95% of rated endurance left**. That is not end-of-life wear-out; it points to
**early wear-out under heavy program/erase cycling** in a TLC population — exactly the kind of
early-life NAND reliability question a device team would investigate (cell endurance distribution,
write amplification, firmware wear-levelling).

## What this means
1. **Failure modes explain the Week-2 precision ceiling.** Modes driven by media-error counters
   (MB1 mode 0, MC1 modes 0–1) are detectable; "silent" and "wear" modes are not separable from healthy
   drives at high precision, because many healthy drives are also heavily cycled.
2. **Bursts have a signature.** MC1's Nov-2018 burst is almost all offline-uncorrectable errors; its 2019
   surge is mostly accelerated wear (81% of failures from May 2019, but 43% in May itself). A per-mode monthly count (right panel) is an early-warning
   dashboard for batch problems — arguably more useful to engineers than per-drive alarms.
3. **Different vendors fail differently**: power-loss protection (vendor A), bad-block bursts (vendor B),
   wear / offline errors / heat (vendor C). One model for all would blur this.

## Limitations
- The descriptive model is fit on the whole period (fine for explanation, not a performance number).
- SHAP is taken at the last log before failure — the moment of maximum signal; earlier days are weaker.
- k-means on SHAP is a heuristic; silhouette 0.41–0.74. Mode names are my interpretation of the top
  SHAP features and vendor-specific SMART meanings can differ.
- The lead-time sample is small for MA2/MB2/MC2 (23–75 drives); MA2's longer leads rest on 8 drives at
  ~0% precision, so they are not usable warnings.
- Numbers are from the final run (12,000 healthy drives per model, half held out); the first run gave the
  same picture.
