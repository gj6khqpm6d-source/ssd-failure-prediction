# Week 2 — Reproducing WEFR SSD failure prediction (drive-level precision / recall)

Reproduce (features cached after the first run):
```
python -m src.train           # ~15 min: features, WEFR, 4 models x 6 drive models x 3 test months
python -m src.figures_week2   # SMART-visibility table + figures
python -m src.experiments --model MC2   # optional: the precision experiments below
```
Outputs here: `results_summary.csv` (pooled), `results_by_month.csv`, `pr_curve_<model>.csv`,
`wefr_ranking_<model>_<month>.csv`, `smart_visibility.csv`, `experiments_MC2.csv`, `figures/`.

## Setup (follows the paper, Xu et al. DSN'21 §V-A, with stricter leakage control)
| | Paper | This project |
|---|---|---|
| Test | last 3 months, one at a time, retrain each | **Sep, Oct, Nov 2019** one at a time, retrain each (Dec cannot be verified: data ends 12-31) |
| Train / validation | all earlier days, 8:2 by day | same + **30-day purge gap** before validation and before test |
| Label | fails within 30 days | same |
| Features | raw+normalized SMART, 3/7-day max/min/mean/std/range/WMA | raw+normalized SMART, 1/7/30-day changes, 7-day max jump (≈100–120 per model) |
| Selection | WEFR (rank aggregation + wear-out update) | WEFR rank aggregation (Pearson, Spearman, RF, XGBoost), top 30; no wear-out update |
| Model | Random Forest, 100 trees, depth 13 | same, plus LR / XGBoost / LightGBM |
| Metric | **drive level**, first alarm; precision at a fixed recall; F0.5 | same, with healthy drives weighted to the **whole fleet** |
| Data | Alibaba internal | public Tianchi release; all failed drives + 12,000 sampled healthy drives per model, **split by drive**: 6,000 train-only, 6,000 held out for validation/test |

## Results (3 test months pooled, drive level)

> **Read with Week 4:** precision here is *estimated* from a sample of healthy drives re-weighted to the
> fleet. Scoring the **whole fleet** (Week 4) gives the exact number: MB1 **73% precision at 32% recall**
> (paper 75% / 34%). The sample under-counts false alarms because they sit in the top 0.1% of scores and
> cluster on a few chronic drives — sampling noise, not memorisation (tested with held-out drives).
> Details: [reports/monthly/README.md](../monthly/README.md).
Threshold chosen on **validation**, frozen for test (what you could actually deploy):

| Drive model | Failing drive-months in test | Best algorithm (by test F0.5, so optimistic) | Precision | Recall | F0.5 | Paper P / R |
|---|---|---|---|---|---|---|
| **MB1** | 512 | Random Forest | **81.5%** | **32.2%** | **0.62** | 75% / 34% |
| MB2 | 111 | Logistic Regression | 4.1% | 10.8% | 0.05 | 85% / 32% |
| MA2 | 62 | Logistic Regression | 0.3% | 19.4% | 0.00 | 57% / 32% |
| MC1 | 5,264 | Random Forest | 4.3% | 0.9% | 0.03 | 49% / 18% |
| MC2 | 219 | Random Forest | 1.6% | 1.4% | 0.02 | 52% / 19% |
| MA1 | 3 | — | not meaningful: MA1 failures stopped after June 2019 (Apr–Jun 2019 in Week 4: 44% / 23%) | | | 63% / 37% |

**Precision-first policy** (lowest threshold reaching ≥ 50% precision on validation):
MB1 Random Forest keeps **50% precision at 34% recall, ~57 false alarms/month** in a fleet of ~41K drives.
For the other models (except a sliver of MC1) no threshold reaches 50% on validation, so the policy correctly **raises no alarms**
instead of thousands of false ones.

![Drive-level PR curves](figures/pr_curves_drive_level.png)

## Why only MB1 reproduces the paper: failures must be visible in SMART first
Share of drives whose NAND error counters (reallocated sectors, program/erase fails, reserved blocks,
uncorrectable / pending / offline errors, CRC) **changed in the 30 days before** — failing drives vs
healthy drives, same test months:

![SMART visibility](figures/smart_visibility.png)

- **MB1**: 49% of failing drives show it vs 0.25% of healthy ones → a strong, clean signal → 73% (exact) to 82% (sampled) precision.
- **MB2 / MA2**: 21% / 15% vs ~1% — a small high-precision corner may exist, but the validation months do
  not find it reliably, so no threshold transfers.
- **MC1**: 5% of failing vs **4%** of healthy drives — its late-2019 failures are **silent** (no media-error
  precursor), and they arrive as a burst (3,551 drives in 3 months vs ~150/month in 2018). No SMART model can
  separate them at high precision. **MC2**: 7% vs 0.7%.

The paper reports uncorrectable errors (SMART 187) as MC2's dominant feature (importance 0.66); in our
test months only 0.7% of failing MC2 drives have any. So either the public release differs from the paper's
internal data, or the failure mix of late 2019 differs from the paper's evaluation. Either way, the
limit is the information in SMART, not the classifier.

## What was tried to raise precision (MC2, `experiments_MC2.csv`) — none helped meaningfully
| Idea (diagnosed problem) | Effect |
|---|---|
| Drop absolute "fingerprint" levels: temperature, power-on hours, total writes (memorisation, drift) | test ROC-AUC 0.72 → 0.73, precision unchanged |
| Regularised LightGBM (min 500 rows/leaf) (memorisation: train AUC 0.99 vs test 0.68) | test ROC-AUC → 0.78, precision unchanged |
| Alarm smoothing: 3-day mean / 2 consecutive days (one-off spikes) | ≤ +0.1 pt |
| Retrain on train+validation (staleness) | +0.4 pt (1.3% best) |
| Paper-like test set: healthy drives NOT re-weighted to the fleet | 4.5% — so test-set sampling does not explain the gap either |

## The paper's window statistics (Week 4, `python -m src.experiment_window` → `experiment_window.csv`)
Added the paper's 3/7-day mean / std / min / max / range / weighted moving average for every NAND error
counter, same protocol (held-out healthy drives, threshold on validation), Random Forest:

| Drive model | Current features: P / R | + window statistics: P / R | Window features in WEFR top-30 |
|---|---|---|---|
| MB2 | 2.9% / 13.5% | 7.7% / 12.6% | 18–19 |
| MC2 | 1.6% / 1.4% | 0.5% / 0.9% | 13–14 |
| MB1 | 81.5% / 32.2% | 76.6% / 32.4% | 9 |

WEFR selects them readily, but they do not make any drive model usable (no threshold reaches 50%
precision on validation for MB2 / MC2 either way) and slightly hurt MB1. Not adopted. This supports the
visibility explanation: the missing precision is information SMART does not contain, not a feature-
engineering gap.

## Mean rank vs Reciprocal Rank Fusion (`python -m src.experiment_rrf` → `experiment_rrf.csv`)
WEFR combines the four rankings by **mean rank** (every step down a list costs the same). **Reciprocal
Rank Fusion** (RRF, from information retrieval / RAG: score = Σ 1/(k + rank)) makes steps near the top
count more, so one method ranking a feature badly hurts it less. Same per-method ranks, same protocol,
only the combination rule changes; best-F0.5 threshold on validation, 3 months pooled:

| Drive model | Algorithm | Mean rank P / R | RRF k=60 P / R | RRF k=10 P / R | Top-30 overlap with mean rank (k=60 / k=10) |
|---|---|---|---|---|---|
| **MB1** | Random Forest | **81.5% / 32.2%** | 78.2% / 31.2% | 81.1% / 31.4% | 26–28 / 25–26 |
| MB1 | Logistic Regression | 39.4% / 29.5% | 41.8% / 28.1% | 42.7% / 27.2% | |
| MB2 | Random Forest | 2.9% / 13.5% | 1.8% / 15.3% | 2.6% / 15.3% | 26–27 / 23–25 |
| MA2 | Random Forest | 0.1% / 21.0% | 0.3% / 16.1% | 0.1% / 21.0% | 27–29 / 25–27 |
| MC2 | Random Forest | 1.6% / 1.4% | 0.7% / 1.4% | 1.0% / 1.4% | 27–29 / 25–26 |
| MC1 | Random Forest | 4.2% / 1.0% | 2.5% / 1.8% | 5.5% / 2.4% | 27–28 / 24–26 |

- **No meaningful difference.** RRF swaps 2–7 of the 30 features, always near the bottom of the list;
  the features that carry the signal are ranked high by every method. On MB1 the gap between rules is
  about **one false-alarm drive** (each held-out healthy drive stands for ~7 fleet drives), i.e. noise.
- With the precision-first rule (≥ 50% on validation), no rule makes MB2 / MA2 / MC2 alarm at all.
- RRF's robustness cuts both ways: it protects a feature from one method's blind spot (Pearson and
  outliers) but also promotes features one biased method loves (with k = 10 it adds power-cycle /
  power-on-hour features that RF importance over-rates). Mean rank is kept.
- Mean-rank / Random Forest reproduces the Week-2 numbers exactly (81.5% / 32.2%), a check that the
  experiment uses the same protocol.

## Honest conclusions
1. The pipeline reproduces the paper **where the data carries the signal** (MB1: 81.5% sampled / 73% exact
   whole-fleet vs the paper's 75% precision, at ~32% recall).
2. Drive-level precision is bounded by **how many failures announce themselves in SMART**. Measuring that
   per drive model (the visibility chart) predicts where prediction will work before training any model.
3. With whole-fleet false alarms and strict time-based validation, MC1/MC2/MA2/MB2 stay far below the
   paper. The right operational answer there is "no alarm" (precision-first) or other data sources
   (firmware/controller logs, iostat latency — the ATC'22 fail-slow data).
4. Silent MC1 failures arriving in a burst look like a **batch / firmware or controller** issue rather than
   NAND wear-out — a question for failure analysis, which is exactly where SHAP-based failure-mode
   clustering (next step) helps.

## Limitations
- Healthy drives are sampled (12,000 per model, half held out); counts are re-weighted, so precision has
  sampling noise — large in the far tail (see Week 4 for exact whole-fleet numbers).
- Failed drives keep only their last 120 days; earlier history is not used.
- No hyper-parameter search; the WEFR wear-out update step is not implemented (window statistics were
  tested, see above).
- Validation (Apr–Aug) and test (Sep–Nov) differ in failure mix (MC1 burst), so validation-chosen
  thresholds transfer imperfectly.
