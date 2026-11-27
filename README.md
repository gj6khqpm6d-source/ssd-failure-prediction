# SSD Failure Prediction on 475K Alibaba SSDs

> Predict which data-center SSDs will fail in the next 30 days from SMART telemetry,
> reproduce published results (WEFR, DSN'21), then extend with lead-time analysis,
> SHAP-based failure-mode discovery, and a one-command monthly report.

**Status:** Weeks 0–4 done (warm-up, data + EDA, reproduction, lead time + failure modes, one-command monthly report) — see [reports/eda](reports/eda/README.md), [reports/week2](reports/week2/README.md), [reports/week3](reports/week3/README.md), [reports/monthly](reports/monthly/README.md). Then a daily report agent with its own evaluation (section 6).

## 1. Problem
- Why SSD failures matter (data loss, replacement cost, fleet availability).
- Failures are rare → heavy class imbalance; accuracy is meaningless as a headline.
- Goal: high recall on failing drives at a low false-alarm rate, with alarms early enough to act on.

## 2. Data
- Source: Alibaba large-scale SSD failure prediction dataset (Tianchi 95044, DSN'21 / WEFR).
- Contents: daily SMART logs (2018–2019) for 475K SSDs (the dataset page says "500K+") of 6 drive models from 3 vendors + failure labels.
- EDA ([reports/eda](reports/eda/README.md)): 273M daily rows, 716 days (2018-01-01 → 2019-12-31),
  475K drives, 16.3K failed drives. Positive rows (fail within 30 days) are only 0.02–0.29% per model.
  Vendors report different SMART sets (only 7 attributes shared by all 6 models), so every drive model
  gets its own model. Failures arrive in bursts (e.g. MC1 in late 2019).

## 3. Method
1. **Labeling** — positive if the drive fails within the next 30 days (configurable); records after the
   first failure are dropped (they leak the answer); healthy-looking rows in the last 30 days are dropped
   (their future is unknown).
2. **Cleaning** — per drive model, keep SMART columns with ≤ 50% missing; a regular daily grid with gaps
   of up to 5 days forward-filled; constant columns dropped. One model per drive model (vendors differ).
3. **Sampling** — all failed drives + 12,000 healthy drives per model, split **by drive** into a train-only
   half and a held-out half for validation / test; healthy rows re-weighted to the fleet.
4. **Features** — raw / normalised SMART, 1/7/30-day changes, largest 1-day jump in 7 days.
5. **Feature selection** — WEFR rank aggregation (Pearson, Spearman, RF, XGBoost), top 30.
6. **Models** — Logistic Regression, Random Forest (paper: 100 trees, depth 13), XGBoost, LightGBM;
   healthy training rows downsampled 10:1.
7. **Validation** — paper protocol by time: test Sep / Oct / Nov 2019 separately, retrain on all earlier
   data, 8:2 train / validation by day, 30-day purge gaps; thresholds chosen on validation only.
8. **Metrics** — drive-level first-alarm precision, recall, F0.5, false alarms per month; never accuracy.
9. **Explainability** — SHAP per drive; k-means on SHAP vectors of failed drives (failure modes).

## 4. Results
Drive-level, test months Sep–Nov 2019, retrained each month, thresholds chosen on validation only.
**Exact** = Week-4 monthly run: every drive in the fleet scored, every alert checked against the real
failure tickets. *Sampled* = Week-2 estimate from 6,000 held-out healthy drives re-weighted to the fleet.

| Drive model | Failing drive-months† | **Exact precision / recall** (ALARM) | Sampled estimate (algorithm with best test F0.5‡) | Paper P / R |
|---|---|---|---|---|
| **MB1** (MLC) | 512 | **73% / 32%** (~20 false alarms/month in ~41K drives) | 81.5% / 32% | 75% / 34% |
| MA1 (MLC) | 142 in Apr–Jun 2019* | 44% / 23% (Apr–May: 56% / 24%) | — | 63% / 37% |
| MC1 (TLC) | 5,264 | 20% / 0.2% (55 ALARMs) | 4% / 1% | 49% / 18% |
| MB2, MA2, MC2 | 111 / 62 / 219 | no ALARMs — no threshold reaches 50% on validation | 0.3–4% / 1–19% | 52–85% / 19–32% |

\*MA1 had only 3 failures in Sep–Nov 2019 (its failures stopped after June), so it is evaluated earlier.

†Each test month is scored separately and the counts are added. The label looks 30 days ahead, so one drive
can count in two months. Unique drives Sep–Nov (`python -m src.drive_counts`): MB1 354, MC1 3,551,
MB2 / MA2 / MC2 80 / 41 / 152. **Counting each drive once, MB1 is 83% precision (161 of 194 first alarms
correct) and 46% recall (162 of 354).** The 73% / 32% headline keeps the month-by-month protocol; whether
the paper counts drives in exactly this way has not been confirmed.

‡Picked by looking at test results, so this column is optimistic; the exact column always uses Random Forest
(the paper's model, but also noted as best in Week 2 on these same test months).

- **Reproduced where the data carries the signal**: MB1 within 2 points of the paper; MA1 below it (56% / 24% vs 63% / 37%, on different months).
- **Why the others fall short**: only failures whose NAND error counters move beforehand are predictable
  from SMART — 49% of failing MB1 drives vs 5–21% for MB2/MA2/MC1/MC2 (MC1: 5% of failing vs 4% of
  healthy drives). The system correctly stays silent there instead of raising thousands of false alarms.
- **Sampled vs exact**: false alarms live in the top 0.1% of scores and cluster on a few chronic drives,
  so a sample under-counts them; the whole-fleet run is the number to trust ([details](reports/monthly/README.md)).

## 5. Extensions (my contributions) — [reports/week3](reports/week3/README.md)
1. **Lead-time analysis** — in this data SMART warns **1 day** ahead, not 30: MB1's alarms fire the day
   before failure (median lead 1 day; 1.2% of failures caught ≥ 3 days ahead, from 167 drives failing in
   Oct–Nov 2019, sampled run). MB1 is a strong *detector* (73% precision), not a weeks-ahead predictor.
2. **SHAP failure-mode clustering** — distinct, vendor-specific modes: bad-block bursts (MB1), power-loss
   protection faults (MA), offline-uncorrectable bursts and **accelerated wear** (MC1, TLC). MC1's 2019
   failure surge is mostly one mode (81% of failures from May 2019): drives with higher erase counts than
   age-matched peers (1.2–5× in a one-off check, not yet scripted), failing with ~95% of rated endurance
   left, which suggests early wear-out. Silent modes (no SMART signal) bound achievable precision.
3. **One-command automation** — `python run.py --month YYYY-MM` trains on rows dated before the month (see Limitations), scores
   **every drive in the fleet** (~400K) in ~5 minutes, gives each flagged drive its SHAP reasons in plain
   words, and writes a self-contained HTML report + CSV work lists. When the following 30 days are in
   the data, it also checks every alert against the real failures (exact, not sampled).
   See [reports/monthly](reports/monthly/README.md).

## 6. Daily report agent — [src/agent](src/agent/README.md)
The monthly model raises alarms; an engineer still has to read the evidence and decide which drives to check
today. The daily report puts that decision on one page, written by an LLM agent under strict code control.

![Report head, MB1 13 Nov 2019](reports/final_sample/report_head_2019-11-13.png)

**Design: code decides, the AI explains, a checker blocks mistakes.**
1. **Code gathers the facts** for every alarmed drive: track record of similar alarms, values against
   similar-age drives, own-history changes, charts marked red ([tools.py](src/agent/tools.py)).
2. **Code picks the suggestion** with a fixed, testable rule — *check first* (new bad-block jump, strong
   record and a second warning sign most of today's alarms do not share), *check today*, *watch*, *no action*
   (`summary.suggest`, thresholds in [configs/default.yaml](configs/default.yaml)).
3. **One model call (DeepSeek) writes one line per drive** saying what sets it apart. It may not type a
   number: every number is a citation such as `{e7.typical_high}` that code fills in.
4. **A checker refuses the draft** on any mistake — a typed number, another drive's fact, a cause or
   probability claim, a before/after claim on a date when nothing changed, repeated words, a missing drive —
   and sends it back (up to 3 drafts). If the model fails, a fixed template writes the lines instead, so
   every day is published.

Why not a free agent? An earlier planted-problem evaluation ([summary](reports/agent_eval/summary.md))
showed one model call after fixed lookups matched a well-designed template (82% vs 84%) while a free
tool-choosing agent scored lower (68%) at twice the cost. So analysis stays in code and the model gets
the part templates are worst at: wording.

**Evaluation — does it work?** ([results](reports/agent_eval/summary/results.md), `python -m src.agent.eval_summary`)
All 24 report days of November 2019 (MB1), fixed-template writer:

| Check | Result |
|---|---|
| Days published | 24 / 24 |
| Numbers recomputed from the day's data by an independent verifier ([verify.py](src/agent/verify.py)) | 236 verified, **0 wrong**, 0 typed by the writer (7 rate-change dates have no independent recipe) |
| Technical mistakes in the published text | 0 |
| Typical model mistakes planted into accepted drafts, refused by the checker | **414 / 414** (20 kinds) |

What this does and does not show:
- It shows the pipeline and the safety net: a wrong number or unsupported claim cannot reach the report,
  and every day gets a report. The first run of this evaluation found a real bug (the template repeated a
  phrase and was refused on 9 of 24 days); it was fixed and re-run.
- The DeepSeek writer has been checked by hand on single days (every cited number traced; about $0.02 a day),
  **not yet over all 24 days** — the same command with `--writer model` does that.
- Usefulness cannot be proven offline. The real test is a pilot: engineers use it for daily alarm triage for a
  month, and we measure time saved, how often they override the suggestion, and whether failing drives were
  handled before they failed.
- Known gaps: the checker catches known mistake types; a sentence can still pair a correct number with the
  wrong signal name or direction (planned: a meaning check), and fault cases (API down, a day with 30+ alarms)
  are tested in unit tests only.

## 7. How to run
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
# download data into data/raw/ (see data/README.md), then:
python -m src.load          # stream zips -> data/interim/smart/model=*/yyyymmdd.parquet (resumable)
python -m src.eda           # Week-1 EDA -> reports/eda/
python -m src.train         # Week-2 reproduction -> reports/week2/
python -m src.figures_week2
python -m src.leadtime      # Week-3 innovation 1
python -m src.explain       # Week-3 innovation 2
python -m pytest -q         # tests on fake data (no download needed)
python run.py --month 2019-11   # Week-4: score the fleet -> reports/monthly/2019-11/report.html
python run.py --month 2019-04 --models MA1   # one drive model, an earlier month
python -m src.drive_counts                   # after the Sep-Nov runs: unique drives vs drive-months
python -m src.evidence_page                  # alarm evidence page -> reports/evidence/MB1_2019-11.html
python -m src.collect --model MB1 --month 2019-11   # facts for the alarm report (skill: .claude/skills/alarm-report)
python -m src.render_report reports/alarm_reports/MB1_2019-11   # check the draft, write report.html
python -m src.daily --date 2019-11-14      # daily run: status every day, visual report only for new alarms
python -m src.agent.run --date 2019-11-20      # agent may add to that report (needs the key named in configs/default.yaml -> agent)
# add `--rules` to try it without a key; full guide and evaluation: src/agent/README.md
python -m src.agent.eval_summary --writer template   # evaluation of the written report: 24 days, no key, no cost
python -m src.experiments --model MC2        # optional: Week-2 precision experiments
python -m src.experiment_window              # optional: paper's 3/7-day window statistics
python -m src.experiment_rrf                 # optional: mean rank vs Reciprocal Rank Fusion
```

## 8. Limitations
- **Training-set construction uses full-period information**: rows, labels and features are time-separated,
  but which drives count as "healthy", which history of a failed drive is kept (its last 120 days), and
  which SMART columns are used were decided from the whole two years. The effect on results is not measured.
- **No untouched test month**: the ALARM rule was tightened after seeing Nov 2019
  ([disclosure](reports/monthly/README.md)), so 73% / 32% is not a fully clean holdout result.
- **Drive-level SMART, not NAND test data**: these are field telemetry of whole SSDs; die / block /
  wafer-level characterization data (what a NAND device team works with) is much richer.
- **Anonymized vendors and drive models**: SMART attribute meanings differ by vendor, so failure-mode
  names are interpretations.
- **Labels are trouble tickets**, not physical failure analysis: a ticket can be triggered by the very
  SMART event the model detects (see the 1-day lead time).
- **Sampling**: training uses all failed drives + 6,000 healthy drives per model (another 6,000 held out
  for validation); thresholds are therefore set on noisy estimates. The monthly run scores the whole fleet,
  which showed sampled precision is optimistic (MB1 81.5% sampled vs 73% exact).
- **Coverage**: high-precision alerts work only for MB1; for other models SMART rarely shows the failure
  coming, and the system correctly raises few or no alerts.

## 9. Deliverables
- [Project plan](reports/project_plan.md) — problem, approach, timeline, risks (and what happened).
- [Technical readout](reports/readout.md) — write-up, recommendations, **CV bullet** and **2-minute interview story**.
- Slides — 6-slide deck (cover + 5) built from the readout; export it to `reports/readout_slides.pptx`.
- [Example monthly report](reports/monthly/2019-11/report.html) — output of `python run.py --month 2019-11`.

## 10. Repo layout
See [CLAUDE.md](CLAUDE.md#repo-layout).

## 11. References
See [CLAUDE.md](CLAUDE.md#references).
