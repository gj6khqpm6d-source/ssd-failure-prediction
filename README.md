<div align="center">

<h1>LLM-Based SSD Failure Alert Assistant</h1>

<h3>From 273M daily SMART logs to a one-page daily decision — with every number checked.</h3>

<p>An assistant that turns daily failure predictions for 475K data-center SSDs into a one-page alert report for reliability engineers: code decides which drives to check, an LLM explains why, and a checker makes sure every number is true. It is built on a reproduction of Alibaba's DSN'21 (WEFR) SSD failure prediction, with lead-time analysis, SHAP failure-mode discovery and a one-command fleet pipeline.</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/XGBoost%20%7C%20LightGBM-Boosting-2E7D32?style=for-the-badge" alt="XGBoost and LightGBM" />
  <img src="https://img.shields.io/badge/SHAP-Explainability-8E44AD?style=for-the-badge" alt="SHAP" />
  <img src="https://img.shields.io/badge/DeepSeek-Report%20agent-5B5BD6?style=for-the-badge" alt="DeepSeek" />
</p>

<p><a href="#results">Results</a> · <a href="#design-process">Design process</a> · <a href="#architecture">Architecture</a> · <a href="#quick-start">Quick start</a> · <a href="#evaluation-evidence">Evaluation</a></p>

</div>

---

<p align="center">
  <img src="reports/final_sample/report_head_2019-11-13.png" alt="Daily report for drive model MB1 on 13 Nov 2019: document header, summary fields, and the action list with priorities P1 and P2, reasons, evidence and model scores" width="960" />
  <br />
  <sub>The daily report for 13 Nov 2019 (<a href="https://raw.githack.com/gj6khqpm6d-source/ssd-failure-prediction/main/reports/final_sample/MB1_2019-11-13_daily_report.html">open the full report</a>): document header, summary and action list first; the tables and charts behind them follow.</sub>
</p>

## Why this project

SSD failures are rare (0.02–0.29% of daily records are within 30 days of a failure) but costly: data loss, emergency replacement, lost capacity. Operators need a short list of drives they can trust, early enough to act.

That makes three separate problems:

- **Prediction** — score every drive every day from SMART telemetry without leaking the future, and measure it the way operators feel it: drive-level precision, recall and warning time, never accuracy.
- **Understanding** — know *how early* the warning really comes and *which* failure patterns the model sees, so the alarms can be explained to engineers.
- **Decision support** — turn a fleet of scores into a page an engineer can act on in a minute, where an LLM may write the words but can never invent a number.

The project does not use NAND die / block / wafer test data, does not claim a 30-day early warning (the data gives about one day), and does not claim the agent is useful to engineers until a pilot measures it. Those boundaries are stated wherever a result is reported.

## Background in 60 seconds

| Term | Meaning here |
|---|---|
| **SSD, NAND** | A solid-state drive stores data in NAND flash memory, organised in blocks that wear out with writing |
| **MLC / TLC** | NAND storing 2 / 3 bits per cell; TLC packs more data but tolerates fewer write cycles |
| **SMART** | Counters every drive reports about itself each day: reallocated sectors, bad blocks, erase and program failures, wear, temperature, CRC errors, total writes |
| **Bad blocks** | NAND blocks the drive has retired; a sudden jump in this counter is the strongest warning sign in this data |
| **Drive model** | One of 6 anonymised SSD models from 3 vendors (MA1, MA2, MB1, MB2, MC1, MC2); each reports SMART differently, so each gets its own model |
| **Label** | A drive-day is positive if the drive fails within the next 30 days |
| **Precision / recall** | Of the drives alarmed, the share that really failed / of the drives that failed, the share alarmed beforehand |
| **Drive-month** | One drive in one test month; a drive failing early in a month can count in two months, so results are also given per unique drive |
| **Lead time** | Days between the first alarm and the failure: how early the warning comes |
| **WEFR** | The paper's feature selection: rank features with four methods and combine the ranks |
| **SHAP** | Per-drive explanation of which features pushed the model's score up |

## Results

Drive-level, test months Sep–Nov 2019, retrained each month, thresholds chosen on validation only. **Exact** = every drive in the fleet scored and every alert checked against the real failure tickets.

| Drive model | Failing drive-months | **Exact precision / recall** (alarm) | Paper P / R |
|---|---|---|---|
| **MB1** (MLC) | 512 | **73% / 32%** (~20 false alarms/month in ~41K drives) | 75% / 34% |
| MA1 (MLC) | 142 in Apr–Jun 2019 | 44% / 23% (Apr–May: 56% / 24%) | 63% / 37% |
| MC1 (TLC) | 5,264 | 20% / 0.2% (55 alarms) | 49% / 18% |
| MB2, MA2, MC2 | 111 / 62 / 219 | no alarms — no threshold reaches 50% precision on validation | 52–85% / 19–32% |

Counting each drive once instead of per month, MB1 is **83% precision (161 of 194 first alarms) and 46% recall (162 of 354)**. Details, footnotes and the sampled estimates: [reports/week2](reports/week2/README.md), [reports/monthly](reports/monthly/README.md).

**Key findings**

| | Finding | Evidence |
|:--:|---|---|
| ✅ | **Reproduced where the data carries the signal** — MB1 within 2 points of the paper | Whole-fleet backfill, [reports/monthly](reports/monthly/README.md) |
| 🔍 | **Why other models fall short** — only failures whose NAND error counters move beforehand are predictable: 49% of failing MB1 drives vs 5–21% elsewhere (MC1: 5% of failing vs 4% of healthy) | [smart_visibility](reports/week2/figures/smart_visibility.png) |
| ⏱️ | **SMART warns ~1 day ahead, not 30** — median lead time 1 day; 1.2% of MB1 failures caught ≥ 3 days ahead. MB1 is a strong *detector*, not a weeks-ahead predictor | [reports/week3](reports/week3/README.md) |
| 🧩 | **Failure modes are vendor-specific** — bad-block bursts (MB1), power-loss protection faults (MA), accelerated wear (MC1); MC1's 2019 surge is mostly one early wear-out mode (81% of failures from May 2019) | SHAP clustering, [reports/week3](reports/week3/README.md) |

<p align="center">
  <img src="reports/week2/figures/smart_visibility.png" alt="Share of drives whose NAND error counters changed in the 30 days before failure: MB1 49%, MB2 21%, MA2 15%, MC2 7%, MC1 5%" width="49%" />
  <img src="reports/week3/figures/leadtime_MB1.png" alt="MB1 lead time: first alarm a median of 1 day before failure; recall drops to about 1% with 2 or more days of warning" width="49%" />
  <br />
  <sub>Left: predictable failures leave a trace in NAND error counters — mostly on MB1. Right: on MB1 that trace appears the day before failure.</sub>
</p>

## Design process

The implementation follows a failure-mode-first process: decide what must never happen, turn each known failure mode into a rule enforced by code, then verify each rule.

### 1. Define invariants

The system should:

1. never use information from after the prediction day (time lock in training, scoring and the agent);
2. report drive-level precision, recall and warning time — never accuracy;
3. stay silent rather than flood engineers when a drive model gives no signal;
4. publish a report every day, even when the model or the API fails;
5. never show a number that was not computed by code from the data;
6. say what the data shows, never a cause or a probability it cannot show.

### 2. Convert failure modes into policy

| Failure mode | Policy | Implementation |
|---|---|---|
| Future information leaks into training or scoring | Time-based splits, monthly retraining, 30-day purge gaps, rows after a failure dropped | `label.py`, `train.py`, time lock in `agent/context.py` |
| 0.2% positives make accuracy meaningless | Drive-level first-alarm precision / recall, false alarms per month, lead time | `evaluate.py`, `leadtime.py` |
| Vendors report SMART differently | One model per drive model; WEFR feature ranking per model | `feature_select.py` |
| Sampled evaluation hides false alarms | Score the whole fleet (~400K drives) and check every alert against tickets | `run.py`, `score.py` |
| The LLM types or misremembers a number | The model may only cite facts (`{e7.typical_high}`); code fills the value | `agent/summary.py` |
| The LLM claims a cause, a probability or a decision | Checker refuses cause / probability / decision words and physical-part names | `agent/summary.py` |
| The LLM ranks drives or repeats itself | Code picks each suggestion with a fixed rule; checker refuses ranking words and repeated phrases | `summary.suggest`, checker |
| The model fails, times out or stays refused | A fixed template writes the lines; the report says so | `summary.run` fallback |

### 3. Separate model policy from runtime mechanism

The tree model scores drives. Code gathers every fact, picks each drive's suggestion (*check first*, *check today*, *watch*, *no action*) and fills in every number. The LLM writes one line per drive saying what sets it apart — the part fixed templates do worst.

> **The tree model predicts, code decides, the LLM explains, a checker blocks mistakes.**

What that looks like for drive 7622 on 13 Nov 2019 (a real DeepSeek run):

```text
Facts (code)       e41 = how_rare(drive 7622, erase fails)    value 1032, typical_high 0
                   e31 = rate_change(drive 7622, bad blocks)  break_day 2019-10-16

LLM writes         Erase fail (total) at {e41.value} against a typical high of {e41.typical_high},
                   and its bad-block rate rose on {e31.break_day}.

Engineer reads     Erase fail (total) at 1,032 against a typical high of 0,
                   and its bad-block rate rose on 2019-10-16.
```

The LLM chose the words; every number came from code. Real drafts from earlier runs that the checker now refuses:

| Draft line (shortened) | Checker |
|---|---|
| "…the bad-block rate stepped up from 2019-10-16, before the erase-fail mark on `{e42.now_day}`" | refused: an order claim cites today's date, on which nothing changed |
| "Also the report marks CRC errors, wear and writes in red." | refused: start with the warning sign itself, not with "also" |
| "Check first because 65 of 66 similar alarms failed…" | refused: do not restate the suggestion; give the facts |

Why not a free agent? An earlier planted-problem evaluation ([summary](reports/agent_eval/summary.md)) showed one model call after fixed lookups matched a well-designed template (82% vs 84%), while a free tool-choosing agent scored lower (68%) at twice the cost.

### 4. Verify in layers

- deterministic tests on fake data for labeling, features, time lock, the rule, the checker and the verifier (261 tests);
- exact whole-fleet backfill of every alarm against failure tickets;
- an independent verifier that recomputes every number in the report from the day's data;
- planted typical model mistakes that the checker must refuse;
- single-day traces of the real model, with every cited number traced by hand.

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="Architecture in three lanes with a verification column. 1 Train, monthly: SMART logs, labels, features, WEFR selection, Random Forest. 2 Score and report, daily: fleet scoring, monthly report checked against failure tickets, daily status, visual evidence. 3 Report agent, daily: code gathers facts and picks each suggestion, the LLM writes one line per drive with numbers only as citations, a checker refuses mistakes (up to 3 drafts), the daily report; a fixed template writes the lines if the model fails. Verification: leak-free training and 261 tests; exact backfill, MB1 73 percent precision and 32 percent recall; 236 report numbers recomputed with 0 wrong and 414 of 414 planted mistakes refused." width="100%" />
</p>

## Features

| | Capability | What it demonstrates |
|:--:|---|---|
| 📦 | **Large-data pipeline** | 8.7 GB of zips streamed to Parquet on a 16 GB laptop; resumable |
| 🧮 | **Reproduction** | WEFR feature ranking, RF / XGBoost / LightGBM, the paper's time-based protocol |
| ⏱️ | **Lead-time analysis** | Precision / recall against days of warning — how early the alarm can be trusted |
| 🧩 | **Failure-mode discovery** | k-means on SHAP vectors of failed drives, per drive model |
| ⚙️ | **One-command automation** | `python run.py --month 2019-11`: train, score ~400K drives in ~5 min, explain, backfill, report |
| 📰 | **Daily visual report** | Each alarmed drive against similar-age drives and its own history |
| 🤖 | **Guarded report agent** | Code decides, LLM explains, checker blocks mistakes, template fallback |
| 📏 | **Evaluation** | Independent number verifier, planted mistakes, exact backfill, 261 tests |

## Quick start

Requirements: Python 3.12; for the real data about 17 GB of disk (8.7 GB of downloads + 8.2 GB converted).

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q                 # 261 tests on fake data: no download needed
```

Download the data into `data/raw/` (free Tianchi account; see [data/README.md](data/README.md)), then:

```bash
python -m src.load                  # stream zips -> data/interim/smart/model=*/yyyymmdd.parquet (resumable)
python -m src.eda                   # data description -> reports/eda/
python -m src.train                 # reproduction -> reports/week2/
python -m src.leadtime              # lead-time analysis -> reports/week3/
python -m src.explain               # SHAP failure modes -> reports/week3/
python run.py --month 2019-11       # whole fleet -> reports/monthly/2019-11/report.html
python -m src.daily --date 2019-11-14   # daily status and visual report for new alarms
```

The report agent needs a DeepSeek key in the environment variable named in [configs/default.yaml](configs/default.yaml) (`agent.key_env`); never put the key in a file.

```bash
python -m src.agent.run --date 2019-11-20            # the agent writes that day's report
python -m src.agent.run --date 2019-11-20 --rules    # the same without a key (fixed template)
python -m src.agent.eval_summary --writer template   # evaluation over all report days, no key, no cost
python -m src.agent.eval_summary --writer model      # the same with the LLM (cost capped, default $1)
```

More commands (experiments, evidence pages, alarm reports): [src/agent/README.md](src/agent/README.md) and the week READMEs under [reports](reports).

## Evaluation evidence

| Layer | Current evidence | Boundary |
|---|---|---|
| Reproduction | MB1 73% / 32% vs paper 75% / 34%, exact whole-fleet backfill | Alarm rule tightened after seeing Nov 2019, so not a fully clean holdout |
| Lead time | Median 1 day; 1.2% of MB1 failures caught ≥ 3 days ahead | Labels are trouble tickets, which may be triggered by the very SMART event detected |
| Failure modes | 4 modes in MC1, one early wear-out mode behind 81% of failures from May 2019 | Vendors are anonymised; mode names are interpretations |
| Report numbers | 24 / 24 November report days published; 236 numbers recomputed independently, **0 wrong**, 0 typed by the writer | Fixed-template writer; 7 rate-change dates have no independent recipe |
| Safety net | **414 / 414** planted model mistakes (20 kinds) refused by the checker | Known mistake types only |
| LLM writer | Single-day runs: every cited number traced by hand; about $0.02 a day | Not yet run over all 24 days (`--writer model`) |
| Usefulness | Not measured | Needs a pilot: engineers use it for daily triage for a month; measure time saved, overrides, failures handled in time |
| Regression | 261 tests on fake data, no network | — |

Full tables: [agent evaluation](reports/agent_eval/summary/results.md), [reproduction](reports/week2/README.md), [monthly backfill](reports/monthly/README.md).

## Project structure

```text
run.py                         One-command monthly pipeline (train, score, explain, backfill, report)
configs/default.yaml           All settings: label window, features, thresholds, agent budget and rule
src/
  load.py                      Stream the daily zips to Parquet
  eda.py                       Data description
  label.py, clean.py           30-day label, leakage removal, cleaning
  features.py                  1/7/30-day changes, rolling features
  feature_select.py            WEFR rank aggregation
  train.py, evaluate.py        Models, time-based split, drive-level metrics
  leadtime.py, explain.py      Lead-time analysis, SHAP failure modes
  score.py, report.py          Fleet scoring and the monthly report
  daily.py, visual_report.*    Daily status and the visual report
  agent/
    context.py, tools.py       Time-locked facts for one day; the lookups
    summary.py                 Suggestion rule, writer prompt, checker, template, fallback
    verify.py                  Independent number verifier
    eval_summary.py            Evaluation over all report days, planted mistakes
tests/                         Deterministic tests on fake data
reports/                       Results, figures, readout, interview guide, sample reports
```

## Deliverables

- [Project plan](reports/project_plan.md) — problem, approach, timeline, risks.
- [Technical readout](reports/readout.md) — write-up, recommendations, CV bullet, 2-minute interview story.
- [Explanation for engineers](reports/explain_to_engineers.md) — the method in plain words.
- Example reports, opened as web pages: [daily report, 13 Nov 2019](https://raw.githack.com/gj6khqpm6d-source/ssd-failure-prediction/main/reports/final_sample/MB1_2019-11-13_daily_report.html) · [monthly report, Nov 2019](https://raw.githack.com/gj6khqpm6d-source/ssd-failure-prediction/main/reports/monthly/2019-11/report.html) · [alarm evidence report](https://raw.githack.com/gj6khqpm6d-source/ssd-failure-prediction/main/reports/alarm_reports/MB1_2019-11/report.html).

## Data and license

Data: Alibaba SSD SMART logs (Tianchi dataset 95044, DSN'21), licence CC BY-NC-SA. No data, trained models or API keys are in this repository; [data/README.md](data/README.md) explains the download. If you use the data, cite the DSN'21 paper below.

## References

- F. Xu et al., "General Feature Selection for Failure Prediction in Large-scale SSD Deployment", IEEE/IFIP DSN 2021 — the WEFR paper reproduced here. Dataset and field definitions: [alibaba-edu/dcbrain · ssd_smart_logs](https://github.com/alibaba-edu/dcbrain/tree/master/ssd_smart_logs); download: [Tianchi dataset 95044](https://tianchi.aliyun.com/dataset/dataDetail?dataId=95044).
- Alibaba SSD snapshot dataset (FAST'21; same drive IDs, adds rack and application): [alibaba-edu/dcbrain · ssd_open_data](https://github.com/alibaba-edu/dcbrain/tree/master/ssd_open_data).
- NVMe SSD failure study, USENIX ATC'22 (snapshot data; context only): [paper](https://www.usenix.net/system/files/atc22-lu.pdf).
- MVTRF, USENIX FAST'23 (Random Forest for SSD failure prediction): [presentation](https://www.usenix.org/conference/fast23/presentation/zhang).
- FailureMiner, USENIX FAST'26: [slides](https://www.usenix.org/system/files/fast26_slides_wang-shuyang.pdf).
- Solidigm and Alibaba, SSD failure prediction: [IEEE Xplore 9779284](https://ieeexplore.ieee.org/document/9779284).
- Early-life NAND endurance prediction with gradient boosting, IEEE Access 2021: [doi:10.1109/ACCESS.2021.3124604](https://doi.org/10.1109/ACCESS.2021.3124604).

## Current scope

This repository is a portfolio prototype. It shows a leak-free failure prediction pipeline, honest evaluation, and a guarded report agent. Its limits:

- **Field telemetry, not NAND test data** — whole-SSD SMART logs; die / block / wafer characterisation data is far richer.
- **Training-set construction uses full-period information** — rows and labels are time-separated, but which drives count as healthy, which history of a failed drive is kept and which SMART columns are used were decided from the whole two years; the effect is not measured.
- **High-precision alarms work for MB1 only** — on other drive models SMART rarely shows the failure coming, and the system correctly raises few or no alarms.
- **A one-day warning** — useful for draining a drive, not for planned replacement weeks ahead.
- **The report agent is verified, not validated** — its numbers and claims are checked; whether it saves engineers time needs a pilot with real users.
