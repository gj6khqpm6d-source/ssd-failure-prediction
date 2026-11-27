# Project: SSD Failure Prediction — portfolio project for a semiconductor AI internship

## Who I am and why this project exists
- I'm targeting a **semiconductor AI / data-science internship in Singapore**, mainly Micron's
  **"Intern – NAND Device Engineering AI"** (apply AI/data science to accelerate and automate device
  characterization, autonomous data analysis and decision-making). Related Micron SG roles: NAND
  Validation & Characterization (AI/ML), Test Engineering (data analytics), NAND Cell Reliability.
- My background: **data analysis, ML modeling and automation**. I have **no chip design or
  manufacturing experience**. I'm comfortable with **tree models** (Random Forest, XGBoost, LightGBM).
- This repo is a **personal portfolio project** I'll present on my CV and in interviews, so it must
  be: reproducible, well documented, honest about limitations, and explainable to engineers.

## The project in one paragraph
Reproduce published SSD failure prediction work on Alibaba's public **daily SMART** SSD dataset
(IEEE/IFIP DSN'21, "General Feature Selection for Failure Prediction in Large-scale SSD Deployment" —
the WEFR paper; 500K+ SSDs, 6 drive models (MA1/MA2/MB1/MB2/MC1/MC2) from 3 vendors, daily SMART logs
2018-01-01 → 2019-12-31 + failure labels). Then add my own contributions (below).
(Dataset choice, 2026-11-18: the ATC'22 NVMe release — Tianchi 128972, ~700K drives — and the FAST'21
release only have ONE SMART snapshot per drive, so they cannot support a 30-day label, window features
or a time-based split. They remain useful context; FAST'21 shares drive IDs and adds rack/node/app.)
Methods to follow: WEFR feature ranking (Alibaba), Random Forest as the main
paper model (MVTRF FAST'23, FailureMiner FAST'26), XGBoost/LightGBM, SHAP for interpretability.

## Data
- Source: Tianchi — https://tianchi.aliyun.com/dataset/dataDetail?dataId=95044 (needs a free Tianchi
  account; licence CC BY-NC-SA). Docs: https://github.com/alibaba-edu/dcbrain/tree/master/ssd_smart_logs
- Files: `ssd_failure_label.csv.zip` (140 KB: model, disk_id, failure_time),
  `smartlog2018ssd.zip` (4.33 GB) and `smartlog2019ssd.zip` (4.37 GB) → one `yyyymmdd.csv` per day,
  105 columns: disk_id, ds, model, `r_<id>` raw and `n_<id>` normalized SMART attributes.
- Location: `data/raw/` (never commit data; `data/` is in `.gitignore`).
- First task when data arrives: describe every file and column, row counts, date ranges, number of
  drives per model/vendor, failure counts, missing-value patterns.

## Pipeline (reproduction phase)
1. **Label**: positive if the drive fails within the next **30 days** (make window configurable).
   Join SMART logs with failure tickets by drive ID. Drop records after the failure date.
2. **Clean**: missing days/attributes, constant/empty columns, duplicates, per-drive-model
   normalization (vendors report SMART differently).
3. **Features**: raw + normalized SMART; 1/7/30-day diffs, rolling mean/max/slope; drive age, wear.
4. **Feature selection**: WEFR-style — rank with Pearson, Spearman, RF importance, XGBoost
   importance; combine ranks.
5. **Train**: Logistic Regression → Random Forest → XGBoost/LightGBM. Handle imbalance with class
   weights or downsampling healthy drives **in training only**.
6. **Evaluate**: precision, recall, F1 on failing drives, false-alarm rate, per drive model.
   **Never use accuracy as the headline.** Produce a table "my results vs. paper results".
7. **Explain**: SHAP global importance + local explanation for example failed drives.

## My innovations (after reproduction works)
1. **Lead-time analysis** — precision/recall vs. days-before-failure: "how early can we trust the alarm?"
2. **SHAP-based failure-mode discovery** — cluster SHAP vectors of failed drives to find distinct
   failure patterns (e.g. wear-out vs. sudden media errors); link to failure-analysis thinking.
3. **One-command automation** — `python run.py --month YYYY-MM` → scored drive list + auto-generated
   HTML report (matches Micron's "automation, reduce manual work").
- Optional extras: cost-aware alert threshold (false-alarm cost vs. missed-failure cost);
  cross-vendor generalization (train on 2 vendors, test on the 3rd).

## Hard rules
- **Time-based split** (train on earlier months, test on later). Never random row splits; also never
  let the same drive leak across train/test in a way that uses future info.
- No data or large artifacts in git. Fixed random seeds. Configs in one place (`configs/`).
- Every result must be reproducible from a script, not only from a notebook.
- Be honest: if my numbers differ from the paper, document why.
- Explain choices in plain language in code comments and the README — I'll need to defend them in
  interviews.

## Repo layout
```
ssd-failure-prediction/
├── CLAUDE.md
├── README.md               ← problem, data, method, results, plots, how to run
├── requirements.txt
├── configs/default.yaml
├── data/                   ← gitignored; data/README.md explains how to download
├── src/
│   ├── config.py           ← loads configs/*.yaml
│   ├── load.py
│   ├── clean.py            ← join, missing values, leakage removal
│   ├── label.py
│   ├── features.py         ← window features
│   ├── feature_select.py   ← WEFR-style ranking (not select.py: shadows stdlib)
│   ├── train.py            ← LR / RF / XGBoost, time-based split
│   ├── evaluate.py         ← precision/recall/F1, false-alarm rate, per-model
│   ├── explain.py          ← SHAP + failure-mode clustering
│   └── report.py           ← HTML report
├── run.py                  ← one-command pipeline
├── notebooks/              ← EDA and figures only
└── reports/                ← readout.md, figures, slides
```

## Milestones
- **Week 0 (warm-up, optional, 2–3 days)**: same pipeline on UCI SECOM (1567 rows, 590 features,
  104 fails; `from ucimlrepo import fetch_ucirepo; fetch_ucirepo(id=179)`).
- **Week 1**: repo setup, data download, EDA, labeling.
- **Week 2**: cleaning + features + baseline models; reproduce paper-level results.
- **Week 3**: innovations 1 & 2.
- **Week 4**: automation (innovation 3), README, readout, CV bullet, interview story.

## Final deliverables (Micron intern format)
1. Project plan: problem statement, approach, timeline, risks.
2. Technical readout: ~5 slides + short write-up (method, results, recommendations).
3. Reproducible repo with documentation for handoff.

## CV bullet template (fill with real numbers)
> Reproduced Alibaba/DSN'21 (WEFR) SSD failure prediction on 500K+ SSDs (daily SMART, 2 years) (Random Forest/XGBoost,
> time-based validation), reaching X% recall at Y% false-alarm rate; introduced lead-time analysis and
> SHAP-based failure-mode clustering, identifying N distinct failure patterns; automated monthly
> reporting pipeline.

## Interview story (2 min)
Problem (SSD failures costly & rare) → data challenges (missing logs, imbalance, leakage) → what I
reproduced and how close → my two innovations and findings → "with Micron's die/block-level test data,
the same approach applies to early-life NAND reliability prediction."

## References
- WEFR / DSN'21 dataset docs: https://github.com/alibaba-edu/dcbrain/tree/master/ssd_smart_logs
- FAST'21 snapshot dataset (same drive IDs, locations): https://github.com/alibaba-edu/dcbrain/tree/master/ssd_open_data
- ATC'22 paper (NVMe, snapshot data; context only): https://www.usenix.net/system/files/atc22-lu.pdf
- MVTRF (FAST'23): https://www.usenix.org/conference/fast23/presentation/zhang
- FailureMiner (FAST'26 slides): https://www.usenix.org/system/files/fast26_slides_wang-shuyang.pdf
- WEFR summary: https://besthub.dev/articles/wear-updated-integrated-feature-ranking-wefr-for-ssd-failure-prediction-e9ef68dd38f5
- Solidigm & Alibaba SSD failure prediction: https://ieeexplore.ieee.org/document/9779284
- Early-life NAND endurance prediction (IEEE Access 2021, gradient boosting): https://doi.org/10.1109/ACCESS.2021.3124604
- Related open code (DRAM failure prediction, PAKDD'21): https://www.github.com/ycd2016/acaioc2

## How I want you (Claude) to work here
- Work step by step through the milestones; tell me which milestone we're on.
- Before big changes, give a short plan. After each step, show key numbers/plots.
- Teach as you go: briefly explain the semiconductor/SSD concepts behind each decision.
