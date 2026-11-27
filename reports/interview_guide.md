# Interview guide: SSD failure prediction, from 0 to 1

*This is for you, to learn the project well enough to present it and answer follow-up questions in an
interview. Read it top to bottom once. After that, use sections 10–12 (questions, numbers, code map) to
revise. Every number here comes from the reports in this repo. The source file is linked whenever a
number matters.*

Contents
1. The project in 30 seconds and in 2 minutes
2. Background: SSDs, NAND flash and SMART (what an interviewer from Micron will expect you to know)
3. The data
4. The pipeline, step by step: what, why, and the trap it avoids
5. How it is evaluated (the most important section to master)
6. Results, and how to explain the gaps from the paper
7. Innovation 1: lead time
8. Innovation 2: failure modes from SHAP
9. Innovation 3: one-command monthly report, and the two corrections it forced
10. Likely interview questions with answers
11. Numbers cheat sheet
12. Code map and how to demo
13. Limitations and what you would do next
14. Hard questions: innovation, WEFR, leakage, model choice

New to the project? Read section 0 first: the whole story from 0 to 1.

---

## 0. The whole project, from 0 to 1

**The question.** A data center has hundreds of thousands of SSDs. Which ones should an engineer act on
today, why, and how much warning is there?

| Stage | What I did | What I found | What I decided because of it |
|---|---|---|---|
| **1. Choose data** | Compared three Alibaba releases | Two have one SMART snapshot per drive | Use the daily logs (DSN'21), which allow 30-day labels and a time split |
| **2. Warm-up** (Week 0) | Same workflow on SECOM wafer data | A random split inflates ROC-AUC by up to 0.08 | Always split by time |
| **3. Load and explore** (Week 1) | 82 GB of CSV → 7.4 GB of Parquet; EDA | 0.02–0.29% positive rows; bursts; logs continue after failure | One model per drive model; drop post-failure rows; never use accuracy |
| **4. Label and features** (Weeks 1–2) | 30-day label; changes over 1/7/30 days | Errors jump before failure, so level alone is not enough | About 100–120 features per drive model |
| **5. Select** (Week 2) | Four rankings averaged (WEFR-style) | Error counters such as 5, 180 and 183 reach the top for MB1 | Keep the top 30 |
| **6. Train and test** (Week 2) | LR, RF, XGBoost, LightGBM; retrain per test month | MB1 works; the other models do not | Find out why before tuning |
| **7. Diagnose** (Week 2) | Measured how many failing drives move an error counter | MB1 49%, the others far lower | The limit is mostly the data; stay silent when precision is poor |
| **8. Lead time** (Week 3) | Measured days from alarm to failure | Median 1 day | Call it detection, not a 30-day forecast |
| **9. Failure modes** (Week 3) | Clustered SHAP vectors | MC1 has 4 modes; a wear-type mode covers 67% | Use modes as clues for failure analysis |
| **10. Automate** (Week 4) | One command scores the whole fleet | Sampled precision was too high (81.5% vs 73%) | Report the exact number |
| **11. Recheck** (while writing this guide) | Asked why recall is 32% here but 68% in lead time | Failing drives were counted once per test month | Always state the unit: drive-months or unique drives (section 5.6) |

**One drive, followed through the whole pipeline (illustrative numbers).**
1. Drive A has 0 reallocated sectors until 9 October, 8 on 10 October, and a failure ticket on 11 October.
2. *Label:* rows from 11 September to 11 October get 1. Earlier rows get 0. Later rows are deleted.
3. *Features on 10 October:* `r_5 = 8`, `r_5_d1 = 8`, `r_5_d7 = 8`, `r_5_max7 = 8`.
4. *Score:* 0.05 every day until 9 October, then 0.91 on 10 October.
5. *Alarm:* with a threshold of 0.64, the first alarm is 10 October. The drive fails within 30 days, so it
   is a true positive with **1 day** of lead.
6. *Explain:* SHAP names `r_5` and its recent jump as the main reasons.
7. *Label noise:* 29 of its 31 positive days look healthy. The label says "failing", but SMART shows
   nothing yet. That is why row-level scores are poor and why the lead time is short.

---

## 1. The project in 30 seconds and in 2 minutes

**30 seconds.**
> "I reproduced a published SSD failure-prediction study, Alibaba's WEFR paper from DSN 2021, on their
> public dataset: two years of daily SMART logs from 475,000 SSDs. Using strict time-based validation and
> scoring the whole fleet, my Random Forest gets 73% precision at 32% recall on the best drive model,
> counted per drive and test month. The paper reports 75% / 34%. The warning
> comes about one day before the ticket. I then added three things. A lead-time analysis showed the warning is
> really one day, not thirty. SHAP-based failure-mode clustering found an early wear-out mode behind
> two-thirds of one TLC model's failures. And a one-command pipeline scores the whole fleet every month
> and writes an explained HTML report."

**2 minutes.** Follow the 7 steps of the interview story in [readout.md](readout.md#interview-story--2-minutes):
problem → data challenges → reproduction → lead time → failure modes → automation → link to Micron.
Practise it out loud with a timer. The two points that make you stand out are:
- **You corrected your own headline.** Scoring the whole fleet showed the sampled estimate was
  optimistic (82% → 73%). You tested one explanation (memorisation), rejected it with an experiment,
  and found the real cause (sampling noise in the far tail).
- **You explained *why* it fails where it fails.** "SMART visibility": a model can only be precise
  if failing drives move an error counter beforehand. You measured this before blaming the classifier.

---

## 2. Background: SSDs, NAND flash and SMART

You don't need to be a device engineer, but you must use these words correctly.

### 2.1 NAND flash in one page
- An SSD stores data in **NAND flash**: billions of cells, each holding charge in a floating gate or a
  charge-trap layer. The amount of charge encodes bits.
  - **SLC** = 1 bit/cell, **MLC** = 2, **TLC** = 3, **QLC** = 4.
  - More bits per cell means more voltage levels packed into the same window. That gives smaller
    margins, more read errors and **lower endurance** (fewer program/erase cycles).
  - In this dataset, MA1/MA2/MB1/MB2 are MLC and MC1/MC2 are TLC.
- **Hierarchy:** die → plane → **block** (the erase unit, e.g. hundreds of pages) → **page**
  (the program/read unit).
  - You can program a page, but you can only erase a whole block. This asymmetry is the root of most
    SSD management.
- **Program/erase (P/E) cycles:** every erase stresses the tunnel oxide. Charge gets trapped and
  the oxide degrades, so cells leak and misread more over time. Rated endurance is a P/E count
  (e.g. ~3K for MLC, ~1K for TLC; it varies a lot by product).
- **Wear-levelling:** the controller spreads erases evenly over blocks so that no block wears out first.
- **Write amplification:** the controller writes more to NAND than the host asked for (garbage
  collection moves valid pages before erasing a block), so physical wear exceeds the user's writes.
- **ECC (error-correcting code):** every page is stored with ECC (BCH or LDPC). Small numbers of bit
  errors are corrected silently. Too many means an **uncorrectable** error, and the host gets a read failure.
- **Bad blocks:** a block that fails to program or erase, or has too many errors, is retired.
  The controller replaces it from a pool of **reserved (spare) blocks**.
  - When spares run out, the drive goes read-only or fails.
  - This is why *reallocated sectors ↑* and *reserved blocks ↓* are classic failure precursors.
- **Power-loss protection (PLP):** capacitors that let an enterprise SSD flush in-flight data if
  power drops. A failed capacitor is a non-NAND failure mode, and it appears in vendor A's drives.
- **Retention / read disturb / temperature:** charge leaks over time and faster when hot. Reads disturb
  neighbouring cells. Heat-related media errors appear in MC2.

### 2.2 SMART
**SMART** (Self-Monitoring, Analysis and Reporting Technology) is a set of counters the drive reports
about itself. Each attribute has an ID, a **raw** value (the actual count) and a **normalised** value
(the vendor's 0–100/200 health scale; 100 usually means new).
- **Vendors define them differently.** The same ID can mean different things, and many attributes
  are missing for a given vendor. In this data only 7 attributes are populated for all 6 drive models.
- The ones that matter in this project (common meanings, which is how the code names them):

| ID | Meaning | Why it matters |
|---|---|---|
| 5 | reallocated sectors | bad blocks replaced from spares (the main MB1 signal) |
| 9 / 12 | power-on hours / power cycles | age and usage (*not* failure signals by themselves) |
| 170 / 180 | reserved (spare) blocks available / unused | spares being consumed |
| 171 / 172, 181 / 182 | program / erase fail counts | NAND cells refusing to program or erase |
| 173 / 177 / 233 | erase count / wear-levelling / media wear-out | wear (P/E cycles used) |
| 175 | power-loss protection | capacitor health (vendor A) |
| 183 | runtime bad blocks | blocks retired during operation |
| 187 | reported uncorrectable errors | ECC failed, so the host saw a read error |
| 194 | temperature | heat accelerates leakage and errors |
| 197 / 198 | pending sectors / offline uncorrectable | unreadable data found (198 by background scans) |
| 199 | CRC errors | interface or cable errors, not NAND |
| 241 / 242 | total LBAs written / read | workload |

Interview line: *"SMART is drive-level, daily and vendor-specific. That is much coarser than the die-
and block-level characterisation data a NAND device team has, which is exactly why the same methods
should work better there."*

---

## 3. The data

- **Source:** Alibaba, Tianchi dataset 95044, released with the DSN'21 WEFR paper. Licence CC BY-NC-SA.
- **Files:**
  - Daily SMART logs for 2018–2019: one CSV per day with 105 columns (`disk_id`, `ds` = date, `model`,
    plus `r_<id>` raw and `n_<id>` normalised SMART).
  - A failure-ticket file: `model, disk_id, failure_time`.
- **Size** ([eda/README.md](eda/README.md)):
  - **273,112,284** daily rows; **475,056** drives (the dataset page says "500K+"; 475K is what the
    files actually contain, so I quote 475K).
  - **16,305** failed drives.
  - 716 of 730 days are present (14 missing days).
- **Six drive models from three vendors:** MA1, MA2 (vendor A), MB1, MB2 (vendor B), MC1, MC2 (vendor C).
  - MC1 dominates: 200K drives, 42% of rows and 64% of failures. That is why every result is reported
    per model.
- **Imbalance:** only **0.02–0.29%** of rows are positive (fail within 30 days). A model that always
  says "healthy" is >99.7% accurate, which is why accuracy is never used.

**EDA findings that shaped the design** (be able to state 4 of these):
1. 99% of failed drives have logs in the 30 days before failure, so a 30-day label is viable.
2. **Drives keep logging after their failure ticket** (7,260 drives). If those rows aren't dropped,
   the model learns from the future.
3. Vendors report different SMART sets, so I train **one model per drive model**.
4. **Failures arrive in bursts and drift over time.** Examples: MB1 in May 2018, MC1 in Nov 2018, and
   MC1 rising from ~150 to ~1,200 failures/month in 2019. MA1's failures stop after June 2019.
   This is why a time-based split is essential.
5. Missing days come in runs of up to 5, so window features must use calendar days, not "previous row".

**Why not the newer Alibaba datasets?** The FAST'21 and ATC'22 releases have only **one SMART
snapshot per drive**. You can't build a 30-day label, window features or a time split from a single
snapshot. That's why I chose the daily dataset.

---

## 4. The pipeline, step by step

For each step, know **what** it does, **why**, and **which trap it avoids**.

### Step 0: Warm-up on SECOM (Week 0)
- **What:** the same workflow on 1,567 semiconductor wafer runs with 590 sensors and 104 fails.
- **Key finding:** a **random split inflates ROC-AUC by up to ~0.08** compared with a time-ordered
  split, because the process drifted (the fail rate fell from ~20% to ~3%).
- **Lesson carried over:** always split by time.
- Details: [secom/README.md](secom/README.md). The warm-up model was not reliably better than chance
  on its test window. Say so honestly if asked.

### Step 1: Load (`src/load.py`)
- **What:** streams 82 GB of CSV from the zips into 7.4 GB of Parquet, partitioned by drive model.
  It is resumable.
- **Why:** 273M rows don't fit in 16 GB of RAM. Parquet is columnar and compressed, so you read only the
  columns you need.

### Step 2: Label (`src/label.py`)
- A drive's failure date is its **first** ticket (repeat tickets are common).
- A row is **positive (label 1)** if the drive fails within the next **30 days**
  (`0 ≤ days_to_failure ≤ 30`; the horizon is in the config).
- **Drop every row after the failure** (leakage).
- **Trap avoided:** rows in the last 30 days of a period whose future is unknown would look
  "healthy" but might not be. The split adds 30-day purge gaps (step 7) so no label depends on an
  unseen future.

### Step 3: Clean (`src/clean.py`)
- Per drive model, keep SMART columns that are missing on ≤ 50% of rows. Drop constant columns.
- Build a **regular daily grid** per drive and forward-fill gaps of up to 5 days, so "7-day change"
  really means 7 calendar days.

### Step 4: Sample (`src/clean.py`, `src/train.py`)
- **Problem:** the full table is too big for memory.
- **Solution:** sample **drives, not rows**. Window features need each drive's continuous history.
  - Keep **all failed drives** (only their last 120 days, which covers positives, hard negatives
    31–120 days out, and history for the 30-day features).
  - Keep **12,000 healthy drives** per model.
  - Before April 2019 keep ~1/3 of healthy days. From April 2019 keep every day, because validation
    and test need every day to find a drive's *first* alarm.
- **Weights:** each healthy row gets weight = 1 / (sampling fraction), so it "stands for" N real
  drives. That lets me estimate precision for the whole fleet.
- **Held-out split:** the 12,000 healthy drives are split **by drive** (fixed seed) into 6,000 that are
  used only for training and 6,000 that are used only for validation and test.

### Step 5: Features (`src/features.py`)
- Raw and normalised SMART values.
- **1/7/30-day changes** of raw counters, and the 7-day change of normalised values.
- **Largest 1-day jump in the last 7 days** (catches sudden bursts).
- **Why changes:** NAND error counters *accelerate* before failure. A drive with 50 reallocated
  sectors for a year is stable. A drive that gained 10 yesterday is in trouble. Level alone confuses
  old-but-stable drives with failing ones.
- That gives about 100–120 features per drive model.

### Step 6: Feature selection, WEFR-style (`src/feature_select.py`)
- **Four "opinions" rank every feature:**
  - |Pearson| (linear)
  - |Spearman| (rank-based, robust to SMART's huge outliers)
  - Random Forest importance (non-linear)
  - XGBoost gain importance
- **Combine by mean rank** and keep the **top 30**. Averaging ranks instead of raw scores puts
  methods with different scales on an equal footing. That is the core WEFR idea.
- It is fitted on **training rows only**. Selecting on test data would leak.
- **This is a simplified WEFR. Disclose it.** According to a summary of the paper (I have not checked every
  detail in the full text), it also has a fifth method (J-index), removal of outlier rankings, an
  automatic number of features, and a wear-level update. I have none of those four. I also have **not** run
  the all-features vs top-30 comparison, so I cannot claim that selection improved my result.

#### How the four methods rank, by example
Six drive-days, label `y`, feature A = new reallocated sectors, feature B = power-on hours:

| Row | A | B | y |
|---|---|---|---|
| 1 | 0 | 900 | 0 |
| 2 | 0 | 100 | 0 |
| 3 | 0 | 500 | 0 |
| 4 | 1 | 300 | 1 |
| 5 | 2 | 700 | 1 |
| 6 | 1000 | 600 | 1 |

| Method | Question it asks | On this example | Weakness |
|---|---|---|---|
| **Pearson** | Does y rise in a straight line with the value? | A = 0.45: the 1000 outlier weakens it | Outliers, curves |
| **Spearman** | Does y rise with the *rank* of the value? | A = 0.93: 1000 is just "largest" | Only monotonic links |
| **RF importance** | How much does splitting on it purify the classes (Gini)? | "A > 0.5" splits perfectly: Gini 0.5 → 0 | Favours features with many distinct values, such as power-on hours |
| **XGBoost gain** | How much does each split reduce the loss? | Again "A > 0.5" | Correlated features share or steal credit |

B scores only 0.06 on Pearson and 0.10 on Spearman. Then **ranks, not scores, are averaged**. These are
real MB1 ranks for November 2019:

| Feature | Pearson | Spearman | RF | XGB | Mean rank |
|---|---|---|---|---|---|
| `n_180` unused reserved blocks (normalised) | 2 | 4 | 11 | 5 | (2+4+11+5)/4 = **5.5** |
| `n_5` reallocated sectors (normalised) | 2 | 4 | 15 | 4 | **6.25** |
| `r_5` reallocated sectors (raw) | 27.5 | 1.5 | 5 | 2 | **9.0** |
| `r_9` power-on hours | 14 | 30 | 1 | 7 | **13.0** |

Read it aloud: Pearson puts `r_5` only 27.5th, while Spearman puts it at the top. RF ranks power-on
hours 1st, but the others disagree. Averaging limits each method's blind spot.

**Settings:** ranking uses RF (100 trees, at least 5 rows per leaf, balanced classes) and XGBoost (300
trees, depth 3) on at most 200,000 training rows. Halves such as 27.5 are ties.

**I also tested Reciprocal Rank Fusion** (score = Σ 1/(k + rank)), known from RAG search. Mean rank treats
every step equally; RRF rewards being near the top. Result for MB1 RF: 81.5% / 32.2% (mean rank) vs
78.2% / 31.2% (k = 60) vs 81.1% / 31.4% (k = 10). The gap is about one sampled false alarm, so it is noise.

### Step 7: Time-based split (`period_for_month` in `src/train.py`)
This is the paper's protocol plus stricter leakage control. For each test month (Sep, Oct, Nov 2019)
the model is **retrained** on everything before it:
- **Train:** from 2018-01-01 to the 80% point of the pre-test period.
- **30-day gap.**
- **Validation:** the remaining 20%, used **only to choose the threshold**.
- **30-day gap.**
- **Test:** the month itself.

Example for Nov 2019: train 2018-01-01 → 2019-04-27; validation 2019-05-27 → 2019-10-02;
test 2019-11-01 → 2019-11-30.

- **Why the gaps:** a row on 2019-04-26 has a label that depends on whether the drive fails by
  2019-05-26. Without the gap, training labels would "know" about failures inside the validation period.
- **Why not December:** the data ends 2019-12-31, so a December alarm can't be verified.
  The paper tests Oct–Dec on internal data; I shifted one month earlier.

### Step 8: Train (`src/train.py`)
- **Models:** Logistic Regression (scaled, median-imputed), **Random Forest** (the paper's settings:
  100 trees, max depth 13), XGBoost and LightGBM.
- **Imbalance:** **downsample healthy training rows to 10:1** (healthy:failing), in training only.
  Validation and test keep the real ratio (via the weights). Downsampling the test set would inflate
  precision.
- **Why RF as the main model:** it is the paper's model, it had the highest F0.5 on MB1, and it is easy
  to explain with SHAP TreeExplainer. **Do not say RF clearly beat XGBoost.** On MB1 they tie (sampled):

  | MB1, best-F0.5 threshold | Precision | Recall | F0.5 |
  |---|---|---|---|
  | Logistic Regression | 39.4% | 29.5% | 0.37 |
  | **Random Forest** | 81.5% | 32.2% | **0.624** |
  | XGBoost | 94.3% | 26.2% | 0.620 |
  | LightGBM | 84.2% | 23.2% | 0.55 |

  Each sampled false-alarm drive counts as 7.1 fleet drives. RF's 37.5 false alarms are therefore about
  five sampled drive-months and XGBoost's 8.1 about one, which is too few to separate the two.

#### What each model learns, and how the training set is made
Real November 2019 run for MB1: **362,351 training rows**, of which 32,941 are positive. The steps are:
take the training period → remove held-out drives → keep all positives → sample 10 healthy rows per
positive → rank on these rows → keep 30 features → fit.

| Model | How it learns | Settings |
|---|---|---|
| **Logistic Regression** | one weight per feature; weighted sum → sigmoid → probability | C = 0.1, median fill, scaled |
| **Random Forest** | 100 independent trees on random rows and features; **average** their probabilities | depth 13, median fill |
| **XGBoost** | trees in **sequence**, each fitting the remaining error; sum → sigmoid | 400 trees, depth 6, rate 0.05 |
| **LightGBM** | boosting too, but grows the best leaf first | 400 trees, 63 leaves, rate 0.05 |

**Scores are not true probabilities.** Training has 1 positive per 10 healthy rows; the fleet has far
fewer. So 0.64 does not mean "64% likely to fail". The score only orders drives, and validation turns it
into an alarm.

### Step 9: Threshold selection (`src/evaluate.py`, `src/score.py`)
A model outputs a score. Turning it into an alarm needs a threshold, and that threshold is chosen on
**validation**, then frozen for test. Never tune on test.
- **ALARM** ("drain / replace the drive"): the **lowest threshold reaching ≥ 50% drive-level precision
  on validation** (with ≥ 3 true alarms, so one lucky drive can't set it), raised to the **best-F0.5
  threshold** if that is stricter.
  - If no threshold reaches 50%, that drive model gets **no ALARMs at all**.
- **WATCH** ("check it, move data off first"): the lowest threshold with ≥ 20% validation precision.

### Step 10: Explain (`src/explain.py`, `src/score.py`)
- **SHAP** splits each prediction into per-feature contributions that add up to the score.
  TreeExplainer computes it exactly for tree models.
- Each alarmed drive gets its top-3 reasons in words, e.g. "reallocated sectors (raw, 5) = 2;
  runtime bad blocks (raw, 183) = 2".

---

## 5. How it is evaluated (master this)

### 5.1 Drive level, first alarm (the paper's definition)
An operator acts on **drives**, not drive-days. So:
- Every drive is scored every day in the test month.
- A drive's prediction happens on its **first alarm day** (score > threshold). After that it would be
  pulled, so later days don't count.
- The alarm is a **true positive** if the drive really fails within 30 days of that first alarm.
  Otherwise it is a **false alarm**.
- **Precision** = true alarms / all alarmed drives. "When we pull a drive, how often are we right?"
- **Recall** = caught failing drives / all failing drives. "What share of failures do we catch?"
- **F0.5** = an F-score that weighs precision **twice** as much as recall. Replacing a healthy drive
  costs money and labour. Missing one is often survivable in replicated storage. The paper uses F0.5 too.

### 5.2 Why not accuracy, and why not ROC-AUC as the headline
- **Accuracy:** with 0.2% positives, "always healthy" scores 99.8%. It is meaningless.
- **ROC-AUC** includes the false-positive *rate*. With 41,000 healthy drives, a 0.1% FPR is 41 false
  alarms, which can outnumber the true ones. ROC-AUC can look great while precision is terrible.
  Precision and recall at the operating threshold is what an operator feels.

### 5.3 Fleet weighting
I sample healthy drives, so false-alarm counts are multiplied by each row's weight to estimate the
whole fleet. Recall involves only failing drives, all of which are kept, so it is unaffected.

### 5.4 "Sampled" vs "exact"
- **Sampled (Week 2):** the precision estimated from 6,000 held-out healthy drives × weight.
- **Exact (Week 4):** score **every** drive in the fleet (~41K MB1 drives, ~400K in total) and check
  each alarm against the real tickets. There's no weighting and no sampling noise.
- **Always quote the exact number** (73%), and know why the sampled one (81.5%) is higher. See section 9.

### 5.5 The efficient trick in `DriveCurve` (if asked about code quality)
To evaluate thousands of thresholds quickly:
- A row is a drive's *first* alarm at threshold t exactly when `previous max score ≤ t < today's score`.
- So the TP and FP counts at every threshold are two sorted cumulative sums, with no loop over
  thresholds or drives.

### 5.6 What exactly does "32% recall" count? (know this cold)
Each test month is scored separately, and a drive is positive if it fails within 30 days of *any* day in
that month. So a drive failing on 20 October is positive in **both** September and October.

| MB1, whole fleet, Sep–Nov 2019 | Value |
|---|---|
| Positive **drive-months** (the 512 in the tables) | 124 + 166 + 222 = **512** |
| Unique drives behind them | **354** |
| Caught drive-months (headline recall) | 165 / 512 = **32%** |
| Unique failing drives caught (`src/drive_counts.py`) | 162 / 354 = **46%** |
| Drives with a ticket in Sep–Nov, counted once | **224** (57 / 72 / 95) |
| Of those, alarmed in time (`recall_ticket`) | 157 / 224 = **70%** (43 / 45 / 69) |
| Alarmed drive-months (headline precision) | 165 true + 61 false = 226 → **73%** (roughly 67–79%, 95% interval) |
| Unique alarmed drives, judged at their first alarm | 161 / 194 = **83%** |

`python -m src.drive_counts` reproduces 32%, 46%, 73%, 83% and 70%. If you use 70% on a CV, say what it counts:
"70% of drives with a failure ticket in the three test months". Do not put it next to the paper's 34%.
For MC1 it is 11 / 3,121 = 0.4%.

**Why they differ.** 292 of the 512 positives fail only in the *following* month. The signal appears one day
before failure, so those are almost impossible to catch in the earlier month. That is much of the gap between 32% and 46%. The 354
still include drives failing in December, after the final test day; leaving them out gives 70%. The 70% agrees with the 68%
in the lead-time analysis (113 of 167, October–November failures, sampled test set).

**Which to quote?** 73% / 32% when comparing with the paper, whose month-by-month test I followed
(I have not confirmed that it counts drives identically). For operations: "83% / 46% counting each
drive once, about one day ahead". Always say the unit. The 83% assumes repeat alarms on a drive are ignored; the main
tables do not assume that.

The same applies to MC1: "5,264" is drive-months, or **3,551 unique drives**. Tickets in Sep–Nov were 3,121.

---

## 6. Results, and how to explain the gaps

Exact, whole fleet, Sep–Nov 2019 ([monthly/README.md](monthly/README.md)):

| Drive model | Failing drive-months | ALARM precision / recall | Paper |
|---|---|---|---|
| **MB1** | 512 | **73% / 32%** (by month: 71 / 80 / 70%), 226 ALARMs | 75% / 34% |
| MA1 (Apr–May 2019)* | 131 | 56% / 24% (Apr–Jun: 44% / 23%) | 63% / 37% |
| MC1 | 5,264 | 20% / 0.2% (55 ALARMs) | 49% / 18% |
| MB2, MA2, MC2 | 111 / 62 / 219 | no ALARMs | 52–85% / 19–32% |

\*MA1 had only 3 failures in Sep–Nov (its failures stop after June 2019), so it was tested earlier.
Counts are drive-months. Counting each MB1 drive once: 83% precision (161 / 194), 46% recall (162 / 354).
In June only 11 drives failed and its alarms became mostly false.

**Operational meaning for MB1:** about 75 ALARMs a month in a fleet of ~41,000 drives, about 20 of
them false. That is 0.05% of healthy drives.

### The key explanation: "SMART visibility"
This is the share of drives whose NAND error counters **changed in the 30 days before** the date
([week2/smart_visibility.csv](week2/smart_visibility.csv)):

| Model | Failing drives | Healthy drives |
|---|---|---|
| MB1 | **49%** | 0.25% |
| MB2 | 21% | 0.8% |
| MA2 | 15% | 0.9% |
| MC2 | 7% | 0.7% |
| MC1 | 5% | **4%** |

- If only 7% of failing drives move an error counter, catching many of them precisely from these is hard.
- MC1 is worse still: healthy drives move their counters almost as often as failing ones.
- **My conclusion: the main limit looks like the information in SMART, not the model.** This is strong
  evidence, not proof. "Changed at all" ignores *how much* it changed. Healthy drives are also observed for
  all 3 months but failing ones for at most 31 days before failure, so healthy drives look more active.

Supporting evidence:
- **Five fixes for MC2** made no difference: dropping "fingerprint" features (temperature, hours,
  writes), regularised LightGBM, alarm smoothing, retraining on train+validation, and not re-weighting.
- **The paper's own 3/7-day window statistics** (mean/std/min/max/range/WMA) were selected by WEFR
  but left every weak model far below 50% precision (MB2 3% → 8%, MC2 2% → 1%) and slightly hurt MB1.
  They were not adopted.

### Why might the paper still be higher on MB2/MC1/MC2? (be honest, offer hypotheses)
1. The paper used Alibaba's **internal** data and test months (Oct–Dec), which may have a different
   failure mix. For example, the paper says uncorrectable errors (187) dominate MC2, but in my test
   months only 0.7% of failing MC2 drives have any.
2. **MC1's 2019 surge** (3,121 failures in Sep–Nov, about 1,040 a month, versus ~150/month in 2018) is mostly silent
   or wear-type and arrives as a burst, which is hard for any model trained on earlier months.
3. My leakage control is stricter (purge gaps, held-out drives, whole-fleet false alarms). Papers often
   evaluate on a sampled test set.

Say: *"On MB1, where SMART carries a signal, I am within 2 points of the paper. Elsewhere my system mostly
stays silent instead of flooding engineers, and one chart shows the likely reason."*

---

## 7. Innovation 1: lead time ("how early can we trust the alarm?")

[week3/README.md](week3/README.md), `src/leadtime.py`. This uses drives failing Oct–Nov 2019, so each
has its full 30-day run-up inside the test period.
- **MB1:** 113 of 167 failing drives (68%) alarmed in time, but the **median lead is 1 day**. Only
  **1.2%** are caught ≥ 3 days ahead.
- **Mechanism:** on the last day, **64%** of failing MB1 drives show a simultaneous jump in
  reallocated sectors (5), unused reserved blocks (180) and runtime bad blocks (183). Two days before,
  0.5% do. Healthy drives: 0%. The score is flat for 90 days and spikes on the last day.
- **Interpretation:** a burst of bad blocks appears and the failure ticket follows, probably
  *triggered* by that burst. So this is excellent **detection** of a failure in progress, not a 30-day
  **forecast**. The 30-day label hides this.
- **Still useful:** in replicated storage, 24 hours is enough to drain a drive and rebuild elsewhere.
- **Accepting a longer horizon barely helps** (MB1 precision 87% → 88% from 30 to 90 days). Most false
  alarms are drives that never fail, not early true alarms.
- Note that the lead-time precision (87%) comes from the sampled evaluation. The exact one is ~73%.

Interview line: *"The label says 30 days, but the data says 1 day. I'd rather report the honest
number, because an operator who plans maintenance around a 30-day promise would be badly surprised."*

---

## 8. Innovation 2: failure modes from SHAP

`src/explain.py`, [week3/README.md](week3/README.md).

**Idea:** two drives can fail for different physical reasons. SHAP splits each drive's score into
per-feature contributions, so drives that fail "for the same reason" have similar SHAP vectors.
**Clustering those vectors finds failure modes without any labels.** This is like a failure-analysis
engineer sorting returns by signature.

**Steps:**
1. A *descriptive* LightGBM fitted on the whole period with the WEFR top-30. It is for explanation,
   not for performance numbers.
2. The SHAP vector of every failed drive at its **last log before failure**.
3. **k-means**, with k from 2 to 6 chosen by **silhouette score** (0.41–0.74).
4. Each mode is described by its top features and **when** its failures happened. A mode concentrated
   in one month suggests a batch problem.

**SHAP and clustering by example (illustrative numbers).** The base score is 0.10:

| Drive | Base | reallocated | erase count | temperature | Total |
|---|---|---|---|---|---|
| A | 0.10 | **+0.60** | +0.05 | +0.10 | 0.85 |
| B | 0.10 | **+0.55** | +0.05 | +0.05 | 0.75 |
| C | 0.10 | +0.02 | **+0.65** | +0.03 | 0.80 |

Contributions add up to the score. (In the real LightGBM they add up on the log-odds scale.) A and B have
similar vectors, so k-means puts them together as "bad blocks". C is "wear". All three score high, so the
score alone could not separate them. **Silhouette** compares the distance to a drive's own cluster with
the nearest other cluster; near 1 is well separated, near 0 overlaps.

**Findings:**
- **MC1 (TLC) has 4 modes:**
  - media errors: 11%
  - offline-uncorrectable bursts: 13%, in Nov 2018 and May 2019 (a batch or firmware suspect)
  - **erase-count wear: 67% overall, 81% of failures from May 2019**
  - silent: 9%
- **Is the "wear" mode just age?** Age-matched check (same power-on-hour quartile):
  - failing mode-2 drives have **1.2–5× the erase count** of healthy drives of the same age (one-off check, not yet scripted);
  - yet their normalised wear is ~95, so they failed with **~95% of rated endurance left**.
  - That points to **early wear-out under heavy P/E cycling** in TLC, not end-of-life.
  - Questions a device team would ask next: the cell endurance distribution, write amplification,
    and wear-levelling firmware.
- **Vendors fail differently:**
  - vendor B (MB1): bad-block bursts, 78%
  - vendor A: power-loss-protection faults and wear
  - vendor C: offline-uncorrectable bursts, heat-related media errors (MC2) and wear
- **"Silent" modes** (no SHAP signal) are exactly the failures SMART can't see. This links back to the
  precision ceiling.
- **Practical use:** a monthly count per mode works as a dashboard for batch problems, which may be
  more useful to engineers than per-drive alarms.

**Caveats to state:** k-means on SHAP is a heuristic. Mode names are my interpretation of
vendor-specific attributes. SHAP is taken at the moment of maximum signal (the last day).

---

## 9. Innovation 3: one command, and the two corrections it forced

```
python run.py --month 2019-11
```
- **What it does** ([monthly/README.md](monthly/README.md), `run.py`, `src/score.py`, `src/report.py`):
  1. **Retrain** per drive model on data before the month (same protocol). Models are cached in
     `models/<month>/`.
  2. Set the **ALARM / WATCH** thresholds on validation.
  3. **Score every drive** in the month (~400K): read the month plus 36 days of look-back for the
     window features, in chunks of 20,000 drives.
  4. **Explain** each flagged drive with its top-3 SHAP reasons.
  5. **Backfill check:** if the next 30 days are in the data, compare every alert with the real tickets.
     This gives exact precision and recall.
  6. Write `report.html` (self-contained, with figures), `alerts.csv` (the work list),
     `scored_drives.csv`, `backfill.csv` and `summary.json` (thresholds, features, metrics for audit).
- It takes **about 5 minutes per month on a laptop.**

### Correction 1: the sampled precision was optimistic
- **Observation:** the Week 2 sampled estimate for MB1 was 81.5%. The exact whole-fleet number is
  **73%**. (In the first run the gap was 84.5% vs 65%.)
- **Hypothesis 1: memorisation.** The model trained on the same healthy drives (at earlier dates) that
  it was then evaluated on, so it might "recognise" them.
  - **Test:** split the healthy sample by drive into train-only and held-out.
  - **Result: rejected.**
    - Held-out drives get false ALARMs as rarely as trained-on ones (MB1: 1 of 17,207 vs 5 of 17,168
      drive-months).
    - Score distributions of trained, held-out and never-sampled drives are identical up to the
      99th percentile.
- **Real cause: sampling noise in the far tail.**
  - The ALARM threshold sits in the **top 0.1%** of scores.
  - False alarms there **cluster on a few chronic drives.** In MB1, 7 healthy drives alarmed in all
    3 months and 14 in two. The 59 false ALARM-months on drives that never fail come
    from just 31 drives. (Two more are on drives that failed over 30 days later: 61 in total.)
  - A 6,000-drive sample contains a few of them or none, so the estimate swings.
- **Lesson:** evaluate rare-event alarms on the whole population. A by-product is an
  "inspect once, then suppress" list of chronic drives.
- I kept the held-out split anyway, because it's correct practice.

### Correction 2: the threshold rule didn't transfer
- **Observation:** "lowest threshold with ≥ 50% precision on validation" sits right at the edge of the
  validation curve. On MB1 in Nov 2019 it gave 35% precision (73 true / 133 false), while the best-F0.5
  threshold gave 58% (72 / 53) at the same recall.
- **Fix:** ALARM uses the stricter of the two.
- **Disclosure:** I noticed it on a test month. I checked that the Week 2 Sep and Oct results show the
  same pattern, but those are test months too, so 73% / 32% is not a clean holdout. **Say this openly if asked.** Being upfront about it is
  a strength.

### Still true after the fixes
Validation promised 83–91% precision for MB1 and the months delivered 70–80%. **Thresholds age** when
the failure mix shifts. MA1 in June 2019 is an example.

---

## 10. Likely interview questions, with answers

**Problem and data**
1. *Why is this problem hard?*
   - Extreme imbalance (0.02–0.29% positives).
   - Vendor-specific SMART.
   - Drift and bursts over time.
   - Leakage traps (post-failure logs, future labels).
   - Many failures give no SMART warning.
2. *Why not use accuracy?* "Always healthy" is 99.8% accurate. I use drive-level precision, recall,
   F0.5 and false alarms per month.
3. *Why one model per drive model?* Vendors report different SMART sets (only 7 attributes are shared)
   with different meanings, and they fail differently (section 8).
4. *How did you handle 273M rows on a laptop?*
   - Stream the CSVs to Parquet.
   - Sample drives, not rows.
   - Weight the sampled rows back to the fleet.
   - Score the full fleet in 20K-drive chunks.

**Method**

5. *Why a time-based split? What is a purge gap?*
   - Random splits leak the future through drift and through the same drive's neighbouring days.
     SECOM showed +0.08 ROC-AUC inflation.
   - The 30-day purge gap stops training labels from depending on failures in the validation or test
     period.
6. *How do you handle imbalance?*
   - Downsample healthy rows 10:1 in training only.
   - Evaluate on the true ratio via weights.
   - Choose the threshold for precision, not 0.5.
7. *Why WEFR?*
   - Different importance methods disagree. Averaging their ranks is more robust than trusting one.
   - It is the paper's method, so it's needed for a fair reproduction.
   - It's fitted on train only.
8. *Why Random Forest over XGBoost?*
   - It's the paper's model, so the comparison is fair, and it is easy to explain with SHAP.
   - On MB1 it ties with XGBoost (F0.5 0.624 vs 0.620). I do not claim that RF is better.
   - With a signal this concentrated (one burst on the last day), model choice matters less than data.
9. *How did you choose the threshold?*
   - On validation only.
   - ALARM: ≥ 50% precision and no looser than best-F0.5. WATCH: ≥ 20%.
   - No ALARM when validation can't reach 50%.
10. *Why F0.5?* Precision matters more. A false alarm costs a replacement and engineer time, while a
    miss is often absorbed by replication.

**Results**

11. *How close are you to the paper?*
    - MB1: 73% / 32% vs 75% / 34%, per drive-month. Counting each drive once: 83% / 46% (5.6).
    - MA1: lower (56% / 24% vs 63% / 37%, on different months).
    - Others: far lower. I explain this with SMART visibility and test it with 5 experiments plus the
      paper's window features.
12. *Couldn't a better model fix MC1?*
    - Only 5% of failing MC1 drives move an error counter, versus 4% of healthy ones.
    - Perhaps slightly, but the fixes I tried on MC2 did not help there. I would look for other data: controller or
      firmware logs, latency, workload.
13. *What is your false-alarm rate?* MB1: about 20 false ALARMs a month out of ~41K drives, which is
    0.05% of healthy drives.
14. *Your sampled and exact numbers differ. Which is right, and why do they differ?* Exact is right.
    See correction 1: tail sampling noise and chronic drives, with memorisation tested and rejected.
15. *Did you tune anything on the test set?* One rule change was noticed on a test month. I disclose
    it and show the same pattern in the other months (also test months). Training-set construction also used
    full-period information (healthy pool, failed-drive history, columns); thresholds came from validation.

**Innovations**

16. *What is the lead time, and why is it so short?*
    - One day. A bad-block burst appears and the ticket follows.
    - SMART logs are daily and the ticket is probably triggered by the same event the model detects.
17. *What does SHAP tell you?*
    - Per-drive reasons (e.g. "reallocated sectors jumped by 2").
    - Clustered across drives, it gives failure modes.
18. *How did you validate that a failure mode is real?*
    - The modes line up in time with known bursts.
    - The wear mode survived an age-matched comparison (1.2–5× the erase count at the same age; one-off check).
    - They are interpretations to hand to failure analysis, not proven root causes.
19. *Why does the MC1 wear mode matter to a NAND company?*
    - TLC drives failing early under heavy P/E cycling with most of their rated endurance left raises
      questions: is the endurance spec or the cell distribution too optimistic? Is write amplification
      or wear-levelling the cause?
    - This is the early-life reliability question a device team owns.
20. *What does the automation give an engineer?* One command produces a work list with reasons, a
    report, and an automatic check of last month's alerts. Manual analysis becomes a 5-minute run.

**Micron fit**

21. *How would this transfer to NAND device engineering?*
    - The same workflow (time-honest validation, precision-first alerting, SHAP explanations, signature
      clustering, automated readouts) applies to die- and block-level test data.
    - Example: predict which blocks or dies will fail endurance from early characterisation
      measurements (error counts vs cycles, read-retry levels, Vt-distribution features).
22. *You have no device background. How would you work with engineers?*
    - Show the SHAP reasons in their units.
    - Ask them to name the modes.
    - Treat the model as a triage tool for failure analysis, not a replacement.
23. *What would you do with more time?*
    - The WEFR wear-out update.
    - Cost-aware thresholds.
    - Cross-vendor generalisation.
    - A chronic-drive suppression list.
    - Combining with FAST'21 location data (rack/node) to study correlated failures.

**Tricky ones**

24. *Isn't a 1-day warning useless?* Not in a replicated cluster: 24 hours is enough to drain a drive.
    But I'd never sell it as a 30-day forecast.
25. *Why 30 days if the warning is 1 day?* It's the paper's label, used so results are comparable.
    Lead-time analysis is how I found that the label overstates the warning.
26. *How do you know there's no leakage left?*
    - I can't prove there is none; section 14 lists what remains. What I controlled:
    - Post-failure rows dropped; purge gaps; WEFR and thresholds fitted on train/validation only.
    - Held-out healthy drives; exact whole-fleet backfill.
    - Unit tests check that a test month's training period ends before the month and that held-out
      drives never enter training.

---

## 11. Numbers cheat sheet (memorise the bold ones)

| What | Number |
|---|---|
| Daily rows / drives / failed drives | **273M / 475K / 16.3K** |
| Drive models / vendors / period | 6 / 3 / 2018-01-01 → 2019-12-31 |
| Positive share of rows | 0.02–0.29% |
| SMART attributes shared by all 6 models | 7 |
| Healthy drives sampled per model | 12,000 (6,000 train-only + 6,000 held-out) |
| Features per model / kept by WEFR | ~100–120 / 30 |
| RF settings | 100 trees, depth 13, healthy downsampled 10:1 |
| **MB1 exact P / R (drive-months)** | **73% / 32%** (paper 75% / 34%) |
| MB1 P / R counting each drive once | 83% / 46% (161 / 194, 162 / 354) |
| MB1 drives with a Sep–Nov ticket caught | **157 / 224 = 70%** |
| MB1 512 / MC1 5,264 | drive-months, not drives (354 / 3,551 unique) |
| MB1 sampled estimate | 81.5% / 32% |
| MB1 ALARMs | ~75/month, ~20 false, in ~41K drives |
| MA1 Apr–May | 56% / 24% (paper 63% / 37%) |
| SMART visibility MB1 / MC1 | 49% vs 0.25% / 5% vs 4% |
| **Median lead time (MB1)** | **1 day**; 1.2% caught ≥ 3 days ahead |
| Last-day bad-block burst | 64% of failing MB1 drives, 0% of healthy |
| **MC1 wear mode** | **67%** of failures; 1.2–5× erase count; ~95% endurance left |
| Chronic false alarms | 59 false ALARM-months from 31 drives |
| Monthly run time | ~5 min for ~400K drives |
| SECOM random-split inflation | up to +0.08 ROC-AUC |

---

## 12. Code map and how to demo

| File | Stage |
|---|---|
| `configs/default.yaml` | every tunable choice, with comments explaining why |
| `src/load.py` | zips → Parquet |
| `src/eda.py` | Week 1 EDA → `reports/eda/` |
| `src/label.py` | 30-day label, drop post-failure rows |
| `src/clean.py` | usable columns, drive sampling, constant columns |
| `src/features.py` | daily grid, changes, 7-day max jump |
| `src/feature_select.py` | WEFR rank aggregation |
| `src/train.py` | split periods, held-out pools, models, Week 2 results |
| `src/evaluate.py` | drive-level first-alarm metrics, thresholds |
| `src/leadtime.py` | innovation 1 |
| `src/explain.py` | innovation 2 (SHAP + k-means) |
| `src/score.py`, `src/report.py`, `run.py` | innovation 3 |
| `src/experiments.py`, `src/experiment_window.py`, `src/experiment_rrf.py` | precision and ranking experiments |
| `src/drive_counts.py` | drive-months vs unique drives vs tickets |
| `src/warmup_secom.py` | Week 0 |
| `tests/` | fast tests (`python -m pytest -q`) on fake data (labels, leakage, metrics, splits) |

**Demo (if you can share a screen):**
- Open [monthly/2019-11/report.html](monthly/2019-11/report.html). Walk through:
  1. the KPI tiles;
  2. the per-model table (validation promise vs real outcome);
  3. one alarmed MB1 drive and its reasons.
- Then show `python run.py --month 2019-11` and `configs/default.yaml`.
- If there's no screen, use the slide deck.

**Read these files once yourself:**
- `src/label.py` (30 lines)
- `period_for_month` and `assign_pools` in `src/train.py`
- the top docstring of `src/evaluate.py`

Then you can answer "show me how you avoided leakage" from your own memory of the code.

---

## 13. Limitations and what you'd do next

**Limitations (say them before you're asked):**
- **Drive-level field SMART, not die/block test data.** Vendors are anonymised, so attribute meanings
  are interpretations.
- **Labels are trouble tickets, not physical failure analysis.** A ticket may be triggered by the same
  SMART event the model sees, hence the 1-day lead.
- **Thresholds come from a sampled validation set**, so they are noisy and they age when the failure
  mix changes.
- **High-precision alarms work only for MB1** (and MA1 while it had failures).
- **Not done:** no hyper-parameter search; WEFR is simplified (step 6), with no with/without-selection
  comparison.

**Next steps:**
- A **cost-aware threshold** (cost of a false alarm vs a missed failure).
- **Cross-vendor generalisation**: train on 2 vendors, test on the 3rd, using the 7 shared attributes.
- **Non-SMART signals** for the silent modes: firmware/controller logs, latency (fail-slow), workload.
- A **chronic-drive suppression list**, and per-mode monthly dashboards.
- **For Micron:** apply the same pipeline to block-level endurance data (error counts per cycle,
  read-retry, Vt shifts) to predict early-life failures and cluster failure signatures.

---

## 14. Hard questions: innovation, WEFR, leakage, model choice

**"This just compares standard algorithms. Where is the innovation?"**
> "The algorithms are standard, and I don't claim a new one. The reproduction gave me a trusted baseline.
> My contribution is in what I asked next: how early does the alarm really fire, which different failures
> are hidden behind one label, and does the sampled estimate hold on the whole fleet? The answers changed
> the conclusion: one day instead of thirty, and 73% instead of 81.5%."

**"Is WEFR your invention?"** No. WEFR is the paper's method, and it builds on existing ensemble feature
selection. Mine is a simplified version with four rankings. RRF was a small extra test.

**"Did feature selection help?"** "I didn't run that ablation, so I can't say. It makes the model smaller
and easier to explain. 25 of the 30 MB1 features are the same in all three months, so it is stable."

**"Is any future information still used?"** Be ready for this one:
- Healthy training drives are those that never fail **through December 2019**. On the training date you
  would not know that. Failed drives also keep only their last 120 days, which depends on a later ticket.
- The choice of usable and constant columns looks at the whole two years (missing rates, not labels).
- The ALARM rule was changed after seeing a test month (section 9).
- What is clean: every drive is scored in the final test, and no label from the test month is used to train
  or to set a threshold. A strict rerun would pick training drives using only tickets known by then.
- I haven't measured the size of these effects. I expect them to be small, as 3.4% of drives ever fail.

**"Why not deep learning?"** With one day of signal, a longer sequence probably has little to learn from.
Published tabular studies (Grinsztajn 2022; McElfresh 2023) found trees hard to beat, and tuning often more
important than the model family. Newer tabular models claim to pass trees, so it is a fair next test. I
haven't run it.

**"What would unsupervised learning add?"** Without labels, Isolation Forest or an autoencoder flags unusual
drives. Unusual is not the same as failing, so with labels I would add its score as a feature. Clustering
the SHAP vectors is already an unsupervised step, though the scores come from a supervised model.

**"Is the ticket caused by your feature?"** Possibly, and I can't rule it out: a bad-block burst may trigger
the ticket. Then the model partly learns the ticket rule. That fits the 1-day lead time, and it is why I say
"detection".

**"Is the MC1 wear mode proven?"** No. Failing drives have 1.2–5× the erase count of healthy drives of the
same age, in a one-off check that is not scripted yet. That is an association: heavier workload could cause both. It is a lead for failure analysis.

**"Your biggest mistake?"** Two good stories: the sampled precision (section 9), and the recall unit (5.6).
In both, two of my own numbers disagreed, and the cause had to be traced instead of picking the nicer one.

**Never say**

| Don't say | Say |
|---|---|
| "We predict failure 30 days ahead" | "The label is 30 days; the real warning is about 1 day" |
| "512 drives failed" | "512 drive-months, 354 unique drives" |
| "500K+ SSDs" | "475K in the files I processed" |
| "I implemented WEFR" | "a simplified WEFR-style ranking" |
| "RF beats XGBoost" | "they tie on MB1; RF matches the paper" |
| "SMART can't predict MC1" | "I found no reliable signal in SMART for MC1" |
| "I found the root cause" | "I found a pattern for failure analysis to check" |

**Five-day revision plan.** Day 1: sections 0–3. Day 2: section 4, redoing the worked examples by hand.
Day 3: sections 5–6, especially 5.6. Day 4: sections 7–9. Day 5: sections 10, 11 and 14 aloud.
