# Explaining the project to engineers (electrical / device / test background)

*For the interview. The full technical detail is in [interview_guide.md](interview_guide.md); this file
is about **how to say it** to people who know NAND and testing better than you, and machine learning less.*

**Three rules**
1. **Speak their language.** Every ML word has a test-engineering equivalent (section 2). Use theirs.
2. **Physics first, model second.** Start each answer with what happens inside the drive, then say what
   the model does with it.
3. **Know where your knowledge stops.** Say: "I learned this to interpret the data; I'm not a device
   physicist." Then ask them a question. Engineers respect this far more than a confident mistake.

Contents
1. What to learn before the interview (the physics they will ask about)
2. Translation table: ML words → test-engineering words
3. The 2-minute introduction in plain words
4. One drive, start to finish (the whiteboard example)
5. Each step explained without ML jargon
6. Questions an engineer is likely to ask, with answers
7. What to draw, what to show, what to avoid
8. A one-week preparation plan

The physics here is textbook-level and generic, not specific to any vendor's product. Check any detail you
plan to state confidently against a NAND reference (for example a NAND flash reliability survey or a
datasheet) before the interview.

---

## 1. What to learn before the interview

Ranked by how likely it is to come up. For each one, be able to explain it in **two sentences** and link it
to **something in your project**.

### 1.1 How a NAND cell stores data, and why it wears out
- A cell stores **charge** in a floating gate or a charge-trap layer. The charge shifts the cell's
  **threshold voltage (Vt)**. Reading means checking which voltage window the Vt falls in.
- SLC stores 1 bit (2 levels), MLC 2 bits (4 levels), **TLC 3 bits (8 levels)**, QLC 4 bits (16 levels).
  More levels in the same voltage range means **smaller margins** between them.
- Every program/erase (P/E) cycle pushes electrons through a thin oxide and damages it a little. Charge gets
  trapped and the oxide leaks more. The **Vt distributions widen and shift**, neighbouring levels start to
  overlap, and reads return wrong bits.
- **Project link:** MC1 and MC2 are TLC, and MC1's biggest failure mode is linked to a high erase count.
  That is why that mode is plausible physically.

### 1.2 Other error mechanisms
| Mechanism | What happens | Gets worse with |
|---|---|---|
| **Retention loss** | stored charge leaks out over time | heat, wear |
| **Read disturb** | reading a page slightly programs its neighbours | many reads of one block |
| **Program disturb** | programming one cell disturbs nearby cells | dense layout, wear |
| **Temperature** | hot cells leak faster; cross-temperature reads shift Vt | data-center hot spots |
- **Project link:** MC2's failure modes include temperature together with media errors.

### 1.3 Errors are normal; ECC hides them until it can't
- Every page carries **ECC** (BCH or, in newer drives, LDPC). Small numbers of wrong bits are corrected
  silently. The share of wrong bits before correction is the **raw bit error rate (RBER)**, and it rises
  with P/E cycles.
- If a read fails, the controller can **read again at shifted reference voltages** ("read retry"), and LDPC
  can use extra soft reads.
- When everything fails, the host sees an **uncorrectable error** (SMART 187), or a background scan finds
  one (SMART 198).
- **Project link:** SMART only shows the *end* of this chain. RBER and retry counts, which a device team
  has, show the problem much earlier. This is your best "why Micron's data would do better" argument.

### 1.4 Bad blocks and spare blocks
- You can program a page but only erase a whole **block**. A block that fails to program or erase, or has
  too many errors, is **retired**, and the controller replaces it from a pool of **spare (reserved)
  blocks**. When spares run out, the drive becomes read-only or fails.
- SMART: reallocated sectors (5) ↑, reserved/spare blocks (170, 180) ↓, runtime bad blocks (183) ↑,
  program/erase fail counts (171/172, 181/182) ↑.
- **Project link:** this is the MB1 signal. On the day before the ticket, 64% of failing MB1 drives show a
  simultaneous jump in 5, 180 and 183 (healthy drives: 0%).

### 1.5 What the controller does to the NAND
- **Wear-levelling** spreads erases over all blocks.
- **Garbage collection** moves valid pages out of a block before erasing it, so the NAND is written more
  than the host asked: **write amplification**.
- **Over-provisioning** is extra hidden capacity that lowers write amplification and holds spares.
- **Power-loss protection (PLP)**: capacitors that let the drive save data in flight when power drops.
- **Project link:** the MC1 drives in the wear mode have 1.2–5× the erase count of same-age healthy drives
  (one-off check). Heavier workload or higher write amplification are two possible reasons; you can't tell
  which from SMART. Vendor A has a PLP failure mode.

### 1.6 Reliability statistics
- **Bathtub curve**: early-life failures (falling rate), useful life (flat), wear-out (rising rate).
- **Weibull** distribution: shape β < 1 means early-life failures, β ≈ 1 random, β > 1 wear-out.
- **AFR** (annualised failure rate), **MTBF**, **DPPM** (defects per million).
- **Burn-in / screening**: stress parts early to remove early-life failures before shipping.
- **Project link:** MC1's wear-mode drives fail with their normalised wear indicator still around 95 (100 =
  new). That looks more like early wear-out of a weak subpopulation than end of rated life. Be ready to
  call it a hypothesis.

### 1.7 What SMART is, and what it can't see
- SMART is a few dozen counters per drive, read **once a day**, with **vendor-specific** meanings.
- It does not see controller or firmware bugs, power-circuit or solder faults, or problems that develop
  within hours. Those are your "silent" failure modes.

### 1.8 Your own feature names
Know what each attribute in your top features means, by number. The table is in
[interview_guide.md §2.2](interview_guide.md#22-smart). Always say "usually means", because vendors differ.

---

## 2. Translation table: ML words → test-engineering words

| ML word | Say instead | Example |
|---|---|---|
| Classification model | an automatic **pass/fail screen** | "it screens every drive every day" |
| Feature | a **measured or derived parameter** | "the change in bad blocks over 7 days" |
| Feature engineering | building **delta and trend parameters** | "today minus 7 days ago" |
| Label | the **outcome**: did a failure ticket follow within 30 days | |
| Score (0–1) | a **risk index**, not a probability | |
| Threshold | the **test limit** | "above 0.64 → alarm" |
| Choosing the threshold on validation | **setting the limit on a correlation lot**, then freezing it | |
| False positive / false alarm | **overkill**: a good unit rejected | |
| False negative / missed failure | **escape** (underkill): a bad unit passed | |
| Precision | "of the drives we flag, how many really fail" = 1 − overkill share | "73 of 100 flagged drives fail" |
| Recall | "of the drives that fail, how many we flagged" = 1 − escape share | "about one in three per month" |
| F0.5 | a score that **penalises overkill twice as much** as escapes | |
| Class imbalance | a **rare** outcome: 0.2 to 3 "failing" records per 1,000 (0.02–0.29%) | |
| Downsampling | using **fewer good units** to teach the screen, never to test it | |
| Overfitting | a limit **tuned to one lot** that fails on the next | |
| Time-based split | **set up on older lots, verify on newer lots** | |
| Data leakage | **using information you wouldn't have at test time** | "using the failure ticket to predict the failure" |
| Drift | a **process shift** or a change in field conditions | "MC1 failures rose from ~150 to ~1,000 a month" |
| Random Forest | **100 troubleshooting flowcharts that vote** | |
| Boosting (XGBoost) | flowcharts built **one after another, each fixing the last one's mistakes** | |
| Feature importance | which parameters the screen **relies on most** | |
| SHAP | a **per-drive Pareto** of why it was flagged; the bars add up to the risk index | |
| Clustering | **binning failures by signature** without being told the bins | |
| Validation set | a **qualification lot** used only to set the limit | |
| Test set | **production lots never seen** while setting up | |

**Overkill and escape are your strongest words.** Every test engineer already thinks in them, so
precision and recall become obvious immediately.

---

## 3. The 2-minute introduction in plain words

Practise this out loud with a timer. Draw section 4 while you talk if there is a whiteboard.

> "Data centers run hundreds of thousands of SSDs, and a few fail every day. The question is: **can we flag
> a drive before it fails, without pulling too many good ones?** In test language: low escapes, but very
> low overkill.
>
> I used Alibaba's public data: daily SMART logs from 475,000 SSDs over two years, six drive models from
> three vendors, plus the failure tickets. SMART is the set of health counters a drive reports about
> itself, like reallocated sectors, spare blocks left and uncorrectable errors.
>
> First I reproduced a published paper. For each drive and day I computed the counters and **how fast they
> were changing**, because bad blocks tend to appear in bursts before failure. A tree-based model learned
> which patterns came before failure. I set the alarm limit on older data and tested on later months only,
> the way you'd set a limit on one lot and verify it on the next.
>
> On the best drive model, **73 of every 100 drives it flags really fail within 30 days**, close to the
> paper's 75. That's about 20 false alarms a month in a fleet of 41,000 drives.
>
> Then I asked three engineering questions. **How much warning is there?** Usually one day: a burst of
> bad blocks appears, then the drive fails. Good enough to move the data, not enough to plan maintenance.
> **Do all failures look the same?** No. Sorting failures by why the model flagged them gave distinct
> signatures. In one TLC drive model, most failures in its 2019 surge share a high-erase-count signature,
> which looks like early wear-out. **Can it run automatically?** One command scores the whole fleet each
> month and writes a report with the reasons for each flagged drive.
>
> Where it **doesn't** work is just as important. For four of the six drive models, failing drives rarely
> show any change in their error counters beforehand, so I made the system stay silent there instead of
> raising thousands of false alarms.
>
> With die- or block-level data, like raw bit error rates against cycles, the same approach should catch
> problems much earlier than drive-level SMART can."

Then **stop and ask**: "Which part would you like me to go deeper on?" Let them choose. It turns the
interview into a conversation.

---

## 4. One drive, start to finish (the whiteboard example)

Draw two lines over time: the bad-block count and the model's risk index (illustrative numbers):

```
reallocated sectors (SMART 5)
   8 |                                      ●
     |                                      |
   0 |●──●──●──●──●──●──●──●──●──●──●──●──●─┘
risk index
 0.9 |                                      ●   ← above the limit: ALARM
 0.64|- - - - - - - - - - - - - - - - - - - - - - limit (set on older data)
 0.05|●──●──●──●──●──●──●──●──●──●──●──●──●─┘
      Sep 11 ............................. Oct 10  Oct 11 = failure ticket
```

Say, in order:
1. "Every day, the drive reports its counters." (top line)
2. "I add how much each counter changed in 1, 7 and 30 days. Here, +8 sectors in one day."
3. "The model turns all parameters into one risk index." (bottom line)
4. "The limit was set on earlier months. On 10 October the index crosses it: alarm."
5. "The ticket came on 11 October, within 30 days, so this alarm counts as correct. Lead time: 1 day."
6. "The explanation for this drive says: mostly the jump in reallocated sectors."

The picture also answers the hardest question by itself: **the line is flat until the last day**. That is
why the warning is one day, not thirty.

---

## 5. Each step explained without ML jargon

| Step | Plain explanation | The engineering reason |
|---|---|---|
| **Labelling** | A day is marked "failing" if a failure ticket follows within 30 days. Days after the ticket are deleted. | Logs continue after a ticket. Keeping them would let the screen see the answer. |
| **One model per drive model** | Each drive model gets its own screen. | Vendors report different counters and define them differently; only 7 are shared. |
| **Daily grid** | Missing days are filled for up to 5 days. | So "7 days ago" really means 7 calendar days. |
| **Change parameters** | Today minus 1, 7 and 30 days ago, and the biggest single-day jump in a week. | A drive stable at 50 bad blocks is fine; one that gained 10 yesterday is not. |
| **Parameter ranking** | Four methods vote on which parameters matter; the 30 with the best average rank are kept. | Different methods have different blind spots; averaging the ranks is more robust than trusting one. |
| **Fewer good drives in training** | Training uses 10 good-drive days per failing-drive day. Testing uses the real ratio. | Otherwise the screen learns "always pass". Testing on the real ratio keeps the overkill count honest. |
| **Time split** | Set up on Jan 2018 – spring 2019, set the limit on the following months, verify on Sep–Nov 2019. There's a 30-day gap between each. | The gap stops an outcome from the test months leaking into setup. |
| **Two limits** | ALARM: at least 50% of flagged drives failed when the limit was set. WATCH: at least 20%. | If no limit reaches 50%, there is no ALARM at all for that drive model. |
| **Whole-fleet check** | Each month every drive is scored and checked against the real tickets. | Estimates from a sample were too optimistic (81.5% vs the true 73%). |
| **Explanations** | For each flagged drive, which parameters pushed its index up, and by how much. | An engineer needs a reason to act on, not just a number. |
| **Failure signatures** | Failed drives are sorted into groups by those explanations. | Like binning failures by signature in failure analysis. |

### How a Random Forest decides, in one minute
> "Imagine a troubleshooting flowchart: is the 7-day change in bad blocks above 2? If yes, are spare blocks
> below 90? Each path ends in 'fails' or 'healthy'. The model builds 100 such flowcharts. Each sees a
> random part of the data and a random subset of the parameters, so they make different mistakes. For a
> new drive, all 100 vote, and the share of 'fails' votes is the risk index."

### Why not just set a limit on one counter?
> "I can, and for MB1 a rule like 'bad blocks jumped today' would catch much of it. The model adds value
> where several weak signals combine, such as reserved blocks dropping *and* errors rising, and it finds
> the right limits automatically for every drive model. The honest point is that for MB1 most of the
> signal is in a few counters, which the explanations also show."

---

## 6. Questions an engineer is likely to ask, with answers

### Physics and data
1. **"What does SMART 5 / 180 / 183 / 187 mean?"** Reallocated sectors, unused reserved (spare) blocks,
   runtime bad blocks, uncorrectable errors reported to the host. "Usually", because vendors differ.
2. **"Why does a bad-block burst come before failure?"** When blocks start failing to program or erase,
   the controller retires them and uses spares. A sudden burst suggests a weak die or plane, or a wider
   media problem. When spares run low, the drive goes read-only or is flagged as failed.
3. **"Why is TLC worse?"** 8 voltage levels instead of 4 in the same window: smaller margins, so it
   tolerates less oxide damage and fewer P/E cycles.
4. **"Raw or normalised values?"** Both. Raw is the actual count. Normalised is the vendor's health scale
   (100 usually means new). Their definitions differ by vendor, which is one reason for a model per drive
   model.
5. **"What is a 'failure' here?"** A trouble ticket from Alibaba's operations, not a lab failure analysis.
   Some tickets are probably triggered by the same error burst the model sees.
6. **"How much data?"** 273 million daily records, 475,000 drives, 16,305 of which failed over two years.
7. **"Did you check data quality?"** Yes: 14 days missing, gaps up to 5 days, logs continuing after the
   ticket, and repeat tickets per drive (I use the first).

### Method
8. **"Why not a fixed threshold on one counter?"** See section 5. It's a fair baseline. I'd show the
   comparison if asked to go further (not done yet).
9. **"How do you know it's not just memorising drives?"** I held out half of the healthy drives, never
   used in training. They got false alarms as rarely as the trained-on ones.
10. **"How do you avoid using future information?"** Setup uses only data before the test month, with
    30-day gaps, and the limit is frozen before the test. I'll also tell you what isn't perfect: the
    healthy training drives were chosen as drives that never failed during the whole dataset. A deployed
    system wouldn't know that yet.
11. **"Why 30 days?"** It's the paper's definition, used so I could compare. My lead-time analysis showed
    the real warning is about 1 day.
12. **"Why these 30 parameters?"** Four ranking methods voted; the same 25 of 30 were chosen in all three
    months. I didn't test "all parameters vs 30", so I don't claim the selection improved accuracy.

### Results
13. **"What's your accuracy?"** "Accuracy would mislead: saying 'healthy' for every drive is 99.8%
    accurate. What matters is overkill and escapes: 73% of flagged drives fail, and I catch about a third
    of failing drives per month, or 70% of the drives that had a ticket in the test months."
14. **"How many false alarms is that?"** About 20 a month in ~41,000 MB1 drives, around 0.05% of healthy
    drives. Many come from a few drives that alarm again every month: a natural "inspect once" list.
15. **"Why doesn't it work for the other drive models?"** Only 5–21% of their failing drives move any error
    counter beforehand. For MC1 it's 5% of failing drives vs 4% of healthy ones: the counters can't tell
    them apart. I tried five ways to improve and the paper's own extra features; none made those drive
    models reliable.
16. **"Then what would you use?"** Data SMART doesn't have: controller and firmware logs, latency, workload,
    and for a NAND team, die- or block-level data such as RBER, retry counts and Vt shifts.
17. **"Is one day of warning useful?"** In a data center with replicated data, yes: 24 hours is enough to
    copy the data off and replace the drive. It's not enough for planned maintenance.
18. **"The paper got better numbers. Why?"** On MB1 I'm within 2 points. For the others: the paper used
    Alibaba's internal data and slightly different months, and my evaluation is stricter (the whole fleet,
    not a sample). I can't confirm the exact cause.

### Failure modes
19. **"How did you find the failure modes?"** For each failed drive I took the breakdown of why the model
    scored it high. Drives with similar breakdowns were grouped, like binning by failure signature.
20. **"Is the TLC wear mode real?"** It's a hypothesis. Those drives were erased 1.2–5 times as often as
    healthy drives of the same age, and failed with ~95% of rated wear left. Next questions: their workload,
    write amplification, and whether they came from one batch or firmware version. Those need failure
    analysis.
21. **"What would you do if you joined our team?"** Apply the same discipline to device data: set up on
    older lots and verify on newer ones, count overkill and escapes, explain every flag, bin failure
    signatures, and automate the report. Then *learn from you* which parameters matter physically.

### About you
22. **"You have no device background. Why should we trust your interpretation?"** "I don't ask you to. The
    model gives you a short list with reasons in SMART terms. You decide what the physics is. My job is to
    make the data trustworthy and fast to review."
23. **"What was hardest?"** My own numbers disagreed twice: a sampled estimate vs the whole fleet (81.5% vs
    73%), and two different recall counts (32% vs 70%). Both times I traced why instead of picking the
    nicer number.

When you don't know: **"I don't know, but here's how I'd find out"**, then name the data or experiment.
Never guess physics.

---

## 7. What to draw, what to show, what to avoid

**Draw** (whiteboard or slide): the drive example from section 4. It explains the label, the features, the
limit, the lead time and the reasons in one picture.

**Show** (if you can share a screen):
1. the SMART-visibility bar chart: "why it works for one drive model and not the others";
2. the lead-time chart: "the index is flat, then spikes on the last day";
3. one flagged drive in the monthly report, with its reasons.

**Avoid**
| Don't | Do |
|---|---|
| "gradient boosting minimises log loss…" | "flowcharts built one after another, each fixing the last one's mistakes" |
| "AUC of 0.9" | "73 of 100 flagged drives really fail" |
| "we predict failures 30 days ahead" | "the real warning is about a day" |
| explaining every model you tried | "I compared four; the paper's model was as good as any" |
| "the model found the root cause" | "it found a signature for failure analysis to check" |
| answering a physics question you're unsure of | "I'm not sure. Would it be X? How does your team look at it?" |

**Units**: always say "drives", "per month" and "out of how many". Engineers will ask for the
denominator.

---

## 8. A one-week preparation plan

| Day | Task |
|---|---|
| 1 | Section 1.1–1.4. Explain each out loud in two sentences with its project link. |
| 2 | Section 1.5–1.8. Learn the SMART IDs of your top MB1 features by heart. |
| 3 | The translation table (section 2). Re-tell your results using only test words. |
| 4 | The 2-minute introduction (section 3). Record yourself and listen back. Cut anything you can't explain. |
| 5 | Draw section 4 from memory in 3 minutes, explaining as you go. |
| 6 | Questions in section 6: answer each in under 45 seconds. Mark the ones you stumble on. |
| 7 | A mock interview with a friend who isn't in ML. Every time they look lost, simplify that sentence. |

**The test of a good explanation:** an electrical engineer who has never trained a model could repeat back
what you did, why it works for MB1, and why it doesn't for MC1.
