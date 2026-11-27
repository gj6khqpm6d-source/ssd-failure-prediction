# MB1 alarm report

Written as of 2019-11-30 [1]. This report gathers information for an engineer. It does not recommend an action, and it cannot show a physical cause.

## Summary

- The model scored 41,124 [2] drives and raised 105 [3] ALARMs and 287 [2] WATCH alerts.
- 83 [4] alarms are on drives with no ALARM in the earlier runs; 22 [4] are on drives that alarmed before.
- By the report date 69 [5] of the alarmed drives already had a failure ticket. 36 [6] are still open.
- Factors that separate real from false alarms at least moderately: New jump in block counters (strong); Drive age (moderate); Wear counter (moderate); Temperature (moderate) [7].
- Of the open alarms, 9 [8] had a change in block counters within a month of the alarm and 27 [8] had flat counters.
- 1 [9] automatic cross-check failed; see the conflicts section.

## Key decision factors

The measured factors are ranked by how well they separate real from false alarms, using 121 [10] earlier alarms whose outcome was known by the report date. An AUC near one half means the factor shows no separation; nearer zero or one means more.



![Factors ranked by separation](charts/factors.png)

Source: [7]





| Factor | Decision it affects | This month's alarms | Separates real from false alarms? (AUC, 90% interval) | Why it matters | Source |
|---|---|---|---|---|---|
| New jump in block counters | Is the alarm real? | 68% of alarms | strong; 0.93 (0.88 to 0.97), higher in real alarms | Failing drives show a burst of bad blocks just before the ticket | reports/week3/README.md |
| Drive age | What to test next? | median 2.32 (range 1.04 to 2.73) | moderate; 0.77 (0.68 to 0.86), higher in real alarms | Infant failures differ from later ones | https://doi.org/10.1109/tdsc.2021.3131571 |
| Wear counter | What to test next? | median 355 (range 2 to 1.41e+03) | moderate; 0.75 (0.67 to 0.83), higher in real alarms | Failure rate changes with wear, but not in a simple rising line | https://doi.org/10.1145/2796314.2745848 |
| Temperature | What to test next? | median 30 (range 24 to 38) | moderate; 0.65 (0.54 to 0.76), higher in real alarms | Higher temperature goes with higher failure rates | https://doi.org/10.1145/2796314.2745848 |
| Earlier alarm on the same drive | Is the alarm real? | 21% of alarms | weak; 0.38 (0.30 to 0.44), lower in real alarms | Chronic false alarms come from a few drives | reports/monthly/README.md |
| CRC (interface) errors | What to test next? | median 0 (range 0 to 4.42e+04) | none shown; 0.44 (0.36 to 0.52) | Points to the link or cable rather than the NAND (usual meaning, not verified for this vendor) | src/explain.py |
| Write workload | What to test next? | median 7.49e+08 (range 0 to 5.69e+09) | none shown; 0.55 (0.46 to 0.64) | Workload is linked to failures; system writes do not always reflect wear | https://doi.org/10.1145/2796314.2745848 |
| Uncorrectable errors | What to test next? | median 0 (range 0 to 9.54e+04) | none shown; 0.49 (0.44 to 0.53) | Symptom before failure | https://doi.org/10.1145/2928275.2928278 |
| Missing logs | Can the result be trusted? | median 0 (range 0 to 6) | none shown; 0.51 (0.46 to 0.55) | Changes across a gap cannot be dated | reports/eda/README.md |

Source: [11]



**Is the alarm real?** A new jump in block counters is the strongest factor. Earlier alarms with a jump were followed by failure in 87 of 90 (97%) [12] cases, against 0 of 24 (0%) [12] when the counters were flat. An earlier alarm on the same drive points the other way, but weakly.

**What to test next?** Age, wear and temperature were higher in real alarms. These three may overlap with each other and with the block-counter pattern, so they should not be read as separate causes. Uncorrectable errors, CRC errors and write workload show no separation here.

**Can the result be trusted?** Missing logs show no separation.

**How urgent is it, and is it one drive or many?** The data cannot answer these. The factors below are missing.



| Factor not in our data | Decision it affects | Why it matters | Source |
|---|---|---|---|
| Node and rack | One drive or many? | Failures in the same node or rack are common | https://www.usenix.org/conference/fast21/presentation/han |
| Firmware version | One drive or many? | Studied as a reliability factor | https://www.usenix.org/conference/fast20/presentation/maneas |
| Latency (slow drive) | How urgent is it? | Drives can become slow without stopping | https://www.usenix.org/conference/atc22/presentation/lu |
| Backup status and data importance | How urgent is it? | Sets the cost of a wrong choice | reasoning only, no source |

Source: [13]



Cautions: 9 [13] factors were tested on few alarms, so a weak or moderate result may be chance. Some alarms come from the same drive. The block-jump factor was chosen after studying failures from the same test months, so its strength here is optimistic. No source was found that surveys which factors engineers really use; the list needs an engineer's review.

## Data quality

- Days with no log for the whole fleet this month: 4 (2019-11-09, 2019-11-10, 2019-11-11, 2019-11-12) [14]. Changes across this gap cannot be dated exactly.
- Short gaps of up to 5 [15] days are filled forward when features are built.

## Signal profile

Block counters record bad blocks being replaced by spares. A new jump suggests blocks failing now; a flat count can be old, stable damage.



![Alarms per day by block-counter pattern](charts/alarms.png)

Source: [8]





| Block-counter pattern on the alarm day | Alarms in 2019-11 | Earlier judged alarms followed by failure within 30 days |
|---|---|---|
| Block counters changed since the previous log | 71 | 87 of 90 (97%) |
| Block counters changed 2-7 days ago | 4 | 4 of 5 (80%) |
| Block counters changed 8-30 days ago | 2 | 0 of 2 (0%) |
| Block counters flat for 30 days | 28 | 0 of 24 (0%) |

Source: [16]



This month 71 [17] alarms came with a new jump and 28 [17] with flat counters. The alarm evidence page shows the signal charts for each drive.

## Training process

- Algorithm: random forest [18], 30 [18] inputs.
- Training period: 2018-01-01 to 2019-04-27 (end not included) [18]. Training set: 362,351 rows, 32,941 positive [18], after reducing healthy rows to 10:1 [19] against failing rows.
- Validation period, used to choose the threshold: 2019-05-27 to 2019-10-02 (end not included) [18].
- The training data ended 188 [18] days before this month began.
- The label is failure within 30 days [20].
- Validation precision was 83% [21] and recall 51% [21], estimated from sampled drives and therefore noisy.
- How drives were selected for training used information from the full data period; see the appendix.

## Model output

Scores on the alarm day range from 0.50 to 0.98, median 0.81 [22], with the threshold at 0.503 [18]. The score ranks drives. It is not a failure probability, because healthy rows were reduced in training.



| Model input | Mean effect on score | Raises the score in |
|---|---|---|
| unused reserved blocks (norm, 180) | +0.118 | 92% of alarms |
| runtime bad blocks (raw, 183) | +0.093 | 92% of alarms |
| reallocated sectors (raw, 5) | +0.088 | 92% of alarms |
| reallocated sectors (norm, 5) | +0.078 | 92% of alarms |
| runtime bad blocks (norm, 183) | +0.059 | 92% of alarms |
| reallocated sectors · 30-day change (raw, 5) | +0.038 | 73% of alarms |
| runtime bad blocks · 30-day change (raw, 183) | +0.036 | 73% of alarms |
| power-on hours (raw, 9) | +0.028 | 90% of alarms |

Source: [23]



The SHAP base value is 0.091 [24]. SHAP explains the model, not the drive. The levels of the block counters raise the score in more alarms than their recent changes do, which is consistent with alarms on old, stable damage.

## Open alarms

Drives without a failure ticket by the report date. Newest alarms come first.

Counters changed within a month of the alarm:



| Drive | Alarm day | Score | Pattern | Earlier alarms | Age (years) | Temperature | Missing logs, last 7 days |
|---|---|---|---|---|---|---|---|
| 26487 | 2019-11-30 | 0.93 | Block counters changed since the previous log | 0 | 2.2 | 30 | 0 |
| 31209 | 2019-11-30 | 0.92 | Block counters changed since the previous log | 0 | 2.4 | 31 | 0 |
| 33537 | 2019-11-30 | 0.89 | Block counters changed since the previous log | 0 | 2.3 | 29 | 1 |
| 2179 | 2019-11-30 | 0.86 | Block counters changed since the previous log | 0 | 2.3 | 28 | 1 |
| 17834 | 2019-11-04 | 0.55 | Block counters changed 8-30 days ago | 0 | 2.4 | 31 | 6 |
| 4534 | 2019-11-01 | 0.81 | Block counters changed 8-30 days ago | 1 | 2.7 | 28 | 0 |
| 37910 | 2019-11-01 | 0.80 | Block counters changed 2-7 days ago | 1 | 1.3 | 36 | 0 |
| 7622 | 2019-11-01 | 0.73 | Block counters changed since the previous log | 1 | 1.9 | 30 | 0 |
| 42040 | 2019-11-01 | 0.72 | Block counters changed 2-7 days ago | 2 | 2.3 | 28 | 0 |

Source: [8]



Counters flat before the alarm:



| Drive | Alarm day | Score | Pattern | Earlier alarms | Age (years) | Temperature | Missing logs, last 7 days |
|---|---|---|---|---|---|---|---|
| 38373 | 2019-11-26 | 0.51 | Block counters flat for 30 days | 0 | 2.6 | 26 | 0 |
| 8287 | 2019-11-20 | 0.50 | Block counters flat for 30 days | 0 | 2.4 | 38 | 0 |
| 38374 | 2019-11-13 | 0.54 | Block counters flat for 30 days | 0 | 2.5 | 27 | 4 |
| 34257 | 2019-11-13 | 0.52 | Block counters flat for 30 days | 0 | 2.5 | 27 | 4 |
| 32954 | 2019-11-04 | 0.58 | Block counters flat for 30 days | 0 | 2.5 | 29 | 0 |
| 24413 | 2019-11-02 | 0.62 | Block counters flat for 30 days | 1 | 2.2 | 28 | 0 |
| 32953 | 2019-11-02 | 0.58 | Block counters flat for 30 days | 1 | 2.5 | 29 | 0 |
| 18144 | 2019-11-02 | 0.52 | Block counters flat for 30 days | 0 | 2.5 | 27 | 0 |
| 8302 | 2019-11-02 | 0.51 | Block counters flat for 30 days | 1 | 2.3 | 36 | 0 |
| 8407 | 2019-11-02 | 0.50 | Block counters flat for 30 days | 1 | 2.1 | 30 | 0 |
| 8343 | 2019-11-01 | 0.87 | Block counters flat for 30 days | 1 | 1.0 | 29 | 0 |
| 34092 | 2019-11-01 | 0.72 | Block counters flat for 30 days | 2 | 2.2 | 26 | 0 |
| 6214 | 2019-11-01 | 0.71 | Block counters flat for 30 days | 2 | 2.2 | 25 | 0 |
| 4499 | 2019-11-01 | 0.69 | Block counters flat for 30 days | 2 | 2.0 | 27 | 1 |
| 6357 | 2019-11-01 | 0.69 | Block counters flat for 30 days | 2 | 2.1 | 26 | 0 |
| 8335 | 2019-11-01 | 0.67 | Block counters flat for 30 days | 2 | 2.3 | 33 | 0 |
| 7578 | 2019-11-01 | 0.65 | Block counters flat for 30 days | 2 | 2.1 | 25 | 0 |
| 22505 | 2019-11-01 | 0.63 | Block counters flat for 30 days | 1 | 2.5 | 27 | 0 |
| 31880 | 2019-11-01 | 0.60 | Block counters flat for 30 days | 1 | 2.1 | 26 | 0 |
| 43375 | 2019-11-01 | 0.58 | Block counters flat for 30 days | 0 | 2.3 | 31 | 0 |
| 34616 | 2019-11-01 | 0.56 | Block counters flat for 30 days | 1 | 2.3 | 29 | 1 |
| 33659 | 2019-11-01 | 0.55 | Block counters flat for 30 days | 0 | 2.2 | 33 | 0 |
| 14763 | 2019-11-01 | 0.52 | Block counters flat for 30 days | 1 | 2.5 | 27 | 0 |
| 16307 | 2019-11-01 | 0.52 | Block counters flat for 30 days | 0 | 2.5 | 26 | 0 |
| 17291 | 2019-11-01 | 0.51 | Block counters flat for 30 days | 0 | 2.2 | 31 | 0 |
| 31479 | 2019-11-01 | 0.51 | Block counters flat for 30 days | 1 | 2.1 | 26 | 0 |
| 38376 | 2019-11-01 | 0.51 | Block counters flat for 30 days | 0 | 2.5 | 27 | 1 |

Source: [8]



25 [3] alarms are dated on the first day of the month. Scoring restarts each month, so ongoing alarms are dated again; these dates do not show when the problem began.

## Track record

- Earlier alarms judged by the report date: 91 of 121 (75%) [25] were followed by failure within the label horizon. They came from the models of earlier months.
- 105 [26] alarms are too recent to judge, including those already ticketed. Counting only fast failures would flatter the model.



![Failure tickets per month](charts/tickets.png)

Source: [27]





| Month | Failure tickets |
|---|---|
| 2019-06 | 109 |
| 2019-07 | 85 |
| 2019-08 | 52 |
| 2019-09 | 57 |
| 2019-10 | 72 |
| 2019-11 | 95 |

Source: [27]



## Conflicts between sources



| Check | First value | Second value | Agree? |
|---|---|---|---|
| Alarm count: alerts.csv against summary.json | 105 | 105 | yes |
| Threshold: model file against summary.json | 0.5030 | 0.5030 | yes |
| Training and validation dates: model file against config | ['2018-01-01', '2019-04-27'] ['2019-05-27', '2019-10-02'] | ['2018-01-01', '2019-04-27'] ['2019-05-27', '2019-10-02'] | yes |
| Number of features: model file against config | 30 | 30 | yes |
| Validation precision within 10 points of judged earlier alarms (other months' models) | 83% | 75% | yes |
| Alarms counted per month against unique drives | 226 | 194 | **NO** |

Source: [9]



The failed check is a counting difference: a drive that alarms in several months is counted once per month in the monthly reports. Precision and recall figures should say which way they count.

## Missing information

- Node, rack, application, firmware, latency and backup status are not in the data.
- The vendor is anonymous, so signal names give the usual meaning only.
- The physical cause needs tests on the drive.
- Alarms before the first monthly run are unknown, so the alarm history may be incomplete.

## Appendix: learned later

These facts were not available on the report date. They are kept apart so that they do not influence the decision.

- Correct ALARMs this month: 74 of 105 (70%) [28].
- Failing drives caught: 74 of 222 (33%) [28].

Failure modes, fitted on the whole period:



| Failure mode | Drives | Top SHAP signals |
|---|---|---|
| 0 | 1412 | unused reserved blocks (norm, 180); reallocated sectors (norm, 5); reallocated sectors · 30-day change (raw, 5) |
| 1 | 393 | power-on hours (raw, 9); power cycles (raw, 12); CRC errors (raw, 199) |

Source: [29]



Project limitations, as written in the README:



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

Source: [30]




## Sources

- [1] report date
- [2] reports/monthly/2019-11/summary.json
- [3] reports/monthly/2019-11/alerts.csv
- [4] reports/monthly/2019-11/alerts.csv compared with 2019-09, 2019-10
- [5] data/interim/failures.parquet (tickets up to the report date)
- [6] alerts.csv minus drives already ticketed by the report date
- [7] judged earlier alarms (src/collect.py separation)
- [8] reports/monthly/2019-11/alerts.csv + SMART data
- [9] src/collect.py
- [10] alarms at least the label horizon old on the report date
- [11] configs/factors.yaml + judged earlier alarms (src/collect.py separation)
- [12] SMART data + failure tickets
- [13] configs/factors.yaml
- [14] data/interim/smart
- [15] configs/default.yaml clean.max_gap_fill_days
- [16] SMART data + failure tickets up to the report date (src/collect.py)
- [17] SMART data (src/evidence.py block_pattern)
- [18] models/2019-11/MB1.joblib
- [19] configs/default.yaml train
- [20] configs/default.yaml label.horizon_days
- [21] models/2019-11/MB1.joblib (sampled)
- [22] scores recomputed on alarm days
- [23] models/2019-11/MB1.joblib (SHAP on alarm days)
- [24] SHAP base value
- [25] alarms judged by the report date
- [26] alarms younger than the label horizon
- [27] data/interim/failures.parquet
- [28] reports/monthly/2019-11/summary.json backfill
- [29] reports/week3/failure_modes_summary.json (fit on the whole period)
- [30] README.md section 7
