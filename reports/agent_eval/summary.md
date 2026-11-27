# Agent evaluation

Planted cases solved per version. New findings: the report does not show it. Connecting: known facts in different places. Silent: adding nothing (or claiming nothing false) is right. The interval covers chance only, not how realistic the cases are.

## dev (may have been used to tune rules and prompts)

| Version | New findings | Connecting | Silent | All | 95% interval | Same answer when repeated | Extra items | Refused drafts per case | Failed or stopped | Seconds (median, worst) | Cost | Real days with an addition |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 30/50 | 0/20 | 30/30 | 60/100 | 46%–72% | 50/50 | 6 | 0.0 | 0 | 1, 1 | $0.000 | 3/5 |
| template | 34/50 | 20/20 | 30/30 | 84/100 | 71%–92% | 50/50 | 6 | 0.0 | 0 | 1, 1 | $0.000 | 4/5 |
| single | 19/25 | 9/10 | 13/15 | 41/50 | 69%–90% | – | 0 | 0.6 | 2 | 19, 62 | $0.275 | 4/5 |
| agent | 12/25 | 10/10 | 12/15 | 34/50 | 54%–79% | – | 7 | 0.7 | 0 | 38, 79 | $0.561 | 4/5 |

| Case | rules | template | single | agent |
|---|---|---|---|---|
| rate | 10/10 | 10/10 | 5/5 | 1/5 |
| unreported | 10/10 | 10/10 | 5/5 | 5/5 |
| ratio | 0/10 | 4/10 | 5/5 | 5/5 |
| group_known | 10/10 | 10/10 | 4/5 | 0/5 |
| group_new | 0/10 | 0/10 | 0/5 | 1/5 |
| drop_before | 0/10 | 10/10 | 5/5 | 5/5 |
| extreme_steady | 0/10 | 10/10 | 4/5 | 5/5 |
| none | 10/10 | 10/10 | 5/5 | 5/5 |
| chance | 10/10 | 10/10 | 5/5 | 5/5 |
| same_day | 10/10 | 10/10 | 3/5 | 2/5 |

Warning: these results come from different prompt or code versions.

## test (other days; final numbers only)

| Version | New findings | Connecting | Silent | All | 95% interval | Same answer when repeated | Extra items | Refused drafts per case | Failed or stopped | Seconds (median, worst) | Cost | Real days with an addition |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 30/50 | 0/20 | 30/30 | 60/100 | 46%–72% | 50/50 | 6 | 0.0 | 0 | 1, 1 | $0.000 | 4/5 |
| template | 34/50 | 20/20 | 30/30 | 84/100 | 71%–92% | 50/50 | 6 | 0.0 | 0 | 1, 1 | $0.000 | 5/5 |

| Case | rules | template |
|---|---|---|
| rate | 10/10 | 10/10 |
| unreported | 10/10 | 10/10 |
| ratio | 0/10 | 4/10 |
| group_known | 10/10 | 10/10 |
| group_new | 0/10 | 0/10 |
| drop_before | 0/10 | 10/10 |
| extreme_steady | 0/10 | 10/10 |
| none | 10/10 | 10/10 |
| chance | 10/10 | 10/10 |
| same_day | 10/10 | 10/10 |
