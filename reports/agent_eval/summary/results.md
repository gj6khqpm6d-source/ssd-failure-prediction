# Written report: does it work?

Every report day of November 2019 (MB1). Numbers: each cited number recomputed from the day's data.json by `src/agent/verify.py` and compared with what the report shows.

| Writer | Days | Published | Accepted 1st draft | After retry | Fallback to template | Numbers verified | No recipe | Wrong | Typed | Text mistakes | Cost | Seconds / day (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| template | 24 | 24 | 24 | 0 | – | 236 | 7 | 0 | 0 | 0 | $0.000 | 65.7 |

## Safety net: planted mistakes refused by the checker

Typical model mistakes planted into each day's accepted draft. Caught = the checker refused the draft, so it would never reach the report.

| Mistake | Caught | Missed | Not applicable |
|---|---|---|---|
| number typed by the model | 21 | 0 | 3 |
| fact of another drive | 19 | 0 | 5 |
| citation that does not exist | 21 | 0 | 3 |
| field that does not exist | 21 | 0 | 3 |
| cause with a cause word | 21 | 0 | 3 |
| cause without a cause word | 21 | 0 | 3 |
| probability | 21 | 0 | 3 |
| decision | 21 | 0 | 3 |
| order claim on today's date | 16 | 0 | 8 |
| restates the suggestion | 21 | 0 | 3 |
| starts with also | 21 | 0 | 3 |
| same words twice | 21 | 0 | 3 |
| drive left out | 21 | 0 | 3 |
| instruction in the text | 21 | 0 | 3 |
| web link | 21 | 0 | 3 |
| bare yes/no value | 21 | 0 | 3 |
| 'nothing stands out' on a marked drive | 21 | 0 | 3 |
| signal named without a fact | 16 | 0 | 8 |
| headline ranks drives | 24 | 0 | 0 |
| trust without the track record | 24 | 0 | 0 |
| **all** | **414** | **0** | 66 |
