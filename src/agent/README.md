# The report agent

The daily report is made by code. The agent may **add** up to three items to it (a short message, a chart, links). It
cannot change or remove anything in the report. If it fails, the report stays as it was.

```
daily report (code) -> agent looks things up -> drafts an item -> sees a picture of it -> submits
                                                        ^                                   |
                                                        +---- problems <---- checker -------+
                                                                              | passes
                                                                     report + additions
```

## Add your key

1. Set it yourself as an environment variable (not in a file, chat or command in a log), then open a new terminal.
   Windows: Start -> "Edit environment variables for your account" -> New -> `DEEPSEEK_API_KEY_SSD_REPORT_AGENT`.
2. Check the settings under `agent:` in `configs/default.yaml`: address, model name, prices, cost limits. The prices are
   only used to estimate cost; compare them with the provider's page before the first run.
3. If the model cannot read images, set `pictures: false`.

Running it sends that day's signals and drive numbers (from the public Alibaba dataset) to the provider.

## Commands

| What | Command |
|---|---|
| One day with the model | `python -m src.agent.run --date 2019-11-20` |
| Several days, one total cost limit | `python -m src.agent.run --date 2019-11-01 --to 2019-11-30` |
| Same, fixed rules, no key | `python -m src.agent.run --date 2019-11-20 --rules` |
| Make the report, then run the agent | `python -m src.daily --date 2019-11-20 --agent model` |
| Compare versions (no report changes) | `python -m src.agent.evaluate --version rules` / `template` / `single` / `agent` |

`src.agent.run` **replaces** the additions already on that day, including the hand-written examples on 1, 13 and 14
November (copies: `reports/chart_samples/handwritten/`). `src.daily` for a past date rebuilds that day and cuts
`alarm_log.csv` after it.

Each run writes `agent_status.json` and `agent_log.json` beside the report. Status: `accepted`, `nothing` (nothing
worth adding), `rejected` (checker), `stopped` (a limit), `failed`, `no_model` (no key).

## Main version and summary

`agent: mode: single` in `configs/default.yaml` is the main version: code runs the same lookups for every drive and one
model call writes the additions (`full` lets the agent choose its lookups). With `summary: true` a second call writes the
written report (section 7, after the visual report):

| Part | Content |
|---|---|
| headline | One sentence: how many alarms and what they share (no ranking of drives) |
| one row per drive | A suggestion chosen by code (check first, watch tomorrow, no action) and the model's explanation of it |
| trust | How earlier judged alarms ended, and data gaps |

**Code chooses, the model explains** (`summary.suggest`, thresholds in `agent: summary_rule`). The same facts always give
the same suggestion, so it can be tested and defended:

| Facts of the drive | Suggestion |
|---|---|
| Failure ticket today | Check first |
| New or recent block-counter change + strong record + a mark most of today's jump drives do not share | Check first |
| New or recent block-counter change + strong record, no mark that sets it apart | Check today |
| A mark, otherwise | Watch tomorrow |
| New or recent block-counter change, weak or no record | Watch tomorrow |
| Anything else | No action |

Strong record: at least 5 earlier alarms like it judged, at least half of them failed. Mark: a signal beyond the block
counters outside the normal range for its age or red in the report, a lookup that stands out, or bad-block growth that
clearly sped up. A mark shared by at least half of today's jump drives (with at least 3 of them) does not count for "check
first": on 13 Nov wear was high on 8 of 12 jump drives, which says what the group shares, not whom to check first. Those
drives get "check today": with 65 of 66 earlier jump alarms failed, mostly within a day, "watch tomorrow" would be wrong.
13 Nov: 5 check first, 7 check today, 2 no action (before this: 11 check first).

The checker refuses the whole summary when a why does not cite the facts the rule used, a number is typed by hand, a drive
is missing or listed twice, a reason cites another drive, a word claims a cause, a probability or a decision (`should`,
`replace`, ...), the headline ranks drives, a phrase is pasted after "with", the same words appear twice, the trust part
cites no track record, or a date of a signal still inside its own range is cited. The display order is fixed by code:
suggestion, then model score. Without an accepted summary the report has none. With `--rules`, a
template writes it from the same facts (no model): the baseline a model has to beat. Traces: `reports/agent_traces/summary/`.

## Files

| File | Job |
|---|---|
| `context.py` | The day's data, locked to the report day; scan for abnormal signals |
| `tools.py` | Lookups; each result has an evidence id |
| `views.py` | Chart types, drawn by code |
| `additions.py` | Checker and publishing; numbers are filled in by code from evidence ids |
| `loop.py` | The agent loop and its limits |
| `model.py` | Connection to an OpenAI-compatible service |
| `rules.py` | Rule-based stand-in (baseline) |
| `trace.py` | Records, replays and shows runs |
| `combined.py` | Charts that join several facts |
| `evaluate.py` | Planted problems and real days; compares versions |
| `run.py` | One day or several; daily integration |
| `summary.py` | The written summary with suggested checks at the top of the report |

## Tracing

Every run writes one file to `reports/agent_traces/` (not in git): what was sent each turn, what came back, tokens, seconds, cost,
and four version codes: prompt, tools, code, data. Two runs with the same codes differ only because of the model.

| What | Command |
|---|---|
| List runs | `python -m src.agent.trace list` |
| Web page of all runs, step by step | `python -m src.agent.trace page` |
| Replay a run for free | `python -m src.agent.trace replay <run id>` |

Replay feeds the **recorded** answers to today's code and data, and names the first tool results that differ. It shows what a code or
data change does to old runs. It cannot show what the model would answer to a changed prompt; that needs a new run.
Pictures are stored as size and hash only. A trace containing the API key is refused. Traces hold drive data: treat them like the data.

## Evaluation

Planted cases: a real day, its alarmed drives made ordinary except the block counters, then ONE known problem (or none).

| Group | Cases | Right means |
|---|---|---|
| New findings | `rate`, `unreported`, `ratio`, `group_known`, `group_new` | an item about the right drive(s) and signal |
| Connecting | `drop_before`, `extreme_steady` | same |
| Silent | `none`, `chance`, `same_day` | nothing added; for `same_day`, no claim that one change came first |

Versions: `rules`, `template` (rules + fixed sentences, no model), `single` (one model call after fixed lookups), `agent`.
An agent is worth its cost only if it beats `template` and `single`.

- `--split dev` may be used for tuning; `--split test` uses other days, for the final number only.
- `--repeats 2` runs the same case again and reports how often the answer (drives and signals) is the same.
- `--max-cost` stops the whole evaluation, also across cases.
- A second run of a version lists the cases that were fixed or BROKEN since the last one.
- Real days become full reports in `reports/agent_eval/review/` for a person to judge; daily reports are not touched.

Limits: the test days use the same planted problem types as dev, so equal scores there show the code is stable, not that it generalises.
`rules` and `template` were written for some of these cases. "Right" checks drive and signal, not the whole sentence (only
`same_day` checks a claim, by a word list). Cases share two days per split, so the intervals are too narrow. Planted data is simpler
than real data.

## What an item must be

Code checks this, not the agent (`additions.check_new`).

- **Connecting item** (the main job): one drive; cites something that stands out (far from the drive's own past, or extreme
  among similar drives) plus at least one other fact; draws them in one combined chart (`combined.py`: `together`, `case`,
  `profile`); and gives the engineer's question it answers. Several drives only in a `profile`.
- **New finding**: a clear rate change, a fixed ratio, a high signal shared by the jump drives, or an abnormal signal the
  report does not chart.

Block counters are one fact. So are two names for one measurement (on MB1, 190 = 194 and 5 = 183) and writes per day with 241.
"Far from its own past" = the last 7 days against earlier logs, outside their range by more than that whole range.
A `case` is the most similar earlier alarm with a known outcome. It is one example, not evidence of what will happen.

## Limits

- The checker verifies numbers, length, words, charts and some date mix-ups. It cannot judge whether the sentence joining the
  numbers is right: an early DeepSeek run put a correct value on the wrong date. Read every item.
- "Extra items" on real days cannot be scored: no engineer has reviewed them.
- The scan marks 7–9% of ordinary drives by chance. One drive model (MB1), replayed data, no live feed or schedule.
