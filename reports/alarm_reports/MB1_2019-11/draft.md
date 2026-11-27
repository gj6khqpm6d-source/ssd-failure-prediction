# MB1 alarm report

Written as of {{as_of}}. This report gathers information for an engineer. It does not recommend an action, and it cannot show a physical cause.

## Summary

- The model scored {{drives_scored}} drives and raised {{alarms}} ALARMs and {{watch}} WATCH alerts.
- {{alarms_new}} alarms are on drives with no ALARM in the earlier runs; {{alarms_continuing}} are on drives that alarmed before.
- By the report date {{ticketed}} of the alarmed drives already had a failure ticket. {{alarms_open}} are still open.
- Factors that separate real from false alarms at least moderately: {{key_factors}}.
- Of the open alarms, {{open_changed_n}} had a change in block counters within a month of the alarm and {{open_flat_n}} had flat counters.
- {{checks_failed}} automatic cross-check failed; see the conflicts section.

## Key decision factors

The measured factors are ranked by how well they separate real from false alarms, using {{judged_n}} earlier alarms whose outcome was known by the report date. An AUC near one half means the factor shows no separation; nearer zero or one means more.

{{table:chart_factors}}

{{table:factors}}

**Is the alarm real?** A new jump in block counters is the strongest factor. Earlier alarms with a jump were followed by failure in {{jump_judged}} cases, against {{flat_judged}} when the counters were flat. An earlier alarm on the same drive points the other way, but weakly.

**What to test next?** Age, wear and temperature were higher in real alarms. These three may overlap with each other and with the block-counter pattern, so they should not be read as separate causes. Uncorrectable errors, CRC errors and write workload show no separation here.

**Can the result be trusted?** Missing logs show no separation.

**How urgent is it, and is it one drive or many?** The data cannot answer these. The factors below are missing.

{{table:factors_missing}}

Cautions: {{factors_tested}} factors were tested on few alarms, so a weak or moderate result may be chance. Some alarms come from the same drive. The block-jump factor was chosen after studying failures from the same test months, so its strength here is optimistic. No source was found that surveys which factors engineers really use; the list needs an engineer's review.

## Data quality

- Days with no log for the whole fleet this month: {{missing_days}}. Changes across this gap cannot be dated exactly.
- Short gaps of up to {{gap_fill}} days are filled forward when features are built.

## Signal profile

Block counters record bad blocks being replaced by spares. A new jump suggests blocks failing now; a flat count can be old, stable damage.

{{table:chart_alarms}}

{{table:patterns}}

This month {{jump_now}} alarms came with a new jump and {{flat_now}} with flat counters. The alarm evidence page shows the signal charts for each drive.

## Training process

- Algorithm: {{algorithm}}, {{n_features}} inputs.
- Training period: {{train_period}}. Training set: {{train_rows}}, after reducing healthy rows to {{downsampling}} against failing rows.
- Validation period, used to choose the threshold: {{valid_period}}.
- The training data ended {{model_age_days}} days before this month began.
- The label is failure within {{horizon}}.
- Validation precision was {{valid_precision}} and recall {{valid_recall}}, estimated from sampled drives and therefore noisy.
- How drives were selected for training used information from the full data period; see the appendix.

## Model output

Scores on the alarm day range from {{score_range}}, with the threshold at {{threshold}}. The score ranks drives. It is not a failure probability, because healthy rows were reduced in training.

{{table:shap}}

The SHAP base value is {{shap_base}}. SHAP explains the model, not the drive. The levels of the block counters raise the score in more alarms than their recent changes do, which is consistent with alarms on old, stable damage.

## Open alarms

Drives without a failure ticket by the report date. Newest alarms come first.

Counters changed within a month of the alarm:

{{table:open_changed}}

Counters flat before the alarm:

{{table:open_flat}}

{{alarms_first_day}} alarms are dated on the first day of the month. Scoring restarts each month, so ongoing alarms are dated again; these dates do not show when the problem began.

## Track record

- Earlier alarms judged by the report date: {{record}} were followed by failure within the label horizon. They came from the models of earlier months.
- {{pending}} alarms are too recent to judge, including those already ticketed. Counting only fast failures would flatter the model.

{{table:chart_tickets}}

{{table:tickets}}

## Conflicts between sources

{{table:checks}}

The failed check is a counting difference: a drive that alarms in several months is counted once per month in the monthly reports. Precision and recall figures should say which way they count.

## Missing information

- Node, rack, application, firmware, latency and backup status are not in the data.
- The vendor is anonymous, so signal names give the usual meaning only.
- The physical cause needs tests on the drive.
- Alarms before the first monthly run are unknown, so the alarm history may be incomplete.

## Appendix: learned later

These facts were not available on the report date. They are kept apart so that they do not influence the decision.

- Correct ALARMs this month: {{later_precision}}.
- Failing drives caught: {{later_recall}}.

Failure modes, fitted on the whole period:

{{table:modes}}

Project limitations, as written in the README:

{{table:limitations}}
