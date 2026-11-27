"""Count alerts two ways: per drive-month (the headline protocol) and per unique drive.

    python -m src.drive_counts      (after python -m src.train and run.py for the test months)

Why: the test months are scored one at a time and their counts are added up. The label looks 30 days
ahead, so one drive failing in early October is a "failing drive" in September AND in October. The
summed counts are therefore drive-MONTHS. This script also counts every drive once, for Sep-Nov 2019:
  precision = drives whose FIRST ALARM in the three months was followed by failure within 30 days
              / all drives that raised an ALARM
  recall    = failing drives with at least one correct ALARM / all failing drives
              (failing = has a label-1 day in the test months)
It also reports TICKET recall: of the drives whose first failure ticket is dated inside the test months,
how many had a correct ALARM. The unique-drive recall above also counts drives failing up to 30 days AFTER
the last test day as missed; with a 1-day signal those could hardly have alarmed yet. The denominator is
every ticket, including drives with no SMART log to score (they count as missed).
Output: reports/monthly/drive_counts.csv
"""
import json

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.label import first_failures


def unique_counts(alarms: pd.DataFrame, failing: set, horizon: int) -> dict:
    """alarms: one row per drive-month ALARM (disk_id, first_alarm_day, failure_date)."""
    a = alarms.sort_values("first_alarm_day")
    lead = (pd.to_datetime(a["failure_date"]) - pd.to_datetime(a["first_alarm_day"])).dt.days
    a = a.assign(ok=lead.between(0, horizon))               # never failed -> NaN -> not ok
    first_ok = a.drop_duplicates("disk_id")["ok"]
    caught = set(a.loc[a["ok"], "disk_id"]) & failing
    return {"alarm_drives": len(first_ok), "first_alarm_correct": int(first_ok.sum()),
            "precision_unique": first_ok.mean() if len(first_ok) else np.nan,
            "failing_drives": len(failing), "caught_drives": len(caught),
            "recall_unique": len(caught) / len(failing) if failing else np.nan}


def ticket_recall(alarms: pd.DataFrame, tickets: pd.DataFrame, start, end, horizon: int) -> dict:
    """tickets: one row per drive (disk_id, failure_time); period is [start, end)."""
    day = pd.to_datetime(tickets["failure_time"])
    in_period = set(tickets.loc[(day >= start) & (day < end), "disk_id"])
    lead = (pd.to_datetime(alarms["failure_date"]) - pd.to_datetime(alarms["first_alarm_day"])).dt.days
    caught = set(alarms.loc[lead.between(0, horizon), "disk_id"]) & in_period
    return {"ticket_drives": len(in_period), "ticket_caught": len(caught),
            "recall_ticket": len(caught) / len(in_period) if in_period else np.nan}


def main() -> None:
    cfg = load_config()
    monthly = ROOT / cfg["paths"]["reports"] / "monthly"
    months, h = cfg["split"]["test_months"], cfg["label"]["horizon_days"]
    back = pd.concat([pd.read_csv(monthly / m / "backfill.csv") for m in months], ignore_index=True)
    summ = [x for m in months for x in json.loads((monthly / m / "summary.json").read_text(encoding="utf-8"))]
    failures = pd.read_parquet(ROOT / cfg["paths"]["interim"] / "failures.parquet")
    start = pd.Timestamp(months[0] + "-01")
    end = pd.Timestamp(months[-1] + "-01") + pd.offsets.MonthBegin(1)
    rows = []
    for model in sorted({x["model"] for x in summ}):
        bf = [x["backfill"] for x in summ if x["model"] == model]
        tp, fp = (sum(b["alarm"][k] for b in bf) for k in ("tp", "fp"))
        fail = sum(b["failing_drives"] for b in bf)
        scores = pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"test_scores_{model}.parquet",
                                 columns=["disk_id", "label"])   # holds ALL failed drives
        failing = set(scores.loc[scores["label"] == 1, "disk_id"])
        alarms = back[(back["model"] == model) & (back["level"] == "ALARM")]
        rows.append({"model": model, "alarm_drive_months": tp + fp, "correct_drive_months": tp,
                     "failing_drive_months": fail, "precision_drive_month": tp / (tp + fp) if tp + fp else np.nan,
                     "recall_drive_month": tp / fail if fail else np.nan, **unique_counts(alarms, failing, h),
                     **ticket_recall(alarms, first_failures(failures[failures["model"] == model]), start, end, h)})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(monthly / "drive_counts.csv", index=False)
    print(out.T.to_string())


if __name__ == "__main__":
    main()
