"""Stage 2 - label: mark each daily SMART record with "will this drive fail soon?". (Week 1)

Definition (configurable in configs/default.yaml -> label.horizon_days, default 30):
    label = 1  if the drive's FIRST recorded failure is 0..horizon days after this record's date
    label = 0  otherwise (healthy drives, and failed drives' records from long before failure)
Records dated AFTER the first failure are dropped: by then the answer is known, and a repaired or
replaced drive's later logs would teach the model the wrong thing (leakage).

We also keep `days_to_failure` on every row of a failed drive. It is not a feature (it would be
cheating); it powers the lead-time analysis later ("how early does the alarm fire?").
"""
import pandas as pd

KEY = ["model", "disk_id"]


def first_failures(failures: pd.DataFrame) -> pd.DataFrame:
    """One row per drive: its earliest failure. Repeat tickets for one drive are common
    (re-opened tickets, repeated alerts); the first one is when the drive stopped being healthy."""
    f = failures.sort_values("failure_time").drop_duplicates(KEY, keep="first")
    return f[KEY + ["failure_time"]].reset_index(drop=True)


def add_labels(smart: pd.DataFrame, failures: pd.DataFrame, horizon_days: int,
               drop_after_failure: bool = True) -> pd.DataFrame:
    """Return smart with columns failure_date, days_to_failure (NaN if never failed) and label."""
    f = first_failures(failures)
    f["failure_date"] = f["failure_time"].dt.normalize()  # SMART is daily; compare whole days
    out = smart.merge(f[KEY + ["failure_date"]], on=KEY, how="left", validate="many_to_one").copy()
    out["days_to_failure"] = (out["failure_date"] - out["ds"].dt.normalize()).dt.days
    if drop_after_failure:
        out = out[~(out["days_to_failure"] < 0)]  # NaN (never failed) is kept
    out["label"] = out["days_to_failure"].between(0, horizon_days).astype("int8")
    return out.reset_index(drop=True)
