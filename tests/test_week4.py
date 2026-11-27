"""Week-4 monthly scoring logic on hand-made data with known answers.   Run: python -m pytest -q"""
import numpy as np
import pandas as pd

from src.score import backfill, base_columns, drive_table
from src.train import period_for_month

CFG = {"label": {"horizon_days": 30}, "split": {"data_start": "2018-01-01", "data_end": "2019-12-31", "valid_frac": 0.2}}


def toy_scores():
    """3 drives in Nov 2019. Drive 1 fails Nov 20; drive 2 healthy with one spike; drive 3 quiet."""
    days = pd.date_range("2019-11-01", "2019-11-30")
    rows = []
    for d in (1, 2, 3):
        for day in days:
            if d == 1 and day > pd.Timestamp("2019-11-20"):
                continue                                   # no logs after the failure
            s = {1: 0.9 if day >= pd.Timestamp("2019-11-19") else 0.1,
                 2: 0.6 if day == pd.Timestamp("2019-11-05") else 0.05, 3: 0.01}[d]
            dtf = (pd.Timestamp("2019-11-20") - day).days if d == 1 else np.nan
            rows.append({"disk_id": d, "ds": day, "score": s, "days_to_failure": dtf,
                         "label": int(d == 1 and 0 <= dtf <= 30),
                         "failure_date": pd.Timestamp("2019-11-20") if d == 1 else pd.NaT})
    return pd.DataFrame(rows)


def bundle(alarm=0.8, watch=0.5, month="2019-11"):
    return {"model": "MB1", "month": month, "alarm_threshold": alarm, "watch_threshold": watch}


def test_base_columns():
    raw, norm = base_columns(["r_5_d7", "r_5", "n_173_d7", "r_183_max7", "n_9"])
    assert raw == ["r_183", "r_5"] and norm == ["n_173", "n_9"]


def test_drive_table_levels_and_first_days():
    d = drive_table(toy_scores(), bundle()).set_index("disk_id")
    assert d.loc[1, "level"] == "ALARM" and d.loc[1, "first_alarm_day"] == pd.Timestamp("2019-11-19")
    assert d.loc[2, "level"] == "WATCH" and d.loc[2, "first_watch_day"] == pd.Timestamp("2019-11-05")
    assert d.loc[3, "level"] == "" and pd.isna(d.loc[3, "first_alert_day"])
    # no ALARM threshold (validation never reached the target) -> nothing is an ALARM
    d = drive_table(toy_scores(), bundle(alarm=float("inf"), watch=float("inf")))
    assert (d["level"] == "").all()


def test_backfill_exact_counts_and_lead():
    b = backfill(toy_scores(), bundle(), CFG)
    assert b["failing_drives"] == 1
    assert b["alarm"] == {**b["alarm"], "alerts": 1, "tp": 1, "fp": 0, "precision": 1.0, "recall": 1.0}
    assert b["alarm"]["lead_days"] == [1]                  # first alarm Nov 19, failure Nov 20
    assert b["watch"]["alerts"] == 2 and b["watch"]["fp"] == 1   # drive 2's spike is a false WATCH
    # December: the 30 days after it are not in the data -> outcome unknown
    assert backfill(toy_scores(), bundle(month="2019-12"), CFG) is None


def test_period_for_month_uses_only_the_past():
    p = period_for_month("2019-11", CFG)
    assert p["valid"][1] == pd.Timestamp("2019-10-02")    # 30-day purge before the scored month
    assert p["train"][1] == p["valid"][0] - pd.Timedelta(days=30)


def test_assign_pools_keeps_heldout_drives_out_of_training():
    from src.train import assign_pools, eval_rows, train_rows
    rows = []
    for d in range(1, 21):                                  # drives 1-2 failed, 3-20 healthy
        for k in range(3):
            rows.append({"disk_id": d, "ds": pd.Timestamp("2019-01-01") + pd.Timedelta(days=k),
                         "failure_date": pd.Timestamp("2019-02-01") if d <= 2 else pd.NaT, "weight": 5.0})
    t = assign_pools(pd.DataFrame(rows), {"seed": 42, "sample": {"holdout_healthy_frac": 0.5}})
    tr, ev = set(train_rows(t)["disk_id"]), set(eval_rows(t)["disk_id"])
    assert {1, 2} <= tr and {1, 2} <= ev                     # failed drives in both
    assert len((tr & ev) - {1, 2}) == 0                     # no healthy drive in both
    assert len(ev - {1, 2}) == 9
    assert (t.loc[t["pool"] == 2, "weight"] == 10.0).all()  # held-out half stands for twice the fleet
    assert (t.loc[t["pool"] != 2, "weight"] == 5.0).all()


def test_window_stats_match_hand_computation():
    from src.experiment_window import window_stats
    df = pd.DataFrame({"disk_id": 1, "ds": pd.date_range("2019-01-01", periods=5), "r_5": [0.0, 0, 3, 6, 6]})
    w = window_stats(df, ["r_5"]).set_index("ds")
    d = pd.Timestamp("2019-01-04")                        # last 3 days: 0, 3, 6
    assert w.loc[d, "r_5_wmean3"] == 3 and w.loc[d, "r_5_wrange3"] == 6 and w.loc[d, "r_5_wmax3"] == 6
    assert np.isclose(w.loc[d, "r_5_wwma3"], (3 * 6 + 2 * 3 + 1 * 0) / 6)
    assert np.isclose(w.loc[d, "r_5_wstd3"], 3.0)


def test_rrf_order_rewards_strong_minority_support():
    import pandas as pd
    from src.feature_select import rrf_order
    # X: three methods rank it 1st, one ranks it 100th. Y: 20th everywhere.
    r = pd.DataFrame({"pearson": [1, 20], "spearman": [1, 20], "rf_importance": [1, 20],
                      "xgb_importance": [100, 20]}, index=["X", "Y"])
    r["mean_rank"] = r.mean(axis=1)
    assert r["mean_rank"].idxmin() == "Y"          # mean rank prefers consensus
    assert list(rrf_order(r, k=60)) == ["X", "Y"]  # RRF prefers strong support
