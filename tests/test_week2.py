"""Week-2 stages on small hand-made data with known answers.   Run: python -m pytest -q"""
import numpy as np
import pandas as pd

from src.clean import sample_drives, usable_columns
from src.evaluate import DriveCurve, threshold_for_precision, threshold_for_recall
from src.features import build_features
from src.train import downsample_train, monthly_periods


def toy_logs():
    days = pd.date_range("2018-01-01", periods=40)
    rows = []
    for d in [1, 2]:
        for k, day in enumerate(days):
            if d == 2 and day.day in (10, 11):      # drive 2 misses two days
                continue
            rows.append({"disk_id": d, "ds": day, "r_5": float(k * k) if d == 1 else 3.0 * k,
                         "r_241": 1e12 + 7 * k, "n_5": 100.0 - k})
    return pd.DataFrame(rows)


def test_features_use_calendar_days():
    f = build_features(toy_logs(), ["r_5", "r_241"], ["n_5"], [1, 7, 30], 7, 5)
    d1 = f[f.disk_id == 1].set_index("ds")
    day = pd.Timestamp("2018-01-20")                # k = 19
    assert d1.loc[day, "r_241_d7"] == 49 and np.isnan(d1.loc[day, "r_241_d30"])  # <30 days history
    assert d1.loc[day, "r_5_d1"] == 19 ** 2 - 18 ** 2
    assert d1.loc[day, "r_5_max7"] == 19 ** 2 - 18 ** 2          # accelerating counter: latest jump is max
    assert d1.loc[day, "n_5_d7"] == -7
    d2 = f[f.disk_id == 2].set_index("ds")
    assert pd.Timestamp("2018-01-10") not in d2.index            # only real logs are returned
    assert d2.loc[pd.Timestamp("2018-01-14"), "r_5_d7"] == 3 * 13 - 3 * 6   # 7 days back (Jan 7) logged
    # Jan 17 looks back to Jan 10, which is missing -> forward-filled with Jan 9 (k=8): 48 - 24
    assert d2.loc[pd.Timestamp("2018-01-17"), "r_5_d7"] == 3 * 16 - 3 * 8
    assert len(f) == len(toy_logs())


def test_monthly_periods_follow_protocol_with_purge():
    cfg = {"label": {"horizon_days": 30},
           "split": {"data_start": "2018-01-01", "test_months": ["2019-09"], "valid_frac": 0.2}}
    p = monthly_periods(cfg)[0]
    assert p["test"] == (pd.Timestamp("2019-09-01"), pd.Timestamp("2019-10-01"))
    assert p["valid"][1] == pd.Timestamp("2019-08-02")                      # 30-day purge before test
    assert (p["valid"][0] - p["train"][1]).days == 30                       # 30-day purge before valid
    span = (p["valid"][1] - pd.Timestamp("2018-01-01")).days
    assert abs((p["valid"][1] - p["valid"][0]).days - 0.2 * span) <= 1     # 8:2 split by day


def test_downsample_only_negatives():
    tr = pd.DataFrame({"label": [1] * 5 + [0] * 500})
    d = downsample_train(tr, 10, 0)
    assert d["label"].sum() == 5 and len(d) == 55


def brute_force(df, score, t):
    """Slow, obviously-correct drive-level counts: first alarm per drive."""
    tp = fp = 0.0
    d = df.assign(s=score).sort_values(["disk_id", "ds"])
    for _, g in d.groupby("disk_id"):
        hit = g[g["s"] > t]
        if len(hit):
            first = hit.iloc[0]
            tp += first["weight"] * (first["label"] == 1)
            fp += first["weight"] * (first["label"] == 0)
    return tp, fp


def test_drive_curve_matches_brute_force():
    rng = np.random.default_rng(0)
    rows = []
    for d in range(60):
        failed = d < 15
        for k in range(40):
            rows.append({"disk_id": d, "ds": pd.Timestamp("2019-09-01") + pd.Timedelta(days=k),
                         "label": int(failed and k >= 25), "weight": 1.0 if failed else 20.0})
    df = pd.DataFrame(rows)
    score = rng.random(len(df)) + 0.4 * df["label"].to_numpy()
    curve = DriveCurve(df, score)
    assert curve.positives == 15
    for t in [0.2, 0.7, 0.95, 1.2]:
        c = curve.at(t)
        tp, fp = brute_force(df, score, t)
        assert np.isclose(c["tp"][0], tp) and np.isclose(c["fp"][0], fp)
    t = threshold_for_recall(curve, 0.4)
    assert curve.at(t)["recall"][0] >= 0.4
    tp_ = threshold_for_precision(curve, 0.3)
    c = curve.at(tp_)
    if np.isfinite(tp_):
        assert c["precision"][0] >= 0.3 and c["tp"][0] >= 3
    assert curve.at(threshold_for_precision(curve, 1.01))["tp"][0] == 0   # impossible target -> no alarms


def test_columns_and_sampling():
    miss = pd.DataFrame({"MA1": [0.0, 0.9, 0.1]}, index=["r_5", "r_9", "n_5"])
    assert usable_columns(miss, "MA1", 0.5) == (["r_5"], ["n_5"])
    f, h, frac = sample_drives(np.arange(100), np.array([3, 5, 999]), 10, 0)
    assert list(f) == [3, 5] and len(h) == 10 and not set(h) & {3, 5} and abs(frac - 10 / 98) < 1e-12
