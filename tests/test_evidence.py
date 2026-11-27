"""Time lock: changing anything dated after as_of must not change the evidence.   python -m pytest -q"""
import numpy as np
import pandas as pd

from src import evidence as ev

AS_OF = pd.Timestamp("2019-11-14")


def smart(n_drives=4):
    rows = []
    for d in range(1, n_drives + 1):
        for i, day in enumerate(pd.date_range("2019-09-01", "2019-11-30")):
            rows.append({"disk_id": d, "ds": day, "r_5": float(d == 1 and day >= AS_OF) * 2, "r_183": 0.0,
                         "r_180": 100.0, "r_187": 0.0, "r_199": 0.0, "r_177": 50.0, "r_190": 30.0 + d,
                         "r_9": 1000.0 * d + 24 * i, "r_241": 10.0 * i * d})
    return ev.add_writes(pd.DataFrame(rows))


def spoil(df, col="ds"):
    """Corrupt every number dated after as_of."""
    out, late = df.copy(), df[col] > AS_OF
    nums = [c for c in out.columns if c.startswith("r_")]
    out[nums] = out[nums].astype(float)
    out.loc[late, nums] = 1e9
    return out


def tickets(rows):
    return pd.DataFrame(rows, columns=["disk_id", "failure_date"]).assign(
        failure_date=lambda x: pd.to_datetime(x["failure_date"]))


def everything(sm, tk):
    sm = ev.drop_ticketed(ev.add_writes(sm), tk)
    one = sm[sm["disk_id"] == 1]
    bands = ev.fleet_bands(sm)
    return (ev.block_pattern(one, AS_OF, 5), ev.signal_profile(one, bands, AS_OF, 30),
            ev.peer_position(sm, 1, AS_OF, 5000))


def test_future_smart_and_tickets_change_nothing():
    base = everything(smart(), tickets([(4, "2019-10-01")]))
    future = everything(spoil(smart()), tickets([(4, "2019-10-01"), (1, "2019-11-15"), (2, "2019-11-20")]))
    assert base == future


def test_pattern():
    s = smart()
    assert ev.block_pattern(s[s["disk_id"] == 1], AS_OF, 5) == "jump"
    assert ev.block_pattern(s[s["disk_id"] == 1], AS_OF + pd.Timedelta(days=3), 5) == "recent"
    assert ev.block_pattern(s[s["disk_id"] == 1], AS_OF + pd.Timedelta(days=12), 5) == "slow"
    assert ev.block_pattern(s[s["disk_id"] == 2], AS_OF, 5) == "flat"
    assert ev.block_pattern(s[(s["disk_id"] == 2) & (s["ds"] >= "2019-11-13")], AS_OF, 5) == "unknown"


def test_alarm_status_waits_30_days_and_hides_the_future():
    al = pd.DataFrame({"disk_id": [1, 2, 3, 4], "first_alarm_day": pd.to_datetime(
        ["2019-10-01", "2019-10-01", "2019-11-10", "2019-11-20"])})
    tk = tickets([(1, "2019-10-02"), (3, "2019-11-11")])
    s = ev.alarm_status(al, tk, AS_OF, 30).set_index("disk_id")["status"].to_dict()
    assert s == {1: "correct", 2: "false", 3: "pending"}      # 3 failed already, but is judged with its cohort
    assert s == ev.alarm_status(al, tickets([(1, "2019-10-02"), (3, "2019-11-11"), (2, "2019-11-15")]),
                                AS_OF, 30).set_index("disk_id")["status"].to_dict()


def test_peers_and_missing_days():
    s = smart()
    p = ev.peer_position(s, 1, AS_OF, 1500)                    # only drive 2 is within 1500 h of drive 1
    assert p["peers"] == 1 and p["below"]["r_5"] == 1.0
    gap = s[~s["ds"].isin(pd.date_range("2019-11-09", "2019-11-12"))]
    prof = ev.signal_profile(gap[gap["disk_id"] == 1], ev.fleet_bands(gap), AS_OF, 30)
    assert prof["missing_last_7"] == 4 and prof["dates"][-1] == "2019-11-14"


def test_unusual_inputs():
    r = pd.DataFrame({"lo": [0, 0], "hi": [1, 1]}, index=["a", "b"])
    assert ev.unusual_inputs(pd.Series({"a": 2.0, "b": np.nan}), r) == ["a"]


def test_recent_alarm_is_not_evidence_against():
    e = {"pattern": "jump", "similar": {"correct": 0, "false": 0}, "own_false": 0, "fleet_missing_last_7": 0,
         "profile": {"missing_last_7": 0}, "previous_alarms": ["2019-11-13"]}
    assert ev.arguments(e)[1] == []
    assert len(ev.arguments({**e, "own_false": 1})[1]) == 1
