"""Daily triggers: report new problems once, never hide a fresh jump, always leave a status."""
import json

import pandas as pd

from src import daily
from src import visual_report

LOG = pd.DataFrame({"disk_id": [1, 2, 3], "date": pd.to_datetime(["2019-11-13", "2019-11-13", "2019-07-01"]),
                    "score": 0.9, "kind": "new"})


def kinds(day="2019-11-14"):
    al = pd.DataFrame({"disk_id": [1, 2, 3, 4], "pattern": ["flat", "jump", "flat", "flat"]})
    return daily.classify(al, LOG, day, 90).tolist()


def test_classify():
    # 1 alarmed yesterday -> ongoing; 2 known but jumped today; 3 last alarmed 136 days ago; 4 never
    assert kinds() == ["ongoing", "fresh_jump", "new", "new"]


def test_same_day_and_future_log_rows_are_ignored():
    assert kinds("2019-11-13") == ["new"] * 4
    assert kinds("2019-11-12")[:2] == ["new", "new"]


def test_rerun_replaces_the_day(tmp_path):
    LOG.to_csv(tmp_path / "log.csv", index=False)
    got = daily.read_log(tmp_path / "log.csv", "MB1", pd.Timestamp("2019-11-13"), {})
    assert got["disk_id"].tolist() == [3]


def cfg():
    return {"paths": {"interim": "i", "models": "m"}, "daily": {"quiet_days": 90},
            "evidence": {"earlier_months": []}}


def test_status_no_data_and_error(tmp_path, monkeypatch):
    monkeypatch.setattr(daily, "ROOT", tmp_path)
    monkeypatch.setattr(daily, "seed_log", lambda *a: LOG)
    day = pd.Timestamp("2019-11-14")
    assert daily.run_day("MB1", day, cfg())["status"] == "no_data"
    p = tmp_path / "i" / "smart" / "model=MB1"
    p.mkdir(parents=True)
    (p / "20191114.parquet").write_bytes(b"")
    assert daily.run_day("MB1", day, cfg())["status"] == "error"          # data but no model: not "no alarm"
    s = json.loads((tmp_path / "reports/daily/2019-11-14/status.json").read_text())
    assert s["status"] == "error" and "no model" in s["message"]


def drive(i, pattern="jump", **now):
    return {"disk_id": i, "pattern": pattern, "prev": {"r_183": 0.0}, "age_years": 2.0, "previous_alarms": [], "own_missing": 0,
            "now": {"r_183": 2.0, "r_177": 50, "r_190": 30, "writes": 1, "r_199": 0, **now}, "peers": {"range": {"r_177": [5, 500], "r_190": [26, 33], "writes": [0, 9], "r_199": [0, 2]}}}


def test_previous_log_is_the_last_log_not_yesterday_and_never_later():
    days = pd.to_datetime(["2019-11-07", "2019-11-08", "2019-11-13", "2019-11-14"])
    me = pd.DataFrame({"ds": days, **{c: 0.0 for c in daily.SIGNALS}})
    me["r_5"] = [0.0, 5, 7, 99]
    prev, since = daily.previous_log(me, "2019-11-13")
    assert prev["r_5"] == 5 and since == "2019-11-08"
    assert daily.previous_log(me, "2019-11-07") == ({}, None)


def test_auto_notes_show_old_damage_and_ignore_zero_counts():
    a, b = drive(1), drive(2)
    b["prev"]["r_183"] = 2040.0
    b["now"]["r_190"] = 34
    n = daily.auto_notes([a, b])
    assert "inside the normal interval" in n["drives"]["1"]        # CRC 0 is normal
    assert "2,040" in n["drives"]["2"] and "temperature above" in n["drives"]["2"]
    assert n["main"][0].startswith("2 of 2")
    assert any("Temperature above the normal interval: 1" in x for x in daily.factor_facts([a, b]))


def test_agent_notes_are_checked():
    data = {"drives": [drive(1), drive(2)], "details": 15}
    ok = {"main": ["Both MB1 drives look alike."], "drives": {"1": "Clean before.", "2": "Clean before."}}
    assert visual_report.check_notes(ok, data) == []

    def problems(**kw):
        return " ".join(visual_report.check_notes({**ok, **kw}, data))
    assert "typed by hand" in problems(main=["Two of 4 drives."])
    assert "decision" in problems(main=["Replace the first drive."])
    assert "probability" in problems(main=["High failure probability."])
    assert "no note for drive 2" in problems(drives={"1": "x"})
    assert "not in this report" in problems(drives={"1": "x", "2": "x", "9": "x"})
    assert "limit" in problems(main=["word " * 200])


def test_build_rejects_bad_notes_and_escapes_text(tmp_path):
    import pytest
    data = {"drives": [drive(1)], "details": 15, "auto": {"main": ["</script><b>x"], "drives": {"1": "n"}}}
    (tmp_path / "data.json").write_text(json.dumps(data))
    assert visual_report.build(tmp_path) == "automatic"
    assert "</script><b>x" not in (tmp_path / "report.html").read_text(encoding="utf-8")
    (tmp_path / "notes.json").write_text(json.dumps({"main": ["9"], "drives": {"1": "n"}}))
    with pytest.raises(ValueError):
        visual_report.build(tmp_path)


def test_outside_is_strict_and_matches_rank():
    from src import evidence as ev
    d = drive(1, r_190=33, r_177=501)
    assert daily.outside(d, "r_190") == "" and daily.outside(d, "r_177") == "high"      # the limit itself is normal
    day = pd.Timestamp("2019-11-14")
    f = pd.DataFrame({"disk_id": range(101), "ds": day, "r_9": 100.0, "r_190": [40.0] + [30.0] * 100})
    p = ev.peer_position(f, 0, day, 10, {"r_190": "t"})
    assert p["range"]["r_190"] == [30.0, 30.0] and p["rank"]["r_190"] >= 0.96          # far above
    p = ev.peer_position(f, 5, day, 10, {"r_190": "t"})
    assert 0.05 <= p["rank"]["r_190"] <= 0.95                                          # a common value sits inside


def test_frequency_counts_every_peer_once():
    import numpy as np
    from src import evidence as ev
    d = drive(1, r_190=34)
    x = ev.signal_axis([d], "r_190")
    q = ev.frequency(pd.Series([26.0] * 10 + [30.0] * 80 + [34.0] * 5 + [90.0] * 5 + [np.nan]), 34.0, x)
    assert x["bins"] == 9 and sum(q["n"]) == 95 and q["total"] == 100 and q["above_axis"] == 0.05
    assert q["n"][4] == 80 and q["same"] == 0.05 and q["at_least"] == 0.10       # 30 has its own bin


def test_missing_value_is_not_called_normal():
    d = drive(1)
    del d["now"]["writes"]
    t = daily.auto_notes([d])["drives"]["1"]
    assert "Not available today: writes per day" in t and "The available values" in t
