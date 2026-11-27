"""Abnormal trends in the report's charts.   python -m pytest -q"""
import json

import numpy as np
import pandas as pd

from src import trend, visual_report

DATES = [str(d.date()) for d in pd.date_range("2019-09-22", "2019-11-20")]
N = len(DATES)


def q(v, lo=0.0, hi=10.0):
    return {"v": [None if x is None else float(x) for x in v], "lo": [lo] * N, "hi": [hi] * N}


def test_a_value_always_above_normal_is_marked():
    t = trend.describe(DATES, q([20.0 + i for i in range(N)]), "r_177")
    assert t["flag"] and t["notes"] == ["Above the all-drive range on all 60 logs"] and sum(t["out"]) == N


def test_a_fall_back_into_the_normal_range_is_still_marked():
    v = [50.0 + i % 5 for i in range(N - 2)] + [30.0, 8.0]
    t = trend.describe(DATES, q(v), "writes")
    assert t["flag"] and t["out"][-1] == 0 and "59 of 60 logs, inside today" in t["notes"][0]
    assert "fell below its own past on 19 Nov; now 8, before 50 to 54" in t["notes"][1]


def test_an_ordinary_signal_is_not_marked():
    assert trend.describe(DATES, q([5.0 + i % 3 for i in range(N)]), "r_190") == {"out": [0] * N, "flag": False, "notes": []}


def test_a_few_past_excursions_are_red_but_not_marked():
    v = [5.0 + i % 3 for i in range(N)]
    v[10] = 11.0
    t = trend.describe(DATES, q(v), "r_190")
    assert sum(t["out"]) == 1 and not t["flag"]


def test_block_steps_in_both_directions_are_marked():
    up = trend.describe(DATES, q([0.0] * (N - 1) + [2.0], hi=0.0), "r_183")
    down = trend.describe(DATES, q([6534.0] * (N - 1) + [6532.0], 6000.0, 7000.0), "r_180")
    assert up["flag"] and up["notes"] == ["First change in 59 logs: 0 → 2 (20 Nov)"]
    assert down["flag"] and down["notes"] == ["First change in 59 logs: 6,534 → 6,532 (20 Nov)"]


def test_steady_growth_inside_normal_and_missing_logs_are_not_marked():
    v = [1.0 + i * .1 for i in range(N)]
    v[20:24] = [None] * 4
    assert not trend.describe(DATES, q(v), "r_177")["flag"]
    assert not trend.describe(DATES, q([None] * N), "r_177")["flag"]


def test_the_page_gets_trends_and_data_json_stays_as_it_is(tmp_path):
    d = {"day": "2019-11-20", "details": 1, "auto": {"main": ["a"], "drives": {}},
         "drives": [{"disk_id": 1, "profile": {"dates": DATES, "series": {"r_177": q([20.0] * N)}}}]}
    (tmp_path / "data.json").write_text(json.dumps(d))
    before = (tmp_path / "data.json").read_text()
    visual_report.build(tmp_path)
    page = json.loads((tmp_path / "report.html").read_text(encoding="utf-8").split('id="d">')[1].split("</script>")[0])
    assert page["drives"][0]["profile"]["series"]["r_177"]["trend"]["flag"] and (tmp_path / "data.json").read_text() == before
    assert trend.flagged(d["drives"][0]) == ["r_177"]
