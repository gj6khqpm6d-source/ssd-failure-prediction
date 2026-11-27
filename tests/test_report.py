"""The report checker must reject unsourced numbers, unknown ids and future knowledge."""
import numpy as np
import pandas as pd

from src.collect import factor_values, separation
from src.evidence import add_writes
from src.render_report import SECTIONS, check, render

EV = {"model": "MB1", "month": "2019-11", "facts": {
    "alarms": {"text": "105", "source": "alerts.csv", "required": True, "later": False},
    "outcome": {"text": "70%", "source": "backfill", "required": False, "later": True}},
    "tables": {"f": {"md": "| a |\n|---|\n| 1 |", "source": "x", "required": True, "later": False}}}


def draft(summary="{{alarms}} alarms for MB1.", appendix="{{outcome}}"):
    text = {"Summary": summary + "\n{{table:f}}", SECTIONS[-1]: appendix}
    return "\n".join(f"## {s}\n{text.get(s, 'Text.')}" for s in SECTIONS)


def test_good_draft_passes_and_cites():
    assert check(draft(), EV) == []
    assert "105 [1] alarms for MB1" in render(draft(), EV) and "- [1] alerts.csv" in render(draft(), EV)


def test_rejections():
    assert any("typed by hand" in b for b in check(draft("{{alarms}} alarms, 74 real."), EV))
    assert any("unknown id" in b for b in check(draft("{{alarms}} {{made_up}}"), EV))
    assert any("appendix only" in b for b in check(draft("{{alarms}} {{outcome}}"), EV))
    assert any("not used: alarms" in b for b in check(draft("Some alarms."), EV))
    assert any("missing section: Data quality" in b for b in check(draft().replace("## Data quality", "## Other"), EV))


def test_separation():
    y = pd.Series([True] * 30 + [False] * 30)
    assert separation(y.astype(float), y, 0)["strength"] == "strong"
    assert separation(pd.Series(np.tile([0.0, 1.0], 30)), y, 0)["strength"] == "none shown"
    assert separation(pd.Series([1.0] * 35), pd.Series([True] * 30 + [False] * 5), 0) is None


def test_factor_values_ignore_the_future():
    days = pd.date_range("2019-09-01", "2019-11-30")
    s = pd.DataFrame({"disk_id": 1, "ds": days, "r_5": 0.0, "r_183": 0.0, "r_180": 9.0, "r_187": 0.0, "r_199": 0.0,
                      "r_177": 5.0, "r_190": 30.0, "r_9": 8766.0, "r_241": np.arange(len(days)) * 2.0})
    al = pd.DataFrame({"disk_id": [1], "first_alarm_day": [pd.Timestamp("2019-11-14")]})
    late = s.copy()
    late.loc[late["ds"] > "2019-11-14", ["r_5", "r_187", "r_190", "r_241"]] = 1e6
    pd.testing.assert_frame_equal(factor_values(al, add_writes(s), 5), factor_values(al, add_writes(late), 5))


def test_charts_are_embedded_and_missing_ones_fail(tmp_path):
    import pytest
    from src.render_report import embed_images
    (tmp_path / "charts").mkdir()
    (tmp_path / "charts" / "1.png").write_bytes(b"x")
    assert embed_images('<img src="charts/1.png">', tmp_path) == '<img src="data:image/png;base64,eA==">'
    with pytest.raises(FileNotFoundError):
        embed_images('<img src="charts/2.png">', tmp_path)
