"""Agent foundation: time lock, lookups, charts, checker. No model is involved.   python -m pytest -q"""
import json

import numpy as np
import pandas as pd
import pytest


from src.agent import additions, views
from src.agent.context import DayContext, scan_day
from src.agent.tools import LimitReached, Toolbox

DAY = pd.Timestamp("2019-11-14")
SIG = ["r_183", "r_241", "writes"]


def fleet():
    rng = np.random.default_rng(0)
    n = 400
    f = pd.DataFrame({"disk_id": range(n), "ds": DAY, "r_9": 10000.0, "r_183": 0.0, "r_241": rng.normal(100, 5, n), "writes": 1.0})
    f.loc[0, ["r_183", "r_241"]] = [2.0, 900.0]                       # drive 0: jump and extreme total writes
    for c in SIG:
        f[c + "_d7"] = 0.0
    f.loc[0, "r_183_d7"] = 2.0
    return f


def ctx(day=DAY, until=DAY, spoil=False):
    days = pd.date_range("2019-09-01", "2019-11-30")
    rows = []
    for d in (0, 1):
        s = pd.DataFrame({"disk_id": d, "ds": days, "r_9": 1.0, "r_241": np.arange(len(days)) * 1.0, "writes": 1.0,
                          "r_183": np.where((d == 0) & (days >= DAY), 2.0, 0.0)})
        rows.append(s)
    sm = pd.concat(rows)
    if spoil:
        sm.loc[sm["ds"] > DAY, ["r_183", "r_241"]] = 1e9
    sm = sm[(sm["ds"] <= until) & ~sm["ds"].isin(pd.date_range("2019-11-09", "2019-11-12"))]
    f = fleet()
    b = pd.DataFrame(0.0, index=[d for d in pd.date_range("2019-09-01", until) if not pd.Timestamp("2019-11-09") <= d <= pd.Timestamp("2019-11-12")],
                     columns=[f"{c}|{q}" for c in SIG for q in (.05, .25, .5, .75, .95)])
    al = pd.DataFrame({"disk_id": [5, 0], "first_alarm_day": [DAY - pd.Timedelta(days=40), DAY], "pattern": "jump", "status": ["correct", "pending"]})
    dr = [{"disk_id": d, "pattern": "jump" if d == 0 else "flat", "now": {}, "peers": {"range": {}}} for d in (0, 1)]
    x = DayContext(day, {"day": str(DAY.date()), "drives": dr, "signals": {"r_183": "", "writes": ""}}, sm, f, b, al, SIG)
    x.scan = scan_day(x, n_ref=20)
    return x


@pytest.fixture(scope="module")
def c():
    return ctx()


def panel(**k):
    return {"chart": "line", "signals": ["r_183"], "drives": [0], "days": 60, "reference": "none", "highlight": None, **k}


def proposal(**k):
    item = {"drives": [0], "title": "New damage", "message": "Bad blocks rose to {e1.value_now} from zero.", "reason": "The size is hard to see.",
            "panels": [panel()], "resources": [], **k}
    return {"by": "test", "calls": [{"tool": "describe_change", "args": {"drive": 0, "signal": "r_183"}}], "items": [item]}


def problems(c, **k):
    return " ".join(additions.apply(None, proposal(**k), c)[0])


# ---- time lock
def test_later_rows_are_refused():
    with pytest.raises(ValueError, match="time lock"):
        ctx(until=pd.Timestamp("2019-11-15"))


def test_future_values_change_nothing():
    a, b = ctx(), ctx(spoil=True)
    assert a.scan == b.scan
    assert Toolbox(a).call("describe_change", {"drive": 0, "signal": "r_183"}) == Toolbox(b).call("describe_change", {"drive": 0, "signal": "r_183"})
    assert views.draw([panel()], a) == views.draw([panel()], b)


# ---- scan and lookups
def test_scan_finds_every_abnormal_signal_and_marks_what_the_report_lacks(c):
    a = {(x["signal"], x["kind"]): x for x in c.scan["drives"]["0"]}
    assert set(a) == {("r_183", "value"), ("r_183", "change_7d"), ("r_241", "value")}
    assert not a[("r_241", "value")]["in_report"] and a[("r_183", "value")]["in_report"]
    assert c.scan["drives"]["1"] == []


def test_lookups(c):
    b = Toolbox(c)
    r = b.call("describe_change", {"drive": 0, "signal": "r_183"})
    assert r["evidence_id"] == "e1" and r["shape"] == "one_step" and r["log_before_last_change"] == "2019-11-13"
    assert b.call("past_cases", {"drive": 0})["failed"] == 1
    assert b.call("how_rare", {"drive": 0, "signal": "r_241"})["share_at_or_above"] == 0


@pytest.mark.parametrize("tool,args", [("describe_change", {"drive": 99, "signal": "r_183"}), ("describe_change", {"drive": 0, "signal": "x"}),
                                       ("describe_change", {"drive": 0, "signal": "r_183", "date": "2019-12-01"}), ("read_file", {}),
                                       ("past_cases", {"drive": True}), ("__init__", {}), ("find_resources", {"topic": "x" * 99})])
def test_bad_lookups_return_an_error_and_no_evidence(c, tool, args):
    b = Toolbox(c)
    assert "error" in b.call(tool, args) and b.evidence == {}


def test_lookup_limit(c):
    b = Toolbox(c, max_calls=1)
    b.call("past_cases", {"drive": 0})
    with pytest.raises(LimitReached):
        b.call("past_cases", {"drive": 0})


def test_resources_about_the_same_data_are_hidden(c):
    assert "alibaba2021" not in {r["id"] for r in Toolbox(c).resources}
    assert Toolbox(c).call("find_resources", {"topic": "wear"})["count"] >= 1


# ---- checker
def test_good_addition_gets_its_number_from_code(c):
    bad, items = additions.apply(None, proposal(), c)
    assert bad == [] and items[0]["message"] == "Bad blocks rose to 2 from zero." and items[0]["tiles"][0]["v"][-1] == 2.0


def test_checker_rejects(c):
    assert "cites no evidence" in problems(c, message="Bad blocks rose.")
    assert "does not exist" in problems(c, message="{e7.value_now}")
    assert "no single value" in problems(c, message="{e1.nothing}")
    assert "typed by hand" in problems(c, message="It rose to 5, {e1.value_now}.")
    assert "cause or a probability" in problems(c, message="{e1.value_now} caused by heat.")
    assert "cause or a probability" in problems(c, title="Replace it")
    assert "about drive 0" in problems(c, drives=[1], panels=[])
    assert "drives of this report" in problems(c, drives=[77])
    assert "web address" in problems(c, message="{e1.value_now} see http://x.com")
    assert "known ids" in problems(c, resources=["made_up"])
    assert "known ids" in problems(c, resources=["alibaba2021"])
    assert "1 to 45 words" in problems(c, message="{e1.value_now} " + "word " * 60)
    assert "not about" in problems(c, panels=[panel(drives=[1])])
    assert "exactly chart" in problems(c, panels=[{**panel(), "data": [1, 2, 3]}])           # no data points from outside
    assert "unknown chart" in problems(c, panels=[panel(chart="pie")])
    assert "would hide its history" in problems(c, panels=[panel(signals=["r_241"], days=7)])
    assert "7 to 60" in problems(c, panels=[panel(days=3)])


def test_one_problem_adds_nothing(c):
    p = proposal()
    p["items"].append({**p["items"][0], "drives": [1], "message": "no evidence", "panels": []})
    bad, items = additions.apply(None, p, c)
    assert bad and items == []


@pytest.mark.parametrize("p", [
    panel(), panel(chart="growth"), panel(drives=[0, 1], reference="fleet"), panel(drives=[0, 1], highlight=0),
    panel(chart="events", drives=[0, 1]), panel(chart="heatmap", drives=[0, 1]), panel(chart="timeline", signals=["r_183", "writes"]),
    panel(chart="histogram", signals=["r_241"]), panel(chart="position", signals=["r_241"], drives=[0, 1]),
    panel(chart="dumbbell", signals=["r_241"], drives=[0, 1])])
def test_every_chart_draws_and_matches_the_data(c, p):
    svg, bad, table = views.draw_svg([p], c)
    assert bad == [] and table and "<script" not in svg


def test_two_panels_do_not_overlap(c):
    assert views.draw_svg([panel(), panel(chart="events", drives=[0, 1]), panel(chart="histogram", signals=["r_241"])], c)[1] == []


def tamper(c, p, old, new):
    svg = views.draw_svg([p], c)[0]
    assert old(svg) != svg
    return " ".join(views.read_back(old(svg), [p], c)[0])


def test_changed_pictures_are_caught(c):
    import re
    assert "differs from the data" in tamper(c, panel(), lambda s: s.replace('data-v="2.0"', 'data-v="3.0"'), None)
    assert "wrong place" in tamper(c, panel(), lambda s: re.sub(r'cy="[0-9.]+"', 'cy="50.0"', s), None)
    assert "differs from the data" in tamper(c, panel(), lambda s: re.sub(r'<circle [^>]*data-key="2019-11-14".*?</circle>', "", s), None)
    assert "wrong place" in tamper(c, panel(chart="events", drives=[0, 1]), lambda s: re.sub(r'(<circle cx=")[0-9.]+', r'\g<1>99.0', s), None)
    assert "add up" in tamper(c, panel(chart="histogram", signals=["r_241"]), lambda s: re.sub(r'data-n="(\d+)"', 'data-n="1"', s, count=1), None)


def test_design_rules(c):
    def why(**k):
        return " ".join(views.check_panel(panel(**k), c))
    c.data["drives"].extend({"disk_id": d, "pattern": "flat"} for d in (2, 3))
    assert "need a highlight" in why(drives=[0, 1, 2, 3])
    del c.data["drives"][2:]
    assert "highlight is null" in why(highlight=1)
    assert "2 to 6 different signals" in why(chart="timeline")
    assert "different drives" in why(chart="position", drives=[0])
    assert "different drives" in why(chart="position", drives=[0, 0])
    assert "reference" in why(chart="growth", reference="fleet")


def test_position_is_sorted_and_units_are_shown(c):
    svg = views.draw_svg([panel(chart="position", signals=["r_241"], drives=[1, 0])], c)[0]
    assert svg.index(">0</text>") < svg.index(">1</text>") and "LBAs" in svg


def test_a_gap_is_shaded_and_no_line_crosses_it(c):
    import re
    svg = views.draw_svg([panel()], c)[0]
    assert "no logs" in svg and re.search(r'<path d="([^"]+)"', svg).group(1).count("M") == 2


def test_overlapping_text_is_reported():
    cv = views.Canvas()
    cv.text(10, 20, "one long label")
    cv.text(20, 22, "another label")
    cv.text(890, 60, "outside the picture")
    assert any("overlap" in b for b in cv.problems(100)) and any("outside" in b for b in cv.problems(100))


@pytest.mark.parametrize("p", [panel(), panel(chart="growth"), panel(chart="changes"), panel(chart="histogram", signals=["r_241"]), panel(reference="fleet")])
def test_single_drive_charts_use_the_report_style_and_the_source_data(c, p):
    pic, bad, table = views.draw([p], c)
    assert bad == [] and pic["svg"] is None and len(pic["tiles"]) == 1 and table
    json.dumps(pic, allow_nan=False)
    if p["chart"] == "line":
        src = c.series(0, "r_183")
        assert [x for x in pic["tiles"][0]["v"]] == [None if np.isnan(x) else x for x in src]
    if p["chart"] == "changes":
        assert [x for x in pic["tiles"][0]["v"] if x] == [2.0] and pic["tiles"][0]["v"].count(None) == 4        # the log gap is not zero
    if p["chart"] == "histogram":
        x = pic["tiles"][0]
        assert sum(x["n"]) + x["beyond"] == x["total"]


def test_mixed_panels_make_tiles_and_one_svg(c):
    pic, bad, _ = views.draw([panel(), panel(chart="events", drives=[0, 1])], c)
    assert len(pic["tiles"]) == 1 and pic["svg"].count('class="panel"') == 1 and bad == []


@pytest.mark.parametrize("k", [{"title": 5}, {"message": None}, {"drives": 0}, {"drives": ["0"]}, {"drives": [[0]]}, {"panels": "x"}, {"panels": [5]},
                               {"resources": [{}]}, {"panels": [{"chart": [], "signals": 1, "drives": {}, "days": "a", "reference": 0, "highlight": []}]}])
def test_malformed_items_are_rejected_not_crashing(c, k):
    assert additions.apply(None, proposal(**k), c)[0]


def test_finders(c):
    b = Toolbox(c)
    assert "error" in b.call("rate_change", {"drive": 0, "signal": "r_183"})                 # one step is not a rate
    r = b.call("rate_change", {"drive": 0, "signal": "r_241"})
    assert r["clear_change"] == "no" and r["per_day_before"] == pytest.approx(1)              # steady growth
    assert b.call("fixed_ratio", {"drive": 0, "signal": "r_183", "other": "r_241"})["both_changed"] == 1   # drifting signal, one jump
    assert b.call("shared_group", {"signal": "r_183"})["comparisons_so_far"] == 1
    assert b.call("shared_group", {"signal": "r_241"})["comparisons_so_far"] == 2


def test_rate_change_finds_a_real_break():
    x = ctx()
    m = x.smart["disk_id"] == 0
    d = (x.smart.loc[m, "ds"] - pd.Timestamp("2019-10-15")).dt.days
    x.smart.loc[m, "r_241"] = np.where(d < 0, d * 1.0, d * 4.0)
    r = Toolbox(x).call("rate_change", {"drive": 0, "signal": "r_241"})
    assert r["clear_change"] == "yes" and abs((pd.Timestamp(r["break_day"]) - pd.Timestamp("2019-10-15")).days) <= 1
    assert r["times_faster"] == pytest.approx(4, rel=.1)


# ---- the report itself
def test_report_is_identical_apart_from_the_addition(tmp_path):
    from src import visual_report
    data = {"day": "x", "drives": [], "details": 1, "auto": {"main": ["a"], "drives": {}}}
    (tmp_path / "data.json").write_text(json.dumps(data))
    visual_report.build(tmp_path)
    before = (tmp_path / "report.html").read_text(encoding="utf-8")
    (tmp_path / "additions_rendered.json").write_text(json.dumps({"items": [{"title": "</script>"}]}))
    visual_report.build(tmp_path)
    after = (tmp_path / "report.html").read_text(encoding="utf-8")
    def part(t):
        return json.loads(t.split('id="d">')[1].split("</script>")[0])
    a, b = part(before), part(after)
    assert b.pop("additions") == [{"title": "</script>"}] and a == b
    (tmp_path / "additions_rendered.json").unlink()
    visual_report.build(tmp_path)
    assert (tmp_path / "report.html").read_text(encoding="utf-8") == before


def test_rejected_additions_leave_the_report_as_it_was(tmp_path, monkeypatch, c):
    d = tmp_path / "2019-11-14"
    d.mkdir()
    (d / "data.json").write_text(json.dumps({"day": "x", "drives": [], "details": 1, "auto": {"main": ["a"], "drives": {}}}))
    from src import visual_report
    visual_report.build(d)
    before = (d / "report.html").read_text(encoding="utf-8")
    monkeypatch.setattr(additions, "load_context", lambda *a: c)
    (d / "additions.json").write_text(json.dumps(proposal(message="no evidence")))
    assert additions.run(d, {"daily": {"model": "MB1"}})
    assert (d / "report.html").read_text(encoding="utf-8") == before
    assert json.loads((d / "agent_status.json").read_text())["status"] == "rejected"


