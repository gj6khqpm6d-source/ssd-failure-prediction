"""Rules, one-call version, batch and daily integration, evaluation. No real model.   python -m pytest -q"""
import json

import numpy as np
import pandas as pd
import pytest

from src.agent import additions, evaluate as E, loop, run as R
from src.agent.context import DayContext, scan_day
from src.agent.loop import Call, Reply
from src.agent.rules import RuleModel
from src.config import load_config

DAY = pd.Timestamp("2019-11-14")
SIG = ["r_183", "r_180", "r_5", "r_177", "r_187", "r_199", "r_241", "r_242", "writes"]


def big(n=6):
    """A day with n jump drives among 600 ordinary ones."""
    rng = np.random.default_rng(1)
    f = pd.DataFrame({"disk_id": range(600), "ds": DAY, "r_9": 10000.0, **{c: rng.normal(100, 5, 600) for c in SIG}})
    f[["r_183", "r_5", "r_187", "r_199"]] = 0.0
    f["r_199"] = rng.poisson(2, 600).astype(float)
    for c in SIG:
        f[c + "_d7"] = 0.0
    f.loc[: n - 1, ["r_183", "r_183_d7"]] = 2.0
    days = pd.date_range("2019-09-01", DAY)
    sm = pd.concat([pd.DataFrame({"disk_id": d, "ds": days, "r_9": 1.0, **{c: 100.0 for c in SIG}}) for d in range(n)])
    sm["r_183"] = np.where(sm["ds"] >= DAY, 2.0, 0.0)
    b = pd.DataFrame(index=days)
    for c in SIG:
        for q in (.05, .25, .5, .75, .95):
            b[f"{c}|{q}"] = float(f[c].quantile(q))
    al = pd.DataFrame({"disk_id": list(range(n)), "first_alarm_day": DAY, "pattern": "jump", "status": "pending", "wear": 1.0})
    dr = [{"disk_id": d, "pattern": "jump", "now": {}, "peers": {"range": {}}} for d in range(n)]
    x = DayContext(DAY, {"day": str(DAY.date()), "drives": dr, "signals": {"r_183": "", "r_177": "", "writes": ""}}, sm, f, b, al, SIG)
    x.scan = scan_day(x, n_ref=10)
    return x


@pytest.fixture(scope="module")
def base():
    return big()


# ---- planted cases
def test_ordinary_drives_have_nothing_beyond_the_block_counters(base):
    x = E.ordinary(base)
    x.scan["drives"] = {str(d): E.scan_drive(x, d) for d in x.drives}
    assert all(a["block_counter"] for v in x.scan["drives"].values() for a in v)
    assert base.scan["drives"] == big().scan["drives"]                          # the original is untouched


@pytest.mark.parametrize("kind", E.KINDS)
def test_planting_is_repeatable_and_really_there(base, kind):
    a, t = E.plant(base, kind, 1)
    b, u = E.plant(base, kind, 1)
    assert t == u and a.scan == b.scan
    if kind in ("unreported", "ratio"):
        assert t["signal"] in {q["signal"] for q in a.scan["drives"][str(t["drives"][0])]}
    if kind == "none":
        assert t["drives"] == []
    if kind.startswith("group"):
        assert len(t["drives"]) >= 4


def test_rules_solve_what_they_know_and_miss_what_they_do_not(base):
    cfg = load_config()
    r = E.evaluate("rules", {"group": base, "other": base}, cfg, seeds=2, real={"d": base})
    got = {k: [c["right"] for c in r["cases"] if c["case"] == k] for k in E.KINDS}
    assert all(got["rate"]) and all(got["unreported"]) and all(got["group_known"]) and all(got["none"])
    assert not any(got["group_new"])                                            # no rule for that signal: room for a model
    assert "| rules |" in E.table([r])


def test_scoring_needs_the_right_drive_and_the_right_signal():
    truth = {"kind": "rate", "drives": [1], "signal": "r_183"}
    def p(drive, sig):
        return {"calls": [], "items": [{"drives": [drive], "message": "", "panels": [{"signals": [sig]}]}]}
    assert E.found(p(1, "r_183"), truth) == [True] and E.found(p(2, "r_183"), truth) == [False] and E.found(p(1, "r_5"), truth) == [False]
    by_evidence = {"calls": [{"tool": "rate_change", "args": {"drive": 1, "signal": "r_183"}}], "items": [{"drives": [1], "message": "{e1.name}", "panels": []}]}
    assert E.found(by_evidence, truth) == [True]
    assert E.score({"status": "failed", "reason": "", "stats": {}}, {"kind": "none", "drives": [], "signal": None})["right"] is False   # a crash is not "nothing"


# ---- rules and the one-call version
def test_rule_items_pass_the_same_checker(base):
    x, _ = E.plant(base, "rate", 0)
    res = loop.run(x, RuleModel(), by="rules")
    assert res["status"] == "accepted" and res["proposal"]["by"] == "rules"
    assert additions.apply(None, res["proposal"], x)[0] == []


def test_one_call_version_gets_facts_and_no_lookup_tools(base):
    seen = {}

    def m(system, messages, tools):
        seen.setdefault("tools", {t["name"] for t in tools})
        seen.setdefault("start", json.loads(messages[0]["text"]))
        return Reply([Call("x", "how_rare", {"drive": 0, "signal": "r_241"})] if len(messages) == 1 else [Call("n", "nothing_to_add", {"reason": "x"})])
    res = loop.run(base, m, mode="single")
    assert seen["tools"] == {"submit", "nothing_to_add"} and any(f["lookup"] == "list_abnormal" for f in seen["start"]["lookups"])
    assert res["status"] == "nothing" and "no lookups" in json.dumps(res["log"])


def test_a_picture_that_fails_does_not_stop_the_agent(base):
    it = {"drives": [0], "title": "New", "message": "{e1.name} is now {e1.value_now} on this drive.", "reason": "x", "panels": [], "resources": []}
    base, t = E.plant(base, "unreported", 1)
    it["drives"] = t["drives"]
    steps = [[Call("a", "describe_change", {"drive": t["drives"][0], "signal": "r_242"})], [Call("p", "preview", {"items": [it]})], [Call("s", "submit", {"items": [it]})]]
    def boom(items):
        raise OSError("no browser")
    assert loop.run(base, lambda *a: Reply(steps.pop(0)), picture=boom)["status"] == "accepted"


# ---- daily and batch
def test_missing_key_is_its_own_status_and_changes_no_report(tmp_path, monkeypatch):
    cfg = load_config()
    monkeypatch.delenv(cfg["agent"]["key_env"], raising=False)
    (tmp_path / "report.html").write_text("base")
    r = R.run_safely(tmp_path, cfg)
    assert r["status"] == "no_model" and cfg["agent"]["key_env"] in r["reason"]
    assert (tmp_path / "report.html").read_text() == "base" and json.loads((tmp_path / "agent_status.json").read_text())["status"] == "no_model"


def test_run_safely_never_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "run_day", lambda *a, **k: 1 / 0)
    assert R.run_safely(tmp_path, load_config(), rules=True)["status"] == "failed"


def test_batch_stops_at_the_total_cost_limit(tmp_path, monkeypatch, capsys):
    cfg = load_config()
    for d in ("2019-11-01", "2019-11-02", "2019-11-03"):
        (tmp_path / "reports/daily" / d).mkdir(parents=True)
        (tmp_path / "reports/daily" / d / "data.json").write_text("{}")
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "load_config", lambda: {**cfg, "agent": {**cfg["agent"], "max_cost_usd_total": 0.5}})
    monkeypatch.setattr(R, "run_safely", lambda *a: {"status": "nothing", "reason": "", "stats": {"model": {"cost_usd_max": 0.3}}})
    monkeypatch.setattr("sys.argv", ["run", "--date", "2019-11-01", "--to", "2019-11-03", "--rules"])
    R.main()
    out = capsys.readouterr().out
    assert "stopped before 2019-11-03" in out and out.count(" nothing ") == 2


def test_daily_calls_the_agent_only_for_report_days(monkeypatch):
    from src import daily
    called = []
    st = iter(["report", "no_alarm", "no_data", "error"])
    monkeypatch.setattr(daily, "run_day", lambda *a: {"status": next(st)})
    monkeypatch.setattr(R, "run_safely", lambda folder, cfg, rules: called.append(folder.name) or {"status": "nothing", "reason": ""})
    monkeypatch.setattr("sys.argv", ["daily", "--date", "2019-11-01", "--to", "2019-11-04", "--agent", "rules"])
    with pytest.raises(SystemExit):
        daily.main()
    assert called == ["2019-11-01"]


def test_overclaiming_words_are_rejected():
    import re
    from src.visual_report import BANNED
    for w in ("This proves wear", "It confirms damage", "Certainly old"):
        assert re.search(BANNED, w, re.I)


# ---- repetition
def test_an_item_that_repeats_the_report_is_refused(base):
    box = additions.Toolbox(base)
    assert box.call("describe_change", {"drive": 0, "signal": "r_183"})["new_to_report"] is False
    box.call("past_cases", {"drive": 0})
    it = {"drives": [0], "title": "New", "message": "{e1.name} is {e1.value_now}; {e2.failed} of {e2.judged} failed.", "reason": "x", "panels": [], "resources": []}
    assert additions.check_items([it], box, base) == [] and "already shows" in additions.check_new([it], box, base)[0]


def test_the_block_jump_itself_is_never_a_shared_finding(base):
    assert additions.Toolbox(base).call("shared_group", {"signal": "r_183"})["new_to_report"] is False


def test_new_evidence_is_recognised(base):
    for kind, tool in (("rate", "rate_change"), ("unreported", "how_rare"), ("group_new", "shared_group"), ("group_known", "shared_group")):
        x, t = E.plant(base, kind, 1)
        a = {"signal": t["signal"]} | ({} if "group" in kind else {"drive": t["drives"][0]})
        assert additions.Toolbox(x).call(tool, a)["new_to_report"], kind
    x, t = E.plant(base, "ratio", 1)
    assert additions.Toolbox(x).call("fixed_ratio", {"drive": t["drives"][0], "signal": "r_183", "other": "r_187"})["new_to_report"]


def test_duplicate_and_empty_panels_are_refused(base):
    x, t = E.plant(base, "rate", 1)
    d, box = t["drives"][0], additions.Toolbox(x)
    box.call("rate_change", {"drive": d, "signal": "r_183"})
    p = {"signals": ["r_183"], "drives": [d], "days": 60, "reference": "none", "highlight": None}
    it = {"drives": [d], "title": "x", "message": "{e1.break_day}", "reason": "x", "resources": []}
    assert "already has a line" in additions.check_new([{**it, "panels": [{**p, "chart": "line"}]}], box, x)[0]
    assert additions.check_new([{**it, "panels": [{**p, "chart": "changes"}]}], box, x) == []
    assert "no panel shows" in additions.check_new([{**it, "panels": [{**p, "chart": "changes", "signals": ["r_187"]}]}], box, x)[0]
    o = [i for i in x.drives if i != d][:2]
    assert any("nothing changed before" in b for b in additions.check_new([{**it, "panels": [{**p, "chart": "events", "drives": o}]}], box, x))


def test_instructions_state_the_chart_and_word_limits():
    assert "{" not in loop.SYSTEM.replace("{e1.field}", "").replace("{eN.field}", "").replace("{e2.value_now}", "")
    assert "events: 1; 2-15" in loop.SYSTEM and "reason 25" in loop.SYSTEM


def test_one_measurement_under_two_names_is_not_a_finding(base):
    x, t = E.plant(base, "unreported", 1)
    d = t["drives"][0]
    assert additions.Toolbox(x).call("how_rare", {"drive": d, "signal": "r_242"})["new_to_report"]
    for f in (x.fleet_day, x.smart):
        f["r_177"] = f["r_242"]                                                 # r_177 is charted; r_242 is now its copy
    b = additions.Toolbox(x)
    assert frozenset(("r_177", "r_242")) in b.twins
    assert not b.call("how_rare", {"drive": d, "signal": "r_242"})["new_to_report"]
    assert "r_242" not in b.call("list_abnormal", {"drive": d})["not_in_report"]
    for f in (x.smart,):
        f["r_242"] = f["r_177"] = f.groupby("disk_id").cumcount().astype(float)
    assert not b.call("fixed_ratio", {"drive": d, "signal": "r_177", "other": "r_242"})["new_to_report"]


# ---- connecting items and combined charts
from src.agent import combined, views                                            # noqa: E402


def drop(base):
    """Drive 0's temperature-like signal r_187 is steady for weeks, then falls three days before the report day."""
    x = E.ordinary(base)
    E._series(x, 0, "r_242", lambda t: np.where(t >= -2, 10.0, 100.0 + t % 5))
    al = x.alarms
    f = {"wear": 1.0, "workload": 1.0, "temperature": 30.0, "age": 2.0, "crc": 0.0, "uncorrectable": 0.0}
    al = al.assign(**f)
    old = pd.DataFrame([{"disk_id": 100 + i, "first_alarm_day": DAY - pd.Timedelta(days=40 - i), "pattern": "jump", "status": "correct", **f, "wear": 1.0 + i} for i in range(6)])
    x.alarms = pd.concat([old, al], ignore_index=True)
    s = x.smart[x.smart["disk_id"] == 0]
    x.smart = pd.concat([x.smart, s.assign(disk_id=100)], ignore_index=True)
    x.scan = {**x.scan, "drives": {str(i): E.scan_drive(x, i) for i in x.drives}}
    return x


def connecting(**k):
    return {"drives": [0], "title": "Reads fell before the jump", "message": "{e1.name} is outside its past since {e1.outside_since}; {e2.name} changed on {e2.last_change}.",
            "reason": "Did the drive behave unlike before?", "resources": [],
            "panels": [{"chart": "together", "signals": ["r_242", "r_183"], "drives": [0], "days": 60, "reference": "fleet", "highlight": None}], **k}


def filled(x):
    b = additions.Toolbox(x)
    b.call("own_history", {"drive": 0, "signal": "r_242"})
    b.call("describe_change", {"drive": 0, "signal": "r_183"})
    b.call("similar_case", {"drive": 0})
    b.evidence["e1"]["new"] = False                                             # as if the report charted it
    return b


def test_own_history_finds_a_drop_and_when_it_began(base):
    x = drop(base)
    r = additions.Toolbox(x).call("own_history", {"drive": 0, "signal": "r_242"})
    assert r["stands_out"] and r["side"] == "below" and r["outside_since"] == "2019-11-12" and r["last_log_inside"] == "2019-11-11"
    assert not additions.Toolbox(x).call("own_history", {"drive": 1, "signal": "r_242"})["stands_out"]


def test_a_steadily_growing_counter_is_not_unlike_its_past(base):
    x = E.ordinary(base)
    E._series(x, 0, "r_177", lambda t: 500.0 + t)
    r = additions.Toolbox(x).call("own_history", {"drive": 0, "signal": "r_177"})
    assert r["measure"] == "growth per day" and r["outside"] == "no"


def test_a_connecting_item_is_accepted(base):
    x = drop(base)
    b = filled(x)
    assert additions.check_items([connecting()], b, x) == [] and additions.check_new([connecting()], b, x) == []


@pytest.mark.parametrize("change,word", [
    ({"message": "{e2.name} changed on {e2.last_change}."}, "already shows"),
    ({"message": "{e1.name} is outside since {e1.outside_since}."}, "two different facts"),
    ({"panels": []}, "needs a together"),
    ({"reason": "Shows both."}, "question"),
    ({"message": "{e1.name}; {e3.case_outcome} for drive {e3.case_drive}."}, "does not show")])
def test_weak_connecting_items_are_refused(base, change, word):
    x = drop(base)
    b = filled(x)
    assert word in " ".join(additions.check_new([connecting(**change)], b, x))


def test_a_case_panel_must_show_the_cited_case(base):
    x = drop(base)
    b = filled(x)
    p = {"chart": "case", "signals": ["r_242"], "drives": [0], "days": 40, "reference": "none", "highlight": 100}
    it = connecting(panels=[p], message="{e1.name} now {e1.now}; drive {e3.case_drive} {e3.case_outcome}.")
    assert b.evidence["e3"]["result"]["case_id"] == 100 and additions.check_new([it], b, x) == []
    b.evidence["e3"]["result"]["case_id"] = 101
    assert "similar_case result" in " ".join(additions.check_new([it], b, x))


def test_combined_pictures_match_the_data_and_a_moved_point_is_caught(base):
    x = drop(base)
    for p in (connecting()["panels"][0], {"chart": "case", "signals": ["r_242", "r_177"], "drives": [0], "days": 40, "reference": "none", "highlight": 100},
              {"chart": "profile", "signals": ["r_183", "r_242"], "drives": [0, 1, 2], "days": 60, "reference": "none", "highlight": None}):
        assert views.check_panel(p, x) == []
        svg, bad, t = views.draw_svg([p], x)
        assert bad == [] and t
        import re
        m = re.search(r'c[xy]="([0-9.]+)"', svg if p["chart"] == "profile" else svg[svg.index("<circle"):].replace('cx="', 'zz="', 1))
        moved = svg.replace(m.group(0), m.group(0).replace(m.group(1), str(float(m.group(1)) + 9)))
        assert views.read_back(moved, [p], x)[0]


def test_an_unjudged_drive_cannot_be_a_case(base):
    x = drop(base)
    p = {"chart": "case", "signals": ["r_242"], "drives": [0], "days": 40, "reference": "none", "highlight": 1}
    assert "case_id" in views.check_panel(p, x)[0]
    x.alarms.loc[x.alarms["disk_id"] == 100, "status"] = "pending"
    assert "case_id" in views.check_panel({**p, "highlight": 100}, x)[0]
    assert additions.Toolbox(x).call("similar_case", {"drive": 0})["case_id"] != 100


def test_writes_and_total_writes_are_one_fact(base):
    b = additions.Toolbox(base)
    assert b.place("writes") == b.place("r_241") and b.place("r_5") == b.place("r_180") != b.place("r_177")


def test_a_number_is_not_put_on_another_days_date(base):
    x = drop(base)
    b = filled(x)
    wrong = connecting(message="{e1.name} fell to {e1.now} on {e1.outside_since}; {e2.name} changed on {e2.last_change}.")
    assert "not on e1.outside_since" in " ".join(additions.check_new([wrong], b, x))
    right = connecting(message="{e1.name} fell to {e1.value_on_outside_since} on {e1.outside_since}; {e2.name} changed on {e2.last_change}.")
    assert additions.check_new([right], b, x) == []


def test_one_fact_is_drawn_once(base):
    x = drop(base)
    p = {**connecting()["panels"][0], "signals": ["r_242", "r_183", "r_5"]}
    assert "same fact" in " ".join(additions.check_new([connecting(panels=[p])], filled(x), x))


def test_a_case_number_is_shown_as_a_name():
    from src.agent.tools import show
    assert show("case_id", 8302) == "8302"


def test_one_drives_fact_cannot_carry_a_message_about_several(base):
    x = drop(base)
    b = filled(x)
    assert "ONE drive" in " ".join(additions.check_new([connecting(drives=[0, 1])], b, x))
    p = {"chart": "profile", "signals": ["r_242", "r_183"], "drives": [0, 1], "days": 60, "reference": "none", "highlight": None}
    assert additions.check_new([connecting(drives=[0, 1], panels=[p])], b, x) == []
