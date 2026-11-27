"""Tracing, replay and the evaluation of connecting items. No real model.   python -m pytest -q"""
import copy
import json

import pytest

from src.agent import evaluate as E, loop, trace as T
from src.agent.loop import Call, Reply
from src.agent.rules import TemplateModel
from src.config import load_config
from tests.test_agent import ctx, panel
from tests.test_agent_frame import big, drop


@pytest.fixture(scope="module")
def c():
    return ctx()


ITEM = {"drives": [0], "title": "New", "message": "Total writes stand at {e1.value_now} now.", "reason": "x", "panels": [panel(signals=["r_241"])], "resources": []}


class Model:
    usage = {"calls": 0, "cost_usd_max": 0.0}

    def __init__(self, *steps):
        self.steps, self.usage = list(steps), {"calls": 0, "cost_usd_max": 0.0}

    def __call__(self, system, messages, tools):
        self.usage["cost_usd_max"] += .01
        s = self.steps.pop(0)
        if isinstance(s, Exception):
            raise s
        return Reply(s, raw={"reasoning_content": "thinking"}, tokens=5)


def good():
    return Model([Call("a", "describe_change", {"drive": 0, "signal": "r_241"})], [Call("p", "preview", {"items": [ITEM]})], [Call("s", "submit", {"items": [ITEM]})])


def one(c, tmp_path, model=None, **k):
    r = T.traced(c, model or good(), out=tmp_path, **k)
    return r, json.loads((tmp_path / f"{r['trace']}.json").read_text(encoding="utf-8"))


def test_tracing_changes_nothing(c, tmp_path):
    r, _ = one(c, tmp_path)
    p = loop.run(c, good())
    assert r["status"] == p["status"] == "accepted" and r["proposal"] == p["proposal"]


def test_a_trace_tells_the_whole_story(c, tmp_path):
    r, t = one(c, tmp_path, picture=lambda items: b"png-bytes", meta={"case": "x"})
    assert [x["reply"]["calls"][0]["name"] for x in t["turns"]] == ["describe_change", "preview", "submit"]
    assert json.loads(t["turns"][0]["sent"][0]["text"])["day"] == "2019-11-14" and t["turns"][1]["sent"][-1]["results"][0]["result"]["evidence_id"] == "e1"
    assert t["turns"][2]["sent"][-1]["results"][0]["png"]["bytes"] == 9 and "png-bytes" not in json.dumps(t)
    assert t["system"] == loop.SYSTEM + t["system"][len(loop.SYSTEM):] and t["turns"][0]["cost_usd_max"] == .01 and t["turns"][0]["reply"]["raw"]["reasoning_content"]
    assert set(t["versions"]) == {"prompt", "tools", "code", "data"} and t["result"]["proposal"]["items"] == [ITEM]


def test_failures_are_traced_too(c, tmp_path):
    r, t = one(c, tmp_path, Model(ConnectionError("no network")))
    assert r["status"] == "failed" and "no network" in t["turns"][0]["error"]


def test_a_trace_that_cannot_be_saved_does_not_stop_the_agent(c, tmp_path):
    f = tmp_path / "file"
    f.write_text("x")
    r = T.traced(c, good(), out=f)
    assert r["status"] == "accepted" and "trace_error" in r


def test_the_key_is_never_written(c, tmp_path):
    m = good()
    m._key = "thinking"                                        # pretend the key came back in an answer
    r = T.traced(c, m, out=tmp_path)
    assert "API key" in r["trace_error"] and list(tmp_path.iterdir()) == []


def test_versions_change_with_data_and_prompt(c, monkeypatch):
    a = T.versions(c)
    x = copy.deepcopy(c)
    x.smart.loc[x.smart.index[0], "r_241"] += 1
    b = T.versions(x)
    assert a["data"] != b["data"] and a["prompt"] == b["prompt"] and a == T.versions(c)
    monkeypatch.setattr(loop, "SYSTEM", "other")
    assert T.versions(c)["prompt"] != a["prompt"]


def test_replay_is_the_same_until_something_changes(c, tmp_path):
    _, t = one(c, tmp_path, picture=lambda items: b"png")
    assert T.replay(t, c) == {"same": True, "diffs": [], "then": "accepted", "now": "accepted", "reason_now": ""}
    x = copy.deepcopy(c)
    x.smart["r_241"] += 5
    r = T.replay(t, x)
    assert not r["same"] and any("describe_change differs in" in d and "value_now" in d for d in r["diffs"])


def test_replay_shows_changed_instructions_and_a_stricter_checker(c, tmp_path, monkeypatch):
    _, t = one(c, tmp_path)
    monkeypatch.setattr(loop, "SYSTEM", "other")
    assert "turn 1: the instructions changed" in T.replay(t, c)["diffs"]
    monkeypatch.setattr(loop.additions, "check_new", lambda *a: ["no"])
    r = T.replay(t, c)
    assert not r["same"] and r["now"] != "accepted"


def test_page_escapes_what_a_model_wrote(c, tmp_path):
    _, t = one(c, tmp_path)
    t["turns"][0]["reply"]["text"] = "<script>alert(1)</script>"
    t["result"]["proposal"]["items"][0]["title"] = "<img src=x>"
    p = T.page([t])
    assert "<script>alert" not in p and "<img src=x>" not in p and "&lt;img" in p


# ---- evaluation of connecting items
@pytest.fixture(scope="module")
def base():
    x = drop(big())                                            # gives the alarm list judged cases
    x.smart = x.smart.drop_duplicates(["disk_id", "ds"])
    return x


def test_a_planted_drop_stands_out_and_the_silent_cases_do_not(base):
    for kind, want in (("drop_before", True), ("same_day", True), ("extreme_steady", True), ("none", False), ("chance", False)):
        x, t = E.plant(base, kind, 1)
        s = {d["drive"]: d["stands_out"] for d in loop.overview(x)["drives"]}
        d = t.get("about") or (t["drives"] or [None])[0]
        assert bool(s.get(d)) == want if d is not None else not any(s.values()), (kind, s)


def test_template_solves_the_connecting_cases_and_stays_silent(base):
    cfg = load_config()
    r = E.evaluate("template", {"group": base, "other": base}, cfg, seeds=2, kinds=E.CONNECT + E.SILENT)
    assert all(c["right"] for c in r["cases"]), [(c["case"], c["status"], c["reason"], c["items"]) for c in r["cases"] if not c["right"]]


def test_claiming_an_order_on_the_same_day_is_wrong():
    t = {"kind": "same_day", "drives": [], "signal": "writes", "about": 1}
    def res(msg):
        return {"status": "accepted", "reason": "", "stats": {}, "proposal": {"calls": [], "items": [{"drives": [1], "title": "Drop", "message": msg, "panels": []}]}}
    assert E.score(res("Writes fell before the block counters"), t)["right"] is False
    assert E.score(res("Writes fell on the same log as the block counters"), t)["right"] is True


def test_consistency_and_interval():
    def case(seed, ans):
        return {"case": "rate", "seed": seed, "status": "accepted", "answer": ans}
    assert E.consistency([case(0, 1), case(0, 1), case(1, 1), case(1, 2)]) == "1/2" and E.consistency([case(0, 1)]) == "–"
    lo, hi = E.wilson(12, 18)
    assert round(lo, 2) == .44 and round(hi, 2) == .84 and E.wilson(0, 0) == (0.0, 1.0)


def test_evaluation_stops_at_its_cost_limit(base):
    made = []

    def make(name, cfg):
        m = Model([Call("n", "nothing_to_add", {"reason": "x"})])
        made.append(m)
        return m, "full"
    r = E.evaluate("agent", {"group": base, "other": base}, {}, seeds=5, make=make, max_cost=.025, kinds=("none",))
    assert len(made) == 3 and "cost limit" in r["stopped"]


def test_regressions_are_listed():
    a = {"cases": [{"case": "rate", "seed": 0, "repeat": 0, "right": True}]}
    b = {"cases": [{"case": "rate", "seed": 0, "repeat": 0, "right": False}]}
    assert E.changes(a, b) == ["BROKEN: rate seed 0 repeat 0"] and E.changes(b, a)[0].startswith("fixed") and E.changes(a, a) == []


def test_dev_and_test_days_do_not_overlap():
    used = {k: {v["group"], v["other"], *v["real"]} for k, v in E.DAYS.items()}
    assert not used["dev"] & used["test"]


def test_an_evaluation_run_can_be_rebuilt_and_replayed(base, tmp_path, monkeypatch):
    r = E.evaluate("template", {"group": base, "other": base}, load_config(), seeds=1, kinds=("drop_before",), trace_dir=tmp_path)
    t = json.loads((tmp_path / f"{r['cases'][0]['trace']}.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(E, "load_context", lambda *a: base)
    assert T.replay(t, E.rebuild(t, load_config()))["same"]


def test_page_shows_the_numbers_of_that_run(c, tmp_path):
    _, t = one(c, tmp_path)
    assert "Total writes stand at 74 now." in T.page([t])


def test_repeats_do_not_narrow_the_interval():
    def r(n):
        return {"version": "x", "real_days": [], "cases": [{"case": "rate", "seed": s, "repeat": k, "right": s < 3, "status": "accepted", "answer": [], "extra_items": 0,
                                                             "refused_drafts": 0, "stats": {}, "cost": 0.0} for s in range(5) for k in range(n)]}
    assert E.summary(r(1))["95% interval"] == E.summary(r(4))["95% interval"]
