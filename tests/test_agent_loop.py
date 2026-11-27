"""The agent loop with a fake model: every way it can end, and the report staying safe.   python -m pytest -q"""
import json

import pytest

from src.agent import additions, loop, run as agent_run
from src.agent.loop import Call, Limits, Reply
from tests.test_agent import ctx, panel


@pytest.fixture(scope="module")
def c():
    return ctx()


def item(**k):
    return {"drives": [0], "title": "New damage", "message": "Total writes stand at {e1.value_now}.", "reason": "Not easy to see.",
            "panels": [panel(signals=["r_241"])], "resources": [], **k}


LOOK = Call("a", "describe_change", {"drive": 0, "signal": "r_241"})


class Fake:
    """Plays a list of replies; a reply may be a function of the messages so far."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, system, messages, tools):
        self.seen.append(json.loads(json.dumps(messages, default=str)))
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        r = r(messages) if callable(r) else r
        return r if isinstance(r, Reply) else Reply(list(r), tokens=10)


def submit(*items):
    return Call("s", "submit", {"items": list(items)})


def test_normal_path_is_accepted_and_replays_to_the_same_numbers(c):
    res = loop.run(c, Fake([LOOK], [Call("p", "preview", {"items": [item()]})], [submit(item())]), picture=lambda items: b"png")
    assert res["status"] == "accepted" and res["stats"]["lookups"] == 1 and res["stats"]["previews"] == 1
    bad, out = additions.apply(None, res["proposal"], c)
    assert bad == [] and out[0]["message"] == "Total writes stand at 74." and out[0]["by"] == "agent"


def test_picture_is_shown_only_for_a_correct_preview(c):
    shown = []
    f = Fake([LOOK], [Call("p", "preview", {"items": [item(message="no evidence")]})], [Call("q", "preview", {"items": [item()]})], [submit(item())])
    loop.run(c, f, picture=lambda items: shown.append(items) or b"png")
    assert len(shown) == 1
    assert f.seen[2][-1]["results"][0]["result"]["problems"] and f.seen[3][-1]["results"][0]["png"]


def test_rejected_then_fixed(c):
    res = loop.run(c, Fake([LOOK], [submit(item(message="Replace it."))], [submit(item())]))
    assert res["status"] == "accepted" and res["stats"]["submits"] == 2


def test_rejected_three_times(c):
    res = loop.run(c, Fake([LOOK], [submit(item(title="Replace it"))]))
    assert res["status"] == "rejected" and res["stats"]["submits"] == 3 and "proposal" not in res


def test_nothing_to_add(c):
    assert loop.run(c, Fake([Call("n", "nothing_to_add", {"reason": "all clear"})]))["status"] == "nothing"
    assert loop.run(c, Fake([submit()]))["status"] == "nothing"


def test_stops_without_tools(c):
    assert loop.run(c, Fake(Reply([], "I think...")))["status"] == "stopped"


def test_limits(c):
    assert "turns" in loop.run(c, Fake([LOOK]), Limits(turns=3, lookups=99))["reason"]
    assert "lookups" in loop.run(c, Fake([LOOK]), Limits(lookups=2))["reason"]
    assert "tokens" in loop.run(c, Fake(Reply([LOOK], tokens=99)), Limits(tokens=50))["reason"]
    t = iter(range(0, 10000, 100))
    assert "seconds" in loop.run(c, Fake([LOOK]), Limits(seconds=250), clock=lambda: next(t))["reason"]


def test_previews_run_out_without_ending_the_run(c):
    p = Call("p", "preview", {"items": [item()]})
    res = loop.run(c, Fake([LOOK], [p], [p], [submit(item())]), Limits(previews=1))
    assert res["status"] == "accepted"


def test_tool_errors_go_back_to_the_model(c):
    f = Fake([Call("x", "read_file", {"path": "labels"}), Call("y", "describe_change", {"drive": 0, "signal": "r_183", "date": "2019-12-01"})],
             [Call("n", "nothing_to_add", {"reason": "x"})])
    loop.run(c, f)
    assert all("error" in r["result"] for r in f.seen[1][-1]["results"])


def test_a_crashing_model_is_contained(c):
    def boom(messages):
        raise ConnectionError("no network")
    res = loop.run(c, Fake(boom))
    assert res["status"] == "failed" and "no network" in res["reason"]


@pytest.mark.parametrize("args", [{}, {"items": None}, {"items": "x"}, {"items": [None]}, {"items": [{"drives": [0]}]}, {"items": [item()] * 9}])
def test_malformed_submissions_are_rejected(c, args):
    assert loop.run(c, Fake([LOOK], [Call("s", "submit", args)]))["status"] == "rejected"


def test_evidence_must_come_from_this_run(c):
    assert loop.run(c, Fake([submit(item())]))["status"] == "rejected"                     # e1 was never looked up


def test_the_model_never_sees_later_data(c):
    f = Fake([LOOK], [Call("b", "past_cases", {"drive": 0})], [Call("n", "nothing_to_add", {"reason": "x"})])
    loop.run(c, f)
    assert not any(f"2019-11-{d}" in json.dumps(f.seen) for d in range(15, 31)) and "2019-12" not in json.dumps(f.seen)


def test_start_is_small_and_tools_take_no_date(c):
    assert len(json.dumps(loop.overview(c))) < 4000
    assert not any("date" in t["input_schema"]["properties"] or "day" in t["input_schema"]["properties"] for t in loop.tool_list())


# ---- the report
def folder(tmp_path):
    from src import visual_report
    d = tmp_path / "2019-11-14"
    d.mkdir()
    (d / "data.json").write_text(json.dumps({"day": "2019-11-14", "drives": [], "details": 1, "auto": {"main": ["a"], "drives": {}}}))
    visual_report.build(d)
    return d, (d / "report.html").read_text(encoding="utf-8")


def page_data(t):
    return json.loads(t.split('id="d">')[1].split("</script>")[0])


def test_accepted_items_are_added_and_nothing_else_changes(tmp_path, c, monkeypatch):
    monkeypatch.setattr(agent_run.look, "snapshot_items", lambda *a: None)
    d, before = folder(tmp_path)
    assert agent_run.run_day(d, {}, Fake([LOOK], [submit(item())]), ctx=c)["status"] == "accepted"
    a, b = page_data(before), page_data((d / "report.html").read_text(encoding="utf-8"))
    assert b.pop("additions")[0]["title"] == "New damage" and a == b


@pytest.mark.parametrize("fake", [Fake([submit(item(title="Replace it"))]), Fake(Reply([])), Fake(lambda m: 1 / 0),
                                  Fake([Call("n", "nothing_to_add", {"reason": "x"})])])
def test_every_other_outcome_leaves_the_report_identical(tmp_path, c, fake):
    d, before = folder(tmp_path)
    (d / "additions_rendered.json").write_text(json.dumps({"items": [{"title": "old"}]}))        # from an earlier run
    assert agent_run.run_day(d, {}, fake, ctx=c)["status"] != "accepted"
    assert (d / "report.html").read_text(encoding="utf-8") == before
    assert json.loads((d / "agent_status.json").read_text())["reason"] is not None


def test_a_broken_context_is_contained(tmp_path):
    d, before = folder(tmp_path)
    assert agent_run.run_day(d, {"daily": {"model": "MB1"}}, Fake([LOOK]))["status"] == "failed"
    assert (d / "report.html").read_text(encoding="utf-8") == before


def test_running_out_of_lookups_still_allows_a_decision(c):
    f = Fake([LOOK], [LOOK], [Call("n", "nothing_to_add", {"reason": "x"})])
    assert loop.run(c, f, Limits(lookups=1))["status"] == "nothing"
    assert "no lookups left" in json.dumps(f.seen[2]) and f.seen[1][-1]["results"][0]["result"]["lookups_left"] == 0
