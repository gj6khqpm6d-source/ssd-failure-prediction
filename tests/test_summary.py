"""The written summary with suggested checks. No real model.   python -m pytest -q"""
import copy
import json

import pytest

from src import visual_report
from src.agent import summary as S
from src.agent.loop import Call, Reply
from tests.test_agent import ctx


@pytest.fixture(scope="module")
def c():
    x = ctx()
    x.data |= {"threshold": .5, "record": {"correct": 10, "false": 5, "pending": 2}, "jump_record": {"correct": 9, "false": 1, "pending": 1},
               "other_record": {"correct": 1, "false": 4, "pending": 1}, "gaps": [], "ongoing": []}
    for d, (score, sim) in zip(x.data["drives"], ((.6, (9, 1, 1)), (.9, (1, 4, 0)))):
        d |= {"score": score, "age_years": 2.0, "previous_alarms": [], "similar": dict(zip(("correct", "false", "pending"), sim))}
    return x


class Model:
    def __init__(self, *answers):
        self.answers, self.usage, self.seen = list(answers), {"calls": 0, "cost_usd_max": 0.0}, []

    def __call__(self, system, messages, tools):
        self.seen.append(copy.deepcopy([m for m in messages if m["role"] != "assistant"]))
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return Reply([Call("s", "submit_summary", a(json.loads(messages[0]["text"])["lookups"]) if callable(a) else a)])


def good(f):
    day = next(x for x in f if x["lookup"] == "day_facts")["evidence_id"]
    drv = {x["drive"]: x["evidence_id"] for x in f if x["lookup"] == "drive_facts"}
    return {"headline": f"{{{day}.alarms}} new alarms today.", "trust": f"{{{day}.failed}} of {{{day}.judged}} judged alarms failed.",
            "drives": [{"drive": d, "why": WHY.replace("E", e) + odd(f, d)} for d, e in drv.items()]}


def odd(f, d):
    """A lookup of the drive that stands out, when it has one (the fixture's drive 0 does): a mark the rule may use."""
    x = next((x for x in f if x.get("drive") == d and x.get("stands_out")), None)
    return f" Also, {{{x['evidence_id']}.name}} stands out." if x else ""


# cites every fact the rule may use: the block pattern, the track record and the report's marks
WHY = "{E.pattern}; {E.similar_failed} of {E.similar_judged} earlier alarms like it failed, and {E.outside_normal_range_today}."


def test_the_template_is_accepted_filled_and_ordered(c):
    r = S.write(c, S.TemplateSummary(), by="template")
    assert r["status"] == "accepted", r["reason"]
    bad, out = S.apply(r["proposal"], c)
    assert not bad and [x["drive"] for x in out["drives"]] == [0, 1] and [x["action"] for x in out["drives"]] == ["check_first", "no_action"]
    # a check-first line says only what sets the drive apart, with its number; code states the group record once, at the top
    assert out["drives"][0]["why"] == "Total LBAs written (241) at 900, above the usual high of 108 for its age."
    assert "earlier alarms" not in out["drives"][0]["why"] and "9 of 10 judged alarms with a new jump failed" in out["trust"]


def test_order_is_suggestion_then_score(c):
    r = S.write(c, Model(good), by="single")
    _, out = S.apply(r["proposal"], c)
    assert [(x["drive"], x["action"]) for x in out["drives"]] == [(0, "check_first"), (1, "no_action")]   # code's suggestion first, not score
    x = copy.deepcopy(c)
    x.data["drives"][1] |= {"pattern": "jump", "similar": {"correct": 9, "false": 1, "pending": 0},
                            "now": {"r_177": 50.0}, "peers": {"range": {"r_177": [0.0, 10.0]}}}   # both check first: the higher score first
    _, out = S.apply(S.write(x, Model(good), by="single")["proposal"], x)
    assert [(x["drive"], x["action"]) for x in out["drives"]] == [(1, "check_first"), (0, "check_first")]


def change(f, how):
    s = good(f)
    how(s, f)
    return s


def other(f, d):
    return next(x["evidence_id"] for x in f if x["lookup"] == "drive_facts" and x["drive"] == d)


@pytest.mark.parametrize("how, says", [
    (lambda s, f: s["drives"].pop(), "no entry for drive"),
    (lambda s, f: s["drives"].append(dict(s["drives"][0])), "more than one entry"),
    (lambda s, f: s["drives"][0].update(action="check_first"), "code chooses the suggestion"),
    (lambda s, f: s["drives"][0].update(why=f"Score {{{other(f, 0)}.score}}."), "the why must cite the other signals"),
    (lambda s, f: s["drives"][1].update(why=f"Score {{{other(f, 1)}.score}}."), "the why must cite how earlier alarms like it ended"),
    (lambda s, f: s.update(headline="{e1.alarms} new alarms; the top-ranked drive matters most."), "ranks drives"),
    (lambda s, f: s["drives"][0].update(drive=99), "not a drive of this report"),
    (lambda s, f: s.update(headline="Two new alarms, 2 today."), "number typed by hand"),
    (lambda s, f: s.update(headline="These drives should be checked {e1.alarms}."), "'should'"),
    (lambda s, f: s.update(trust="Judged alarms mostly failed."), "trust: cites no evidence"),
    (lambda s, f: s.update(trust="Score {e2.score} for this one."), "trust: cite how earlier judged alarms ended"),
    (lambda s, f: s["drives"][0].update(why=f"Score {{{other(f, 1)}.score}}."), "a fact about another drive"),
    (lambda s, f: s["drives"][0].update(why="Score {e1.alarms} today."), "at least one fact about drive"),
    (lambda s, f: s["drives"][0].update(why="Score {e99.score}."), "does not exist"),
    (lambda s, f: s.update(headline="Count {e1.nothing}."), "no single value"),
])
def test_the_checker_refuses(c, how, says):
    box, f = S.gather(c)
    bad = S.check(change(f, how), box, c)
    assert any(says in b for b in bad), bad


def test_a_drive_with_a_ticket_is_check_first_and_says_so(c):
    x = copy.deepcopy(c)
    x.data["drives"][1]["ticket_today"] = True
    box, f = S.gather(x)
    assert S.suggest(box, 1) == ("check_first", ["ticket"])
    assert any("a failure ticket today" in b for b in S.check(good(f), box, x))
    s = good(f)
    s["drives"][1]["why"] = f"A failure ticket today; {s['drives'][1]['why']}"
    assert not S.check(s, box, x)


@pytest.mark.parametrize("pattern, sim, red, action, because", [
    ("jump", (9, 1), True, "check_first", ["record", "marks"]),
    ("recent", (9, 1), False, "check_today", ["record"]),        # the block counters are all there is
    ("jump", (1, 9), True, "watch", ["marks"]),
    ("flat", (1, 9), True, "watch", ["marks"]),
    ("jump", (1, 9), False, "watch", ["blocks"]),
    ("jump", (3, 0), False, "watch", ["blocks"]),          # fewer than min_judged judged: no record yet
    ("flat", (9, 1), False, "no_action", ["record"]),      # a strong record alone, with no recent change, is not enough
    ("flat", (0, 0), False, "no_action", ["blocks"]),
])
def test_the_rule_picks_the_suggestion(c, pattern, sim, red, action, because):
    x = copy.deepcopy(c)
    x.data["drives"][1] |= {"pattern": pattern, "similar": {"correct": sim[0], "false": sim[1], "pending": 0},
                            **({"now": {"r_177": 50.0}, "peers": {"range": {"r_177": [0.0, 10.0]}}} if red else {})}
    box, _ = S.gather(x)
    assert S.rule_cfg() == {"min_judged": 5, "failed_share": .5, "common_share": .5, "common_min": 3}
    assert S.suggest(box, 1) == (action, because)          # drive 1 has no stand-out lookup


def test_a_date_of_a_signal_inside_its_own_range_is_refused(c):
    box, f = S.gather(c)
    r = box.call("own_history", {"drive": 0, "signal": "writes"})
    assert r["outside"] == "no"
    s = good(f)
    s["drives"][0]["why"] = f"Writes left their range on {{{r['evidence_id']}.outside_since}}; score {{{other(f, 0)}.score}}."
    assert any("outside is no" in b for b in S.check(s, box, c))


def test_a_refused_draft_goes_back_with_its_problems(c):
    m = Model(lambda f: change(f, lambda s, f: s["drives"].pop()), good)
    r = S.write(c, m)
    assert r["status"] == "accepted" and r["stats"]["turns"] == 2
    assert "no entry for drive" in json.dumps(m.seen[1][-1]["results"][0]["result"])


def test_three_refused_drafts_publish_nothing_and_failures_never_raise(c):
    bad = lambda f: change(f, lambda s, f: s["drives"].pop())  # noqa: E731
    assert S.write(c, Model(bad, bad, bad))["status"] == "rejected"
    assert S.write(c, Model(ConnectionError("no network")))["status"] == "failed"
    assert S.write(c, type("Silent", (), {"__call__": lambda self, *a: Reply([])})())["status"] == "stopped"


def test_the_report_shows_the_summary_and_nothing_else_changes(tmp_path):
    data = {"day": "x", "drives": [], "details": 1, "auto": {"main": ["a"], "drives": {}}}
    (tmp_path / "data.json").write_text(json.dumps(data))
    visual_report.build(tmp_path)
    before = (tmp_path / "report.html").read_text(encoding="utf-8")
    (tmp_path / "summary_rendered.json").write_text(json.dumps({"by": "single", "headline": "</script>", "trust": "t", "drives": []}))
    visual_report.build(tmp_path)
    part = lambda t: json.loads(t.split('id="d">')[1].split("</script>")[0])  # noqa: E731
    a, b = part(before), part((tmp_path / "report.html").read_text(encoding="utf-8"))
    assert b.pop("summary")["headline"] == "</script>" and a == b


def test_publish_without_an_accepted_summary_removes_the_old_one(c, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "build", lambda folder: None)
    r = S.write(c, S.TemplateSummary(), by="template")
    assert S.publish(tmp_path, r["proposal"], c) == [] and (tmp_path / "summary_rendered.json").exists()
    assert S.publish(tmp_path, None, c) and not (tmp_path / "summary_rendered.json").exists()


# ---- errors of the first real sample (20 Nov): words that claim something without a fact behind them
@pytest.fixture(scope="module")
def marked(c):
    x = copy.deepcopy(c)
    x.data["drives"][1] |= {"now": {"r_177": 50.0}, "peers": {"range": {"r_177": [0.0, 10.0]}}}   # the report shows wear high in red
    return x


def facts_of(box, f, d):
    return other(f, d)


def test_drive_facts_name_what_the_report_marks(marked):
    box, f = S.gather(marked)
    r = next(x for x in f if x["lookup"] == "drive_facts" and x["drive"] == 1)
    assert r["outside_normal_range_today"].endswith("(177) is above the normal range for its age") and r["signals_outside_normal_today"] == 1
    assert r["red_marks_in_report"].startswith("the report marks")


@pytest.mark.parametrize("why, ok", [
    ("Score {E.score}; nothing beyond the block counters singles it out.", False),
    ("Score {E.score}; it is unremarkable apart from the jump.", False),
    ("Score {E.score}; writes sat below its earlier range.", False),          # names writes, cites nothing about writes
    ("Score {E.score}; {E.outside_normal_range_today}.", True),
    ("Score {E.score}; wear is high: {E.outside_normal_range_today}.", False),             # a field dump
    ("Score {E.score}; similar alarms failed {E.similar_failed} of {E.similar_judged}.", False),   # the rule used the mark: cite it
    ("Similar alarms failed {E.similar_failed} of {E.similar_judged}, while {E.outside_normal_range_today}.", True),
    ("New jump with {E.outside_normal_range_today}.", False),                 # a full clause after "with"
    ("Wear is above the normal range for its age; {E.outside_normal_range_today}.", False),   # the same words twice
])
def test_claims_in_words_need_facts(marked, why, ok):
    box, f = S.gather(marked)
    s = good(f)
    s["drives"] = [x for x in s["drives"] if x["drive"] != 1] + [{"drive": 1, "why": why.replace("E", other(f, 1))}]
    bad = S.check(s, box, marked)
    assert (not bad) == ok, bad


def test_inside_its_own_past_needs_the_other_half(marked):
    box, f = S.gather(marked)
    e, w = other(f, 1), box.call("own_history", {"drive": 1, "signal": "writes"})["evidence_id"]
    for why, ok in ((f"Score {{{e}.score}}; writes stay inside its earlier range ({{{w}.now}}).", False),
                    (f"Writes stay inside its earlier range ({{{w}.now}}), but {{{e}.outside_normal_range_today}} against similar drives.", True)):
        s = good(f)
        s["drives"] = [x for x in s["drives"] if x["drive"] != 1] + [{"drive": 1, "why": why}]
        bad = S.check(s, box, marked)
        assert (not bad) == ok, bad


def test_shares_print_as_percent(c):
    from src.agent.tools import Toolbox, show
    x = copy.deepcopy(c)
    x.data["coverage"] = 1.003
    r = Toolbox(x).day_facts()
    assert show("share_of_usual_drives_logged", r["share_of_usual_drives_logged"]) == "100.0%"


def test_bare_yes_no_values_and_dumps_are_refused(marked):
    box, f = S.gather(marked)
    w = box.call("own_history", {"drive": 1, "signal": "writes"})["evidence_id"]
    e = other(f, 1)
    for why in (f"Score {{{e}.score}}; writes outside its own past {{{w}.outside}}.", f"Score {{{e}.score}}; red marks: {{{e}.red_marks_in_report}}."):
        s = good(f)
        s["drives"] = [x for x in s["drives"] if x["drive"] != 1] + [{"drive": 1, "why": why}]
        assert any("yes/no" in b or "not 'name: value'" in b for b in S.check(s, box, marked)), why


def test_inside_its_own_past_is_checked_in_the_filled_text(marked):
    box, f = S.gather(marked)
    w = box.call("own_history", {"drive": 1, "signal": "writes"})
    assert w["own_past"] == "it is inside its own earlier range"
    s = good(f)
    s["drives"] = [x for x in s["drives"] if x["drive"] != 1] + [
        {"drive": 1, "why": f"Writes per day: score {{{other(f, 1)}.score}}, and {{{w['evidence_id']}.own_past}}."}]
    assert any("only half of it" in b or "nothing else stands out" in b for b in S.check(s, box, marked))


# ---- second DeepSeek sample with the code rule (13 Nov): an order claim on today's date, and a why that restated the suggestion
def test_order_claims_need_dates_on_which_something_changed(marked):
    box, f = S.gather(marked)
    e = other(f, 1)
    h = box.call("own_history", {"drive": 1, "signal": "writes"})["evidence_id"]
    base = f"{{{e}.outside_normal_range_today}}; it was above the range"
    for tail, ok in ((f", before the writes mark on {{{h}.now_day}}.", False),     # today's date is not a change
                     (", before today's alarm.", True),
                     (f", and the last log was {{{h}.now_day}}.", True)):         # a date without an order claim is fine
        s = good(f)
        s["drives"] = [x for x in s["drives"] if x["drive"] != 1] + [{"drive": 1, "why": base + tail}]
        bad = S.check(s, box, marked)
        assert (not any("order claim" in b for b in bad)) == ok, bad


def test_the_why_does_not_restate_the_suggestion_and_the_report_shows_the_rule(c):
    box, f = S.gather(c)
    s = good(f)
    s["drives"][0]["why"] = "Check first because " + s["drives"][0]["why"]
    assert any("do not restate the suggestion" in b for b in S.check(s, box, c))
    _, out = S.apply(S.write(c, Model(good), by="single")["proposal"], c)
    assert [x["rule"] for x in out["drives"]] == ["New block-counter change, strong record and a mark most of today's alarms do not share",
                                                  "No recent block-counter change and nothing marked"]


def test_every_rule_branch_has_a_reason_text():
    import inspect
    src = inspect.getsource(S.suggest)
    for a, b in S.RULE_TEXT:
        assert a in src and all(k in S.REASONS for k in b)


def test_a_mark_most_jump_drives_share_does_not_raise_a_drive(c):
    """13 Nov: wear was high on 8 of 12 jump drives. Shared wear says what the group has in common, not whom to check first."""
    x = copy.deepcopy(c)
    wear = {"now": {"r_177": 50.0}, "peers": {"range": {"r_177": [0.0, 10.0]}}}
    crc = {"now": {"r_177": 50.0, "r_199": 9.0}, "peers": {"range": {"r_177": [0.0, 10.0], "r_199": [0.0, 1.0]}}}
    x.data["drives"] = [{**x.data["drives"][1], "disk_id": d, "pattern": "jump", "similar": {"correct": 9, "false": 1, "pending": 0},
                         **(crc if d == 13 else wear)} for d in (11, 12, 13)]
    x.scan["drives"] |= {str(d): [] for d in (11, 12, 13)}
    box, f = S.gather(x)
    assert S.common(box) == {"r_177"}
    assert S.suggest(box, 13) == ("check_first", ["record", "marks"]) and S.suggest(box, 11) == ("check_today", ["record", "shared"])
    s = good(f)                                   # the outside phrase of drive 13 names CRC, the mark it does not share: accepted
    assert not S.check(s, box, x), S.check(s, box, x)
    x.data["drives"] = x.data["drives"][:2]                                             # two jump drives: too few to call a mark common
    box, _ = S.gather(x)
    assert S.common(box) == set() and S.suggest(box, 11)[0] == "check_first"


def test_check_today_drives_get_one_line_from_code(c):
    """Drives the rule puts in "check today" share one line written by code; the writer may leave them out."""
    x = copy.deepcopy(c)
    x.data["drives"][1] |= {"pattern": "jump", "similar": {"correct": 9, "false": 1, "pending": 0}}
    box, f = S.gather(x)
    assert S.suggest(box, 1)[0] == "check_today"
    s = good(f)
    s["drives"] = [d for d in s["drives"] if d["drive"] != 1]
    assert not S.check(s, box, x)
    _, out = S.apply(S.write(x, Model(lambda f: {**good(f), "drives": [d for d in good(f)["drives"] if d["drive"] != 1]}))["proposal"], x)
    assert [(d["drive"], d["action"], d["why"]) for d in out["drives"]][1] == (1, "check_today", "")


# ---- third DeepSeek sample (13 Nov): "Also the report marks CRC, wear and writes in red" - no number, shared marks named too
def test_a_red_mark_gets_its_own_fact_and_also_is_refused(c):
    x = copy.deepcopy(c)
    dates = [f"2019-10-{i:02d}" for i in range(16, 32)] + [f"2019-11-{i:02d}" for i in range(1, 15)]
    x.data["drives"][1] |= {"pattern": "flat", "profile": {"dates": dates, "series": {"writes": {"v": [5.0] * 30, "lo": [0.0] * 30, "hi": [1.0] * 30}}}}
    box, f = S.gather(x)
    r = next(y for y in f if y["lookup"] == "red_mark" and y["drive"] == 1)
    assert (r["signal"], r["side"], r["logs_outside_normal"], r["logs_charted"]) == ("writes", "above", 30, 30)
    assert r["evidence_id"] in S.targets(box, 1)
    e = r["evidence_id"]
    for why, ok in ((f"{{{e}.name}} {{{e}.side}} the normal range on {{{e}.logs_outside_normal}} of its last {{{e}.logs_charted}} logs.", True),
                    (f"Also {{{e}.name}} {{{e}.side}} the normal range on {{{e}.logs_outside_normal}} of its last {{{e}.logs_charted}} logs.", False)):
        s = good(f)
        s["drives"] = [y for y in s["drives"] if y["drive"] != 1] + [{"drive": 1, "why": why}]
        bad = S.check(s, box, x)
        assert (not bad) == ok, bad
