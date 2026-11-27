"""The independent verifier and the daily fallback. No real model.   python -m pytest -q"""
import copy
import json

from src.agent import summary as S
from src.agent.tools import Toolbox
from src.agent.verify import numbers, same, verify
from tests.test_summary import Model, c, good  # noqa: F401  (c is a fixture)


def _data(ctx):
    """data.json as the daily pipeline writes it: here the test context's own data."""
    return copy.deepcopy(ctx.data)


def _run(ctx, s):
    box, _ = S.gather(ctx)
    p = {"by": "single", "calls": [{"tool": x["tool"], "args": x["args"]} for x in box.log if "id" in x], "summary": s}
    box = Toolbox(ctx, 10_000)
    for x in p["calls"]:
        box.call(x["tool"], x["args"])
    bad, out = S.apply(p, ctx)
    return box, out


def test_numbers_are_read_as_the_engineer_reads_them():
    assert numbers("CRC errors (199) at 1,032, 2.61 trillion and 0.3% on 2019-10-16 in MB1.") == [
        ("1,032", 1032.0), ("2.61 trillion", 2.61e12), ("0.3%", .003), ("2019-10-16", "2019-10-16")]
    assert same("2.61 trillion", 2.61e12, 2613401486085.0) and not same("4", 4.0, 3.0)


def test_every_number_is_recomputed_and_matches(c):  # noqa: F811
    box0, f = S.gather(c)
    s = good(f)
    box, out = _run(c, s)
    r = verify(s, box, out, _data(c))
    assert r["numbers"]["wrong"] == 0 and r["numbers"]["typed"] == 0 and r["numbers"]["verified"] > 0, r


def test_a_wrong_number_in_the_data_path_is_found(c):  # noqa: F811
    """If the agent's lookups said something different from data.json, the verifier must say so."""
    _, f = S.gather(c)
    s = good(f)
    box, out = _run(c, s)
    data = _data(c)
    data["drives"][0]["similar"]["correct"] = 3                 # the truth differs from what the report shows (9)
    r = verify(s, box, out, data)
    assert r["numbers"]["wrong"] >= 1 and any("similar_failed" in p for p in r["problems"])


def test_typed_numbers_and_text_mistakes_are_found(c):  # noqa: F811
    _, f = S.gather(c)
    s = good(f)
    box, out = _run(c, s)
    s2 = copy.deepcopy(s)
    s2["drives"][0]["why"] += " Its counter rose by 12."
    out2 = copy.deepcopy(out)
    out2["drives"][0]["why"] = "Also it will fail; see http://x."
    r = verify(s2, box, out2, _data(c))
    assert r["numbers"]["typed"] == 1
    assert {"typed by hand", "cause, a probability", "link", "starts with 'also'"} <= {k for k in
            ("typed by hand", "cause, a probability", "link", "starts with 'also'") if any(k in p for p in r["problems"])}


def test_the_checker_refuses_a_physical_cause_in_any_words(c):  # noqa: F811
    box, f = S.gather(c)
    s = good(f)
    s["drives"][0]["why"] += " This points to worn NAND cells."
    assert any("physical part or cause" in b for b in S.check(s, box, c))


def test_a_failing_model_falls_back_to_the_template(c, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(S, "build", lambda folder: None)
    monkeypatch.setattr(S, "traced", lambda ctx, model, by, out=None: S.write(ctx, model, by=by))
    res = S.run(tmp_path, {"daily": {"model": "MB1"}}, Model(ConnectionError("no network")), "single", ctx=c)
    assert res["status"] == "failed" and res["fallback"] == "published"
    assert json.loads((tmp_path / "summary_rendered.json").read_text(encoding="utf-8"))["by"] == "fallback"
