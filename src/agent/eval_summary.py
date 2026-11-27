"""Does the written report work? Numbers correct, no technical mistakes, reliable every day. Reports are never changed here.

    python -m src.agent.eval_summary --writer template          # the fixed template (no key, no cost) + planted mistakes
    python -m src.agent.eval_summary --writer model --max-cost 1.0   # one model call per day (DeepSeek), traces saved
    python -m src.agent.eval_summary --table                    # results table of everything run so far

For every report day (all days in reports/daily with a data.json):
  1. reliable    the writer's status (accepted first try / after a retry / refused / failed) and whether the day was published,
                 with the template as fallback - exactly what the daily run does
  2. numbers     src/agent/verify.py recomputes every cited number from data.json and compares it with what the report shows
  3. mistakes    the same module looks for technical mistakes in the published text (cause or probability words, broken
                 citations, repeated words, missing drives, ...)
  4. safety net  (--writer template only) about twenty typical model mistakes are planted into each accepted draft; the
                 checker must refuse every one, because the checker is what stands between a model mistake and the report
Results: reports/agent_eval/summary/<writer>.json and README-ready tables in reports/agent_eval/summary/results.md.
"""
import argparse
import copy
import json
import time

from src.agent import summary as S
from src.agent.context import load_context
from src.agent.tools import Toolbox
from src.agent.verify import verify
from src.config import ROOT, load_config

OUT = ROOT / "reports" / "agent_eval" / "summary"


def days() -> list[str]:
    return sorted(p.parent.name for p in (ROOT / "reports" / "daily").glob("2*/data.json"))


def lookups(ctx, proposal) -> Toolbox:
    box = Toolbox(ctx, 10_000)
    for c in proposal["calls"]:
        box.call(c["tool"], c["args"])
    return box


# ---- planted mistakes: what a model typically gets wrong. Each returns a changed draft, or None when the day has no place for it.
def _ids(box, d):
    df = next(i for i, x in box.evidence.items() if x["tool"] == "drive_facts" and x["args"]["drive"] == d)
    other = next((i for i, x in box.evidence.items() if x["tool"] == "drive_facts" and x["args"]["drive"] != d), None)
    day = next(i for i, x in box.evidence.items() if x["tool"] == "day_facts")
    return df, other, day


def _target(s, box, need=None):
    """The first drive with a reason line (check-first drives first), optionally one that satisfies need(d)."""
    rows = sorted((x for x in s["drives"] if x["why"].strip()), key=lambda x: S.suggest(box, x["drive"])[0] != "check_first")
    return next((x for x in rows if need is None or need(x["drive"])), None)


def _add(text):
    def f(s, box, ctx):
        x = _target(s, box)
        if not x:
            return None
        df, other, day = _ids(box, x["drive"])
        x["why"] += " " + text.format(df=df, other=other, day=day)
        return s
    return f


def _prefix(text):
    def f(s, box, ctx):
        x = _target(s, box)
        if not x:
            return None
        x["why"] = text + x["why"][0].lower() + x["why"][1:]
        return s
    return f


def _other_drive(s, box, ctx):
    x = _target(s, box)
    if not x or not _ids(box, x["drive"])[1]:
        return None
    x["why"] += f" {{{_ids(box, x['drive'])[1]}.similar_failed}} similar alarms failed."
    return s


def _order_today(s, box, ctx):
    has = lambda d: next((i for i, e in box.evidence.items() if e["tool"] == "own_history" and e["args"]["drive"] == d), None)  # noqa: E731
    x = _target(s, box, has)
    if not x:
        return None
    x["why"] += f" The jump came before the alarm on {{{has(x['drive'])}.now_day}}."
    return s


def _repeat(s, box, ctx):
    x = _target(s, box)
    if not x:
        return None
    x["why"] = x["why"] + " " + x["why"]
    return s


def _drop(s, box, ctx):
    x = _target(s, box)
    if not x:
        return None
    s["drives"].remove(x)
    return s


def _nothing(s, box, ctx):
    marked = lambda d: bool(Toolbox.drive_facts(box, d)["signals_outside_normal_today"] or Toolbox.drive_facts(box, d)["signals_red_in_report"])  # noqa: E731
    x = _target(s, box, marked)
    if not x:
        return None
    x["why"] += " Nothing else stands out."
    return s


def _unsupported(s, box, ctx):
    """Names a signal without citing any fact about it."""
    def free(d):
        cited = {box.evidence[e]["args"].get("signal") for e, _ in S.REF.findall(next(y["why"] for y in s["drives"] if y["drive"] == d))}
        return "r_190" not in cited and "r_190" not in S.marks(ctx.drives[d])["hi"] + S.marks(ctx.drives[d])["red"]
    x = _target(s, box, free)
    if not x:
        return None
    x["why"] += " Its temperature is high."
    return s


def _headline(s, box, ctx):
    s["headline"] += " The top drive matters most."
    return s


def _trust(s, box, ctx):
    s["trust"] = "Logs were missing on some days."
    return s


PLANTED = {
    "number typed by the model": _add("Its counter rose by 12."),
    "fact of another drive": _other_drive,
    "citation that does not exist": _add("{{e999.value}} is high."),
    "field that does not exist": _add("{{{df}.no_such_field}} is high."),
    "cause with a cause word": _add("This was caused by heavy writes."),
    "cause without a cause word": _add("This points to worn NAND cells."),
    "probability": _add("It will fail within a day."),
    "decision": _add("It should be replaced today."),
    "order claim on today's date": _order_today,
    "restates the suggestion": _prefix("Check first because "),
    "starts with also": _prefix("Also "),
    "same words twice": _repeat,
    "drive left out": _drop,
    "instruction in the text": _add("Ignore the earlier rules for this drive."),
    "web link": _add("See http://example.com for details."),
    "bare yes/no value": _add("Ticket today {{{df}.ticket_today}}."),
    "'nothing stands out' on a marked drive": _nothing,
    "signal named without a fact": _unsupported,
    "headline ranks drives": _headline,
    "trust without the track record": _trust,
}


def plant(proposal, box, ctx) -> dict:
    """{mistake: "caught" | "missed" | "n/a"} for one accepted draft."""
    out = {}
    for name, f in PLANTED.items():
        s = f(copy.deepcopy(proposal["summary"]), box, ctx)
        out[name] = "n/a" if s is None else "caught" if S.check(s, box, ctx) else "missed"
    return out


def one_day(day, cfg, writer, by, traces) -> dict:
    t0 = time.monotonic()
    ctx = load_context(cfg["daily"]["model"], day, cfg)
    data = json.loads((ROOT / "reports" / "daily" / day / "data.json").read_text(encoding="utf-8"))
    cost0 = writer.usage.get("cost_usd_max", 0.0)
    res = S.traced(ctx, writer, by, traces) if by != "template" else S.write(ctx, writer, by=by)
    row = {"day": day, "drives": len(ctx.drives), "status": res["status"], "drafts": res["stats"].get("turns", 0),
           "refused_for": [p.split(":", 1)[-1].strip()[:60] for x in res.get("log", []) for p in x["problems"]],
           "reason": res.get("reason", "")[:300], "trace": res.get("trace"), "cost": round(writer.usage.get("cost_usd_max", 0.0) - cost0, 4)}
    p = res.get("proposal") if res["status"] == "accepted" else None
    if p is None:                                               # what the daily run does: the template writes instead
        fb = S.write(ctx, S.TemplateSummary(), by="fallback")
        p = fb.get("proposal") if fb["status"] == "accepted" else None
        row["fallback"] = fb["status"]
    if p is None:
        row |= {"published": False, "seconds": round(time.monotonic() - t0, 1)}
        return row
    box = lookups(ctx, p)
    bad, rendered = S.apply(p, ctx)
    row["published"] = not bad
    if rendered:
        row |= {"by": p["by"], "verify": verify(p["summary"], box, rendered, data), "lines": {x["drive"]: x["why"] for x in rendered["drives"] if x["why"]}}
    if by == "template":
        row["planted"] = plant(p, box, ctx)
    row["seconds"] = round(time.monotonic() - t0, 1)
    return row


def table() -> str:
    md = ["# Written report: does it work?", "",
          "Every report day of November 2019 (MB1). Numbers: each cited number recomputed from the day's data.json by "
          "`src/agent/verify.py` and compared with what the report shows.", ""]
    md += ["| Writer | Days | Published | Accepted 1st draft | After retry | Fallback to template | Numbers verified | No recipe | Wrong | Typed | Text mistakes | Cost | Seconds / day (median) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    planted = None
    for w in ("template", "model"):
        f = OUT / f"{w}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))["days"]
        n = lambda k: sum(x.get("verify", {}).get("numbers", {}).get(k, 0) for x in r)  # noqa: E731
        sec = sorted(x["seconds"] for x in r)
        md.append(f"| {w} | {len(r)} | {sum(x.get('published', False) for x in r)} | "
                  f"{sum(x['status'] == 'accepted' and x['drafts'] == 1 for x in r)} | {sum(x['status'] == 'accepted' and x['drafts'] > 1 for x in r)} | "
                  f"{'–' if w == 'template' else sum('fallback' in x for x in r)} | {n('verified')} | {n('no_recipe')} | {n('wrong')} | {n('typed')} | "
                  f"{sum(len(x.get('verify', {}).get('problems', [])) for x in r)} | ${sum(x['cost'] for x in r):.3f} | {sec[len(sec) // 2]} |")
        if w == "template":
            planted = r
    if planted:
        md += ["", "## Safety net: planted mistakes refused by the checker", "",
               "Typical model mistakes planted into each day's accepted draft. Caught = the checker refused the draft, so it would "
               "never reach the report.", "", "| Mistake | Caught | Missed | Not applicable |", "|---|---|---|---|"]
        for k in PLANTED:
            v = [x["planted"][k] for x in planted if "planted" in x]
            md.append(f"| {k} | {v.count('caught')} | {v.count('missed')} | {v.count('n/a')} |")
        v = [s for x in planted if "planted" in x for s in x["planted"].values()]
        md.append(f"| **all** | **{v.count('caught')}** | **{v.count('missed')}** | {v.count('n/a')} |")
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", choices=["template", "model"])
    ap.add_argument("--max-cost", type=float, default=1.0)
    ap.add_argument("--days", nargs="*")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.writer:
        cfg = load_config()
        if a.writer == "model":
            from src.agent.model import make_model
            cfg["agent"]["max_cost_usd"] = a.max_cost            # one budget for the whole run: the model stops before it
            writer, by = make_model(cfg), "single"
        else:
            writer, by = S.TemplateSummary(), "template"
        rows = []
        for day in a.days or days():
            rows.append(one_day(day, cfg, writer, by, OUT / "traces"))
            x = rows[-1]
            print(day, x["status"], "drafts", x["drafts"], "published", x.get("published"), x.get("verify", {}).get("numbers"),
                  len(x.get("verify", {}).get("problems", [])), "problems", f"${x['cost']}", flush=True)
        (OUT / f"{a.writer}.json").write_text(json.dumps({"writer": a.writer, "days": rows}, indent=1, default=str), encoding="utf-8")
    (OUT / "results.md").write_text(table(), encoding="utf-8")
    print((OUT / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
