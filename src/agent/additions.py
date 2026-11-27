"""Check proposed additions and put the accepted ones into the existing report.

    python -m src.agent.additions reports/daily/2019-11-13      # uses additions.json in that folder

additions.json = {"by": "agent" | "hand-written example", "calls": [{"tool", "args"}, ...], "items": [item, ...]}
item = {"drives": [...], "title", "message", "reason", "panels": [0-3 panels], "resources": [0-2 ids]}
`calls` are the lookups, run again here in order, so e1, e2, ... are always what the tools really return.
Messages cite them as {e1.value_now}; code inserts the value. If anything is wrong NOTHING is added.
"""
import json
import re
import sys
from pathlib import Path

from src.agent.context import DayContext, load_context
from src.agent.tools import LimitReached, Toolbox, lookup, show
from src.agent.combined import COMBINED
from src.agent.views import check_panel, draw
from src.config import load_config
from src.trend import flagged
from src.visual_report import BANNED, build

REF = re.compile(r"\{(e\d+)\.([a-z0-9_.]+)\}")
MAX_ITEMS, MAX_PANELS, WORDS = 3, 3, {"title": 12, "message": 45, "reason": 25}


def check_items(items: list, box: Toolbox, ctx: DayContext) -> list[str]:
    bad, seen = [], set()
    if not isinstance(items, list) or len(items) > MAX_ITEMS:
        return [f"items must be a list of at most {MAX_ITEMS}"]
    ids = {r["id"] for r in box.resources}
    for n, it in enumerate(items, 1):
        if not isinstance(it, dict) or set(it) != {"drives", "title", "message", "reason", "panels", "resources"}:
            bad.append(f"item {n}: needs exactly drives, title, message, reason, panels, resources")
            continue
        if any(not isinstance(it[k], str) for k in WORDS) or any(not isinstance(it[k], list) for k in ("drives", "panels", "resources")):
            bad.append(f"item {n}: title, message and reason are texts; drives, panels and resources are lists")
            continue
        if any(not isinstance(r, str) for r in it["resources"]):
            bad.append(f"item {n}: resources must be ids")
            continue
        if not it["drives"] or any(not isinstance(d, int) or isinstance(d, bool) or d not in ctx.drives for d in it["drives"]):
            bad.append(f"item {n}: drives must be drives of this report")
            continue
        if len(it["drives"]) == 1:
            if it["drives"][0] in seen:
                bad.append(f"item {n}: more than one addition for drive {it['drives'][0]}")
            seen.add(it["drives"][0])
        refs = REF.findall(it["message"])
        if not refs:
            bad.append(f"item {n}: the message cites no evidence")
        for e, path in refs:
            if e not in box.evidence:
                bad.append(f"item {n}: {e} does not exist")
                continue
            r = box.evidence[e]["result"]
            if "drive" in r and r["drive"] not in it["drives"]:
                bad.append(f"item {n}: {e} is about drive {r['drive']}, which is not in this item")
            try:
                lookup(r, path)
            except KeyError:
                bad.append(f"item {n}: {e} has no single value {path!r}")
        for k, limit in WORDS.items():
            t = REF.sub("", it[k])
            if re.search(r"\d", re.sub(r"\bM[ABC][12]\b", "", t)):
                bad.append(f"item {n}: number typed by hand in {k}")
            if "{" in t or "}" in t or "http" in t.lower() or "www." in t.lower():
                bad.append(f"item {n}: broken reference or web address in {k}")
            if m := re.search(BANNED, t, re.I):
                bad.append(f"item {n}: {m.group(0)!r} in {k} is a decision, a cause or a probability claim")
            if not t.strip() or len(it[k].split()) > limit:
                bad.append(f"item {n}: {k} needs 1 to {limit} words")
        if not isinstance(it["panels"], list) or len(it["panels"]) > MAX_PANELS:
            bad.append(f"item {n}: at most {MAX_PANELS} panels")
        else:
            for p in it["panels"]:
                bad += [f"item {n}: {b}" for b in (check_panel(p, ctx) if isinstance(p, dict) else ["a panel must be an object"])]
                if isinstance(p, dict) and not set(p.get("drives", [])) <= set(it["drives"]):
                    bad.append(f"item {n}: a panel shows drives that the item is not about")
        if len(it["resources"]) > 2 or not set(it["resources"]) <= ids:
            bad.append(f"item {n}: resources must be at most two known ids")
    return bad


def check_new(items: list, box: Toolbox, ctx: DayContext) -> list[str]:
    """An item needs new evidence, or must connect facts the report shows in different places. Call after check_items."""
    bad, shown = [], set(ctx.data["signals"])
    for n, it in enumerate(items, 1):
        refs = REF.findall(it["message"])
        for e, f in refs:                                      # a number next to another day's date reads as that day's value
            if f == "outside_since" and (e, "now") in refs and not {(e, "now_day"), (e, "value_on_outside_since")} & set(refs):
                bad.append(f"item {n}: {e}.now is the value on {e}.now_day, not on {e}.outside_since; cite value_on_outside_since with that date")
        cited = [box.evidence[e] for e, _ in REF.findall(it["message"])]
        new = [e for e in cited if e["new"]]
        if not new:
            bad += [f"item {n}: {b}" for b in connects(it, cited, box)]
            continue
        sig = {v for e in new for k, v in e["args"].items() if k in ("signal", "other")}
        if it["panels"] and not any(sig & set(p["signals"]) for p in it["panels"]):
            bad.append(f"item {n}: no panel shows the new evidence ({', '.join(sorted(sig))})")
        for p in it["panels"]:
            s = p["signals"][0]
            if s in shown and (p["chart"] == "histogram" or p["chart"] == "line" and len(p["drives"]) == 1):
                bad.append(f"item {n}: the report already has a {p['chart']} of {s}")
            if p["chart"] in ("events", "heatmap") and not any(
                    (ctx.series(d, s, p["days"]).dropna().diff().iloc[:-1].fillna(0) != 0).any() for d in p["drives"]):
                bad.append(f"item {n}: {p['chart']}: nothing changed before the last log, so one sentence says it; drop the panel")
    return bad


def connects(it: dict, cited: list, box: Toolbox) -> list[str]:
    """Rules for an item that joins known facts: something stands out, at least two facts, one combined picture, one question."""
    if not any(e["stands_out"] for e in cited):
        return ["the report already shows this. Cite a result with new_to_report or stands_out true; if you have none, leave the item out"]
    bad, facts = [], set()
    if len(it["drives"]) > 1 and not any(p["chart"] == "profile" and set(p["drives"]) == set(it["drives"]) for p in it["panels"]):
        bad.append("a connecting item is about ONE drive that stands out; several drives only in a profile panel that shows them all")
    for e in cited:
        facts |= {box.place(v) for k, v in e["args"].items() if k in ("signal", "other")} | ({"case"} if e["tool"] == "similar_case" else set())
    if len(facts) < 2:
        bad.append("connect at least two different facts, for example two signals, or a signal and a similar case")
    drawn = set()
    for p in it["panels"]:
        if p["chart"] in COMBINED:
            drawn |= {box.place(s) for s in p["signals"]} | ({"case"} if p["chart"] == "case" else set())
    if not drawn:
        bad.append("a connecting item needs a together, case or profile panel")
    elif facts - drawn:
        bad.append(f"the combined panel does not show {', '.join(sorted(facts - drawn))}, which the message cites")
    for p in it["panels"]:
        if p["chart"] == "together":                          # the abnormal signals belong in the picture
            has = {box.place(s) for s in p["signals"]}
            miss = [s for s in flagged(box.ctx.drives[p["drives"][0]]) if box.place(s) not in has]
            if miss and len(p["signals"]) < 4:
                bad.append(f"together: the report marks {', '.join(miss)} as abnormal for this drive; show them too (at most four signals)")
        if p["chart"] in ("together", "case") and len({box.place(s) for s in p["signals"]}) < len(p["signals"]):
            bad.append(f"{p['chart']}: two of its signals are the same fact (block counters, or one measurement twice); keep one")
        if p["chart"] == "case" and not any(e["tool"] == "similar_case" and e["result"]["case_id"] == p["highlight"] for e in cited):
            bad.append("a case panel needs the message to cite the similar_case result it shows")
    if not it["reason"].rstrip().endswith("?"):
        bad.append("reason must be the engineer's question this item answers, ending with a question mark")
    return bad


def fill(text: str, box: Toolbox) -> str:
    return REF.sub(lambda m: show(m.group(2), lookup(box.evidence[m.group(1)]["result"], m.group(2))), text)


def render(items: list, box: Toolbox, ctx: DayContext, by: str) -> tuple[list[str], list[dict]]:
    """Draw checked items. Returns (problems in the pictures, items ready for the report)."""
    bad, out, lib = [], [], {r["id"]: r for r in box.resources}
    for it in items:
        pic, wrong, table = draw(it["panels"], ctx)
        bad += wrong
        out.append({"drives": it["drives"], "title": fill(it["title"], box), "message": fill(it["message"], box),
                    "reason": it["reason"], "by": by, "tiles": pic["tiles"], "svg": pic["svg"], "table": table,
                    "links": [{k: lib[r][k] for k in ("title", "url", "says", "read")} for r in it["resources"]]})
    return bad, out


def apply(folder: Path, proposal: dict, ctx: DayContext) -> tuple[list[str], list[dict]]:
    """Run the lookups again, check, draw. Returns (problems, rendered items). Any problem -> no items."""
    box = Toolbox(ctx)
    try:
        for c in proposal["calls"]:
            r = box.call(c["tool"], c["args"])
            if "error" in r:
                return [f"lookup {c['tool']} failed: {r['error']}"], []
    except LimitReached as e:
        return [str(e)], []
    bad = check_items(proposal["items"], box, ctx)
    if not bad and proposal["by"] in ("agent", "rules", "template", "single"):     # hand-written examples are the author's own choice
        bad = check_new(proposal["items"], box, ctx)
    if bad:
        return bad, []
    bad, out = render(proposal["items"], box, ctx, proposal["by"])
    return bad, [] if bad else out


def publish(folder: Path, proposal: dict, ctx: DayContext) -> list[str]:
    """Check a proposal and rebuild the report. The report is rebuilt without additions when anything is wrong."""
    bad, items = apply(folder, proposal, ctx)
    f = folder / "additions_rendered.json"
    f.unlink(missing_ok=True)
    if items:
        f.write_text(json.dumps({"items": items}, allow_nan=False), encoding="utf-8")
    (folder / "agent_status.json").write_text(json.dumps({"status": "rejected" if bad else "accepted", "items": len(items),
                                                          "problems": bad}, indent=1), encoding="utf-8")
    build(folder)
    return bad


def run(folder: Path, cfg: dict) -> list[str]:
    proposal = json.loads((folder / "additions.json").read_text(encoding="utf-8"))
    return publish(folder, proposal, load_context(cfg["daily"]["model"], folder.name, cfg))


def main() -> None:
    bad = run(Path(sys.argv[1]), load_config())
    print("REJECTED, report unchanged\n" + "\n".join("- " + b for b in bad) if bad else "ACCEPTED")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
