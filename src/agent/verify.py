"""Independent check of a finished written report: is every number true, and is the text free of technical mistakes?

Independent means it does not trust the agent's lookups or its checker. Every number in the text comes from a citation such as
{e7.typical_high}. For each one this module recomputes the SAME fact itself from the day's data.json (written by the daily
pipeline before the agent runs, by different code from a different table) and compares it with what the engineer reads.

    verify(summary, box, rendered, data) -> {"numbers": {"verified", "no_recipe", "wrong", "typed"}, "problems": [...]}

verified   the number shown equals the independent recomputation
no_recipe  no independent recomputation exists for that fact (for example the day a growth rate broke); listed by fact
wrong      the number shown differs from the recomputation            -> a failure
typed      a digit written by the model itself, outside any citation  -> a failure
"""
import re

import pandas as pd

from src.agent.additions import REF
from src.agent.tools import lookup, show
from src.trend import own_past

UNITS = {"trillion": 1e12, "billion": 1e9, "million": 1e6}
NUM = re.compile(r"(?<![\w.])(\d{4}-\d{2}-\d{2}|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(\s*%|\s+(?:trillion|billion|million))?")
LABEL_ID = re.compile(r"\((\d{1,3})\)")                     # "CRC errors (199)": the SMART attribute number, a name
MODEL = re.compile(r"\bM[ABC][12]\b")
BANNED = re.compile(r"\b(nand|cells?|firmware|controller|cable|connector|oxide|worn|wear-?out|degrad\w*|defect\w*|faulty|points? to|"
                    r"caused by|because of|due to|root cause|will fail|likely to fail|probabl\w*|should|must|replace\w*|"
                    r"safe|guarantee\w*|certainly|definitely|ignore)\b", re.I)
ORDER = re.compile(r"\b(before|after|preced\w+|follow\w+|earlier than|later than|prior to)\b", re.I)
BLOCKS = ("r_5", "r_183", "r_180")


def numbers(text: str) -> list[tuple[str, object]]:
    """Every number in a text as the engineer reads it: (as written, value). Dates stay strings; percentages become shares."""
    out = []
    for m in NUM.finditer(MODEL.sub("", LABEL_ID.sub("", text))):
        raw, unit = m.group(1), (m.group(2) or "").strip()
        if "-" in raw:
            out.append((raw, raw))
            continue
        v = float(raw.replace(",", ""))
        out.append((raw + ("%" if unit == "%" else f" {unit}" if unit else ""), v / 100 if unit == "%" else v * UNITS.get(unit, 1)))
    return out


def same(written: str, v, truth) -> bool:
    """Equal as displayed: dates exactly; numbers within the rounding of what is written."""
    if isinstance(v, str) or isinstance(truth, str):
        return str(v) == str(truth)
    if truth is None or pd.isna(truth):
        return False
    digits = written.split()[0].replace(",", "").rstrip("%")
    step = 10 ** -len(digits.split(".")[1]) if "." in digits else 1
    step *= UNITS.get(written.split()[-1], 1) if " " in written else 1
    if written.endswith("%"):
        step /= 100
    return abs(v - truth) <= max(step / 2 + 1e-9, abs(truth) * 0.005)


def _drive(data: dict, d: int) -> dict:
    return next(x for x in data["drives"] if x["disk_id"] == d)


def _own(data: dict, d: int, signal: str) -> dict | None:
    """The drive's own-past comparison, recomputed from the report's chart series (not from the agent's SMART table)."""
    p = _drive(data, d).get("profile") or {}
    q = p.get("series", {}).get(signal)
    if not q:
        return None
    s = pd.Series(q["v"], index=pd.to_datetime(p["dates"]), dtype=float)
    return own_past(s, s.index[-1], signal in BLOCKS)


def recipe(tool: str, args: dict, field: str, data: dict):
    """The same fact, recomputed from data.json. None: no independent recipe."""
    if tool == "day_facts":
        rec = {"": data.get("record"), "jump_": data.get("jump_record"), "other_": data.get("other_record")}
        for p, r in rec.items():
            if r and field in (f"{p}judged", f"{p}failed", f"{p}too_recent"):
                return {"judged": r["correct"] + r["false"], "failed": r["correct"], "too_recent": r["pending"]}[field[len(p):]]
        return {"alarms": len(data["drives"]), "jump_drives": sum(x["pattern"] == "jump" for x in data["drives"]),
                "ongoing_alarms": len(data.get("ongoing", [])), "ongoing_with_ticket_today": sum(bool(o.get("ticket")) for o in data.get("ongoing", [])),
                "days_without_logs_last_7": len(data.get("gaps", [])), "training_data_age_days": (data.get("train") or {}).get("age_days"),
                "share_validation_precision": (data.get("train") or {}).get("valid_precision"),
                "share_validation_recall": (data.get("train") or {}).get("valid_recall"),
                "share_of_usual_drives_logged": min(float(data["coverage"]), 1.0) if data.get("coverage") is not None else None}.get(field)
    d = args.get("drive")
    if d is None:
        return None
    x, s = _drive(data, d), args.get("signal")
    if tool == "drive_facts":
        sim = x.get("similar") or {}
        return {"similar_judged": sim.get("correct", 0) + sim.get("false", 0) if sim else None, "similar_failed": sim.get("correct"),
                "similar_too_recent": sim.get("pending"), "score": x.get("score"), "age_years": x.get("age_years"),
                "alarms_today": len(data["drives"]), "earlier_alarms_of_this_drive": len(x.get("previous_alarms") or []),
                "rank_today": 1 + sum((y.get("score") or 0) > (x.get("score") or 0) for y in data["drives"])}.get(field)
    if tool == "how_rare":
        rng = (x.get("peers") or {}).get("range", {}).get(s)
        return {"value": (x.get("now") or {}).get(s), "typical_low": rng[0] if rng else None, "typical_high": rng[1] if rng else None}.get(field)
    if tool == "red_mark" and field == "compared_with":       # fixed wording: "the middle 90% of all MB1 drives"
        return 0.9
    if tool == "red_mark":
        q = ((x.get("profile") or {}).get("series") or {}).get(s)
        if not q:
            return None
        pairs = [(a, lo, hi) for a, lo, hi in zip(q["v"], q["lo"], q["hi"]) if a is not None and hi is not None]
        return {"logs_charted": len(pairs), "logs_outside_normal": sum(a > hi or a < lo for a, lo, hi in pairs)}.get(field)
    if tool == "own_history":
        h = _own(data, d, s)
        if not h:
            return None
        if field == "own_past":                                # a phrase; its only number is the date it names
            return h["outside_since"]
        return h.get(field)
    return None                                                # rate_change, describe_change, ...: no recipe here


def verify(summary: dict, box, rendered: dict, data: dict) -> dict:
    """summary: the accepted draft (with citations); box: its lookups re-run; rendered: what the report shows."""
    count, problems, missing = {"verified": 0, "no_recipe": 0, "wrong": 0, "typed": 0}, [], {}
    texts = [("headline", None, summary["headline"]), ("trust", None, summary["trust"])]
    texts += [(f"drive {x['drive']}", x["drive"], x["why"]) for x in summary["drives"]]
    for key, d, text in texts:
        for written, _ in numbers(REF.sub("", text)):           # digits outside citations: typed by the model
            count["typed"] += 1
            problems.append(f"{key}: {written!r} typed by hand")
        for e, path in REF.findall(text):
            x = box.evidence[e]
            shown = show(path, lookup(x["result"], path))
            truth = recipe(x["tool"], x["args"], path.split(".")[-1], data)
            vals = numbers(shown)
            if truth is None or not vals:
                if vals:
                    count["no_recipe"] += len(vals)
                    missing[f"{x['tool']}.{path}"] = missing.get(f"{x['tool']}.{path}", 0) + len(vals)
                continue
            for written, v in vals:
                if same(written, v, truth):
                    count["verified"] += 1
                else:
                    count["wrong"] += 1
                    problems.append(f"{key}: {x['tool']}.{path} shows {written!r}, data.json says {truth!r}")
    # technical mistakes in the text the engineer reads
    t = [("headline", None, rendered.get("headline", "")), ("trust", None, rendered.get("trust", ""))]
    t += [(f"drive {x['drive']}", x["drive"], x["why"]) for x in rendered["drives"]]
    for key, d, text in t:
        if m := BANNED.search(text):
            problems.append(f"{key}: {m.group(0)!r} (a cause, a probability or a decision)")
        if "{" in text or "}" in text or "http" in text.lower():
            problems.append(f"{key}: a broken citation or a link")
        w = re.findall(r"[a-z0-9.%]+", text.lower())
        g = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
        if len(g) != len(set(g)):
            problems.append(f"{key}: the same words twice")
        if re.match(r"\s*(also|and|plus)\b", text, re.I):
            problems.append(f"{key}: starts with 'also'")
    shown = {x["drive"] for x in rendered["drives"]}
    problems += [f"drive {x['disk_id']}: missing from the report" for x in data["drives"] if x["disk_id"] not in shown]
    for x in rendered["drives"]:
        if x["action"] not in ("check_first", "check_today", "watch", "no_action"):
            problems.append(f"drive {x['drive']}: unknown suggestion {x['action']!r}")
        elif x["action"] != "check_today" and not x["why"].strip():
            problems.append(f"drive {x['drive']}: no reason line")
    return {"numbers": count, "no_recipe": missing, "problems": problems}
