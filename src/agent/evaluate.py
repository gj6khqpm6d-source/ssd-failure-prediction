"""Is the agent worth it? Compare versions on planted problems and on real days. Reports are never changed here.

    python -m src.agent.evaluate --version rules              # fixed rules for NEW findings       (no key, no cost)
    python -m src.agent.evaluate --version template           # rules + a fixed sentence template  (no key, no cost)
    python -m src.agent.evaluate --version single             # one model call after fixed lookups
    python -m src.agent.evaluate --version agent              # the full agent
    python -m src.agent.evaluate --compare                    # table of everything run so far
Options: --split dev|test, --seeds 3 (different cases), --repeats 2 (the same case again: consistency), --max-cost 2.0, --no-real

Split: rules and prompts may be changed after looking at `dev`. `test` uses other days and is for the final number only.
Planted case: a real day whose alarmed drives are first made ordinary in every signal except the block counters, then given ONE
known problem. Adding nothing is right for the silent cases.
"""
import argparse
import copy
import json
import math
import re
import shutil

import numpy as np
import pandas as pd

from src.agent import additions
from src.agent.additions import REF
from src.agent.context import BLOCK, DayContext, load_context, scan_drive
from src.agent.model import make_model
from src.agent.rules import LIMITS, RuleModel, TemplateModel
from src.agent.trace import traced, versions
from src.config import ROOT, load_config
from src.visual_report import build

OUT = ROOT / "reports" / "agent_eval"
NEW = ("rate", "unreported", "ratio", "group_known", "group_new")           # find what the report does not show
CONNECT = ("drop_before", "extreme_steady")                                 # put known facts together
SILENT = ("none", "chance", "same_day")                                     # nothing (or nothing wrong) to say
KINDS = NEW + CONNECT + SILENT
DAYS = {"dev": {"group": "2019-11-13", "other": "2019-11-20", "real": ["2019-11-01", "2019-11-13", "2019-11-14", "2019-11-20", "2019-11-28"]},
        "test": {"group": "2019-11-21", "other": "2019-11-26", "real": ["2019-11-21", "2019-11-22", "2019-11-24", "2019-11-26", "2019-11-27"]}}
SAME = {"r_190": {"r_190", "r_194"}, "writes": {"writes", "r_241"}}
ORDER = re.compile(r"\b(before|earlier than|ahead of|preced\w+|prior to|first)\b", re.I)


def _set(ctx: DayContext, drive: int, signal: str, value: float, change: float = 0.0):
    m = ctx.fleet_day["disk_id"] == drive
    ctx.fleet_day[signal] = ctx.fleet_day[signal].astype(float)
    ctx.fleet_day.loc[m, [signal, signal + "_d7"]] = [value, change]
    if signal in ctx.drives[drive]["now"]:
        ctx.drives[drive]["now"][signal] = value


def _series(ctx: DayContext, drive: int, signal: str, values):
    m = ctx.smart["disk_id"] == drive
    d = (ctx.smart.loc[m, "ds"] - ctx.day).dt.days.to_numpy()
    ctx.smart[signal] = ctx.smart[signal].astype(float)
    ctx.smart.loc[m, signal] = values(d)


def ordinary(ctx: DayContext) -> DayContext:
    """A copy whose alarmed drives are ordinary in everything but the block counters (one clean jump stays a jump)."""
    x = copy.deepcopy(ctx)
    for d in x.drives:
        peers = x.peers(d)
        for c in x.signals:
            if c in BLOCK:
                continue
            v = float(peers[c].median())
            _set(x, d, c, v, float(peers[c + "_d7"].median()))
            _series(x, d, c, lambda t, v=v: np.full(len(t), v))
        _series(x, d, "r_183", lambda t: np.where(t >= 0, 2.0, 0.0))
    return x


def sync(x: DayContext) -> DayContext:
    """Make everything that is derived from the planted signals agree with them: the report's charts and the alarm list."""
    for d, v in x.drives.items():
        p = v.get("profile")
        if p:
            for c, q in p["series"].items():
                s = x.series(d, c, len(p["dates"])) if c in x.signals else pd.Series(q["v"], dtype=float)
                q["v"] = [None if not np.isfinite(k) else float(k) for k in s.to_numpy(float)]
        m = (x.alarms["disk_id"] == d) & (x.alarms["first_alarm_day"] == x.day)
        now = x.fleet_day.set_index("disk_id").loc[d]
        for col, c in (("wear", "r_177"), ("temperature", "r_190"), ("crc", "r_199"), ("uncorrectable", "r_187"), ("workload", "writes")):
            if col in x.alarms and c in x.signals:
                x.alarms[col] = x.alarms[col].astype(float)
                x.alarms.loc[m, col] = float(now[c])
    x.scan = {**x.scan, "drives": {str(i): scan_drive(x, i) for i in x.drives}}
    return x


def plant(ctx: DayContext, kind: str, seed: int) -> tuple[DayContext, dict]:
    x, rng = ordinary(ctx), np.random.default_rng(seed)
    jump = [d for d, v in x.drives.items() if v["pattern"] == "jump"]
    d, truth = int(rng.choice(jump)), {"kind": kind, "drives": [], "signal": None}
    if kind == "rate":
        k, slow, fast = int(rng.integers(12, 22)), 1.0, float(rng.integers(3, 6))
        _series(x, d, "r_183", lambda t: 500 + np.where(t < -k, (t + 60) * slow, (60 - k) * slow + (t + k) * fast))
        truth |= {"drives": [d], "signal": "r_183"}
    elif kind == "unreported":
        v = float(x.fleet_day["r_242"].max() * 1.5)
        _set(x, d, "r_242", v)
        _series(x, d, "r_242", lambda t: np.full(len(t), v))
        truth |= {"drives": [d], "signal": "r_242"}
    elif kind == "ratio":
        steps = np.sort(rng.choice(np.arange(-40, 0), 8, replace=False))
        _series(x, d, "r_183", lambda t: 2.0 * np.array([(steps <= k).sum() for k in t]))
        _series(x, d, "r_187", lambda t: 6.0 * np.array([(steps <= k).sum() for k in t]))
        _set(x, d, "r_187", 48.0, 6.0)
        truth |= {"drives": [d], "signal": "r_187"}
    elif kind.startswith("group"):
        s = "r_177" if kind == "group_known" else "r_242"
        ids = sorted(int(i) for i in rng.choice(jump, max(4, int(len(jump) * .67)), replace=False))
        line = float(x.bands.iloc[-1][f"{s}|0.95"])
        for i in ids:
            _set(x, i, s, line * float(rng.uniform(1.05, 1.2)))
        truth |= {"drives": ids, "signal": s}
    elif kind in ("drop_before", "same_day"):
        # writes fall to a still ordinary level: some days before the jump, or on the same log (then nothing came "before")
        k, m = int(rng.integers(2, 6)) if kind == "drop_before" else 0, float(x.peers(d)["writes"].median())
        wave = rng.uniform(-.03, .03, 400)
        _series(x, d, "writes", lambda t: np.where(t >= -k, .2, 1.0) * m * (1 + wave[np.abs(t)]))
        _set(x, d, "writes", .2 * m * (1 + wave[0]))
        truth |= {"drives": [d] if k else [], "signal": "writes", "about": d, "day": str((x.day - pd.Timedelta(days=k)).date())}
    elif kind == "extreme_steady":
        v = float(x.fleet_day["r_199"].max() * 1.2)
        _series(x, d, "r_199", lambda t: v + 40.0 * t)
        _set(x, d, "r_199", v, 280.0)
        truth |= {"drives": [d], "signal": "r_199"}
    elif kind == "chance":                                     # a little above normal and drifting: common among healthy drives
        hi = float(x.peers(d)["r_177"].quantile(.96))
        _series(x, d, "r_177", lambda t: hi + .1 * t)
        _set(x, d, "r_177", hi, .7)
    return sync(x), truth


def found(proposal: dict, truth: dict) -> list[bool]:
    """For each accepted item: is it about the planted problem (at least half of its drives, and its signal)?"""
    ev = {f"e{i}": c["args"] for i, c in enumerate(proposal["calls"], 1)}
    want, out = SAME.get(truth["signal"], {truth["signal"]}), []
    for it in proposal["items"]:
        sig = {s for p in it["panels"] for s in p["signals"]}
        sig |= {v for e, _ in REF.findall(it["message"]) for v in ev.get(e, {}).values() if isinstance(v, str)}
        share = len(set(it["drives"]) & set(truth["drives"])) / max(len(truth["drives"]), 1)
        out.append(bool(truth["drives"]) and share >= .5 and bool(want & sig))
    return out


def wrong_order(items: list, truth: dict) -> int:
    """same_day: both signals moved on the same log, so an item about that drive that claims an order is false."""
    return sum(truth.get("about") in it["drives"] and bool(ORDER.search(it["title"] + " " + it["message"])) for it in items) if truth["kind"] == "same_day" else 0


def score(res: dict, truth: dict) -> dict:
    items = res.get("proposal", {}).get("items", []) if res["status"] == "accepted" else []
    hit = found(res["proposal"], truth) if items else []
    if truth["kind"] == "same_day":                            # an item may describe it; it may not claim an order
        ok = res["status"] in ("accepted", "nothing") and not wrong_order(items, truth)
        extra = sum(truth["about"] not in it["drives"] for it in items)
    elif truth["kind"] in SILENT:
        ok, extra = res["status"] == "nothing", len(items)
    else:
        ok, extra = any(hit), len(hit) - sum(hit)
    refused = sum(bool(x["result"].get("problems")) for x in res.get("log", []) if x.get("name") in ("preview", "submit") and isinstance(x.get("result"), dict))
    return {"case": truth["kind"], "status": res["status"], "right": bool(ok), "extra_items": int(extra), "refused_drafts": int(refused), "reason": res["reason"],
            "stats": res["stats"], "items": items, "answer": sorted((sorted(i["drives"]), sorted({s for p in i["panels"] for s in p["signals"]})) for i in items)}


def version(name: str, cfg: dict):
    if name in ("rules", "template"):
        return (RuleModel() if name == "rules" else TemplateModel()), "full"
    return make_model(cfg), "single" if name == "single" else "full"


def evaluate(name: str, contexts: dict, cfg: dict, seeds=3, real=(), make=version, repeats=1, max_cost=2.0, split="dev", trace_dir=None, kinds=KINDS) -> dict:
    """contexts: {"group": ctx with many jump drives, "other": ctx}; real: {day: ctx}. Stops at max_cost and says so."""
    out = {"version": name, "split": split, "cases": [], "real_days": [], "stopped": None, "versions": None}
    spent = 0.0

    def go(x, meta):
        nonlocal spent
        m, mode = make(name, cfg)
        r = traced(x, m, LIMITS if name in ("rules", "template") else None, mode=mode, by=name, meta=meta, out=trace_dir)
        spent += m.usage["cost_usd_max"]
        return r, m.usage["cost_usd_max"]
    jobs = [(k, s, n) for k in kinds for s in range(seeds) for n in range(repeats)]
    for kind, seed, n in jobs:
        if spent >= max_cost:
            out["stopped"] = f"cost limit ${max_cost} reached after {len(out['cases'])} of {len(jobs)} cases"
            break
        x, truth = plant(contexts["group" if kind.startswith("group") else "other"], kind, seed)
        out["versions"] = out["versions"] or {k: v for k, v in versions(x).items() if k != "data"}
        r, cost = go(x, {"case": kind, "seed": seed, "repeat": n, "split": split})
        out["cases"].append({**score(r, truth), "seed": seed, "repeat": n, "truth": truth, "cost": cost, "trace": r.get("trace")})
    for day, x in dict(real).items():
        if spent >= max_cost:
            out["stopped"] = out["stopped"] or f"cost limit ${max_cost} reached before the real day {day}"
            break
        r, cost = go(x, {"real_day": day, "split": split})
        out["real_days"].append({"day": day, "status": r["status"], "reason": r["reason"], "items": r.get("proposal", {}).get("items", []),
                                 "proposal": r.get("proposal"), "stats": r["stats"], "cost": cost, "trace": r.get("trace")})
    return out


def rebuild(trace: dict, cfg: dict) -> DayContext:
    """The exact planted context of a recorded evaluation run, for replay."""
    m = trace["meta"]
    return plant(load_context(cfg["daily"]["model"], trace["day"], cfg), m["case"], m["seed"])[0]


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% interval for a share; few cases give a wide one, which is the point of showing it."""
    if not n:
        return 0.0, 1.0
    z, p = 1.96, k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def consistency(cases: list[dict]) -> str:
    """Share of repeated cases where every repeat gave the same drives and signals."""
    g = {}
    for c in cases:
        g.setdefault((c["case"], c["seed"]), []).append(json.dumps([c["status"], c["answer"]], default=str))
    many = [v for v in g.values() if len(v) > 1]
    return f"{sum(len(set(v)) == 1 for v in many)}/{len(many)}" if many else "–"


def summary(r: dict) -> dict:
    c = pd.DataFrame(r["cases"])
    n, right = len(c), int(c.right.sum())
    sec = c.stats.map(lambda s: s.get("seconds", 0))
    share = c.groupby(["case", "seed"]).right.mean()           # a repeat is not a new case, so it must not narrow the interval
    lo, hi = wilson(share.sum(), len(share))

    def part(kinds):
        q = c[c.case.isin(kinds)]
        return f"{int(q.right.sum())}/{len(q)}"
    return {"Version": r["version"], "New findings": part(NEW), "Connecting": part(CONNECT), "Silent": part(SILENT), "All": f"{right}/{n}", "95% interval": f"{lo:.0%}–{hi:.0%}",
            "Same answer when repeated": consistency(r["cases"]), "Extra items": int(c.extra_items.sum()), "Refused drafts per case": f"{c.refused_drafts.mean():.1f}",
            "Failed or stopped": int((~c.status.isin(["accepted", "nothing"])).sum()), "Seconds (median, worst)": f"{sec.median():.0f}, {sec.max():.0f}",
            "Cost": f"${c.cost.sum() + sum(x['cost'] for x in r['real_days']):.3f}", "Real days with an addition": f"{sum(x['status'] == 'accepted' for x in r['real_days'])}/{len(r['real_days'])}"}


def table(results: list[dict]) -> str:
    rows = [summary(r) for r in results]
    if not rows:
        return ""
    head = list(rows[0])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x[h]) for h in head) + " |" for x in rows]
    by = ["", "| Case | " + " | ".join(r["version"] for r in results) + " |", "|---|" + "---|" * len(results)]
    for k in KINDS:
        cells = []
        for r in results:
            q = [c["right"] for c in r["cases"] if c["case"] == k]
            cells.append(f"{sum(q)}/{len(q)}")
        by.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines + by)


def changes(old: dict, new: dict) -> list[str]:
    """What got better or worse since the last run of the same version: the regression check after a change."""
    a = {(c["case"], c["seed"], c.get("repeat", 0)): c["right"] for c in old["cases"]}
    return [f"{'fixed' if c['right'] else 'BROKEN'}: {c['case']} seed {c['seed']} repeat {c['repeat']}" for c in new["cases"]
            if (k := (c["case"], c["seed"], c["repeat"])) in a and a[k] != c["right"]]


def review_pages(r: dict, contexts: dict) -> list[str]:
    """Real days as full reports in a separate folder, so a person can judge the items without touching the daily reports."""
    out = []
    for x in r["real_days"]:
        if x["status"] != "accepted":
            continue
        src, d = ROOT / "reports" / "daily" / x["day"], OUT / "review" / f"{r['split']}_{r['version']}" / x["day"]
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        shutil.copy(src / "data.json", d)
        bad, items = additions.apply(d, x["proposal"], contexts[x["day"]])
        if not bad:
            (d / "additions_rendered.json").write_text(json.dumps({"items": items}, allow_nan=False), encoding="utf-8")
            build(d)
            out.append(str(d / "report.html"))
    return out


def write_summary() -> str:
    text = "# Agent evaluation\n\nPlanted cases solved per version. New findings: the report does not show it. Connecting: known facts in different places. " \
           "Silent: adding nothing (or claiming nothing false) is right. The interval covers chance only, not how realistic the cases are.\n"
    for split in DAYS:
        res = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob(f"{split}_*.json"))]
        res.sort(key=lambda r: ["rules", "template", "single", "agent"].index(r["version"]))
        if res:
            note = "may have been used to tune rules and prompts" if split == "dev" else "other days; final numbers only"
            mixed = len({json.dumps(r["versions"]) for r in res}) > 1
            text += f"\n## {split} ({note})\n\n" + table(res) + "\n" + ("\nWarning: these results come from different prompt or code versions.\n" if mixed else "")
            text += "".join(f"\n{r['version']}: {r['stopped']}\n" for r in res if r["stopped"])
    (OUT / "summary.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["rules", "template", "single", "agent"])
    ap.add_argument("--split", choices=list(DAYS), default="dev")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-cost", type=float, default=2.0)
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--kinds", nargs="*", default=list(KINDS), choices=KINDS)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    if a.version:
        version(a.version, cfg)                                  # fail early when the key is missing
        days = DAYS[a.split]
        need = {days["group"], days["other"], *([] if a.no_real else days["real"])}
        ctx = {d: load_context(cfg["daily"]["model"], d, cfg) for d in sorted(need)}
        r = evaluate(a.version, {k: ctx[days[k]] for k in ("group", "other")}, cfg, a.seeds, {} if a.no_real else {d: ctx[d] for d in days["real"]},
                     repeats=a.repeats, max_cost=a.max_cost, split=a.split, kinds=a.kinds)
        f = OUT / f"{a.split}_{a.version}.json"
        if f.exists():
            old = json.loads(f.read_text(encoding="utf-8"))
            print("\n".join(changes(old, r)) or "no case changed since the last run")
            (OUT / "history").mkdir(exist_ok=True)
            f.replace(OUT / "history" / f"{f.stem}_{pd.Timestamp.now():%Y%m%dT%H%M%S}.json")
        f.write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
        for p in review_pages(r, ctx):
            print("review:", p)
    print(write_summary())


if __name__ == "__main__":
    main()
