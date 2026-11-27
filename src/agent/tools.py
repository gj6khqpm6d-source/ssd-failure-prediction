"""Read-only lookups for the agent. Each successful result gets an id (e1, e2, ...) that messages must cite."""
import numpy as np
import pandas as pd
import yaml

from src.agent import combined
from src.agent.context import BLOCK, DAYS, DayContext, label
from src.config import ROOT
from src.trend import describe, flagged, own_past

PATTERNS = {"jump": "New bad-block jump", "recent": "Block counters changed in the last week", "slow": "Block counters changed earlier this month",
            "flat": "No block-counter change for a month", "unknown": "Too little history"}


def marks(x: dict) -> dict:
    """Signals beyond the block counters that the report marks for one drive: above / below the normal range for its age
    today, and red in its signal profile."""
    rng, now = (x.get("peers") or {}).get("range", {}), x.get("now", {})
    return {"hi": [c for c, r in rng.items() if c not in BLOCK and now.get(c) is not None and r and now[c] > r[1]],
            "lo": [c for c, r in rng.items() if c not in BLOCK and now.get(c) is not None and r and now[c] < r[0]],
            "red": [c for c in flagged(x) if c not in BLOCK]}


def _and(v: list) -> str:
    return v[0] if len(v) == 1 else ", ".join(v[:-1]) + " and " + v[-1]


class LimitReached(Exception):
    """Too many lookups: the run must stop and the report stays as it is."""


class Toolbox:
    def __init__(self, ctx: DayContext, max_calls: int = 40):
        self.ctx, self.max_calls, self.calls, self.evidence, self.log = ctx, max_calls, 0, {}, []
        self.twins = self._twins()
        self.known = set(ctx.data["signals"]) | {s for p in self.twins for s in p if p & set(ctx.data["signals"])}
        self.comparisons = 0                                   # shown with every group comparison
        self.resources = [r for r in yaml.safe_load((ROOT / "configs" / "resources.yaml").read_text(encoding="utf-8"))["resources"]
                          if not r["same_data"]]

    def _twins(self) -> list[frozenset]:
        """Signals that hold the same value on at least 99% of the fleet: one measurement under two names (here 190 and 194,
        5 and 183). A signal whose twin is charted is already in the report, and that twins move together is not a finding."""
        out, s = [], self.ctx.signals
        for i, a in enumerate(s):
            for b in s[i + 1:]:
                x = self.ctx.fleet_day[[a, b]].dropna()
                x = x[(x != 0).any(axis=1)]
                if len(x) >= 20 and (x[a] == x[b]).mean() >= .99:
                    out.append(frozenset((a, b)))
        return out

    # ---- called by the agent
    def call(self, tool: str, args: dict) -> dict:
        self.calls += 1
        if self.calls > self.max_calls:
            raise LimitReached(f"more than {self.max_calls} lookups")
        try:
            if tool not in SCHEMAS:
                raise ValueError(f"unknown tool {tool}")
            unknown, need = set(args) - set(SCHEMAS[tool]), set(SCHEMAS[tool]) - set(args)
            if unknown or need:
                raise ValueError(f"arguments must be exactly {sorted(SCHEMAS[tool])}")
            for k, kind in SCHEMAS[tool].items():
                self._check(k, kind, args[k])
            result = getattr(self, tool)(**args)
        except ValueError as e:
            self.log.append({"tool": tool, "args": args, "error": str(e)})
            return {"error": str(e)}
        i = f"e{len(self.evidence) + 1}"
        new = self.is_new(tool, args, result)
        out = self.stands_out(tool, args, result)
        self.evidence[i] = {"tool": tool, "args": args, "result": result, "new": new, "stands_out": out}
        self.log.append({"tool": tool, "args": args, "id": i})
        return {"evidence_id": i, "new_to_report": new, "stands_out": out, **result}

    def place(self, signal: str) -> str:
        """Signals that say the same thing count as one fact: the block counters, and twins."""
        signal = "r_241" if signal == "writes" else signal     # writes per day is computed from 241
        s = signal if signal not in BLOCK else "blocks"
        return next((min(p) for p in self.twins if signal in p), s) if s != "blocks" else s

    def stands_out(self, tool: str, args: dict, r: dict) -> bool:
        """Worth explaining although it may be in the report: far from the drive's own past, or extreme among similar drives."""
        s = args.get("signal")
        if s in BLOCK:
            return False
        if tool == "own_history":
            return r["outside"] == "yes"
        if tool == "how_rare":
            return any(a["signal"] == s and a["kind"] == "value" for a in self.ctx.scan["drives"][str(args["drive"])])
        return tool == "rate_change" and r["clear_change"] == "yes"

    def is_new(self, tool: str, args: dict, r: dict) -> bool:
        """Does this result tell the engineer something the report does not? Decided by code, not by the agent.

        The report already gives every charted signal's history, today's value, its rarity, the size and day of a jump, and how
        earlier alarms ended. New: a changed rate, a fixed ratio, a high signal shared by the jump drives, an abnormal signal
        the report does not chart.
        """
        hidden = [d for d in self.ctx.drives if args.get("drive", d) == d and args.get("signal") not in self.known
                  and any(a["signal"] == args.get("signal") for a in self.ctx.scan["drives"][str(d)])]
        if tool in ("describe_change", "how_rare", "group_today"):
            return bool(hidden)
        if tool == "rate_change":
            return r["clear_change"] == "yes" or bool(hidden)
        if tool == "fixed_ratio":
            p = {args["signal"], args["other"]}
            return not p <= set(BLOCK) and frozenset(p) not in self.twins and r["same_ratio"] >= 3 and r["same_ratio"] >= .8 * r["logs_with_a_change"]
        if tool == "shared_group":                             # block counters: high on jump drives by definition of a jump
            return (r["signal"] not in BLOCK and r["above"] >= 3 and r["share_above"] >= .5
                    and r["share_above"] > 2 * r["share_of_fleet_above"] and r["share_above"] > r.get("share_earlier_above", 0))
        return False

    def _check(self, k, kind, v):
        if kind == "drive" and (isinstance(v, bool) or not isinstance(v, int) or v not in self.ctx.drives):
            raise ValueError(f"{k}: {v!r} is not a drive of this report")
        if kind == "signal" and v not in self.ctx.signals:
            raise ValueError(f"{k}: {v!r} is not a signal; use one of {self.ctx.signals}")
        if kind == "text" and (not isinstance(v, str) or len(v) > 60):
            raise ValueError(f"{k}: must be a short text")

    # ---- the lookups
    def list_abnormal(self, drive: int) -> dict:
        a = self.ctx.scan["drives"][str(drive)]
        return {"drive": drive, "abnormal": a, "count": len(a),
                "beyond_block_counters": sorted({x["signal"] for x in a if not x["block_counter"]}),
                "not_in_report": sorted({x["signal"] for x in a} - self.known),
                "ordinary_drives_abnormal_beyond_blocks": self.ctx.scan["reference"]["share_abnormal_beyond_blocks"]}

    def describe_change(self, drive: int, signal: str) -> dict:
        s = self.ctx.series(drive, signal).dropna()
        if len(s) < 2:
            raise ValueError("fewer than two logs in the last 60 days")
        d = s.diff().dropna()
        ch = d[d != 0]
        shape = ("flat" if ch.empty else "one_step" if len(ch) == 1 else "every_day" if len(ch) >= 0.8 * len(d) else "repeated_steps")
        return {"drive": drive, "signal": signal, "name": label(signal), "shape": shape, "logs": int(len(s)),
                "first_log": str(s.index[0].date()), "first_value": float(s.iloc[0]), "value_now": float(s.iloc[-1]),
                "total_change": float(s.iloc[-1] - s.iloc[0]), "days_with_change": int(len(ch)),
                "first_change": None if ch.empty else str(ch.index[0].date()), "last_change": None if ch.empty else str(ch.index[-1].date()),
                "log_before_last_change": None if ch.empty else str(s.index[s.index.get_loc(ch.index[-1]) - 1].date())}

    def how_rare(self, drive: int, signal: str) -> dict:
        me = self.ctx.fleet_day.loc[self.ctx.fleet_day["disk_id"] == drive, signal]
        x = self.ctx.peers(drive)[signal].dropna()
        if me.empty or not np.isfinite(me.iloc[0]) or len(x) < 100:
            raise ValueError("no value today, or too few similar-age drives")
        v = float(me.iloc[0])
        return {"drive": drive, "signal": signal, "name": label(signal), "value": v, "similar_age_drives": int(len(x)),
                "typical_low": float(x.quantile(.05)), "typical_high": float(x.quantile(.95)), "median": float(x.median()),
                "share_at_or_above": float((x >= v).mean()), "share_at_or_below": float((x <= v).mean())}

    def group_today(self, signal: str) -> dict:
        """How many of today's drives are abnormal in this signal, against ordinary drives."""
        ids = [d for d in self.ctx.drives if any(a["signal"] == signal for a in self.ctx.scan["drives"][str(d)])]
        jump = [d for d, x in self.ctx.drives.items() if x["pattern"] == "jump"]
        above = [d for d in jump if signal in self.ctx.drives[d]["peers"]["range"]
                 and self.ctx.drives[d]["now"].get(signal, -np.inf) > self.ctx.drives[d]["peers"]["range"][signal][1]]
        return {"signal": signal, "name": label(signal), "drives_today": len(self.ctx.drives), "abnormal_today": len(ids),
                "abnormal_drives": ids, "jump_drives": len(jump), "jump_drives_above_typical": len(above)}

    def rate_change(self, drive: int, signal: str) -> dict:
        """Best single break between two growth rates in the last 60 days (found after looking at the data)."""
        s = self.ctx.series(drive, signal).dropna()
        if len(s) < 15 or s.nunique() < 4:
            raise ValueError("too few logs or changes to look for a rate change")
        t, v = (s.index - s.index[0]).days.to_numpy(float), s.to_numpy(float)

        def sse(a, b):
            return float(np.sum((np.polyval(np.polyfit(a, b, 1), a) - b) ** 2))
        k = min(range(5, len(t) - 5), key=lambda i: sse(t[:i + 1], v[:i + 1]) + sse(t[i:], v[i:]))
        one, two = sse(t, v), sse(t[:k + 1], v[:k + 1]) + sse(t[k:], v[k:])
        r1, r2 = (v[k] - v[0]) / (t[k] - t[0]), (v[-1] - v[k]) / (t[-1] - t[k])
        clear = bool(one > 0 and two < .5 * one and r1 != 0 and abs(r2 - r1) > .5 * abs(r1))
        return {"drive": drive, "signal": signal, "name": label(signal), "clear_change": "yes" if clear else "no", "break_day": str(s.index[k].date()),
                "per_day_before": float(r1), "per_day_after": float(r2), "times_faster": float(r2 / r1) if r1 else None,
                "logs": int(len(s)), "share_of_misfit_removed": float(1 - two / one) if one else 0.0}

    def fixed_ratio(self, drive: int, signal: str, other: str) -> dict:
        """Do two signals always change in the same logs, and by the same ratio?"""
        a, b = self.ctx.series(drive, signal).dropna().diff().dropna(), self.ctx.series(drive, other).dropna().diff().dropna()
        d = pd.DataFrame({"a": a, "b": b}).dropna()
        d = d[(d != 0).any(axis=1)]
        both = d[(d != 0).all(axis=1)]
        if len(d) < 3:
            raise ValueError("fewer than three logs with a change")
        q = (both["a"] / both["b"]).round(6)
        top = float(q.mode().iloc[0]) if len(q) else None
        return {"drive": drive, "signal": signal, "other": other, "logs_with_a_change": int(len(d)), "both_changed": int(len(both)),
                "ratio": top, "same_ratio": int((q == top).sum()) if len(q) else 0}

    def shared_group(self, signal: str) -> dict:
        """Today's jump drives above the fleet's 95% line, against earlier alarms on their own day (when known)."""
        self.comparisons += 1
        line, now = self.ctx.bands.iloc[-1].get(f"{signal}|0.95"), self.ctx.fleet_day.set_index("disk_id")[signal]
        jump = [d for d, x in self.ctx.drives.items() if x["pattern"] == "jump" and d in now.index and np.isfinite(now[d])]
        hit = [d for d in jump if now[d] > line]
        out = {"signal": signal, "name": label(signal), "jump_drives": len(jump), "above": len(hit), "drives": hit,
               "share_above": len(hit) / len(jump) if jump else 0.0, "share_of_fleet_above": float((now.dropna() > line).mean()),
               "comparisons_so_far": self.comparisons}
        col = {"r_177": "wear", "r_190": "temperature", "r_199": "crc", "r_187": "uncorrectable"}.get(signal)
        if col and col in self.ctx.alarms:
            al = self.ctx.alarms
            al = al[(al["first_alarm_day"] < self.ctx.day) & (al["first_alarm_day"] >= self.ctx.bands.index.min()) & (al["pattern"] == "jump")]
            e = int((al[col] > al["first_alarm_day"].map(self.ctx.bands[f"{signal}|0.95"])).sum())
            out |= {"earlier_jump_alarms": int(len(al)), "earlier_above": e, "share_earlier_above": e / len(al) if len(al) else 0.0}
        return out

    def past_cases(self, drive: int) -> dict:
        """Earlier alarms with the same block-counter pattern, and how they ended as known today."""
        me, al = self.ctx.drives[drive], self.ctx.alarms
        p = al[(al["first_alarm_day"] < self.ctx.day) & (al["pattern"] == me["pattern"]) & (al["disk_id"] != drive)]
        own = al[(al["first_alarm_day"] < self.ctx.day) & (al["disk_id"] == drive)]
        n = p["status"].value_counts()
        return {"drive": drive, "pattern": me["pattern"], "judged": int(n.get("correct", 0) + n.get("false", 0)), "failed": int(n.get("correct", 0)),
                "did_not_fail": int(n.get("false", 0)), "too_recent_not_counted": int(n.get("pending", 0)), "own_earlier_alarms": int(len(own)),
                "examples": [int(i) for i in p[p["status"] == "correct"].tail(3)["disk_id"]]}

    def own_history(self, drive: int, signal: str) -> dict:
        """Is the drive itself behaving unlike before? (src/trend.py, the same rule as the report's charts)"""
        h = own_past(self.ctx.series(drive, signal), self.ctx.day)
        if h is None:
            raise ValueError("too few logs in the last 60 days")
        what = "its growth per day" if h.get("measure") != "value" else "it"
        words = (f"{what} has been {h['side']} its own earlier range since {h['outside_since']}" if h["outside"] == "yes"
                 else f"{what} is inside its own earlier range")
        return {"drive": drive, "signal": signal, "name": label(signal), **h, "own_past": words}

    def similar_case(self, drive: int) -> dict:
        """The earlier judged alarm, same block pattern, most like this drive in wear, writes, temperature, age, CRC and uncorrectable errors."""
        f = [c for c in ("wear", "workload", "temperature", "age", "crc", "uncorrectable") if c in self.ctx.alarms]
        me = self.ctx.alarms[(self.ctx.alarms["disk_id"] == drive) & (self.ctx.alarms["first_alarm_day"] == self.ctx.day)]
        al = combined.judged(self.ctx)
        al = al[(al["pattern"] == self.ctx.drives[drive]["pattern"]) & ~al["disk_id"].isin(list(self.ctx.drives))]
        al = al.sort_values("first_alarm_day").drop_duplicates("disk_id", keep="last").dropna(subset=f)
        if me.empty or me[f].isna().any(axis=None) or len(al) < 5 or not f:
            raise ValueError("fewer than five judged earlier alarms with this pattern and known values")
        x = np.log1p(al[f].clip(lower=0))
        sd = x.std().replace(0, 1)
        gap = (((x - np.log1p(me[f].iloc[0].astype(float).clip(lower=0))) / sd) ** 2).sum(axis=1).pow(.5).sort_values(kind="stable")
        best = al.loc[gap.index[0]]
        five = al.loc[gap.index[:5]]
        out = {"drive": drive, "case_id": int(best["disk_id"]), "case_drive": str(int(best["disk_id"])), "case_alarm_day": str(best["first_alarm_day"].date()),
               "case_outcome": "failed" if best["status"] == "correct" else "did not fail", "compared_on": ", ".join(f), "cases_compared": int(len(al)),
               "nearest_failed": int((five["status"] == "correct").sum()), "nearest_judged": int(len(five)), "distance": float(gap.iloc[0])}
        return out | {f"case_{c}": float(best[c]) for c in f} | {f"this_{c}": float(me[c].iloc[0]) for c in f}

    def day_facts(self) -> dict:
        """The day as a whole: alarms, how earlier judged alarms ended, data gaps. Facts of the report, for the summary."""
        d, rec = self.ctx.data, lambda k: self.ctx.data.get(k) or {}
        out = {"alarms": len(self.ctx.drives), "jump_drives": sum(x["pattern"] == "jump" for x in self.ctx.drives.values()),
               "ongoing_alarms": len(d.get("ongoing", [])), "ongoing_with_ticket_today": sum(bool(o.get("ticket")) for o in d.get("ongoing", [])),
               "days_without_logs_last_7": len(d.get("gaps", []))}
        for k, name in (("record", ""), ("jump_record", "jump_"), ("other_record", "other_")):
            r = rec(k)
            if r:
                out |= {f"{name}judged": int(r["correct"] + r["false"]), f"{name}failed": int(r["correct"]), f"{name}too_recent": int(r["pending"])}
        if d.get("train"):
            out |= {"training_data_age_days": d["train"]["age_days"], "share_validation_precision": d["train"]["valid_precision"],
                    "share_validation_recall": d["train"]["valid_recall"]}
        if d.get("coverage") is not None:
            out["share_of_usual_drives_logged"] = min(float(d["coverage"]), 1.0)
        return out

    def red_mark(self, drive: int, signal: str) -> dict:
        """Why the report draws one signal of one drive in red: how many charted logs were outside the normal range for its age."""
        p = self.ctx.drives[drive].get("profile") or {}
        q = p.get("series", {}).get(signal)
        if not q:
            raise ValueError(f"the report draws no chart of {signal} for drive {drive}")
        t = describe(p["dates"], q, signal)
        v, hi, lo = q["v"], q["hi"], q["lo"]
        up = sum(1 for a, h in zip(v, hi) if a is not None and h is not None and a > h)
        down = sum(1 for a, l in zip(v, lo) if a is not None and l is not None and a < l)
        logs = sum(1 for a, h in zip(v, hi) if a is not None and h is not None)
        return {"drive": drive, "signal": signal, "name": label(signal), "red_in_report": "yes" if t["flag"] else "no",
                "compared_with": f"the middle 90% of all {self.ctx.data.get('model', 'same-model')} drives of any age",
                "side": "above" if up >= down else "below", "logs_outside_normal": up + down, "logs_charted": logs,
                "chart_note": "; ".join(t["notes"])}

    def drive_facts(self, drive: int) -> dict:
        """One alarmed drive as the report shows it: score, rank today, block-counter pattern, earlier alarms like it."""
        x, ds = self.ctx.drives[drive], self.ctx.drives
        score = x.get("score")
        out = {"drive": drive, "block_pattern": x["pattern"], "pattern": PATTERNS.get(x["pattern"], x["pattern"]),
               "earlier_alarms_of_this_drive": len(x.get("previous_alarms") or []), "ticket_today": "yes" if x.get("ticket_today") else "no",
               "signals_marked_abnormal_in_report": len(flagged(x))}
        # what the report itself shows in red for this drive, beyond the block counters, by name
        m = marks(x)
        hi, lo, red = ([label(c) for c in m[k]] for k in ("hi", "lo", "red"))
        side = [f"{_and(v)} {'is' if len(v) == 1 else 'are'} {w}" for v, w in ((hi, "above"), (lo, "below")) if v]
        side = [" and ".join(side) + " the normal range for its age"] if side else []
        out |= {"signals_outside_normal_today": len(hi) + len(lo), "signals_red_in_report": len(red),
                "outside_normal_range_today": "; ".join(side) or "nothing beyond the block counters is outside the normal range for its age",
                "red_marks_in_report": f"the report marks {_and(red)} in red" if red else "the report marks nothing in red beyond the block counters"}
        if score is not None:
            out |= {"score": float(score), "threshold": float(x.get("threshold") or self.ctx.data.get("threshold")),
                    "rank_today": 1 + sum((y.get("score") or 0) > score for y in ds.values()), "alarms_today": len(ds)}
        if x.get("age_years") is not None:
            out["age_years"] = float(x["age_years"])
        s = x.get("similar") or {}
        if s:
            out |= {"similar_judged": int(s["correct"] + s["false"]), "similar_failed": int(s["correct"]), "similar_too_recent": int(s["pending"])}
        return out

    def find_resources(self, topic: str) -> dict:
        t = topic.lower().strip()
        hit = [r for r in self.resources if any(t in x or x in t for x in r["topics"])] if t else []
        return {"topic": topic, "count": len(hit), "resources": [{k: r[k] for k in ("id", "title", "says", "read")} for r in hit]}


SCHEMAS = {"list_abnormal": {"drive": "drive"}, "describe_change": {"drive": "drive", "signal": "signal"},
           "how_rare": {"drive": "drive", "signal": "signal"}, "group_today": {"signal": "signal"},
           "past_cases": {"drive": "drive"}, "find_resources": {"topic": "text"}, "rate_change": {"drive": "drive", "signal": "signal"},
           "fixed_ratio": {"drive": "drive", "signal": "signal", "other": "signal"}, "shared_group": {"signal": "signal"},
           "own_history": {"drive": "drive", "signal": "signal"}, "similar_case": {"drive": "drive"}, "day_facts": {}, "drive_facts": {"drive": "drive"},
           "red_mark": {"drive": "drive", "signal": "signal"}}
DESCRIPTIONS = {
    "list_abnormal": "Every abnormal signal of a drive, and how often ordinary drives look abnormal by chance.",
    "describe_change": "Shape of a signal's history: flat, one step, repeated steps; sizes and dates.",
    "how_rare": "How unusual today's value is among similar-age drives.",
    "group_today": "How many of today's drives are abnormal in a signal.",
    "past_cases": "Earlier alarms with the same block-counter pattern and how they ended, as known today. Say failed of judged.",
    "find_resources": "Checked papers for a topic word such as wear, temperature, bad blocks, age.",
    "rate_change": "Whether growth became faster or slower, and when. The break is found after looking, so it is a lead.",
    "fixed_ratio": "Whether two signals always change together and by the same ratio (one event or several).",
    "own_history": "Whether the drive itself behaves unlike its own earlier logs, how far, and since when. `now` belongs to now_day; value_on_outside_since to outside_since.",
    "similar_case": "The earlier alarm (outcome known) most like this drive; give its case_id as highlight to a case chart.",
    "day_facts": "The day as a whole: number of alarms, how earlier judged alarms ended (failed of judged), data gaps, training age.",
    "red_mark": "Why the report draws one signal of a drive in red: on how many charted logs it was outside the middle 90% of ALL "
                "same-model drives (any age; not the similar-age range of drive_facts and how_rare).",
    "drive_facts": "One drive as the report shows it: score and rank today, block-counter pattern, earlier alarms like it (failed of judged), "
                   "signals outside the normal range today and signals the report marks red (by name).",
    "shared_group": "Whether today's jump drives share a high signal more often than the fleet and earlier jump alarms."}
assert DAYS == 60                                             # the wording "last 60 days" above depends on it


def lookup(result: dict, path: str):
    """e1.result value by dotted path; only a plain number or text may be inserted into a message."""
    v = result
    for p in path.split("."):
        v = v[p] if isinstance(v, dict) and p in v else None
    if v is None or isinstance(v, (dict, list, bool)):
        raise KeyError(path)
    return v


def show(path: str, v) -> str:
    if path.split(".")[-1] == "case_id":                          # a name, not a quantity
        return str(v)
    if isinstance(v, str):
        return v
    if path.split(".")[-1].startswith("share") or path.endswith("beyond_blocks"):
        return "none" if v == 0 else "under 0.1%" if v < .001 else f"{v:.1%}"
    for size, unit in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if abs(v) >= size:
            return f"{v / size:.2f} {unit}"
    return f"{v:,.0f}" if float(v).is_integer() else f"{v:,.3g}" if abs(v) < 1000 else f"{v:,.0f}"



