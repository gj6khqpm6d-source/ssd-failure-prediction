"""A rule-based stand-in for the model: no API, no cost, same tools, same checker.

It runs the fixed lookups, then proposes additions by simple rules. Uses: try the whole frame without a key, and the
baseline a real model has to beat.
"""
import json

from src.agent.loop import Call, Limits, Reply

GROUP = ("r_177", "r_241")
LIMITS = Limits(lookups=1000)                                    # the rules look at every drive; nothing to pay for


def _panel(chart, signal, drives):
    return {"chart": chart, "signals": [signal], "drives": drives, "days": 60, "reference": "none", "highlight": None}


class RuleModel:
    def __init__(self):
        self.usage = {"calls": 0, "cost_usd_max": 0.0}

    def __call__(self, system, messages, tools) -> Reply:
        self.usage["calls"] += 1
        start = json.loads(messages[0]["text"])
        drives = [d["drive"] for d in start["drives"]]
        if len(messages) == 1:
            calls = [("list_abnormal", {"drive": d}) for d in drives]
            calls += [("rate_change", {"drive": d, "signal": "r_183"}) for d in drives]
            calls += [("shared_group", {"signal": s}) for s in GROUP if s in start["signals"]]
            return Reply([Call(f"r{i}", n, a) for i, (n, a) in enumerate(calls)])
        res = [r for m in messages if m["role"] == "tool" for r in m["results"]]
        if any(r["name"] == "submit" for r in res):
            return Reply([Call("n", "nothing_to_add", {"reason": "the rule-based draft was rejected"})])
        ab = {r["result"]["drive"]: r["result"] for r in res if r["name"] == "list_abnormal" and "error" not in r["result"]}
        missing = {d: x["not_in_report"][0] for d, x in ab.items() if x["not_in_report"]}
        done = {(r["result"]["drive"], r["result"]["signal"]): r["result"] for r in res if r["name"] == "how_rare" and r["result"].get("new_to_report")}
        if missing and not any(r["id"].startswith("h") for r in res):
            return Reply([Call(f"h{i}", "how_rare", {"drive": d, "signal": s}) for i, (d, s) in enumerate(missing.items())])
        items = []
        for r in res:
            x = r["result"]
            if r["name"] == "rate_change" and x.get("clear_change") == "yes" and x["times_faster"] and x["times_faster"] >= 2:
                e, d = x["evidence_id"], x["drive"]
                items.append({"drives": [d], "title": "Damage growing faster than before",
                              "message": f"{{{e}.name}}: {{{e}.per_day_before}} a day until {{{e}.break_day}}, {{{e}.per_day_after}} a day since. The break was found after looking.",
                              "reason": "The fixed axis hides the rate.", "panels": [_panel("changes", "r_183", [d])], "resources": []})
        for r in res:
            x = r["result"]
            if r["name"] == "shared_group" and x.get("above", 0) >= 4 and x["share_above"] >= .5:
                e = x["evidence_id"]
                ids = x["drives"]
                items.append({"drives": ids, "title": "A shared high signal among the jump drives",
                              "message": f"{{{e}.name}} is above the fleet line on {{{e}.above}} of {{{e}.jump_drives}} jump drives. Signals compared: {{{e}.comparisons_so_far}}.",
                              "reason": "The report shows drives one by one.", "panels": [_panel("position", x["signal"], ids)], "resources": []})
                break
        used = {i["drives"][0] for i in items if len(i["drives"]) == 1}
        for (d, s), x in done.items():
            if d not in used:
                e = x["evidence_id"]
                hi = x["share_at_or_above"] <= x["share_at_or_below"]
                items.append({"drives": [d], "title": "An abnormal signal the report does not chart",
                              "message": f"{{{e}.name}}: {{{e}.share_at_or_{'above' if hi else 'below'}}} of similar-age drives are this extreme.",
                              "reason": "This signal is not in the report.", "panels": [_panel("histogram", s, [d])], "resources": []})
        if not items:
            return Reply([Call("n", "nothing_to_add", {"reason": "no rule applies"})])
        return Reply([Call("s", "submit", {"items": items[:3]})])


class TemplateModel(RuleModel):
    """The rules plus connecting items from fixed sentences: what can be had without any model.

    A real agent must beat this one, because code already knows what stands out.
    """

    def __call__(self, system, messages, tools) -> Reply:
        start = json.loads(messages[0]["text"])
        odd = {d["drive"]: [t.split()[0] for t in d["stands_out"] if "own past" in t] for d in start["drives"]}
        big = {d["drive"]: [t.split()[0] for t in d["stands_out"] if "extreme" in t] for d in start["drives"]}
        marked = {d["drive"]: d["marked_abnormal_in_report"] for d in start["drives"]}
        # writes per day is the readable form of 241; one signal per drive keeps the sentence short
        odd = {d: (["writes"] if "writes" in v else v)[:1] for d, v in odd.items() if v}
        big = {d: v[-1:] for d, v in big.items() if v and d not in odd}
        r = super().__call__(system, messages, tools)
        if len(messages) == 1:
            more = [("own_history", {"drive": d, "signal": v[0]}) for d, v in odd.items()] + [("describe_change", {"drive": d, "signal": "r_183"}) for d in odd]
            more += [("how_rare", {"drive": d, "signal": v[0]}) for d, v in big.items()] + [("similar_case", {"drive": d}) for d in big]
            more = [m for m in more if "r_183" in start["signals"] or m[0] != "describe_change"]
            return Reply(r.calls + [Call(f"t{i}", n, a) for i, (n, a) in enumerate(more)])
        res = [q for m in messages if m["role"] == "tool" for q in m["results"]]
        if any(q["name"] == "submit" for q in res) or not r.calls or r.calls[0].name not in ("submit", "nothing_to_add"):
            return r
        ev = {(q["name"], q["result"].get("drive"), q["result"].get("signal")): q["result"] for q in res if "error" not in q["result"]}
        items = []
        for d, v in odd.items():
            h, b = ev.get(("own_history", d, v[0])), ev.get(("describe_change", d, "r_183"))
            if not h or not b or not b["last_change"]:
                continue
            e, g = h["evidence_id"], b["evidence_id"]
            same = [c for c in marked[d] if c not in (v[0], "r_183", "r_5", "r_180", "r_190" if v[0] == "r_194" else "")][:2]
            items.append({"drives": [d], "title": "A signal left its own past range", "resources": [], "reason": "Did the drive behave unlike before, and when?",
                          "message": f"{{{e}.name}} went {{{e}.side}} its own earlier range on {{{e}.outside_since}} ({{{e}.value_on_outside_since}}; "
                                     f"earlier median {{{e}.earlier_median}}). {{{g}.name}} last changed on {{{g}.last_change}}.",
                          "panels": [{"chart": "together", "signals": [v[0], "r_183", *same], "drives": [d], "days": 60, "reference": "fleet", "highlight": None}]})
        for d, v in big.items():
            h, c = ev.get(("how_rare", d, v[0])), ev.get(("similar_case", d, None))
            if not h or not c:
                continue
            e, g = h["evidence_id"], c["evidence_id"]
            items.append({"drives": [d], "title": "An extreme value and the most similar earlier alarm", "resources": [], "reason": "How did a similar earlier alarm end?",
                          "message": f"{{{e}.name}}: {{{e}.value}}, typical {{{e}.typical_low}} to {{{e}.typical_high}}. The most similar judged alarm, drive "
                                     f"{{{g}.case_drive}}, {{{g}.case_outcome}}; one illustration.",
                          "panels": [{"chart": "case", "signals": [v[0]], "drives": [d], "days": 40, "reference": "none", "highlight": c["case_id"]}]})
        mine = r.calls[0].args.get("items", []) if r.calls[0].name == "submit" else []
        taken = {d for i in mine for d in i["drives"] if len(i["drives"]) == 1}
        items = (mine + [i for i in items if i["drives"][0] not in taken])[:3]
        return Reply([Call("s", "submit", {"items": items})]) if items else r
