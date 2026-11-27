"""Record every agent run so it can be explained, compared and replayed.

    python -m src.agent.trace list                     # the recorded runs
    python -m src.agent.trace replay <run id>          # run again with the RECORDED model answers: free, no key, no network
    python -m src.agent.trace page                     # reports/agent_traces/index.html

A trace holds what was sent (text; pictures only as size and hash), what came back, tokens, seconds and cost per turn, and the
versions that produced it. Replay feeds the recorded answers to today's code: the first turn where the tool results differ shows
exactly where code or data changed the behaviour. The API key is never part of a message, and saving refuses to write it.
"""
import argparse
import hashlib
import html
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from pandas.util import hash_pandas_object

from src.agent import loop
from src.agent.additions import REF
from src.agent.loop import Call, Reply
from src.agent.tools import lookup, show
from src.config import ROOT, load_config

OUT = ROOT / "reports" / "agent_traces"
HERE = Path(__file__).resolve().parent


def digest(x) -> str:
    b = x if isinstance(x, bytes) else (x if isinstance(x, str) else json.dumps(x, sort_keys=True, default=str)).encode()
    return hashlib.sha256(b).hexdigest()[:12]


def versions(ctx, mode: str = "full") -> dict:
    """Same versions = same prompt, code and data, so a difference between two runs comes from the model."""
    guides = "\n\n".join((HERE / f).read_text(encoding="utf-8") for f in ("guide_design.md", "guide_review.md"))
    prompt = loop.SYSTEM + "\n" + guides + (loop.SINGLE if mode == "single" else "")
    code = "".join(p.read_text(encoding="utf-8") for p in sorted([*HERE.glob("*.py"), HERE.parents[0] / "trend.py"]))
    data = [ctx.data, ctx.signals, *(digest(hash_pandas_object(d).to_numpy().tobytes()) for d in (ctx.fleet_day, ctx.smart, ctx.alarms, ctx.bands))]
    return {"prompt": digest(prompt), "tools": digest(loop.tool_list()), "code": digest(code), "data": digest(data)}


def _wire(messages: list[dict]) -> list[dict]:
    """The messages as plain data; pictures become size and hash."""
    out = []
    for m in messages:
        if m["role"] == "tool":
            out.append({"role": "tool", "results": [{**{k: r[k] for k in ("id", "name", "result")},
                                                     "png": {"bytes": len(r["png"]), "sha": digest(r["png"])} if r.get("png") else None} for r in m["results"]]})
        elif m["role"] == "assistant":
            out.append({"role": "assistant"})                  # the reply of the turn before, already in the trace
        else:
            out.append({"role": m["role"], "text": m["text"]})
    return json.loads(json.dumps(out, default=str))


class Recorder:
    """Wraps a model; the loop does not notice."""

    def __init__(self, model):
        self.model, self.turns, self.system, self.tools, self._seen = model, [], "", [], 0

    @property
    def usage(self):
        return getattr(self.model, "usage", {"calls": len(self.turns), "cost_usd_max": 0.0})

    def __call__(self, system, messages, tools) -> Reply:
        self.system, self.tools = system, tools
        new, self._seen = _wire(messages[self._seen:]), len(messages)
        before, t0 = dict(self.usage), time.monotonic()
        turn = {"sent": new, "request_sha": digest([system, tools, _wire(messages)])}
        self.turns.append(turn)
        try:
            r = self.model(system, messages, tools)
        except Exception as e:
            turn |= {"error": f"{type(e).__name__}: {e}", "seconds": round(time.monotonic() - t0, 2)}
            raise
        now = self.usage
        turn |= {"seconds": round(time.monotonic() - t0, 2), "tokens": r.tokens, "cost_usd_max": round(now.get("cost_usd_max", 0) - before.get("cost_usd_max", 0), 6),
                 "reply": json.loads(json.dumps({"calls": [c.__dict__ for c in r.calls], "text": r.text, "raw": r.raw}, default=str))}
        return r


def save(trace: dict, out: Path | None = None, secret: str | None = None) -> Path:
    text = json.dumps(trace, indent=1, default=str)
    if secret and secret in text:
        raise ValueError("the API key is inside the trace; nothing was written")
    out = out or OUT
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{trace['id']}.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(f)                                             # a crash never leaves half a trace
    return f


def traced(ctx, model, limits=None, picture=None, mode="full", by="agent", meta=None, out: Path | None = None) -> dict:
    """loop.run with a trace. A trace that cannot be saved never changes the result."""
    rec, start = Recorder(model), datetime.now(timezone.utc)
    res = loop.run(ctx, rec, limits, picture=picture, mode=mode, by=by)
    c = getattr(model, "c", {})
    try:
        tr = {"id": f"{start:%Y%m%dT%H%M%S%f}_{by}_{ctx.day.date()}", "started": start.isoformat(timespec="seconds"), "day": str(ctx.day.date()),
              "by": by, "mode": mode, "meta": meta or {}, "model": c.get("model", type(model).__name__), "versions": versions(ctx, mode),
              "settings": {k: c[k] for k in ("base_url", "max_output_tokens", "pictures", "extra") if k in c},
              "limits": (limits or loop.Limits()).__dict__, "system": rec.system, "tools": rec.tools, "turns": rec.turns,
              "result": {k: res.get(k) for k in ("status", "reason", "stats", "proposal")}, "usage": dict(rec.usage)}
        save(tr, out, getattr(model, "_key", None))
        res["trace"] = tr["id"]
    except Exception as e:                                     # noqa: BLE001
        res["trace_error"] = f"{type(e).__name__}: {e}"
    return res


# ---- replay
class Recorded:
    """Plays the recorded answers and compares what today's code sends with what was sent then."""

    def __init__(self, trace: dict):
        self.t, self.n, self.diffs, self._seen = trace, 0, [], 0
        self.usage = {"calls": 0, "cost_usd_max": 0.0}

    def __call__(self, system, messages, tools) -> Reply:
        if self.n >= len(self.t["turns"]):
            self.diffs.append(f"turn {self.n + 1}: the recorded run had already ended")
            return Reply([])
        turn, new = self.t["turns"][self.n], _wire(messages[self._seen:])
        self._seen = len(messages)
        self.n += 1
        if system != self.t["system"] and self.n == 1:
            self.diffs.append("turn 1: the instructions changed")
        if json.loads(json.dumps(tools)) != self.t["tools"] and self.n == 1:
            self.diffs.append("turn 1: the tool descriptions changed")
        for a, b in zip(turn["sent"], new):
            if a["role"] == "tool":
                old = {r["id"]: r for r in a["results"]}
                for r in b.get("results", []):
                    o = old.get(r["id"], {"result": None})["result"] or {}
                    keys = [k for k in {*o, *r["result"]} if o.get(k) != r["result"].get(k) and k != "picture"]
                    if keys:
                        self.diffs.append(f"turn {self.n}: {r['name']} differs in {', '.join(sorted(keys))}")
            elif a != b:
                self.diffs.append(f"turn {self.n}: the overview changed")
        if "error" in turn:
            raise RuntimeError(turn["error"])
        p = turn["reply"]
        return Reply([Call(**c) for c in p["calls"]], p["text"], p["raw"], turn["tokens"])


def replay(trace: dict, ctx) -> dict:
    """{"same": bool, "diffs", "then", "now"}: would today's code and data end the recorded run the same way?"""
    m = Recorded(trace)
    r = loop.run(ctx, m, loop.Limits(**trace["limits"]), mode=trace["mode"], by=trace["by"])
    then, now = trace["result"], {k: r.get(k) for k in ("status", "reason", "proposal")}
    same = not m.diffs and then["status"] == now["status"] and then["proposal"] == json.loads(json.dumps(now["proposal"]))
    return {"same": same, "diffs": m.diffs, "then": then["status"], "now": now["status"], "reason_now": now["reason"]}


# ---- page
def load_all(out: Path | None = None) -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted((out or OUT).glob("*.json"), reverse=True)]


def _e(x, n=4000) -> str:
    t = x if isinstance(x, str) else json.dumps(x, indent=1, ensure_ascii=False)
    return html.escape(t[:n] + (f" … ({len(t) - n} more characters in the file)" if len(t) > n else ""))


def filled(t: dict, text: str) -> str:
    """The message with the numbers that run really had, taken from its own recorded lookups."""
    ev = {}
    for x in t["turns"]:
        for m in x["sent"]:
            ev |= {q["result"]["evidence_id"]: q["result"] for q in m.get("results", []) if "evidence_id" in q["result"]}
            if t["mode"] == "single" and m["role"] == "user":
                ev |= {f["evidence_id"]: f for f in json.loads(m["text"]).get("lookups", [])}

    def value(m):
        try:
            return show(m.group(2), lookup(ev[m.group(1)], m.group(2)))
        except KeyError:
            return m.group(0)
    return REF.sub(value, text)


def page(traces: list[dict]) -> str:
    from src.agent.look import report_css
    out = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
           f"<title>Agent runs</title><style>{report_css()}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;margin:4px 0}}summary{{cursor:pointer;padding:3px 0}}.bad{{color:var(--up)}}"
           "details details{margin-left:14px}</style></head><body><main><h1>Agent runs</h1>",
           f'<div class="m">{len(traces)} recorded runs, newest first. Same prompt, code and data versions: a difference comes from the model. Cost is an upper estimate.</div>']
    for t in traces:
        r, v, refused = t["result"], t["versions"], 0
        for x in t["turns"]:
            for m in x["sent"]:
                refused += sum(bool(q["result"].get("problems")) for q in m.get("results", []) if q["name"] in ("preview", "submit"))
        meta = " · ".join(f"{k} {w}" for k, w in t["meta"].items())
        out.append(f'<section class="card"><h3>{_e(t["day"])} · {_e(t["by"])} · <span class="{"" if r["status"] in ("accepted", "nothing") else "bad"}">{_e(r["status"])}</span></h3>'
                   f'<div class="m">{_e(t["id"])}{" · " + _e(meta) if meta else ""} · model {_e(t["model"])} · {len(t["turns"])} turns · {r["stats"].get("lookups", 0)} lookups · '
                   f'{refused} refused drafts · {sum(x.get("tokens", 0) for x in t["turns"]):,} tokens · {r["stats"].get("seconds", 0)} s · ${t["usage"].get("cost_usd_max", 0):.4f}</div>'
                   f'<div class="m">versions: prompt {v["prompt"]}, tools {v["tools"]}, code {v["code"]}, data {v["data"]}</div>')
        if r["reason"]:
            out.append(f"<div>{_e(r['reason'], 600)}</div>")
        for it in (r["proposal"] or {}).get("items", []):
            out.append(f'<div class="add"><h4>{_e(it["title"])}</h4><div>{_e(filled(t, it["message"]))}</div><div class="m">{_e(it["reason"])}</div></div>')
        out.append("<details><summary>Steps</summary>")
        for n, x in enumerate(t["turns"], 1):
            rep = x.get("reply", {"calls": [], "text": ""})
            names = ", ".join(c["name"] for c in rep["calls"]) or x.get("error", "no call")
            out.append(f'<details><summary>{n}. {_e(names, 200)} <span class="m">{x["seconds"]} s · {x.get("tokens", 0):,} tokens</span></summary>'
                       f"<h4>Sent (new since the turn before)</h4><pre>{_e(x['sent'])}</pre><h4>Answer</h4><pre>{_e({k: rep.get(k) for k in ('text', 'calls')})}</pre></details>")
        out.append(f"<details><summary>Instructions</summary><pre>{_e(t['system'], 20000)}</pre></details></details></section>")
    return "".join(out) + "</main></body></html>"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["list", "replay", "page"])
    ap.add_argument("id", nargs="?")
    a = ap.parse_args()
    if a.action == "list":
        for t in load_all():
            print(t["id"], t["result"]["status"], t["model"], f"${t['usage'].get('cost_usd_max', 0):.4f}", t["meta"])
    elif a.action == "page":
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "index.html").write_text(page(load_all()), encoding="utf-8")
        print(OUT / "index.html")
    else:
        from src.agent.context import load_context
        f = OUT / f"{a.id}.json"
        if not a.id or Path(a.id).name != a.id or not f.exists():
            raise SystemExit("give a run id from `list`")
        t, cfg = json.loads(f.read_text(encoding="utf-8")), load_config()
        if t["meta"].get("case"):
            from src.agent.evaluate import rebuild
            ctx = rebuild(t, cfg)
        else:
            ctx = load_context(cfg["daily"]["model"], t["day"], cfg)
        print(json.dumps(replay(t, ctx), indent=1))


if __name__ == "__main__":
    main()
