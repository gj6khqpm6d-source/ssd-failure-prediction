"""Run the agent on finished report days.

    python -m src.agent.run --date 2019-11-20                     # one day, model from configs/default.yaml -> agent
    python -m src.agent.run --date 2019-11-01 --to 2019-11-30     # several days, one total cost limit
    python -m src.agent.run --date 2019-11-20 --rules             # rule-based stand-in: no key, no cost

The model and its limits are set in configs/default.yaml -> agent; the key comes from an environment variable.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.agent import additions, look, summary
from src.agent.context import load_context
from src.agent.loop import Limits
from src.agent.model import ModelError, make_model
from src.agent.rules import LIMITS, RuleModel
from src.agent.trace import traced
from src.config import ROOT, load_config
from src.visual_report import build


def run_day(folder: Path, cfg: dict, model, limits: Limits | None = None, ctx=None, by="agent", traces: Path | None = None, mode="full") -> dict:
    """Runs the loop and publishes accepted items. Any other outcome leaves the report without agent items."""
    for f in ("additions.json", "additions_rendered.json"):
        (folder / f).unlink(missing_ok=True)
    try:
        ctx = ctx or load_context(cfg["daily"]["model"], folder.name, cfg)
        res = traced(ctx, model, limits, picture=lambda items: look.snapshot_items(folder, items), mode=mode, by=by, meta={"run": "daily"}, out=traces)
        if res["status"] == "accepted":
            (folder / "additions.json").write_text(json.dumps(res["proposal"], indent=1), encoding="utf-8")
            bad = additions.publish(folder, res["proposal"], ctx)
            if bad:
                res = {**res, "status": "rejected", "reason": "; ".join(bad)}
    except Exception as e:                                        # noqa: BLE001
        res = {"status": "failed", "reason": f"{type(e).__name__}: {e}", "stats": {}, "log": []}
    res["stats"] = {**res["stats"], **({"model": model.usage} if hasattr(model, "usage") else {})}
    (folder / "agent_log.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (folder / "agent_status.json").write_text(json.dumps({k: res[k] for k in ("status", "reason", "stats")}, indent=1), encoding="utf-8")
    if res["status"] != "accepted":
        build(folder)
    return res


def run_safely(folder: Path, cfg: dict, rules=False) -> dict:
    """For the daily run: never raises, and a missing key is a status of its own, not an error."""
    try:
        model = RuleModel() if rules else make_model(cfg)
    except ModelError as e:
        res = {"status": "no_model", "reason": str(e), "stats": {}}
        try:
            (folder / "agent_status.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        except OSError:
            pass
        return res
    mode = "full" if rules else cfg["agent"].get("mode", "full")
    by = "rules" if rules else "single" if mode == "single" else "agent"
    try:
        res = run_day(folder, cfg, model, LIMITS if rules else None, by=by, mode=mode)
    except Exception as e:                                        # noqa: BLE001
        return {"status": "failed", "reason": f"{type(e).__name__}: {e}", "stats": {}}
    if cfg["agent"].get("summary"):                               # its own call and checks: a refused summary never touches the additions
        s = summary.run(folder, cfg, summary.TemplateSummary() if rules else model, "template" if rules else "single")
        res["summary"] = {k: s.get(k) for k in ("status", "reason")}
        cost = s["stats"].get("model", {}).get("cost_usd_max")
        if cost is not None and not rules:
            res["stats"]["model"] = s["stats"]["model"]           # the same model object: its usage already counts both calls
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--to")
    ap.add_argument("--rules", action="store_true")
    a = ap.parse_args()
    cfg, spent, rows = load_config(), 0.0, []
    if not a.rules:
        try:
            make_model(cfg)
        except ModelError as e:
            raise SystemExit(f"{e}. No report was changed.")
    for day in pd.date_range(a.date, a.to or a.date):
        folder = ROOT / "reports" / "daily" / f"{day.date()}"
        if not (folder / "data.json").exists():
            print(day.date(), "no report that day")
            continue
        if spent >= cfg["agent"]["max_cost_usd_total"]:
            print(f"total cost limit of ${cfg['agent']['max_cost_usd_total']} reached; stopped before {day.date()}")
            break
        r = run_safely(folder, cfg, a.rules)
        spent += r["stats"].get("model", {}).get("cost_usd_max", 0.0)
        n = len(r.get("proposal", {}).get("items", [])) if r["status"] == "accepted" else 0
        rows.append(r["status"])
        print(day.date(), r["status"], f"{n} added", f"${spent:.4f} so far", r["reason"][:120], flush=True)
    print({k: rows.count(k) for k in sorted(set(rows))})


if __name__ == "__main__":
    main()
