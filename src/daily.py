"""Daily run: score the newest day, and build a visual evidence report when there is a NEW alarm.

    python -m src.daily --date 2019-11-14                    # one day
    python -m src.daily --date 2019-11-01 --to 2019-11-30    # replay several days in order

Every day writes reports/daily/<date>/status.json, so silence is never ambiguous:
  report    new alarm(s): data.json and report.html
  no_alarm  data arrived and nothing new is above the threshold
  no_data   no log for that day
  error     the run failed (message included; exit code 1)
A report is triggered by (a) a drive with no alarm in the last `quiet_days`, or (b) a known drive whose block
counters changed since its previous log. Ongoing alarms are listed in the report but do not trigger one.
Only rows and tickets dated <= the day are used. Days must be run in order: the alarm log is the memory.
The report exists at once with automatic notes; an agent may add notes.json (src/visual_report.py checks it).
"""
import argparse
import functools
import json
import sys
import traceback

import joblib
import numpy as np
import pandas as pd
import yaml

from src import evidence as ev
from src import visual_report
from src.collect import factor_values, separation
from src.config import ROOT, load_config
from src.evidence_page import load_alarms, shap_rows, training_ranges
from src.explain import pretty
from src.features import build_features
from src.label import first_failures
from src.load import read_smart
from src.score import base_columns

LOG_COLS = ["disk_id", "date", "score", "kind"]
SIGNALS = {**ev.SIGNALS, "r_181": "Program fails", "r_182": "Erase fails"}
RAW = [*ev.RAW, "r_181", "r_182"]


def known_tickets(model: str, day, cfg: dict) -> pd.DataFrame:
    f = pd.read_parquet(ROOT / cfg["paths"]["interim"] / "failures.parquet")
    f = first_failures(f[f["model"] == model])
    t = f.assign(failure_date=f["failure_time"].dt.normalize())[["disk_id", "failure_date"]]
    return ev.locked(t, day, "failure_date")


def score_rows(model, ids, start, day, cfg, bundle) -> pd.DataFrame:
    """Features and scores of the given drives (None = all) for start..day. Reads nothing after `day`."""
    raw, norm = base_columns(bundle["features"])
    fill, step = cfg["clean"]["max_gap_fill_days"], cfg["monthly"]["fleet_chunk_drives"]
    look = max(cfg["features"]["diff_windows"]) + fill + 1
    df = read_smart(ROOT / cfg["paths"]["interim"] / "smart", models=[model], columns=raw + norm, disk_ids=ids,
                    start=str((start - pd.Timedelta(days=look)).date()), end=str(day.date()))
    use, out = df.loc[df["ds"] >= start, "disk_id"].unique(), []
    for i in range(0, len(use), step):
        x = build_features(df[df["disk_id"].isin(use[i:i + step])], raw, norm, cfg["features"]["diff_windows"],
                           cfg["features"]["rolling_max_window"], fill)
        x = x[x["ds"] >= start].copy()
        x["score"] = bundle["estimator"].predict_proba(x[bundle["features"]])[:, 1]
        out.append(x)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["disk_id", "ds", "score"])


def score_day(model: str, day, cfg: dict, bundle: dict, tickets: pd.DataFrame) -> pd.DataFrame:
    x = score_rows(model, None, day, day, cfg, bundle)
    return x[~x["disk_id"].isin(set(tickets.loc[tickets["failure_date"] < day, "disk_id"]))].reset_index(drop=True)


def classify(alarms: pd.DataFrame, log: pd.DataFrame, day, quiet_days: int) -> pd.Series:
    """new = no alarm in the last quiet_days; fresh_jump = known drive, counters changed since the previous
    log; else ongoing."""
    past = log[(log["date"] < pd.Timestamp(day)) & (log["date"] >= pd.Timestamp(day) - pd.Timedelta(days=quiet_days))]
    known = alarms["disk_id"].isin(set(past["disk_id"]))
    return pd.Series(np.where(~known, "new", np.where(alarms["pattern"] == "jump", "fresh_jump", "ongoing")), index=alarms.index)


def seed_log(model: str, month: str, cfg: dict) -> pd.DataFrame:
    """Alarm memory before daily running began: monthly runs of the earlier months."""
    a = load_alarms(ROOT / "reports" / "monthly", [m for m in cfg["evidence"]["earlier_months"] if m < month], model)
    return pd.DataFrame({"disk_id": a["disk_id"], "date": a["first_alarm_day"], "score": np.nan, "kind": "monthly"})


def read_log(path, model: str, day: pd.Timestamp, cfg: dict) -> pd.DataFrame:
    log = pd.read_csv(path, parse_dates=["date"]) if path.exists() else seed_log(model, f"{day:%Y-%m}", cfg)
    return log.loc[log["date"] < day, LOG_COLS]          # re-running a day replaces that day


@functools.lru_cache(maxsize=2)
def _ranges(model, month):
    cfg = load_config()
    b = joblib.load(ROOT / cfg["paths"]["models"] / month / f"{model}.joblib")
    return training_ranges(model, month, cfg, b["features"])


def previous_log(me: pd.DataFrame, day) -> tuple[dict, str | None]:
    """Counter values in the log before `day`, and its date. me: one drive."""
    s = ev.locked(me, day).sort_values("ds")
    if len(s) < 2:
        return {}, None
    p = s.iloc[-2]
    return {c: float(p[c]) for c in SIGNALS if np.isfinite(p[c])}, str(p["ds"].date())


def outside(d: dict, c: str) -> str:
    """"high" / "low" when the value is outside the normal interval of similar-age drives, else ""."""
    if c not in d["peers"]["range"] or c not in d["now"]:
        return ""
    lo, hi = d["peers"]["range"][c]
    return "high" if d["now"][c] > hi else "low" if d["now"][c] < lo else ""


def auto_notes(drives: list[dict]) -> dict:
    """Plain notes written by fixed rules, so a report never waits for an agent."""
    notes = {}
    for d in drives:
        t = [ev.PATTERNS[d["pattern"]] + "."]
        bad = d["prev"].get("r_183")
        if d["pattern"] == "jump" and bad:
            t.append(f"The drive already had {bad:,.0f} bad blocks, so this adds to old damage.")
        gone = [name for c, name in (("r_177", "wear"), ("r_190", "temperature"), ("writes", "writes per day"), ("r_199", "CRC errors"))
                if c not in d["now"] or c not in d["peers"]["range"]]
        ext = [f"{name} {'above' if outside(d, c) == 'high' else 'below'}" for c, name in
               (("r_177", "wear"), ("r_190", "temperature"), ("writes", "writes per day"), ("r_199", "CRC errors")) if outside(d, c)]
        t.append("Outside the normal interval for its age: " + "; ".join(ext) + "." if ext else
                 "The available values of wear, temperature, writes and CRC errors are inside the normal interval for its age."
                 if gone else "Wear, temperature, writes and CRC errors are inside the normal interval for its age.")
        if gone:
            t.append("Not available today: " + ", ".join(gone) + ".")
        notes[str(d["disk_id"])] = " ".join(t)
    n, j = len(drives), sum(d["pattern"] == "jump" for d in drives)
    return {"main": [f"{j} of {n} drives have block counters that changed since the previous log; {n - j} do not.",
                     "Location, firmware and physical cause are unknown."], "drives": notes}


def factor_facts(drives: list[dict]) -> list[str]:
    """What each key factor says today, counted by code."""
    n = len(drives)

    def hi(c):
        return sum(outside(d, c) == "high" for d in drives)

    def lo(c):
        return sum(outside(d, c) == "low" for d in drives)

    def pos(c):
        return sum(d["now"].get(c, 0) > 0 for d in drives)
    return [f"New jump in block counters: {sum(d['pattern'] == 'jump' for d in drives)} of {n} drives",
            f"Wear above the normal interval for its age: {hi('r_177')} of {n}",
            f"Age: {min(d['age_years'] for d in drives)} to {max(d['age_years'] for d in drives)} years",
            f"Temperature above the normal interval: {hi('r_190')}; below it: {lo('r_190')}",
            f"Alarmed before: {sum(bool(d['previous_alarms']) for d in drives)} of {n}",
            f"CRC errors above zero: {pos('r_199')}; uncorrectable errors above zero: {pos('r_187')}",
            f"Writes above the normal interval: {hi('writes')} of {n}",
            f"Erase fails above zero: {pos('r_182')}; program fails above zero: {pos('r_181')}",
            f"Drives with extra missing logs this week: {sum(d['own_missing'] > 0 for d in drives)} of {n}"]


def collect_day(model, day, cfg, b, scored, alarms, log, tickets) -> dict:
    h, fill, e, dc = cfg["label"]["horizon_days"], cfg["clean"]["max_gap_fill_days"], cfg["evidence"], cfg["daily"]
    smart_dir, days = ROOT / cfg["paths"]["interim"] / "smart", e["history_days"]
    hit = alarms[alarms["kind"] != "ongoing"].copy()
    hit["first"] = (hit["pattern"] != "jump").astype(int)
    hit = hit.sort_values(["first", "score"], ascending=[True, False]).reset_index(drop=True)
    ongoing = alarms[alarms["kind"] == "ongoing"].sort_values("score", ascending=False)
    fleet = ev.drop_ticketed(ev.add_writes(read_smart(smart_dir, models=[model], columns=RAW, end=str(day.date()),
                             start=str((day - pd.Timedelta(days=days + 1)).date()))), tickets)
    bands = ev.fleet_bands(fleet, SIGNALS)
    by = {k: g for k, g in fleet[fleet["disk_id"].isin(alarms["disk_id"])].groupby("disk_id")}
    logged = fleet.groupby("ds").size()
    gaps = [d for d in pd.date_range(day - pd.Timedelta(days=6), day) if d not in logged.index]

    # earlier alarms (one per trigger), their factors, and outcomes known today
    past = log[log["kind"] != "ongoing"][["disk_id", "date"]].rename(columns={"date": "first_alarm_day"})
    allal = pd.concat([past, hit.assign(first_alarm_day=day)[["disk_id", "first_alarm_day"]]], ignore_index=True)
    allal = allal.sort_values(["first_alarm_day", "disk_id"], ignore_index=True)
    smart = ev.add_writes(read_smart(smart_dir, models=[model], columns=ev.RAW, disk_ids=allal["disk_id"].unique(),
                          start=str((allal["first_alarm_day"].min() - pd.Timedelta(days=42)).date()), end=str(day.date())))
    al = factor_values(allal, smart, fill)
    al["status"] = ev.alarm_status(al, tickets, day, h)["status"]
    judged, before = al[al["status"] != "pending"], al[al["first_alarm_day"] < day]
    good = judged[judged["status"] == "correct"]

    def lead(d):
        x = (d["disk_id"].map(tickets.set_index("disk_id")["failure_date"]) - d["first_alarm_day"]).dt.days
        return None if x.empty else {"median": float(x.median()), "within_1": float((x <= 1).mean())}

    sv, base = shap_rows(b["estimator"], hit[b["features"]])
    hist = score_rows(model, hit["disk_id"].to_numpy(), pd.Timestamp(f"{day:%Y-%m}-01"), day, cfg, b)
    ranges, drives = _ranges(model, f"{day:%Y-%m}"), []
    for i, r in hit.iterrows():
        d, me = int(r["disk_id"]), by[r["disk_id"]]
        prof = ev.signal_profile(me, bands, day, days, SIGNALS)
        s = {str(k.date()): round(float(v), 4) for k, v in hist.loc[hist["disk_id"] == d, ["ds", "score"]].itertuples(index=False)}
        assert abs(s[str(day.date())] - r["score"]) < 1e-3, "score history must end at today's score"
        prev, since = previous_log(me, day)
        row, o = me[me["ds"] == day].iloc[0], np.argsort(-np.abs(sv[i]))[:6]
        drives.append({
            "disk_id": d, "kind": r["kind"], "score": round(float(r["score"]), 3), "pattern": r["pattern"],
            "age_years": round(float(row["r_9"]) / 8766, 1), "prev": prev, "prev_date": since,
            "now": {c: float(row[c]) for c in SIGNALS if np.isfinite(row[c])},
            "previous_alarms": sorted({str(x.date()) for x in log.loc[log["disk_id"] == d, "date"]}),
            "similar": ev.count_status(before[(before["pattern"] == r["pattern"]) & (before["disk_id"] != d)]),
            "peers": ev.peer_position(fleet, d, day, e["peer_age_hours"], SIGNALS), "profile": prof,
            "own_missing": max(0, prof["missing_last_7"] - len(gaps)),
            "scores": [s.get(x) for x in prof["dates"]], "unusual": [pretty(c) for c in ev.unusual_inputs(r, ranges)],
            "ticket_today": bool((tickets.loc[tickets["disk_id"] == d, "failure_date"] == day).any()),
            "shap": [{"f": pretty(b["features"][j]), "s": round(float(sv[i][j]), 4)} for j in o]})

    axes = {c: x for c in ("r_183", "r_180", "r_177", "r_190", "writes", "r_199") if (x := ev.signal_axis(drives, c))}
    for d in drives:
        near = ev.peers_of(fleet, d["disk_id"], day, e["peer_age_hours"])
        d["freq"] = {c: ev.frequency(near[c], d["now"][c], x) for c, x in axes.items()
                     if c in d["now"] and c in d["peers"]["range"]}
    first, on = log.groupby("disk_id")["date"].min(), []
    for r in ongoing.itertuples():
        me = ev.locked(by[r.disk_id], day).sort_values("ds")
        wk = me[me["ds"] <= day - pd.Timedelta(days=7)]
        on.append({"disk_id": int(r.disk_id), "since": str(first[r.disk_id].date()), "score": round(float(r.score), 2),
                   "pattern": ev.PATTERNS[r.pattern], "bad_then": float(wk["r_183"].iloc[-1]) if len(wk) else None,
                   "bad_now": float(me["r_183"].iloc[-1]),
                   "ticket": bool((tickets.loc[tickets["disk_id"] == r.disk_id, "failure_date"] == day).any())})
    on = [{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in x.items()} for x in on]

    fy = yaml.safe_load((ROOT / "configs" / "factors.yaml").read_text(encoding="utf-8"))
    factors, missing = [], []
    for q in fy["factors"]:
        if q["measure"] is None:
            missing.append({"name": q["name"], "why": q["why"], "source": q["source"]})
            continue
        s = separation(judged[q["measure"]], judged["status"] == "correct", cfg["seed"])
        factors.append({"name": q["name"], "decision": fy["decisions"][q["decision"]], "why": q["why"], "source": q["source"], **(s or {})})
    factors.sort(key=lambda f: -abs(f.get("auc", 0.5) - 0.5))
    typical = logged[logged.index < day].tail(7).median()
    m = tickets["failure_date"].dt.to_period("M").astype(str).value_counts().sort_index().tail(8)
    return {
        "model": model, "day": str(day.date()), "month": f"{day:%Y-%m}", "horizon": h, "signals": SIGNALS, "patterns": ev.PATTERNS,
        "threshold": round(float(b["alarm_threshold"]), 3), "drives": drives, "details": dc["max_details"], "ongoing": on,
        "factors": factors, "factor_facts": factor_facts(drives), "missing": missing,
        "jump_record": ev.count_status(before[before["pattern"] == "jump"]),
        "other_record": ev.count_status(before[before["pattern"] != "jump"]),
        "lead": lead(good[good["pattern"] == "jump"]), "record": ev.count_status(before), "tickets": {k: int(v) for k, v in m.items()},
        "scored": len(scored), "coverage": float(logged.get(day, 0) / typical), "gaps": [str(g.date()) for g in gaps],
        "shap_base": round(base, 4), "peer_hours": e["peer_age_hours"], "axes": axes,
        "train": {"algorithm": b["algorithm"].replace("_", " "), "inputs": len(b["features"]), "period": b["period"]["train"],
                  "valid": b["period"]["valid"], "rows": b["train_rows"], "pos": b["train_pos"],
                  "age_days": int((day - pd.Timestamp(b["period"]["train"][1])).days),
                  "valid_precision": float(b["valid"]["alarm_precision"]), "valid_recall": float(b["valid"]["alarm_recall"])},
        "auto": auto_notes(drives)}


def run_day(model: str, day: pd.Timestamp, cfg: dict) -> dict:
    root = ROOT / "reports" / "daily"
    out, log_path = root / str(day.date()), root / "alarm_log.csv"
    out.mkdir(parents=True, exist_ok=True)
    st = {"date": str(day.date()), "model": model}
    for old in ("report.html", "data.json", "notes.json", "additions.json", "additions_rendered.json", "agent_status.json", "agent_log.json",
                "summary_rendered.json", "summary_log.json"):
        (out / old).unlink(missing_ok=True)              # nothing from an earlier run of this day may survive
    try:
        log = read_log(log_path, model, day, cfg)
        if not (ROOT / cfg["paths"]["interim"] / "smart" / f"model={model}" / f"{day:%Y%m%d}.parquet").exists():
            st["status"], alarms = "no_data", None
        else:
            path = ROOT / cfg["paths"]["models"] / f"{day:%Y-%m}" / f"{model}.joblib"
            if not path.exists():
                raise FileNotFoundError(f"no model in force for {day:%Y-%m}; train it first with run.py")
            b, tickets = joblib.load(path), known_tickets(model, day, cfg)
            scored = score_day(model, day, cfg, b, tickets)
            alarms = scored[scored["score"] > b["alarm_threshold"]].reset_index(drop=True)
            hist = read_smart(ROOT / cfg["paths"]["interim"] / "smart", models=[model], columns=ev.BLOCK, end=str(day.date()),
                              disk_ids=alarms["disk_id"].to_numpy(), start=str((day - pd.Timedelta(days=40)).date()))
            by = {k: g for k, g in hist.groupby("disk_id")}
            alarms["pattern"] = [ev.block_pattern(by[d], day, cfg["clean"]["max_gap_fill_days"]) for d in alarms["disk_id"]]
            alarms["kind"] = classify(alarms, log, day, cfg["daily"]["quiet_days"]) if len(alarms) else []
            n = alarms["kind"].value_counts()
            st |= {"scored": len(scored), "new": int(n.get("new", 0)), "fresh_jump": int(n.get("fresh_jump", 0)),
                   "ongoing": int(n.get("ongoing", 0))}
            st["status"] = "report" if st["new"] + st["fresh_jump"] else "no_alarm"
            if st["status"] == "report":
                d = collect_day(model, day, cfg, b, scored, alarms, log, tickets)
                (out / "data.json").write_text(json.dumps(d, allow_nan=False), encoding="utf-8")
                visual_report.build(out)
        new = pd.DataFrame(columns=LOG_COLS) if alarms is None else alarms.assign(date=day)[LOG_COLS]
        pd.concat([x for x in (log, new) if len(x)]).to_csv(log_path, index=False)
    except Exception as e:                                   # noqa: BLE001 - the status must always be written
        traceback.print_exc()
        st |= {"status": "error", "message": f"{type(e).__name__}: {e}"}
    (out / "status.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    print(json.dumps(st), flush=True)
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--to")
    ap.add_argument("--agent", choices=["model", "rules"], help="let the agent add to each finished report")
    a = ap.parse_args()
    cfg, res = load_config(), []
    for d in pd.date_range(a.date, a.to or a.date):
        res.append(run_day(cfg["daily"]["model"], d, cfg))
        if a.agent and res[-1]["status"] == "report":            # the report exists already; the agent can only add to it
            from src.agent.run import run_safely
            r = run_safely(ROOT / "reports" / "daily" / str(d.date()), cfg, a.agent == "rules")
            print(json.dumps({"agent": r["status"], "reason": r["reason"][:120]}), flush=True)
    sys.exit(any(r["status"] == "error" for r in res))


if __name__ == "__main__":
    main()
