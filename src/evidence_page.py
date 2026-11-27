"""Alarm evidence page: one self-contained HTML file to help an engineer judge each ALARM.

    python -m src.evidence_page            # MB1, 2019-11 (configs/default.yaml -> evidence)

Needs: run.py outputs for the month and the earlier test months, models/<month>/, processed features.
Every fact comes from src/evidence.py (time-locked to the alarm day). True outcomes are stored in a
separate block and stay hidden until the reader asks for them.
"""
import json

import joblib
import numpy as np
import pandas as pd
import shap

from src import evidence as ev
from src.config import ROOT, load_config
from src.explain import pretty
from src.features import build_features, feature_columns
from src.label import first_failures
from src.load import read_smart
from src.score import base_columns
from src.train import downsample_train, assign_pools, in_period, period_for_month, train_rows


def load_alarms(monthly, months: list[str], model: str) -> pd.DataFrame:
    out = []
    for m in months:
        a = pd.read_csv(monthly / m / "alerts.csv", parse_dates=["first_alarm_day"])
        out.append(a[(a["model"] == model) & (a["level"] == "ALARM")][["disk_id", "first_alarm_day"]].assign(month=m))
    return pd.concat(out, ignore_index=True).sort_values(["first_alarm_day", "disk_id"], ignore_index=True)


def training_ranges(model: str, month: str, cfg: dict, feats: list[str]) -> pd.DataFrame:
    """0.1% / 99.9% range of each model input over the rows the model was really trained on."""
    cols = ["disk_id", "ds", "failure_date", "label", "weight", *feats]
    t = pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"features_{model}.parquet", columns=cols)
    tr = downsample_train(train_rows(in_period(assign_pools(t, cfg), period_for_month(month, cfg)["train"])),
                          cfg["train"]["healthy_to_failed_ratio"], cfg["seed"])
    return pd.DataFrame({"lo": tr[feats].quantile(0.001), "hi": tr[feats].quantile(0.999)})


def shap_rows(est, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    ex = shap.TreeExplainer(est[-1])
    sv = ex.shap_values(est[:-1].transform(X), check_additivity=False)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    return sv, float(np.ravel(ex.expected_value)[-1])


def build(cfg: dict) -> dict:
    e = cfg["evidence"]
    model, month, days, h = e["model"], e["month"], e["history_days"], cfg["label"]["horizon_days"]
    fill = cfg["clean"]["max_gap_fill_days"]
    monthly, smart_dir = ROOT / cfg["paths"]["reports"] / "monthly", ROOT / cfg["paths"]["interim"] / "smart"
    b = joblib.load(ROOT / cfg["paths"]["models"] / month / f"{model}.joblib")
    feats, thr = b["features"], b["alarm_threshold"]
    t0 = pd.Timestamp(month + "-01")
    t1 = t0 + pd.offsets.MonthEnd(0)

    f = pd.read_parquet(ROOT / cfg["paths"]["interim"] / "failures.parquet")
    f = first_failures(f[f["model"] == model])
    tickets = f.assign(failure_date=f["failure_time"].dt.normalize())[["disk_id", "failure_date"]]

    alarms = load_alarms(monthly, [*e["earlier_months"], month], model)
    current = alarms[alarms["month"] == month]

    # ---- fleet (same drive model) for healthy ranges and peers
    start = t0 - pd.Timedelta(days=days + 1)
    print("reading fleet ...", flush=True)
    fleet = read_smart(smart_dir, models=[model], columns=ev.RAW, start=str(start.date()), end=str(t1.date()))
    fleet = ev.drop_ticketed(ev.add_writes(fleet), tickets)
    bands = ev.fleet_bands(fleet)
    logged = set(fleet["ds"].unique())

    # ---- block-counter pattern of every alarm, as seen on its own alarm day
    hist = read_smart(smart_dir, models=[model], columns=ev.BLOCK, disk_ids=alarms["disk_id"].unique(),
                      start=str((alarms["first_alarm_day"].min() - pd.Timedelta(days=40)).date()), end=str(t1.date()))
    by = {k: g for k, g in hist.groupby("disk_id")}
    alarms["pattern"] = [ev.block_pattern(by[d][by[d]["ds"] >= day - pd.Timedelta(days=40)], day, fill)
                         for d, day in zip(alarms["disk_id"], alarms["first_alarm_day"])]
    current = alarms[alarms["month"] == month]

    # ---- daily scores of the model in force this month (same look-back as src/score.py)
    raw, norm = base_columns(feats)
    look = max(cfg["features"]["diff_windows"]) + fill + 1
    df = read_smart(smart_dir, models=[model], columns=raw + norm, disk_ids=current["disk_id"].to_numpy(),
                    start=str((t0 - pd.Timedelta(days=look)).date()), end=str(t1.date()))
    x = build_features(df, raw, norm, cfg["features"]["diff_windows"], cfg["features"]["rolling_max_window"], fill)
    x = x[x["ds"] >= t0].copy()
    assert set(feats) <= set(feature_columns(x))
    x["score"] = b["estimator"].predict_proba(x[feats])[:, 1]
    print("training ranges and SHAP ...", flush=True)
    ranges = training_ranges(model, month, cfg, feats)
    at = current.merge(x, left_on=["disk_id", "first_alarm_day"], right_on=["disk_id", "ds"], how="left", validate="1:1")
    assert (at["score"] > thr).all(), "score on the alarm day must exceed the threshold"
    sv, base = shap_rows(b["estimator"], at[feats])

    fm = tickets.assign(m=tickets["failure_date"].dt.to_period("M").astype(str))
    drives = []
    for i, r in at.iterrows():
        d, day = int(r["disk_id"]), r["first_alarm_day"]
        known = ev.alarm_status(alarms, tickets, day, h)
        before = known[known["first_alarm_day"] < day]
        mine, others = before[before["disk_id"] == d], before[before["disk_id"] != d]
        me = fleet[fleet["disk_id"] == d]
        sc = ev.locked(x[x["disk_id"] == d], day)
        assert len(sc[sc["score"] > thr]) == 1, "alarm day must be the first day above the threshold"
        week = known[known["first_alarm_day"] > day - pd.Timedelta(days=7)]
        prof = ev.signal_profile(me, bands, day, days)
        score_by_day = {str(k.date()): round(float(v), 4) for k, v in zip(sc["ds"], sc["score"])}
        o = np.argsort(-np.abs(sv[i]))[:8]
        rec = {"disk_id": d, "as_of": str(day.date()), "score": round(float(r["score"]), 3), "threshold": round(thr, 3),
               "age_years": round(float(me.loc[me["ds"] == day, "r_9"].iloc[0]) / 8766, 1), "pattern": r["pattern"],
               "previous_alarms": [str(v.date()) for v in mine["first_alarm_day"]],
               "own_false": int((mine["status"] == "false").sum()),
               "similar": ev.count_status(others[others["pattern"] == r["pattern"]]),
               "record": ev.count_status(before), "alarms_same_day": int((week["first_alarm_day"] == day).sum()),
               "alarms_last_7": int(len(week)), "profile": prof,
               "fleet_missing_last_7": sum(v not in logged for v in pd.date_range(day - pd.Timedelta(days=6), day)),
               "peers": ev.peer_position(fleet, d, day, e["peer_age_hours"]),
               "unusual": [pretty(c) for c in ev.unusual_inputs(r, ranges)],
               "scores": [score_by_day.get(v) for v in prof["dates"]],
               "shap": [{"f": pretty(feats[j]), "v": None if pd.isna(r[feats[j]]) else float(f"{r[feats[j]]:.6g}"),
                         "s": round(float(sv[i][j]), 4)} for j in o],
               "shap_rest": round(float(sv[i].sum() - sv[i][o].sum()), 4),
               "failures_by_month": ev.locked(fm, day, "failure_date")["m"].value_counts().sort_index().tail(8).to_dict()}
        rec["for"], rec["against"] = ev.arguments(rec)
        drives.append(rec)

    # ---- outcomes: kept apart, shown only on request
    out = {}
    fd = tickets.set_index("disk_id")["failure_date"]
    for r in drives:
        k, day = fd.get(r["disk_id"]), pd.Timestamp(r["as_of"])
        ok = k is not None and 0 <= (k - day).days <= h
        out[f"{r['disk_id']}"] = {"correct": bool(ok), "text": f"Failed {k.date()} ({(k - day).days} day(s) later)" if ok
                                  else f"No failure ticket within {h} days"}
    return {"meta": {"model": model, "month": month, "train": b["period"]["train"], "valid": b["period"]["valid"],
                     "train_rows": b["train_rows"], "train_pos": b["train_pos"], "valid_stats": b["valid"],
                     "shap_base": round(base, 4), "signals": ev.SIGNALS, "patterns": ev.PATTERNS,
                     "not_available": ev.NOT_AVAILABLE, "horizon": h},
            "drives": drives, "outcomes": out}


def main() -> None:
    cfg = load_config()
    data = build(cfg)
    e = cfg["evidence"]
    out = ROOT / cfg["paths"]["reports"] / "evidence"
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    page = (ROOT / "src" / "evidence_page.html").read_text(encoding="utf-8").replace("__DATA__", text)
    path = out / f"{e['model']}_{e['month']}.html"
    path.write_text(page, encoding="utf-8")
    d = pd.DataFrame([{"pattern": r["pattern"], "repeat": bool(r["previous_alarms"]),
                       "correct": data["outcomes"][str(r["disk_id"])]["correct"]} for r in data["drives"]])
    print(d.groupby("pattern")["correct"].agg(["size", "sum"]), "\n", d.groupby("repeat")["correct"].agg(["size", "sum"]))
    print(f"{len(d)} alarms, {int(d['correct'].sum())} correct -> {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
