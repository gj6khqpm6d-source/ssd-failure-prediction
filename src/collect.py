"""Collect everything the monthly alarm report may say, for one drive model and month.

    python -m src.collect --model MB1 --month 2019-11   ->  reports/alarm_reports/MB1_2019-11/evidence.json

The report is written as if on the LAST DAY of the month (`as_of`). Every item has an id, a ready-made text,
a source, and `later`: True means it was learned after as_of and may appear only in the appendix.
The agent writes words around the ids; it never types a number itself (src/render_report.py enforces this).
"""
import argparse
import json
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from src import evidence as ev
from src import report_charts
from src.config import ROOT, load_config
from src.evidence_page import load_alarms, shap_rows
from src.explain import pretty
from src.features import build_features
from src.label import first_failures
from src.load import read_smart
from src.score import base_columns
from src.train import period_for_month


def md_table(head: list[str], rows: list[list]) -> str:
    def cell(x):
        return str(x).replace("|", "/")
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                      *("| " + " | ".join(map(cell, r)) + " |" for r in rows)])


def separation(x: pd.Series, y: pd.Series, seed: int, n_boot: int = 1000) -> dict | None:
    """How well one factor separates correct from false alarms: AUC (0.5 = not at all) with a 90%
    bootstrap interval. Needs at least 10 alarms of each kind with a value."""
    ok = x.notna()
    x, y = x[ok].to_numpy(dtype=float), y[ok].to_numpy(dtype=bool)
    if min(y.sum(), (~y).sum()) < 10:
        return None
    rng, boot = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boot.append(roc_auc_score(y[i], x[i]))
    auc, lo, hi = roc_auc_score(y, x), *np.quantile(boot, [0.05, 0.95])
    strength = "none shown" if lo <= 0.5 <= hi else ("strong" if max(auc, 1 - auc) >= 0.8 else
                                                     "moderate" if max(auc, 1 - auc) >= 0.65 else "weak")
    return {"n": int(len(y)), "auc": float(auc), "lo": float(lo), "hi": float(hi), "strength": strength,
            "direction": "higher in real alarms" if auc > 0.5 else "lower in real alarms"}


def factor_values(alarms: pd.DataFrame, smart: pd.DataFrame, max_fill: int) -> pd.DataFrame:
    """Measured factors of every alarm on its own alarm day (time-locked)."""
    by, seen, rows = {k: g for k, g in smart.groupby("disk_id")}, Counter(), []
    for d, day in zip(alarms["disk_id"], alarms["first_alarm_day"]):
        s = ev.locked(by[d], day)
        s = s[s["ds"] >= day - pd.Timedelta(days=40)]
        last = s[s["ds"] == day].iloc[0]
        p = ev.block_pattern(s, day, max_fill)
        rows.append({"pattern": p, "block_jump": np.nan if p == "unknown" else float(p == "jump"),
                     "repeat": float(seen[d] > 0), "uncorrectable": last["r_187"], "crc": last["r_199"],
                     "wear": last["r_177"], "age": last["r_9"] / 8766, "temperature": last["r_190"],
                     "workload": s["writes"].tail(7).mean(),
                     "missing_logs": 7 - int((s["ds"] > day - pd.Timedelta(days=7)).sum())})
        seen[d] += 1
    return pd.concat([alarms.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def collect(model: str, month: str, cfg: dict, out) -> dict:
    if model != "MB1":
        raise SystemExit("Signals are defined for MB1 only (src/evidence.py SIGNALS); other models need their own list.")
    h, fill, e = cfg["label"]["horizon_days"], cfg["clean"]["max_gap_fill_days"], cfg["evidence"]
    t0 = pd.Timestamp(month + "-01")
    as_of = t0 + pd.offsets.MonthEnd(0)
    earlier = [m for m in e["earlier_months"] if m < month]
    rel = f"reports/monthly/{month}"
    monthly, smart_dir = ROOT / "reports" / "monthly", ROOT / cfg["paths"]["interim"] / "smart"
    summ = {m: next(x for x in json.loads((monthly / m / "summary.json").read_text(encoding="utf-8"))
                    if x["model"] == model) for m in [*earlier, month]}
    b = joblib.load(ROOT / cfg["paths"]["models"] / month / f"{model}.joblib")
    f = pd.read_parquet(ROOT / cfg["paths"]["interim"] / "failures.parquet")
    f = first_failures(f[f["model"] == model])
    tickets = f.assign(failure_date=f["failure_time"].dt.normalize())[["disk_id", "failure_date"]]
    alarms = load_alarms(monthly, [*earlier, month], model)
    start = alarms["first_alarm_day"].min() - pd.Timedelta(days=42)
    smart = ev.add_writes(read_smart(smart_dir, models=[model], columns=ev.RAW, disk_ids=alarms["disk_id"].unique(),
                                     start=str(start.date()), end=str(as_of.date())))
    al = factor_values(alarms, smart, fill)
    al["status"] = ev.alarm_status(al, tickets, as_of, h)["status"]
    cur, judged = al[al["month"] == month], al[al["status"] != "pending"]
    was = set(al.loc[al["month"].isin(earlier), "disk_id"])
    new = cur[~cur["disk_id"].isin(was)]
    known = ev.locked(tickets, as_of, "failure_date")
    ticketed = cur["disk_id"].map(known.set_index("disk_id")["failure_date"])

    facts, tables = {}, {}
    (out / "charts").mkdir(parents=True, exist_ok=True)

    def fact(i, text, source, required=False, later=False):
        facts[i] = {"text": str(text), "source": source, "required": required, "later": later}

    def table(i, md, source, required=False, later=False):
        tables[i] = {"md": md, "source": source, "required": required, "later": later}

    def share(s, n):
        return f"{s} of {n} ({s / n:.0%})" if n else "none"

    # ---- what was flagged
    fact("as_of", as_of.date(), "report date")
    fact("drives_scored", f"{summ[month]['drives_scored']:,}", f"{rel}/summary.json", True)
    fact("alarms", len(cur), f"{rel}/alerts.csv", True)
    fact("alarms_new", len(new), f"{rel}/alerts.csv compared with {', '.join(earlier)}", True)
    fact("alarms_continuing", len(cur) - len(new), f"{rel}/alerts.csv compared with {', '.join(earlier)}", True)
    fact("alarms_first_day", int((cur["first_alarm_day"] == t0).sum()), f"{rel}/alerts.csv", True)
    fact("watch", summ[month]["watch"], f"{rel}/summary.json")
    fact("ticketed", int(ticketed.notna().sum()), "data/interim/failures.parquet (tickets up to the report date)", True)

    # ---- data quality
    logged = {pd.Timestamp(p.stem) for p in (smart_dir / f"model={model}").glob(f"{month.replace('-', '')}*.parquet")}
    gaps = [d for d in pd.date_range(t0, as_of) if d not in logged]
    fact("missing_days", f"{len(gaps)} ({', '.join(str(g.date()) for g in gaps)})" if gaps else "0",
         "data/interim/smart", True)
    fact("gap_fill", cfg["clean"]["max_gap_fill_days"], "configs/default.yaml clean.max_gap_fill_days")

    # ---- signal profile
    report_charts.alarms_per_day(cur, pd.date_range(t0, as_of), gaps, out / "charts" / "alarms.png")
    table("chart_alarms", "![Alarms per day by block-counter pattern](charts/alarms.png)", f"{rel}/alerts.csv + SMART data", True)
    rows = []
    for k, name in ev.PATTERNS.items():
        c, j = cur[cur["pattern"] == k], judged[judged["pattern"] == k]
        if len(c) or len(j):
            rows.append([name, len(c), share(int((j["status"] == "correct").sum()), len(j)) if len(j) else "none judged"])
    table("patterns", md_table([f"Block-counter pattern on the alarm day", f"Alarms in {month}",
                                f"Earlier judged alarms followed by failure within {h} days"], rows),
          "SMART data + failure tickets up to the report date (src/collect.py)", True)
    for k in ("jump", "flat"):
        j = judged[judged["pattern"] == k]
        fact(f"{k}_now", int((cur["pattern"] == k).sum()), "SMART data (src/evidence.py block_pattern)", True)
        fact(f"{k}_judged", share(int((j["status"] == "correct").sum()), len(j)), "SMART data + failure tickets", True)

    # ---- key factors
    fy = yaml.safe_load((ROOT / "configs" / "factors.yaml").read_text(encoding="utf-8"))
    y, rows, missing, key, ranked = judged["status"] == "correct", [], [], [], []
    for q in fy["factors"]:
        if q["measure"] is None:
            missing.append([q["name"], fy["decisions"][q["decision"]], q["why"], q["source"]])
            continue
        s = separation(judged[q["measure"]], y, cfg["seed"])
        v = cur[q["measure"]].dropna()
        val = (f"{v.mean():.0%} of alarms" if q["measure"] in ("block_jump", "repeat")
               else f"median {v.median():.3g} (range {v.min():.3g} to {v.max():.3g})")
        rows.append((-abs(s["auc"] - 0.5) if s else 0,
                     [q["name"], fy["decisions"][q["decision"]], val,
                      f"{s['strength']}; {s['auc']:.2f} ({s['lo']:.2f} to {s['hi']:.2f}), {s['direction']}" if s and s["strength"] != "none shown"
                      else f"none shown; {s['auc']:.2f} ({s['lo']:.2f} to {s['hi']:.2f})" if s else "too few judged alarms",
                      q["why"], q["source"]]))
        if s:
            ranked.append({"name": q["name"], **s})
        if s and s["strength"] in ("strong", "moderate"):
            key.append((-abs(s["auc"] - 0.5), f"{q['name']} ({s['strength']})"))
    table("factors", md_table(["Factor", "Decision it affects", f"This month's alarms",
                               "Separates real from false alarms? (AUC, 90% interval)", "Why it matters", "Source"],
                              [r for _, r in sorted(rows, key=lambda t: t[0])]),
          "configs/factors.yaml + judged earlier alarms (src/collect.py separation)", True)
    table("factors_missing", md_table(["Factor not in our data", "Decision it affects", "Why it matters", "Source"], missing),
          "configs/factors.yaml", True)
    if ranked:
        report_charts.factor_ranking(ranked, out / "charts" / "factors.png")
        table("chart_factors", "![Factors ranked by separation](charts/factors.png)", "judged earlier alarms (src/collect.py separation)", True)
    fact("key_factors", "; ".join(t for _, t in sorted(key)) or "none", "judged earlier alarms (src/collect.py separation)", True)
    fact("judged_n", len(judged), "alarms at least the label horizon old on the report date", True)
    fact("factors_tested", len(rows), "configs/factors.yaml", True)

    # ---- training process
    p = b["period"]
    fact("train_period", f"{p['train'][0]} to {p['train'][1]} (end not included)", f"models/{month}/{model}.joblib", True)
    fact("valid_period", f"{p['valid'][0]} to {p['valid'][1]} (end not included)", f"models/{month}/{model}.joblib", True)
    fact("train_rows", f"{b['train_rows']:,} rows, {b['train_pos']:,} positive", f"models/{month}/{model}.joblib", True)
    fact("algorithm", b["algorithm"].replace("_", " "), f"models/{month}/{model}.joblib", True)
    fact("n_features", len(b["features"]), f"models/{month}/{model}.joblib", True)
    fact("model_age_days", (t0 - pd.Timestamp(p["train"][1])).days, f"models/{month}/{model}.joblib", True)
    fact("threshold", f"{b['alarm_threshold']:.3f}", f"models/{month}/{model}.joblib", True)
    fact("horizon", f"{h} days", "configs/default.yaml label.horizon_days", True)
    fact("valid_precision", f"{b['valid']['alarm_precision']:.0%}", f"models/{month}/{model}.joblib (sampled)", True)
    fact("valid_recall", f"{b['valid']['alarm_recall']:.0%}", f"models/{month}/{model}.joblib (sampled)")
    fact("downsampling", f"{cfg['train']['healthy_to_failed_ratio']}:1", "configs/default.yaml train", True)

    # ---- model output
    raw, norm = base_columns(b["features"])
    look = max(cfg["features"]["diff_windows"]) + fill + 1
    df = read_smart(smart_dir, models=[model], columns=raw + norm, disk_ids=cur["disk_id"].to_numpy(),
                    start=str((t0 - pd.Timedelta(days=look)).date()), end=str(as_of.date()))
    x = build_features(df, raw, norm, cfg["features"]["diff_windows"], cfg["features"]["rolling_max_window"], fill)
    at = cur.merge(x, left_on=["disk_id", "first_alarm_day"], right_on=["disk_id", "ds"], validate="1:1")
    at["score"] = b["estimator"].predict_proba(at[b["features"]])[:, 1]
    if len(at) != len(cur) or not (at["score"] > b["alarm_threshold"]).all():
        raise SystemExit("recomputed scores do not reproduce the alarms")
    sv, base = shap_rows(b["estimator"], at[b["features"]])
    order = np.argsort(-np.abs(sv).mean(axis=0))[:8]
    table("shap", md_table(["Model input", "Mean effect on score", "Raises the score in"],
                           [[pretty(b["features"][j]), f"{sv[:, j].mean():+.3f}", f"{(sv[:, j] > 0).mean():.0%} of alarms"] for j in order]),
          f"models/{month}/{model}.joblib (SHAP on alarm days)", True)
    fact("score_range", f"{at['score'].min():.2f} to {at['score'].max():.2f}, median {at['score'].median():.2f}",
         "scores recomputed on alarm days", True)
    fact("shap_base", f"{base:.3f}", "SHAP base value")
    cols = ["Drive", "Alarm day", "Score", "Pattern", "Earlier alarms", "Age (years)", "Temperature", "Missing logs, last 7 days"]
    prev = Counter(al.loc[al["month"].isin(earlier), "disk_id"])
    live = at[~at["disk_id"].isin(cur.loc[ticketed.notna().to_numpy(), "disk_id"])]
    fact("alarms_open", len(live), "alerts.csv minus drives already ticketed by the report date", True)

    def drive_rows(d):
        return [[int(r.disk_id), str(r.first_alarm_day.date()), f"{r.score:.2f}", ev.PATTERNS[r.pattern], prev[r.disk_id],
                 f"{r.age:.1f}", f"{r.temperature:.0f}", r.missing_logs] for r in d.itertuples()]
    fresh = live[live["pattern"] != "flat"].sort_values(["first_alarm_day", "score"], ascending=False)
    flat = live[live["pattern"] == "flat"].sort_values(["first_alarm_day", "score"], ascending=False)
    src = f"{rel}/alerts.csv + SMART data"
    table("open_changed", md_table(cols, drive_rows(fresh)) if len(fresh) else "None.", src, True)
    table("open_flat", md_table(cols, drive_rows(flat)) if len(flat) else "None.", src, True)
    fact("open_changed_n", len(fresh), src, True)
    fact("open_flat_n", len(flat), src, True)

    # ---- track record known on the report date
    jc = int((judged["status"] == "correct").sum())
    fact("record", share(jc, len(judged)), "alarms judged by the report date", True)
    fact("pending", int((al["status"] == "pending").sum()), "alarms younger than the label horizon", True)
    m = known["failure_date"].dt.to_period("M").astype(str).value_counts().sort_index().tail(6)
    table("tickets", md_table(["Month", "Failure tickets"], [[k, v] for k, v in m.items()]), "data/interim/failures.parquet", True)

    report_charts.tickets_per_month(m, out / "charts" / "tickets.png")
    table("chart_tickets", "![Failure tickets per month](charts/tickets.png)", "data/interim/failures.parquet", True)

    # ---- automatic cross-checks between sources
    pp = {k: [str(d.date()) for d in v] for k, v in period_for_month(month, cfg).items() if k != "month"}
    checks = [
        ("Alarm count: alerts.csv against summary.json", len(cur), summ[month]["alarms"], len(cur) == summ[month]["alarms"]),
        ("Threshold: model file against summary.json", f"{b['alarm_threshold']:.4f}", f"{summ[month]['alarm_threshold']:.4f}",
         abs(b["alarm_threshold"] - summ[month]["alarm_threshold"]) < 1e-9),
        ("Training and validation dates: model file against config", f"{p['train']} {p['valid']}",
         f"{pp['train']} {pp['valid']}", p == pp),
        ("Number of features: model file against config", len(b["features"]), cfg["select"]["top_k"],
         len(b["features"]) == cfg["select"]["top_k"]),
        ("Validation precision within 10 points of judged earlier alarms (other months' models)", f"{b['valid']['alarm_precision']:.0%}",
         f"{jc / len(judged):.0%}" if len(judged) else "none", bool(len(judged)) and abs(b["valid"]["alarm_precision"] - jc / len(judged)) <= 0.10),
        ("Alarms counted per month against unique drives", len(al), al["disk_id"].nunique(), len(al) == al["disk_id"].nunique()),
    ]
    table("checks", md_table(["Check", "First value", "Second value", "Agree?"],
                             [[c, v1, v2, "yes" if ok else "**NO**"] for c, v1, v2, ok in checks]), "src/collect.py", True)
    fact("checks_failed", sum(not c[3] for c in checks), "src/collect.py", True)

    # ---- learned later: appendix only
    bf = summ[month].get("backfill")
    if bf:
        fact("later_precision", share(bf["alarm"]["tp"], bf["alarm"]["tp"] + bf["alarm"]["fp"]), f"{rel}/summary.json backfill", False, True)
        fact("later_recall", share(bf["alarm"]["tp"], bf["failing_drives"]), f"{rel}/summary.json backfill", False, True)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    table("limitations", readme.split("## 7. Limitations\n")[1].split("\n## ")[0].strip(), "README.md section 7", True, True)
    modes = next(q for q in json.loads((ROOT / "reports/week3/failure_modes_summary.json").read_text(encoding="utf-8")) if q["model"] == model)
    table("modes", md_table(["Failure mode", "Drives", "Top SHAP signals"],
                            [[c["cluster"], c["drives"], "; ".join(t[0] for t in c["top_features"][:3])] for c in modes["clusters"]]),
          "reports/week3/failure_modes_summary.json (fit on the whole period)", False, True)
    return {"model": model, "month": month, "as_of": str(as_of.date()), "facts": facts, "tables": tables}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="MB1")
    ap.add_argument("--month", default="2019-11")
    a = ap.parse_args()
    out = ROOT / "reports" / "alarm_reports" / f"{a.model}_{a.month}"
    d = collect(a.model, a.month, load_config(), out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evidence.json").write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(d['facts'])} facts, {len(d['tables'])} tables -> {out / 'evidence.json'}")


if __name__ == "__main__":
    main()
