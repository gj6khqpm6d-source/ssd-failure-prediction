"""Week-1 EDA: describe the converted data before modelling anything.

    python -m src.eda          (after python -m src.load)

Answers the CLAUDE.md checklist - files, columns, row counts, date ranges, drives per model,
failure counts, missing-value patterns - plus three questions that decide the whole design:
  * How many failed drives actually have SMART logs shortly before they fail?
    (If the logs stop weeks before failure, a 30-day-ahead label has little to learn from.)
  * How big is the gap between a failed drive's LAST log and its failure?
  * How imbalanced is the problem per drive model (positive rows / all rows)?
Streams one day-file at a time, so it runs in a few GB of RAM even on the full 2-year dataset.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.label import first_failures


def scan_model(model_dir: Path, failed_ids: set) -> dict:
    """One pass over a model's day-files: rows, drives, per-drive coverage, per-column missingness,
    plus the exact log dates of FAILED drives (few of them, so cheap to keep)."""
    files = sorted(model_dir.glob("*.parquet"))
    first = last = ndays = None  # per-drive Series, updated with vectorized index alignment
    nonnull, colmin, colmax = None, None, None
    daily, rows, failed_logs = [], 0, []
    for fp in files:
        df = pd.read_parquet(fp)
        day = df["ds"].iloc[0]
        rows += len(df)
        ids = pd.Index(df["disk_id"].unique())
        daily.append((day, len(ids)))
        failed_logs.append(pd.DataFrame({"disk_id": ids[ids.isin(failed_ids)], "ds": day}))
        seen = pd.Series(day, index=ids)
        if first is None:
            first, last, ndays = seen, seen, pd.Series(1, index=ids)
        else:
            first = first.combine_first(seen)       # keep earliest
            last = seen.combine_first(last)         # overwrite with today
            ndays = ndays.add(pd.Series(1, index=ids), fill_value=0)
        smart = df.drop(columns=["disk_id", "ds"])
        nn, mn, mx = smart.notna().sum(), smart.min(), smart.max()
        nonnull = nn if nonnull is None else nonnull.add(nn, fill_value=0)
        colmin = mn if colmin is None else np.fmin(colmin, mn.reindex(colmin.index))
        colmax = mx if colmax is None else np.fmax(colmax, mx.reindex(colmax.index))
    drives = pd.DataFrame({"first_seen": first, "last_seen": last, "days_logged": ndays})
    drives.index.name = "disk_id"
    span = (drives["last_seen"] - drives["first_seen"]).dt.days + 1
    drives["coverage"] = drives["days_logged"] / span  # 1.0 = no missing days
    cols = pd.DataFrame({"missing_frac": 1 - nonnull / rows, "min": colmin, "max": colmax})
    cols["constant"] = cols["min"] == cols["max"]
    return {"rows": rows, "days": len(files), "drives": drives, "columns": cols,
            "daily": pd.DataFrame(daily, columns=["ds", "drives"]),
            "failed_logs": pd.concat(failed_logs, ignore_index=True)}


def failure_view(failed_logs: pd.DataFrame, fails: pd.DataFrame, horizon: int) -> dict:
    """How well SMART logs cover the run-up to each failure (exact, per failed drive)."""
    j = failed_logs.merge(fails[["disk_id", "failure_time"]], on="disk_id")
    j["dtf"] = (j["failure_time"].dt.normalize() - j["ds"]).dt.days  # days to failure per log
    before = j[j["dtf"] >= 0]
    per_drive = before.groupby("disk_id")["dtf"]
    gap = per_drive.min()                                       # last log on/before failure
    in_window = before[before["dtf"] <= horizon].groupby("disk_id").size()
    return {
        "failed_drives": int(len(fails)),
        "with_any_smart": int(j["disk_id"].nunique()),
        "logged_within_horizon_before_failure": int(len(in_window)),
        "positive_rows": int(in_window.sum()),                  # = label-1 rows after labelling
        "drives_with_logs_after_failure": int(j.loc[j["dtf"] < 0, "disk_id"].nunique()),
        "gap_last_log_to_failure_days_median": float(gap.median()) if len(gap) else None,
        "gap_last_log_to_failure_days_p90": float(gap.quantile(0.9)) if len(gap) else None,
    }


def run_eda(smart_dir: Path, failures: pd.DataFrame, out_dir: Path, horizon: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    fails = first_failures(failures)
    summary, col_tables, daily_tables, per_model_rows = {}, [], [], []
    for model_dir in sorted(p for p in smart_dir.glob("model=*") if p.is_dir()):
        model = model_dir.name.split("=", 1)[1]
        fm = fails[fails["model"] == model]
        s = scan_model(model_dir, set(fm["disk_id"]))
        dr = s["drives"]
        fv = failure_view(s["failed_logs"], fm, horizon)
        row = {
            "model": model, "rows": s["rows"], "days": s["days"],
            "date_from": str(dr["first_seen"].min().date()), "date_to": str(dr["last_seen"].max().date()),
            "drives": len(dr), "drives_per_day_median": int(s["daily"]["drives"].median()),
            "day_coverage_median": round(float(dr["coverage"].median()), 3),
            **fv,
            "failure_rate_pct": round(100 * fv["failed_drives"] / max(len(dr), 1), 3),
            "positive_row_share_pct": round(100 * fv["positive_rows"] / max(s["rows"], 1), 3),
            "columns_all_missing": int((s["columns"]["missing_frac"] == 1).sum()),
            "columns_constant": int(s["columns"]["constant"].sum()),
        }
        per_model_rows.append(row)
        col_tables.append(s["columns"]["missing_frac"].rename(model))
        daily_tables.append(s["daily"].assign(model=model))
        summary[model] = row

    models = pd.DataFrame(per_model_rows)
    missing = pd.concat(col_tables, axis=1).sort_index(key=lambda i: i.str.extract(r"(\d+)")[0].astype(float))
    missing.round(4).to_csv(out_dir / "column_missing_by_model.csv")
    pd.concat(daily_tables).to_csv(out_dir / "daily_drive_counts.csv", index=False)
    models.to_csv(out_dir / "per_model_summary.csv", index=False)

    fails_m = fails.assign(month=fails["failure_time"].dt.to_period("M").astype(str))
    by_month = fails_m.pivot_table(index="month", columns="model", values="disk_id", aggfunc="count", fill_value=0)
    by_month.to_csv(out_dir / "failures_by_month.csv")
    orphan = int(len(fails) - models["with_any_smart"].sum()) if len(models) else len(fails)
    totals = {
        "models": int(len(models)), "rows": int(models["rows"].sum()), "drives": int(models["drives"].sum()),
        "failed_drives_in_tickets": int(len(fails)), "failure_tickets_raw": int(len(failures)),
        "failed_drives_without_smart": orphan, "horizon_days": horizon,
    }
    (out_dir / "eda_summary.json").write_text(json.dumps({"totals": totals, "per_model": summary}, indent=2, default=str), encoding="utf-8")
    return {"totals": totals, "per_model": models, "missing": missing, "by_month": by_month}


def main() -> None:
    cfg = load_config()
    interim = ROOT / cfg["paths"]["interim"]
    failures = pd.read_parquet(interim / "failures.parquet")
    res = run_eda(interim / "smart", failures, ROOT / cfg["paths"]["reports"] / "eda", cfg["label"]["horizon_days"])
    pd.set_option("display.width", 200)
    print(json.dumps(res["totals"], indent=2))
    print(res["per_model"].T.to_string())
    m = res["missing"]
    print(f"\nColumns: {len(m)} SMART columns; fully-missing per model:\n{(m == 1).sum().to_string()}")


if __name__ == "__main__":
    main()
