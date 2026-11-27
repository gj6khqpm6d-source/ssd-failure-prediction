"""One-command monthly pipeline (innovation 3):

    python run.py --month 2019-11                  # all 6 drive models
    python run.py --month 2019-11 --models MB1 MC1 # a subset
    python run.py --month 2019-11 --retrain        # ignore cached models in models/<month>/

What it does (each step reuses the Week 1-3 modules):
  0. prerequisites  converted SMART parquet, failure tickets, EDA column table, per-model feature
                    tables - built only if missing (first run on a new machine takes ~1-2 h)
  1. train          per drive model: Random Forest + WEFR top-30 on data BEFORE the month,
                    ALARM / WATCH thresholds from validation              -> src/score.py
  2. score          every drive in the fleet, every day of the month        -> src/score.py
  3. explain        SHAP top reasons for each flagged drive                 -> src/score.py
  4. backfill       if the 30 days after the month are in the data: exact precision / recall
  5. report         reports/monthly/<month>/report.html + CSVs              -> src/report.py

Outputs in reports/monthly/<month>/:
  alerts.csv          flagged drives (level, first alert day, max score, reasons) - the work list
  scored_drives.csv   every scored drive with its max score and level
  backfill.csv        flagged + failing drives with the real outcome (only if known)
  summary.json        thresholds, validation promise, backfill metrics per drive model
  report.html         the readable report (self-contained)
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd

from src.config import ROOT, load_config


def prerequisites(cfg: dict, models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build whatever earlier stage output is missing; return (failure tickets, EDA missing table)."""
    interim, processed, rep = (ROOT / cfg["paths"][k] for k in ("interim", "processed", "reports"))
    smart = interim / "smart"
    if not (smart / "_converted_days.txt").exists():
        from src.load import convert_smart
        print("[0] converting SMART zips -> parquet (one-off, ~1 h)", flush=True)
        convert_smart(ROOT / cfg["paths"]["raw"], cfg["data"]["smart_zips"], smart)
    if not (interim / "failures.parquet").exists():
        from src.load import load_failures
        load_failures(ROOT / cfg["paths"]["raw"], cfg["data"]["failure_zip"]).to_parquet(interim / "failures.parquet", index=False)
    failures = pd.read_parquet(interim / "failures.parquet")
    miss_path = rep / "eda" / "column_missing_by_model.csv"
    if not miss_path.exists():
        from src.eda import run_eda
        print("[0] EDA column table missing -> running EDA", flush=True)
        run_eda(smart, failures, rep / "eda", cfg["label"]["horizon_days"])
    missing = pd.read_csv(miss_path, index_col=0)
    for m in models:
        path = processed / f"features_{m}.parquet"
        if not path.exists():
            from src.train import build_model_table
            print(f"[0] {m}: building training feature table (one-off)", flush=True)
            processed.mkdir(parents=True, exist_ok=True)
            build_model_table(m, cfg, failures, missing, smart, interim).to_parquet(path, index=False)
    return failures, missing


def check_month(month: str, cfg: dict) -> None:
    try:
        t0 = pd.Period(month, freq="M")
    except ValueError:
        raise SystemExit(f"--month must look like YYYY-MM, got {month!r}")
    first = pd.Period(pd.Timestamp(cfg["split"]["data_start"]) + pd.DateOffset(months=5), freq="M")
    last = pd.Period(cfg["split"]["data_end"], freq="M")
    if not first <= t0 <= last:
        raise SystemExit(f"--month must be between {first} and {last} (need ~5 months of history to train)")
    if t0 < pd.Period(cfg["sample"]["full_days_from"], freq="M") + 2:
        print(f"note: validation for {month} falls before {cfg['sample']['full_days_from']}, where healthy "
              "days are sub-sampled - thresholds are less reliable", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score the SSD fleet for one month and write the report")
    ap.add_argument("--month", required=True, help="month to score, YYYY-MM (2018-06 .. 2019-12)")
    ap.add_argument("--models", nargs="*", help="drive models (default: all)")
    ap.add_argument("--retrain", action="store_true", help="retrain even if a cached model exists")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    check_month(args.month, cfg)
    models = args.models or ["MA1", "MA2", "MB1", "MB2", "MC1", "MC2"]

    from src import score
    from src.report import build_report

    t_start = time.time()
    failures, missing = prerequisites(cfg, models)
    out = ROOT / cfg["paths"]["reports"] / "monthly" / args.month
    out.mkdir(parents=True, exist_ok=True)
    smart = ROOT / cfg["paths"]["interim"] / "smart"

    results = []
    for m in models:
        t = time.time()
        print(f"[1] {m}: training on data before {args.month}", flush=True)
        table = pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"features_{m}.parquet")
        try:
            bundle = score.train_for_month(m, args.month, table, cfg, retrain=args.retrain)
        except ValueError as e:
            print(f"    skipped: {e}", flush=True)
            continue
        del table
        print(f"[2] {m}: scoring the fleet (ALARM thr {bundle['alarm_threshold']:.3f}, "
              f"WATCH thr {bundle['watch_threshold']:.3f})", flush=True)
        scores, cand = score.score_fleet(bundle, cfg, failures, missing, smart, verbose=False)
        drives = score.drive_table(scores, bundle)
        print(f"[3] {m}: explaining {int((drives['level'] != '').sum())} flagged drives", flush=True)
        why = score.reasons(bundle, drives, cand, cfg)
        bf = score.backfill(scores, bundle, cfg)
        if bf:   # outcome per drive, ONLY for the evaluation outputs (unknown at alert time)
            fd = scores.dropna(subset=["failure_date"]).groupby("disk_id")["failure_date"].first()
            drives["failure_date"] = drives["disk_id"].map(fd)
        results.append({"model": m, "bundle": bundle, "drives": drives, "reasons": why, "backfill": bf})
        a = (drives["level"] == "ALARM").sum()
        msg = f"    {m}: {len(drives):,} drives, {a} ALARM, {(drives['level'] == 'WATCH').sum()} WATCH"
        if bf:
            msg += (f" | backfill: {bf['failing_drives']} failing, ALARM precision {bf['alarm']['precision']:.0%} "
                    f"recall {bf['alarm']['recall']:.0%}")
        print(msg + f" ({time.time() - t:.0f}s)", flush=True)
    if not results:
        raise SystemExit("no drive model could be scored")

    # ---- outputs
    alerts = pd.concat([r["drives"][r["drives"]["level"] != ""].merge(r["reasons"], on="disk_id", how="left")
                        for r in results], ignore_index=True)
    deploy_cols = ["model", "disk_id", "level", "first_alert_day", "first_alarm_day", "first_watch_day",
                   "max_score", "max_score_day", "days_scored", "reasons"]
    alerts[deploy_cols].to_csv(out / "alerts.csv", index=False)
    pd.concat([r["drives"] for r in results])[["model", "disk_id", "days_scored", "max_score", "max_score_day", "level"]] \
        .to_csv(out / "scored_drives.csv", index=False)
    if any(r["backfill"] for r in results):
        bf_rows = pd.concat([r["drives"][(r["drives"]["level"] != "") | r["drives"]["failure_date"].notna()]
                             for r in results if r["backfill"]], ignore_index=True)
        bf_rows["days_alert_to_failure"] = (bf_rows["failure_date"] - bf_rows["first_alert_day"]).dt.days
        bf_rows.to_csv(out / "backfill.csv", index=False)
    summary = [{"model": r["model"], "alarm_threshold": r["bundle"]["alarm_threshold"],
                "watch_threshold": r["bundle"]["watch_threshold"], "periods": r["bundle"]["period"],
                "features": r["bundle"]["features"], "validation": r["bundle"]["valid"],
                "drives_scored": len(r["drives"]),
                "alarms": int((r["drives"]["level"] == "ALARM").sum()),
                "watch": int((r["drives"]["level"] == "WATCH").sum()),
                "backfill": None if not r["backfill"] else
                {k: ({kk: vv for kk, vv in v.items() if kk != "lead_days"} if isinstance(v, dict) else v)
                 for k, v in r["backfill"].items()}} for r in results]
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str).replace("Infinity", "null"),
                                      encoding="utf-8")
    build_report(args.month, results, cfg, out / "report.html", time.time() - t_start)
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min -> {out / 'report.html'}")


if __name__ == "__main__":
    main()
