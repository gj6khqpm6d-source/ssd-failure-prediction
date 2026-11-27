"""Experiment: do the WEFR paper's window statistics raise drive-level precision?   (Week 4 residual)

    python -m src.experiment_window --models MB2 MC2 MB1

The paper (DSN'21 Sec. IV) describes each SMART attribute by 3- and 7-day window statistics: mean, std,
min, max, range and a weighted moving average (WMA, recent days count more). Our main features are
1/7/30-day changes and the 7-day max jump. Here we ADD the paper's statistics for the NAND error
counters (reallocated sectors, program/erase fails, uncorrectable / pending / offline errors, ...)
and compare, with everything else fixed:
  baseline   current features            -> WEFR top-30 -> Random Forest
  +windows   current + window statistics  -> WEFR top-30 -> Random Forest
Protocol = Week 2 (Sep/Oct/Nov 2019, retrain per month, held-out healthy drives for validation and
test, threshold chosen on validation). Output: reports/week2/experiment_window.csv

Why only error counters: they carry the failure signal (Week 2 visibility analysis), and 6 statistics x
2 windows for EVERY attribute would not fit in memory (~4M rows per drive model).
"""
import argparse

import numpy as np
import pandas as pd

from src.clean import usable_columns
from src.config import ROOT, load_config
from src.evaluate import DriveCurve, best_f05_threshold, threshold_for_precision
from src.feature_select import wefr_rank
from src.features import regular_grid
from src.figures_week2 import ERROR_ATTRS
from src.load import read_smart
from src.train import (assign_pools, downsample_train, eval_rows, in_period, make_models, monthly_periods,
                       train_rows)


def window_stats(df: pd.DataFrame, cols: list[str], windows=(3, 7), max_fill: int = 5) -> pd.DataFrame:
    """Paper-style window statistics on the calendar-day grid; one row per original log."""
    full = regular_grid(df.sort_values(["disk_id", "ds"]), cols, max_fill)
    g = full.groupby("disk_id", sort=False)
    parts = [full[["disk_id", "ds", "_obs"]]]
    for w in windows:
        r = g[cols].rolling(w, min_periods=1)
        st = {s: getattr(r, s)().reset_index(level=0, drop=True).sort_index() for s in ("mean", "std", "min", "max")}
        st["range"] = st["max"] - st["min"]
        # WMA: weights w, w-1, ..., 1 for today, yesterday, ...
        num = sum((w - k) * g[cols].shift(k) for k in range(w))
        den = sum((w - k) * g[cols].shift(k).notna() for k in range(w))
        st["wma"] = num / den.replace(0, np.nan)
        for s, x in st.items():
            parts.append(x.astype("float32").add_suffix(f"_w{s}{w}"))   # "_w": r_5_max7 already = max 1-day jump
    out = pd.concat(parts, axis=1)
    return out[out["_obs"]].drop(columns="_obs").reset_index(drop=True)


def add_window_features(t: pd.DataFrame, model: str, cfg: dict, missing: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    raw, _ = usable_columns(missing, model, cfg["clean"]["max_missing_frac"])
    cols = [c for c in raw if c.split("_")[1] in ERROR_ATTRS]
    smart = ROOT / cfg["paths"]["interim"] / "smart"
    drives = np.sort(t["disk_id"].unique())
    out = []
    for i in range(0, len(drives), 3000):
        df = read_smart(smart, models=[model], columns=cols, disk_ids=drives[i:i + 3000])
        w = window_stats(df, cols, max_fill=cfg["clean"]["max_gap_fill_days"])
        keys = t.loc[t["disk_id"].isin(drives[i:i + 3000]), ["disk_id", "ds"]]
        out.append(keys.merge(w, on=["disk_id", "ds"], how="left"))
        print(f"    {model}: window stats {min(i + 3000, len(drives)):,}/{len(drives):,} drives", flush=True)
    w = pd.concat(out, ignore_index=True)
    new = [c for c in w.columns if c not in ("disk_id", "ds")]
    return t.merge(w, on=["disk_id", "ds"], how="left"), new


def run(model: str, cfg: dict, missing: pd.DataFrame) -> list[dict]:
    seed = cfg["seed"]
    t = pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"features_{model}.parquet")
    t = assign_pools(t, cfg)
    base = [c for c in t.columns if c.startswith(("r_", "n_"))]
    t, new = add_window_features(t, model, cfg, missing)
    rows = []
    for p in monthly_periods(cfg):
        tr = downsample_train(train_rows(in_period(t, p["train"])), cfg["train"]["healthy_to_failed_ratio"], seed)
        va, te = eval_rows(in_period(t, p["valid"])), eval_rows(in_period(t, p["test"]))
        for name, feats in [("baseline", base), ("+windows", base + new)]:
            ranks = wefr_rank(tr[feats], tr["label"], seed, n_estimators=100, min_samples_leaf=5, max_rows=200_000)
            sel = list(ranks.index[: cfg["select"]["top_k"]])
            m = make_models(seed)["random_forest"].fit(tr[sel], tr["label"])
            c_va = DriveCurve(va, m.predict_proba(va[sel])[:, 1])
            c_te = DriveCurve(te, m.predict_proba(te[sel])[:, 1])
            for rule, thr in [("best F0.5", best_f05_threshold(c_va)),
                              ("precision>=50%", threshold_for_precision(c_va, cfg["evaluate"]["target_precision"]))]:
                a = c_te.at(thr)
                rows.append({"drive_model": model, "month": p["month"], "features": name, "rule": rule,
                             "window_feats_selected": sum(c in new for c in sel),
                             "tp": a["tp"][0], "fp": a["fp"][0], "failed": c_te.positives})
            print(f"    {model} {p['month']} {name:9s}: {sum(c in new for c in sel)} window feats in top-30", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["MB2", "MC2", "MB1"])
    args = ap.parse_args()
    cfg = load_config()
    missing = pd.read_csv(ROOT / cfg["paths"]["reports"] / "eda" / "column_missing_by_model.csv", index_col=0)
    rows = []
    for m in args.models:
        rows += run(m, cfg, missing)
    r = pd.DataFrame(rows)
    g = r.groupby(["drive_model", "features", "rule"], sort=False)[["tp", "fp", "failed"]].sum().reset_index()
    g["precision"] = (g["tp"] / (g["tp"] + g["fp"])).fillna(0)
    g["recall"] = g["tp"] / g["failed"]
    out = ROOT / cfg["paths"]["reports"] / "week2" / "experiment_window.csv"
    g.round(4).to_csv(out, index=False)
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
