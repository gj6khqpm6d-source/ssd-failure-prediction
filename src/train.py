"""Stage 6 - train: build per-model datasets, split by time, train 4 models, evaluate. (Week 2)

    python -m src.train                    # all 6 drive models
    python -m src.train --models MB1 MC2   # a subset
    python -m src.train --rebuild          # rebuild cached feature tables

Per drive model (vendors report different SMART sets, so each model gets its own classifier):
  1. sample drives (all failed + random healthy)              -> src/clean.py
  2. window features, chunk by chunk                          -> src/features.py
  3. 30-day labels, drop post-failure + unknown-future rows   -> src/label.py
  4. paper protocol: for each test month (Sep/Oct/Nov 2019) retrain on all earlier data,
     split 8:2 into train/validation, 30-day purge gaps (configs/default.yaml -> split)
  5. healthy drives split by DRIVE: half train-only, half held out for validation/test (leak fix)
     downsample healthy TRAIN rows to 10:1, WEFR top-30 on train -> src/feature_select.py
  6. LR / RF / XGBoost / LightGBM; drive-level threshold on validation; test -> src/evaluate.py
"""
import argparse
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.clean import all_drive_ids, drop_constant, sample_drives, usable_columns
from src.config import ROOT, load_config
from src.evaluate import (DriveCurve, best_f05_threshold, fbeta, row_metrics, threshold_for_precision,
                          threshold_for_recall)
from src.feature_select import wefr_rank
from src.features import build_features, feature_columns
from src.label import add_labels, first_failures
from src.load import read_smart

MODEL_NAMES = {"logreg": "Logistic Regression", "random_forest": "Random Forest",
               "xgboost": "XGBoost", "lightgbm": "LightGBM"}
# fixed probability grid (dense near 1) so drive-level PR curves can be pooled across test months
PR_GRID = np.unique(np.concatenate([np.linspace(0, 0.9, 91), 1 - np.logspace(-1, -5, 60)]))


# ----------------------------------------------------------------------- dataset
def build_model_table(model: str, cfg: dict, failures: pd.DataFrame, missing: pd.DataFrame,
                      smart_dir, cache_dir, verbose=True) -> pd.DataFrame:
    """Labelled, weighted feature table for one drive model (sampled drives only)."""
    s, f, lab = cfg["sample"], cfg["features"], cfg["label"]
    seed, horizon = cfg["seed"], lab["horizon_days"]
    data_end = pd.Timestamp(cfg["split"]["data_end"])
    raw_cols, norm_cols = usable_columns(missing, model, cfg["clean"]["max_missing_frac"])

    fails = first_failures(failures[failures["model"] == model])
    ids = all_drive_ids(smart_dir / f"model={model}", cache_dir / f"drive_ids_{model}.parquet")
    failed, healthy, drive_frac = sample_drives(ids, fails["disk_id"].to_numpy(), s["healthy_drives_per_model"], seed)
    fail_day = fails.set_index("disk_id")["failure_time"].dt.normalize()
    rng = np.random.default_rng(seed)

    drives = np.concatenate([failed, healthy])
    out = []
    for i in range(0, len(drives), s["chunk_drives"]):
        chunk = drives[i:i + s["chunk_drives"]]
        df = read_smart(smart_dir, models=[model], columns=raw_cols + norm_cols, disk_ids=chunk)
        # failed drives: keep only the run-up to failure (positives, hard negatives, window history)
        fd = df["disk_id"].map(fail_day)
        keep = fd.isna() | ((fd - df["ds"]).dt.days.between(0, s["failed_history_days"]))
        df = df[keep]
        feats = build_features(df, raw_cols, norm_cols, f["diff_windows"], f["rolling_max_window"],
                               cfg["clean"]["max_gap_fill_days"])
        feats = feats.assign(model=model)
        feats = add_labels(feats, fails.assign(model=model), horizon, lab["drop_after_failure"])
        # unknown future: a healthy-looking row in the last `horizon` days might still fail later
        feats = feats[~((feats["label"] == 0) & (feats["ds"] > data_end - pd.Timedelta(days=horizon)))]
        # healthy drives: before `full_days_from` (training-only rows) keep ~1/3 of days to save
        # memory; from then on keep every day - the drive-level "first alarm" metric needs them all
        is_h = feats["failure_date"].isna().to_numpy()
        early = (feats["ds"] < pd.Timestamp(s["full_days_from"])).to_numpy()
        keep_day = ~(is_h & early) | (rng.random(len(feats)) < s["healthy_day_frac"])
        feats = feats[keep_day].copy()
        # weight = how many real drives this sampled drive stands for (healthy: 1 / sampled fraction)
        feats["weight"] = np.where(feats["failure_date"].isna(), 1.0 / drive_frac, 1.0).astype("float32")
        out.append(feats)
        if verbose:
            print(f"    {model}: drives {min(i + len(chunk), len(drives)):,}/{len(drives):,}, rows so far {sum(map(len, out)):,}", flush=True)
    table = pd.concat(out, ignore_index=True)
    feat_cols = drop_constant(table, feature_columns(table))
    meta = ["model", "disk_id", "ds", "failure_date", "days_to_failure", "label", "weight"]
    return table[meta + feat_cols]


def period_for_month(month: str, cfg: dict) -> dict:
    """Date bounds [start, end) of train / valid / test for one test month (YYYY-MM).
    Paper protocol (8:2 train/valid by day before the test month) + `horizon` purge gaps."""
    h = pd.Timedelta(days=cfg["label"]["horizon_days"])
    d0 = pd.Timestamp(cfg["split"]["data_start"])
    t0 = pd.Timestamp(month + "-01")
    t1 = t0 + pd.offsets.MonthBegin(1)
    pre_end = t0 - h                                  # labels of rows before this are fully known
    v0 = (d0 + (pre_end - d0) * (1 - cfg["split"]["valid_frac"])).normalize()
    return {"month": month, "train": (d0, v0 - h), "valid": (v0, pre_end), "test": (t0, t1)}


def monthly_periods(cfg: dict) -> list[dict]:
    return [period_for_month(m, cfg) for m in cfg["split"]["test_months"]]


def in_period(df: pd.DataFrame, period: tuple) -> pd.DataFrame:
    return df[(df["ds"] >= period[0]) & (df["ds"] < period[1])]


def assign_pools(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Split the sampled HEALTHY drives into a training pool and a held-out evaluation pool (by drive,
    fixed seed). Adds column `pool`: 0 = failed drive, 1 = healthy train-only, 2 = healthy held-out.
    Held-out drives stand for more of the fleet, so their weight is divided by the held-out fraction.

    Why: evaluating on drives the model never saw is standard practice (a model could in principle
    recognise "drive 123 is fine"). Tested in Week 4: it was NOT the cause of the optimistic sampled
    precision (held-out and trained-on drives get false alarms equally rarely). Failed drives are
    not split: a drive failing in the test month has no rows in the training period anyway
    (only its last 120 days are kept), and a deployed model also trains on drives that fail later."""
    frac = cfg["sample"].get("holdout_healthy_frac", 0.0)
    healthy_rows = table["failure_date"].isna().to_numpy()
    pool = np.where(healthy_rows, 1, 0).astype("int8")
    if frac > 0:
        healthy = np.sort(table.loc[healthy_rows, "disk_id"].unique())
        held = np.random.default_rng(cfg["seed"] + 1).choice(healthy, int(round(len(healthy) * frac)), replace=False)
        is_held = healthy_rows & table["disk_id"].isin(held).to_numpy()
        pool[is_held] = 2
        w = table["weight"].to_numpy().copy()
        w[is_held] = w[is_held] * len(healthy) / len(held)
        table["weight"] = w.astype("float32")
    table["pool"] = pool
    return table


def train_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["pool"] != 2] if "pool" in df else df


def eval_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["pool"] != 1] if "pool" in df else df


# ------------------------------------------------------------------------ models
def make_models(seed: int) -> dict:
    """Healthy rows are already downsampled 10:1, so no extra class weighting.
    Random Forest uses the paper's settings (100 trees, max depth 13)."""
    return {
        "logreg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(C=0.1, max_iter=3000)),
        "random_forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(n_estimators=100, max_depth=13, n_jobs=-1,
                                                              random_state=seed)),
        "xgboost": XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=seed),
        "lightgbm": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, n_jobs=-1, random_state=seed, verbose=-1),
    }


def downsample_train(tr: pd.DataFrame, ratio: int, seed: int) -> pd.DataFrame:
    pos, neg = tr[tr["label"] == 1], tr[tr["label"] == 0]
    n = min(len(neg), ratio * len(pos))
    return pd.concat([pos, neg.sample(n=n, random_state=seed)]).sample(frac=1, random_state=seed)


def run_model(model: str, table: pd.DataFrame, cfg: dict, out_dir, pred_dir) -> list[dict]:
    """For each test month: retrain on the past, pick the threshold on validation, test."""
    seed, ev = cfg["seed"], cfg["evaluate"]
    feats = [c for c in table.columns if c.startswith(("r_", "n_"))]
    rows, preds, curves = [], [], []
    for p in monthly_periods(cfg):
        tr = downsample_train(train_rows(in_period(table, p["train"])), cfg["train"]["healthy_to_failed_ratio"], seed)
        va, te = eval_rows(in_period(table, p["valid"])), eval_rows(in_period(table, p["test"]))
        ranks = wefr_rank(tr[feats], tr["label"], seed, n_estimators=100, min_samples_leaf=5, max_rows=200_000)
        ranks.to_csv(out_dir / f"wefr_ranking_{model}_{p['month']}.csv")
        selected = list(ranks.index[: cfg["select"]["top_k"]])
        pm = te[["disk_id", "ds", "label", "days_to_failure", "weight"]].assign(month=p["month"])
        for key in cfg["train"]["models"]:
            t = time.time()
            m = make_models(seed)[key].fit(tr[selected], tr["label"])
            s_va, s_te = m.predict_proba(va[selected])[:, 1], m.predict_proba(te[selected])[:, 1]
            c_va, c_te = DriveCurve(va, s_va), DriveCurve(te, s_te)
            thr = best_f05_threshold(c_va)                                        # (1) on validation
            thr_prec = threshold_for_precision(c_va, ev["target_precision"])      # (2) on validation
            thr_paper = threshold_for_recall(c_te, ev["paper_recall"][model])     # (3) paper's point
            a, pp, b = c_te.at(thr), c_te.at(thr_prec), c_te.at(thr_paper)
            rows.append({
                "drive_model": model, "test_month": p["month"], "algorithm": MODEL_NAMES[key],
                "train_rows": len(tr), "train_pos": int(tr["label"].sum()),
                "test_failed_drives": c_te.positives, "tp": a["tp"][0], "fp": a["fp"][0], "threshold": thr,
                "tp_at_target_precision": pp["tp"][0], "fp_at_target_precision": pp["fp"][0],
                "tp_at_paper_recall": b["tp"][0], "fp_at_paper_recall": b["fp"][0],
                **row_metrics(te, s_te), "fit_seconds": round(time.time() - t, 1),
            })
            g = c_te.at(PR_GRID)                                                  # curve for plots
            curves.append(pd.DataFrame({"drive_model": model, "month": p["month"], "algorithm": MODEL_NAMES[key],
                                        "threshold": PR_GRID, "tp": g["tp"], "fp": g["fp"], "failed": c_te.positives}))
            pm[f"score_{key}"] = s_te.astype("float32")
            print(f"    {p['month']} {MODEL_NAMES[key]:20s} failed {c_te.positives:4.0f} | F0.5-thr: "
                  f"P {a['precision'][0]:.2f} R {a['recall'][0]:.2f} | P>={ev['target_precision']}-thr: "
                  f"P {pp['precision'][0]:.2f} R {pp['recall'][0]:.2f} | at paper recall: "
                  f"P {b['precision'][0]:.2f} R {b['recall'][0]:.2f} ({time.time() - t:.0f}s)", flush=True)
        preds.append(pm)
    pd.concat(preds).to_parquet(pred_dir / f"test_scores_{model}.parquet", index=False)
    pd.concat(curves).to_csv(out_dir / f"pr_curve_{model}.csv", index=False)
    return rows


def summarize(results: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Pool the test months (sum TP / FP / failed drives) per drive model and algorithm."""
    ev = cfg["evaluate"]
    g = results.groupby(["drive_model", "algorithm"], sort=False).agg(
        tp=("tp", "sum"), fp=("fp", "sum"), failed=("test_failed_drives", "sum"),
        tp_pr=("tp_at_paper_recall", "sum"), fp_pr=("fp_at_paper_recall", "sum"),
        tp_tp=("tp_at_target_precision", "sum"), fp_tp=("fp_at_target_precision", "sum"),
        row_pr_auc=("row_pr_auc", "mean")).reset_index()
    g["precision"] = (g["tp"] / (g["tp"] + g["fp"])).fillna(0.0)
    g["recall"] = g["tp"] / g["failed"]
    g["f05"] = [fbeta(p, r) for p, r in zip(g["precision"], g["recall"])]
    g["precision_at_target"] = (g["tp_tp"] / (g["tp_tp"] + g["fp_tp"])).fillna(0.0)
    g["recall_at_target"] = g["tp_tp"] / g["failed"]
    g["false_alarms_per_month_at_target"] = g["fp_tp"] / results["test_month"].nunique()
    g["paper_recall"] = g["drive_model"].map(ev["paper_recall"])
    g["recall_achieved"] = g["tp_pr"] / g["failed"]
    g["precision_at_paper_recall"] = (g["tp_pr"] / (g["tp_pr"] + g["fp_pr"])).fillna(0.0)
    g["paper_precision"] = g["drive_model"].map(ev["paper_precision"])
    return g.drop(columns=["tp_pr", "fp_pr", "tp_tp", "fp_tp"])


# -------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    np.random.seed(cfg["seed"])
    interim, processed = ROOT / cfg["paths"]["interim"], ROOT / cfg["paths"]["processed"]
    out_dir = ROOT / cfg["paths"]["reports"] / "week2"
    for d in (processed, out_dir):
        d.mkdir(parents=True, exist_ok=True)
    failures = pd.read_parquet(interim / "failures.parquet")
    missing = pd.read_csv(ROOT / cfg["paths"]["reports"] / "eda" / "column_missing_by_model.csv", index_col=0)
    models = args.models or list(missing.columns)

    all_rows = []
    for model in models:
        t = time.time()
        path = processed / f"features_{model}.parquet"
        if path.exists() and not args.rebuild:
            table = pd.read_parquet(path)
        else:
            print(f"[{model}] building features", flush=True)
            table = build_model_table(model, cfg, failures, missing, interim / "smart", interim)
            table.to_parquet(path, index=False)
        table = assign_pools(table, cfg)
        print(f"[{model}] {len(table):,} rows, {int(table['label'].sum()):,} positive, "
              f"{table.shape[1] - 8} features ({time.time() - t:.0f}s); training", flush=True)
        all_rows += run_model(model, table, cfg, out_dir, processed)
        res = pd.DataFrame(all_rows)
        res.to_csv(out_dir / "results_by_month.csv", index=False)           # saved as we go
        summarize(res, cfg).to_csv(out_dir / "results_summary.csv", index=False)
    print(summarize(pd.DataFrame(all_rows), cfg).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
