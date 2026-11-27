"""Innovation 3 (part 1) - monthly scoring of the WHOLE fleet.   (Week 4)

Used by `python run.py --month YYYY-MM`. For one drive model and one month M:

  1. train   - same protocol as Week 2 for test month M: Random Forest on the sampled feature table,
               train/validation split 8:2 by day before M with 30-day purge gaps, WEFR top-30.
               Training ROWS all predate M. Caveat: the sampled table was built from the full period
               (healthy pool, 120-day failed-drive history, column choice), so this only approximates
               what a deployed system would have produced on the 1st of M. Bundles are cached in models/<M>/.
  2. thresholds (both from VALIDATION):
               ALARM = >= 50% drive-level precision on validation, and no looser than
                       the best-F0.5 threshold                                       - "pull the drive"
               WATCH = >= 20% precision on validation (monthly.watch_precision)        - "check it, move data off"
  3. score   - EVERY drive that logged in M (not the 6,000-drive sample): read M plus a 36-day
               look-back (30-day changes + up to 5 forward-filled missing days), build the same
               window features chunk by chunk, score every drive-day. Days after a drive's known
               failure ticket are dropped (it has already been replaced).
  4. explain - SHAP of the Random Forest on each flagged drive's first alert day -> top reasons.
  5. backfill check - if the 30 days after M are in the data, compare alerts with real failures.
               Because every drive is scored, precision here is EXACT (no sampling weights) - a
               direct check of the weighted Week-2 estimate.
"""
import joblib
import numpy as np
import pandas as pd
import shap

from src.clean import usable_columns
from src.config import ROOT
from src.evaluate import DriveCurve, best_f05_threshold, threshold_for_precision
from src.explain import pretty
from src.feature_select import wefr_rank
from src.features import build_features
from src.label import add_labels, first_failures
from src.load import read_smart
from src.train import (assign_pools, downsample_train, eval_rows, in_period, make_models, period_for_month,
                       train_rows)


# --------------------------------------------------------------------------- 1-2. train
def train_for_month(model: str, month: str, table: pd.DataFrame, cfg: dict, retrain: bool = False) -> dict:
    """Model + selected features + validation thresholds for scoring `month` (cached)."""
    path = ROOT / cfg["paths"]["models"] / month / f"{model}.joblib"
    if path.exists() and not retrain:
        return joblib.load(path)
    seed, algo = cfg["seed"], cfg["monthly"]["algorithm"]
    p = period_for_month(month, cfg)
    feats = [c for c in table.columns if c.startswith(("r_", "n_"))]
    table = assign_pools(table, cfg)        # held-out healthy drives: validation only, never trained on
    tr = downsample_train(train_rows(in_period(table, p["train"])), cfg["train"]["healthy_to_failed_ratio"], seed)
    va = eval_rows(in_period(table, p["valid"]))
    if tr["label"].sum() < 20 or va["label"].sum() == 0:
        raise ValueError(f"{model}: too few failures before {month} to train "
                         f"({int(tr['label'].sum())} positive train rows)")
    ranks = wefr_rank(tr[feats], tr["label"], seed, n_estimators=100, min_samples_leaf=5, max_rows=200_000)
    selected = list(ranks.index[: cfg["select"]["top_k"]])
    m = make_models(seed)[algo].fit(tr[selected], tr["label"])
    c_va = DriveCurve(va, m.predict_proba(va[selected])[:, 1])
    # ALARM: reaches the target precision on validation AND is no looser than the best-F0.5 point.
    # Why both: "lowest threshold with >= 50%" sits right at the edge of the validation curve; on the
    # next month (different failure mix) it fell to 35% precision for MB1 (Nov 2019), while the F0.5
    # point gave 58% for the same recall (first run; see reports/monthly/README.md). Taking the stricter of the two keeps the margin.
    alarm = threshold_for_precision(c_va, cfg["evaluate"]["target_precision"])
    if np.isfinite(alarm):
        alarm = max(alarm, best_f05_threshold(c_va))
    watch = threshold_for_precision(c_va, cfg["monthly"]["watch_precision"])
    watch = min(watch, alarm)                 # WATCH is the looser level; equal -> no separate WATCH tier
    va_a, va_w = c_va.at(alarm), c_va.at(watch)
    bundle = {
        "model": model, "month": month, "algorithm": algo, "estimator": m, "features": selected,
        "period": {k: [str(d.date()) for d in v] for k, v in p.items() if k != "month"},
        "alarm_threshold": alarm, "watch_threshold": watch,
        # what validation promises for each level (drive level, healthy drives weighted to the fleet)
        "valid": {"failed_drives": c_va.positives,
                  "alarm_precision": float(va_a["precision"][0]), "alarm_recall": float(va_a["recall"][0]),
                  "watch_precision": float(va_w["precision"][0]), "watch_recall": float(va_w["recall"][0])},
        "train_rows": len(tr), "train_pos": int(tr["label"].sum()),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


# ---------------------------------------------------------------------------- 3. score
def base_columns(features: list[str]) -> tuple[list[str], list[str]]:
    """Raw / normalized SMART columns needed to compute the selected features (r_5_d7 -> r_5)."""
    base = sorted({"_".join(f.split("_")[:2]) for f in features})
    return [c for c in base if c.startswith("r_")], [c for c in base if c.startswith("n_")]


def score_fleet(bundle: dict, cfg: dict, failures: pd.DataFrame, missing: pd.DataFrame,
                smart_dir, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every drive-day of the month. Returns (scores, candidate feature rows for SHAP).
    scores: disk_id, ds, score, label, days_to_failure, failure_date."""
    model, month, feats = bundle["model"], bundle["month"], bundle["features"]
    f = cfg["features"]
    t0 = pd.Timestamp(month + "-01")
    t1 = t0 + pd.offsets.MonthBegin(1)
    lookback = max(f["diff_windows"]) + cfg["clean"]["max_gap_fill_days"] + 1
    raw_cols, norm_cols = base_columns(feats)
    # build_features needs every requested column; make sure they exist for this model
    ok_raw, ok_norm = usable_columns(missing, model, 1.0)
    raw_cols, norm_cols = [c for c in raw_cols if c in ok_raw], [c for c in norm_cols if c in ok_norm]

    df = read_smart(smart_dir, models=[model], columns=raw_cols + norm_cols,
                    start=str((t0 - pd.Timedelta(days=lookback)).date()), end=str((t1 - pd.Timedelta(days=1)).date()))
    fails = first_failures(failures[failures["model"] == model])
    est = bundle["estimator"]
    low = min(bundle["alarm_threshold"], bundle["watch_threshold"])
    ids = df["disk_id"].to_numpy()                       # read_smart sorts by disk_id
    uniq = np.unique(ids)
    step = cfg["monthly"]["fleet_chunk_drives"]
    scores, cands = [], []
    for i in range(0, len(uniq), step):
        last = uniq[min(i + step, len(uniq)) - 1]
        chunk = df.iloc[np.searchsorted(ids, uniq[i], "left"):np.searchsorted(ids, last, "right")]
        x = build_features(chunk, raw_cols, norm_cols, f["diff_windows"], f["rolling_max_window"],
                           cfg["clean"]["max_gap_fill_days"])
        x = x[(x["ds"] >= t0) & (x["ds"] < t1)].assign(model=model)
        x = add_labels(x, fails, cfg["label"]["horizon_days"], cfg["label"]["drop_after_failure"])
        for c in feats:                                   # a feature dropped as constant in this chunk
            if c not in x.columns:
                x[c] = np.float32(np.nan)
        s = est.predict_proba(x[feats])[:, 1].astype("float32")
        scores.append(pd.DataFrame({"disk_id": x["disk_id"].to_numpy(), "ds": x["ds"].to_numpy(), "score": s,
                                    "label": x["label"].to_numpy(), "days_to_failure": x["days_to_failure"].to_numpy(),
                                    "failure_date": x["failure_date"].to_numpy()}))
        if np.isfinite(low):
            cands.append(x.loc[s > low, ["disk_id", "ds", *feats]])
        if verbose:
            print(f"    {model} {month}: drives {min(i + step, len(uniq)):,}/{len(uniq):,}", flush=True)
    del df
    sc = pd.concat(scores, ignore_index=True)
    cand = pd.concat(cands, ignore_index=True) if cands else pd.DataFrame(columns=["disk_id", "ds", *feats])
    return sc, cand


def drive_table(scores: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """One row per drive: max score, first ALARM / WATCH day, level. No future information."""
    s = scores.sort_values(["disk_id", "ds"])
    g = s.groupby("disk_id", sort=False)
    out = pd.DataFrame({"days_scored": g.size(), "max_score": g["score"].max(),
                        "max_score_day": s.loc[g["score"].idxmax(), ["disk_id", "ds"]].set_index("disk_id")["ds"]})
    for lvl in ("alarm", "watch"):
        thr = bundle[f"{lvl}_threshold"]
        hit = s[s["score"] > thr]
        out[f"first_{lvl}_day"] = hit.groupby("disk_id")["ds"].first()
    out["level"] = np.where(out["first_alarm_day"].notna(), "ALARM",
                            np.where(out["first_watch_day"].notna(), "WATCH", ""))
    out["first_alert_day"] = out["first_alarm_day"].fillna(out["first_watch_day"])
    out.insert(0, "model", bundle["model"])
    return out.reset_index().sort_values("max_score", ascending=False, ignore_index=True)


# -------------------------------------------------------------------------- 4. explain
def reasons(bundle: dict, drives: pd.DataFrame, cand: pd.DataFrame, cfg: dict, n_reasons: int = 3) -> pd.DataFrame:
    """Top SHAP reasons for each flagged drive, on its first alert day."""
    flagged = drives[drives["level"] != ""].head(cfg["monthly"]["max_explained"])
    if flagged.empty:
        return pd.DataFrame(columns=["disk_id", "reasons"])
    rows = cand.merge(flagged[["disk_id", "first_alert_day"]], left_on=["disk_id", "ds"],
                      right_on=["disk_id", "first_alert_day"]).drop_duplicates("disk_id")
    feats = bundle["features"]
    pipe = bundle["estimator"]
    X = pd.DataFrame(pipe[:-1].transform(rows[feats]), columns=feats)        # imputer step
    sv = shap.TreeExplainer(pipe[-1]).shap_values(X.to_numpy(), check_additivity=False)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    out = []
    for i, d in enumerate(rows["disk_id"]):
        top = np.argsort(-sv[i])[:n_reasons]
        out.append({"disk_id": d, "reasons": "; ".join(
            f"{pretty(feats[j])} = {rows[feats[j]].iloc[i]:g}" for j in top if sv[i, j] > 0)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------- 5. backfill check
def backfill(scores: pd.DataFrame, bundle: dict, cfg: dict) -> dict | None:
    """Exact drive-level precision / recall of the month's alerts, if the outcome is known."""
    t1 = pd.Timestamp(bundle["month"] + "-01") + pd.offsets.MonthBegin(1)
    if t1 - pd.Timedelta(days=1) + pd.Timedelta(days=cfg["label"]["horizon_days"]) > pd.Timestamp(cfg["split"]["data_end"]):
        return None                                   # failures in the next 30 days are not in the data yet
    curve = DriveCurve(scores.assign(weight=1.0), scores["score"].to_numpy())
    out = {"failing_drives": int(curve.positives)}
    s = scores.sort_values(["disk_id", "ds"])
    for lvl in ("alarm", "watch"):
        thr = bundle[f"{lvl}_threshold"]
        a = curve.at(thr)
        first = s[s["score"] > thr].groupby("disk_id").first()
        lead = first.loc[first["label"] == 1, "days_to_failure"]
        out[lvl] = {"alerts": int(len(first)), "tp": int(a["tp"][0]), "fp": int(a["fp"][0]),
                    "precision": float(a["precision"][0]), "recall": float(a["recall"][0]),
                    "lead_median_days": float(lead.median()) if len(lead) else None,
                    "lead_days": lead.astype(int).tolist()}
    return out
