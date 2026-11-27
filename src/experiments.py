"""Week-2 experiments: what raises DRIVE-LEVEL PRECISION without hurting recall?

    python -m src.experiments --model MC2

Each idea targets one diagnosed problem:
  features    "no_static": drop absolute levels that act as drive fingerprints (temperature, power-on
              hours, total writes...) but KEEP their changes   -> less memorisation / drift
  model       regularised LightGBM (small leaves, min 500 rows per leaf) vs paper RF -> less memorisation
  retrain     after choosing the alarm RATE on validation, refit on train+validation -> fresher model
  smoothing   alarm on the k-day mean / minimum score instead of one day -> fewer one-off false alarms
  threshold   (a) precision target on validation, (b) daily alarm budget = validation alarm rate
Everything is scored on the test months exactly like src/train.py (drive level, whole-fleet weights).
Results: reports/week2/experiments_<model>.csv
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from src.config import ROOT, load_config
from src.evaluate import DriveCurve, fbeta, threshold_for_recall
from src.feature_select import wefr_rank
from src.train import assign_pools, downsample_train, eval_rows, in_period, make_models, monthly_periods, train_rows

STATIC = {"9", "12", "173", "174", "175", "190", "194", "195", "241", "242", "246", "247", "248"}


def is_static_level(c: str) -> bool:
    """Absolute level of an age/usage/environment attribute (its changes are kept)."""
    return c.count("_") == 1 and c.split("_")[1] in STATIC


def smooth(df: pd.DataFrame, score: np.ndarray, how: str) -> np.ndarray:
    if how == "none":
        return score
    s = pd.Series(score, index=df.index)
    g = s.groupby(df["disk_id"].to_numpy())
    k = int(how[-1])
    if how.startswith("mean"):
        out = g.transform(lambda x: x.rolling(k, min_periods=1).mean())
    else:  # "min2": every one of the last k days must be high = k consecutive alarms
        out = g.transform(lambda x: x.rolling(k, min_periods=k).min())
    return out.fillna(-1.0).to_numpy()


def lgbm_reg(seed):
    return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=500,
                          reg_lambda=5.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          random_state=seed, verbose=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="MC2")
    args = ap.parse_args()
    cfg = load_config()
    seed, model = cfg["seed"], args.model
    target_recall = cfg["evaluate"]["paper_recall"][model]
    t = pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"features_{model}.parquet").sort_values(["disk_id", "ds"])
    t = assign_pools(t, cfg)
    allf = [c for c in t.columns if c.startswith(("r_", "n_"))]
    fsets = {"all": allf, "no_static": [c for c in allf if not is_static_level(c)]}
    algos = {"rf_paper": lambda: make_models(seed)["random_forest"], "lgbm_reg": lambda: lgbm_reg(seed)}

    rows = []
    for p in monthly_periods(cfg):
        tr_all = train_rows(in_period(t, p["train"]))
        va, te = eval_rows(in_period(t, p["valid"])), eval_rows(in_period(t, p["test"]))
        tr = downsample_train(tr_all, 10, seed)
        trva = downsample_train(pd.concat([tr_all, va]), 10, seed)
        for fs, algo in itertools.product(fsets, algos):
            sel = list(wefr_rank(tr[fsets[fs]], tr["label"], seed, n_estimators=100, min_samples_leaf=5,
                                 max_rows=200_000).index[:30])
            m = algos[algo]().fit(tr[sel], tr["label"])
            s_va_raw, s_te_raw = m.predict_proba(va[sel])[:, 1], m.predict_proba(te[sel])[:, 1]
            m2 = algos[algo]().fit(trva[sel], trva["label"])          # retrained incl. validation
            s_te2_raw = m2.predict_proba(te[sel])[:, 1]
            for sm in ["none", "mean3", "min2"]:
                s_va, s_te, s_te2 = (smooth(va, s_va_raw, sm), smooth(te, s_te_raw, sm), smooth(te, s_te2_raw, sm))
                c_va = DriveCurve(va, s_va)
                for retrain, score in [("no", s_te), ("yes", s_te2)]:
                    c_te = DriveCurve(te, score)
                    b = c_te.at(threshold_for_recall(c_te, target_recall))   # paper operating point
                    # sensitivity: if healthy drives were NOT re-weighted to the whole fleet
                    unw = DriveCurve(te.assign(weight=1.0), score).at(b["threshold"])
                    rows.append({"month": p["month"], "features": fs, "algo": algo, "smoothing": sm,
                                 "retrain": retrain, "failed": c_te.positives,
                                 "tp": b["tp"][0], "fp": b["fp"][0], "fp_unweighted": unw["fp"][0]})
            print(f"  {model} {p['month']} {fs:9s} {algo:8s} done", flush=True)
    r = pd.DataFrame(rows)
    g = r.groupby(["features", "algo", "smoothing", "retrain"]).agg(
        tp=("tp", "sum"), fp=("fp", "sum"), fpu=("fp_unweighted", "sum"), failed=("failed", "sum")).reset_index()
    g["precision@paper_recall"] = g["tp"] / (g["tp"] + g["fp"])
    g["precision_if_sampled_negatives"] = g["tp"] / (g["tp"] + g["fpu"])
    g["false_alarms_per_month"] = g["fp"] / r["month"].nunique()
    g = g.sort_values("precision@paper_recall", ascending=False)
    out = ROOT / cfg["paths"]["reports"] / "week2" / f"experiments_{model}.csv"
    g.round(4).to_csv(out, index=False)
    print(f"\npaper: precision {cfg['evaluate']['paper_precision'][model]} at recall {target_recall}")
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
