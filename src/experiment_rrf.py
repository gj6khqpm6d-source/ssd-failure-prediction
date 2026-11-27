"""Experiment: combine the four feature rankings by mean rank (WEFR-style) or by Reciprocal Rank Fusion?

    python -m src.experiment_rrf --models MB1 MB2 MA2 MC2 MC1

Both use only each method's rank of a feature (Pearson, Spearman, RF importance, XGBoost importance);
they differ in how a rank becomes points: mean rank is linear (every step down a list costs the same),
RRF gives 1/(k + rank), so steps near the top cost more and one method's low rank costs little.
Everything else is fixed to the Week-2 protocol (Sep/Oct/Nov 2019, retrain per month, held-out healthy
drives, thresholds chosen on validation, top-30 features). Same per-method ranks for every rule, so only
the combination rule differs. Output: reports/week2/experiment_rrf.csv
"""
import argparse

import pandas as pd

from src.config import ROOT, load_config
from src.evaluate import DriveCurve, best_f05_threshold, fbeta, row_metrics, threshold_for_precision
from src.feature_select import rrf_order, wefr_rank
from src.train import assign_pools, downsample_train, eval_rows, in_period, make_models, monthly_periods, train_rows

RULES = {"mean rank": None, "RRF k=60": 60, "RRF k=10": 10}
ALGOS = ["random_forest", "logreg"]


def run(model: str, cfg: dict) -> list[dict]:
    seed, top_k = cfg["seed"], cfg["select"]["top_k"]
    t = assign_pools(pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"features_{model}.parquet"), cfg)
    feats = [c for c in t.columns if c.startswith(("r_", "n_"))]
    rows = []
    for p in monthly_periods(cfg):
        tr = downsample_train(train_rows(in_period(t, p["train"])), cfg["train"]["healthy_to_failed_ratio"], seed)
        va, te = eval_rows(in_period(t, p["valid"])), eval_rows(in_period(t, p["test"]))
        ranks = wefr_rank(tr[feats], tr["label"], seed, n_estimators=100, min_samples_leaf=5, max_rows=200_000)
        base = list(ranks.index[:top_k])
        for rule, k in RULES.items():
            sel = base if k is None else list(rrf_order(ranks, k)[:top_k])
            for algo in ALGOS:
                m = make_models(seed)[algo].fit(tr[sel], tr["label"])
                s_va, s_te = m.predict_proba(va[sel])[:, 1], m.predict_proba(te[sel])[:, 1]
                c_va, c_te = DriveCurve(va, s_va), DriveCurve(te, s_te)
                for thr_rule, thr in [("best F0.5", best_f05_threshold(c_va)),
                                      ("precision>=50%", threshold_for_precision(c_va, cfg["evaluate"]["target_precision"]))]:
                    a = c_te.at(thr)
                    rows.append({"drive_model": model, "month": p["month"], "rule": rule, "algorithm": algo,
                                 "threshold_rule": thr_rule, "overlap_with_mean_rank": len(set(sel) & set(base)),
                                 "tp": a["tp"][0], "fp": a["fp"][0], "failed": c_te.positives,
                                 "row_pr_auc": row_metrics(te, s_te)["row_pr_auc"]})
            print(f"    {model} {p['month']} {rule:9s}: overlap {len(set(sel) & set(base))}/30", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["MB1", "MB2", "MA2", "MC2", "MC1"])
    args = ap.parse_args()
    cfg = load_config()
    rows = []
    for m in args.models:
        rows += run(m, cfg)
    r = pd.DataFrame(rows)
    g = (r.groupby(["drive_model", "algorithm", "rule", "threshold_rule"], sort=False)
          .agg(tp=("tp", "sum"), fp=("fp", "sum"), failed=("failed", "sum"),
               overlap=("overlap_with_mean_rank", "mean"), row_pr_auc=("row_pr_auc", "mean")).reset_index())
    g["precision"] = (g["tp"] / (g["tp"] + g["fp"])).fillna(0)
    g["recall"] = g["tp"] / g["failed"]
    g["f05"] = [fbeta(p, q) for p, q in zip(g["precision"], g["recall"])]
    out = ROOT / cfg["paths"]["reports"] / "week2" / "experiment_rrf.csv"
    g.round(4).to_csv(out, index=False)
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
