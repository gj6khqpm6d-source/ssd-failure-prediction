"""Stage 5 - feature selection: WEFR-style rank aggregation (Xu et al., DSN'21). Fit on TRAIN only.

Four different "opinions" of how useful a feature is:
  Pearson   |linear correlation with the label|
  Spearman  |rank correlation| - robust to the huge outliers SMART counters have
  RF importance, XGBoost importance - non-linear and interaction-aware
Each method ranks the features; the final score is the MEAN RANK. Averaging ranks rather than raw
scores puts methods with different scales on an equal footing - the core WEFR idea.
(Full WEFR also re-ranks by wear-out stage; that refinement is a possible later extension.)
(Named feature_select.py, not select.py: a module called `select` shadows Python's built-in one.)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def wefr_rank(X: pd.DataFrame, y: pd.Series, seed: int, n_estimators: int = 500,
              min_samples_leaf: int = 3, max_rows: int | None = None) -> pd.DataFrame:
    """Return per-feature ranks from each method plus `mean_rank`, best first.
    max_rows: rank on a random subset of rows to bound cost on very large training sets."""
    if max_rows is not None and len(X) > max_rows:
        idx = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
    y = y.astype(float)
    scores = pd.DataFrame(index=X.columns)
    scores["pearson"] = X.corrwith(y).abs()
    scores["spearman"] = X.rank().corrwith(y.rank()).abs()
    rf = RandomForestClassifier(
        n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
        class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
    ).fit(X.fillna(X.median()), y)
    scores["rf_importance"] = rf.feature_importances_
    xgb = XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.5, scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1),
        importance_type="gain", random_state=seed, n_jobs=-1,
    ).fit(X, y)
    scores["xgb_importance"] = xgb.feature_importances_
    ranks = scores.fillna(0.0).rank(ascending=False)
    ranks["mean_rank"] = ranks.mean(axis=1)
    return ranks.sort_values("mean_rank")


def rrf_order(ranks: pd.DataFrame, k: float = 60.0,
              methods=("pearson", "spearman", "rf_importance", "xgb_importance")) -> pd.Index:
    """Reciprocal Rank Fusion (Cormack et al., SIGIR 2009) of the per-method ranks from `wefr_rank`.
    score(f) = sum_i 1 / (k + rank_i(f)); higher is better. Unlike the mean rank, a step near the top of
    a list counts more than a step near the bottom, so one method ranking a feature badly hurts it less.
    Large k -> same order as the mean rank; small k -> dominated by each feature's best rank."""
    score = (1.0 / (k + ranks[list(methods)])).sum(axis=1)
    return score.sort_values(ascending=False, kind="mergesort").index
