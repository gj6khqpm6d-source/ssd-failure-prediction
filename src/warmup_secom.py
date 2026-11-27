"""Week-0 warm-up: the full pipeline on UCI SECOM (semiconductor fab process data).

Run from the repo root:   python -m src.warmup_secom   [--config configs/secom.yaml]

SECOM = 1567 production runs, 590 anonymous sensor readings each, label "pass/fail" from the
in-line quality test. Like SSD failure prediction it is: rare positives (6.6%), many noisy,
partly-missing signals, and time-ordered. So it is a cheap dress rehearsal for the same habits:

  1. time-based split (train on earlier runs, test on later ones) - never a random split
  2. everything that "learns" (column drops, medians, feature ranks, models) fits on TRAIN only
  3. model + alarm threshold chosen on VALIDATION; TEST is looked at once, at the end
  4. headline metrics are PR-AUC / recall / false-alarm rate - never accuracy
     (predicting "pass" for every run is 93% accurate and useless)
  5. bootstrap confidence intervals, because the test set has only ~20 failures
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")  # write PNGs, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import ROOT, load_config
from src.feature_select import wefr_rank

# Fixed categorical order (one color per model, never re-assigned when a model is dropped).
MODEL_COLORS = {
    "Logistic Regression": "#2a78d6",
    "Random Forest": "#eb6834",
    "XGBoost": "#1baf7a",
    "LightGBM": "#eda100",
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


# --------------------------------------------------------------------------- data
def load_secom(cfg: dict) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return sensors X, label y (1 = fail) and timestamps, sorted by time."""
    path = ROOT / cfg["paths"]["cache"]
    if not path.exists():  # first run: download from UCI once and cache
        from ucimlrepo import fetch_ucirepo

        path.parent.mkdir(parents=True, exist_ok=True)
        fetch_ucirepo(id=179).data.original.to_parquet(path)
    df = pd.read_parquet(path)
    # The file mixes "19/07/2008 11:55:00" and "1/8/2008 2:02"; both are day-first.
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed", dayfirst=True)
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    y = (df["class"] == 1).astype(int)  # UCI encodes fail = 1, pass = -1
    X = df.drop(columns=["class", "timestamp"])
    X.columns = [c.replace("Attribute ", "s") for c in X.columns]
    return X, y, df["timestamp"]


def time_split(n: int, cfg: dict) -> tuple[slice, slice, slice]:
    a = int(n * cfg["split"]["train_frac"])
    b = int(n * (cfg["split"]["train_frac"] + cfg["split"]["valid_frac"]))
    return slice(0, a), slice(a, b), slice(b, n)


class Cleaner:
    """Learn which sensors to keep and their fill values from TRAIN, apply to any split."""

    def __init__(self, max_missing_frac: float):
        self.max_missing_frac = max_missing_frac

    def fit(self, X: pd.DataFrame) -> "Cleaner":
        missing_ok = X.isna().mean() <= self.max_missing_frac
        varies = X.nunique(dropna=True) > 1  # a constant sensor carries no information
        self.cols_ = X.columns[missing_ok & varies]
        self.medians_ = X[self.cols_].median()
        self.report_ = {
            "sensors_raw": X.shape[1],
            "dropped_mostly_missing": int((~missing_ok).sum()),
            "dropped_constant": int((missing_ok & ~varies).sum()),
            "sensors_kept": len(self.cols_),
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.cols_].fillna(self.medians_)


# -------------------------------------------------------------------------- models
def make_models(y_train: pd.Series, seed: int) -> dict:
    """Imbalance is handled with class weights, which only affect TRAINING (the loss)."""
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=-1, random_state=seed,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.5, scale_pos_weight=pos_weight, random_state=seed, n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight="balanced",
            random_state=seed, verbose=-1,
        ),
    }


# ---------------------------------------------------------------------- evaluation
def threshold_for_far(y: np.ndarray, score: np.ndarray, max_far: float) -> float:
    """Smallest threshold that flags at most `max_far` of the GOOD runs (on validation)."""
    return float(np.quantile(score[y == 0], 1 - max_far, method="higher"))


def alarm_metrics(y: np.ndarray, score: np.ndarray, thr: float) -> dict:
    alarm = score > thr
    tp = int((alarm & (y == 1)).sum())
    fp = int((alarm & (y == 0)).sum())
    fn = int((~alarm & (y == 1)).sum())
    tn = int((~alarm & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "pr_auc": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score),
        "recall": recall,
        "precision": precision,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_alarm_rate": fp / (fp + tn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def bootstrap_ci(y, score, thr, rounds, seed) -> dict:
    """95% interval for each metric by resampling test runs with replacement."""
    rng = np.random.default_rng(seed)
    keys = ["pr_auc", "roc_auc", "recall", "precision", "false_alarm_rate"]
    draws = {k: [] for k in keys}
    n = len(y)
    for _ in range(rounds):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0:
            continue
        m = alarm_metrics(y[idx], score[idx], thr)
        for k in keys:
            draws[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in draws.items()}


# -------------------------------------------------------------------------- figures
def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def plot_pr_curves(y_te, scores: dict, out):
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
    for name, color in MODEL_COLORS.items():
        p, r, _ = precision_recall_curve(y_te, scores[name])
        ap = average_precision_score(y_te, scores[name])
        # drop sklearn's synthetic end point (recall 0, precision 1) - not a real operating point
        ax.plot(r[:-1], p[:-1], color=color, linewidth=2, label=f"{name} (PR-AUC {ap:.2f})")
    base = y_te.mean()
    ax.axhline(base, color=MUTED, linewidth=1, linestyle="--")
    ax.text(1.0, base - 0.008, f"random guess = {base:.2f}", ha="right", va="top", color=MUTED, fontsize=8)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 0.4)
    style(ax, "Precision vs recall on the TEST period (latest 20% of runs)", "Recall (share of failures caught)", "Precision (share of alarms that are real)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_shap_bar(mean_abs: pd.Series, model_name, out):
    top = mean_abs.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.8), dpi=150)
    ax.barh(top.index, top.values, color=MODEL_COLORS[model_name], height=0.7, edgecolor="white", linewidth=2)
    # sklearn forests explain the predicted probability; boosted trees explain log-odds
    unit = "probability" if model_name == "Random Forest" else "log-odds"
    style(ax, f"Which sensors drive the {model_name} fail score (mean |SHAP|, test runs)", f"Mean |SHAP value| ({unit} contribution)", "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_timeline(y, ts, splits, out):
    # label each week by its first day so every point sits inside the period it summarizes
    weekly = pd.Series(y.values, index=ts).resample("W", label="left", closed="left").agg(["mean", "size"])
    weekly = weekly[weekly["size"] > 0]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    shades = [("train", "#f3f2ee"), ("valid", "#e9e8e2"), ("test", "#dddcd5")]
    for (name, shade), sl in zip(shades, splits):
        start, end = ts.iloc[sl.start], ts.iloc[sl.stop - 1]
        ax.axvspan(start, end, color=shade, linewidth=0)
        ax.text(start + (end - start) / 2, 0.385, name, ha="center", color=MUTED, fontsize=9)
    ax.plot(weekly.index, weekly["mean"], color="#2a78d6", linewidth=2, marker="o", markersize=4)
    ax.set_ylim(0, 0.42)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    style(ax, "Weekly fail rate drifts over time - why the split must be by time", "", "Fail rate")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def split_comparison(X: pd.DataFrame, y: pd.Series, cfg: dict) -> pd.DataFrame:
    """Same models, two evaluation designs - shows how much a random split flatters the score.

    random 5-fold : rows shuffled, cleaning fit on everything (the common tutorial setup).
    forward-chain : 4 folds over the last 60% of time; each fold trains only on runs before it.
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    seed, rows = cfg["seed"], []
    Xc_all = Cleaner(cfg["clean"]["max_missing_frac"]).fit(X).transform(X)
    edges = np.linspace(int(len(X) * 0.4), len(X), 5).astype(int)
    for name in MODEL_COLORS:
        s = cross_val_predict(make_models(y, seed)[name], Xc_all, y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                              method="predict_proba")[:, 1]
        fold_auc = []
        for a, b in zip(edges[:-1], edges[1:]):
            c = Cleaner(cfg["clean"]["max_missing_frac"]).fit(X.iloc[:a])
            m = make_models(y.iloc[:a], seed)[name].fit(c.transform(X.iloc[:a]), y.iloc[:a])
            fold_auc.append(roc_auc_score(y.iloc[a:b], m.predict_proba(c.transform(X.iloc[a:b]))[:, 1]))
        rows.append({"model": name,
                     "random_5fold_roc_auc": round(roc_auc_score(y, s), 3),
                     "time_forward_chain_roc_auc_mean": round(float(np.mean(fold_auc)), 3),
                     "time_fold_min": round(min(fold_auc), 2), "time_fold_max": round(max(fold_auc), 2)})
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


# ------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/secom.yaml")
    cfg = load_config(ROOT / ap.parse_args().config)
    seed = cfg["seed"]
    np.random.seed(seed)
    out = ROOT / cfg["paths"]["out"]
    (out / "figures").mkdir(parents=True, exist_ok=True)

    X, y, ts = load_secom(cfg)
    tr, va, te = time_split(len(X), cfg)
    split_info = {
        name: {"runs": sl.stop - sl.start, "fails": int(y[sl].sum()),
               "fail_rate": round(float(y[sl].mean()), 3),
               "from": str(ts.iloc[sl.start].date()), "to": str(ts.iloc[sl.stop - 1].date())}
        for name, sl in [("train", tr), ("valid", va), ("test", te)]
    }

    cleaner = Cleaner(cfg["clean"]["max_missing_frac"]).fit(X.iloc[tr])
    Xc = cleaner.transform(X)
    ranks = wefr_rank(Xc.iloc[tr], y.iloc[tr], seed)
    feature_sets = {"all": list(Xc.columns), f"wefr_top{cfg['select']['top_k']}": list(ranks.index[: cfg["select"]["top_k"]])}

    rows, test_scores, fitted = [], {}, {}
    y_va, y_te = y.iloc[va].to_numpy(), y.iloc[te].to_numpy()
    for fs_name, cols in feature_sets.items():
        for name, model in make_models(y.iloc[tr], seed).items():
            model.fit(Xc.iloc[tr][cols], y.iloc[tr])
            s_va = model.predict_proba(Xc.iloc[va][cols])[:, 1]
            s_te = model.predict_proba(Xc.iloc[te][cols])[:, 1]
            thr = threshold_for_far(y_va, s_va, cfg["threshold"]["max_false_alarm_rate"])
            m_va, m_te = alarm_metrics(y_va, s_va, thr), alarm_metrics(y_te, s_te, thr)
            rows.append({"features": fs_name, "model": name, "threshold": thr,
                         **{f"valid_{k}": v for k, v in m_va.items()},
                         **{f"test_{k}": v for k, v in m_te.items()}})
            test_scores[(fs_name, name)] = (s_te, thr)
            fitted[(fs_name, name)] = model
    results = pd.DataFrame(rows)

    # Choose on VALIDATION PR-AUC only (the test numbers just come along for the ride).
    best = results.loc[results["valid_pr_auc"].idxmax()]
    best_key = (best["features"], best["model"])
    s_best, thr_best = test_scores[best_key]
    ci = bootstrap_ci(y_te, s_best, thr_best, cfg["bootstrap_rounds"], seed)

    # SHAP on the best TREE model of the chosen feature set (TreeExplainer is exact and fast).
    tree_rows = results[(results["features"] == best["features"]) & (results["model"] != "Logistic Regression")]
    shap_name = tree_rows.loc[tree_rows["valid_pr_auc"].idxmax(), "model"]
    shap_model = fitted[(best["features"], shap_name)]
    cols = feature_sets[best["features"]]
    sv = shap.TreeExplainer(shap_model).shap_values(Xc.iloc[te][cols])
    if isinstance(sv, list):
        sv = sv[1]
    if np.ndim(sv) == 3:
        sv = sv[..., 1]
    shap_mean = pd.Series(np.abs(sv).mean(axis=0), index=cols).sort_values(ascending=False)

    # ---- outputs
    results.round(4).to_csv(out / "results.csv", index=False)
    ranks.head(40).round(1).to_csv(out / "wefr_ranking_top40.csv")
    plot_pr_curves(y_te, {n: test_scores[(best["features"], n)][0] for n in MODEL_COLORS}, out / "figures" / "pr_curves_test.png")
    plot_shap_bar(shap_mean, shap_name, out / "figures" / "shap_top15.png")
    plot_timeline(y, ts, (tr, va, te), out / "figures" / "fail_rate_timeline.png")

    view = results[results["features"] == best["features"]][
        ["model", "valid_pr_auc", "test_pr_auc", "test_roc_auc", "test_recall", "test_precision", "test_false_alarm_rate", "test_tp", "test_fp", "test_fn"]
    ].copy()
    for c in view.columns[1:7]:
        view[c] = view[c].map(lambda v: f"{v:.3f}")
    comparison = split_comparison(X, y, cfg)
    comparison.to_csv(out / "random_vs_time_split.csv", index=False)
    summary = {
        "splits": split_info,
        "cleaning": cleaner.report_,
        "best": {"features": best["features"], "model": best["model"], "threshold": round(thr_best, 4),
                 **{k: round(float(best[f"test_{k}"]), 3) for k in ["pr_auc", "roc_auc", "recall", "precision", "false_alarm_rate"]},
                 "ci95": {k: [round(a, 3), round(b, 3)] for k, (a, b) in ci.items()}},
        "shap_model": shap_name,
        "shap_top10": [str(c) for c in shap_mean.index[:10]],
        "wefr_top10": [str(c) for c in ranks.index[:10]],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "results_table.md").write_text(
        f"Feature set chosen on validation: **{best['features']}**  \n"
        f"Alarm threshold per model: set on validation so ≤{cfg['threshold']['max_false_alarm_rate']:.0%} of good runs are flagged.\n\n"
        + md_table(view) + "\n\n**Random vs time-based evaluation (ROC-AUC):**\n\n"
        + md_table(comparison) + "\n", encoding="utf-8")
    print(comparison.to_string(index=False))

    # ---- console readout
    print(json.dumps(summary, indent=2))
    print("\nAll combinations (test metrics):")
    print(results[["features", "model", "valid_pr_auc", "test_pr_auc", "test_roc_auc", "test_recall", "test_precision", "test_false_alarm_rate"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
