"""Stage 7 - evaluate: drive-level precision / recall / F0.5 like the WEFR paper, weighted to the fleet.

DRIVE level (what operators act on, and what the paper reports):
  * every drive is scored daily during the evaluation period
  * a drive is "predicted failed" on its FIRST alarm day (score > threshold); after that it would be
    pulled for inspection, so later days do not matter
  * that prediction is correct (TP) if the drive really fails within `horizon` days of the first
    alarm (= the first-alarm row has label 1); otherwise it is a false alarm (FP)
  * recall = TP / drives that had at least one label-1 day in the period
  * F0.5 weighs precision twice as much as recall (paper: replacing a healthy SSD costs more than
    missing a failing one)
ROW level (each drive-day is a prediction): PR-AUC as a threshold-free ranking check.

Weights: all failed drives are kept but only a sample of healthy drives, so every healthy row
carries weight = 1 / sampling fraction ("stands for N real drives"). FP counts - and therefore
precision - are weighted; recall involves only failing drives and is unaffected.
Accuracy is never reported: "always healthy" would be >99.7% accurate.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def fbeta(p: float, r: float, beta: float = 0.5) -> float:
    return (1 + beta**2) * p * r / (beta**2 * p + r) if p + r else 0.0


class DriveCurve:
    """TP / FP / positives at ANY threshold, computed once per (period, model) - vectorized.

    Row i is a drive's first alarm at threshold t  <=>  prevmax_i <= t < score_i, where prevmax_i is
    the highest score of that drive on earlier days. So TP(t) = sum of label-1 weights over such
    rows, which is two cumulative sums - no loop over thresholds or drives.
    """

    def __init__(self, df: pd.DataFrame, score: np.ndarray):
        d = pd.DataFrame({"disk_id": df["disk_id"].to_numpy(), "ds": df["ds"].to_numpy(), "s": score,
                          "y": df["label"].to_numpy(), "w": df["weight"].to_numpy(dtype="float64")}).sort_values(["disk_id", "ds"])
        prev = d.groupby("disk_id", sort=False)["s"].cummax().groupby(d["disk_id"], sort=False).shift(1)
        d["prev"] = prev.fillna(-np.inf).to_numpy()
        cand = d[d["s"] > d["prev"]]                       # only these rows can ever be a first alarm
        self._parts = {}
        for y in (0, 1):
            c = cand[cand["y"] == y]
            self._parts[y] = (np.sort(c["prev"].to_numpy()), np.sort(c["s"].to_numpy()),
                              c.sort_values("prev")["w"].to_numpy(), c.sort_values("s")["w"].to_numpy())
        self.positives = float(d.loc[d["y"] == 1].groupby("disk_id")["w"].first().sum())
        self.scores = d["s"].to_numpy()

    def _count(self, y: int, t: np.ndarray) -> np.ndarray:
        prev, s, w_prev, w_s = self._parts[y]
        cw_prev = np.concatenate([[0], np.cumsum(w_prev)])
        cw_s = np.concatenate([[0], np.cumsum(w_s)])
        # float64 weights keep cumulative sums exact enough; clip removes ~1e-9 rounding residue
        return np.maximum(cw_prev[np.searchsorted(prev, t, side="right")] - cw_s[np.searchsorted(s, t, side="right")], 0.0)

    def at(self, t) -> dict:
        t = np.atleast_1d(np.asarray(t, dtype=float))
        tp, fp = self._count(1, t), self._count(0, t)
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec = tp / self.positives if self.positives else np.zeros_like(tp)
        return {"threshold": t, "tp": tp, "fp": fp, "precision": prec, "recall": rec}

    def candidates(self, n: int = 500) -> np.ndarray:
        return np.unique(np.quantile(self.scores, np.linspace(0.5, 1, n)))


def best_f05_threshold(curve: DriveCurve) -> float:
    c = curve.at(curve.candidates())
    f = np.array([fbeta(p, r) for p, r in zip(c["precision"], c["recall"])])
    return float(c["threshold"][int(np.argmax(f))])


def threshold_for_precision(curve: DriveCurve, target: float) -> float:
    """Lowest threshold (= most recall) whose drive-level precision reaches `target`, with >= 3
    true alarms so one lucky drive cannot set it. No such threshold -> alarm on nothing."""
    c = curve.at(curve.candidates(2000))
    ok = np.where((c["precision"] >= target) & (c["tp"] >= 3))[0]
    return float(c["threshold"][ok.min()]) if len(ok) else float("inf")


def threshold_for_recall(curve: DriveCurve, target: float) -> float:
    """Highest threshold whose drive-level recall still reaches `target` (paper's fixed-recall setup)."""
    c = curve.at(curve.candidates(2000))
    ok = np.where(c["recall"] >= target)[0]
    return float(c["threshold"][ok.max()]) if len(ok) else float(c["threshold"].min())


def row_metrics(df: pd.DataFrame, score: np.ndarray) -> dict:
    y, w = df["label"].to_numpy(), df["weight"].to_numpy()
    if y.sum() in (0, len(y)):
        return {"row_pr_auc": np.nan, "row_roc_auc": np.nan}
    return {"row_pr_auc": average_precision_score(y, score, sample_weight=w),
            "row_roc_auc": roc_auc_score(y, score, sample_weight=w)}
