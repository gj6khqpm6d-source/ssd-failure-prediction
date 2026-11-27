"""Innovation 1 - lead-time analysis: "how early can we trust the alarm?"   (Week 3)

    python -m src.leadtime        (after python -m src.train)

Uses the saved test scores (Sep-Nov 2019) and the per-month thresholds chosen on VALIDATION, i.e. the
alarms a deployed system would really have raised. Daily scores come from the model in force that month.

Questions:
  Q1 lead-time distribution - for drives that really fail, how many days before failure is the
     FIRST alarm?  Only drives failing 2019-10-01..2019-11-30 are used, so each has its full 30-day
     run-up inside the test period (a drive failing on Sep 3 could never show a 20-day lead).
  Q2 recall@L - share of those failing drives alarmed at least L days ahead (and not more than
     `horizon` ahead), for L = 0..30: the time an operator has to migrate data.
  Q3 precision vs. horizon H - an alarm is "right" if the drive fails within H days of the first alarm.
     If drives degrade slowly, a longer H turns many "false" alarms into early true ones.
  Q4 score trajectory - median score by days-to-failure for failing drives vs. healthy drives:
     when does the signal appear?
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ROOT, load_config

ALGO_KEY = {"Random Forest": "score_random_forest", "XGBoost": "score_xgboost",
            "LightGBM": "score_lightgbm", "Logistic Regression": "score_logreg"}
INK, MUTED, GRID, BLUE, ORANGE = "#1f1f1e", "#6b6a64", "#e4e3de", "#2a78d6", "#eb6834"


def first_alarms(scores: pd.DataFrame, thresholds: dict, col: str) -> pd.DataFrame:
    """First alarm per drive across the test months (each month uses its own threshold)."""
    s = scores.assign(thr=scores["month"].map(thresholds))
    alarms = s[s[col] > s["thr"]].sort_values("ds")
    first = alarms.groupby("disk_id").first()[["ds", "days_to_failure", "weight"]]
    return first.rename(columns={"ds": "alarm_day", "days_to_failure": "lead_days"})


def analyse(model: str, algo: str, cfg: dict) -> dict:
    rep = ROOT / cfg["paths"]["reports"]
    h = cfg["label"]["horizon_days"]
    scores = pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"test_scores_{model}.parquet")
    res = pd.read_csv(rep / "week2" / "results_by_month.csv")
    thr = res[(res["drive_model"] == model) & (res["algorithm"] == algo)].set_index("test_month")["threshold"].to_dict()
    col = ALGO_KEY[algo]
    first = first_alarms(scores, thr, col)

    # drives with a complete 30-day run-up inside the test period
    fd = scores.dropna(subset=["days_to_failure"]).groupby("disk_id").apply(
        lambda g: g["ds"].iloc[0] + pd.Timedelta(days=int(g["days_to_failure"].iloc[0])))
    t0 = pd.Timestamp(cfg["split"]["test_months"][0] + "-01")
    t_end = pd.Timestamp(cfg["split"]["test_months"][-1] + "-01") + pd.offsets.MonthBegin(1)
    full = fd[(fd >= t0 + pd.Timedelta(days=h)) & (fd < t_end)].index
    lead = first.reindex(full)["lead_days"]                   # NaN = never alarmed
    n = len(full)
    q1 = lead.dropna()
    recall_at = {L: float(((lead >= L) & (lead <= h)).sum() / n) if n else np.nan for L in range(0, h + 1)}

    # Q3 precision vs horizon H, over ALL first alarms (healthy drives weighted to the fleet)
    is_failed = first["lead_days"].notna()
    prec_h = {}
    for H in [7, 14, 30, 45, 60, 90]:
        right = first.loc[is_failed & (first["lead_days"] <= H), "weight"].sum()
        prec_h[H] = float(right / first["weight"].sum()) if len(first) else np.nan

    # Q4 score trajectory
    failing = scores[scores["days_to_failure"].between(0, 90)]
    traj = failing.groupby("days_to_failure")[col].agg(["median", lambda x: x.quantile(0.75)])
    traj.columns = ["median", "p75"]
    healthy_med = float(scores.loc[scores["days_to_failure"].isna(), col].median())

    return {"model": model, "algo": algo, "drives_full_runup": n, "alarmed": int(q1.notna().sum()),
            "alarmed_within_horizon": int(((q1 >= 0) & (q1 <= h)).sum()), "alarmed_too_early": int((q1 > h).sum()),
            "lead_median_days": float(q1[q1 <= h].median()) if (q1 <= h).any() else np.nan,
            "lead_p25_days": float(q1[q1 <= h].quantile(0.25)) if (q1 <= h).any() else np.nan,
            "lead_p75_days": float(q1[q1 <= h].quantile(0.75)) if (q1 <= h).any() else np.nan,
            "recall_at_L": recall_at, "precision_by_horizon": prec_h,
            "_lead": q1, "_traj": traj, "_healthy_median": healthy_med}


def style(ax, title, xl, yl):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xl, color=MUTED, fontsize=8)
    ax.set_ylabel(yl, color=MUTED, fontsize=8)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def plot(r: dict, out):
    h = 30
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=150)
    lead = r["_lead"]
    ax = axes[0]
    ax.hist(lead[lead <= h], bins=np.arange(0, h + 2) - 0.5, color=ORANGE, edgecolor="white", linewidth=1)
    if np.isfinite(r["lead_median_days"]):
        ax.axvline(r["lead_median_days"], color=INK, linewidth=1, linestyle="--")
        ax.text(r["lead_median_days"] + 0.5, ax.get_ylim()[1] * 0.9, f"median {r['lead_median_days']:.0f} d",
                fontsize=8, color=INK)
    style(ax, "Q1  First alarm: days before failure", "Days before failure", "Failing drives")
    ax.invert_xaxis()

    ax = axes[1]
    L = list(r["recall_at_L"].keys())
    ax.plot(L, list(r["recall_at_L"].values()), color=BLUE, linewidth=2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, max(0.05, max(r["recall_at_L"].values()) * 1.2))
    style(ax, "Q2  Recall with at least L days warning", "Minimum warning L (days)", "Failing drives caught")

    ax = axes[2]
    tr = r["_traj"]
    ax.plot(tr.index, tr["median"], color=ORANGE, linewidth=2, label="Failing drives, median")
    ax.plot(tr.index, tr["p75"], color=ORANGE, linewidth=1, linestyle=":", label="Failing drives, 75th pct")
    ax.axhline(r["_healthy_median"], color=BLUE, linewidth=2, label="Healthy drives, median")
    ax.invert_xaxis()
    style(ax, "Q4  Model score as failure approaches", "Days before failure", "Fail score")
    ax.legend(frameon=False, fontsize=7, labelcolor=INK)
    fig.suptitle(f"{r['model']} · {r['algo']} · alarms as deployed (thresholds from validation), Sep–Nov 2019",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)


def main():
    cfg = load_config()
    out = ROOT / cfg["paths"]["reports"] / "week3"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rows = []
    for model in ["MA2", "MB1", "MB2", "MC1", "MC2"]:   # MA1: 3 failures in test, skipped
        r = analyse(model, "Random Forest", cfg)
        plot(r, out / "figures" / f"leadtime_{model}.png")
        rows.append({k: v for k, v in r.items() if not k.startswith("_") and k not in ("recall_at_L", "precision_by_horizon")}
                    | {f"recall@{L}d": r["recall_at_L"][L] for L in (0, 3, 7, 14, 21, 30)}
                    | {f"precision@H{H}": v for H, v in r["precision_by_horizon"].items()})
    t = pd.DataFrame(rows)
    t.round(3).to_csv(out / "leadtime_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(3).T.to_string())


if __name__ == "__main__":
    main()
