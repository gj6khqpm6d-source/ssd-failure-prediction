"""Figures for the Week-2 readout.   python -m src.figures_week2   (after python -m src.train)

1. pr_curves_drive_level.png - drive-level precision vs recall per drive model (3 test months pooled),
   one line per algorithm, the paper's WEFR result as a marker.
2. smart_visibility.png     - share of failing vs healthy drives whose NAND error counters changed
   in the 30 days before - the ceiling on what any SMART-based model can catch.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import ROOT, load_config

COLORS = {"Logistic Regression": "#2a78d6", "Random Forest": "#eb6834", "XGBoost": "#1baf7a", "LightGBM": "#eda100"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def pr_curves(cfg, out):
    ev = cfg["evaluate"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), dpi=150, sharex=True, sharey=True)
    for ax, model in zip(axes.flat, ["MA1", "MA2", "MB1", "MB2", "MC1", "MC2"]):
        c = pd.read_csv(ROOT / cfg["paths"]["reports"] / "week2" / f"pr_curve_{model}.csv")
        pooled = c.groupby(["algorithm", "threshold"], sort=False)[["tp", "fp", "failed"]].sum().reset_index()
        failed = c.groupby("month")["failed"].first().sum()
        for algo, color in COLORS.items():
            d = pooled[pooled["algorithm"] == algo]
            d = d[(d["tp"] + d["fp"]) > 0]
            ax.plot(d["tp"] / failed, d["tp"] / (d["tp"] + d["fp"]), color=color, linewidth=2, label=algo)
        ax.scatter([ev["paper_recall"][model]], [ev["paper_precision"][model]], s=60, marker="D",
                   color=INK, zorder=5, label="Paper (WEFR + RF)")
        style(ax, f"{model}  ·  {failed:.0f} failed drives in test")
        ax.set_xlim(0, 0.8)
        ax.set_ylim(0, 1)
    for ax in axes[1]:
        ax.set_xlabel("Recall (share of failing drives caught)", color=MUTED, fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Precision (share of alarms that fail)", color=MUTED, fontsize=8)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Drive-level precision vs recall, test months Sep-Nov 2019 (whole-fleet false alarms)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(out)
    plt.close(fig)


# NAND / media error counters (where a vendor reports them): reallocated sectors, spare blocks, program
# and erase fails, reserved blocks used, end-to-end, uncorrectable, pending, offline-uncorrectable, CRC
ERROR_ATTRS = ["5", "170", "171", "172", "180", "181", "182", "183", "184", "187", "195", "196", "197", "198", "199"]


def compute_visibility(cfg) -> pd.DataFrame:
    """Per drive model, test months: share of failing (label-1) vs healthy drives with any error
    counter non-zero, and with any error counter CHANGING over 30 days."""
    rows = []
    t0, t1 = cfg["split"]["test_months"][0] + "-01", pd.Timestamp(cfg["split"]["test_months"][-1] + "-01") + pd.offsets.MonthBegin(1)
    for model in ["MA1", "MA2", "MB1", "MB2", "MC1", "MC2"]:
        t = pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"features_{model}.parquet")
        te = t[(t["ds"] >= t0) & (t["ds"] < t1)]
        lvl = [c for c in te.columns if c.count("_") == 1 and c.startswith("r_") and c.split("_")[1] in ERROR_ATTRS]
        lvl_up = [c for c in lvl if c.split("_")[1] not in ("170", "180")]   # 170/180 count spare blocks DOWN
        chg = [c + "_d30" for c in lvl if c + "_d30" in te.columns]
        pos, hea = te[te["label"] == 1], te[te["failure_date"].isna()]

        def share(d, cols, changed):
            x = d[cols].fillna(0)
            hit = (x.abs() > 0) if changed else (x > 0)
            return hit.any(axis=1).groupby(d["disk_id"].to_numpy()).any().mean()

        rows.append({"model": model, "failing_drives": pos["disk_id"].nunique(),
                     "failing: error counter >0": share(pos, lvl_up, False),
                     "healthy: error counter >0": share(hea, lvl_up, False),
                     "failing: any counter changed in 30d": share(pos, chg, True),
                     "healthy: any counter changed in 30d": share(hea, chg, True),
                     "counters_used": " ".join(c.split("_")[1] for c in lvl)})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(ROOT / cfg["paths"]["reports"] / "week2" / "smart_visibility.csv", index=False)
    return out


def visibility(cfg, out):
    v = pd.read_csv(ROOT / cfg["paths"]["reports"] / "week2" / "smart_visibility.csv")
    v = v[v["model"] != "MA1"]                              # 2 failing drives: not meaningful
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
    x = range(len(v))
    w = 0.38
    a = ax.bar([i - w / 2 for i in x], v["failing: any counter changed in 30d"], w, color="#eb6834",
               edgecolor="white", linewidth=2, label="Failing drives (30 days before failure)")
    b = ax.bar([i + w / 2 for i in x], v["healthy: any counter changed in 30d"], w, color="#2a78d6",
               edgecolor="white", linewidth=2, label="Healthy drives (same months)")
    for bars in (a, b):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.0%}",
                    ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(list(x), [f"{m}\n({n} failing)" for m, n in zip(v["model"], v["failing_drives"])])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 0.6)
    style(ax, "Share of drives whose NAND error counters changed in the last 30 days (Sep-Nov 2019)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    cfg = load_config()
    figs = ROOT / cfg["paths"]["reports"] / "week2" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    print(compute_visibility(cfg).round(3).to_string(index=False))
    pr_curves(cfg, figs / "pr_curves_drive_level.png")
    visibility(cfg, figs / "smart_visibility.png")
    print("figures written to", figs)


if __name__ == "__main__":
    main()
