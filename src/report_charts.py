"""Charts for the monthly alarm report. They only draw numbers that src/collect.py has already time-locked."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.evidence import PATTERNS

INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#dedcd6", "#2a78d6"
COLOR = {"jump": BLUE, "recent": "#eb6834", "slow": "#1baf7a", "flat": "#a5a39b", "unknown": "#dedcd6"}


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def alarms_per_day(cur: pd.DataFrame, days: pd.DatetimeIndex, gaps: list, path) -> None:
    """cur: first_alarm_day, pattern. Days without any log are shaded, so they are not read as zero alarms."""
    fig, ax = plt.subplots(figsize=(9, 3))
    bottom = pd.Series(0, index=days)
    for k, name in PATTERNS.items():
        n = cur.loc[cur["pattern"] == k].groupby("first_alarm_day").size().reindex(days, fill_value=0)
        if n.sum():
            ax.bar(days, n, bottom=bottom, width=0.8, color=COLOR[k], edgecolor="white", linewidth=1, label=f"{name} ({n.sum()})")
            bottom = bottom + n
    for i, g in enumerate(gaps):
        ax.axvspan(g - pd.Timedelta(hours=12), g + pd.Timedelta(hours=12), facecolor="none", edgecolor=MUTED, hatch="///",
                   linewidth=0, alpha=0.6, label="No logs" if i == 0 else None)
    _style(ax, "First alarm of the month, per day (the first day also repeats ongoing alarms)")
    ax.grid(axis="y", color=GRID)
    ax.set_xticks(days[::4], [f"{d:%m-%d}" for d in days[::4]])
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
    _save(fig, path)


def factor_ranking(rows: list[dict], path) -> None:
    """rows: name, auc, lo, hi, strength. Dot = AUC, line = 90% interval, 0.5 = no separation."""
    rows = sorted(rows, key=lambda r: abs(r["auc"] - 0.5))
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(rows) + 1.2))
    for i, r in enumerate(rows):
        c = "#a5a39b" if r["strength"] == "none shown" else BLUE
        ax.plot([r["lo"], r["hi"]], [i, i], color=c, linewidth=2)
        ax.plot(r["auc"], i, "o", color=c, markersize=8, markeredgecolor="white")
        ax.text(1.02, i, f"{r['auc']:.2f}  {r['strength']}", va="center", fontsize=8, color=INK)
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle="--")
    ax.set_yticks(range(len(rows)), [r["name"] for r in rows])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("AUC    left: lower in real alarms    0.5: no separation    right: higher in real alarms", fontsize=8, color=MUTED)
    _style(ax, "How well each factor separates real from false alarms (judged alarms, 90% interval)")
    ax.grid(axis="x", color=GRID)
    ax.tick_params(axis="y", colors=INK)
    _save(fig, path)


def tickets_per_month(counts: pd.Series, path) -> None:
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.bar(range(len(counts)), counts, width=0.55, color=BLUE)
    for i, v in enumerate(counts):
        ax.text(i, v, f"{v}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(counts)), counts.index)
    ax.set_ylim(0, counts.max() * 1.15)
    _style(ax, "Failure tickets per month")
    ax.grid(axis="y", color=GRID)
    _save(fig, path)
