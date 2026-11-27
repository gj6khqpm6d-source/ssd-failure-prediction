"""Innovation 2 - SHAP failure-mode discovery.   (Week 3)

    python -m src.explain          (after python -m src.train)

Idea (failure-analysis thinking): two drives can fail for different physical reasons - NAND wear-out,
a burst of bad blocks, uncorrectable read errors, or something SMART does not see at all
(controller / firmware / power). SHAP splits a drive's fail score into per-feature contributions,
so drives that fail "for the same reason" have similar SHAP vectors. Clustering those vectors finds
the failure modes without labels.

Steps per drive model:
 1. a DESCRIPTIVE model: regularised LightGBM on the whole 2-year period (downsampled 10:1), using the
    WEFR top-30 features. This is for explanation, not for measuring accuracy (that is Week 2).
 2. for every failed drive, take its LAST log before failure and compute the SHAP vector.
 3. k-means on the SHAP vectors; k = 2..6 chosen by silhouette score (fixed seed).
 4. describe each cluster: size, typical score, top features (mean SHAP), key raw counters,
    and WHEN its failures happened (a cluster concentrated in one month = a batch problem).
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.config import ROOT, load_config
from src.train import downsample_train

# Common meaning of SMART ids for SSDs. Vendors differ, so read these as "usually means".
SMART_NAMES = {
    "1": "read error rate", "5": "reallocated sectors", "9": "power-on hours", "12": "power cycles",
    "170": "reserved blocks available", "171": "program fail count", "172": "erase fail count",
    "173": "wear-levelling / erase count", "174": "unexpected power loss", "175": "power-loss protection",
    "177": "wear-range delta", "180": "unused reserved blocks", "181": "program fail (total)",
    "182": "erase fail (total)", "183": "runtime bad blocks", "184": "end-to-end errors",
    "187": "uncorrectable errors", "188": "command timeouts", "189": "high-fly writes",
    "190": "airflow temperature", "194": "temperature", "195": "ECC recovered", "196": "reallocation events",
    "197": "pending sectors", "198": "offline uncorrectable", "199": "CRC errors", "206": "flying height",
    "232": "available reserved space", "233": "media wear-out indicator", "241": "total LBAs written",
    "242": "total LBAs read",
}
SUFFIX = {"d1": "1-day change", "d7": "7-day change", "d30": "30-day change", "max7": "max 1-day jump (7 d)"}


def pretty(feature: str) -> str:
    """r_5_d7 -> 'reallocated sectors · 7-day change (raw)'."""
    parts = feature.split("_")
    kind, sid = parts[0], parts[1]
    name = SMART_NAMES.get(sid, f"SMART {sid}")
    extra = f" · {SUFFIX[parts[2]]}" if len(parts) > 2 else ""
    return f"{name}{extra} ({'raw' if kind == 'r' else 'norm'}, {sid})"


def explain_model(model: str, cfg: dict) -> dict:
    seed = cfg["seed"]
    rep = ROOT / cfg["paths"]["reports"]
    t = pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"features_{model}.parquet")
    ranking = rep / "week2" / f"wefr_ranking_{model}_{cfg['split']['test_months'][-1]}.csv"
    feats = list(pd.read_csv(ranking, index_col=0).index[: cfg["select"]["top_k"]])

    tr = downsample_train(t, cfg["train"]["healthy_to_failed_ratio"], seed)
    m = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
                       reg_lambda=5.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       random_state=seed, verbose=-1).fit(tr[feats], tr["label"])

    failed = t[t["days_to_failure"].notna()]
    last = failed.loc[failed.groupby("disk_id")["days_to_failure"].idxmin()].reset_index(drop=True)
    sv = shap.TreeExplainer(m).shap_values(last[feats])
    sv = sv[1] if isinstance(sv, list) else sv
    score = m.predict_proba(last[feats])[:, 1]

    # choose k by silhouette on a fixed sample
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(sv), min(len(sv), 4000), replace=False)
    sil = {}
    for k in range(2, 7):
        lab = KMeans(k, n_init=10, random_state=seed).fit_predict(sv[idx])
        sil[k] = float(silhouette_score(sv[idx], lab))
    k = max(sil, key=sil.get)
    km = KMeans(k, n_init=10, random_state=seed).fit(sv)
    last["cluster"] = km.labels_
    last["score"] = score
    shap_df = pd.DataFrame(sv, columns=feats)

    # order clusters by mean score (cluster 0 = most "visible" failure)
    order = last.groupby("cluster")["score"].mean().sort_values(ascending=False).index
    remap = {old: new for new, old in enumerate(order)}
    last["cluster"] = last["cluster"].map(remap)

    clusters = []
    for c, g in last.groupby("cluster"):
        mean_shap = shap_df.loc[g.index].mean().sort_values(ascending=False)
        clusters.append({
            "cluster": int(c), "drives": int(len(g)), "share": float(len(g) / len(last)),
            "median_score": float(g["score"].median()),
            "alarm_rate@0.5": float((g["score"] > 0.5).mean()),
            "top_features": [(pretty(f), round(float(v), 3)) for f, v in mean_shap.head(4).items()],
            "failure_months_top3": g["failure_date"].dt.to_period("M").astype(str).value_counts().head(3).to_dict(),
            "busiest_month_share": float(g["failure_date"].dt.to_period("M").value_counts(normalize=True).iloc[0]),
        })
    last[["disk_id", "failure_date", "days_to_failure", "score", "cluster"]].to_csv(
        rep / "week3" / f"failure_modes_{model}.csv", index=False)
    return {"model": model, "k": k, "silhouette": sil, "failed_drives": int(len(last)), "clusters": clusters,
            "_last": last, "_shap": shap_df, "_feats": feats}


def plot(r: dict, out):
    last, shap_df = r["_last"], r["_shap"]
    k = r["k"]
    top = shap_df.abs().mean().sort_values(ascending=False).head(8).index
    mean = shap_df.groupby(last["cluster"]).mean()[top]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6 + 0.25 * k), dpi=150, gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    lim = np.abs(mean.values).max()
    im = ax.imshow(mean.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(k), [f"Mode {c}  ({(last.cluster == c).sum()} drives)" for c in mean.index], fontsize=8)
    ax.set_xticks(range(len(top)), [pretty(f).replace(" (", "\n(") for f in top], fontsize=6, rotation=40, ha="right")
    for i in range(k):
        for j in range(len(top)):
            ax.text(j, i, f"{mean.values[i, j]:+.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(mean.values[i, j]) > lim * 0.6 else "#1f1f1e")
    ax.set_title("Mean SHAP per failure mode (red = pushes toward 'will fail')", loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03)

    ax = axes[1]
    month = last["failure_date"].dt.to_period("M")
    tab = pd.crosstab(month, last["cluster"]).sort_index()
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
    bottom = np.zeros(len(tab))
    for c in tab.columns:
        ax.bar(range(len(tab)), tab[c].values, bottom=bottom, color=palette[c], edgecolor="white",
               linewidth=0.5, label=f"Mode {c}")
        bottom += tab[c].values
    ax.set_xticks(range(0, len(tab), 3), [str(p) for p in tab.index[::3]], fontsize=7, rotation=45)
    ax.set_title("Failures per month by mode", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelsize=7)
    fig.suptitle(f"{r['model']} failure modes from SHAP (k={k}, silhouette {r['silhouette'][k]:.2f})",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out)
    plt.close(fig)


def main():
    cfg = load_config()
    out = ROOT / cfg["paths"]["reports"] / "week3"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    summary = []
    for model in ["MA1", "MA2", "MB1", "MB2", "MC1", "MC2"]:
        r = explain_model(model, cfg)
        plot(r, out / "figures" / f"failure_modes_{model}.png")
        summary.append({k: v for k, v in r.items() if not k.startswith("_")})
        print(f"\n== {model}: {r['failed_drives']} failed drives, k={r['k']} "
              f"(silhouette {', '.join(f'{k}:{v:.2f}' for k, v in r['silhouette'].items())})")
        for c in r["clusters"]:
            print(f"  Mode {c['cluster']}: {c['drives']:5d} drives ({c['share']:.0%}), median score {c['median_score']:.2f}, "
                  f"alarm@0.5 {c['alarm_rate@0.5']:.0%}, busiest month {c['busiest_month_share']:.0%} {list(c['failure_months_top3'])[:1]}")
            for f, v in c["top_features"][:3]:
                print(f"      {v:+.3f}  {f}")
    (out / "failure_modes_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
