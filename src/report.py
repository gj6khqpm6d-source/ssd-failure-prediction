"""Innovation 3 (part 2) - the auto-generated monthly HTML report.   (Week 4)

One self-contained file (CSS + figures embedded, no internet needed), written by run.py to
reports/monthly/<YYYY-MM>/report.html. Sections:
  1. headline numbers       drives scored, ALARM / WATCH counts, backfill precision & recall
  2. per drive model        what validation promised vs. what really happened (if known)
  3. figures                new alerts per day; caught / missed / false alarms per drive model
  4. alert list             top drives per model with plain-language SHAP reasons
  5. how to read / limits   so an engineer can trust (or distrust) the numbers
"""
import base64
import html
import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ["MA1", "MA2", "MB1", "MB2", "MC1", "MC2"]
# fixed categorical order (same entity -> same colour in every figure)
COLOR = dict(zip(MODELS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


# ------------------------------------------------------------------------- figures
def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_alerts_per_day(results: list[dict], month: str) -> str | None:
    days = pd.date_range(month + "-01", periods=pd.Period(month).days_in_month)
    series = {}
    for r in results:
        d = r["drives"]
        d = d[d["level"] != ""]
        if len(d):
            series[r["model"]] = d.groupby("first_alert_day").size().reindex(days, fill_value=0)
    if not series:
        return None
    fig, ax = plt.subplots(figsize=(9, 2.8))
    bottom = np.zeros(len(days))
    for m, s in series.items():
        ax.bar(days, s.values, bottom=bottom, color=COLOR[m], edgecolor="white", linewidth=1, label=m, width=0.85)
        bottom += s.values
    _style(ax, "New alerts per day (ALARM + WATCH), by drive model")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=len(series), loc="upper left", labelcolor=INK)
    fig.autofmt_xdate()
    fig.tight_layout()
    return _png(fig)


def fig_backfill(results: list[dict]) -> str | None:
    rows = [r for r in results if r["backfill"]]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(rows) + 1.3))
    labels = []
    for i, r in enumerate(rows):
        b = r["backfill"]
        alarm_tp, watch_tp = b["alarm"]["tp"], b["watch"]["tp"] - b["alarm"]["tp"]
        missed = b["failing_drives"] - b["watch"]["tp"]
        segs = [(alarm_tp, "#1baf7a", "Caught by ALARM"), (watch_tp, "#9fd9bf", "Caught by WATCH only"),
                (missed, "#c9c8c2", "Missed")]
        left = 0
        for v, c, lab in segs:
            ax.barh(i, v, left=left, color=c, edgecolor="white", linewidth=2, label=lab if i == 0 else None)
            left += v
        fp = b["watch"]["fp"]
        ax.text(left + max(b["failing_drives"] for b in [x["backfill"] for x in rows]) * 0.01, i,
                f"{b['failing_drives']} failing  ·  false alerts: {b['alarm']['fp']} ALARM, {fp - b['alarm']['fp']} WATCH",
                va="center", fontsize=8, color=INK)
        labels.append(r["model"])
    ax.set_yticks(range(len(rows)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(x["backfill"]["failing_drives"] for x in rows) * 1.6)
    _style(ax, "Backfill: drives that failed within 30 days of a scored day - caught or missed")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    return _png(fig)


# --------------------------------------------------------------------------- HTML
CSS = """
:root{--bg:#faf9f6;--card:#ffffff;--ink:#1f1f1e;--muted:#6b6a64;--line:#e4e3de;--accent:#2a78d6;
--alarm:#c2410c;--alarm-bg:#fdeee6;--watch:#8a6100;--watch-bg:#fbf3dc;--good:#0f7a52}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#181817;--card:#222220;--ink:#ecebe6;
--muted:#a3a29b;--line:#3a3936;--accent:#6aa5ec;--alarm:#f08a5d;--alarm-bg:#3b241a;--watch:#e6c15c;--watch-bg:#332c17;--good:#4fc796}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 10px}h3{font-size:15px;margin:22px 0 6px}
.sub{color:var(--muted);margin:0 0 20px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}.kpi .l{color:var(--muted);font-size:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:500;font-size:12px}td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.tag{display:inline-block;border-radius:4px;padding:0 6px;font-size:11px;font-weight:600}
.ALARM{color:var(--alarm);background:var(--alarm-bg)}.WATCH{color:var(--watch);background:var(--watch-bg)}
.fig{background:#fff;border-radius:10px;border:1px solid var(--line);padding:8px;margin:10px 0}.fig img{width:100%;display:block}
.note{color:var(--muted);font-size:13px}ul{padding-left:20px}code{font-size:12px}
.reason{font-size:12px;color:var(--muted)}.ok{color:var(--good)}
"""


def _pct(x) -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.0%}"


def _thr(x) -> str:
    return "none" if not np.isfinite(x) else f"{x:.3f}"


def _model_table(results: list[dict], has_backfill: bool) -> str:
    head = ("<tr><th>Drive model</th><th>Drives scored</th><th>ALARM</th><th>WATCH</th>"
            "<th>Validation promise (ALARM)<br>precision / recall</th>")
    if has_backfill:
        head += ("<th>Failing drives</th><th>ALARM: real precision / recall</th>"
                 "<th>ALARM+WATCH: precision / recall</th><th>Median warning</th>")
    rows = [head + "</tr>"]
    for r in results:
        b, v, d = r["bundle"], r["bundle"]["valid"], r["drives"]
        n_alarm, n_watch = int((d["level"] == "ALARM").sum()), int((d["level"] == "WATCH").sum())
        promise = (f"{_pct(v['alarm_precision'])} / {_pct(v['alarm_recall'])}" if np.isfinite(b["alarm_threshold"])
                   else "no threshold reaches the target → no ALARMs")
        row = (f"<tr><td><b>{r['model']}</b></td><td class=n>{len(d):,}</td><td class=n>{n_alarm:,}</td>"
               f"<td class=n>{n_watch:,}</td><td>{promise}</td>")
        if has_backfill:
            k = r["backfill"]
            if k:
                lead = k["alarm"]["lead_median_days"] if k["alarm"]["tp"] else k["watch"]["lead_median_days"]
                row += (f"<td class=n>{k['failing_drives']:,}</td>"
                        f"<td>{_pct(k['alarm']['precision']) if k['alarm']['alerts'] else '–'} / {_pct(k['alarm']['recall'])}</td>"
                        f"<td>{_pct(k['watch']['precision']) if k['watch']['alerts'] else '–'} / {_pct(k['watch']['recall'])}</td>"
                        f"<td class=n>{'–' if lead is None else f'{lead:.0f} day(s)'}</td>")
            else:
                row += "<td colspan=4>–</td>"
        rows.append(row + "</tr>")
    return "<table>" + "".join(rows) + "</table>"


def _alert_table(r: dict, top_n: int, has_backfill: bool) -> str:
    d = r["drives"]
    d = d[d["level"] != ""].merge(r["reasons"], on="disk_id", how="left").head(top_n)
    if d.empty:
        return f"<p class=note>{r['model']}: no alerts this month.</p>"
    head = "<tr><th>Level</th><th>Drive (disk_id)</th><th>First alert</th><th>Max score</th><th>Top reasons (SHAP)</th>"
    head += "<th>Outcome (backfill)</th>" if has_backfill else ""
    rows = [head + "</tr>"]
    for _, x in d.iterrows():
        why = html.escape(x["reasons"]) if isinstance(x["reasons"], str) and x["reasons"] else "–"
        row = (f"<tr><td><span class='tag {x['level']}'>{x['level']}</span></td><td class=n>{x['disk_id']}</td>"
               f"<td class=n>{x['first_alert_day']:%Y-%m-%d}</td><td class=n>{x['max_score']:.2f}</td>"
               f"<td class=reason>{why.replace('; ', '<br>')}</td>")
        if has_backfill:
            fd = x.get("failure_date")
            if pd.notna(fd) and 0 <= (fd - x["first_alert_day"]).days <= 30:
                row += f"<td class=ok>failed {fd:%m-%d} ({(fd - x['first_alert_day']).days} d later)</td>"
            else:
                row += "<td class=note>no failure within 30 d</td>"
        rows.append(row + "</tr>")
    more = int((r["drives"]["level"] != "").sum()) - len(d)
    tail = f"<p class=note>+ {more:,} more in <code>alerts.csv</code></p>" if more > 0 else ""
    return "<table>" + "".join(rows) + "</table>" + tail


def build_report(month: str, results: list[dict], cfg: dict, out_path, runtime_s: float) -> None:
    """results: one dict per drive model with keys model, bundle, drives, reasons, backfill."""
    has_backfill = any(r["backfill"] for r in results)
    n_drives = sum(len(r["drives"]) for r in results)
    n_alarm = sum(int((r["drives"]["level"] == "ALARM").sum()) for r in results)
    n_watch = sum(int((r["drives"]["level"] == "WATCH").sum()) for r in results)
    kpis = [(f"{n_drives:,}", "drives scored (whole fleet)"), (f"{n_alarm:,}", "ALARM - pull / replace"),
            (f"{n_watch:,}", "WATCH - check, move data off")]
    if has_backfill:
        tp = sum(r["backfill"]["alarm"]["tp"] for r in results if r["backfill"])
        fp = sum(r["backfill"]["alarm"]["fp"] for r in results if r["backfill"])
        fail = sum(r["backfill"]["failing_drives"] for r in results if r["backfill"])
        kpis += [(_pct(tp / (tp + fp)) if tp + fp else "–", "ALARM precision (backfill)"),
                 (_pct(tp / fail) if fail else "–", f"ALARM recall ({fail:,} failing drives)")]
    p = results[0]["bundle"]["period"]
    fig1, fig2 = fig_alerts_per_day(results, month), fig_backfill(results)
    figs = "".join(f"<div class=fig><img alt='{a}' src='data:image/png;base64,{f}'></div>"
                   for f, a in [(fig1, "new alerts per day"), (fig2, "caught vs missed per drive model")] if f)
    backfill_txt = ("<p class=note><b>Backfill</b>: the 30 days after this month are in the data, so every alert "
                    "is checked against the real failure tickets. These outcomes were <b>not</b> known when the "
                    "alerts were raised and are shown only to measure the system.</p>") if has_backfill else (
                    "<p class=note>Outcome not yet known: the data ends less than 30 days after this month.</p>")
    alerts = "".join(f"<h3>{r['model']}</h3>" + _alert_table(r, cfg["monthly"]["report_top_n"], has_backfill)
                     for r in results)
    body = f"""<main>
<h1>SSD fleet health report · {month}</h1>
<p class=sub>Generated {datetime.now():%Y-%m-%d %H:%M} by <code>python run.py --month {month}</code> in {runtime_s / 60:.1f} min ·
Alibaba daily SMART (DSN'21) · {cfg['monthly']['algorithm'].replace('_', ' ')} trained on {p['train'][0]} → {p['train'][1]},
thresholds from validation {p['valid'][0]} → {p['valid'][1]} (nothing from {month} or later)</p>
<div class=kpis>{''.join(f"<div class=kpi><div class=v>{v}</div><div class=l>{l}</div></div>" for v, l in kpis)}</div>

<h2>By drive model</h2>
<div class=card>{_model_table(results, has_backfill)}</div>
{backfill_txt}
{figs}

<h2>Alert list</h2>
<p class=note>Sorted by highest score in the month. Reasons = the features that pushed this drive's score up most
(SHAP) on its first alert day, with the value seen. Full list: <code>alerts.csv</code>; every scored drive:
<code>scored_drives.csv</code>.</p>
<div class=card>{alerts}</div>

<h2>How to read this report</h2>
<ul>
<li><b>ALARM</b>: the threshold reached ≥ {cfg['evaluate']['target_precision']:.0%} drive-level precision on validation
and is no looser than the best-F0.5 point there - "pull the drive". <b>WATCH</b>: ≥ {cfg['monthly']['watch_precision']:.0%} on validation - "check it,
move data off first". A drive model with no reliable threshold gets no alerts rather than a flood of false ones.</li>
<li><b>Warning time is short</b> (Week 3): most true alerts fire 0-1 days before the failure ticket, when a burst of
bad blocks appears. Treat ALARM as "failing now, drain it today", not as a 30-day forecast.</li>
<li><b>Validation vs. reality</b>: validation precision is estimated on a sample (6,000 healthy drives per model, re-weighted);
the backfill numbers here use every drive and are exact. Failure mix changes month to month, so the two can differ.</li>
<li><b>Reasons are associations, not root causes</b>: SMART attribute meanings differ between vendors; confirm with failure analysis.</li>
</ul>
</main>"""
    doc = (f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
           f"<title>SSD Fleet Report {month}</title><style>{CSS}</style></head><body>{body}</body></html>")
    out_path.write_text(doc, encoding="utf-8")
