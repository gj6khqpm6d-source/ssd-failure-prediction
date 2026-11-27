"""Draw a chart as SVG from a description. The description names signals and drives; code supplies every data point.

panel = {"chart", "signals": [...], "drives": [...], "days": 7..60, "reference": "none"|"fleet", "highlight": drive|null}
  line       values over time                       growth    change since the first log shown
  histogram  similar-age drives, one drive marked   position  today's value of drives against their typical range
  dumbbell   previous log -> today, per drive       events    one row per drive, a dot per change
  timeline   one drive, one row per signal, a dot per change (what moved first?)
  heatmap    drives x days, darker = larger change that day
  changes    one drive, a bar per log: how much the signal changed since the previous log
line, growth, changes and histogram of ONE drive become small tiles drawn by the report's own chart code; the rest is SVG.
Colours are the report's own CSS variables, so charts follow light and dark mode. Every point can be hovered.
After drawing, the SVG is read back: every point must be in the source data and at the right place.
"""
import json
import math
import sys
import xml.etree.ElementTree as ET
from html import escape

import numpy as np
import pandas as pd

from src.agent import combined
from src.agent.context import DayContext, label

#          signals  drives
CHARTS = {"line": ((1, 1), (1, 15)), "growth": ((1, 1), (1, 15)), "histogram": ((1, 1), (1, 1)), "position": ((1, 1), (2, 15)),
          "dumbbell": ((1, 1), (2, 15)), "events": ((1, 1), (2, 15)), "timeline": ((2, 6), (1, 1)), "heatmap": ((1, 1), (2, 15)), "changes": ((1, 1), (1, 1)), **combined.COMBINED}
TIME = {"line", "growth", "events", "timeline", "heatmap", "changes"}
SERIES = ["var(--s1)", "var(--s2)", "var(--s3)"]                     # validated for colour blindness, light and dark
UNIT = {"r_190": "°C, usual unit", "r_194": "°C, usual unit", "r_241": "LBAs", "r_242": "LBAs", "writes": "LBAs per day",
        "r_177": "vendor unit", "r_244": "vendor unit", "r_245": "vendor unit"}
W, RIGHT, ROW = 900, 30, 22


def unit(c: str) -> str:
    return UNIT.get(c, "count")


def fm(v: float) -> str:
    a = abs(v)
    for size, u in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if a >= size:
            return f"{v / size:.3g}{u}"
    return f"{v:,.0f}" if float(v).is_integer() or a >= 1000 else f"{v:.3g}"


def check_panel(p: dict, ctx: DayContext) -> list[str]:
    if set(p) != {"chart", "signals", "drives", "days", "reference", "highlight"}:
        return ["a panel needs exactly chart, signals, drives, days, reference, highlight"]
    h = p["highlight"]
    if not isinstance(p["chart"], str) or not isinstance(p["reference"], str) or not (h is None or type(h) is int):
        return ["chart and reference are texts; highlight is a drive number or null"]
    if p["chart"] not in CHARTS:
        return [f"unknown chart {p['chart']!r}; use one of {sorted(CHARTS)}"]
    bad, ((s0, s1), (d0, d1)) = [], CHARTS[p["chart"]]
    for k, lo, hi in (("signals", s0, s1), ("drives", d0, d1)):
        v = p[k]
        if not isinstance(v, list) or not lo <= len(v) <= hi or len({str(x) for x in v}) != len(v):
            bad.append(f"{p['chart']}: {lo} to {hi} different {k}")
    if bad:
        return bad
    if any(not isinstance(d, int) or isinstance(d, bool) or d not in ctx.drives for d in p["drives"]):
        return ["drives must be drives of this report"]
    if any(not isinstance(s, str) or s not in ctx.signals for s in p["signals"]):
        return [f"unknown signal in {p['signals']}"]
    if not isinstance(p["days"], int) or isinstance(p["days"], bool) or not 7 <= p["days"] <= 60:
        return ["days must be a whole number from 7 to 60"]
    if p["days"] < 60 and p["chart"] in ("line", "growth") and p["signals"][0] not in ctx.data["signals"]:
        bad.append(f"{p['signals'][0]} is not in the report, so a short window would hide its history; use 60 days")
    if p["reference"] not in ("none", "fleet") or (p["reference"] == "fleet" and p["chart"] not in ("line", "together")):
        bad.append("reference is 'none', or 'fleet' for a line or together chart")
    if p["chart"] in combined.COMBINED:
        return bad + combined.check(p, ctx)
    if p["highlight"] is not None and (p["chart"] not in ("line", "growth") or p["highlight"] not in p["drives"]):
        bad.append("highlight is null, or one of the drives of a line or growth chart")
    if p["chart"] in ("line", "growth") and len(p["drives"]) > 3 and p["highlight"] is None:
        bad.append("more than three drives need a highlight; the others become grey context")
    if not bad and p["chart"] in TIME | {"dumbbell"}:
        gone = [(d, s) for d in p["drives"] for s in p["signals"] if ctx.series(d, s, p["days"]).notna().sum() < 2]
        if gone:
            bad.append(f"fewer than two values for {gone}")
    if not bad and p["chart"] in ("histogram", "position", "dumbbell"):
        v = ctx.fleet_day.set_index("disk_id")[p["signals"][0]]
        gone = [d for d in p["drives"] if d not in v.index or not np.isfinite(v[d])]
        if gone:
            bad.append(f"no value today for drives {gone}")
    return bad


class Canvas:
    def __init__(self):
        self.out, self.texts = [], []

    def add(self, tag, inner="", **a):
        at = " ".join(f'{k.rstrip("_").replace("_", "-")}="{escape(str(v))}"' for k, v in a.items())
        self.out.append(f"<{tag} {at}>{inner}</{tag}>")

    def text(self, x, y, s, anchor="start", size=12, fill="var(--ink2)", weight=400, box=True):
        w = len(s) * size * .56
        x0 = x - (w if anchor == "end" else w / 2 if anchor == "middle" else 0)
        if box:
            self.texts.append((x0, y - size * .8, x0 + w, y + size * .2, s))
        self.add("text", escape(s), x=f"{x:.1f}", y=f"{y:.1f}", text_anchor=anchor, font_size=size, fill=fill, font_weight=weight)

    def point(self, x, y, color, tip, r=4, opacity=1, **data):
        t = f"<title>{escape(tip)}</title>"
        self.add("circle", t, cx=f"{x:.3f}", cy=f"{y:.3f}", r=r, fill=color, stroke="var(--card)", stroke_width=1.5, opacity=opacity, class_="pt",
                 **{f"data_{k}": v for k, v in data.items()})

    def problems(self, h) -> list[str]:
        bad = [f"text outside the picture: {t[4][:30]!r}" for t in self.texts if t[0] < -1 or t[2] > W + 1 or t[1] < -1 or t[3] > h + 1]
        for i, a in enumerate(self.texts):
            for b in self.texts[i + 1:]:
                if a[0] < b[2] - 1 and b[0] < a[2] - 1 and a[1] < b[3] - 1 and b[1] < a[3] - 1:
                    bad.append(f"texts overlap: {a[4][:25]!r} and {b[4][:25]!r}")
        return bad


def ticks(lo, hi, n=4) -> list[float]:
    raw = (hi - lo) / n or 1
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return [round(k * step, 10) for k in range(math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9) + 1)]


def scale(a, b, p0, p1):
    return lambda v: p0 + (v - a) / (b - a) * (p1 - p0)


def _gap_shade(cv, ctx, p, x, half, y0, y1):
    g = ctx.gaps(p["days"])
    for d in g:
        cv.add("rect", "<title>no logs for the whole fleet</title>", x=f"{x(d) - half:.1f}", y=y0, width=f"{2 * half:.1f}", height=y1 - y0,
               fill="var(--line)", opacity=.75)
    if g:
        cv.text((x(g[0]) + x(g[-1])) / 2, y0 - 4, "no logs", "middle", 11)


def _date_axis(cv, dates, x, y):
    for d, an in ((dates[0], "start"), (dates[len(dates) // 2], "middle"), (dates[-1], "end")):
        cv.text(x(d), y, f"{d:%d %b}" + (" (report day)" if d == dates[-1] else ""), an)


def _legend(cv, items, y):
    x = W - RIGHT
    for name, col in reversed(items):
        x -= len(name) * 6.8
        cv.text(x, y, name)
        cv.add("rect", x=x - 15, y=y - 8, width=10, height=10, rx=2, fill=col)
        x -= 30


def _changes(s: pd.Series):
    v = s.dropna()
    d = v.diff()
    return [(k, v.index[v.index.get_loc(k) - 1], float(d[k])) for k in d.index[d.notna() & (d != 0)]]


def _rows_axis(cv, names, left, y0):
    for i, n in enumerate(names):
        cv.text(left - 10, y0 + i * ROW + ROW / 2 + 4, n, "end", fill="var(--ink)")
        cv.add("line", x1=left, x2=W - RIGHT, y1=y0 + i * ROW + ROW / 2, y2=y0 + i * ROW + ROW / 2, stroke="var(--line)")


def _value_axis(cv, lo, hi, x, y0, y1):
    for t in ticks(lo, hi):
        cv.add("line", x1=f"{x(t):.1f}", x2=f"{x(t):.1f}", y1=y0, y2=y1, stroke="var(--line)")
        cv.text(x(t), y1 + 15, fm(t), "middle")


def _panel(p: dict, ctx: DayContext, top: float) -> tuple[Canvas, float, dict]:
    """Returns the drawing, its height, and the scale needed to read the points back."""
    if p["chart"] in combined.COMBINED:
        return combined.panel(p, ctx, top, sys.modules[__name__])
    cv, kind, c, sc = Canvas(), p["chart"], p["signals"][0], {}
    name, dates = label(c), ctx.dates(p["days"])
    left = 215 if kind == "timeline" else 70
    half = (W - RIGHT - left) / len(dates) / 2

    def dx(d):
        return left + half + (pd.Timestamp(d) - dates[0]).days * 2 * half
    now = ctx.fleet_day.set_index("disk_id")
    y0 = top + 34
    if kind in ("line", "growth"):
        h, raw = 170, {d: ctx.series(d, c, p["days"]) for d in p["drives"]}
        base = {d: float(s.dropna().iloc[0]) if kind == "growth" else 0.0 for d, s in raw.items()}
        vals = np.concatenate([(raw[d] - base[d]).dropna().to_numpy() for d in raw])
        lo, hi = float(vals.min()), float(vals.max())
        if p["reference"] == "fleet":
            b = ctx.bands.reindex(dates)[[f"{c}|0.05", f"{c}|0.95"]].dropna()
            lo, hi = min(lo, float(b.min().min())), max(hi, float(b.max().max()))
        if hi == lo:
            hi = lo + 1
        pad = (hi - lo) * .06
        lo, hi = (lo if lo == 0 else lo - pad), hi + pad
        y = scale(lo, hi, y0 + h, y0)
        sc = {"lo": lo, "hi": hi, "p0": y0 + h, "p1": y0, "base": {str(d): v for d, v in base.items()}, "axis": "cy"}
        cv.text(left - 60, top + 14, f"{name}: change since " + (f"{raw[p['drives'][0]].first_valid_index():%d %b}" if len(raw) == 1 else "each first log")
                + f" ({unit(c)})" if kind == "growth" else f"{name} ({unit(c)})", size=12.5, fill="var(--ink)", weight=600)
        for t in ticks(lo, hi):
            cv.add("line", x1=left, x2=W - RIGHT, y1=f"{y(t):.1f}", y2=f"{y(t):.1f}", stroke="var(--line)")
            cv.text(left - 8, y(t) + 4, ("+" if kind == "growth" and t > 0 else "") + fm(t), "end")
        _gap_shade(cv, ctx, p, dx, half, y0, y0 + h)
        items = []
        if p["reference"] == "fleet":
            run = []
            for d in [*dates, None]:
                if d is not None and d in b.index:
                    run.append(d)
                elif run:
                    pts = [f"{dx(k):.1f},{y(b.loc[k].iloc[1]):.1f}" for k in run] + [f"{dx(k):.1f},{y(b.loc[k].iloc[0]):.1f}" for k in reversed(run)]
                    cv.add("polygon", points=" ".join(pts), fill="var(--band)", stroke="var(--band)")
                    run = []
            items.append(("middle 90% of fleet", "var(--band)"))
        order = [d for d in p["drives"] if d != p["highlight"]] + ([p["highlight"]] if p["highlight"] is not None else [])
        for i, d in enumerate(order):
            col = SERIES[i] if p["highlight"] is None else "var(--s1)" if d == p["highlight"] else "var(--mute)"
            path, on = "", False
            for k, v in raw[d].items():
                if np.isfinite(v):
                    path += f"{'L' if on else 'M'}{dx(k):.2f} {y(v - base[d]):.2f}"
                on = bool(np.isfinite(v))
            cv.add("path", d=path, fill="none", stroke=col, stroke_width=2, stroke_linejoin="round")
            for k, v in raw[d].dropna().items():
                end = k == raw[d].last_valid_index()          # inner points are invisible hover targets, so lines stay clean
                cv.point(dx(k), y(v - base[d]), col, f"drive {d}, {k:%d %b}: {fm(v)} {unit(c)}", r=4.5 if end else 5, opacity=1 if end else 0,
                         drive=d, signal=c, key=f"{k.date()}", v=repr(float(v)))
            if p["highlight"] is None:
                items.append((f"drive {d}", col))
        if p["highlight"] is not None:
            items += [("other drives", "var(--mute)"), (f"drive {p['highlight']}", "var(--s1)")]
        if len(items) > 1:
            _legend(cv, items, top + 14)
        if kind == "growth" and len(raw) == 1:
            v = raw[p["drives"][0]].dropna()
            cv.text(W - RIGHT, y0 + h - 8, f"{fm(v.iloc[0])} → {fm(v.iloc[-1])} {unit(c)}", "end", fill="var(--ink)")
        _date_axis(cv, dates, dx, y0 + h + 17)
        return cv, 34 + h + 28, sc
    if kind in ("events", "timeline", "heatmap"):
        if kind == "timeline":
            rows = [(p["drives"][0], s) for s in p["signals"]]
        else:
            rows = [(d, c) for d in p["drives"]]
        ch = {r: _changes(ctx.series(*r, p["days"])) for r in rows}
        rows.sort(key=lambda r: (ch[r][0][0] if ch[r] else pd.Timestamp.max, str(r)))        # earliest change first
        h = len(rows) * ROW
        title = {"events": f"{name}: log on which it changed", "timeline": f"Drive {p['drives'][0]}: when each signal changed",
                 "heatmap": f"{name}: change per log ({unit(c)})"}[kind]
        cv.text(10, top + 14, title, size=12.5, fill="var(--ink)", weight=600)
        y0 += 8
        _rows_axis(cv, [label(s) if kind == "timeline" else str(d) for d, s in rows], left, y0)
        _gap_shade(cv, ctx, p, dx, half, y0, y0 + h)
        big = max([abs(v) for r in rows for _, _, v in ch[r]] or [1])
        late = False
        for i, (d, s) in enumerate(rows):
            ym = y0 + i * ROW + ROW / 2
            for k, prev, v in ch[(d, s)]:
                tip = f"drive {d}, {label(s)}: {'+' if v > 0 else ''}{fm(v)}, seen {k:%d %b}, previous log {prev:%d %b}"
                data = {"drive": d, "signal": s, "key": f"{k.date()}", "v": repr(v)}
                if kind == "heatmap":
                    q = 1 + min(3, int(4 * math.log1p(abs(v)) / math.log1p(big) - 1e-9))
                    cv.add("rect", f"<title>{escape(tip)}</title>", x=f"{dx(k) - half + 1:.3f}", y=ym - ROW / 2 + 2, width=f"{2 * half - 2:.3f}",
                           height=ROW - 4, rx=2, fill=f"var(--h{q})", class_="pt", **{f"data_{a}": b for a, b in data.items()})
                else:
                    if (k - prev).days > 1:
                        late = True
                        cv.add("line", x1=f"{dx(prev):.1f}", x2=f"{dx(k):.1f}", y1=ym, y2=ym, stroke="var(--s1)", stroke_width=2, stroke_dasharray="2 4")
                    cv.point(dx(k), ym, "var(--s1)", tip, r=4.5, **data)
            if not ch[(d, s)]:
                cv.text(W - RIGHT, ym + 4, "no change", "end", 11)
        if kind == "heatmap":
            _legend(cv, [("small", "var(--h1)"), ("medium", "var(--h2)"), ("large", "var(--h3)"), (f"largest (up to {fm(big)})", "var(--h4)")], top + 14)
        elif late:
            cv.text(W - RIGHT, top + 14, "dotted: could be any day since the previous log", "end", 11)
        _date_axis(cv, dates, dx, y0 + h + 17)
        return cv, 42 + h + 28, {"axis": "cx", "left": left, "half": half, "start": f"{dates[0].date()}"}
    if kind == "histogram":
        d, v = p["drives"][0], float(now[c][p["drives"][0]])
        x = ctx.peers(d)[c].dropna()
        lo, hi = float(x.min()), max(float(x.quantile(.995)), v)
        lo = 0.0 if 0 <= lo <= hi * .1 else lo
        hi += (hi - lo or 1) * .05
        beyond = int((x > hi).sum())
        n, edges = np.histogram(x[x <= hi], bins=40, range=(lo, hi))
        h, sx, sy = 130, scale(lo, hi, left, W - RIGHT), scale(0, float(n.max()), y0 + 130, y0 + 12)
        cv.text(10, top + 14, f"{name}: {len(x):,} similar-age drives ({unit(c)})", size=12.5, fill="var(--ink)", weight=600)
        q5, q95 = x.quantile(.05), x.quantile(.95)
        for k, a, b in zip(n, edges[:-1], edges[1:]):
            if k:
                mid = (a + b) / 2
                cv.add("rect", f"<title>{int(k):,} drives from {fm(a)} to {fm(b)}</title>", x=f"{sx(a) + .5:.1f}", y=f"{sy(k):.1f}",
                       width=f"{max(sx(b) - sx(a) - 1, 1):.1f}", height=f"{max(y0 + h - sy(k), 1):.1f}", class_="bar", data_n=int(k),
                       fill="var(--in)" if q5 <= mid <= q95 else "var(--norm)")
        cv.add("line", x1=f"{sx(v):.1f}", x2=f"{sx(v):.1f}", y1=y0 + 8, y2=y0 + h, stroke="var(--up)", stroke_width=2)
        cv.point(sx(v), y0 + h, "var(--up)", f"drive {d}: {fm(v)} {unit(c)}", r=5, drive=d, signal=c, key="today", v=repr(v))
        r = sx(v) > W * .6
        cv.text(sx(v) + (-8 if r else 8), y0 + 14, f"drive {d}: {fm(v)}", "end" if r else "start", fill="var(--ink)", weight=600)
        for t in ticks(lo, hi):
            cv.text(sx(t), y0 + h + 18, fm(t), "middle")
        _legend(cv, [("middle 90%", "var(--in)"), ("outside", "var(--norm)")], top + 14)
        foot = f"{beyond:,} drives lie beyond the axis, up to {fm(float(x.max()))}" if beyond else "all similar-age drives are on the axis"
        cv.text(W - RIGHT, y0 + h + 36, foot, "end", 11)
        return cv, 34 + h + 48, {"axis": "x", "lo": lo, "hi": hi, "p0": left, "p1": W - RIGHT, "bars": int(len(x) - beyond)}
    # position and dumbbell: one row per drive, sorted by today's value
    drives = sorted(p["drives"], key=lambda d: (-float(now[c][d]), d))
    rng = {d: ctx.peers(d)[c].dropna().quantile([.05, .95]).to_list() for d in drives}
    prev = {}
    if kind == "dumbbell":
        for d in drives:
            s = ctx.series(d, c, p["days"]).dropna()
            s = s[s.index < ctx.day]
            prev[d] = (s.index[-1], float(s.iloc[-1])) if len(s) else (None, float(now[c][d]))
    vals = [float(now[c][d]) for d in drives] + ([v for _, v in prev.values()] if prev else [k for r in rng.values() for k in r])
    lo, hi = min(vals), max(vals)
    hi = hi if hi > lo else lo + 1
    pad = (hi - lo) * .04
    lo, hi = (0.0 if 0 <= lo <= pad else lo - pad), hi + pad
    h, x = len(drives) * ROW, scale(lo, hi, left, W - RIGHT)
    cv.text(10, top + 14, f"{name} today ({unit(c)})" if kind == "position" else f"{name}: previous log → today ({unit(c)})", size=12.5, fill="var(--ink)", weight=600)
    _rows_axis(cv, [str(d) for d in drives], left, y0)
    _value_axis(cv, lo, hi, x, y0, y0 + h)
    for i, d in enumerate(drives):
        ym, v = y0 + i * ROW + ROW / 2, float(now[c][d])
        if kind == "position":
            a, b = rng[d]
            cv.add("rect", f"<title>typical range of similar-age drives: {fm(a)} to {fm(b)}</title>", x=f"{x(a):.1f}", y=ym - 5,
                   width=f"{max(x(b) - x(a), 3):.1f}", height=10, rx=3, fill="var(--norm)")
            col = "var(--up)" if v < a or v > b else "var(--s1)"
        else:
            k, o = prev[d]
            cv.add("line", x1=f"{x(o):.1f}", x2=f"{x(v):.1f}", y1=ym, y2=ym, stroke="var(--s1)", stroke_width=2)
            if k is not None:
                cv.point(x(o), ym, "var(--mute)", f"drive {d}, previous log {k:%d %b}: {fm(o)}", r=4, drive=d, signal=c, key=f"{k.date()}", v=repr(o))
            col = "var(--s1)"
        cv.point(x(v), ym, col, f"drive {d} today: {fm(v)} {unit(c)}", r=5, drive=d, signal=c, key="today", v=repr(v))
    _legend(cv, [("typical range (90%)", "var(--norm)"), ("inside", "var(--s1)"), ("outside", "var(--up)")] if kind == "position"
            else [("previous log", "var(--mute)"), ("today", "var(--s1)")], top + 14)
    return cv, 34 + h + 28, {"axis": "x", "lo": lo, "hi": hi, "p0": left, "p1": W - RIGHT}


def read_back(svg: str, panels: list[dict], ctx: DayContext) -> tuple[list[str], list[dict]]:
    """Compare the finished SVG with the source data: values, completeness and positions. Also returns the value table."""
    bad, table, now = [], [], ctx.fleet_day.set_index("disk_id")
    for g, p in zip([g for g in ET.fromstring(svg).iter() if g.get("class") == "panel"], panels):
        sc, seen = json.loads(g.get("data-scale")), {}
        for e in g.iter():
            if e.get("class") != "pt":
                continue
            d, s, key, v = int(e.get("data-drive")), e.get("data-signal"), e.get("data-key"), float(e.get("data-v"))
            seen.setdefault((d, s), {})[key] = v
            table.append({"drive": d, "signal": label(s), "when": key, "value": v, "change": p["chart"] in ("events", "timeline", "heatmap")})
            if sc["axis"] == "multi":
                z = sc["lanes"][f"{d}|{s}"]
                px = float(e.get("cx" if p["chart"] == "profile" else "cy"))
                back = z["lo"] + (px - z["p0"]) / (z["p1"] - z["p0"]) * (z["hi"] - z["lo"])
                ok = abs(back - v) <= (z["hi"] - z["lo"]) * 1e-3
            elif sc["axis"] in ("cy", "x"):
                px = float(e.get("cy" if sc["axis"] == "cy" else "cx"))
                back = sc["lo"] + (px - sc["p0"]) / (sc["p1"] - sc["p0"]) * (sc["hi"] - sc["lo"]) + sc.get("base", {}).get(str(d), 0)
                ok = abs(back - v) <= (sc["hi"] - sc["lo"]) * 1e-3
            else:
                px = float(e.get("cx")) if e.get("cx") else float(e.get("x")) + float(e.get("width")) / 2
                want = sc["left"] + sc["half"] + (pd.Timestamp(key) - pd.Timestamp(sc["start"])).days * 2 * sc["half"]
                ok = abs(px - want) < .05
            if not ok:
                bad.append(f"a point is drawn in the wrong place: drive {d} {s} {key}")
        if sc["axis"] == "multi":
            bad += [] if seen == combined.expected(p, ctx) else ["picture differs from the data"]
            continue
        for d in p["drives"]:
            for s in p["signals"]:
                src, got = ctx.series(d, s, p["days"]).dropna(), seen.get((d, s), {})
                if p["chart"] in ("line", "growth"):
                    want = {f"{k.date()}": float(v) for k, v in src.items()}
                elif p["chart"] in ("events", "timeline", "heatmap"):
                    want = {f"{k.date()}": v for k, _, v in _changes(ctx.series(d, s, p["days"]))}
                else:
                    want = {"today": float(now[s][d])}
                    if p["chart"] == "dumbbell" and len(src[src.index < ctx.day]):
                        o = src[src.index < ctx.day]
                        want[f"{o.index[-1].date()}"] = float(o.iloc[-1])
                if got != want:
                    bad.append(f"picture differs from the data: drive {d} {s}")
        if "bars" in sc and sum(int(e.get("data-n")) for e in g.iter() if e.get("class") == "bar") != sc["bars"]:
            bad.append("histogram bars do not add up to the drives on the axis")
    return bad, table


def draw_svg(panels: list[dict], ctx: DayContext) -> tuple[str, list[str], list[dict]]:
    """SVG, problems found in the finished picture, and the values shown (for the table view)."""
    global W
    W = 640 if all(p["chart"] in ("position", "dumbbell") for p in panels) else 900        # narrow ones sit side by side
    body, bad, top = [], [], 4.0
    for p in panels:
        cv, h, sc = _panel(p, ctx, top)
        bad += cv.problems(top + h)
        body.append(f'<g class="panel" data-scale="{escape(json.dumps(sc))}">{"".join(cv.out)}</g>')
        top += h + 12
    desc = "; ".join(f"{p['chart']} chart of {', '.join(label(s) for s in p['signals'])} for {len(p['drives'])} drive(s)" for p in panels)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {top:.0f}" role="img" class="av"><desc>{escape(desc)}</desc>'
           f'{"".join(body)}</svg>')
    wrong, table = read_back(svg, panels, ctx)
    return svg, bad + wrong, table


def is_tile(p: dict) -> bool:
    return p["chart"] in ("line", "growth", "changes", "histogram") and len(p["drives"]) == 1


def _nums(s) -> list:
    return [None if not np.isfinite(v) else float(f"{v:.6g}") for v in np.asarray(s, float)]


def tile(p: dict, ctx: DayContext) -> tuple[dict, list[dict]]:
    """Data for one small chart in the report's own style, and the values shown."""
    c, d, kind = p["signals"][0], p["drives"][0], p["chart"]
    name, dates, s = label(c), ctx.dates(p["days"]), ctx.series(d, c, p["days"])
    out = {"kind": kind, "name": name, "unit": unit(c), "dates": [f"{x.date()}" for x in dates]}
    if kind == "histogram":
        v = float(ctx.fleet_day.set_index("disk_id")[c][d])
        x = ctx.peers(d)[c].dropna()
        lo, hi = float(x.min()), max(float(x.quantile(.995)), v)
        lo = 0.0 if 0 <= lo <= hi * .1 else lo
        hi += (hi - lo or 1) * .05
        n = np.histogram(x[x <= hi], bins=30, range=(lo, hi))[0]
        out |= {"n": [int(k) for k in n], "lo": lo, "hi": hi, "q5": float(x.quantile(.05)), "q95": float(x.quantile(.95)), "value": v,
                "total": int(len(x)), "beyond": int((x > hi).sum()), "at_least": float((x >= v).mean()), "at_most": float((x <= v).mean())}
        return out, [{"drive": d, "signal": name, "when": "today", "value": v, "change": False}]
    v = s.dropna()
    if kind == "changes":
        ch = {k: x for k, _, x in _changes(s)}
        out["v"] = [None if k not in v.index else float(ch.get(k, 0.0)) for k in dates]
        return out, [{"drive": d, "signal": name, "when": f"{k.date()}", "value": x, "change": True} for k, x in ch.items()]
    if kind == "growth":
        out |= {"name": f"{name}: change since {v.index[0]:%d %b}", "v": _nums(s - v.iloc[0]), "first": float(v.iloc[0]), "last": float(v.iloc[-1])}
    else:
        out["v"] = _nums(s)
        if p["reference"] == "fleet":
            b = ctx.bands.reindex(dates)
            out |= {k: _nums(b[f"{c}|{q}"]) for k, q in (("lo", .05), ("q1", .25), ("med", .5), ("q3", .75), ("hi", .95))}
    return out, [{"drive": d, "signal": name, "when": f"{k.date()}", "value": float(x), "change": False} for k, x in v.items()]


def draw(panels: list[dict], ctx: DayContext) -> tuple[dict, list[str], list[dict]]:
    """{"tiles", "svg"} for the report, problems found, and the values shown."""
    small, big = [p for p in panels if is_tile(p)], [p for p in panels if not is_tile(p)]
    tiles, table, svg, bad = [], [], None, []
    for p in small:
        t, rows = tile(p, ctx)
        tiles.append(t)
        table += rows
    if big:
        parts = []
        for p in big:
            one, wrong, rows = draw_svg([p], ctx)
            parts.append(one)
            bad += wrong
            table += rows
        svg = "".join(parts)
    return {"tiles": tiles, "svg": svg}, bad, table
