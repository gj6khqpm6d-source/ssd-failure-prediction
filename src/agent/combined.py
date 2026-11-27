"""Charts that put facts from different parts of the report into one picture.

  together  one drive, 2-4 signals: one lane each on a shared time axis, the day the block counters last changed marked
  case      one drive next to ONE earlier alarmed drive (`highlight`), 1-3 signals, both aligned on their alarm day
  profile   1-6 drives, 2-6 signals: where each drive stands among its similar-age drives (0% lowest, 100% highest)
Every point carries its value and is checked against the data after drawing (views.read_back).
"""
import numpy as np
import pandas as pd

from src.agent.context import BLOCK, DayContext, label

COMBINED = {"together": ((2, 4), (1, 1)), "case": ((1, 3), (1, 1)), "profile": ((2, 6), (1, 6))}
LANE = 74


def rank(ctx: DayContext, drive: int, signal: str) -> float:
    """Percent of similar-age drives below, counting half of the ties (so a common value sits in the middle, not at an end)."""
    x, v = ctx.peers(drive)[signal].dropna(), float(ctx.fleet_day.set_index("disk_id")[signal][drive])
    return float(100 * ((x < v).mean() + (x == v).mean() / 2))


def judged(ctx: DayContext) -> pd.DataFrame:
    """Earlier alarms whose 30 days are over, so their outcome is known on the report day."""
    a = ctx.alarms
    return a[(a["first_alarm_day"] < ctx.day) & a["status"].isin(["correct", "false"])]


def case_day(ctx: DayContext, other: int) -> pd.Timestamp:
    """The case is always the drive's LATEST judged alarm, so the chart and the lookup cannot differ."""
    a = judged(ctx)
    return a.loc[a["disk_id"] == other, "first_alarm_day"].max()


def aligned(ctx: DayContext, drive: int, signal: str, day, days: int) -> pd.Series:
    """Values by days before the alarm (0 = alarm day)."""
    s = ctx.smart.loc[ctx.smart["disk_id"] == drive].set_index("ds")[signal].reindex(pd.date_range(day - pd.Timedelta(days=days - 1), day))
    s.index = range(-days + 1, 1)
    return s


def jump_day(ctx: DayContext, drive: int, days: int):
    """Last log on which a block counter changed, or None."""
    out = []
    for c in BLOCK & set(ctx.signals):
        v = ctx.series(drive, c, days).dropna()
        ch = v.index[v.diff().fillna(0) != 0]
        out += [ch[-1]] if len(ch) else []
    return max(out) if out else None


def check(p: dict, ctx: DayContext) -> list[str]:
    bad, now = [], ctx.fleet_day.set_index("disk_id")
    if p["chart"] == "case":
        if p["highlight"] is None or p["highlight"] not in set(judged(ctx)["disk_id"]) or p["highlight"] in ctx.drives:
            return ["case: highlight must be the case_id from similar_case"]
        day = case_day(ctx, p["highlight"])
        for s in p["signals"]:
            if aligned(ctx, p["highlight"], s, day, p["days"]).notna().sum() < 5 or ctx.series(p["drives"][0], s, p["days"]).notna().sum() < 5:
                bad.append(f"case: too few logs of {s}")
    elif p["highlight"] is not None:
        bad.append(f"{p['chart']}: highlight must be null")
    if p["chart"] == "together":
        if p["days"] != 60 or p["reference"] != "fleet":
            bad.append("together: use 60 days and reference fleet, so the normal range and the earlier trend are visible")
        bad += [f"together: too few logs of {s}" for s in p["signals"] if ctx.series(p["drives"][0], s, p["days"]).notna().sum() < 2]
    if p["chart"] == "profile":
        bad += [f"profile: no value of {s} today for drive {d}" for d in p["drives"] for s in p["signals"] if d not in now.index or not np.isfinite(now[s][d])]
    return bad


def _lane(cv, v, y0, left, right, fm, sc, key, extra=()):
    """Scale, two value labels and frame of one lane. Returns value -> y."""
    vals = np.concatenate([np.asarray(x, float)[np.isfinite(np.asarray(x, float))] for x in (*v, *extra)])
    lo, hi = float(vals.min()), float(vals.max())
    flat = hi == lo
    if flat:
        lo, hi = lo - .5, hi + .5
    top, bot = y0 + 8, y0 + LANE - 22
    for t in ([lo + .5] if flat else [lo, hi]):
        yy = bot + (t - lo) / (hi - lo) * (top - bot)
        cv.add("line", x1=left, x2=right, y1=f"{yy:.1f}", y2=f"{yy:.1f}", stroke="var(--line)")
        cv.text(left - 8, yy + 4, fm(t), "end", 11)
    sc[key] = {"lo": lo, "hi": hi, "p0": bot, "p1": top}
    return lambda x: bot + (x - lo) / (hi - lo) * (top - bot)


def _path(cv, pts, color, width=2):
    d, on = "", False
    for x, y in pts:
        ok = y is not None
        d += f"{'L' if on else 'M'}{x:.2f} {y:.2f}" if ok else ""
        on = ok
    cv.add("path", d=d, fill="none", stroke=color, stroke_width=width, stroke_linejoin="round")


def panel(p: dict, ctx: DayContext, top: float, v):
    """v = the views module (shared drawing helpers). Returns (canvas, height, scale)."""
    cv, kind, left, right = v.Canvas(), p["chart"], 290, 900 - 30
    if kind == "profile":
        return _profile(cv, p, ctx, top, v)
    d, lanes = p["drives"][0], {}
    y0 = top + 42
    h = LANE * len(p["signals"])
    dates = ctx.dates(p["days"])
    half = (right - left) / len(dates) / 2
    if kind == "together":
        cv.text(10, top + 14, f"Drive {d}: signals on one time axis", size=12.5, fill="var(--ink)", weight=600)

        def x(k):
            return left + half + (pd.Timestamp(k) - dates[0]).days * 2 * half
        v._gap_shade(cv, ctx, p, x, half, y0, y0 + h - 14)
        j = jump_day(ctx, d, p["days"])
        if j is not None:
            cv.add("line", x1=f"{x(j):.1f}", x2=f"{x(j):.1f}", y1=y0 - 8, y2=y0 + h - 14, stroke="var(--up)", stroke_width=1.5, stroke_dasharray="4 3")
            cv.text(min(x(j), right), top + 14, "block counters last changed", "end", 11, fill="var(--up)")
        if p["reference"] == "fleet":
            cv.text(10, top + 30, "grey band: middle 90% of the fleet; red: outside it", size=11)
        for i, s in enumerate(p["signals"]):
            raw, yy = ctx.series(d, s, p["days"]), y0 + i * LANE
            b = ctx.bands.reindex(dates)[[f"{s}|0.05", f"{s}|0.95"]].dropna() if p["reference"] == "fleet" else None
            y = _lane(cv, [raw], yy, left, right, v.fm, lanes, f"{d}|{s}", [b.to_numpy().ravel()] if b is not None else [])
            cv.text(10, yy + 24, label(s), fill="var(--ink)")
            cv.text(10, yy + 39, f"today {v.fm(float(raw.dropna().iloc[-1]))} {v.unit(s)}", size=11)
            if b is not None:
                for k in b.index:
                    cv.add("rect", x=f"{x(k) - half:.2f}", y=f"{y(b.loc[k].iloc[1]):.2f}", width=f"{2 * half + .3:.2f}",
                           height=f"{max(y(b.loc[k].iloc[0]) - y(b.loc[k].iloc[1]), 1):.2f}", fill="var(--band)")
            _path(cv, [(x(k), y(q) if np.isfinite(q) else None) for k, q in raw.items()], "var(--s1)")
            out = set() if b is None else {k for k in b.index if np.isfinite(raw[k]) and not b.loc[k].iloc[0] <= raw[k] <= b.loc[k].iloc[1]}
            _path(cv, [(x(k), y(q) if k in out else None) for k, q in raw.items()], "var(--up)", 2.5)
            for k, q in raw.dropna().items():
                end = k == raw.last_valid_index()
                cv.point(x(k), y(q), "var(--up)" if k in out else "var(--s1)", f"{label(s)}, {k:%d %b}: {v.fm(q)} {v.unit(s)}", r=4.5 if end else 5, opacity=1 if end else 0,
                         drive=d, signal=s, key=f"{k.date()}", v=repr(float(q)))
        v._date_axis(cv, dates, x, y0 + h + 4)
    else:
        o, od = p["highlight"], case_day(ctx, p["highlight"])
        failed = judged(ctx).query("disk_id == @o and first_alarm_day == @od")["status"].iloc[0] == "correct"
        cv.text(10, top + 14, f"Drive {d} and earlier alarm {o} ({'failed' if failed else 'did not fail'} within its 30 days)", size=12.5, fill="var(--ink)", weight=600)
        cv.text(10, top + 30, f"alarm days: {ctx.day:%d %b} (today) and {od:%d %b}", size=11)
        # two short keys on the right
        for k, (name, col) in enumerate(((f"drive {d}", "var(--s1)"), (f"earlier drive {o}", "var(--in)"))):
            cv.add("rect", x=600 + k * 120, y=top + 23, width=10, height=10, rx=2, fill=col)
            cv.text(615 + k * 120, top + 32, name, size=11)

        def x(k):
            return left + half + (k + p["days"] - 1) * 2 * half
        for i, s in enumerate(p["signals"]):
            a, b, yy = aligned(ctx, d, s, ctx.day, p["days"]), aligned(ctx, o, s, od, p["days"]), y0 + i * LANE
            y = _lane(cv, [a, b], yy, left, right, v.fm, lanes, f"{d}|{s}")
            lanes[f"{o}|{s}"] = lanes[f"{d}|{s}"]
            cv.text(10, yy + 24, label(s), fill="var(--ink)")
            cv.text(10, yy + 39, f"{v.fm(float(a.dropna().iloc[-1]))} now, {v.fm(float(b.dropna().iloc[-1]))} then", size=11)
            for drv, q, col in ((o, b, "var(--in)"), (d, a, "var(--s1)")):
                _path(cv, [(x(k), y(z) if np.isfinite(z) else None) for k, z in q.items()], col)
                for k, z in q.dropna().items():
                    end = k == q.last_valid_index()
                    cv.point(x(k), y(z), col, f"drive {drv}, {label(s)}, {-k} days before its alarm: {v.fm(z)} {v.unit(s)}", r=4.5 if end else 5,
                             opacity=1 if end else 0, drive=drv, signal=s, key=f"{-k}d before", v=repr(float(z)))
        for k, an, t in ((-p["days"] + 1, "start", f"{p['days'] - 1} days before"), (0, "end", "alarm day")):
            cv.text(x(k), y0 + h + 4, t, an)
    return cv, 42 + h + 14, {"axis": "multi", "lanes": lanes}


def _profile(cv, p, ctx, top, v):
    left, right, row, y0 = 290, 900 - 60, 26 + 4 * len(p["drives"]), top + 50
    cols = dict(zip(p["drives"], ["var(--s1)", "var(--s2)", "var(--s3)", "var(--ink)", "var(--up)", "var(--mute)"]))
    cv.text(10, top + 14, "Where each drive stands among its similar-age drives", size=12.5, fill="var(--ink)", weight=600)
    for i, d in enumerate(p["drives"]):
        cv.add("rect", x=10 + i * 105, y=top + 25, width=10, height=10, rx=2, fill=cols[d])
        cv.text(25 + i * 105, top + 34, f"drive {d}", size=11)
    h, lanes = row * len(p["signals"]), {}

    def x(q):
        return left + q / 100 * (right - left)
    for t, n in ((0, "0% (lowest)"), (50, "50%"), (100, "100% (highest)")):
        cv.add("line", x1=f"{x(t):.1f}", x2=f"{x(t):.1f}", y1=y0, y2=y0 + h, stroke="var(--line)")
        cv.text(x(t), y0 + h + 16, n, "middle", 11)
    cv.add("rect", "<title>middle 90%</title>", x=f"{x(5):.1f}", y=y0, width=f"{x(95) - x(5):.1f}", height=h, fill="var(--band)", opacity=.6)
    cv.text(x(50), y0 - 5, "grey: middle 90%", "middle", 11)
    now = ctx.fleet_day.set_index("disk_id")
    for i, s in enumerate(p["signals"]):
        yy = y0 + i * row
        cv.text(10, yy + row / 2 + 4, label(s), fill="var(--ink)")
        cv.add("line", x1=left, x2=right, y1=yy + row, y2=yy + row, stroke="var(--line)")
        for k, d in enumerate(p["drives"]):                       # each drive has its own height, so equal values never hide each other
            q = rank(ctx, d, s)
            cv.point(x(q), yy + row * (k + 1) / (len(p["drives"]) + 1), cols[d], f"drive {d}, {label(s)}: {v.fm(float(now[s][d]))} {v.unit(s)}, above {q:.1f}% of similar-age drives",
                     r=5, drive=d, signal=s, key="percentile", v=repr(q))
            lanes[f"{d}|{s}"] = {"lo": 0, "hi": 100, "p0": left, "p1": right}
    return cv, 50 + h + 26, {"axis": "multi", "lanes": lanes}


def expected(p: dict, ctx: DayContext) -> dict:
    """(drive, signal) -> {key: value}: what a correct picture must contain."""
    d0 = p["drives"][0]
    if p["chart"] == "profile":
        return {(d, s): {"percentile": rank(ctx, d, s)} for d in p["drives"] for s in p["signals"]}
    if p["chart"] == "together":
        return {(d0, s): {f"{k.date()}": float(q) for k, q in ctx.series(d0, s, p["days"]).dropna().items()} for s in p["signals"]}
    out = {}
    for d, day in ((d0, ctx.day), (p["highlight"], case_day(ctx, p["highlight"]))):
        for s in p["signals"]:
            out[(d, s)] = {f"{-k}d before": float(q) for k, q in aligned(ctx, d, s, day, p["days"]).dropna().items()}
    return out
