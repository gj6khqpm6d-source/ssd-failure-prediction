"""What is abnormal in one drive's signal history? Used by the report's charts and by the agent, so both say the same.

Two separate questions:
  fleet     on which logs was the value outside the middle 90% of the fleet that day?
  own past  do the last 7 days differ from the drive's own earlier logs? (a drive can fall INTO the normal range and still be abnormal)
"""
import numpy as np
import pandas as pd

BLOCKS = ("r_5", "r_183", "r_180")


def own_past(s: pd.Series, day, any_step: bool = False) -> dict | None:
    """The last 7 days against the drive's own earlier logs (s: values by date, no gaps filled). None = too few logs.

    A counter that only grows is compared by its growth per day, anything else by its value. "Outside" needs a distance beyond
    the earlier range of more than that whole range, because some drift past an old extreme is normal. any_step: a value that was
    constant before counts as outside after any change (block counters).
    """
    s, day = s.dropna(), pd.Timestamp(day)
    if len(s) < 25:
        return None
    grows = bool((s.diff().dropna() >= 0).all() and s.iloc[-1] > s.iloc[0])
    v = s.diff().dropna() / s.index.to_series().diff().dt.days.dropna() if grows else s
    old, new = v[v.index <= day - pd.Timedelta(days=7)], v[v.index > day - pd.Timedelta(days=7)]
    if len(old) < 15 or new.empty:
        return None
    lo, hi, now = float(old.min()), float(old.max()), float(new.iloc[-1])
    away = lo - now if now < lo else now - hi if now > hi else 0.0
    out = away > (hi - lo) and (grows or hi > lo or any_step)
    beyond = (new < lo) if now < lo else (new > hi)
    since = new.index[-1]
    for k in reversed(new.index):                              # first log of the unbroken run outside the earlier range
        if not beyond[k]:
            break
        since = k
    return {"measure": "growth per day" if grows else "value", "now": now, "earlier_low": lo, "earlier_high": hi,
            "earlier_median": float(old.median()), "earlier_logs": int(len(old)), "outside": "yes" if out else "no",
            "side": "below" if now < lo else "above" if now > hi else "inside",
            "outside_since": str(since.date()) if away > 0 else None, "value_on_outside_since": float(new[since]) if away > 0 else None,
            "now_day": str(new.index[-1].date()), "last_log_inside": str(v.index[v.index.get_loc(since) - 1].date()) if away > 0 else None}


def fm(v: float) -> str:
    a = abs(v)
    for size, u in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if a >= size:
            return f"{v / size:.1f}{u}"
    return f"{v:,.0f}" if float(v).is_integer() or a >= 100 else f"{v:.3g}"


def describe(dates: list, q: dict, signal: str) -> dict:
    """For one report chart: {"out": 1/0 per day, "side": +1/-1/0 today, "flag": mark the chart?, "notes": short facts}."""
    v = pd.Series(q["v"], index=pd.to_datetime(dates), dtype=float)
    lo, hi = (pd.Series(q[k], index=v.index, dtype=float) for k in ("lo", "hi"))
    up, down = (v > hi).fillna(False), (v < lo).fillna(False)
    out, logs, notes = up | down, int((v.notna() & hi.notna()).sum()), []
    last = v.last_valid_index()
    today = last is not None and last == v.index[-1] and bool(out[last])
    n = int(out.sum())
    often = logs >= 10 and n >= logs / 2
    if n and (often or today):
        word = "Above" if up.sum() >= down.sum() else "Below"
        if n == 1 and today:
            notes.append(f"{word} the all-drive range on the report day only")
        else:
            notes.append(f"{word} the all-drive range on " + (f"all {n}" if n == logs else f"{n} of {logs}") + " logs" + ("" if today else ", inside today" if last == v.index[-1] else ""))
    h = own_past(v, v.index[-1], signal in BLOCKS)
    own = h is not None and h["outside"] == "yes"
    if own:
        d = f"{pd.Timestamp(h['outside_since']):%d %b}"
        step = h["earlier_low"] == h["earlier_high"] and (h["measure"] == "value" or h["earlier_high"] == 0)
        if step:                                               # constant for weeks, then a change: say it once, plainly
            x = v.dropna()
            before = x[x.index < pd.Timestamp(h["outside_since"])].iloc[-1]
            notes = [t for t in notes if "report day only" not in t]
            notes.append(f"First change in {len(x) - 1} logs: {fm(before)} → {fm(x.iloc[-1])} ({d})")
            return {"out": [int(k) for k in out], "flag": True, "notes": notes}
        was = fm(h["earlier_low"]) if h["earlier_low"] == h["earlier_high"] else f"{fm(h['earlier_low'])} to {fm(h['earlier_high'])}"
        what = "Growth per day" if h["measure"] == "growth per day" else "Value"
        notes.append(f"{what} {'fell below' if h['side'] == 'below' else 'rose above'} its own past on {d}; now {fm(h['now'])}, before {was}")
    return {"out": [int(x) for x in out], "flag": bool(often or today or own), "notes": notes}


def add(data: dict) -> dict:
    """data.json with a trend for every charted signal (data.json itself is not changed)."""
    drives = []
    for d in data.get("drives", []):
        p = d.get("profile")
        if p and "series" in p:
            d = {**d, "profile": {**p, "series": {c: {**q, "trend": describe(p["dates"], q, c)} for c, q in p["series"].items()}}}
        drives.append(d)
    return {**data, "drives": drives}


def flagged(drive: dict) -> list[str]:
    """Charted signals that the report marks as abnormal for this drive."""
    p = drive.get("profile") or {}
    return [c for c, q in p.get("series", {}).items() if describe(p["dates"], q, c)["flag"]]
