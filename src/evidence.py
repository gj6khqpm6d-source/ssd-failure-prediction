"""Evidence functions for one SSD alarm, as an engineer could have seen it on the alarm day.

THE TIME LOCK: every function takes `as_of` and may use only rows dated <= as_of and failure tickets
dated <= as_of. tests/test_evidence.py changes everything after as_of and checks nothing moves.

The functions calculate facts and list arguments FOR and AGAINST an alarm being real. They never decide:
SMART shows symptoms, not the physical cause.
"""
import numpy as np
import pandas as pd

from src.features import build_features

# MB1 signals shown to the engineer. Names are the usual meaning; vendors can differ.
SIGNALS = {"r_5": "Reallocated sectors", "r_183": "Runtime bad blocks", "r_180": "Unused reserved blocks",
           "r_187": "Uncorrectable errors", "r_199": "CRC (interface) errors", "r_177": "Wear counter (177)",
           "r_190": "Temperature", "writes": "Writes per day (change in 241)"}
RAW = [c for c in SIGNALS if c.startswith("r_")] + ["r_9", "r_241"]
BLOCK = ["r_5", "r_183", "r_180"]            # counters that move when blocks go bad
PATTERNS = {"jump": "Block counters changed since the previous log", "recent": "Block counters changed 2-7 days ago",
            "slow": "Block counters changed 8-30 days ago", "flat": "Block counters flat for 30 days",
            "unknown": "Too little history"}
NOT_AVAILABLE = ["Firmware version", "Latency / slow-drive data", "Node, rack and application (not joined yet)",
                 "Backup status and data importance", "Physical cause (needs NAND tests)"]


def locked(df: pd.DataFrame, as_of, col: str = "ds") -> pd.DataFrame:
    """Rows known on `as_of`. Every read of dated data goes through here."""
    return df[df[col] <= pd.Timestamp(as_of)]


def add_writes(df: pd.DataFrame) -> pd.DataFrame:
    """Writes per day = change in total LBAs written; blank across missing days."""
    df = df.sort_values(["disk_id", "ds"]).copy()
    g = df.groupby("disk_id", sort=False)
    df["writes"] = g["r_241"].diff().where(g["ds"].diff().dt.days == 1)
    return df


def drop_ticketed(df: pd.DataFrame, tickets: pd.DataFrame) -> pd.DataFrame:
    """Drop rows dated after the drive's own first ticket (already replaced or repaired). On each day
    this needs only tickets from before that day, so it respects the time lock by construction."""
    fd = df["disk_id"].map(tickets.set_index("disk_id")["failure_date"])
    return df[~(fd < df["ds"])]


def fleet_bands(fleet: pd.DataFrame, signals=SIGNALS) -> pd.DataFrame:
    """Per day, 5 / 25 / 50 / 75 / 95th percentile of every signal over same-model drives."""
    q = fleet.groupby("ds")[list(signals)].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
    q.columns = [f"{c}|{p}" for c, p in q.columns]
    return q


def block_pattern(smart: pd.DataFrame, as_of, max_fill: int) -> str:
    """When did the block counters last move? smart: one drive."""
    d = locked(smart, as_of)
    if d.empty:
        return "unknown"
    x = build_features(d[["disk_id", "ds", *BLOCK]], BLOCK, [], [1, 7, 30], 7, max_fill).iloc[-1]
    for name, k in (("jump", 1), ("recent", 7), ("slow", 30)):
        if any(abs(x[f"{c}_d{k}"]) > 0 for c in BLOCK):      # NaN > 0 is False
            return name
    return "unknown" if all(np.isnan(x[f"{c}_d30"]) for c in BLOCK) else "flat"


def alarm_status(alarms: pd.DataFrame, tickets: pd.DataFrame, as_of, horizon: int) -> pd.DataFrame:
    """Outcome of earlier alarms AS KNOWN on as_of: correct / false / pending.

    An alarm is judged only once `horizon` days have passed. Counting fresh correct alarms early would
    flatter the model: real failures resolve in about a day, false alarms need the full 30 days."""
    a = locked(alarms, as_of, "first_alarm_day").copy()
    t = locked(tickets, as_of, "failure_date").set_index("disk_id")["failure_date"]
    lead = (a["disk_id"].map(t) - a["first_alarm_day"]).dt.days
    mature = a["first_alarm_day"] + pd.Timedelta(days=horizon) <= pd.Timestamp(as_of)
    a["status"] = np.where(~mature, "pending", np.where(lead.between(0, horizon), "correct", "false"))
    return a


def count_status(a: pd.DataFrame) -> dict:
    return {s: int((a["status"] == s).sum()) for s in ("correct", "false", "pending")}


def signal_profile(smart: pd.DataFrame, bands: pd.DataFrame, as_of, days: int, signals=SIGNALS) -> dict:
    """SMART history of one drive on a full daily grid (missing day -> None) with the fleet range."""
    end = pd.Timestamp(as_of)
    grid = pd.date_range(end - pd.Timedelta(days=days - 1), end)
    d = locked(smart, as_of).set_index("ds").reindex(grid)
    b = bands[bands.index <= end].reindex(grid)
    def clean(s):
        return [None if not np.isfinite(v) else float(f"{v:.6g}") for v in s.to_numpy(dtype=float)]
    return {"dates": [str(x.date()) for x in grid],
            "series": {c: {"v": clean(d[c]), "lo": clean(b[f"{c}|0.05"]), "hi": clean(b[f"{c}|0.95"]),
                           "q1": clean(b[f"{c}|0.25"]), "med": clean(b[f"{c}|0.5"]), "q3": clean(b[f"{c}|0.75"])}
                       for c in signals},
            "missing_last_7": int(d["r_5"].tail(7).isna().sum()),
            "missing_all": int(d["r_5"].isna().sum())}


def peers_of(fleet: pd.DataFrame, disk_id: int, as_of, age_hours: float) -> pd.DataFrame:
    """Same-model drives of similar age that logged on the as_of day (the drive itself excluded)."""
    day = fleet[fleet["ds"] == pd.Timestamp(as_of)]
    age = day.loc[day["disk_id"] == disk_id, "r_9"]
    if age.empty:
        return day.iloc[:0]
    return day[(day["disk_id"] != disk_id) & ((day["r_9"] - age.iloc[0]).abs() <= age_hours)]


def signal_axis(drives: list[dict], c: str) -> dict | None:
    """One real-value axis per signal for all drives of a report: reaches the furthest value, but at most two
    interval widths beyond the normal interval. Whole-number signals with a short axis get one bin per value."""
    q = [d for d in drives if c in d["peers"]["range"] and c in d["now"]]
    if not q:
        return None
    lo, hi = min(d["peers"]["range"][c][0] for d in q), max(d["peers"]["range"][c][1] for d in q)
    w, v = (hi - lo) or 4, [d["now"][c] for d in q]
    a, b = max(min(lo, *v), lo - 2 * w), min(max(hi, *v), hi + 2 * w)
    if c != "writes" and b - a <= 30:
        return {"a": float(np.floor(a) - 0.5), "b": float(np.ceil(b) + 0.5), "bins": int(np.ceil(b) - np.floor(a) + 1)}
    p = ((b - a) or 1) * 0.06
    return {"a": float(max(0.0, a - p) if a >= 0 else a - p), "b": float(b + p), "bins": 24}


def frequency(x: pd.Series, value: float, axis: dict) -> dict:
    """Histogram of the peers on the axis, shares beyond it, and how common this value is."""
    x = x.dropna()
    n = np.histogram(x, bins=axis["bins"], range=(axis["a"], axis["b"]))[0]
    return {"n": [int(k) for k in n], "total": int(len(x)), "below_axis": float((x < axis["a"]).mean()),
            "above_axis": float((x > axis["b"]).mean()), "same": float((x == value).mean()),
            "at_least": float((x >= value).mean()), "at_most": float((x <= value).mean())}


def peer_position(fleet: pd.DataFrame, disk_id: int, as_of, age_hours: float, signals=SIGNALS) -> dict:
    """Same-model drives of similar age on the as_of day: share with a LOWER value (below), the normal
    interval = middle 90% of their values (range), and where this drive sits (rank 0-1, ties at the middle;
    kept inside 0.05-0.95 exactly when the value is inside the interval)."""
    day = fleet[fleet["ds"] == pd.Timestamp(as_of)]
    me = day[day["disk_id"] == disk_id]
    if me.empty:
        return {"peers": 0, "below": {}, "range": {}, "rank": {}}
    me = me.iloc[0]
    peers = day[(day["disk_id"] != disk_id) & ((day["r_9"] - me["r_9"]).abs() <= age_hours)]
    below = {c: float((peers[c].dropna() < me[c]).mean()) for c in signals
             if np.isfinite(me[c]) and peers[c].notna().any()}
    rng, rank = {}, {}
    for c in below:
        x = peers[c].dropna()
        lo, hi = float(x.quantile(0.05)), float(x.quantile(0.95))
        rng[c] = [lo, hi]
        r = float((x < me[c]).mean() + (x == me[c]).mean() / 2)
        rank[c] = max(r, 0.96) if me[c] > hi else min(r, 0.04) if me[c] < lo else min(max(r, 0.05), 0.95)
    return {"peers": int(len(peers)), "below": below, "range": rng, "rank": rank}


def unusual_inputs(row: pd.Series, ranges: pd.DataFrame) -> list[str]:
    """Model inputs outside the middle 99.8% of the training rows: the model is extrapolating."""
    v = row[ranges.index].astype(float)
    return list(ranges.index[(v < ranges["lo"]) | (v > ranges["hi"])])


def arguments(e: dict) -> tuple[list[str], list[str]]:
    """Plain-language evidence FOR and AGAINST the alarm being real. Fixed rules, no verdict.
    Unusual inputs are shown in the trust table only: most drives are older than the training rows."""
    f, a = [], []
    p = e["pattern"]
    if p == "jump":
        f.append("Block counters changed since the previous log, the usual signal before MB1 failures.")
    elif p == "flat":
        a.append("Block counters have not moved for 30 days; the score may reflect an old, stable level.")
    elif p in ("recent", "slow"):
        a.append(PATTERNS[p] + ", not on the alarm day.")
    s = e["similar"]
    n = s["correct"] + s["false"]
    if n >= 5:
        (f if s["correct"] / n >= 0.5 else a).append(
            f"Earlier alarms with the same pattern: {s['correct']} of {n} were followed by failure within 30 days.")
    if e["own_false"]:                           # judged only after 30 days; a recent alarm proves nothing yet
        a.append(f"This drive had {e['own_false']} earlier alarm(s) with no failure within 30 days.")
    if e["profile"]["missing_last_7"] > e["fleet_missing_last_7"]:
        a.append(f"{e['profile']['missing_last_7']} of the last 7 days have no log "
                 f"({e['fleet_missing_last_7']} missing for the whole fleet).")
    return f, a
