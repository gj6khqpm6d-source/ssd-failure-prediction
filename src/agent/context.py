"""What the agent may know on one report day. The harness fixes the day; no tool or chart takes a date."""
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import evidence as ev
from src.collect import factor_values
from src.config import ROOT
from src.explain import SMART_NAMES
from src.load import read_smart

DAYS = 60                                    # history available to charts
BLOCK = {"r_5", "r_183", "r_180"}            # always shown by the report itself
TAIL = 0.005                                 # abnormal = outside the middle 99% of similar-age drives


def label(c: str) -> str:
    n = SMART_NAMES.get(c[2:], "attribute " + c[2:])
    return "Writes per day" if c == "writes" else f"{n[0].upper()}{n[1:]} ({c[2:]})"


@dataclass
class DayContext:
    day: pd.Timestamp
    data: dict                               # data.json of the day
    smart: pd.DataFrame                      # alarmed drives + earlier alarmed drives: daily values, <= day
    fleet_day: pd.DataFrame                  # same-model drives on the day: values and 7-day changes (*_d7)
    bands: pd.DataFrame                      # fleet percentiles per day, <= day
    alarms: pd.DataFrame                     # earlier and today's alarms with pattern and status known today
    signals: list
    peer_hours: float = 2000
    scan: dict = field(default_factory=dict)

    def __post_init__(self):
        late = {"smart": self.smart["ds"].max(), "fleet_day": self.fleet_day["ds"].max(),
                "bands": self.bands.index.max(), "alarms": self.alarms["first_alarm_day"].max()}
        bad = [k for k, v in late.items() if pd.notna(v) and v > self.day]
        if bad or self.data["day"] != str(self.day.date()):
            raise ValueError(f"time lock: {bad or 'data.json'} does not belong to {self.day.date()}")

    @property
    def drives(self) -> dict:
        return {d["disk_id"]: d for d in self.data["drives"]}

    def dates(self, days: int) -> pd.DatetimeIndex:
        return pd.date_range(self.day - pd.Timedelta(days=days - 1), self.day)

    def series(self, disk: int, signal: str, days: int = DAYS) -> pd.Series:
        """Daily values on a full calendar; a missing log stays NaN."""
        s = self.smart.loc[self.smart["disk_id"] == disk].set_index("ds")[signal]
        return s.reindex(self.dates(days))

    def gaps(self, days: int = DAYS) -> list:
        return [d for d in self.dates(days) if d not in self.bands.index]

    def peers(self, disk: int) -> pd.DataFrame:
        return ev.peers_of(self.fleet_day, disk, self.day, self.peer_hours)


def scan_drive(ctx: DayContext, disk: int, peers: pd.DataFrame | None = None) -> list[dict]:
    """Every signal of one drive whose value or 7-day change is outside the middle 99% of similar-age drives."""
    me = ctx.fleet_day[ctx.fleet_day["disk_id"] == disk]
    if me.empty:
        return []
    me, p, out = me.iloc[0], ctx.peers(disk) if peers is None else peers, []
    for c in ctx.signals:
        for kind, k in (("value", c), ("change_7d", c + "_d7")):
            x, v = p[k].dropna(), me[k]
            if len(x) < 100 or not np.isfinite(v):
                continue
            lo, hi = x.quantile(TAIL), x.quantile(1 - TAIL)
            if v < lo or v > hi:
                up = bool(v > hi)
                out.append({"signal": c, "name": label(c), "kind": kind, "value": float(v), "low": float(lo), "high": float(hi),
                            "side": "high" if up else "low", "share_as_extreme": float((x >= v).mean() if up else (x <= v).mean()),
                            "in_report": c in ctx.data["signals"], "block_counter": c in BLOCK})
    return out


def scan_day(ctx: DayContext, seed: int = 42, n_ref: int = 100) -> dict:
    """Scan of every drive in the report + how often ordinary drives look abnormal by chance."""
    ids = np.setdiff1d(ctx.fleet_day["disk_id"].to_numpy(), list(ctx.drives))
    ref = np.random.default_rng(seed).choice(ids, min(n_ref, len(ids)), replace=False)
    hit = [any(not a["block_counter"] for a in scan_drive(ctx, int(i))) for i in ref]
    return {"drives": {str(d): scan_drive(ctx, d) for d in ctx.drives},
            "reference": {"drives": len(ref), "share_abnormal_beyond_blocks": float(np.mean(hit)) if len(hit) else None}}


def load_context(model: str, day, cfg: dict) -> DayContext:
    from src.daily import known_tickets
    day, root = pd.Timestamp(day), ROOT / "reports" / "daily"
    smart_dir = ROOT / cfg["paths"]["interim"] / "smart"
    data = json.loads((root / str(day.date()) / "data.json").read_text(encoding="utf-8"))
    tickets = known_tickets(model, day, cfg)
    missing = pd.read_csv(ROOT / cfg["paths"]["reports"] / "eda" / "column_missing_by_model.csv", index_col=0)[model]
    cols = [c for c in missing.index[missing <= cfg["clean"]["max_missing_frac"]] if c.startswith("r_")]
    log = pd.read_csv(root / "alarm_log.csv", parse_dates=["date"])
    log = ev.locked(log[log["kind"] != "ongoing"], day, "date").rename(columns={"date": "first_alarm_day"})
    al = log[["disk_id", "first_alarm_day"]].sort_values(["first_alarm_day", "disk_id"], ignore_index=True)
    start = min(al["first_alarm_day"].min() - pd.Timedelta(days=42), day - pd.Timedelta(days=DAYS + 1))
    smart = ev.add_writes(read_smart(smart_dir, models=[model], columns=cols, disk_ids=al["disk_id"].unique(),
                                     start=str(start.date()), end=str(day.date())))
    al = factor_values(al, smart, cfg["clean"]["max_gap_fill_days"])
    al["status"] = ev.alarm_status(al, tickets, day, cfg["label"]["horizon_days"])["status"]
    # fleet: 60 days of report signals for the bands, the day itself with 7-day changes for the scan
    fl = read_smart(smart_dir, models=[model], columns=cols, start=str((day - pd.Timedelta(days=DAYS + 1)).date()), end=str(day.date()))
    fl = ev.drop_ticketed(ev.add_writes(fl), tickets)
    sig = [c for c in cols if c != "r_9"] + ["writes"]
    bands = ev.fleet_bands(fl, sig)
    today = fl[fl["ds"] == day].copy()
    old = fl[fl["ds"] <= day - pd.Timedelta(days=7)]
    old = old[old["ds"] >= day - pd.Timedelta(days=12)].sort_values("ds").drop_duplicates("disk_id", keep="last").set_index("disk_id")
    for c in sig:                            # change since the last log that is 7-12 days old
        today[c + "_d7"] = today[c] - today["disk_id"].map(old[c])
    ctx = DayContext(day, data, smart[smart["ds"] <= day], today, bands, al, sig, cfg["evidence"]["peer_age_hours"])
    ctx.scan = scan_day(ctx, cfg["seed"])
    return ctx
