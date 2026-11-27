"""Stage 4 - features: describe each drive-day by its current SMART state AND how it is changing.

Why changes matter (the NAND story): a drive with 50 reallocated blocks that has been stable for a
year is very different from one that gained 40 of them last week. Bad blocks, uncorrectable errors
and program/erase failures tend to ACCELERATE as NAND cells wear out, so the recent slope is often
more predictive than the absolute count.

Features per drive-day:
  value         every usable raw (r_*) and normalized (n_*) attribute as reported
  r_X_d{k}      change of raw counter X over the last k calendar days (k = 1, 7, 30)
  n_X_d7        change of normalized value over 7 days (vendors' health % going down)
  r_X_max7      largest single-day jump of X in the last 7 days (sudden error bursts)
Windows are computed on a regular daily grid: missing days (EDA: up to 5 in a row) are forward-
filled for at most `max_fill` days, so "7 days ago" really means 7 calendar days ago.
"""
import numpy as np
import pandas as pd


def regular_grid(df: pd.DataFrame, cols: list[str], max_fill: int) -> pd.DataFrame:
    """One row per drive per calendar day between its first and last log; `_obs` marks real logs."""
    span = df.groupby("disk_id")["ds"].agg(["min", "max"])
    n = ((span["max"] - span["min"]).dt.days + 1).to_numpy()
    starts = np.repeat(np.cumsum(n) - n, n)
    offset = np.arange(n.sum()) - starts
    grid = pd.DataFrame({
        "disk_id": np.repeat(span.index.to_numpy(), n),
        "ds": np.repeat(span["min"].to_numpy(), n) + offset.astype("timedelta64[D]"),
    })
    full = grid.merge(df[["disk_id", "ds", *cols]].assign(_obs=True), on=["disk_id", "ds"], how="left")
    full["_obs"] = full["_obs"].fillna(False).astype(bool)
    full[cols] = full.groupby("disk_id", sort=False)[cols].ffill(limit=max_fill)
    return full


def build_features(df: pd.DataFrame, raw_cols: list[str], norm_cols: list[str],
                   diff_windows: list[int], rmax_window: int, max_fill: int) -> pd.DataFrame:
    """df: one drive model, columns disk_id, ds, raw_cols, norm_cols (any order, gaps allowed).
    Returns one row per ORIGINAL log with value + window features (float32)."""
    cols = raw_cols + norm_cols
    full = regular_grid(df.sort_values(["disk_id", "ds"]), cols, max_fill)
    g = full.groupby("disk_id", sort=False)
    parts = [full[["disk_id", "ds", "_obs"]], full[cols].astype("float32")]
    for k in diff_windows:
        parts.append(g[raw_cols].diff(k).astype("float32").add_suffix(f"_d{k}"))
    parts.append(g[norm_cols].diff(7).astype("float32").add_suffix("_d7"))
    d1 = g[raw_cols].diff(1)
    rmax = (d1.groupby(full["disk_id"].to_numpy(), sort=False)
              .rolling(rmax_window, min_periods=1).max()
              .reset_index(level=0, drop=True).sort_index())
    parts.append(rmax.astype("float32").add_suffix(f"_max{rmax_window}"))
    out = pd.concat(parts, axis=1)
    return out[out["_obs"]].drop(columns="_obs").reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(("r_", "n_"))]
