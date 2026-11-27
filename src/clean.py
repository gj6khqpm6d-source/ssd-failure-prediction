"""Stage 3 - clean: decide which columns and which drives each drive model uses. (Week 2)

Plain-language reasons:
- Vendors report different SMART attributes (EDA: 58-66 of 102 columns are empty per model), so
  the usable columns are chosen PER MODEL from the EDA missing-value table.
- 273M rows do not fit in memory. We keep every failed drive (they carry all the signal) and a
  random sample of healthy drives. Sampling whole drives (not random rows) keeps each drive's
  history intact, which the time-window features need.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def usable_columns(missing: pd.DataFrame, model: str, max_missing: float) -> tuple[list[str], list[str]]:
    """(raw r_* columns, normalized n_* columns) with at most `max_missing` missing for this model."""
    m = missing[model]
    keep = m.index[m <= max_missing]
    return [c for c in keep if c.startswith("r_")], [c for c in keep if c.startswith("n_")]


def all_drive_ids(model_dir: Path, cache: Path) -> np.ndarray:
    """Every disk_id that ever logged for a model (read only the disk_id column; cached)."""
    if cache.exists():
        return pd.read_parquet(cache)["disk_id"].to_numpy()
    ids = np.unique(np.concatenate([
        pq.read_table(fp, columns=["disk_id"]).column(0).to_numpy()
        for fp in sorted(model_dir.glob("*.parquet"))
    ]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"disk_id": ids}).to_parquet(cache, index=False)
    return ids


def sample_drives(all_ids: np.ndarray, failed_ids: np.ndarray, n_healthy: int, seed: int):
    """All failed drives + a random sample of healthy ones. Returns (failed, healthy, drive_frac)."""
    healthy_all = np.setdiff1d(all_ids, failed_ids)
    rng = np.random.default_rng(seed)
    n = min(n_healthy, len(healthy_all))
    healthy = np.sort(rng.choice(healthy_all, n, replace=False))
    return np.intersect1d(failed_ids, all_ids), healthy, n / len(healthy_all)


def drop_constant(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Columns that never change carry no information."""
    return [c for c in cols if df[c].nunique(dropna=True) > 1]
