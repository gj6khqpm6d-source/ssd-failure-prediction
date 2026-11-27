"""Stage 1 - load: turn the raw Tianchi zips into fast, query-able Parquet. (Week 1)

    python -m src.load            # convert everything (resumable: finished days are skipped)

Why this design:
- The two SMART zips hold one CSV per day (2018-01-01 .. 2019-12-31) and unzip to tens of GB,
  more than this laptop's free disk/RAM. So each daily CSV is STREAMED out of the zip, converted,
  and written straight to Parquet - nothing is fully unzipped, nothing big sits in memory.
- Output is split by drive model:  data/interim/smart/model=MA1/20180101.parquet
  ("hive" layout). Later stages can read one model at a time, and Parquet stores columns
  compressed and typed, so reading is ~10-50x faster than CSV.
- A manifest file records which days are done, so an interrupted run can simply be restarted.
"""
import re
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from src.config import ROOT, load_config

DAY_RE = re.compile(r"(\d{8})\.csv$")
MANIFEST = "_converted_days.txt"


# ------------------------------------------------------------------------- helpers
def parse_dates(s: pd.Series) -> pd.Series:
    """Dates come as 20180101 (int or str) or 2018-01-01; return datetime64."""
    s = s.astype(str).str.strip()
    if s.str.fullmatch(r"\d{8}").all():
        return pd.to_datetime(s, format="%Y%m%d")
    return pd.to_datetime(s, format="mixed")


def cast_smart(df: pd.DataFrame) -> pd.DataFrame:
    """Give every column an explicit type.

    n_* (normalized, vendor-scaled 0-255ish health values) -> float32: small, exact.
    r_* (raw counters, e.g. total LBAs written ~1e12)      -> float64: float32 would round
        large counters and destroy day-to-day differences, which are our key features.
    Floats (not ints) because SMART attributes can be missing -> NaN.
    """
    df["disk_id"] = df["disk_id"].astype("int64")
    df["model"] = df["model"].astype(str)
    df["ds"] = parse_dates(df["ds"])
    for c in df.columns:
        if c.startswith("n_"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        elif c.startswith("r_"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return df


def daily_members(zf: zipfile.ZipFile) -> list[tuple[str, zipfile.ZipInfo]]:
    """(yyyymmdd, member) for every daily CSV inside a zip, whatever folder it sits in."""
    out = []
    for info in zf.infolist():
        m = DAY_RE.search(info.filename)
        if m and not info.is_dir() and "__MACOSX" not in info.filename:
            out.append((m.group(1), info))
    return sorted(out, key=lambda t: t[0])


# ------------------------------------------------------------------------ convert
def convert_smart(raw_dir: Path, zip_names: list[str], out_dir: Path, verbose: bool = True) -> dict:
    """Stream every daily CSV out of the zips into out_dir/model=<m>/<yyyymmdd>.parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / MANIFEST
    done = set(manifest.read_text().split()) if manifest.exists() else set()
    stats = {"days_converted": 0, "days_skipped": 0, "rows": 0}
    for name in zip_names:
        path = raw_dir / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - see data/README.md for the download steps")
        with zipfile.ZipFile(path) as zf:
            members = daily_members(zf)
            for i, (day, info) in enumerate(members, 1):
                if day in done:
                    stats["days_skipped"] += 1
                    continue
                with zf.open(info) as f:
                    df = cast_smart(pd.read_csv(f, engine="pyarrow"))  # multi-threaded parser
                for model, g in df.groupby("model", sort=False):
                    d = out_dir / f"model={model}"
                    d.mkdir(exist_ok=True)
                    g.drop(columns="model").to_parquet(d / f"{day}.parquet", index=False)
                with open(manifest, "a") as m:  # mark done only after every model is written
                    m.write(day + "\n")
                stats["days_converted"] += 1
                stats["rows"] += len(df)
                if verbose and (i % 30 == 0 or i == len(members)):
                    print(f"  {name}: {i}/{len(members)} days ({day}), {stats['rows']:,} rows so far")
    return stats


def load_failures(raw_dir: Path, zip_name: str) -> pd.DataFrame:
    """Failure tickets: model, disk_id, failure_time (one row per failure event)."""
    with zipfile.ZipFile(raw_dir / zip_name) as zf:
        # skip macOS metadata copies such as "__MACOSX/._ssd_failure_label.csv" (present in the real zip)
        member = next(i for i in zf.infolist()
                      if i.filename.endswith(".csv") and "__MACOSX" not in i.filename
                      and not i.filename.rsplit("/", 1)[-1].startswith("._"))
        with zf.open(member) as f:
            df = pd.read_csv(f)
    df["model"] = df["model"].astype(str)
    df["disk_id"] = df["disk_id"].astype("int64")
    df["failure_time"] = pd.to_datetime(df["failure_time"].astype(str), format="mixed")
    return df


def read_smart(smart_dir: Path, models: list[str] | None = None, columns: list[str] | None = None,
               start: str | None = None, end: str | None = None,
               disk_ids: list[int] | None = None) -> pd.DataFrame:
    """Read a slice of the converted SMART data (filters are pushed down: only needed files load)."""
    dataset = ds.dataset(smart_dir, format="parquet", partitioning="hive",
                         exclude_invalid_files=True, ignore_prefixes=["_"])
    flt = None
    for cond in [
        ds.field("model").isin(models) if models else None,
        ds.field("disk_id").isin(list(disk_ids)) if disk_ids is not None else None,
        ds.field("ds") >= pd.Timestamp(start) if start else None,
        ds.field("ds") <= pd.Timestamp(end) if end else None,
    ]:
        if cond is not None:
            flt = cond if flt is None else flt & cond
    cols = None if columns is None else list(dict.fromkeys(["model", "disk_id", "ds", *columns]))
    df = dataset.to_table(filter=flt, columns=cols).to_pandas()
    df["model"] = df["model"].astype(str)
    return df.sort_values(["model", "disk_id", "ds"], ignore_index=True)


# --------------------------------------------------------------------------- main
def main() -> None:
    cfg = load_config()
    raw = ROOT / cfg["paths"]["raw"]
    out = ROOT / cfg["paths"]["interim"] / "smart"
    print(f"Converting SMART zips in {raw} -> {out}")
    print(convert_smart(raw, cfg["data"]["smart_zips"], out))
    fail = load_failures(raw, cfg["data"]["failure_zip"])
    fail.to_parquet(ROOT / cfg["paths"]["interim"] / "failures.parquet", index=False)
    print(f"Failure tickets: {len(fail):,} rows, {fail.groupby(['model', 'disk_id']).ngroups:,} drives")


if __name__ == "__main__":
    main()
