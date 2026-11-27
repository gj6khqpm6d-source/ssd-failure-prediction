"""Build tiny fake Tianchi zips with the documented layout, so the pipeline can be tested
without the 8.7 GB download. Each tricky case below exists on purpose:

- disk_id 1 exists in BOTH models (MA1 healthy, MB1 failed)   -> drive key must be (model, disk_id)
- MB1/1 has two tickets (Jan 10 and Jan 25)                    -> only the first failure counts
- MA1/2 fails Jan 20 but keeps logging until Jan 31            -> post-failure rows must be dropped
- MA1/4 skips every 3rd day                                    -> missing days
- n_171 is always empty                                        -> fully-missing column
- r_241 (total LBAs written) ~1e12 growing by 7 per day        -> needs float64 to keep the diffs
- two zips (2018 in a subfolder, 2019 at zip root)             -> member paths may differ
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DRIVES = {"MA1": [1, 2, 3, 4, 5], "MB1": [1, 2, 3]}
DAYS_2018 = pd.date_range("2018-01-01", "2018-01-31")
DAYS_2019 = pd.date_range("2019-01-01", "2019-01-02")
FAILURES = pd.DataFrame({
    "model": ["MA1", "MB1", "MB1"],
    "disk_id": [2, 1, 1],
    "failure_time": ["2018-01-20 13:45:00", "2018-01-10 08:00:00", "2018-01-25 09:00:00"],
})


def day_frame(day: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for model, ids in DRIVES.items():
        for d in ids:
            if model == "MA1" and d == 4 and day.day % 3 == 0:
                continue  # missing day
            k = (day - DAYS_2018[0]).days
            rows.append({
                "disk_id": d, "ds": int(day.strftime("%Y%m%d")), "model": model,
                "r_5": float(d == 2 and model == "MA1") * k,         # reallocated sectors rise on the failing drive
                "n_5": 100.0,
                "r_241": 1_000_000_000_000 + 7 * k + d,              # huge counter
                "n_241": 100.0,
                "r_171": 0.0,
                "n_171": np.nan,                                     # never reported
            })
    return pd.DataFrame(rows)


def expected_rows() -> int:
    return sum(len(day_frame(d)) for d in list(DAYS_2018) + list(DAYS_2019))


def make_fake_raw(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, days, prefix in [("smartlog2018ssd.zip", DAYS_2018, "smartlog2018ssd/"),
                               ("smartlog2019ssd.zip", DAYS_2019, "")]:
        with zipfile.ZipFile(raw_dir / name, "w", zipfile.ZIP_DEFLATED) as zf:
            for day in days:
                zf.writestr(f"{prefix}{day:%Y%m%d}.csv", day_frame(day).to_csv(index=False))
    buf = io.StringIO()
    FAILURES.to_csv(buf, index=False)
    with zipfile.ZipFile(raw_dir / "ssd_failure_label.csv.zip", "w") as zf:
        zf.writestr("ssd_failure_label.csv", buf.getvalue())
        zf.writestr("__MACOSX/._ssd_failure_label.csv", "binary mac metadata, not a real CSV")  # like the real zip
