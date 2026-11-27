# Data (not committed)

Everything in `data/` except this file is gitignored: the dataset is large and governed by
Tianchi's licence, so each user downloads it themselves.

## Download
1. Create / log in to a Tianchi account.
2. Open https://tianchi.aliyun.com/dataset/dataDetail?dataId=95044
   ("Large-scale SSD Failure Prediction Dataset", Alibaba, DSN'21 / WEFR paper).
3. Download all three files and put them, unmodified (still zipped), in `data/raw/`:

| File | Size | Contents |
|---|---|---|
| `ssd_failure_label.csv.zip` | 140 KB | model, disk_id, failure_time of failed SSDs |
| `smartlog2018ssd.zip` | 4.33 GB | one `yyyymmdd.csv` per day of 2018; 105 cols: disk_id, ds, model, `r_*` raw / `n_*` normalized SMART |
| `smartlog2019ssd.zip` | 4.37 GB | same for 2019 |

Field definitions: https://github.com/alibaba-edu/dcbrain/tree/master/ssd_smart_logs
Licence: CC BY-NC-SA 4.0 — non-commercial use; cite Xu et al., "General Feature Selection for
Failure Prediction in Large-scale SSD Deployment", IEEE/IFIP DSN 2021.

## Folders
| Folder | Contents | Written by |
|---|---|---|
| `raw/` | Original Tianchi files (read-only) | you |
| `interim/` | Cleaned + joined tables (Parquet) | `src/clean.py`, `src/label.py` |
| `processed/` | Feature matrices for training | `src/features.py` |

## File inventory
_TODO after download: one row per file — name, size, rows, columns, date range._
