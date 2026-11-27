"""Week-1 stages (load -> label -> EDA) on fake data with known answers.   Run: python -m pytest -q"""
import pandas as pd
import pytest

from src.eda import run_eda
from src.label import add_labels
from src.load import convert_smart, load_failures, read_smart
from tests.fake_raw import expected_rows, make_fake_raw

ZIPS = ["smartlog2018ssd.zip", "smartlog2019ssd.zip"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("ssd")
    make_fake_raw(root / "raw")
    stats = convert_smart(root / "raw", ZIPS, root / "smart", verbose=False)
    fails = load_failures(root / "raw", "ssd_failure_label.csv.zip")
    return root, stats, fails


def test_convert_all_rows_by_model(data):
    root, stats, _ = data
    assert stats["days_converted"] == 33 and stats["rows"] == expected_rows()
    assert {p.name for p in (root / "smart").glob("model=*")} == {"model=MA1", "model=MB1"}


def test_convert_is_resumable(data):
    root, _, _ = data
    again = convert_smart(root / "raw", ZIPS, root / "smart", verbose=False)
    assert again["days_converted"] == 0 and again["days_skipped"] == 33


def test_types_and_big_counter_precision(data):
    root, _, _ = data
    df = read_smart(root / "smart", models=["MA1"])
    assert str(df["ds"].dtype).startswith("datetime64") and df["n_5"].dtype == "float32"
    d = df[df["disk_id"] == 1]["r_241"].diff().dropna()
    assert (d.loc[d.index[:29]] == 7).all()  # float32 would turn +7 per day on 1e12 into 0 or 65536


def test_read_filters(data):
    root, _, _ = data
    df = read_smart(root / "smart", models=["MB1"], start="2018-01-05", end="2018-01-06")
    assert set(df["model"]) == {"MB1"} and len(df) == 6


def test_labels(data):
    root, _, fails = data
    lab = add_labels(read_smart(root / "smart"), fails, horizon_days=30)
    a2 = lab[(lab.model == "MA1") & (lab.disk_id == 2)]
    assert a2["ds"].max() == pd.Timestamp("2018-01-20")          # rows after failure dropped
    assert (a2["label"] == 1).all()                              # all within 30 days of failure
    b1 = lab[(lab.model == "MB1") & (lab.disk_id == 1)]
    assert b1["ds"].max() == pd.Timestamp("2018-01-10")          # FIRST ticket used, not Jan 25
    a1 = lab[(lab.model == "MA1") & (lab.disk_id == 1)]
    assert len(a1) == 33 and (a1["label"] == 0).all()            # same disk_id, other model: healthy
    short = add_labels(read_smart(root / "smart"), fails, horizon_days=5)
    a2s = short[(short.model == "MA1") & (short.disk_id == 2)]
    assert a2s["label"].sum() == 6 and a2s.loc[a2s["label"] == 1, "days_to_failure"].max() == 5


def test_eda_matches_labels(data, tmp_path):
    root, _, fails = data
    res = run_eda(root / "smart", fails, tmp_path, horizon=30)
    pm = res["per_model"].set_index("model")
    lab = add_labels(read_smart(root / "smart"), fails, horizon_days=30)
    assert res["totals"]["failed_drives_in_tickets"] == 2 and res["totals"]["failure_tickets_raw"] == 3
    for m in ["MA1", "MB1"]:
        assert pm.loc[m, "positive_rows"] == lab[lab.model == m]["label"].sum()
    assert pm.loc["MA1", "drives_with_logs_after_failure"] == 1
    assert pm.loc["MA1", "columns_all_missing"] == 1             # n_171
    assert res["missing"].loc["n_171"].eq(1).all()
