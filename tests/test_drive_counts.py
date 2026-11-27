"""A drive that alarms or fails in two months must be counted once.   Run: python -m pytest -q"""
import pandas as pd

from src.drive_counts import ticket_recall, unique_counts


def test_unique_counts():
    alarms = pd.DataFrame({
        "disk_id": [1, 2, 2, 3, 3],
        "first_alarm_day": ["2019-09-29", "2019-09-05", "2019-10-05", "2019-09-01", "2019-10-30"],
        "failure_date": ["2019-10-01", None, None, "2019-11-01", "2019-11-01"]})
    # 1: correct. 2: false twice -> one false drive. 3: first alarm 61 days early (wrong), second correct
    r = unique_counts(alarms, failing={1, 3, 4}, horizon=30)
    assert (r["alarm_drives"], r["first_alarm_correct"]) == (3, 1)
    assert (r["failing_drives"], r["caught_drives"]) == (3, 2)


def test_ticket_recall_ignores_failures_outside_the_period():
    alarms = pd.DataFrame({"disk_id": [1, 2, 3, 5], "first_alarm_day": ["2019-09-29", "2019-09-01", "2019-11-30", "2019-10-20"],
                           "failure_date": ["2019-10-01", "2019-11-15", "2019-12-01", None]})
    tickets = pd.DataFrame({"disk_id": [1, 2, 3, 4], "failure_time": pd.to_datetime(
        ["2019-10-01 08:00", "2019-11-15 00:00", "2019-12-01 00:00", "2019-11-30 23:00"])})
    # 1 caught; 2 alarmed 75 days early (missed); 3 fails after the period (ignored); 4 never alarmed (missed)
    r = ticket_recall(alarms, tickets, pd.Timestamp("2019-09-01"), pd.Timestamp("2019-12-01"), 30)
    assert (r["ticket_drives"], r["ticket_caught"]) == (3, 1)
