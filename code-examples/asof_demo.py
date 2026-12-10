"""Synthetic point-in-time and baseline comparisons; no training."""
from datetime import datetime, timedelta, timezone


def visible(rows, cutoff):
    return [r for r in rows if r[0] <= cutoff and r[1] <= cutoff]


def absolute_errors(prediction, actual):
    return abs(prediction - actual), abs(actual)


if __name__ == "__main__":
    t = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    h = timedelta(hours=1)
    rows = [
        (t - h, t - h, "closed"),
        (t - h, t + h, "late"),
        (t + h, t, "future"),
    ]
    assert [r[2] for r in visible(rows, t)] == ["closed"]
    assert absolute_errors(0.01, 0.02) == (0.01, 0.02)
    print("Kline Lab synthetic checks passed")
