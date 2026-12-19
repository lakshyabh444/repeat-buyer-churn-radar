"""Unit tests verifying chronological split schedule and purge gaps."""

from __future__ import annotations

import pandas as pd

from src.features import (
    ALL_MONTHLY_SNAPSHOTS,
    HORIZON_DAYS,
    assign_split,
    get_split_schedule,
)


def test_snapshot_count_and_schedule() -> None:
    """Verify the 16 monthly snapshots from 2010-06-10 to 2011-09-10 and split counts."""
    assert len(ALL_MONTHLY_SNAPSHOTS) == 16
    assert ALL_MONTHLY_SNAPSHOTS[0] == pd.Timestamp("2010-06-10")
    assert ALL_MONTHLY_SNAPSHOTS[-1] == pd.Timestamp("2011-09-10")

    schedule = get_split_schedule()
    assert len(schedule.train) == 8
    assert len(schedule.val) == 2
    assert len(schedule.test) == 2
    assert schedule.train[0] == pd.Timestamp("2010-06-10")
    assert schedule.train[-1] == pd.Timestamp("2011-01-10")
    assert schedule.val == (pd.Timestamp("2011-04-10"), pd.Timestamp("2011-05-10"))
    assert schedule.test == (pd.Timestamp("2011-08-10"), pd.Timestamp("2011-09-10"))


def test_label_windows_never_overlap_next_split() -> None:
    """No snapshot's [T, T + 90 days) label window may overlap the next split's start."""
    schedule = get_split_schedule()
    horizon = pd.Timedelta(days=HORIZON_DAYS)

    # Train windows end on or before the first validation snapshot
    first_val = min(schedule.val)
    for train_t in schedule.train:
        assert train_t + horizon <= first_val

    # Validation windows end strictly before the first test snapshot
    first_test = min(schedule.test)
    for val_t in schedule.val:
        assert val_t + horizon <= first_test

    # Gap snapshots must be marked as purged
    assert assign_split("2011-02-10") == "purged"
    assert assign_split("2011-03-10") == "purged"
    assert assign_split("2011-06-10") == "purged"
    assert assign_split("2011-07-10") == "purged"
