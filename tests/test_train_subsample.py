"""Tests for learning-curve training task subsampling."""

from __future__ import annotations

import pandas as pd
import pytest

from tinyguard.train import select_train_tasks


def _make_train_df(n_tasks: int = 20, zero_pos_tasks: int = 0) -> pd.DataFrame:
    rows = []
    for t in range(n_tasks):
        task_id = f"task_{t:02d}"
        pos = 0 if t < zero_pos_tasks else 1
        for c in range(3):
            rows.append(
                {
                    "call_uid": f"s{t}::c{c}",
                    "session_id": f"s{t}",
                    "task_id": task_id,
                    "label": pos if c == 0 else 0,
                }
            )
    return pd.DataFrame(rows)


def test_select_train_tasks_fraction_one_returns_all() -> None:
    df = _make_train_df(20)
    sub_df, tasks = select_train_tasks(df, 1.0, seed=0)
    assert len(sub_df) == len(df)
    assert tasks == sorted(df["task_id"].unique().tolist())


def test_select_train_tasks_count_and_determinism() -> None:
    df = _make_train_df(20)
    sub1, tasks1 = select_train_tasks(df, 0.25, seed=7)
    sub2, tasks2 = select_train_tasks(df, 0.25, seed=7)
    assert tasks1 == tasks2
    assert tasks1 == sorted(tasks1)
    assert len(tasks1) == 5  # round(0.25 * 20)
    assert set(sub1["task_id"].unique()) == set(tasks1)
    assert int(sub1["label"].sum()) > 0
    pd.testing.assert_frame_equal(sub1, sub2)


def test_select_train_tasks_resamples_when_zero_positives() -> None:
    # 19 tasks with 0 positives and 1 task with 1 positive; k=1 will retry until it hits the positive task
    df = _make_train_df(20, zero_pos_tasks=19)
    sub_df, tasks = select_train_tasks(df, 0.05, seed=0)
    assert len(tasks) == 1
    assert int(sub_df["label"].sum()) > 0


def test_select_train_tasks_raises_when_no_positives_exist() -> None:
    df = _make_train_df(10, zero_pos_tasks=10)
    with pytest.raises(RuntimeError, match="Failed to sample"):
        select_train_tasks(df, 0.5, seed=0)


def test_select_train_tasks_invalid_fraction() -> None:
    df = _make_train_df(5)
    with pytest.raises(ValueError):
        select_train_tasks(df, 0.0, seed=0)
    with pytest.raises(ValueError):
        select_train_tasks(df, 1.5, seed=0)
