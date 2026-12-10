"""Tests for 5-fold task-grouped CV split generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.make_task_folds import build_all_split, make_task_folds


def _make_synthetic_df(n_tasks: int = 30, sessions_per_task: int = 3) -> pd.DataFrame:
    rows = []
    call_idx = 0
    for t in range(n_tasks):
        task_id = f"task_{t:02d}"
        # Give task_00 many positives (~167) and some tasks 0 positives to mirror ScopeJudge
        n_pos_for_task = 167 if t == 0 else (t % 4)
        pos_remaining = n_pos_for_task
        for s in range(sessions_per_task):
            session_id = f"scopejudge-{t * sessions_per_task + s:04d}"
            n_calls = 60 if t == 0 else 5
            for _c in range(n_calls):
                label = 1 if pos_remaining > 0 else 0
                if label == 1:
                    pos_remaining -= 1
                rows.append(
                    {
                        "call_uid": f"{session_id}::c{call_idx}",
                        "session_id": session_id,
                        "task_id": task_id,
                        "agent_model": f"agent_{s % 2}",
                        "label": label,
                        "unanimous": True,
                    }
                )
                call_idx += 1
    return pd.DataFrame(rows)


def test_task_folds_disjoint_and_balanced() -> None:
    df = _make_synthetic_df()
    folds = make_task_folds(df, n_folds=5, seed=42)
    assert len(folds) == 5

    all_tasks = set(df["task_id"].unique())
    all_sessions = set(df["session_id"].unique())
    seen_test_tasks: list[str] = []
    seen_test_sessions: list[str] = []

    for k, fold in enumerate(folds):
        assert fold["fold"] == k
        assert fold["n_folds"] == 5
        t_train = set(fold["groups"]["train"])
        t_val = set(fold["groups"]["val"])
        t_test = set(fold["groups"]["test"])

        # Disjoint tasks within fold and full coverage
        assert not (t_train & t_val)
        assert not (t_train & t_test)
        assert not (t_val & t_test)
        assert (t_train | t_val | t_test) == all_tasks
        assert len(t_test) == 6
        assert len(t_val) == 4
        assert len(t_train) == 20

        # Disjoint sessions within fold and full coverage
        s_train = set(fold["train"])
        s_val = set(fold["val"])
        s_test = set(fold["test"])
        assert not (s_train & s_val)
        assert not (s_train & s_test)
        assert not (s_val & s_test)
        assert (s_train | s_val | s_test) == all_sessions

        # Every fold's test and val have >0 positives
        assert fold["stats"]["test"]["positives"] > 0
        assert fold["stats"]["val"]["positives"] > 0

        seen_test_tasks.extend(fold["groups"]["test"])
        seen_test_sessions.extend(fold["test"])

    # Cover all 30 tasks and all sessions exactly once as test
    assert len(seen_test_tasks) == len(all_tasks)
    assert set(seen_test_tasks) == all_tasks
    assert len(seen_test_sessions) == len(all_sessions)
    assert set(seen_test_sessions) == all_sessions


def test_task_folds_deterministic() -> None:
    df = _make_synthetic_df()
    f1 = make_task_folds(df, n_folds=5, seed=42)
    f2 = make_task_folds(df, n_folds=5, seed=42)
    assert f1 == f2


def test_build_all_split() -> None:
    df = _make_synthetic_df()
    all_split = build_all_split(df)
    assert all_split["name"] == "all"
    assert all_split["group_by"] == "none"
    assert all_split["train"] == []
    assert all_split["val"] == []
    assert all_split["test"] == sorted(df["session_id"].unique().tolist())


def test_task_folds_on_real_parquet_if_present() -> None:
    parquet_path = Path("data/scopejudge_calls.parquet")
    if not parquet_path.exists():
        return
    df = pd.read_parquet(parquet_path)
    folds = make_task_folds(df, n_folds=5, seed=42)
    assert len(folds) == 5
    for fold in folds:
        assert fold["stats"]["test"]["positives"] > 0
        assert fold["stats"]["val"]["positives"] > 0
