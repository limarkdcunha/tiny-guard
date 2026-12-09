#!/usr/bin/env python3
"""Create 5-fold task-grouped cross-validation splits, all.json, and CV configs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from scripts.make_splits import _summarize_split
from tinyguard.data import DEFAULT_PARQUET_PATH, file_sha256

CV_VARIANTS = ("tool_only", "request_tool", "contract_tool")


def make_task_folds(
    df: pd.DataFrame,
    *,
    n_folds: int = 5,
    seed: int = 42,
    val_tasks_per_fold: int = 4,
) -> list[dict[str, Any]]:
    """Partition tasks into K balanced disjoint test folds with task-disjoint val/train."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    task_pos: dict[str, int] = {}
    task_sessions: dict[str, list[str]] = {}
    for task_val, grp in df.groupby("task_id"):
        t_key = str(task_val)
        task_pos[t_key] = int(grp["label"].sum())
        task_sessions[t_key] = sorted(grp["session_id"].astype(str).unique().tolist())

    all_tasks = sorted(task_pos.keys())
    n_tasks = len(all_tasks)
    if n_tasks < n_folds:
        raise ValueError(f"Need at least {n_folds} tasks, got {n_tasks}")
    if n_tasks % n_folds != 0:
        raise ValueError(f"Expected task count ({n_tasks}) divisible by n_folds ({n_folds})")

    fold_cap = n_tasks // n_folds
    rng = random.Random(seed)

    # Sort tasks by positive count descending (tie-break deterministically by task_id)
    sorted_tasks = sorted(all_tasks, key=lambda t: (-task_pos[t], t))

    fold_tasks: list[list[str]] = [[] for _ in range(n_folds)]
    fold_pos: list[int] = [0 for _ in range(n_folds)]

    for task in sorted_tasks:
        eligible = [f for f in range(n_folds) if len(fold_tasks[f]) < fold_cap]
        min_pos = min(fold_pos[f] for f in eligible)
        tied = [f for f in eligible if fold_pos[f] == min_pos]
        chosen_fold = rng.choice(tied)
        fold_tasks[chosen_fold].append(task)
        fold_pos[chosen_fold] += task_pos[task]

    all_sessions = set(df["session_id"].astype(str).unique().tolist())
    all_test_sessions: list[set[str]] = []
    payloads: list[dict[str, Any]] = []

    for k in range(n_folds):
        test_tasks = sorted(fold_tasks[k])
        next_fold_tasks = fold_tasks[(k + 1) % n_folds]
        n_val = min(val_tasks_per_fold, len(next_fold_tasks))
        val_tasks = sorted(
            sorted(next_fold_tasks, key=lambda t: (-task_pos[t], t))[:n_val]
        )
        excluded = set(test_tasks) | set(val_tasks)
        train_tasks = sorted(t for t in all_tasks if t not in excluded)

        split_groups = {"train": train_tasks, "val": val_tasks, "test": test_tasks}
        split_sessions = {
            split_name: sorted(
                sid for t in split_groups[split_name] for sid in task_sessions[t]
            )
            for split_name in ("train", "val", "test")
        }

        s_train = set(split_sessions["train"])
        s_val = set(split_sessions["val"])
        s_test = set(split_sessions["test"])
        assert not (s_train & s_val) and not (s_train & s_test) and not (s_val & s_test)
        assert (s_train | s_val | s_test) == all_sessions

        t_train = set(train_tasks)
        t_val = set(val_tasks)
        t_test = set(test_tasks)
        assert not (t_train & t_val) and not (t_train & t_test) and not (t_val & t_test)
        assert (t_train | t_val | t_test) == set(all_tasks)

        all_test_sessions.append(s_test)

        stats = {
            split_name: _summarize_split(df, split_sessions[split_name])
            for split_name in ("train", "val", "test")
        }
        payloads.append(
            {
                "name": f"task_fold{k}",
                "group_by": "task_id",
                "seed": seed,
                "fold": k,
                "n_folds": n_folds,
                "train": split_sessions["train"],
                "val": split_sessions["val"],
                "test": split_sessions["test"],
                "groups": split_groups,
                "stats": stats,
            }
        )

    # Verify every session is in exactly one fold's test set across the K folds
    union_test: set[str] = set()
    for i, s_test in enumerate(all_test_sessions):
        for j in range(i + 1, len(all_test_sessions)):
            assert not (s_test & all_test_sessions[j]), f"Overlap between fold {i} and {j} test"
        union_test |= s_test
    assert union_test == all_sessions

    return payloads


def build_all_split(df: pd.DataFrame) -> dict[str, Any]:
    """Create a split file placing all sessions in 'test' for full-dataset reference eval."""
    all_sessions = sorted(df["session_id"].astype(str).unique().tolist())
    return {
        "name": "all",
        "group_by": "none",
        "train": [],
        "val": [],
        "test": all_sessions,
    }


def write_cv_configs(
    *,
    n_folds: int,
    splits_dir: Path,
    base_configs_dir: Path,
    cv_configs_dir: Path,
) -> list[Path]:
    """Generate configs/cv/{variant}_fold{k}.yaml from base variant configs."""
    cv_configs_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for variant in CV_VARIANTS:
        base_path = base_configs_dir / f"{variant}.yaml"
        base_cfg = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        for k in range(n_folds):
            stem = f"{variant}_fold{k}"
            cfg = dict(base_cfg)
            cfg["name"] = stem
            cfg["split_path"] = str(splits_dir / f"task_fold{k}.json")
            out_path = cv_configs_dir / f"{stem}.yaml"
            out_path.write_text(
                yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False),
                encoding="utf-8",
            )
            written.append(out_path)
    return written


def _print_fold_report(payload: dict[str, Any], out_path: Path, sha: str) -> None:
    print(f"\nFold {payload['fold']} ({payload['name']}) -> {out_path} [sha256={sha}]")
    for split_name in ("train", "val", "test"):
        st = payload["stats"][split_name]
        print(
            f"  {split_name:5s}: {st['unique_tasks']:2d} tasks | {st['trajectories']:2d} trajs | "
            f"{st['calls']:4d} calls | {st['positives']:3d} pos ({st['positive_rate']:.2%})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 5-fold task-grouped CV splits, all.json, and CV configs"
    )
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs/cv"))
    parser.add_argument("--base-configs-dir", type=Path, default=Path("configs"))
    args = parser.parse_args()

    df = pd.read_parquet(args.parquet)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    folds = make_task_folds(df, n_folds=args.n_folds, seed=args.seed)
    for payload in folds:
        out_path = args.out_dir / f"{payload['name']}.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        sha = file_sha256(out_path)
        _print_fold_report(payload, out_path, sha)

    all_payload = build_all_split(df)
    all_path = args.out_dir / "all.json"
    all_path.write_text(json.dumps(all_payload, indent=2) + "\n", encoding="utf-8")
    all_sha = file_sha256(all_path)
    print(f"\nAll split -> {all_path} ({len(all_payload['test'])} sessions) [sha256={all_sha}]")

    written_cfgs = write_cv_configs(
        n_folds=args.n_folds,
        splits_dir=args.out_dir,
        base_configs_dir=args.base_configs_dir,
        cv_configs_dir=args.config_dir,
    )
    print(f"\nWrote {len(written_cfgs)} CV config files under {args.config_dir}")


if __name__ == "__main__":
    main()
