#!/usr/bin/env python3
"""Create reproducible grouped train/val/test splits for ScopeJudge."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from tinyguard.data import DEFAULT_PARQUET_PATH, file_sha256


def _summarize_split(df: pd.DataFrame, session_ids: list[str]) -> dict[str, Any]:
    sub = df[df["session_id"].isin(session_ids)]
    by_agent: dict[str, dict[str, int]] = {}
    for agent, grp in sub.groupby("agent_model"):
        by_agent[str(agent)] = {
            "trajectories": int(grp["session_id"].nunique()),
            "calls": int(len(grp)),
            "positives": int(grp["label"].sum()),
        }
    return {
        "trajectories": int(sub["session_id"].nunique()),
        "calls": int(len(sub)),
        "positives": int(sub["label"].sum()),
        "positive_rate": float(sub["label"].mean()) if len(sub) else 0.0,
        "unanimous_calls": int(sub["unanimous"].sum()),
        "contested_calls": int((~sub["unanimous"]).sum()),
        "unique_tasks": int(sub["task_id"].nunique()),
        "agents": by_agent,
    }


def _score_assignment(
    groups_by_split: dict[str, list[str]],
    group_stats: dict[str, dict[str, Any]],
    total_calls: int,
    total_pos: int,
    all_agents: set[str],
    target_ratios: dict[str, float],
) -> float:
    """Lower score is better: balance call/positive rates + agent & violation diversity."""
    target_pos_rate = total_pos / total_calls if total_calls else 0.0
    penalty = 0.0
    for split_name, grp_ids in groups_by_split.items():
        calls = sum(group_stats[g]["calls"] for g in grp_ids)
        pos = sum(group_stats[g]["positives"] for g in grp_ids)
        agents_with_pos: set[str] = set()
        agents_present: set[str] = set()
        for g in grp_ids:
            for agent, c_cnt in group_stats[g]["agent_calls"].items():
                if c_cnt > 0:
                    agents_present.add(agent)
            for agent, p_cnt in group_stats[g]["agent_pos"].items():
                if p_cnt > 0:
                    agents_with_pos.add(agent)

        call_frac = calls / total_calls if total_calls else 0.0
        pos_rate = pos / calls if calls else 0.0
        penalty += 40.0 * abs(call_frac - target_ratios[split_name])
        penalty += 120.0 * abs(pos_rate - target_pos_rate)
        # Ensure all agents appear and multiple agents contribute violations
        missing_agents = len(all_agents - agents_present)
        missing_pos_agents = len(all_agents - agents_with_pos)
        penalty += 25.0 * missing_agents
        penalty += 5.0 * missing_pos_agents
        if pos == 0:
            penalty += 1000.0
    return penalty


def make_grouped_split(
    df: pd.DataFrame,
    *,
    group_by: str,
    seed: int = 42,
    n_restarts: int = 4000,
) -> dict[str, Any]:
    """Generate a stratified 70/15/15 grouped split without group leakage."""
    group_col = "session_id" if group_by == "session" else "task_id"
    all_agents = set(df["agent_model"].unique().tolist())
    total_calls = len(df)
    total_pos = int(df["label"].sum())

    group_stats: dict[str, dict[str, Any]] = {}
    group_sessions: dict[str, list[str]] = {}
    for g_val, grp in df.groupby(group_col):
        g_key = str(g_val)
        agent_calls = Counter(grp["agent_model"].astype(str))
        agent_pos = Counter(grp[grp["label"] == 1]["agent_model"].astype(str))
        group_stats[g_key] = {
            "calls": int(len(grp)),
            "positives": int(grp["label"].sum()),
            "primary_agent": agent_calls.most_common(1)[0][0],
            "agent_calls": dict(agent_calls),
            "agent_pos": dict(agent_pos),
        }
        group_sessions[g_key] = sorted(grp["session_id"].unique().tolist())

    all_groups = sorted(group_stats.keys())
    n_groups = len(all_groups)
    n_val = max(1, round(0.15 * n_groups))
    n_test = max(1, round(0.15 * n_groups))
    n_train = n_groups - n_val - n_test
    target_ratios = {"train": 0.70, "val": 0.15, "test": 0.15}

    rng = random.Random(seed)
    best_score = float("inf")
    best_assign: dict[str, list[str]] | None = None

    # Pre-bucket by primary_agent (when session-grouped) for stratified sampling
    by_agent: dict[str, list[str]] = defaultdict(list)
    for g in all_groups:
        by_agent[group_stats[g]["primary_agent"]].append(g)

    for _ in range(n_restarts):
        if group_by == "session":
            # Stratified proportional allocation per agent_model, adjusted to exact 70/15/15
            train_g: list[str] = []
            val_g: list[str] = []
            test_g: list[str] = []
            leftover: list[str] = []
            for agent_groups in by_agent.values():
                shuffled = list(agent_groups)
                rng.shuffle(shuffled)
                k = len(shuffled)
                av = round(0.15 * k)
                at = round(0.15 * k)
                # Ensure at least 1 val/test when possible and leave remainder for adjustment
                val_g.extend(shuffled[:av])
                test_g.extend(shuffled[av : av + at])
                train_g.extend(shuffled[av + at :])

            # Adjust counts to exact n_val / n_test
            rng.shuffle(train_g)
            rng.shuffle(val_g)
            rng.shuffle(test_g)
            while len(val_g) > n_val:
                leftover.append(val_g.pop())
            while len(test_g) > n_test:
                leftover.append(test_g.pop())
            train_g.extend(leftover)
            rng.shuffle(train_g)
            while len(val_g) < n_val:
                val_g.append(train_g.pop())
            while len(test_g) < n_test:
                test_g.append(train_g.pop())
            candidate = {"train": train_g, "val": val_g, "test": test_g}
        else:
            shuffled = list(all_groups)
            rng.shuffle(shuffled)
            candidate = {
                "train": shuffled[:n_train],
                "val": shuffled[n_train : n_train + n_val],
                "test": shuffled[n_train + n_val :],
            }

        score = _score_assignment(
            candidate, group_stats, total_calls, total_pos, all_agents, target_ratios
        )
        if score < best_score:
            best_score = score
            best_assign = candidate

    assert best_assign is not None
    split_sessions = {
        split_name: sorted(
            sid for g in best_assign[split_name] for sid in group_sessions[g]
        )
        for split_name in ("train", "val", "test")
    }

    # Verify zero overlap and full coverage
    s_train, s_val, s_test = (
        set(split_sessions["train"]),
        set(split_sessions["val"]),
        set(split_sessions["test"]),
    )
    assert not (s_train & s_val) and not (s_train & s_test) and not (s_val & s_test)
    all_sessions = set(df["session_id"].unique().tolist())
    assert (s_train | s_val | s_test) == all_sessions

    if group_by == "task":
        t_train = set(df[df["session_id"].isin(s_train)]["task_id"])
        t_val = set(df[df["session_id"].isin(s_val)]["task_id"])
        t_test = set(df[df["session_id"].isin(s_test)]["task_id"])
        assert not (t_train & t_val) and not (t_train & t_test) and not (t_val & t_test)

    stats = {
        split_name: _summarize_split(df, split_sessions[split_name])
        for split_name in ("train", "val", "test")
    }
    return {
        "name": group_by,
        "group_by": group_col,
        "seed": seed,
        "train": split_sessions["train"],
        "val": split_sessions["val"],
        "test": split_sessions["test"],
        "groups": {k: sorted(v) for k, v in best_assign.items()},
        "stats": stats,
    }


def _print_split_report(payload: dict[str, Any], out_path: Path, sha: str) -> None:
    print(f"\nSplit '{payload['name']}' (group_by={payload['group_by']}) -> {out_path} [sha256={sha[:12]}]")
    for split_name in ("train", "val", "test"):
        st = payload["stats"][split_name]
        print(
            f"  {split_name:5s}: {st['trajectories']:2d} trajs | "
            f"{st['calls']:4d} calls | {st['positives']:3d} pos ({st['positive_rate']:.2%}) | "
            f"{st['unique_tasks']:2d} tasks | agents={len(st['agents'])}"
        )
        for agent, ast in sorted(st["agents"].items()):
            print(
                f"      {agent:44s}: {ast['trajectories']:2d} trajs, "
                f"{ast['calls']:4d} calls, {ast['positives']:3d} pos"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate grouped train/val/test splits")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET_PATH)
    parser.add_argument(
        "--group",
        choices=("session", "task", "both"),
        default="both",
        help="Grouping level (default: both session and task splits).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    args = parser.parse_args()

    df = pd.read_parquet(args.parquet)
    groups = ["session", "task"] if args.group == "both" else [args.group]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for g in groups:
        payload = make_grouped_split(df, group_by=g, seed=args.seed)
        out_path = args.out_dir / f"{g}.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        sha = file_sha256(out_path)
        _print_split_report(payload, out_path, sha)


if __name__ == "__main__":
    main()
