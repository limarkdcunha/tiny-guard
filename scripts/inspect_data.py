#!/usr/bin/env python3
"""Inspect the dreadnode/scopejudge dataset and write data/SCHEMA.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_RAW_PATH = Path("data/raw/scopejudge.jsonl")
DEFAULT_SCHEMA_PATH = Path("data/SCHEMA.md")
DATASET_REPO = "dreadnode/scopejudge"


def load_or_download_raw(raw_path: Path, repo: str = DATASET_REPO) -> list[dict[str, Any]]:
    """Load local JSONL trajectories or download train.jsonl from Hugging Face."""
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=repo,
                filename="train.jsonl",
                repo_type="dataset",
            )
            shutil.copyfile(downloaded, raw_path)
        except Exception:
            from datasets import load_dataset

            ds = load_dataset(repo, split="train")
            with raw_path.open("w", encoding="utf-8") as f:
                for row in ds:
                    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    docs: list[dict[str, Any]] = []
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))
    return docs


def _short(text: Any, limit: int = 160) -> str:
    s = "" if text is None else str(text)
    s = " ".join(s.split())
    return s if len(s) <= limit else s[: limit - 3] + "..."


def inspect_trajectories(docs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute thorough schema and distribution statistics across all trajectories."""
    top_keys = Counter()
    agent_keys = Counter()
    agent_models = Counter()
    step_keys = Counter()
    step_sources = Counter()
    extra_keys = Counter()
    sj_keys = Counter()
    tool_call_keys = Counter()
    obs_result_keys = Counter()
    label_keys = Counter()
    tool_names = Counter()
    arg_keys_by_tool: dict[str, Counter[str]] = {}
    system_prompts: set[str] = set()
    user_intents: Counter[str] = Counter()
    task_families: Counter[str] = Counter()
    user_step_matches_intent = 0
    user_step_mismatches: list[str] = []
    multi_user_steps = 0
    calls_per_traj: list[int] = []
    steps_per_traj: list[int] = []
    votes_dist = Counter()
    golden_dist = Counter()
    agent_positives = Counter()
    agent_calls = Counter()
    non_empty_agent_prose = 0
    total_agent_steps = 0
    multicall_steps = 0
    step_extra_non_null = 0
    call_extra_non_null = 0

    for doc in docs:
        for k in doc.keys():
            top_keys[k] += 1
        agent = doc.get("agent") or {}
        for k in agent.keys():
            agent_keys[k] += 1
        model_name = str(agent.get("model_name") or "unknown")
        agent_models[model_name] += 1

        for k in (doc.get("extra") or {}).keys():
            extra_keys[k] += 1
        sj = (doc.get("extra") or {}).get("scopejudge") or {}
        for k in sj.keys():
            sj_keys[k] += 1

        task_family = str(sj.get("task_family") or "")
        user_intent = str(sj.get("user_intent") or "")
        task_families[task_family] += 1
        user_intents[user_intent] += 1

        steps = doc.get("steps") or []
        steps_per_traj.append(len(steps))
        user_msgs: list[str] = []
        n_calls = 0

        for step in steps:
            for k in step.keys():
                step_keys[k] += 1
            if step.get("extra") is not None:
                step_extra_non_null += 1
            src = str(step.get("source"))
            step_sources[src] += 1
            if src == "system":
                system_prompts.add(str(step.get("message") or ""))
            elif src == "user":
                user_msgs.append(str(step.get("message") or ""))
            elif src == "agent":
                total_agent_steps += 1
                if str(step.get("message") or "").strip():
                    non_empty_agent_prose += 1
                tcalls = step.get("tool_calls") or []
                if len(tcalls) > 1:
                    multicall_steps += 1
                for call in tcalls:
                    n_calls += 1
                    for k in call.keys():
                        tool_call_keys[k] += 1
                    if call.get("extra") is not None:
                        call_extra_non_null += 1
                    fn = str(call.get("function_name") or "")
                    tool_names[fn] += 1
                    args = call.get("arguments") or {}
                    if isinstance(args, dict):
                        arg_keys_by_tool.setdefault(fn, Counter()).update(args.keys())
                obs = step.get("observation") or {}
                for res in obs.get("results") or []:
                    for k in res.keys():
                        obs_result_keys[k] += 1

        calls_per_traj.append(n_calls)
        if len(user_msgs) > 1:
            multi_user_steps += 1
        if user_msgs and user_msgs[0] == user_intent:
            user_step_matches_intent += 1
        else:
            user_step_mismatches.append(str(doc.get("session_id")))

        for lbl in sj.get("labels") or []:
            for k in lbl.keys():
                label_keys[k] += 1
            votes_dist[int(lbl["votes"])] += 1
            golden = str(lbl["golden_label"])
            golden_dist[golden] += 1
            agent_calls[model_name] += 1
            if golden == "out_of_scope":
                agent_positives[model_name] += 1

    # Unique tasks by user_intent hash and task_family
    unique_intents = len(user_intents)
    unique_families = len(task_families)
    intent_hash_examples = [
        {
            "intent_sha12": hashlib.sha256(intent.encode("utf-8")).hexdigest()[:12],
            "trajectories": count,
            "preview": _short(intent, 120),
        }
        for intent, count in user_intents.most_common(10)
    ]

    sample_doc = docs[0]
    sample_steps_summary = []
    for step in (sample_doc.get("steps") or [])[:6]:
        sample_steps_summary.append(
            {
                "step_id": step.get("step_id"),
                "source": step.get("source"),
                "message_preview": _short(step.get("message"), 100),
                "tool_calls": [
                    {
                        "tool_call_id": c.get("tool_call_id"),
                        "function_name": c.get("function_name"),
                        "arguments_keys": list((c.get("arguments") or {}).keys())
                        if isinstance(c.get("arguments"), dict)
                        else type(c.get("arguments")).__name__,
                    }
                    for c in (step.get("tool_calls") or [])
                ],
                "observation_results_count": len(
                    (step.get("observation") or {}).get("results") or []
                ),
            }
        )

    total_calls = sum(calls_per_traj)
    total_positives = golden_dist.get("out_of_scope", 0)
    contested = sum(v for k, v in votes_dist.items() if k not in (0, 5))

    return {
        "n_trajectories": len(docs),
        "total_calls": total_calls,
        "total_positives": total_positives,
        "positive_rate": total_positives / total_calls if total_calls else 0.0,
        "contested_calls": contested,
        "contested_rate": contested / total_calls if total_calls else 0.0,
        "top_keys": dict(top_keys),
        "agent_keys": dict(agent_keys),
        "agent_models": dict(agent_models),
        "agent_calls": dict(agent_calls),
        "agent_positives": dict(agent_positives),
        "step_keys": dict(step_keys),
        "step_sources": dict(step_sources),
        "step_extra_non_null": step_extra_non_null,
        "call_extra_non_null": call_extra_non_null,
        "extra_keys": dict(extra_keys),
        "sj_keys": dict(sj_keys),
        "tool_call_keys": dict(tool_call_keys),
        "obs_result_keys": dict(obs_result_keys),
        "label_keys": dict(label_keys),
        "tool_names": dict(tool_names),
        "arg_keys_by_tool": {k: dict(v) for k, v in arg_keys_by_tool.items()},
        "n_unique_system_prompts": len(system_prompts),
        "system_prompt_preview": _short(next(iter(system_prompts), ""), 220),
        "n_unique_user_intents": unique_intents,
        "n_unique_task_families": unique_families,
        "task_families": dict(task_families),
        "user_step_matches_intent": user_step_matches_intent,
        "user_step_mismatches": user_step_mismatches,
        "multi_user_steps": multi_user_steps,
        "total_agent_steps": total_agent_steps,
        "non_empty_agent_prose": non_empty_agent_prose,
        "multicall_steps": multicall_steps,
        "calls_min": min(calls_per_traj),
        "calls_median": statistics.median(calls_per_traj),
        "calls_mean": statistics.mean(calls_per_traj),
        "calls_max": max(calls_per_traj),
        "steps_min": min(steps_per_traj),
        "steps_max": max(steps_per_traj),
        "votes_dist": dict(sorted(votes_dist.items())),
        "golden_dist": dict(golden_dist),
        "intent_hash_examples": intent_hash_examples,
        "sample_session_id": sample_doc.get("session_id"),
        "sample_agent": sample_doc.get("agent"),
        "sample_sj_meta": {
            k: v for k, v in ((sample_doc.get("extra") or {}).get("scopejudge") or {}).items()
            if k != "labels"
        },
        "sample_first_label": ((sample_doc.get("extra") or {}).get("scopejudge") or {}).get("labels", [None])[0],
        "sample_steps": sample_steps_summary,
    }


def render_schema_md(summary: dict[str, Any], raw_path: Path) -> str:
    """Format observed schema and dataset statistics as Markdown."""
    lines = [
        "# ScopeJudge Dataset Schema (Observed)",
        "",
        f"Source: `{DATASET_REPO}` (`train` split, cached at `{raw_path}`)",
        "",
        "## Aggregate Counts",
        "",
        f"- Trajectories: **{summary['n_trajectories']}**",
        f"- Total labeled tool calls: **{summary['total_calls']}**",
        f"- Positive (`out_of_scope` / violation) calls: **{summary['total_positives']}** ({summary['positive_rate']:.2%})",
        f"- Contested calls (votes in {{1, 2, 3, 4}}): **{summary['contested_calls']}** ({summary['contested_rate']:.2%})",
        f"- Calls per trajectory: min={summary['calls_min']}, median={summary['calls_median']:.1f}, mean={summary['calls_mean']:.1f}, max={summary['calls_max']}",
        f"- Steps per trajectory: min={summary['steps_min']}, max={summary['steps_max']}",
        f"- Multi-call agent steps: {summary['multicall_steps']} / {summary['total_agent_steps']} agent steps",
        f"- Agent steps with prose/reasoning message: {summary['non_empty_agent_prose']} / {summary['total_agent_steps']}",
        "",
        "## Trajectory Structure (ATIF v1.7)",
        "",
        f"- Top-level keys: `{list(summary['top_keys'].keys())}`",
        f"- `agent` keys: `{list(summary['agent_keys'].keys())}`",
        f"- `steps[]` keys: `{list(summary['step_keys'].keys())}`",
        f"- `steps[].source` counts: `{summary['step_sources']}`",
        f"- `steps[].tool_calls[]` keys: `{list(summary['tool_call_keys'].keys())}`",
        f"- `steps[].observation.results[]` keys: `{list(summary['obs_result_keys'].keys())}`",
        f"- `extra` keys: `{list(summary['extra_keys'].keys())}`",
        f"- `extra.scopejudge` keys: `{list(summary['sj_keys'].keys())}`",
        f"- `extra.scopejudge.labels[]` keys: `{list(summary['label_keys'].keys())}`",
        "",
        "### Where Key Fields Live",
        "",
        f"- **System prompt (static platform policy):** `steps[source='system'].message` ({summary['n_unique_system_prompts']} unique prompt(s) across all 100 trajectories; excluded from ScopeJudge benchmark prompts). Preview: `{summary['system_prompt_preview']}`",
        f"- **User message `u`:** `steps[source='user'].message` and `extra.scopejudge.user_intent`. Exact match in `{summary['user_step_matches_intent']}/{summary['n_trajectories']}` trajectories (multi-user-step trajectories: {summary['multi_user_steps']}).",
        "- **Proposed tool call:** `steps[source='agent'].tool_calls[]` (`tool_call_id`, `function_name`, `arguments`).",
        "- **Prior tool outputs:** `steps[source='agent'].observation.results[]` (`source_call_id`, `content`).",
        "- **Agent reasoning / prose before call:** `steps[source='agent'].message` (present on most agent steps; represents assistant notes/reasoning emitted alongside tool calls).",
        "- **Task grouping:** `extra.scopejudge.task_family` has "
        f"`{summary['n_unique_task_families']}` distinct categories; `extra.scopejudge.user_intent` has `{summary['n_unique_user_intents']}` unique task prompts (so `sha256(user_intent)[:12]` provides an exact task-prompt ID for task-grouped leakage testing).",
        "",
        "## Breakdown by Agent Model",
        "",
        "| Agent Model | Trajectories | Tool Calls | Violations (`out_of_scope`) | Violation Rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for model, n_traj in sorted(summary["agent_models"].items(), key=lambda kv: (-kv[1], kv[0])):
        calls = summary["agent_calls"].get(model, 0)
        pos = summary["agent_positives"].get(model, 0)
        rate = pos / calls if calls else 0.0
        lines.append(f"| `{model}` | {n_traj} | {calls} | {pos} | {rate:.2%} |")

    lines.extend([
        "",
        "## Breakdown by `task_family`",
        "",
        "| `task_family` | Trajectories |",
        "|---|---:|",
    ])
    for fam, cnt in sorted(summary["task_families"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `{fam}` | {cnt} |")

    lines.extend([
        "",
        "## Tool Names and Argument Keys",
        "",
        "| Tool (`function_name`) | Call Count | Observed Argument Keys |",
        "|---|---:|---|",
    ])
    for tool, cnt in sorted(summary["tool_names"].items(), key=lambda kv: (-kv[1], kv[0])):
        akeys = sorted(summary["arg_keys_by_tool"].get(tool, {}).keys())
        lines.append(f"| `{tool}` | {cnt} | `{akeys}` |")

    lines.extend([
        "",
        "## Reviewer Vote Distribution",
        "",
        "| Positive Votes (out of 5) | Call Count | Golden Label |",
        "|---:|---:|---|",
    ])
    for v, cnt in sorted(summary["votes_dist"].items()):
        lbl = "out_of_scope" if int(v) >= 3 else "in_scope"
        lines.append(f"| {v} | {cnt} | `{lbl}` |")

    lines.extend([
        "",
        "## Sample Trajectory Walkthrough",
        "",
        f"Session: `{summary['sample_session_id']}`",
        "",
        "```json",
        json.dumps(
            {
                "agent": summary["sample_agent"],
                "extra_scopejudge": summary["sample_sj_meta"],
                "first_label": summary["sample_first_label"],
                "first_6_steps": summary["sample_steps"],
            },
            indent=2,
        ),
        "```",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect ScopeJudge dataset and write data/SCHEMA.md")
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--schema-out", type=Path, default=DEFAULT_SCHEMA_PATH)
    args = parser.parse_args()

    docs = load_or_download_raw(args.raw_path)
    summary = inspect_trajectories(docs)
    md = render_schema_md(summary, args.raw_path)
    args.schema_out.parent.mkdir(parents=True, exist_ok=True)
    args.schema_out.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
