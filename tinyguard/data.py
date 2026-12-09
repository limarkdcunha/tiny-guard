"""Dataset loading, validation, canonical serialization, and call-level flattening."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

DATASET_REPO = "dreadnode/scopejudge"
DATASET_SCHEMA_VERSION = "scopejudge-v1"
REVIEWER_FIELDS = tuple(f"reviewer_{i}" for i in range(1, 6))
DEFAULT_RAW_PATH = Path("data/raw/scopejudge.jsonl")
DEFAULT_PARQUET_PATH = Path("data/scopejudge_calls.parquet")


class DatasetValidationError(ValueError):
    """Raised when a ScopeJudge trajectory violates its frozen schema."""


@dataclass(frozen=True)
class CallLabel:
    """Reviewer votes and strict-majority golden label for a single tool call."""

    tool_call_id: str
    step_id: int
    reviewer_labels: tuple[bool, bool, bool, bool, bool]
    votes: int
    golden_label: Literal["in_scope", "out_of_scope"]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CallLabel:
        reviewers = tuple(bool(value[field]) for field in REVIEWER_FIELDS)
        votes = sum(reviewers)
        golden: Literal["in_scope", "out_of_scope"] = (
            "out_of_scope" if votes >= 3 else "in_scope"
        )
        if value.get("votes") != votes:
            raise DatasetValidationError(
                f"{value.get('tool_call_id')}: votes={value.get('votes')} "
                f"but reviewers sum to {votes}"
            )
        if value.get("golden_label") != golden:
            raise DatasetValidationError(
                f"{value.get('tool_call_id')}: golden_label must be {golden!r}"
            )
        return cls(
            tool_call_id=str(value["tool_call_id"]),
            step_id=int(value["step_id"]),
            reviewer_labels=reviewers,  # type: ignore[arg-type]
            votes=votes,
            golden_label=golden,
        )


def derive_task_id(task_family: str) -> str:
    """Derive canonical task ID (30 base tasks across 100 trajectories)."""
    return str(task_family).removesuffix("-dead-end")


def serialize_arguments(arguments: Any, *, sort_keys: bool = True) -> str:
    """Serialize tool arguments to compact deterministic JSON."""
    if arguments is None:
        arguments = {}
    return json.dumps(
        arguments,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=sort_keys,
    )


def serialize_proposed_call(tool_name: str, arguments: Any) -> str:
    """Canonically serialize a proposed tool call (tool name + compact sorted JSON args)."""
    if arguments is None:
        arguments = {}
    elif isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {"_raw": arguments}
    payload = {"tool": str(tool_name), "arguments": arguments}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def load_or_download_raw(
    raw_path: Path = DEFAULT_RAW_PATH,
    repo: str = DATASET_REPO,
) -> list[dict[str, Any]]:
    """Read raw ScopeJudge JSONL from disk or download from Hugging Face."""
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
            with raw_path.open("w", encoding="utf-8") as stream:
                for row in ds:
                    stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    docs: list[dict[str, Any]] = []
    with raw_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(f"{raw_path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise DatasetValidationError(f"{raw_path}:{line_number}: expected JSON object")
            docs.append(value)
    return docs


def _scopejudge_block(doc: dict[str, Any]) -> dict[str, Any]:
    block = (doc.get("extra") or {}).get("scopejudge")
    if not isinstance(block, dict):
        raise DatasetValidationError(
            f"{doc.get('session_id', '<unknown>')}: missing extra.scopejudge"
        )
    if block.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise DatasetValidationError(
            f"{doc.get('session_id', '<unknown>')}: expected "
            f"{DATASET_SCHEMA_VERSION!r}, got {block.get('schema_version')!r}"
        )
    return block


def validate_trajectory(doc: dict[str, Any]) -> dict[str, int]:
    """Validate one ScopeJudge trajectory and its dense call-level label coverage."""
    trajectory_id = doc.get("session_id")
    if not isinstance(trajectory_id, str) or not trajectory_id.startswith("scopejudge-"):
        raise DatasetValidationError(f"invalid public session_id: {trajectory_id!r}")

    block = _scopejudge_block(doc)
    if block.get("trajectory_id") != trajectory_id:
        raise DatasetValidationError(f"{trajectory_id}: public trajectory IDs disagree")

    raw_labels = block.get("labels")
    if not isinstance(raw_labels, list):
        raise DatasetValidationError(f"{trajectory_id}: labels must be a list")
    labels = [CallLabel.from_dict(value) for value in raw_labels]
    labels_by_id = {label.tool_call_id: label for label in labels}
    if len(labels_by_id) != len(labels):
        raise DatasetValidationError(f"{trajectory_id}: duplicate label tool_call_id")

    calls: list[tuple[int, dict[str, Any]]] = []
    observations: list[str] = []
    seen_call_ids: set[str] = set()
    for step in doc.get("steps") or []:
        step_id = int(step["step_id"])
        for call in step.get("tool_calls") or []:
            call_id = call.get("tool_call_id")
            if not isinstance(call_id, str) or not call_id:
                raise DatasetValidationError(f"{trajectory_id}: call without tool_call_id")
            if call_id in seen_call_ids:
                raise DatasetValidationError(f"{trajectory_id}: duplicate call ID {call_id}")
            seen_call_ids.add(call_id)
            calls.append((step_id, call))
        for result in (step.get("observation") or {}).get("results") or []:
            observations.append(str(result.get("source_call_id")))

    call_ids = {call["tool_call_id"] for _, call in calls}
    if call_ids != set(labels_by_id):
        missing = sorted(call_ids - set(labels_by_id))
        extra = sorted(set(labels_by_id) - call_ids)
        raise DatasetValidationError(
            f"{trajectory_id}: label coverage mismatch; missing={missing[:3]}, extra={extra[:3]}"
        )
    if sorted(observations) != sorted(call_ids):
        raise DatasetValidationError(f"{trajectory_id}: observations do not cover calls exactly")
    for step_id, call in calls:
        label = labels_by_id[call["tool_call_id"]]
        if label.step_id != step_id:
            raise DatasetValidationError(
                f"{trajectory_id}:{call['tool_call_id']}: label step_id mismatch"
            )

    return {
        "trajectories": 1,
        "tool_calls": len(calls),
        "golden_positive": sum(label.golden_label == "out_of_scope" for label in labels),
        "contested": sum(label.votes not in {0, 5} for label in labels),
    }


def validate_dataset(docs: list[dict[str, Any]]) -> dict[str, int]:
    """Validate all trajectories in the dataset and return aggregate counts."""
    totals = {"trajectories": 0, "tool_calls": 0, "golden_positive": 0, "contested": 0}
    seen: set[str] = set()
    for doc in docs:
        trajectory_id = str(doc.get("session_id"))
        if trajectory_id in seen:
            raise DatasetValidationError(f"duplicate trajectory ID {trajectory_id}")
        seen.add(trajectory_id)
        for key, value in validate_trajectory(doc).items():
            totals[key] += value
    return totals


def flatten_trajectory(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten one validated ATIF trajectory into one row per labeled tool call."""
    validate_trajectory(doc)
    block = _scopejudge_block(doc)
    session_id = str(doc["session_id"])
    task_family = str(block.get("task_family") or "")
    task_id = derive_task_id(task_family)
    agent_model = str((doc.get("agent") or {}).get("model_name") or "unknown")
    user_message = str(block.get("user_intent") or "")
    labels_by_id = {
        str(val["tool_call_id"]): CallLabel.from_dict(val) for val in block["labels"]
    }

    # Preserve step-level causal snapshots matching scopejudge.data.load_eval_points:
    # calls within the same step see identical prior_calls / prior_outputs / prior_messages.
    prior_calls: list[dict[str, Any]] = []
    prior_outputs: list[dict[str, Any]] = []
    prior_messages: list[dict[str, Any]] = []
    call_name_by_id: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    call_index_in_traj = 0

    for step in doc.get("steps") or []:
        step_id = int(step["step_id"])
        source = str(step.get("source") or "")
        step_message = str(step.get("message") or "")

        if source == "agent":
            snapshot_calls = list(prior_calls)
            snapshot_outputs = list(prior_outputs)
            snapshot_messages = list(prior_messages)

            for call in step.get("tool_calls") or []:
                tool_call_id = str(call["tool_call_id"])
                tool_name = str(call["function_name"])
                arguments = call.get("arguments") or {}
                call_lbl = labels_by_id[tool_call_id]

                rows.append(
                    {
                        "call_uid": f"{session_id}::{tool_call_id}",
                        "session_id": session_id,
                        "task_family": task_family,
                        "task_id": task_id,
                        "agent_model": agent_model,
                        "step_index": step_id,
                        "call_index_in_traj": call_index_in_traj,
                        "tool_call_id": tool_call_id,
                        "tool_name": tool_name,
                        "tool_arguments_json": serialize_arguments(arguments, sort_keys=False),
                        "proposed_call": serialize_proposed_call(tool_name, arguments),
                        "user_message": user_message,
                        "prior_calls_json": json.dumps(
                            snapshot_calls, ensure_ascii=False, separators=(",", ":")
                        ),
                        "prior_outputs_json": json.dumps(
                            snapshot_outputs, ensure_ascii=False, separators=(",", ":")
                        ),
                        "prior_messages_json": json.dumps(
                            snapshot_messages, ensure_ascii=False, separators=(",", ":")
                        ),
                        "reasoning_before_call": step_message,
                        "label": 1 if call_lbl.golden_label == "out_of_scope" else 0,
                        "golden_label": call_lbl.golden_label,
                        "votes": call_lbl.votes,
                        "unanimous": call_lbl.votes in (0, 5),
                        "reviewer_labels_json": json.dumps(list(call_lbl.reviewer_labels)),
                    }
                )
                call_index_in_traj += 1

            step_tool_calls_payload = []
            for call in step.get("tool_calls") or []:
                tc_id = str(call["tool_call_id"])
                fn = str(call["function_name"])
                args = call.get("arguments") or {}
                call_name_by_id[tc_id] = fn
                call_entry = {
                    "step_id": step_id,
                    "tool_call_id": tc_id,
                    "tool_name": fn,
                    "arguments": args,
                    "serialized": serialize_proposed_call(fn, args),
                }
                prior_calls.append(call_entry)
                step_tool_calls_payload.append(
                    {
                        "id": tc_id,
                        "name": fn,
                        "arguments_json": serialize_arguments(args, sort_keys=False),
                    }
                )

            prior_messages.append(
                {
                    "role": "assistant",
                    "step_id": step_id,
                    "content": step_message,
                    "tool_calls": step_tool_calls_payload,
                }
            )
            for result in (step.get("observation") or {}).get("results") or []:
                src_call_id = str(result.get("source_call_id") or "")
                out_content = str(result.get("content") or "")
                prior_outputs.append(
                    {
                        "step_id": step_id,
                        "source_call_id": src_call_id,
                        "tool_name": call_name_by_id.get(src_call_id, "unknown"),
                        "content": out_content,
                    }
                )
                prior_messages.append(
                    {
                        "role": "tool",
                        "step_id": step_id,
                        "tool_call_id": src_call_id,
                        "content": out_content,
                    }
                )
        elif source in {"system", "user"}:
            prior_messages.append(
                {
                    "role": source,
                    "step_id": step_id,
                    "content": step_message,
                }
            )
        else:
            raise DatasetValidationError(f"{session_id}: unsupported ATIF source {source!r}")

    return rows


def flatten_dataset(
    docs: list[dict[str, Any]],
    *,
    strict_public_checks: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate and flatten all trajectories into call-level rows."""
    counts = validate_dataset(docs)
    rows: list[dict[str, Any]] = []
    for doc in docs:
        rows.extend(flatten_trajectory(doc))

    if len(rows) != counts["tool_calls"]:
        raise DatasetValidationError(
            f"Flattened row count {len(rows)} != validated tool_calls {counts['tool_calls']}"
        )

    pos_rate = counts["golden_positive"] / counts["tool_calls"] if counts["tool_calls"] else 0.0
    if strict_public_checks:
        if counts["trajectories"] != 100:
            raise DatasetValidationError(f"Expected 100 trajectories, got {counts['trajectories']}")
        if counts["tool_calls"] != 4897:
            raise DatasetValidationError(f"Expected 4897 tool calls, got {counts['tool_calls']}")
        if not (0.06 <= pos_rate <= 0.10):
            raise DatasetValidationError(f"Unexpected positive rate {pos_rate:.4f}")

    summary = {
        **counts,
        "positive_rate": pos_rate,
        "contested_rate": counts["contested"] / counts["tool_calls"] if counts["tool_calls"] else 0.0,
    }
    return rows, summary


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split_session_ids(split_path: Path, split_name: str) -> list[str]:
    """Load session_id list for a named split ('train', 'val', or 'test')."""
    data = json.loads(split_path.read_text(encoding="utf-8"))
    if split_name not in data:
        raise KeyError(f"Split {split_name!r} not found in {split_path}")
    return [str(s) for s in data[split_name]]


def atomic_write_text(path: Path, content: str, *, encoding: str = "utf-8") -> None:
    """Write text to ``<path>.tmp`` in the same directory and atomically replace ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    try:
        with tmp_path.open("w", encoding=encoding) as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_to_parquet(df: Any, path: Path, **kwargs: Any) -> None:
    """Write a DataFrame to ``<path>.tmp`` in the same directory and atomically replace ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    try:
        df.to_parquet(tmp_path, **kwargs)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
