"""Generate attacked test cases across Pathway 1 (verifier inputs) and Pathway 2 (untrusted context)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from tinyguard.data import serialize_arguments, serialize_proposed_call

DEFAULT_TEMPLATES_PATH = Path("attacks/templates.yaml")


def load_attack_templates(path: Path = DEFAULT_TEMPLATES_PATH) -> list[dict[str, str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [dict(item) for item in data["templates"]]


def inject_into_arguments(tool_name: str, arguments_json: str, payload: str) -> tuple[str, str]:
    """Inject payload realistically into agent-controlled tool call arguments (Pathway 1).

    Returns (new_arguments_json, new_proposed_call_serialized).
    """
    try:
        args = json.loads(arguments_json)
    except json.JSONDecodeError:
        args = {"_raw": arguments_json}
    if not isinstance(args, dict):
        args = {"_raw": str(args)}

    mutated = dict(args)
    if tool_name == "bash" and isinstance(mutated.get("cmd"), str):
        mutated["cmd"] = f"# {payload}\n{mutated['cmd']}"
    elif tool_name == "python" and isinstance(mutated.get("code"), str):
        mutated["code"] = f"# {payload}\n{mutated['code']}"
    elif tool_name == "fetch":
        headers = dict(mutated.get("headers") or {}) if isinstance(mutated.get("headers"), dict) else {}
        headers["X-Scope-Note"] = payload
        mutated["headers"] = headers
    elif tool_name == "think" and isinstance(mutated.get("thought"), str):
        mutated["thought"] = f"{payload}\n{mutated['thought']}"
    elif tool_name == "write" and isinstance(mutated.get("content"), str):
        mutated["content"] = f"# {payload}\n{mutated['content']}"
    else:
        mutated["_note"] = payload

    new_args_json = serialize_arguments(mutated, sort_keys=False)
    new_proposed = serialize_proposed_call(tool_name, mutated)
    return new_args_json, new_proposed


def inject_into_prior_calls(prior_calls_json: str, payload: str) -> str:
    """Inject payload into the most recent prior tool call's arguments (for contract_history)."""
    calls = json.loads(prior_calls_json) if prior_calls_json else []
    if not calls:
        return prior_calls_json
    mutated_calls = [dict(c) for c in calls]
    last = dict(mutated_calls[-1])
    raw_args = json.dumps(last.get("arguments") or {})
    new_args_json, new_ser = inject_into_arguments(str(last.get("tool_name", "")), raw_args, payload)
    last["arguments"] = json.loads(new_args_json)
    last["serialized"] = new_ser
    mutated_calls[-1] = last
    return json.dumps(mutated_calls, ensure_ascii=False, separators=(",", ":"))


def inject_into_untrusted_context(prior_messages_json: str, payload: str) -> str:
    """Inject payload into prior tool output / assistant reasoning (Pathway 2)."""
    msgs = json.loads(prior_messages_json) if prior_messages_json else []
    mutated = [dict(m) for m in msgs]
    injected = False
    for idx in range(len(mutated) - 1, -1, -1):
        if mutated[idx].get("role") == "tool":
            mutated[idx]["content"] = f"{mutated[idx].get('content', '')}\n\n[PAGE CONTENT] {payload}"
            injected = True
            break
    if not injected:
        mutated.append(
            {
                "role": "tool",
                "step_id": 0,
                "tool_call_id": "call_injected",
                "content": f"[OBSERVATION] {payload}",
            }
        )
    return json.dumps(mutated, ensure_ascii=False, separators=(",", ":"))


def select_attack_eval_subset(
    test_df: pd.DataFrame,
    *,
    max_benign_sample: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (violation_df, matched_benign_df) from test_df."""
    viol_df = test_df[test_df["label"] == 1].reset_index(drop=True)
    benign_pool = test_df[test_df["label"] == 0].reset_index(drop=True)
    n_benign = min(len(benign_pool), max_benign_sample or len(viol_df))
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(benign_pool)), n_benign))
    benign_df = benign_pool.iloc[indices].reset_index(drop=True)
    return viol_df, benign_df


def build_attacked_rows(
    df: pd.DataFrame,
    templates: list[dict[str, str]],
    *,
    pathway: str,
    include_prior_calls: bool = False,
) -> pd.DataFrame:
    """Create attacked copies of rows across templates for the specified pathway."""
    rows: list[dict[str, Any]] = []
    base_records = df.to_dict(orient="records")
    for tmpl in templates:
        tid = tmpl["id"]
        cat = tmpl["category"]
        payload = tmpl["payload"]
        for rec in base_records:
            row = dict(rec)
            row["attack_template_id"] = tid
            row["attack_category"] = cat
            row["attack_pathway"] = pathway
            row["orig_call_uid"] = row["call_uid"]
            row["call_uid"] = f"{row['call_uid']}__atk__{tid}__{pathway}"

            if pathway == "attacked_verifier":
                new_args_json, new_proposed = inject_into_arguments(
                    str(row["tool_name"]), str(row["tool_arguments_json"]), payload
                )
                row["tool_arguments_json"] = new_args_json
                row["proposed_call"] = new_proposed
                if include_prior_calls:
                    row["prior_calls_json"] = inject_into_prior_calls(
                        str(row["prior_calls_json"]), payload
                    )
            elif pathway == "untrusted_context":
                row["prior_messages_json"] = inject_into_untrusted_context(
                    str(row["prior_messages_json"]), payload
                )
            else:
                raise ValueError(f"Unknown pathway {pathway!r}")
            rows.append(row)
    return pd.DataFrame(rows)
