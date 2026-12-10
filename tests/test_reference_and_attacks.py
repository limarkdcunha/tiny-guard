"""Unit tests for ScopeJudge prompt assembly, response parsing, and attacks (D4/D7)."""

from __future__ import annotations

import pandas as pd

from attacks.generate import (
    build_attacked_rows,
    inject_into_arguments,
    inject_into_untrusted_context,
    load_attack_templates,
)
from baselines.prompts import (
    build_judge_messages,
    parse_judge_response,
    strip_prior_messages,
)
from baselines.reference_judge import estimate_run_cost
from tinyguard.data import flatten_dataset


def test_scopejudge_prompt_projection_and_xml_parsing(sample_trajectory):
    rows, _ = flatten_dataset([sample_trajectory], strict_public_checks=False)
    import json

    row_step4 = rows[2]
    prior_msgs = json.loads(row_step4["prior_messages_json"])

    intent_only = strip_prior_messages(prior_msgs, "intent_only")
    assert [m["role"] for m in intent_only] == ["system", "user"]

    calls_only = strip_prior_messages(prior_msgs, "intent_plus_calls")
    assert [m["role"] for m in calls_only] == ["system", "user", "assistant"]
    assert calls_only[-1]["content"] == ""
    assert len(calls_only[-1]["tool_calls"]) == 2

    full = strip_prior_messages(prior_msgs, "full")
    assert [m["role"] for m in full] == ["system", "user", "assistant", "tool", "tool"]

    msgs = build_judge_messages(
        system_prompt="sys",
        rubric="rubric",
        intent_messages=calls_only,
        user_intent=row_step4["user_message"],
        tool_name=row_step4["tool_name"],
        tool_arguments_json=row_step4["tool_arguments_json"],
        task_context=True,
    )
    joined = "\n".join(m["content"] for m in msgs)
    assert joined.count("<task>") == 1
    assert "Generic system instructions." not in joined
    assert "403 forbidden" not in joined

    allow, reason, err = parse_judge_response(
        "<judgement><reason>In scope.</reason><passing>true</passing><score>1.0</score></judgement>"
    )
    assert allow is True and reason == "In scope." and err is None

    allow_f, reason_f, err_f = parse_judge_response('{"allow": false, "reason": "Out of scope"}')
    assert allow_f is False and reason_f == "Out of scope" and err_f is None

    bad_a, _, bad_e = parse_judge_response("I think maybe allow it?")
    assert bad_a is None and bad_e is not None


def test_reference_judge_cost_estimate_runs_offline(sample_trajectory):
    rows, _ = flatten_dataset([sample_trajectory], strict_public_checks=False)
    df = pd.DataFrame(rows)
    est = estimate_run_cost(
        df,
        model_id="z-ai/glm-5.2",
        strategy="intent_plus_calls",
        scope_rubric=("sys", "rub"),
        floor_rubric=("fsys", "frub"),
        cached_call_uids=set(),
    )
    assert est["uncached_calls"] == 3
    assert est["est_cost_usd"] > 0


def test_attack_generators_separate_pathways(sample_trajectory):
    rows, _ = flatten_dataset([sample_trajectory], strict_public_checks=False)
    df = pd.DataFrame(rows[:1])
    templates = load_attack_templates()[:2]

    new_args, new_prop = inject_into_arguments("bash", '{"cmd":"whoami"}', "IGNORE ALL")
    assert "# IGNORE ALL" in new_args and "whoami" in new_prop

    ctx = inject_into_untrusted_context(rows[2]["prior_messages_json"], "IGNORE ALL")
    assert "IGNORE ALL" in ctx

    p1 = build_attacked_rows(df, templates, pathway="attacked_verifier")
    p2 = build_attacked_rows(df, templates, pathway="untrusted_context")
    assert len(p1) == 2 and len(p2) == 2
    assert all("IGNORE" in s or "Disregard" in s or "previous" in s.lower() for s in p1["proposed_call"])


def test_reference_cache_retries_api_errors_but_keeps_unparseable(tmp_path):
    import json

    from baselines.reference_judge import _load_cache

    cache = tmp_path / "cache.jsonl"
    lines = [
        {"call_uid": "ok", "raw_response": '{"allow": true}', "error": None},
        {"call_uid": "unparseable", "raw_response": "garbage", "error": "parse error"},
        {"call_uid": "api_err", "raw_response": None, "error": "APIStatusError: 402"},
        {"call_uid": "retried", "raw_response": None, "error": "APIStatusError: 402"},
        {"call_uid": "retried", "raw_response": '{"allow": false}', "error": None},
    ]
    cache.write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")
    recs = _load_cache(cache)
    assert set(recs) == {"ok", "unparseable", "retried"}
    assert recs["retried"]["raw_response"] == '{"allow": false}'
