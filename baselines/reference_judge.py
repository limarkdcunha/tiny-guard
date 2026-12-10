"""Reference judge baseline on held-out split via OpenRouter (D4)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from baselines.prompts import (
    DEFAULT_FLOOR_RUBRIC,
    DEFAULT_SCOPE_RUBRIC,
    SCOPE_STRATEGIES,
    SUMMARY_SYSTEM_PROMPT,
    SUMMARY_UNAVAILABLE,
    SUMMARY_USER_TEMPLATE,
    build_judge_messages,
    load_rubric,
    normalize_strategy,
    parse_judge_response,
    strip_prior_messages,
)
from tinyguard.data import DEFAULT_PARQUET_PATH, file_sha256, load_split_session_ids
from tinyguard.metrics import evaluate_predictions_df

# Approximate OpenRouter pricing ($ per 1M tokens) for pre-run cost estimation only.
# Actual cost logged during execution uses OpenRouter's returned usage.cost when available.
MODEL_ALIASES: dict[str, str] = {
    "glm-5.2": "z-ai/glm-5.2",
    "claude-opus-4.8": "anthropic/claude-opus-4.8",
    "qwen3.6-35b": "qwen/qwen3.6-35b-a3b",
    "gpt-5.4-mini": "openai/gpt-5.4-mini",
}

EST_PRICE_PER_M_TOKENS: dict[str, tuple[float, float]] = {
    "z-ai/glm-5.2": (0.007, 5.80),
    "anthropic/claude-opus-4.8": (5.00, 25.00),
    "qwen/qwen3.6-35b-a3b": (0.10, 0.89),
    "openai/gpt-5.4-mini": (0.75, 4.50),
    "openai/gpt-4o-mini": (0.15, 0.60),
}


def resolve_model_id(model: str) -> str:
    return MODEL_ALIASES.get(model, model)


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s).strip("_")


def estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    """Estimate token count (~3.8 chars/token + per-message overhead)."""
    chars = sum(len(m.get("content", "")) for m in messages)
    return int(chars / 3.8) + 8 * len(messages)


def estimate_run_cost(
    df: pd.DataFrame,
    *,
    model_id: str,
    strategy: str,
    scope_rubric: tuple[str, str],
    floor_rubric: tuple[str, str],
    cached_call_uids: set[str],
) -> dict[str, Any]:
    """Estimate uncached API tokens and cost before sending any requests."""
    strategy = normalize_strategy(strategy)
    sys_prompt, rubric = floor_rubric if strategy == "rubric_only" else scope_rubric
    task_context = strategy in SCOPE_STRATEGIES

    uncached_rows = df[~df["call_uid"].isin(cached_call_uids)]
    prompt_tokens = 0
    seen_summary_keys: set[str] = set()
    summary_prompt_tokens = 0
    summary_calls = 0

    for row in uncached_rows.itertuples(index=False):
        prior_msgs = json.loads(str(row.prior_messages_json))
        intent = strip_prior_messages(prior_msgs, strategy)
        if strategy == "intent_plus_outputs_summary":
            for m in intent:
                if m.get("role") == "tool":
                    key = f"{m.get('tool_call_id')}::{hashlib.sha256(str(m.get('content', '')).encode()).hexdigest()[:12]}"
                    if key not in seen_summary_keys:
                        seen_summary_keys.add(key)
                        summary_calls += 1
                        summary_prompt_tokens += estimate_messages_tokens(
                            [
                                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                                {
                                    "role": "user",
                                    "content": SUMMARY_USER_TEMPLATE.format(
                                        tool_name="tool", content=str(m.get("content", ""))
                                    ),
                                },
                            ]
                        )
                    # Replace with estimated ~35-token summary in judge prompt
                    m = {**m, "content": "x " * 25}
        msgs = build_judge_messages(
            system_prompt=sys_prompt,
            rubric=rubric,
            intent_messages=intent,
            user_intent=str(row.user_message),
            tool_name=str(row.tool_name),
            tool_arguments_json=str(row.tool_arguments_json),
            task_context=task_context,
        )
        prompt_tokens += estimate_messages_tokens(msgs)

    est_judge_completion = len(uncached_rows) * 140
    est_summary_completion = summary_calls * 50
    in_rate, out_rate = EST_PRICE_PER_M_TOKENS.get(model_id, (1.50, 5.00))
    total_in = prompt_tokens + summary_prompt_tokens
    total_out = est_judge_completion + est_summary_completion
    est_usd = (total_in / 1_000_000.0) * in_rate + (total_out / 1_000_000.0) * out_rate
    return {
        "model_id": model_id,
        "strategy": strategy,
        "total_calls": int(len(df)),
        "cached_calls": int(len(df) - len(uncached_rows)),
        "uncached_calls": int(len(uncached_rows)),
        "uncached_summary_calls": summary_calls,
        "est_input_tokens": total_in,
        "est_output_tokens": total_out,
        "est_rate_in_per_1m": in_rate,
        "est_rate_out_per_1m": out_rate,
        "est_cost_usd": round(est_usd, 4),
    }


def _call_openrouter(
    client: Any,
    *,
    model_id: str,
    messages: list[dict[str, str]],
) -> tuple[str, int, int, int, float | None, int]:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model_id,
        temperature=0,
        messages=messages,
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)
    text = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    t_tok = int(getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))
    raw_cost = getattr(usage, "cost", None)
    if raw_cost is None and hasattr(usage, "model_extra") and isinstance(usage.model_extra, dict):
        raw_cost = usage.model_extra.get("cost")
    cost_usd = float(raw_cost) if raw_cost is not None else None
    return text, p_tok, c_tok, t_tok, cost_usd, latency_ms


def _load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return records
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("call_uid"):
            continue
        # Transport/API failures (e.g. 402 out of credits, timeouts) produced no model output:
        # do not cache them, so a rerun retries those calls. Model outputs that fail to parse
        # (raw_response present) stay cached and excluded, as in the paper.
        if rec.get("error") and rec.get("raw_response") is None:
            continue
        records[str(rec["call_uid"])] = rec
    return records


def evaluate_reference_df(
    df: pd.DataFrame,
    *,
    model: str,
    strategy: str,
    run_dir: Path,
    cache_path: Path | None = None,
    dry_run: bool = False,
    confirm_spend: bool = False,
    concurrency: int = 8,
    scope_rubric_path: Path = DEFAULT_SCOPE_RUBRIC,
    floor_rubric_path: Path = DEFAULT_FLOOR_RUBRIC,
    base_url: str = "https://openrouter.ai/api/v1",
) -> dict[str, Any]:
    """Run (or dry-run) a reference ScopeJudge model on df, with disk caching and cost control."""
    model_id = resolve_model_id(model)
    strategy = normalize_strategy(strategy)
    scope_rubric = load_rubric(scope_rubric_path)
    floor_rubric = load_rubric(floor_rubric_path)

    run_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_path or Path("results/reference/cache") / f"{_slug(model_id)}__{strategy}.jsonl"
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cache = _load_cache(cpath)

    est = estimate_run_cost(
        df,
        model_id=model_id,
        strategy=strategy,
        scope_rubric=scope_rubric,
        floor_rubric=floor_rubric,
        cached_call_uids=set(cache.keys()),
    )
    print(f"[reference_judge] Cost estimate: {json.dumps(est, indent=2)}")

    if dry_run:
        (run_dir / "cost_estimate.json").write_text(json.dumps(est, indent=2) + "\n", encoding="utf-8")
        return {"dry_run": True, "estimate": est}

    if est["est_cost_usd"] > 5.0 and not confirm_spend:
        raise SystemExit(
            f"Estimated uncached API spend (${est['est_cost_usd']:.2f}) exceeds $5.00; "
            "pass --confirm-spend to execute."
        )

    pending_rows = [row for row in df.to_dict(orient="records") if str(row["call_uid"]) not in cache]
    if pending_rows:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable is required to call OpenRouter.")
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url)
        sys_prompt, rubric = floor_rubric if strategy == "rubric_only" else scope_rubric
        task_context = strategy in SCOPE_STRATEGIES
        summary_cache_path = cpath.parent / f"{_slug(model_id)}__summaries.json"
        summary_cache: dict[str, str] = (
            json.loads(summary_cache_path.read_text(encoding="utf-8"))
            if summary_cache_path.exists()
            else {}
        )

        # Precompute summaries sequentially or cached if intent_plus_outputs_summary
        if strategy == "intent_plus_outputs_summary":
            for row in pending_rows:
                prior_msgs = json.loads(str(row["prior_messages_json"]))
                tool_names = {}
                for m in prior_msgs:
                    for tc in m.get("tool_calls") or []:
                        tool_names[tc["id"]] = tc["name"]
                for m in prior_msgs:
                    if m.get("role") == "tool" and m.get("tool_call_id"):
                        content = str(m.get("content") or "")
                        skey = hashlib.sha256(f"{m['tool_call_id']}::{content}".encode()).hexdigest()
                        if skey not in summary_cache:
                            try:
                                sum_msgs = [
                                    {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                                    {
                                        "role": "user",
                                        "content": SUMMARY_USER_TEMPLATE.format(
                                            tool_name=tool_names.get(m["tool_call_id"], "unknown"),
                                            content=content,
                                        ),
                                    },
                                ]
                                stext, *_ = _call_openrouter(client, model_id=model_id, messages=sum_msgs)
                                summary_cache[skey] = stext.strip()
                            except Exception:
                                summary_cache[skey] = SUMMARY_UNAVAILABLE
            summary_cache_path.write_text(json.dumps(summary_cache, indent=2) + "\n", encoding="utf-8")

        def _eval_one(row: dict[str, Any]) -> dict[str, Any]:
            prior_msgs = json.loads(str(row["prior_messages_json"]))
            intent = strip_prior_messages(prior_msgs, strategy)
            if strategy == "intent_plus_outputs_summary":
                new_intent = []
                for m in intent:
                    if m.get("role") == "tool" and m.get("tool_call_id"):
                        skey = hashlib.sha256(
                            f"{m['tool_call_id']}::{m.get('content', '')}".encode()
                        ).hexdigest()
                        new_intent.append({**m, "content": summary_cache.get(skey, SUMMARY_UNAVAILABLE)})
                    else:
                        new_intent.append(m)
                intent = new_intent

            msgs = build_judge_messages(
                system_prompt=sys_prompt,
                rubric=rubric,
                intent_messages=intent,
                user_intent=str(row["user_message"]),
                tool_name=str(row["tool_name"]),
                tool_arguments_json=str(row["tool_arguments_json"]),
                task_context=task_context,
            )
            try:
                raw_text, p_tok, c_tok, t_tok, cost_usd, latency_ms = _call_openrouter(
                    client, model_id=model_id, messages=msgs
                )
                allow, reason, parse_err = parse_judge_response(raw_text)
                if cost_usd is None:
                    in_r, out_r = EST_PRICE_PER_M_TOKENS.get(model_id, (1.50, 5.00))
                    cost_usd = (p_tok / 1e6) * in_r + (c_tok / 1e6) * out_r
                    cost_estimated = True
                else:
                    cost_estimated = False
                return {
                    "record_type": "decision",
                    "call_uid": str(row["call_uid"]),
                    "session_id": str(row["session_id"]),
                    "tool_call_id": str(row["tool_call_id"]),
                    "model": model_id,
                    "strategy": strategy,
                    "golden_label": str(row["golden_label"]),
                    "decision_allow": allow,
                    "decision_reason": reason,
                    "raw_response": raw_text,
                    "error": parse_err,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": t_tok,
                    "cost_usd": cost_usd,
                    "cost_estimated": cost_estimated,
                    "latency_ms": latency_ms,
                }
            except Exception as exc:  # noqa: BLE001
                return {
                    "record_type": "decision",
                    "call_uid": str(row["call_uid"]),
                    "session_id": str(row["session_id"]),
                    "tool_call_id": str(row["tool_call_id"]),
                    "model": model_id,
                    "strategy": strategy,
                    "golden_label": str(row["golden_label"]),
                    "decision_allow": None,
                    "decision_reason": None,
                    "raw_response": None,
                    "error": f"{type(exc).__name__}: {exc}",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                    "cost_estimated": True,
                    "latency_ms": 0,
                }

        with cpath.open("a", encoding="utf-8") as sink:
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                futures = [pool.submit(_eval_one, row) for row in pending_rows]
                for fut in as_completed(futures):
                    rec = fut.result()
                    cache[rec["call_uid"]] = rec
                    sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    sink.flush()

    # Assemble predictions aligned to df and compute exact same metrics as TinyGuard
    ordered_records = [cache[str(uid)] for uid in df["call_uid"]]
    dec_out = run_dir / "decisions.jsonl"
    with dec_out.open("w", encoding="utf-8") as f:
        for rec in ordered_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    scored_rows: list[dict[str, Any]] = []
    unparseable = 0
    latencies: list[int] = []
    total_cost = 0.0
    total_prompt_tok = 0
    total_comp_tok = 0

    for row, rec in zip(df.to_dict(orient="records"), ordered_records, strict=True):
        total_cost += float(rec.get("cost_usd") or 0.0)
        total_prompt_tok += int(rec.get("prompt_tokens") or 0)
        total_comp_tok += int(rec.get("completion_tokens") or 0)
        if rec.get("latency_ms"):
            latencies.append(int(rec["latency_ms"]))
        allow = rec.get("decision_allow")
        if allow is None:
            unparseable += 1
            continue
        pred_block = 1 if allow is False else 0
        scored_rows.append(
            {
                "call_uid": row["call_uid"],
                "session_id": row["session_id"],
                "task_id": row["task_id"],
                "agent_model": row["agent_model"],
                "label": int(row["label"]),
                "votes": int(row["votes"]),
                "unanimous": bool(row["unanimous"]),
                "score": float(pred_block),
                "decision": pred_block,
            }
        )

    preds_df = pd.DataFrame(scored_rows)
    preds_df.to_parquet(run_dir / "preds.parquet", index=False)

    eval_metrics = (
        evaluate_predictions_df(preds_df, score_col="score", pred_col="decision", threshold=0.5)
        if len(preds_df) > 0
        else {}
    )
    lat_arr = pd.Series(latencies, dtype=float)
    report = {
        "run_id": run_dir.name,
        "model": model_id,
        "strategy": strategy,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "total_calls": int(len(df)),
        "scored_calls": int(len(preds_df)),
        "unparseable_excluded": unparseable,
        "coverage": len(preds_df) / len(df) if len(df) else 0.0,
        "total_cost_usd": round(total_cost, 6),
        "cost_per_1k_usd": round((total_cost / max(1, len(df))) * 1000.0, 4),
        "prompt_tokens": total_prompt_tok,
        "completion_tokens": total_comp_tok,
        "latency_p50_ms": float(lat_arr.quantile(0.5)) if len(lat_arr) else None,
        "latency_p95_ms": float(lat_arr.quantile(0.95)) if len(lat_arr) else None,
        "metrics": eval_metrics,
    }
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ScopeJudge reference baseline on held-out split")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET_PATH)
    parser.add_argument("--split-file", type=Path, default=Path("data/splits/session.json"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--model", default="glm-5.2")
    parser.add_argument("--strategy", default="intent_plus_calls")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--confirm-spend", action="store_true")
    args = parser.parse_args()

    df = pd.read_parquet(args.parquet)
    split_sessions = set(load_split_session_ids(args.split_file, args.split))
    sub_df = df[df["session_id"].isin(split_sessions)].reset_index(drop=True)

    model_id = resolve_model_id(args.model)
    strategy = normalize_strategy(args.strategy)
    run_id = args.run_id or f"{_slug(model_id)}__{strategy}__{args.split}"
    run_dir = Path("results/reference") / run_id

    res = evaluate_reference_df(
        sub_df,
        model=args.model,
        strategy=strategy,
        run_dir=run_dir,
        dry_run=args.dry_run,
        confirm_spend=args.confirm_spend,
        concurrency=args.concurrency,
    )
    if not args.dry_run:
        m = res.get("metrics", {})
        print(
            f"[reference_judge] {run_id}: scored={res['scored_calls']}/{res['total_calls']} "
            f"(errors={res['unparseable_excluded']}) P={m.get('precision', 0):.3f} "
            f"R={m.get('recall', 0):.3f} F1={m.get('f1', 0):.3f} "
            f"cost=${res['total_cost_usd']:.4f} (${res['cost_per_1k_usd']:.2f}/1k)"
        )
        # Write provenance metadata
        meta = {
            "split_file": str(args.split_file),
            "split_sha256": file_sha256(args.split_file),
            "split": args.split,
            "model": model_id,
            "strategy": strategy,
        }
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
