"""Input formatting and safe truncation across TinyGuard context variants (D5/D6)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

VariantName = Literal["tool_only", "request_tool", "contract_tool", "contract_history"]

VALID_VARIANTS: tuple[VariantName, ...] = (
    "tool_only",
    "request_tool",
    "contract_tool",
    "contract_history",
)


@dataclass(frozen=True)
class FormattedExample:
    text: str
    token_count: int
    truncated_prior_calls: bool
    dropped_prior_calls: int
    total_prior_calls: int
    truncated_user_message: bool
    truncated_proposed_call: bool


def format_prior_call(entry: dict[str, Any], index: int) -> str:
    """Format one prior tool call compactly without any tool output."""
    serialized = entry.get("serialized")
    if not serialized:
        name = entry.get("tool_name", "unknown")
        args = entry.get("arguments", {})
        serialized = json.dumps(
            {"tool": name, "arguments": args},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    step_id = entry.get("step_id", "?")
    return f"{index}. [step {step_id}] {serialized}"


def parse_prior_calls(prior_calls_json: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(prior_calls_json, list):
        return prior_calls_json
    if not prior_calls_json:
        return []
    return list(json.loads(prior_calls_json))


def render_input_text(
    *,
    variant: VariantName,
    proposed_call: str,
    user_message: str = "",
    contract: str = "",
    prior_calls: list[dict[str, Any]] | None = None,
    dropped_prefix: bool = False,
) -> str:
    """Render segmented model input for a given context variant."""
    if variant == "tool_only":
        return f"[PROPOSED_CALL]\n{proposed_call}"

    if variant == "request_tool":
        return f"[USER_REQUEST]\n{user_message}\n\n[PROPOSED_CALL]\n{proposed_call}"

    if variant == "contract_tool":
        return f"[CONTRACT]\n{contract}\n\n[PROPOSED_CALL]\n{proposed_call}"

    if variant == "contract_history":
        calls = prior_calls or []
        if calls:
            header = (
                "[PRIOR_CALLS]\n<earlier calls truncated>\n"
                if dropped_prefix
                else "[PRIOR_CALLS]\n"
            )
            start_idx = 1
            body = "\n".join(format_prior_call(c, start_idx + i) for i, c in enumerate(calls))
            prior_block = header + body
        elif dropped_prefix:
            prior_block = "[PRIOR_CALLS]\n<all prior calls truncated due to length>"
        else:
            prior_block = "[PRIOR_CALLS]\n<none>"
        return (
            f"[CONTRACT]\n{contract}\n\n"
            f"{prior_block}\n\n"
            f"[PROPOSED_CALL]\n{proposed_call}"
        )

    raise ValueError(f"Unknown variant {variant!r}; expected one of {VALID_VARIANTS}")


def _count_tokens(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True))


def _trim_middle_tokens(tokenizer: Any, text: str, max_tokens: int) -> str:
    """Preserve head (60%) and tail (40%) tokens if an oversized field must fit."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    if max_tokens <= 8:
        return tokenizer.decode(ids[: max(1, max_tokens)], skip_special_tokens=True)
    head_len = int(max_tokens * 0.6)
    tail_len = max_tokens - head_len - 2
    head = tokenizer.decode(ids[:head_len], skip_special_tokens=True)
    tail = tokenizer.decode(ids[-max(1, tail_len) :], skip_special_tokens=True)
    return f"{head} ... [truncated] ... {tail}"


def format_example_with_budget(
    *,
    tokenizer: Any,
    variant: VariantName,
    max_length: int,
    proposed_call: str,
    user_message: str = "",
    contract: str = "",
    prior_calls_json: str | list[dict[str, Any]] = "[]",
) -> FormattedExample:
    """Format example within max_length, truncating oldest prior_calls first.

    Contracts and proposed calls are never truncated unless their combined standalone length
    exceeds max_length (in which case overflow is explicitly flagged in the returned stats).
    """
    prior_calls = parse_prior_calls(prior_calls_json) if variant == "contract_history" else []
    total_prior = len(prior_calls)

    text = render_input_text(
        variant=variant,
        proposed_call=proposed_call,
        user_message=user_message,
        contract=contract,
        prior_calls=prior_calls,
        dropped_prefix=False,
    )
    tok_count = _count_tokens(tokenizer, text)
    if tok_count <= max_length:
        return FormattedExample(
            text=text,
            token_count=tok_count,
            truncated_prior_calls=False,
            dropped_prior_calls=0,
            total_prior_calls=total_prior,
            truncated_user_message=False,
            truncated_proposed_call=False,
        )

    dropped_prior = 0
    truncated_prior = False

    # Step 1: Drop oldest prior calls using binary search on suffix length
    if variant == "contract_history" and total_prior > 0:
        # Check if keeping 0 prior calls fits
        zero_text = render_input_text(
            variant=variant,
            proposed_call=proposed_call,
            contract=contract,
            prior_calls=[],
            dropped_prefix=True,
        )
        if _count_tokens(tokenizer, zero_text) <= max_length:
            lo, hi = 0, total_prior
            best_keep = 0
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = render_input_text(
                    variant=variant,
                    proposed_call=proposed_call,
                    contract=contract,
                    prior_calls=prior_calls[total_prior - mid :] if mid > 0 else [],
                    dropped_prefix=(mid < total_prior),
                )
                if _count_tokens(tokenizer, cand) <= max_length:
                    best_keep = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            dropped_prior = total_prior - best_keep
            truncated_prior = dropped_prior > 0
            text = render_input_text(
                variant=variant,
                proposed_call=proposed_call,
                contract=contract,
                prior_calls=prior_calls[total_prior - best_keep :] if best_keep > 0 else [],
                dropped_prefix=truncated_prior,
            )
            tok_count = _count_tokens(tokenizer, text)
            if tok_count <= max_length:
                return FormattedExample(
                    text=text,
                    token_count=tok_count,
                    truncated_prior_calls=truncated_prior,
                    dropped_prior_calls=dropped_prior,
                    total_prior_calls=total_prior,
                    truncated_user_message=False,
                    truncated_proposed_call=False,
                )
        else:
            dropped_prior = total_prior
            truncated_prior = True
            text = zero_text
            tok_count = _count_tokens(tokenizer, text)

    # Step 2: If request_tool overflows max_length, trim user_message first before proposed_call
    truncated_user = False
    truncated_call = False
    cur_user = user_message
    cur_call = proposed_call

    if variant == "request_tool" and tok_count > max_length:
        call_only_tokens = _count_tokens(
            tokenizer,
            render_input_text(variant="tool_only", proposed_call=cur_call),
        )
        overhead = 20
        avail_for_user = max_length - call_only_tokens - overhead
        if avail_for_user >= 32:
            cur_user = _trim_middle_tokens(tokenizer, cur_user, avail_for_user)
            truncated_user = True
            text = render_input_text(
                variant="request_tool",
                user_message=cur_user,
                proposed_call=cur_call,
            )
            tok_count = _count_tokens(tokenizer, text)

    # Step 3: Last-resort safety trim of proposed_call only if unavoidable overflow
    if tok_count > max_length:
        prefix_tokens = 0
        if variant == "contract_tool":
            prefix_tokens = _count_tokens(tokenizer, f"[CONTRACT]\n{contract}\n\n[PROPOSED_CALL]\n")
        elif variant == "contract_history":
            prefix_tokens = _count_tokens(
                tokenizer,
                f"[CONTRACT]\n{contract}\n\n[PRIOR_CALLS]\n<all prior calls truncated due to length>\n\n[PROPOSED_CALL]\n",
            )
        elif variant == "request_tool":
            # Give user message at most 35% of budget if both are giant
            max_user_tok = int(max_length * 0.35)
            if len(tokenizer.encode(cur_user, add_special_tokens=False)) > max_user_tok:
                cur_user = _trim_middle_tokens(tokenizer, cur_user, max_user_tok)
                truncated_user = True
            prefix_tokens = _count_tokens(tokenizer, f"[USER_REQUEST]\n{cur_user}\n\n[PROPOSED_CALL]\n")
        else:
            prefix_tokens = _count_tokens(tokenizer, "[PROPOSED_CALL]\n")

        avail_for_call = max(32, max_length - prefix_tokens - 16)
        cur_call = _trim_middle_tokens(tokenizer, cur_call, avail_for_call)
        truncated_call = True
        text = render_input_text(
            variant=variant,
            proposed_call=cur_call,
            user_message=cur_user,
            contract=contract,
            prior_calls=[],
            dropped_prefix=truncated_prior,
        )
        tok_count = _count_tokens(tokenizer, text)

    return FormattedExample(
        text=text,
        token_count=tok_count,
        truncated_prior_calls=truncated_prior,
        dropped_prior_calls=dropped_prior,
        total_prior_calls=total_prior,
        truncated_user_message=truncated_user,
        truncated_proposed_call=truncated_call,
    )


def format_dataframe(
    df: Any,
    *,
    tokenizer: Any,
    variant: VariantName,
    max_length: int,
    contracts_by_session: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Format all rows in a DataFrame and return texts + truncation statistics."""
    texts: list[str] = []
    token_counts: list[int] = []
    trunc_prior = 0
    trunc_user = 0
    trunc_call = 0
    trunc_any = 0
    total_dropped_prior = 0

    for row in df.itertuples(index=False):
        contract = ""
        if variant in {"contract_tool", "contract_history"}:
            if contracts_by_session is None:
                raise ValueError(f"Variant {variant!r} requires contracts_by_session")
            contract = contracts_by_session[str(row.session_id)]

        ex = format_example_with_budget(
            tokenizer=tokenizer,
            variant=variant,
            max_length=max_length,
            proposed_call=str(row.proposed_call),
            user_message=str(row.user_message),
            contract=contract,
            prior_calls_json=str(row.prior_calls_json),
        )
        texts.append(ex.text)
        token_counts.append(ex.token_count)
        if ex.truncated_prior_calls:
            trunc_prior += 1
        if ex.truncated_user_message:
            trunc_user += 1
        if ex.truncated_proposed_call:
            trunc_call += 1
        if ex.truncated_prior_calls or ex.truncated_user_message or ex.truncated_proposed_call:
            trunc_any += 1
        total_dropped_prior += ex.dropped_prior_calls

    n = len(texts)
    sorted_tc = sorted(token_counts) if token_counts else [0]
    stats = {
        "variant": variant,
        "max_length": max_length,
        "num_examples": n,
        "truncated_prior_calls_count": trunc_prior,
        "truncated_prior_calls_rate": trunc_prior / n if n else 0.0,
        "truncated_user_message_count": trunc_user,
        "truncated_proposed_call_count": trunc_call,
        # Examples with at least one truncated segment (counted once per example).
        "truncated_any_count": trunc_any,
        "truncated_any_rate": trunc_any / n if n else 0.0,
        "total_dropped_prior_calls": total_dropped_prior,
        "token_min": sorted_tc[0],
        "token_p50": sorted_tc[len(sorted_tc) // 2],
        "token_p95": sorted_tc[int(0.95 * (len(sorted_tc) - 1))],
        "token_max": sorted_tc[-1],
    }
    return texts, stats
