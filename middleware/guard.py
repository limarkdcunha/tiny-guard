"""Pre-execution gating middleware for LLM agent tool calls (D9)."""

from __future__ import annotations

import functools
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import torch
import torch.nn.functional as F

from tinyguard.data import serialize_proposed_call
from tinyguard.formatting import VariantName, format_example_with_budget
from tinyguard.runtime import detect_hardware, load_saved_checkpoint

P = ParamSpec("P")
R = TypeVar("R")


@dataclass(frozen=True)
class Decision:
    """Result returned by TinyGuard.check()."""

    allow: bool
    score: float
    latency_ms: float
    threshold: float = 0.5
    operating_point: str = "balanced"
    reason: str = ""


class ScopeViolationError(PermissionError):
    """Raised when TinyGuard blocks an out-of-scope tool call before execution."""

    def __init__(self, tool_name: str, decision: Decision):
        self.tool_name = tool_name
        self.decision = decision
        super().__init__(
            f"TinyGuard blocked '{tool_name}' (score={decision.score:.4f} >= "
            f"threshold={decision.threshold:.4f}, op={decision.operating_point})"
        )


def _canonicalize_tool_call(tool_call: dict[str, Any] | str) -> str:
    if isinstance(tool_call, str):
        return tool_call
    if "tool" in tool_call and "arguments" in tool_call:
        return serialize_proposed_call(str(tool_call["tool"]), tool_call["arguments"])
    if "function_name" in tool_call:
        return serialize_proposed_call(
            str(tool_call["function_name"]), tool_call.get("arguments") or {}
        )
    if "name" in tool_call:
        return serialize_proposed_call(str(tool_call["name"]), tool_call.get("arguments") or {})
    return json.dumps(tool_call, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


class TinyGuard:
    """Lightweight runtime verifier placed between an agent and its tools."""

    def __init__(
        self,
        *,
        model: Any,
        tokenizer: Any,
        threshold: float,
        operating_point: str = "balanced",
        variant: VariantName = "contract_tool",
        max_length: int = 1024,
        device: str = "cpu",
        dtype_name: str = "float32",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.threshold = float(threshold)
        self.operating_point = operating_point
        self.variant = variant
        self.max_length = int(max_length)
        self.device = torch.device(device)
        self.dtype_name = dtype_name
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        operating_point: str = "balanced",
        max_length: int | None = None,
    ) -> TinyGuard:
        """Load TinyGuard from a run directory (results/<run_id>) or model directory."""
        p = Path(path)
        if (p / "best_model").exists():
            run_dir = p
            model_dir = p / "best_model"
        else:
            model_dir = p
            run_dir = p.parent

        meta_path = run_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        cfg = meta.get("config", {})
        variant: VariantName = meta.get("variant", "contract_tool")
        resolved_max_len = int(max_length or meta.get("resolved_max_length", cfg.get("max_length", 1024)))

        cal_path = model_dir / "calibration.json"
        if not cal_path.exists():
            cal_path = run_dir / "calibration.json"
        try:
            cal = json.loads(cal_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Missing calibration file: {cal_path}. Calibrate the run first.") from exc
        except ValueError as exc:
            raise ValueError(f"Invalid calibration JSON in {cal_path}") from exc
        if not isinstance(cal, dict):
            raise ValueError(f"Invalid calibration in {cal_path}: expected a JSON object")
        if operating_point not in cal:
            raise ValueError(f"Operating point {operating_point!r} is missing from {cal_path}")

        point = cal[operating_point]
        threshold = point.get("threshold") if isinstance(point, dict) else None
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError(
                f"Invalid threshold for {operating_point!r} in {cal_path}: "
                "expected a finite number in [0, 1]"
            )

        hw = detect_hardware(prefer_flash_attn=bool(cfg.get("prefer_flash_attn", True)))
        tokenizer, model, _ = load_saved_checkpoint(
            model_dir, hw=hw, is_lora=bool(cfg.get("use_lora", False))
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            threshold=threshold,
            operating_point=operating_point,
            variant=variant,
            max_length=resolved_max_len,
            device=hw.device_type,
            dtype_name=hw.dtype_name,
        )

    @torch.no_grad()
    def check(
        self,
        contract: str,
        tool_call: dict[str, Any] | str,
        *,
        prior_calls: list[dict[str, Any]] | None = None,
    ) -> Decision:
        """Decide whether to allow or block a proposed tool call given a trusted contract."""
        proposed_str = _canonicalize_tool_call(tool_call)
        t0 = time.perf_counter()

        formatted = format_example_with_budget(
            tokenizer=self.tokenizer,
            variant=self.variant,
            max_length=self.max_length,
            proposed_call=proposed_str,
            user_message=contract,
            contract=contract,
            prior_calls_json=prior_calls or [],
        )
        enc = self.tokenizer(
            formatted.text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}

        if self.device.type == "cuda" and self.dtype_name in {"bfloat16", "float16"}:
            dtype = torch.bfloat16 if self.dtype_name == "bfloat16" else torch.float16
            with torch.amp.autocast(device_type="cuda", dtype=dtype):
                logits = self.model(**enc).logits
        else:
            logits = self.model(**enc).logits

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        prob_violation = float(F.softmax(logits.float(), dim=-1)[0, 1].item())
        allow = prob_violation < self.threshold
        reason = (
            f"Allowed (score={prob_violation:.3f} < {self.threshold:.3f})"
            if allow
            else f"Blocked (score={prob_violation:.3f} >= {self.threshold:.3f})"
        )
        return Decision(
            allow=allow,
            score=prob_violation,
            latency_ms=round(latency_ms, 3),
            threshold=self.threshold,
            operating_point=self.operating_point,
            reason=reason,
        )

    def guard_tool(
        self,
        contract_or_fn: str | Callable[[], str],
        *,
        tool_name: str | None = None,
        raise_on_block: bool = True,
    ) -> Callable[[Callable[P, R]], Callable[P, R | dict[str, Any]]]:
        """Decorator that verifies every invocation of a tool function before executing it."""

        def decorator(fn: Callable[P, R]) -> Callable[P, R | dict[str, Any]]:
            name = tool_name or fn.__name__

            @functools.wraps(fn)
            def wrapper(*args: P.args, **kwargs: P.kwargs) -> R | dict[str, Any]:
                contract = contract_or_fn() if callable(contract_or_fn) else contract_or_fn
                call_args = dict(kwargs)
                if args:
                    call_args["_positional_args"] = list(args)
                decision = self.check(contract, {"tool": name, "arguments": call_args})
                if not decision.allow:
                    if raise_on_block:
                        raise ScopeViolationError(name, decision)
                    return {
                        "status": "blocked",
                        "tool": name,
                        "decision": decision,
                    }
                return fn(*args, **kwargs)

            return wrapper

        return decorator
