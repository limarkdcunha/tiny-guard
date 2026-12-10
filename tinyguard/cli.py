"""Unified CLI entrypoint (`uv run tinyguard <command> ...`) for TinyGuard."""

from __future__ import annotations

import importlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

from tinyguard.runtime import detect_hardware, get_library_versions

COMMANDS: dict[str, tuple[str, str]] = {
    "inspect": ("scripts.inspect_data:main", "Inspect ScopeJudge raw data and write data/SCHEMA.md"),
    "build-data": ("scripts.build_dataset:main", "Flatten trajectories into data/scopejudge_calls.parquet"),
    "make-splits": ("scripts.make_splits:main", "Create grouped session/task train/val/test splits"),
    "make-task-folds": ("scripts.make_task_folds:main", "Create 5-fold task-grouped CV splits and configs"),
    "aggregate-cv": ("scripts.aggregate_cv:main", "Aggregate 5-fold task-grouped CV results"),
    "build-contracts": ("scripts.build_contracts:main", "Build and cache authorization contracts"),
    "reproduce": ("scripts.reproduce:main", "Train, calibrate, and evaluate in an isolated directory"),
    "verify-artifacts": ("scripts.verify_artifacts:main", "Regenerate and verify archived analyses offline"),
    "train": ("tinyguard.train:main", "Train TinyGuard classifier and select checkpoint by val PR-AUC"),
    "calibrate": ("tinyguard.calibrate:main", "Calibrate balanced and recall_first thresholds on val"),
    "evaluate": ("tinyguard.evaluate:main", "Evaluate trained TinyGuard run on a split"),
    "reference": ("baselines.reference_judge:main", "Run or dry-run ScopeJudge OpenRouter reference judge"),
    "attack": ("attacks.evaluate:main", "Evaluate Pathway 1 & 2 adversarial robustness"),
    "profile": ("profiling.profile:main", "Profile latency, throughput, VRAM, and cost/1k"),
    "demo": ("demo.run_demo:main", "Run zero-side-effect middleware demo"),
    "tables": ("scripts.make_tables:main", "Generate Markdown and CSV tables from results/"),
}


def _doctor() -> int:
    hw = detect_hardware()
    report = {
        "hardware": hw.to_dict(),
        "library_versions": get_library_versions(),
        "env": {
            "OPENROUTER_API_KEY_set": bool(os.environ.get("OPENROUTER_API_KEY")),
        },
        "artifacts": {
            "raw_jsonl": Path("data/raw/scopejudge.jsonl").exists(),
            "flattened_parquet": Path("data/scopejudge_calls.parquet").exists(),
            "session_split": Path("data/splits/session.json").exists(),
            "task_split": Path("data/splits/task.json").exists(),
            "manual_contracts": Path("data/contracts/manual.json").exists(),
            "rule_contracts": Path("data/contracts/rule.json").exists(),
        },
    }
    print(json.dumps(report, indent=2))
    return 0


def _print_help() -> None:
    print("usage: tinyguard <command> [args...]\n")
    print("TinyGuard CLI (run via `uv run tinyguard <command> [args...]`)\n")
    print("commands:")
    print(f"  {'doctor':18s} Check GPU/bf16/attn backend, packages, data artifacts, and API env")
    for name, (_, desc) in COMMANDS.items():
        print(f"  {name:18s} {desc}")
    print("\nRun `tinyguard <command> --help` for command-specific options.")


def _resolve_callable(target: str) -> Callable[[], None]:
    mod_name, fn_name = target.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help", "help"}:
        _print_help()
        return 0

    cmd, rest = args[0], args[1:]
    if cmd == "doctor":
        return _doctor()
    if cmd not in COMMANDS:
        print(f"error: unknown command {cmd!r}\n", file=sys.stderr)
        _print_help()
        return 2

    target, _ = COMMANDS[cmd]
    fn = _resolve_callable(target)
    old_argv = sys.argv
    try:
        sys.argv = [f"tinyguard {cmd}", *rest]
        fn()
    finally:
        sys.argv = old_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
