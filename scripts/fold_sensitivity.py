"""Compute balanced seed-0 CV sensitivity directly from archived confusion counts."""

from __future__ import annotations

import json
import math
from pathlib import Path

from scripts.analyze_predictions import COUNTS, from_counts, sum_counts


def analyze_folds(results: Path) -> dict:
    summary_path = results / "cv/summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cv = summary["variants"]["contract_tool"]
    sources = [
        results / f"contract_tool_fold{k}_seed0/metrics.json" for k in range(summary["n_folds"])
    ]
    folds = []
    for index, path in enumerate(sources):
        ops = json.loads(path.read_text(encoding="utf-8"))["operating_points"]["balanced"]
        counts = [ops[key] for key in COUNTS]
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError(f"Invalid confusion counts in {path}")
        fold = from_counts(*counts)
        validate_metrics(fold, ops, path)
        validate_metrics(fold, cv["per_fold"][str(index)], summary_path)
        folds.append(fold)
    pooled = sum_counts(folds)
    validate_metrics(pooled, cv["pooled"]["by_seed"]["0"], summary_path)
    return {
        "operating_point": "balanced",
        "seed": 0,
        "sources": [str(path) for path in [summary_path, *sources]],
        "all_folds": pooled,
        "folds": [
            {
                "fold": index,
                **fold,
                "share_of_pooled_tp": fold["tp"] / pooled["tp"] if pooled["tp"] else None,
                "share_of_violations": fold["n_positives"] / pooled["n_positives"]
                if pooled["n_positives"]
                else None,
            }
            for index, fold in enumerate(folds)
        ],
        "leave_one_fold_out": {
            str(index): sum_counts(folds[:index] + folds[index + 1 :])
            for index in range(len(folds))
        },
    }


def validate_metrics(actual: dict, expected: dict, path: Path) -> None:
    for key in ("n_calls", "n_positives", *COUNTS, "precision", "recall", "f1", "fnr"):
        if key not in expected:
            continue
        # Original code uses zero_division=0.
        if not math.isclose(actual[key] or 0, expected[key] or 0, abs_tol=1e-12):
            raise ValueError(
                f"{path}: {key} disagrees with the archived CV summary or confusion counts"
            )
