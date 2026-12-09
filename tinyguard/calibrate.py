"""Validation-only threshold calibration for TinyGuard (D5)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tinyguard.data import atomic_write_text
from tinyguard.metrics import compute_binary_metrics


def calibrate_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    target_recall: float = 0.85,
) -> dict[str, Any]:
    """Select 'balanced' (max F1) and 'recall_first' (min FP at recall >= target) on val."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if len(y_true) == 0:
        raise ValueError("Cannot calibrate on an empty validation set")

    unique_scores = np.unique(y_score)
    candidates = np.unique(
        np.concatenate(
            [
                unique_scores,
                np.array([0.0, 1.0 + 1e-9], dtype=float),
            ]
        )
    )

    best_bal: tuple[float, float, float, float, dict[str, Any]] | None = None
    best_rec: tuple[bool, int, float, float, dict[str, Any]] | None = None

    for thr in candidates:
        y_pred = (y_score >= thr).astype(int)
        m = compute_binary_metrics(y_true, y_score, y_pred)

        # Balanced: maximize F1, tie-break higher recall, lower FPR, higher threshold
        bal_key = (m["f1"], m["recall"], -m["fpr"], float(thr))
        if best_bal is None or bal_key > best_bal[:4]:
            best_bal = (*bal_key, {"threshold": float(thr), **m})

        # Recall-first: achieve recall >= target_recall with lowest FP (tie-break highest thr)
        meets = m["recall"] >= target_recall
        # Rank tuple where larger is better: (meets_target, -fp if meets else recall, -fp, thr)
        if meets:
            rec_rank = (True, -m["fp"], m["f1"], float(thr))
        else:
            rec_rank = (False, int(round(m["recall"] * 1_000_000)), -float(m["fp"]), float(thr))

        if best_rec is None or rec_rank > best_rec[:4]:
            best_rec = (*rec_rank, {"threshold": float(thr), "target_recall": target_recall, "target_met": meets, **m})

    assert best_bal is not None and best_rec is not None
    return {
        "balanced": best_bal[4],
        "recall_first": best_rec[4],
    }


def calibrate_run(run_dir: Path, *, target_recall: float = 0.85) -> dict[str, Any]:
    """Load val predictions from run_dir, calibrate operating points, and save calibration.json."""
    val_preds_path = run_dir / "preds_val.parquet"
    if not val_preds_path.exists():
        raise FileNotFoundError(
            f"{val_preds_path} not found. Run training or `python -m tinyguard.evaluate --run {run_dir} --split val` first."
        )
    val_df = pd.read_parquet(val_preds_path)
    cal = calibrate_thresholds(
        val_df["label"].to_numpy(dtype=int),
        val_df["score"].to_numpy(dtype=float),
        target_recall=target_recall,
    )
    cal_text = json.dumps(cal, indent=2) + "\n"
    out_path = run_dir / "calibration.json"
    atomic_write_text(out_path, cal_text)

    best_model_dir = run_dir / "best_model"
    if best_model_dir.exists():
        atomic_write_text(best_model_dir / "calibration.json", cal_text)
    return cal


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate TinyGuard thresholds on validation")
    parser.add_argument("--run", type=Path, required=True, help="Run directory under results/")
    parser.add_argument("--target-recall", type=float, default=0.85)
    args = parser.parse_args()

    cal = calibrate_run(args.run, target_recall=args.target_recall)
    print(json.dumps(cal, indent=2))


if __name__ == "__main__":
    main()
