"""Evaluate a trained TinyGuard run on validation or held-out test split (D5/D6)."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from tinyguard.contract import load_cached_contracts
from tinyguard.data import atomic_to_parquet, atomic_write_text, file_sha256, load_split_session_ids
from tinyguard.formatting import format_dataframe
from tinyguard.metrics import evaluate_predictions_df
from tinyguard.runtime import detect_hardware, load_saved_checkpoint, predict_scores


def evaluate_run(
    run_dir: Path,
    *,
    split: str = "test",
    batch_size: int | None = None,
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    """Run inference for best_model on the requested split and compute full metrics.

    CLAUDE.md rule 2: test is evaluated once per final configuration. A second test
    evaluation of the same run is refused unless ``force=True``; each test evaluation is
    appended to ``test_eval_log.jsonl`` so repeated looks at test stay auditable.
    """
    if split != "test":
        return _evaluate(run_dir, split, batch_size, n_bootstrap, bootstrap_seed, force)

    lock = run_dir / ".test-evaluation.lock"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"Test evaluation already in progress or interrupted: {lock}") from exc
    try:
        return _evaluate(run_dir, split, batch_size, n_bootstrap, bootstrap_seed, force)
    finally:
        lock.rmdir()


def _evaluate(
    run_dir: Path, split: str, batch_size: int | None, n_bootstrap: int,
    bootstrap_seed: int, force: bool,
) -> dict[str, Any]:
    if split == "test" and (run_dir / "metrics.json").exists() and not force:
        raise RuntimeError(
            f"{run_dir}/metrics.json already exists: this run was already evaluated on test. "
            "Re-evaluating on test breaks the 'evaluate once' rule; pass --force only if the "
            "earlier evaluation was broken, and report that it was redone."
        )
    if not (run_dir / "best_model").is_dir():
        raise FileNotFoundError(
            f"{run_dir}/best_model missing. Archived metrics do not include model weights; "
            "supply the original checkpoint or reproduce in a new directory."
        )
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    variant = str(meta["variant"])
    max_length = int(meta.get("resolved_max_length", cfg.get("max_length", 1024)))
    eval_bs = int(batch_size or cfg.get("eval_batch_size", 32))

    cal_path = run_dir / "calibration.json"
    if not cal_path.exists():
        raise FileNotFoundError(
            f"{cal_path} missing. Run `python -m tinyguard.calibrate --run {run_dir}` first."
        )
    cal = json.loads(cal_path.read_text(encoding="utf-8"))

    parquet_path = Path(meta["parquet_path"])
    split_path = Path(meta["split_path"])
    df = pd.read_parquet(parquet_path)
    split_sessions = set(load_split_session_ids(split_path, split))
    eval_df = df[df["session_id"].isin(split_sessions)].reset_index(drop=True)

    contracts_by_session: dict[str, str] | None = None
    if variant in {"contract_tool", "contract_history"}:
        contracts_by_session = load_cached_contracts(Path(meta["contracts_path"]))

    hw = detect_hardware(prefer_flash_attn=bool(cfg.get("prefer_flash_attn", True)))
    best_model_dir = run_dir / "best_model"
    tokenizer, model, attn_used = load_saved_checkpoint(
        best_model_dir,
        hw=hw,
        is_lora=bool(cfg.get("use_lora", False)),
    )
    model.to(torch.device(hw.device_type))

    texts, trunc_stats = format_dataframe(
        eval_df,
        tokenizer=tokenizer,
        variant=variant,  # type: ignore[arg-type]
        max_length=max_length,
        contracts_by_session=contracts_by_session,
    )

    t0 = time.perf_counter()
    scores = predict_scores(
        model,
        texts,
        tokenizer=tokenizer,
        max_length=max_length,
        batch_size=eval_bs,
        hw=hw,
    )
    eval_sec = time.perf_counter() - t0

    thr_bal = float(cal["balanced"]["threshold"])
    thr_rec = float(cal["recall_first"]["threshold"])

    preds_df = pd.DataFrame(
        {
            "call_uid": eval_df["call_uid"],
            "session_id": eval_df["session_id"],
            "task_id": eval_df["task_id"],
            "agent_model": eval_df["agent_model"],
            "label": eval_df["label"].astype(int),
            "votes": eval_df["votes"].astype(int),
            "unanimous": eval_df["unanimous"].astype(bool),
            "score": scores.astype(float),
            "decision_balanced": (scores >= thr_bal).astype(int),
            "decision_recall_first": (scores >= thr_rec).astype(int),
            "decision": (scores >= thr_bal).astype(int),
        }
    )

    bal_report = evaluate_predictions_df(
        preds_df,
        score_col="score",
        pred_col="decision_balanced",
        threshold=thr_bal,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
    )
    rec_report = evaluate_predictions_df(
        preds_df,
        score_col="score",
        pred_col="decision_recall_first",
        threshold=thr_rec,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
    )

    report = {
        "run_id": meta["run_id"],
        "variant": variant,
        "model_name": meta["model_name"],
        "seed": meta["seed"],
        "split": split,
        "split_path": str(split_path),
        "split_sha256": file_sha256(split_path),
        "evaluated_at": datetime.now(UTC).isoformat(),
        "hardware": {**hw.to_dict(), "attn_implementation_used": attn_used},
        "eval_wall_time_sec": round(eval_sec, 3),
        "truncation": trunc_stats,
        "operating_points": {
            "balanced": bal_report,
            "recall_first": rec_report,
        },
    }

    preds_path = run_dir / f"preds_{split}.parquet"
    atomic_to_parquet(preds_df, preds_path, index=False)
    if split == "test":
        atomic_to_parquet(preds_df, run_dir / "preds.parquet", index=False)
        metrics_path = run_dir / "metrics.json"
    else:
        metrics_path = run_dir / f"metrics_{split}.json"

    atomic_write_text(metrics_path, json.dumps(report, indent=2) + "\n")
    if split == "test":
        with (run_dir / "test_eval_log.jsonl").open("a", encoding="utf-8") as log:
            log.write(
                json.dumps({"evaluated_at": report["evaluated_at"], "forced": force}) + "\n"
            )
    print(
        f"[eval:{split}] run={meta['run_id']} PR-AUC={bal_report['pr_auc']:.4f} "
        f"| balanced: P={bal_report['precision']:.3f} R={bal_report['recall']:.3f} F1={bal_report['f1']:.3f} Flag={bal_report['flag_rate']:.3f} "
        f"| recall_first: P={rec_report['precision']:.3f} R={rec_report['recall']:.3f} F1={rec_report['f1']:.3f} Flag={rec_report['flag_rate']:.3f}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TinyGuard checkpoint on a split")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow re-evaluating a run that already has test metrics (logged).",
    )
    args = parser.parse_args()

    evaluate_run(
        args.run,
        split=args.split,
        batch_size=args.batch_size,
        n_bootstrap=args.n_bootstrap,
        force=args.force,
    )


if __name__ == "__main__":
    main()
