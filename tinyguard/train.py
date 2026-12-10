"""Train TinyGuard classifier with validation PR-AUC model selection (D5/D6)."""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

from tinyguard.calibrate import calibrate_thresholds
from tinyguard.contract import load_cached_contracts
from tinyguard.data import file_sha256, load_split_session_ids
from tinyguard.formatting import VALID_VARIANTS, format_dataframe
from tinyguard.runtime import (
    DynamicPaddingCollator,
    TokenizedCallDataset,
    build_loss_fn,
    detect_hardware,
    get_git_commit,
    get_library_versions,
    load_tokenizer_and_model,
    load_yaml_config,
    predict_scores,
    set_global_seed,
)


def select_train_tasks(
    train_df: pd.DataFrame,
    fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Subsample training rows by task_id, ensuring at least one positive call."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"train_task_fraction must be in (0, 1], got {fraction!r}")
    unique_tasks = sorted(train_df["task_id"].astype(str).unique().tolist())
    if fraction == 1.0:
        return train_df, unique_tasks
    if not unique_tasks:
        raise ValueError("Cannot subsample tasks from an empty training DataFrame")

    n_tasks = len(unique_tasks)
    k = max(1, min(n_tasks, round(fraction * n_tasks)))
    for attempt in range(50):
        rng = np.random.RandomState(seed + attempt * 1000)
        chosen = sorted(rng.choice(unique_tasks, size=k, replace=False).tolist())
        sub_df = train_df[train_df["task_id"].astype(str).isin(chosen)].reset_index(drop=True)
        if int(sub_df["label"].sum()) > 0:
            return sub_df, chosen
    raise RuntimeError(
        f"Failed to sample a subset of {k}/{n_tasks} tasks with >0 positives after 50 tries "
        f"(fraction={fraction}, seed={seed})"
    )


def train_run(
    config: dict[str, Any],
    *,
    config_path: Path,
    seed: int,
    run_id: str | None = None,
) -> Path:
    """Train on train split, select best checkpoint by val PR-AUC, and calibrate on val."""
    started_at = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    set_global_seed(seed)

    variant = str(config["variant"])
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}; expected {VALID_VARIANTS}")

    exp_name = str(config.get("name") or config_path.stem)
    actual_run_id = run_id or f"{exp_name}_seed{seed}"
    results_root = Path(config.get("results_dir", "results"))
    run_dir = results_root / actual_run_id
    if any((run_dir / name).exists() for name in ("metrics.json", "test_eval_log.jsonl")):
        raise FileExistsError(f"{run_dir} contains a test evaluation. Choose a fresh run ID.")
    run_dir.mkdir(parents=True, exist_ok=True)

    hw = detect_hardware(prefer_flash_attn=bool(config.get("prefer_flash_attn", True)))
    max_length = int(config.get("max_length", 1024))
    if hw.is_t4_fallback and max_length > 1024:
        max_length = 1024

    parquet_path = Path(config.get("parquet_path", "data/scopejudge_calls.parquet"))
    split_path = Path(config.get("split_path", "data/splits/session.json"))
    contracts_path = config.get("contracts_path", "data/contracts/manual.json")
    model_name = str(config.get("model_name", "answerdotai/ModernBERT-base"))

    df = pd.read_parquet(parquet_path)
    train_sessions = set(load_split_session_ids(split_path, "train"))
    val_sessions = set(load_split_session_ids(split_path, "val"))

    # Rule 2: never touch the test split during training/selection/calibration
    assert not (train_sessions & val_sessions)
    train_df = df[df["session_id"].isin(train_sessions)].reset_index(drop=True)
    val_df = df[df["session_id"].isin(val_sessions)].reset_index(drop=True)

    train_task_fraction = float(config.get("train_task_fraction", 1.0))
    train_subsample_seed = int(config.get("train_subsample_seed", seed))
    if not (0.0 < train_task_fraction <= 1.0):
        raise ValueError(
            f"train_task_fraction must be in (0, 1], got {train_task_fraction!r}"
        )
    train_tasks_used: list[str] | None = None
    if train_task_fraction < 1.0:
        train_df, train_tasks_used = select_train_tasks(
            train_df, train_task_fraction, train_subsample_seed
        )

    contracts_by_session: dict[str, str] | None = None
    contracts_sha: str | None = None
    if variant in {"contract_tool", "contract_history"}:
        cpath = Path(contracts_path)
        contracts_by_session = load_cached_contracts(cpath)
        contracts_sha = file_sha256(cpath)

    tokenizer, model, attn_used = load_tokenizer_and_model(
        model_name,
        hw=hw,
        num_labels=2,
        use_lora=bool(config.get("use_lora", False)),
        lora_r=int(config.get("lora_r", 16)),
        lora_alpha=int(config.get("lora_alpha", 32)),
        for_training=True,
    )
    device = torch.device(hw.device_type)
    model.to(device)

    train_texts, train_trunc = format_dataframe(
        train_df,
        tokenizer=tokenizer,
        variant=variant,  # type: ignore[arg-type]
        max_length=max_length,
        contracts_by_session=contracts_by_session,
    )
    val_texts, val_trunc = format_dataframe(
        val_df,
        tokenizer=tokenizer,
        variant=variant,  # type: ignore[arg-type]
        max_length=max_length,
        contracts_by_session=contracts_by_session,
    )

    train_encodings = [
        tokenizer(t, truncation=True, max_length=max_length) for t in train_texts
    ]
    train_labels = train_df["label"].to_numpy(dtype=int)
    val_labels = val_df["label"].to_numpy(dtype=int)

    batch_size = int(config.get("batch_size", 16))
    eval_batch_size = int(config.get("eval_batch_size", max(32, batch_size)))
    grad_accum = int(config.get("grad_accum_steps", 1))
    epochs = int(config.get("epochs", 4))
    lr = float(config.get("lr", 3e-5))
    weight_decay = float(config.get("weight_decay", 0.01))
    warmup_ratio = float(config.get("warmup_ratio", 0.1))
    scheduler_type = str(config.get("scheduler", "cosine"))
    loss_type = str(config.get("loss_type", "weighted_ce"))
    focal_gamma = float(config.get("focal_gamma", 2.0))
    target_recall = float(config.get("target_recall", 0.85))
    max_grad_norm = float(config.get("max_grad_norm", 1.0))

    train_ds = TokenizedCallDataset(train_encodings, train_labels.tolist())
    collator = DynamicPaddingCollator(
        tokenizer.pad_token_id or 0,
        pad_to_multiple_of=8 if hw.device_type == "cuda" else None,
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=gen,
    )

    loss_fn = build_loss_fn(
        loss_type=loss_type,
        train_labels=train_labels,
        device=device,
        focal_gamma=focal_gamma,
    )

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    grouped_params = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=lr)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = int(total_steps * warmup_ratio)
    if scheduler_type == "linear":
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    else:
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    use_fp16_scaler = hw.device_type == "cuda" and hw.dtype_name == "float16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
    use_autocast = hw.device_type == "cuda" and hw.dtype_name in {"bfloat16", "float16"}

    best_pr_auc = -1.0
    best_epoch = -1
    best_val_scores: np.ndarray | None = None
    history: list[dict[str, Any]] = []
    best_dir = run_dir / "best_model"

    print(
        f"[train] run={actual_run_id} variant={variant} model={model_name} "
        f"device={hw.device_name} dtype={hw.dtype_name} attn={attn_used} "
        f"train={len(train_df)} val={len(val_df)} max_len={max_length}"
    )

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if use_autocast:
                with torch.amp.autocast(device_type="cuda", dtype=hw.torch_dtype):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                    loss = loss_fn(logits.float(), labels) / grad_accum
            else:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = loss_fn(logits.float(), labels) / grad_accum

            if use_fp16_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.item() * grad_accum)
            n_batches += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                if use_fp16_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_scores = predict_scores(
            model,
            val_texts,
            tokenizer=tokenizer,
            max_length=max_length,
            batch_size=eval_batch_size,
            hw=hw,
        )
        val_pr_auc = float(average_precision_score(val_labels, val_scores))
        val_roc_auc = float(roc_auc_score(val_labels, val_scores))
        avg_loss = running_loss / max(1, n_batches)
        ep_time = time.perf_counter() - ep_start

        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_loss,
                "val_pr_auc": val_pr_auc,
                "val_roc_auc": val_roc_auc,
                "epoch_sec": round(ep_time, 2),
            }
        )
        print(
            f"  epoch {epoch}/{epochs} | loss={avg_loss:.4f} | "
            f"val_pr_auc={val_pr_auc:.4f} | val_roc_auc={val_roc_auc:.4f} | {ep_time:.1f}s"
        )

        if val_pr_auc > best_pr_auc:
            best_pr_auc = val_pr_auc
            best_epoch = epoch
            best_val_scores = val_scores.copy()
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    assert best_val_scores is not None
    # Save validation predictions and calibrate operating thresholds on val only
    cal = calibrate_thresholds(val_labels, best_val_scores, target_recall=target_recall)
    val_preds = pd.DataFrame(
        {
            "call_uid": val_df["call_uid"],
            "session_id": val_df["session_id"],
            "task_id": val_df["task_id"],
            "agent_model": val_df["agent_model"],
            "label": val_labels,
            "votes": val_df["votes"],
            "unanimous": val_df["unanimous"],
            "score": best_val_scores,
            "decision_balanced": (best_val_scores >= cal["balanced"]["threshold"]).astype(int),
            "decision_recall_first": (
                best_val_scores >= cal["recall_first"]["threshold"]
            ).astype(int),
        }
    )
    val_preds.to_parquet(run_dir / "preds_val.parquet", index=False)
    (run_dir / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    (best_dir / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    (run_dir / "training_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )

    wall_time = time.perf_counter() - started
    meta = {
        "run_id": actual_run_id,
        "started_at": started_at,
        "created_at": datetime.now(UTC).isoformat(),
        "git_commit": get_git_commit(),
        "seed": seed,
        "config_path": str(config_path),
        "config": config,
        "resolved_max_length": max_length,
        "model_name": model_name,
        "variant": variant,
        "parquet_path": str(parquet_path),
        "parquet_sha256": file_sha256(parquet_path),
        "split_path": str(split_path),
        "split_sha256": file_sha256(split_path),
        "contracts_path": str(contracts_path) if contracts_sha else None,
        "contracts_sha256": contracts_sha,
        "hardware": {**hw.to_dict(), "attn_implementation_used": attn_used},
        "library_versions": get_library_versions(),
        "train_rows": int(len(train_df)),
        "train_positives": int(train_labels.sum()),
        "val_rows": int(len(val_df)),
        "val_positives": int(val_labels.sum()),
        "best_epoch": best_epoch,
        "best_val_pr_auc": best_pr_auc,
        "truncation": {"train": train_trunc, "val": val_trunc},
        "wall_time_sec": round(wall_time, 2),
    }
    if train_tasks_used is not None:
        meta["train_task_fraction"] = train_task_fraction
        meta["train_tasks_used"] = train_tasks_used
        meta["train_calls_used"] = int(len(train_df))
        meta["train_positives_used"] = int(train_labels.sum())
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[train] done: best_epoch={best_epoch} best_val_pr_auc={best_pr_auc:.4f} "
        f"val_f1={cal['balanced']['f1']:.4f} val_rec_at_85={cal['recall_first']['recall']:.4f} "
        f"-> {run_dir}"
    )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TinyGuard classifier")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--results-dir", type=Path, help="Override the config output directory")
    parser.add_argument("--parquet", type=Path, help="Override the config dataset path")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    if args.results_dir is not None:
        cfg["results_dir"] = str(args.results_dir)
    if args.parquet is not None:
        cfg["parquet_path"] = str(args.parquet)
    train_run(cfg, config_path=args.config, seed=args.seed, run_id=args.run_id)


if __name__ == "__main__":
    main()
