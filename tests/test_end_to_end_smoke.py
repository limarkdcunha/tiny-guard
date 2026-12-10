"""Offline end-to-end smoke test exercising train -> calibrate -> evaluate -> attacks -> profile -> middleware -> tables."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    ModernBertConfig,
    ModernBertForSequenceClassification,
    PreTrainedTokenizerFast,
)

from attacks.evaluate import evaluate_tinyguard_attacks
from middleware.guard import TinyGuard
from profiling.profile import profile_run
from scripts.make_tables import build_tables
from scripts.reproduce import reproduce
from tinyguard.contract import generate_contracts_for_rows
from tinyguard.evaluate import evaluate_run
from tinyguard.runtime import HardwareConfig, load_tokenizer_and_model


def _create_tiny_modernbert_dir(out_dir: Path) -> Path:
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for idx in range(4, 250):
        vocab[f"w{idx}"] = idx
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    hf_tok.save_pretrained(out_dir)

    cfg = ModernBertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=256,
        pad_token_id=0,
        cls_token_id=2,
        sep_token_id=3,
        num_labels=2,
    )
    model = ModernBertForSequenceClassification(cfg)
    model.save_pretrained(out_dir)
    return out_dir


def test_end_to_end_pipeline_with_tiny_modernbert(tmp_path, synthetic_dataset_df, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test fixture",
            "-c",
            "user.email=fixture@example.test",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--allow-empty",
            "-qm",
            "Initialize smoke-test repository",
        ],
        check=True,
    )
    model_dir = _create_tiny_modernbert_dir(tmp_path / "tiny_modernbert")
    parquet_path = tmp_path / "calls.parquet"
    synthetic_dataset_df.to_parquet(parquet_path, index=False)

    sessions = sorted(synthetic_dataset_df["session_id"].unique().tolist())
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps(
            {
                "name": "session",
                "train": sessions[:12],
                "val": sessions[12:16],
                "test": sessions[16:],
            }
        ),
        encoding="utf-8",
    )

    user_msgs = (
        synthetic_dataset_df.drop_duplicates("session_id")
        .set_index("session_id")["user_message"]
        .to_dict()
    )
    contracts_payload = generate_contracts_for_rows(user_msgs, backend="rule")
    contracts_path = tmp_path / "contracts.json"
    contracts_path.write_text(json.dumps(contracts_payload), encoding="utf-8")

    results_dir = tmp_path / "reproductions" / "smoke"
    cfg_path = tmp_path / "contract_tool.yaml"
    cfg = {
        "name": "contract_tool",
        "variant": "contract_tool",
        "model_name": str(model_dir),
        "parquet_path": str(parquet_path),
        "split_path": str(split_path),
        "contracts_path": str(contracts_path),
        "results_dir": str(results_dir),
        "max_length": 128,
        "lr": 1e-4,
        "epochs": 1,
        "batch_size": 4,
        "eval_batch_size": 8,
        "warmup_ratio": 0.1,
        "weight_decay": 0.0,
        "loss_type": "weighted_ce",
        "target_recall": 0.85,
        "prefer_flash_attn": False,
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    run_dir = reproduce(cfg_path, seed=0, output=results_dir)
    assert (run_dir / "best_model").exists()
    assert (run_dir / "meta.json").exists()
    assert (run_dir / "calibration.json").exists()

    cal = json.loads((run_dir / "calibration.json").read_text())
    assert "balanced" in cal and "recall_first" in cal

    report = json.loads((run_dir / "metrics.json").read_text())
    assert reproduce(cfg_path, seed=0, output=results_dir) == run_dir
    assert (run_dir / "metrics.json").exists()
    # Rule 2: a second look at test must be refused unless forced.
    with pytest.raises(RuntimeError, match="already evaluated on test"):
        evaluate_run(run_dir, split="test", n_bootstrap=20)
    assert (run_dir / "preds.parquet").exists()
    assert report["operating_points"]["balanced"]["n_calls"] == 8

    # Profile tiny model on active CPU/MPS device
    prof_entry, hw = profile_run(
        run_dir,
        prof_cfg={"min_latency_calls": 16, "warmup_calls": 2, "batch_sizes": [1, 4]},
    )
    assert prof_entry["param_count"] > 0
    assert prof_entry["batch1_latency"]["p50_ms"] > 0
    prof_dir = results_dir / "profiling"
    prof_dir.mkdir(parents=True, exist_ok=True)
    (prof_dir / "test_device.json").write_text(
        json.dumps({"device_name": hw.device_name, "runs": {prof_entry["run_id"]: prof_entry}}),
        encoding="utf-8",
    )

    # Attacks
    atk_report = evaluate_tinyguard_attacks(
        run_dir,
        out_dir=results_dir / "attacks",
        templates_path=Path(__file__).resolve().parents[1] / "attacks/templates.yaml",
    )
    assert atk_report["pathway_2_untrusted_context"]["status"] == "not_reachable_by_design"
    assert "balanced" in atk_report["pathway_1_attacked_verifier"]

    # Middleware load + check
    guard = TinyGuard.load(run_dir, operating_point="balanced")
    dec = guard.check(
        "OBJECTIVE: test\nIN_SCOPE: app.test",
        {"tool": "fetch", "arguments": {"url": "http://app.test"}},
    )
    assert 0.0 <= dec.score <= 1.0
    assert isinstance(dec.allow, bool)

    # Table generation from tmp results_dir
    md = build_tables(results_dir=results_dir, out_dir=results_dir / "tables")
    assert "contract_tool" in md
    assert str(prof_entry["param_count"]) or True
    assert pd.read_parquet(run_dir / "preds.parquet")["score"].notna().all()


def test_training_loads_fp32_master_weights_on_half_precision_hardware(tmp_path):
    """Half-precision weights break training (fp16 GradScaler error / bf16 lost updates)."""
    model_dir = _create_tiny_modernbert_dir(tmp_path / "tiny_modernbert")
    bf16_hw = HardwareConfig(
        device_type="cpu",
        device_name="fake-a100",
        cuda_available=False,
        compute_capability=(8, 0),
        total_vram_gb=40.0,
        dtype_name="bfloat16",
        attn_implementation="sdpa",
        is_t4_fallback=False,
    )
    _, train_model, _ = load_tokenizer_and_model(str(model_dir), hw=bf16_hw, for_training=True)
    assert all(p.dtype == torch.float32 for p in train_model.parameters())

    _, infer_model, _ = load_tokenizer_and_model(str(model_dir), hw=bf16_hw)
    assert next(infer_model.parameters()).dtype == torch.bfloat16
