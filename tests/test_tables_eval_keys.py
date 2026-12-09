"""Unit tests for evaluation-set keys in make_tables and atomic writes (Fixes 1 & 2)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from scripts.make_tables import build_tables
from tinyguard.data import atomic_to_parquet, atomic_write_text


def _make_op(f1: float, precision: float = 0.8, recall: float = 0.8) -> dict[str, Any]:
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fnr": 1.0 - recall,
        "flag_rate": 0.1,
        "pr_auc": 0.85,
        "ci_95": {"f1": {"low": f1 - 0.05, "high": f1 + 0.05}},
        "subsets": {},
        "by_agent_model": {},
    }


def _write_tg_run(
    results_dir: Path,
    run_id: str,
    *,
    config_name: str = "contract_tool",
    split_file: str = "data/splits/session.json",
    split_sha256: str = "sha_session_1",
    eval_split: str = "test",
    f1: float = 0.80,
) -> Path:
    run_dir = results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_id": run_id,
        "config_path": f"configs/{config_name}.yaml",
        "variant": config_name,
        "split_path": split_file,
        "split_sha256": split_sha256,
    }
    metrics = {
        "run_id": run_id,
        "variant": config_name,
        "split": eval_split,
        "split_path": split_file,
        "split_sha256": split_sha256,
        "truncation": {"truncated_any_rate": 0.0},
        "operating_points": {
            "balanced": _make_op(f1),
            "recall_first": _make_op(f1 - 0.05, recall=0.9),
        },
    }
    (run_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return run_dir


def _write_ref_run(
    results_dir: Path,
    run_id: str,
    *,
    model: str = "glm-5.2",
    strategy: str = "intent_plus_calls",
    eval_split: str = "test",
    split_file: str = "data/splits/session.json",
    split_sha256: str = "sha_session_1",
    f1: float = 0.64,
) -> Path:
    run_dir = results_dir / "reference" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "split": eval_split,
        "split_file": split_file,
        "split_sha256": split_sha256,
        "model": model,
        "strategy": strategy,
    }
    metrics = {
        "run_id": run_id,
        "model": model,
        "strategy": strategy,
        "total_calls": 100,
        "scored_calls": 100,
        "coverage": 1.0,
        "latency_p50_ms": 250.0,
        "latency_p95_ms": 500.0,
        "cost_per_1k_usd": 3.22,
        "metrics": {
            "precision": 0.60,
            "recall": 0.70,
            "f1": f1,
            "fnr": 0.30,
            "flag_rate": 0.12,
        },
    }
    (run_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return run_dir


def test_val_reference_run_is_excluded(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    res_dir = tmp_path / "results"
    out_dir = tmp_path / "tables"
    _write_tg_run(res_dir, "contract_tool_seed0")
    _write_ref_run(
        res_dir,
        "glm_val_run",
        model="glm-val-only",
        strategy="intent_only",
        eval_split="val",
    )

    md = build_tables(results_dir=res_dir, out_dir=out_dir)
    captured = capsys.readouterr().out
    assert "glm_val_run" in captured
    assert "glm-val-only" not in md
    for csv_path in out_dir.glob("*.csv"):
        assert "glm-val-only" not in csv_path.read_text(encoding="utf-8")


def test_reference_same_filename_different_sha_excluded_from_table1(tmp_path: Path) -> None:
    res_dir = tmp_path / "results"
    out_dir = tmp_path / "tables"
    _write_tg_run(
        res_dir,
        "contract_tool_seed0",
        split_file="data/splits/session.json",
        split_sha256="sha_tg_111",
    )
    _write_ref_run(
        res_dir,
        "ref_wrong_sha",
        model="glm-wrong-sha",
        split_file="data/splits/session.json",
        split_sha256="sha_other_222",
    )

    build_tables(results_dir=res_dir, out_dir=out_dir)
    t1 = pd.read_csv(out_dir / "table1_main_comparison.csv")
    models = t1["Model / System"].tolist()
    assert "Reference: glm-wrong-sha (intent_plus_calls)" not in models
    assert any("TBD" in str(row) for row in t1.to_dict(orient="records"))


def test_same_config_different_splits_not_averaged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    res_dir = tmp_path / "results"
    out_dir = tmp_path / "tables"
    _write_tg_run(
        res_dir,
        "contract_tool_seed0",
        config_name="contract_tool",
        split_file="data/splits/session.json",
        split_sha256="sha_sess",
        f1=0.80,
    )
    _write_tg_run(
        res_dir,
        "contract_tool_seed1",
        config_name="contract_tool",
        split_file="data/splits/task.json",
        split_sha256="sha_task",
        f1=0.60,
    )

    build_tables(results_dir=res_dir, out_dir=out_dir)
    captured = capsys.readouterr().out
    assert "WARNING" in captured

    t2 = pd.read_csv(out_dir / "table2_context_ablation.csv")
    variants = t2["Variant / Config"].tolist()
    assert "contract_tool [session]" in variants
    assert "contract_tool [task]" in variants

    sess_row = t2.loc[t2["Variant / Config"] == "contract_tool [session]"].iloc[0]
    task_row = t2.loc[t2["Variant / Config"] == "contract_tool [task]"].iloc[0]
    assert int(sess_row["Seeds"]) == 1
    assert int(task_row["Seeds"]) == 1
    assert str(sess_row["Balanced F1"]) == "0.800"
    assert str(task_row["Balanced F1"]) == "0.600"


def test_atomic_writes_leave_no_partial_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    json_target = tmp_path / "metrics.json"
    json_target.write_text('{"original": true}\n', encoding="utf-8")

    def _boom_replace(src: Any, dst: Any) -> None:
        raise OSError("simulated crash during os.replace")

    monkeypatch.setattr(os, "replace", _boom_replace)

    with pytest.raises(OSError, match="simulated crash"):
        atomic_write_text(json_target, '{"broken": ')

    assert not (tmp_path / "metrics.json.tmp").exists()
    assert json_target.read_text(encoding="utf-8") == '{"original": true}\n'

    parquet_target = tmp_path / "preds.parquet"
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

    def _boom_parquet(self: pd.DataFrame, path: Any, **kwargs: Any) -> None:
        Path(path).write_bytes(b"partial-parquet")
        raise RuntimeError("simulated crash during to_parquet")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", _boom_parquet)

    with pytest.raises(RuntimeError, match="simulated crash"):
        atomic_to_parquet(df, parquet_target, index=False)

    assert not (tmp_path / "preds.parquet.tmp").exists()
    assert not parquet_target.exists()


def test_make_tables_skips_truncated_metrics_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    res_dir = tmp_path / "results"
    out_dir = tmp_path / "tables"
    _write_tg_run(res_dir, "contract_tool_seed0", f1=0.81)

    broken_dir = res_dir / "contract_tool_seed1"
    broken_dir.mkdir(parents=True, exist_ok=True)
    (broken_dir / "metrics.json").write_text('{"run_id": "broken", "operating_points": {', encoding="utf-8")

    broken_ref = res_dir / "reference" / "glm_broken"
    broken_ref.mkdir(parents=True, exist_ok=True)
    (broken_ref / "metrics.json").write_text('{"model": "glm", ', encoding="utf-8")

    build_tables(results_dir=res_dir, out_dir=out_dir)
    captured = capsys.readouterr().out
    assert "WARNING" in captured
    assert "contract_tool_seed1" in captured
    assert "glm_broken" in captured

    t1 = pd.read_csv(out_dir / "table1_main_comparison.csv")
    assert t1.iloc[0]["Seeds / Coverage"] == "1 seed(s)"
