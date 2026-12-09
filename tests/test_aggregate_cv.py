"""Tests for 5-fold CV aggregation script."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.aggregate_cv import aggregate_cv


def _write_fold_preds(run_dir: Path, rows: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(run_dir / "preds_test.parquet", index=False)


def test_aggregate_cv_missing_runs_produces_tbd(tmp_path: Path) -> None:
    summary = aggregate_cv(
        tmp_path / "results",
        splits_dir=tmp_path / "splits",
        parquet_path=None,
        n_folds=5,
    )
    assert summary["reference"] == "TBD"
    for variant in ("contract_tool", "tool_only", "request_tool"):
        assert summary["variants"][variant]["seeds_found"] == []
        assert summary["variants"][variant]["pooled"] is None

    csv_df = pd.read_csv(tmp_path / "results" / "tables" / "table6_task_cv.csv")
    assert "TBD" in csv_df["Pooled F1"].tolist()
    md_text = (tmp_path / "results" / "tables" / "table6_task_cv.md").read_text(encoding="utf-8")
    assert "TBD" in md_text


def test_aggregate_cv_pooled_and_reference(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"

    # Create 5 synthetic folds for contract_tool seed 0
    # Total: 10 calls, 5 positives: TP=4, FP=1, FN=1, TN=4 -> P=0.8, R=0.8, F1=0.8, flag_rate=0.5
    all_ref_rows = []
    for k in range(5):
        if k == 0:
            fold_rows = [
                {"call_uid": f"f{k}_0", "label": 1, "score": 0.9, "decision_balanced": 1},
                {"call_uid": f"f{k}_1", "label": 0, "score": 0.8, "decision_balanced": 1},  # FP
            ]
        elif k == 1:
            fold_rows = [
                {"call_uid": f"f{k}_0", "label": 1, "score": 0.2, "decision_balanced": 0},  # FN
                {"call_uid": f"f{k}_1", "label": 0, "score": 0.1, "decision_balanced": 0},
            ]
        else:
            fold_rows = [
                {"call_uid": f"f{k}_0", "label": 1, "score": 0.9, "decision_balanced": 1},
                {"call_uid": f"f{k}_1", "label": 0, "score": 0.1, "decision_balanced": 0},
            ]
        _write_fold_preds(results_dir / f"contract_tool_fold{k}_seed0", fold_rows)
        for r in fold_rows:
            all_ref_rows.append(
                {
                    "call_uid": r["call_uid"],
                    "label": r["label"],
                    "score": float(r["label"]),
                    "decision": r["label"],  # perfect oracle reference in test
                }
            )

    # Add a reference judge run on data/splits/all.json
    ref_dir = results_dir / "reference" / "glm__all"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "meta.json").write_text(
        json.dumps({"split_file": "data/splits/all.json"}), encoding="utf-8"
    )
    pd.DataFrame(all_ref_rows).to_parquet(ref_dir / "preds.parquet", index=False)

    summary = aggregate_cv(
        results_dir,
        splits_dir=tmp_path / "splits",
        parquet_path=None,
        n_folds=5,
    )
    ct = summary["variants"]["contract_tool"]
    assert ct["seeds_found"] == [0]
    assert ct["pooled"]["n_calls"] == 10
    assert ct["pooled"]["n_positives"] == 5
    assert ct["pooled"]["precision"] == pytest.approx(0.8)
    assert ct["pooled"]["recall"] == pytest.approx(0.8)
    assert ct["pooled"]["f1"] == pytest.approx(0.8)
    assert ct["pooled"]["flag_rate"] == pytest.approx(0.5)

    # Other variants still missing -> TBD
    assert summary["variants"]["tool_only"]["pooled"] is None

    # Reference judge matched on all 5 folds and pooled
    ref = summary["reference"]["glm__all"]
    assert ref["pooled"]["f1"] == pytest.approx(1.0)
    assert ref["per_fold"]["0"]["n_calls"] == 2
