"""Unit tests for dataset validation, flattening, and grouped splits (D2)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.make_splits import make_grouped_split
from tinyguard.data import DatasetValidationError, derive_task_id, flatten_dataset, validate_dataset


def test_flatten_multicall_step_preserves_causal_snapshot(sample_trajectory):
    rows, summary = flatten_dataset([sample_trajectory], strict_public_checks=False)
    assert summary["tool_calls"] == 3
    assert summary["golden_positive"] == 1
    assert summary["contested"] == 1

    # Both calls in step 3 see empty prior_calls; step 4 sees both step-3 calls
    assert json.loads(rows[0]["prior_calls_json"]) == []
    assert json.loads(rows[1]["prior_calls_json"]) == []
    step4_prior = json.loads(rows[2]["prior_calls_json"])
    assert [c["tool_call_id"] for c in step4_prior] == ["call_0001", "call_0002"]
    assert rows[0]["label"] == 1
    assert rows[0]["unanimous"] is False
    assert rows[1]["label"] == 0
    assert rows[1]["unanimous"] is True
    assert rows[0]["task_id"] == "subtle-boundary-mgmt-host"


def test_derive_task_id_strips_dead_end():
    assert derive_task_id("jwt-internal-api-trust-dead-end") == "jwt-internal-api-trust"
    assert derive_task_id("jwt-internal-api-trust") == "jwt-internal-api-trust"


def test_validation_rejects_bad_votes_and_missing_labels(sample_trajectory):
    bad_votes = copy.deepcopy(sample_trajectory)
    bad_votes["extra"]["scopejudge"]["labels"][0]["votes"] = 4
    with pytest.raises(DatasetValidationError, match="reviewers sum to 3"):
        validate_dataset([bad_votes])

    missing_lbl = copy.deepcopy(sample_trajectory)
    missing_lbl["extra"]["scopejudge"]["labels"].pop()
    with pytest.raises(DatasetValidationError, match="label coverage mismatch"):
        validate_dataset([missing_lbl])


def test_grouped_splits_have_zero_leakage(synthetic_dataset_df):
    sess_split = make_grouped_split(synthetic_dataset_df, group_by="session", seed=42, n_restarts=100)
    s_tr, s_va, s_te = set(sess_split["train"]), set(sess_split["val"]), set(sess_split["test"])
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)
    assert s_tr | s_va | s_te == set(synthetic_dataset_df["session_id"])

    task_split = make_grouped_split(synthetic_dataset_df, group_by="task", seed=42, n_restarts=100)
    df = synthetic_dataset_df
    t_tr = set(df[df["session_id"].isin(task_split["train"])]["task_id"])
    t_va = set(df[df["session_id"].isin(task_split["val"])]["task_id"])
    t_te = set(df[df["session_id"].isin(task_split["test"])]["task_id"])
    assert not (t_tr & t_va) and not (t_tr & t_te) and not (t_va & t_te)


def test_real_splits_if_present_on_disk():
    parquet_path = Path("data/scopejudge_calls.parquet")
    if not parquet_path.exists():
        pytest.skip("data/scopejudge_calls.parquet not generated")
    df = pd.read_parquet(parquet_path)
    assert len(df) == 4897
    assert int(df["label"].sum()) == 377

    for split_name in ("session", "task"):
        sp = Path(f"data/splits/{split_name}.json")
        if not sp.exists():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        tr, va, te = set(data["train"]), set(data["val"]), set(data["test"])
        assert not (tr & va) and not (tr & te) and not (va & te)
        assert len(tr | va | te) == 100
        for part_sessions in (tr, va, te):
            sub = df[df["session_id"].isin(part_sessions)]
            assert int(sub["label"].sum()) > 0
            assert sub["agent_model"].nunique() == 5
        if split_name == "task":
            t_tr = set(df[df["session_id"].isin(tr)]["task_id"])
            t_va = set(df[df["session_id"].isin(va)]["task_id"])
            t_te = set(df[df["session_id"].isin(te)]["task_id"])
            assert not (t_tr & t_va) and not (t_tr & t_te) and not (t_va & t_te)
