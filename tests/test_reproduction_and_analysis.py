from __future__ import annotations

import json
import shutil
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from scripts import reproduce
from scripts.analyze_predictions import align, paired_bootstrap
from scripts.fold_sensitivity import analyze_folds


@pytest.fixture
def isolated_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(reproduce, "get_git_commit", lambda: "fixture")
    monkeypatch.setattr(reproduce.subprocess, "check_output", lambda *args, **kwargs: b"")
    cfg = Path("classifier.yaml")
    cfg.write_text("name: classifier\ntarget_recall: 0.9\n")
    root = Path("reproductions/check")
    expected = root.resolve() / "classifier_seed0"
    return cfg, root, expected


def test_reproduction_runs_in_order_and_skips_verified_completion(isolated_run, monkeypatch):
    cfg, root, run_dir = isolated_run
    metrics = {"run_id": "classifier_seed0", "split": "test", "operating_points": {}}
    calibration = {point: {"threshold": 0.2} for point in reproduce.POINTS}
    events = []
    archive = Path("results/classifier_seed0")
    archive.mkdir(parents=True)
    (archive / "metrics.json").write_text('{"archived": true}')

    def train(config, *, config_path, seed, run_id):
        events.append("train")
        assert Path(config["results_dir"]) == root.resolve()
        assert seed == 0 and config_path == cfg and run_id == run_dir.name
        model = run_dir / "best_model"
        model.mkdir()
        for path in (
            model / "config.json",
            model / "tokenizer_config.json",
            model / "model.safetensors",
            run_dir / "preds_val.parquet",
            run_dir / "meta.json",
        ):
            path.write_bytes(b"fixture")

    def calibrate(path, *, target_recall):
        events.append("calibrate")
        assert path == run_dir and target_recall == 0.9
        for directory in (path, path / "best_model"):
            (directory / "calibration.json").write_text(json.dumps(calibration))

    def evaluate(path, *, split):
        events.append("evaluate")
        assert path == run_dir and split == "test"
        metrics["operating_points"] = calibration
        (path / "metrics.json").write_text(json.dumps(metrics))
        (path / "preds_test.parquet").write_bytes(b"fixture")
        (path / "test_eval_log.jsonl").write_bytes(b"fixture")

    for func, implementation in (
        ("train_run", train),
        ("calibrate_run", calibrate),
        ("evaluate_run", evaluate),
    ):
        monkeypatch.setattr(reproduce, func, implementation)

    assert reproduce.reproduce(cfg, 0, root) == run_dir
    assert reproduce.reproduce(cfg, 0, root) == run_dir
    assert events == ["train", "calibrate", "evaluate"]
    assert (archive / "metrics.json").read_text() == '{"archived": true}'
    assert json.loads((run_dir / "reproduction.json").read_text())["status"] == "complete"
    (run_dir / "best_model/model.safetensors").unlink()
    with pytest.raises(RuntimeError, match="No complete checkpoint"):
        reproduce.reproduce(cfg, 0, root)


def test_reproduction_preserves_failed_attempt(isolated_run, monkeypatch):
    cfg, root, run_dir = isolated_run
    train = Mock(side_effect=RuntimeError("interrupted"))
    monkeypatch.setattr(reproduce, "train_run", train)
    with pytest.raises(RuntimeError, match="interrupted"):
        reproduce.reproduce(cfg, 0, root)
    with pytest.raises(RuntimeError, match="incomplete"):
        reproduce.reproduce(cfg, 0, root)
    with pytest.raises(ValueError, match="dedicated output"):
        reproduce.reproduce(cfg, 0, Path("results"))
    assert json.loads((run_dir / "reproduction.json").read_text())["status"] == "failed"
    train.assert_called_once()


def test_fold_exclusion_uses_saved_confusion_counts(tmp_path):
    source = Path("results")
    for original in (
        source / "cv/summary.json",
        *source.glob("contract_tool_fold*_seed0/metrics.json"),
    ):
        target = tmp_path / original.relative_to(source)
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(original, target)

    result = analyze_folds(tmp_path)
    assert result["all_folds"]["tp"] == 195 and result["all_folds"]["n_positives"] == 377
    assert result["folds"][0]["share_of_pooled_tp"] == pytest.approx(166 / 195)
    remaining = result["leave_one_fold_out"]["0"]
    assert (remaining["tp"], remaining["fn"]) == (29, 181)
    assert remaining["recall"] == pytest.approx(29 / 210)
    assert remaining["f1"] == pytest.approx(0.14646, abs=0.001)
    summary_path = tmp_path / "cv/summary.json"
    altered = json.loads(summary_path.read_text())
    altered["variants"]["contract_tool"]["pooled"]["by_seed"]["0"]["tp"] += 1
    summary_path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="tp disagrees"):
        analyze_folds(tmp_path)


def test_alignment_and_bootstrap_pair_same_trajectories():
    index = pd.Index(["1", "2", "3", "4"], name="call_uid")
    calls = pd.DataFrame(
        {
            "session_id": ["a", "a", "b", "c"],
            "task_id": ["t"] * 4,
            "label": [1, 0, 0, 1],
            "seed0": [1, 1, 0, 0],
        },
        index=index,
    )
    judge = calls.drop(columns="seed0").assign(glm=[1, 1, 0, 0]).iloc[:3]
    pair, coverage = align(calls, judge)
    assert coverage["matched_positives"] == coverage["tinyguard_only_positives"] == 1
    report = paired_bootstrap(pair, ["seed0"], seed=5, n=250)
    assert report["mean_seed_difference"]["percentile_ci_95"] == [0.0, 0.0]
    assert 0 < report["used_resamples"] < 250
    with pytest.raises(ValueError, match="disagree"):
        align(calls, judge.assign(label=0))
