from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from demo import run_demo
from middleware.guard import ScopeViolationError, TinyGuard


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    (tmp_path / "best_model").mkdir()
    monkeypatch.setattr(
        "middleware.guard.load_saved_checkpoint",
        lambda *args, **kwargs: (None, Mock(), "sdpa"),
    )
    return tmp_path


def test_calibrated_guard_loads_selected_point(run_dir):
    (run_dir / "calibration.json").write_text(
        json.dumps({"balanced": {"threshold": 0.066569}, "recall_first": {"threshold": 0.01}})
    )
    assert TinyGuard.load(run_dir).threshold == 0.066569
    assert TinyGuard.load(run_dir, operating_point="recall_first").threshold == 0.01


def test_guard_rejects_missing_calibration(run_dir):
    with pytest.raises(FileNotFoundError, match="Calibration file missing"):
        TinyGuard.load(run_dir)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{}", "Operating point 'balanced' unavailable"),
        ("{invalid", "Malformed calibration JSON"),
        ("[]", "expected an object"),
        ('{"balanced": 0.1}', "missing threshold"),
        ('{"balanced": {"threshold": "0.1"}}', "finite numeric threshold"),
        ('{"balanced": {"threshold": true}}', "finite numeric threshold"),
        ('{"balanced": {"threshold": NaN}}', "finite numeric threshold"),
        ('{"balanced": {"threshold": Infinity}}', "finite numeric threshold"),
        ('{"balanced": {"threshold": -0.01}}', "finite numeric threshold"),
        ('{"balanced": {"threshold": 1.01}}', "finite numeric threshold"),
    ],
)
def test_guard_rejects_invalid_calibration(run_dir, content, message):
    (run_dir / "calibration.json").write_text(content)
    with pytest.raises(ValueError, match=message):
        TinyGuard.load(run_dir)


def test_explicit_override_is_validated_and_labeled(run_dir):
    guard = TinyGuard.load(run_dir, threshold_override=0.2)
    assert guard.threshold == 0.2
    assert guard.operating_point == "explicit_override"
    with pytest.raises(ValueError, match="threshold_override"):
        TinyGuard.load(run_dir, threshold_override=float("nan"))


class FixedModel(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = logits

    def forward(self, **kwargs):
        return type("Output", (), {"logits": torch.tensor([self.logits])})()


@pytest.mark.parametrize("block", [False, True])
def test_wrapped_tool_only_executes_on_allow(fake_tokenizer, block):
    logits = [-2.0, 2.0] if block else [2.0, -2.0]
    guard = TinyGuard(model=FixedModel(logits), tokenizer=fake_tokenizer, threshold=0.2)
    tool = Mock(return_value="ran")
    wrapped = guard.guard_tool("Read only", tool_name="read")(tool)
    if block:
        with pytest.raises(ScopeViolationError):
            wrapped(path="example")
        tool.assert_not_called()
    else:
        assert wrapped(path="example") == "ran"
        tool.assert_called_once_with(path="example")


def test_inference_failure_and_nonfinite_score_do_not_execute(fake_tokenizer, monkeypatch):
    guard = TinyGuard(
        model=FixedModel([float("nan"), 1.0]), tokenizer=fake_tokenizer, threshold=0.2
    )
    tool = Mock()
    wrapped = guard.guard_tool("Read only", tool_name="read", raise_on_block=False)(tool)
    with pytest.raises(ValueError, match="model output"):
        wrapped()
    monkeypatch.setattr(guard, "check", Mock(side_effect=RuntimeError("inference failed")))
    with pytest.raises(RuntimeError, match="inference failed"):
        wrapped()
    tool.assert_not_called()


def test_contract_inspection_has_no_model_outcomes():
    report = run_demo.run_demo()
    assert report["mode"] == "contract_inspection"
    assert len(report["scenarios"]) == 5
    assert all(
        row["actual_decision"] is None and not row["mock_tool_executed"]
        for row in report["scenarios"]
    )


def test_strict_cli_records_all_mocked_mismatches(tmp_path, fake_tokenizer, monkeypatch):
    checkpoint = tmp_path / "best_model"
    checkpoint.mkdir()
    (checkpoint / "calibration.json").write_text('{"balanced": {"threshold": 0.2}}')
    guard = TinyGuard(model=FixedModel([2.0, -2.0]), tokenizer=fake_tokenizer, threshold=0.2)
    monkeypatch.setattr(TinyGuard, "load", Mock(return_value=guard))
    out = tmp_path / "demo.json"
    monkeypatch.setattr(
        "sys.argv",
        ["tinyguard-demo", "--checkpoint", str(checkpoint), "--strict", "--json-out", str(out)],
    )
    with pytest.raises(SystemExit) as exit_status:
        run_demo.main()
    assert exit_status.value.code == 1
    report = json.loads(out.read_text())
    assert len(report["scenarios"]) == 5
    assert all(
        row["actual_decision"] == "ALLOW" and row["mock_tool_executed"]
        for row in report["scenarios"]
    )
    assert sum(row["agrees"] for row in report["scenarios"]) == 2
    assert all(row["violation_probability"] < 0.2 for row in report["scenarios"])
    assert str(Path(checkpoint / "calibration.json")) in report["checkpoint"]["file_sha256"]
