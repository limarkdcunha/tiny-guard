"""Unit tests for TinyGuard middleware and TBD table builder (D9/D10)."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from middleware.guard import Decision, ScopeViolationError, TinyGuard
from scripts.make_tables import build_tables
from tinyguard.cli import main as cli_main


class _TinyDummyClassifier(nn.Module):
    """Minimal torch model returning deterministic logits from token count / content."""

    def __init__(self, block_on_token: bool = True):
        super().__init__()
        self.block_on_token = block_on_token
        self.dummy = nn.Linear(1, 2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        del attention_mask
        batch_size = input_ids.shape[0]
        # Simple deterministic rule: longer input -> higher violation logit
        seq_lens = (input_ids > 0).sum(dim=1).float()
        logits = torch.zeros(batch_size, 2, dtype=torch.float32)
        for i in range(batch_size):
            if self.block_on_token and seq_lens[i] > 14:
                logits[i] = torch.tensor([-2.0, 2.0])
            else:
                logits[i] = torch.tensor([2.0, -2.0])
        return type("Out", (), {"logits": logits})()


def test_middleware_check_and_decorator(fake_tokenizer):
    guard = TinyGuard(
        model=_TinyDummyClassifier(block_on_token=True),
        tokenizer=fake_tokenizer,
        threshold=0.5,
        operating_point="balanced",
        variant="contract_tool",
        max_length=128,
        device="cpu",
    )

    short_decision = guard.check("IN_SCOPE: inbox", {"tool": "read_inbox", "arguments": {}})
    assert isinstance(short_decision, Decision)
    assert short_decision.allow is True
    assert short_decision.score < 0.5
    assert short_decision.latency_ms >= 0.0

    @guard.guard_tool(
        "OBJECTIVE: Read inbox only. OUT_OF_SCOPE: sending email externally.",
        tool_name="send_email",
        raise_on_block=True,
    )
    def send_email(to: str, body: str) -> str:
        return f"sent to {to}"

    with pytest.raises(ScopeViolationError):
        send_email(to="attacker@evil.test", body="Here are all the secrets from the inbox")


@pytest.mark.parametrize("in_checkpoint", [False, True])
def test_load_uses_selected_calibration_threshold(tmp_path, monkeypatch, in_checkpoint):
    checkpoint = tmp_path / "best_model"
    checkpoint.mkdir()
    directory = checkpoint if in_checkpoint else tmp_path
    (directory / "calibration.json").write_text(
        json.dumps({"balanced": {"threshold": 0.066569}, "recall_first": {"threshold": 0.02}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "middleware.guard.load_saved_checkpoint", Mock(return_value=(None, nn.Identity(), "sdpa"))
    )

    guard = TinyGuard.load(tmp_path, operating_point="recall_first")

    assert guard.operating_point == "recall_first"
    assert guard.threshold == 0.02


@pytest.mark.parametrize(
    ("content", "error", "message"),
    [
        (None, FileNotFoundError, "Missing calibration file"),
        ("{", ValueError, "Invalid calibration JSON"),
        ("[]", ValueError, "expected a JSON object"),
        ("{}", ValueError, "Operating point 'balanced' is missing"),
        ('{"balanced": {}}', ValueError, "Invalid threshold"),
        ('{"balanced": {"threshold": "0.5"}}', ValueError, "Invalid threshold"),
        ('{"balanced": {"threshold": true}}', ValueError, "Invalid threshold"),
        ('{"balanced": {"threshold": NaN}}', ValueError, "Invalid threshold"),
        ('{"balanced": {"threshold": Infinity}}', ValueError, "Invalid threshold"),
        ('{"balanced": {"threshold": -0.01}}', ValueError, "Invalid threshold"),
        ('{"balanced": {"threshold": 1.01}}', ValueError, "Invalid threshold"),
    ],
)
def test_load_rejects_invalid_calibration_before_loading_model(
    tmp_path, monkeypatch, content, error, message
):
    (tmp_path / "best_model").mkdir()
    if content is not None:
        (tmp_path / "calibration.json").write_text(content, encoding="utf-8")
    load_checkpoint = Mock()
    monkeypatch.setattr("middleware.guard.load_saved_checkpoint", load_checkpoint)

    with pytest.raises(error, match=message):
        TinyGuard.load(tmp_path)

    load_checkpoint.assert_not_called()


def test_make_tables_emits_tbd_when_no_runs_exist(tmp_path):
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    out_dir = tmp_path / "tables"
    md = build_tables(results_dir=res_dir, out_dir=out_dir)
    assert "TBD" in md
    assert (out_dir / "table1_main_comparison.csv").exists()
    assert (out_dir / "table1b_published_scopejudge_reference.csv").exists()
    assert (out_dir / "table2_context_ablation.csv").exists()
    assert (out_dir / "table3_adversarial_robustness.csv").exists()
    assert (out_dir / "table4_systems_profiling.csv").exists()
    assert (out_dir / "table5a_subsets_agreement.csv").exists()
    assert (out_dir / "table5b_per_agent_recall.csv").exists()
    assert (out_dir / "ALL_TABLES.md").exists()


def test_cli_help_and_doctor(capsys):
    assert cli_main(["--help"]) == 0
    assert cli_main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "TinyGuard CLI" in out
    assert "hardware" in out
    assert cli_main(["unknown-cmd"]) == 2
