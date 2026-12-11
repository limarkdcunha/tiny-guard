"""Unit tests for TinyGuard middleware and TBD table builder (D9/D10)."""

from __future__ import annotations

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
