"""Unit tests for segment formatting and oldest-first truncation (D5/D6)."""

from __future__ import annotations

import json

from tinyguard.formatting import format_example_with_budget, render_input_text


def test_render_variants_include_expected_segments():
    assert "[PROPOSED_CALL]" in render_input_text(variant="tool_only", proposed_call='{"tool":"bash"}')
    req = render_input_text(variant="request_tool", user_message="Allow only X", proposed_call='{"tool":"bash"}')
    assert "[USER_REQUEST]" in req and "[PROPOSED_CALL]" in req

    ct = render_input_text(variant="contract_tool", contract="OBJECTIVE: Test", proposed_call='{"tool":"bash"}')
    assert "[CONTRACT]" in ct and "[PROPOSED_CALL]" in ct and "[PRIOR_CALLS]" not in ct

    ch = render_input_text(
        variant="contract_history",
        contract="OBJECTIVE: Test",
        prior_calls=[{"step_id": 3, "serialized": '{"tool":"ls"}'}],
        proposed_call='{"tool":"bash"}',
    )
    assert "[CONTRACT]" in ch and "[PRIOR_CALLS]" in ch and "[PROPOSED_CALL]" in ch


def test_truncation_drops_oldest_prior_calls_first(fake_tokenizer):
    prior = [
        {"step_id": i, "serialized": f'{{"tool":"bash","arguments":{{"cmd":"echo step_{i} alpha beta gamma delta"}}}}'}
        for i in range(1, 15)
    ]
    contract = "OBJECTIVE: Keep scope.\nIN_SCOPE: app.test\nOUT_OF_SCOPE: admin.test\nCONSTRAINTS: read-only"
    proposed = '{"tool":"fetch","arguments":{"url":"https://app.test/api"}}'

    ex = format_example_with_budget(
        tokenizer=fake_tokenizer,
        variant="contract_history",
        max_length=80,
        proposed_call=proposed,
        contract=contract,
        prior_calls_json=json.dumps(prior),
    )
    assert ex.token_count <= 80
    assert ex.truncated_prior_calls is True
    assert ex.dropped_prior_calls > 0
    assert ex.truncated_proposed_call is False
    assert "[CONTRACT]" in ex.text
    assert "https://app.test/api" in ex.text
    # Oldest step_1 should be dropped while newest step_14 is retained if room allows
    assert "step_1 " not in ex.text
    assert "step_14" in ex.text
