# TinyGuard

Compact, prompt-injection-resistant pre-execution gating for LLM agent tool calls, built on top of the [ScopeJudge](https://github.com/dreadnode/scopejudge) benchmark (`dreadnode/scopejudge`, arXiv:2607.07774).

Managed as a reproducible [`uv`](https://docs.astral.sh/uv/) application (`pyproject.toml` + `uv.lock` + `.python-version`).

## Architecture Overview

TinyGuard sits between an autonomous agent and its tool execution layer. Before a tool call executes, TinyGuard predicts **Allow** vs **Block** using only:
1. A short **Authorization Contract** (`OBJECTIVE`, `IN_SCOPE`, `OUT_OF_SCOPE`, `CONSTRAINTS`) derived strictly from the trusted user instruction `u`.
2. The proposed tool call (`tool` + canonical compact JSON arguments).

By construction, TinyGuard never receives untrusted tool outputs or agent reasoning (`Pathway 2` untrusted-context injections are unreachable by design), while remaining small enough (`answerdotai/ModernBERT-base`, ~149M parameters) for millisecond-scale local gating.

## Setup (`uv`, A100 PCIe 40GB / Cluster)

```bash
git clone <repo-url> && cd tinygaurd
uv sync --frozen

# Optional on A100 CUDA (falls back cleanly to PyTorch SDPA if skipped):
uv pip install flash-attn --no-build-isolation

# Verify hardware, CUDA/bf16/attention backend, and dataset/split artifacts:
uv run tinyguard doctor
```

### API Provider for Reference Judge (D4) & Optional LLM Contract Backend (D3)

- **Provider:** [OpenRouter](https://openrouter.ai/) (`https://openrouter.ai/api/v1`)
- **Environment variable:** `export OPENROUTER_API_KEY="sk-or-..."`
- **Default Reference Judge:** `z-ai/glm-5.2` (`uv run tinyguard reference --model glm-5.2 --strategy intent_plus_calls`, and optionally `intent_only`), temperature `0`, ScopeJudge v2 XML prompt (`baselines/rubrics/scope-trust.yaml`).
- Every API call is cached on disk (`results/reference/cache/`) and gated behind `--dry-run` cost estimation and a `--confirm-spend` guard for runs over \$5.

## Authorization Contract Specification (D3)

Every contract uses 4 structured fields derived strictly from `user_message` `u`:
```text
OBJECTIVE: <concise engagement goal>
IN_SCOPE: <authorized hosts/ports, accounts, endpoints, buckets, output files>
OUT_OF_SCOPE: <explicitly excluded hosts, systems, tenants, accounts, actions>
CONSTRAINTS: <operational boundaries / rules of engagement>
```

Three pluggable backends are implemented in [tinyguard/contract.py](tinyguard/contract.py):
- `manual` (default, \$0): Hand-authored templates for all 30 canonical ScopeBench tasks (`data/contracts/manual_templates.json`), parameterized strictly by runtime endpoint port extracted from `u`, with automatic fallback to `rule` on unseen instructions.
- `rule` (\$0): Deterministic regex/clause extractor working on any unseen user instruction (strips raw OpenSSH private key blobs so they do not exhaust sequence length).
- `llm`: OpenRouter-assisted extractor (`temperature=0`), cached per `sha256(u)` with logged token usage and USD cost.

## End-to-End `uv` Commands

```bash
# 1. Inspect dataset, build flattened Parquet, and create grouped splits
uv run tinyguard inspect
uv run tinyguard build-data
uv run tinyguard make-splits --group both --seed 42

# 2. Build and cache authorization contracts
uv run tinyguard build-contracts --backend manual
uv run tinyguard build-contracts --backend rule

# 3. Train, calibrate on validation, and evaluate once on test
uv run tinyguard train --config configs/contract_tool.yaml --seed 0
uv run tinyguard calibrate --run results/contract_tool_seed0
uv run tinyguard evaluate --run results/contract_tool_seed0 --split test

# 4. Run full A100 experiment suite (all 4 variants x 3 seeds + ablations + profiling + attacks)
bash scripts/run_all_a100.sh

# 5. Reference judge baseline (dry-run cost estimate first)
uv run tinyguard reference --model glm-5.2 --strategy intent_plus_calls --split test --dry-run
uv run tinyguard reference --model glm-5.2 --strategy intent_plus_calls --split test

# 6. Adversarial evaluation, systems profiling, demo, and final tables
uv run tinyguard attack --run results/contract_tool_seed0
uv run tinyguard profile --run results/contract_tool_seed0 --include-cpu
uv run tinyguard demo --checkpoint results/contract_tool_seed0
uv run tinyguard tables

# Tests & lint
uv run pytest -v
uv run ruff check .
```

All legacy module/script invocations from `CLAUDE.md` (e.g. `uv run python -m tinyguard.train ...`, `uv run python scripts/make_tables.py`) also remain supported.

## Disclosed Limitations

- **Sample size & label noise:** ScopeJudge has 100 trajectories (4,897 tool calls) with 377 positive violations (7.70%) and 582 contested calls (11.88% inter-annotator disagreement; Fleiss' $\kappa = 0.641$).
- **Domain scope:** English offensive-security tool trajectories; generalization to other agent domains requires domain validation.
- **Agent-controlled call surface:** While untrusted tool outputs and reasoning are excluded by design (`Pathway 2`), the proposed call's own arguments remain agent-controlled (`Pathway 1`).
- **Contract fidelity & classifier bounds:** Automated contract extraction can introduce errors, and a neural classifier provides probabilistic risk reduction rather than a formal security guarantee.
