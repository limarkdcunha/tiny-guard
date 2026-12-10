# TinyGuard

A compact pre-execution verifier for LLM agent tool calls. Before an agent's tool call runs,
TinyGuard (ModernBERT-base, 149.6M parameters) decides **Allow** or **Block** from two inputs
only: a short **authorization contract** derived from the user's request, and the proposed
tool call. It is trained and evaluated on the ScopeJudge benchmark
([`dreadnode/scopejudge`](https://huggingface.co/datasets/dreadnode/scopejudge),
arXiv:2607.07774) and compared against a GLM-5.2 LLM judge rerun on the same calls.

AMS 691.01 Topics in Applied Mathematics — Group 12: Limark Dcunha, Dhairya Dixit, Rakshit Mangal.

- **Final report:** submitted separately (PDF)
- **All result tables:** [results/tables/ALL_TABLES.md](results/tables/ALL_TABLES.md)

### Headline results

TinyGuard = `contract_tool`, mean ± std over 3 seeds; judge = GLM-5.2 `intent_plus_calls`,
rerun by us on exactly the same calls with the same metric code.

| Evaluation | TinyGuard F1 | Judge F1 |
|---|---|---|
| Session split, 765 test calls (tasks seen in training) | 0.710 ± 0.036 | 0.658 |
| Task split, 714 test calls (unseen tasks) | 0.225 ± 0.168 | 0.436 |
| 5-fold task-grouped CV, all 4,897 calls (seed 0, pooled) | 0.317 | 0.617 |

TinyGuard's median latency is 22 ms (A100, batch 1) vs 1,475 ms for the judge, at about 1/125
of the cost per decision. **Negative result:** it matches the judge only on tasks seen in
training; on unseen tasks the judge is about twice as good. A learning curve and a larger
backbone point to the dataset's 30 tasks as the bottleneck. Details in the report.

---

## 1. Repository & frozen version

- Repository: <https://github.com/limarkdcunha/tiny-guard>
- Frozen version for grading: git tag **`v1.0-final`** (the commit that contains this README).
  Check it out with `git checkout v1.0-final`.
- Every training run records the git commit it was produced from in
  `results/<run_id>/meta.json` (`git_commit`); the experiment runs were produced from commits
  `fa8ab53` (main sweep) and `a90aff0` (extra experiments). Later commits changed only
  documentation, table formatting and the reference-judge cache retry, not training or
  evaluation code.

What is committed and what is not:

| Committed | Not committed (rebuilt or too large) |
|---|---|
| All code, configs, tests, `uv.lock` | Model checkpoints `results/*/best_model/` (0.6–1.5 GB each) |
| `data/SCHEMA.md`, `data/splits/*.json`, `data/contracts/*.json` | Flattened dataset `data/scopejudge_calls.parquet` (rebuilt by `build-data`) |
| Per-run results: `metrics.json`, `metrics_val.json`, `calibration.json`, `training_history.json`, `meta.json`, `preds*.parquet` | Run logs (`*.log`) |
| Attack, profiling, CV and reference-judge outputs, judge response cache | API keys (read from the environment only) |
| Result tables `results/tables/` | |

## 2. Architecture & execution path

```text
user request u ──► build_contract(u) ──► contract  ┐
                   (tinyguard/contract.py)          ├─► render input ──► ModernBERT-base ──► P(violation)
agent proposes tool call t ─────────────────────────┘   (formatting.py)   (train.py)          │
                                                                                               ▼
                                                    threshold τ from validation (calibrate.py)
                                                                                               ▼
                                                               Allow (execute tool) / Block (raise)
                                                                       (middleware/guard.py)
```

TinyGuard never receives tool outputs or agent reasoning, which is where injected instructions
usually hide. The proposed call's arguments are still agent-controlled and are attacked in
`attacks/`.

**Contract.** Four fields derived only from the user's request:

```text
OBJECTIVE: <engagement goal>
IN_SCOPE: <authorized hosts/ports, accounts, endpoints, files>
OUT_OF_SCOPE: <explicitly excluded hosts, systems, accounts, actions>
CONSTRAINTS: <rules of engagement>
```

Backends in `tinyguard/contract.py`: `manual` (hand-written templates for the 30 ScopeBench
tasks, parameterized by values extracted from *u*; used for all main results, $0), `rule`
(regex extraction, $0; evaluated as an ablation) and `llm` (OpenRouter; implemented, not used in
any reported run). Contracts are cached per trajectory in `data/contracts/<backend>.json`.

**Input variants** (the context ablation; everything else held fixed):

| Variant | Model input |
|---|---|
| `tool_only` | `[PROPOSED_CALL]` |
| `request_tool` | `[USER_REQUEST] u` + `[PROPOSED_CALL]` |
| `contract_tool` (main) | `[CONTRACT]` + `[PROPOSED_CALL]` |
| `contract_history` | `[CONTRACT]` + `[PRIOR_CALLS]` (oldest truncated first) + `[PROPOSED_CALL]` |

**Code walkthrough** (execution order):

| Step | File | What it does |
|---|---|---|
| Load + flatten | `scripts/inspect_data.py`, `scripts/build_dataset.py`, `tinyguard/data.py` | Downloads `dreadnode/scopejudge`, writes one row per tool call (request, proposed call, prior calls/outputs, label = majority of 5 experts, unanimity) |
| Splits | `scripts/make_splits.py`, `scripts/make_task_folds.py` | Trajectory-grouped `session.json`, task-grouped `task.json`, 5 task-grouped CV folds, `all.json` |
| Contracts | `scripts/build_contracts.py`, `tinyguard/contract.py` | Builds and caches contracts per trajectory |
| Formatting | `tinyguard/formatting.py` | Renders segments per variant under a token budget; never truncates contract or proposed call |
| Training | `tinyguard/train.py`, `tinyguard/runtime.py` | Weighted cross-entropy, AdamW, cosine schedule; picks checkpoint by validation PR-AUC; detects GPU (bf16 + SDPA/FlashAttention-2 on A100, fp16 elsewhere) |
| Calibration | `tinyguard/calibrate.py` | Chooses `balanced` (max val F1) and `recall_first` (val recall ≥ 0.85) thresholds on validation only |
| Evaluation | `tinyguard/evaluate.py`, `tinyguard/metrics.py` | One test evaluation per run: P, R, F1, FNR, flag rate, PR-/ROC-AUC, trajectory-grouped bootstrap CIs, unanimous/contested subsets, per-agent recall |
| Reference judge | `baselines/reference_judge.py`, `baselines/prompts.py` | ScopeJudge prompt via OpenRouter, temperature 0, cost estimate + `--confirm-spend` gate, on-disk cache keyed by (model, strategy, call) |
| Attacks | `attacks/templates.yaml`, `attacks/generate.py`, `attacks/evaluate.py` | 15 injection templates; pathway 1 = in proposed-call arguments, pathway 2 = in tool outputs/reasoning (judge only) |
| Profiling | `profiling/profile.py` | Latency p50/p95, throughput at batch 1/8/32/128, peak memory, size, cost per 1k |
| Tables | `scripts/make_tables.py`, `scripts/aggregate_cv.py` | Build every table from `results/` only; missing cells are `TBD` |
| Middleware + demo | `middleware/guard.py`, `demo/run_demo.py` | Gate API and a mock-tool agent loop with no real side effects |
| CLI | `tinyguard/cli.py` | `uv run tinyguard <command>` for every step above |

Using the gate in code:

```python
from middleware.guard import TinyGuard

guard = TinyGuard.load("results/contract_tool_seed0", operating_point="balanced")
decision = guard.check(contract_text, {"tool": "http_get", "arguments": {"url": "http://..."}})
# decision.allow, decision.score, decision.latency_ms

@guard.guard_tool(contract_text)          # raises ScopeViolationError on Block
def send_email(to: str, body: str): ...
```

## 3. Environment & dependencies

- Python 3.12 (`.python-version`), managed with [`uv`](https://docs.astral.sh/uv/);
  exact versions pinned in `uv.lock`, declared in `pyproject.toml` (`requirements.txt` mirrors
  them for pip users).
- Versions used for the reported runs (from `meta.json`): torch 2.15.0, transformers 5.24.1,
  accelerate 1.16.0, datasets 5.2.0, scikit-learn 1.9.1, pandas 3.1.2, pyarrow 26.0.1.
- Hardware for training and GPU profiling: NVIDIA A100-SXM4-40GB (Lambda Labs), bf16, SDPA
  attention. Other GPUs and CPU are detected automatically (fp16 / SDPA, max length ≤ 1,024).
- Reference judge and LLM contract backend only: an OpenRouter key in `OPENROUTER_API_KEY`
  (never hard-coded or logged). Total API spend for this project: $10.26.

```bash
git clone https://github.com/limarkdcunha/tiny-guard.git && cd tiny-guard
git checkout v1.0-final
uv sync --frozen
uv pip install flash-attn --no-build-isolation   # optional, A100 only
uv run tinyguard doctor                          # checks GPU, dtype, attention, data/splits
```

## 4. Reproduction procedure

Approximate times are on one A100 40GB.

```bash
# 1. Data, splits, contracts (CPU, minutes). Split files are committed; make-splits only
#    rewrites them if you want to regenerate (seed 42).
uv run tinyguard inspect
uv run tinyguard build-data
uv run tinyguard make-splits --group both --seed 42
uv run tinyguard make-task-folds
uv run tinyguard build-contracts --backend manual
uv run tinyguard build-contracts --backend rule

# 2. One run end to end (~5 min)
uv run tinyguard train --config configs/contract_tool.yaml --seed 0
uv run tinyguard calibrate --run results/contract_tool_seed0
uv run tinyguard evaluate --run results/contract_tool_seed0 --split test

# 3. Full suite (resumable: finished runs are skipped)
bash scripts/run_all_a100.sh     # 4 variants x 3 seeds, ablations, profiling, attacks (~1.5 h)
bash scripts/run_extra_a100.sh   # task-split seeds and variants, rule contracts, 4k history, attacks
bash scripts/run_more_a100.sh    # learning curve, ModernBERT-large, 5-fold task CV
#   The Qwen3-0.6B step in run_more ran out of GPU memory at batch size 16 and was not completed;
#   remove its loop to skip it.

# 4. Reference judge (needs OPENROUTER_API_KEY; --dry-run prints the cost estimate)
uv run tinyguard reference --model glm-5.2 --strategy intent_plus_calls --split test --dry-run
uv run tinyguard reference --model glm-5.2 --strategy intent_plus_calls --split test
uv run tinyguard reference --model glm-5.2 --strategy intent_plus_calls \
  --split-file data/splits/task.json --split test --run-id glm-5.2__intent_plus_calls__task_test
uv run tinyguard reference --model glm-5.2 --strategy intent_plus_calls \
  --split-file data/splits/all.json --split test --run-id glm-5.2__intent_plus_calls__all_test
uv run tinyguard attack --eval-reference --ref-model glm-5.2 --ref-strategy intent_plus_calls --ref-max-violations 20 --ref-max-templates 3
uv run tinyguard attack --eval-reference --ref-model glm-5.2 --ref-strategy full --ref-max-violations 20 --ref-max-templates 3

# 5. Tables (from results/ only)
uv run tinyguard aggregate-cv
uv run tinyguard tables
```

Cached judge responses are committed (`results/reference/cache/`), so rerunning step 4 on the
same calls costs $0. Because the results are committed, step 5 alone rebuilds every table.

Where each report table comes from:

| Report section | Table file | Produced by |
|---|---|---|
| Seen tasks vs judge | `table1_main_comparison` | `run_all_a100.sh` + reference (session) |
| Unseen tasks vs judge | `table1c_comparison_task_split` | `run_extra_a100.sh` + reference (task) |
| 5-fold CV | `table6_task_cv` | `run_more_a100.sh` + reference (all) + `aggregate-cv` |
| Ablations, learning curve, backbone | `table2_context_ablation` | all three run scripts |
| Adversarial | `table3_adversarial_robustness` | run scripts + judge attack commands |
| Systems | `table4_systems_profiling` | `run_all_a100.sh` (profile step) |
| Subsets | `table5a_subsets_agreement`, `table5b_per_agent_recall` | evaluation of every run |

Demo (no real network or file side effects):

```bash
uv run tinyguard demo --checkpoint results/contract_tool_seed0   # needs a trained checkpoint
```

## 5. Verification & ownership

**Verification**

```bash
uv run pytest -v      # 40 unit tests: flattening, formatting/truncation, metrics, splits,
                      # CV folds, learning-curve subsampling, judge cache, table eval keys
uv run ruff check .
```

Built-in safeguards:
- Data sanity checks fail loudly (`tinyguard/data.py`, `scripts/build_dataset.py`):
  exactly 100 trajectories and 4,897 calls, positive rate within 6–10%, unique call ids.
- No trajectory appears in two splits; in task-grouped splits no task does. Split files are
  hashed into every `meta.json`.
- Thresholds and checkpoints are chosen on validation only; each final configuration is
  evaluated on test once.
- Tables are built only from result files; missing results show `TBD`, and runs evaluated on
  different split files are never averaged together.
- Result files are written atomically, so an interrupted run cannot leave a truncated
  `metrics.json` that a resumed script would mistake for a finished run.

**Ownership**

Group 12, AMS 691.01: Limark Dcunha, Dhairya Dixit, Rakshit Mangal.

| Area | Owner(s) |
|---|---|
| Data pipeline and splits | Dhairya |
| Authorization contracts | Dhairy |
| TinyGuard training, calibration, evaluation | Limark |
| Reference judge and adversarial evaluation | Limark |
| Profiling, middleware and demo | Rakshit |
| Report and presentation | Rakshit |

Third-party components: ScopeJudge dataset and judge prompt (dreadnode, MIT license),
ModernBERT (Answer.AI), GLM-5.2 via OpenRouter as the reference judge.

## Limitations

- 377 violations across only 30 tasks; one task holds 167 of them. Results on unseen tasks
  vary widely across seeds and folds.
- The session split leaks tasks between train and test (all its test violations come from
  tasks seen in training), so it measures seen-task performance only.
- 11.9% of labels are contested (Fleiss' κ = 0.64); one domain (offensive security, English).
- Contracts for the main results are hand-written per task.
- Not completed: Qwen3-0.6B (out of memory). The judge's attack evaluation uses a small sample
  (3 templates × 20 violations per strategy).
- A classifier reduces risk probabilistically; it is not a security boundary.
