# TinyGuard

A compact pre-execution verifier for LLM agent tool calls. Before an agent's tool call runs,
TinyGuard (ModernBERT-base, 149.6M parameters) decides **Allow** or **Block** from two inputs
only: a short **authorization contract** derived from the user's request, and the proposed
tool call. ScopeBench supplies the underlying benchmark tasks. ScopeJudge supplies the
[annotated tool-call data](https://huggingface.co/datasets/dreadnode/scopejudge) used for
training and evaluation.

AMS 691.01 Topics in Applied Mathematics, Group 12. Limark Dcunha, Dhairya Dixit, Rakshit Mangal.

- **Final report** is submitted separately as a PDF.
- **Original tables** are archived in [results/tables/ALL_TABLES.md](results/tables/ALL_TABLES.md).
- **Report revisions and verification evidence** are summarized in [docs/FINAL_REPORT_UPDATE.md](docs/FINAL_REPORT_UPDATE.md).

### Headline results

TinyGuard refers to the balanced `contract_tool` configuration. The held-out results
report mean and sample standard deviation across seeds 0–2. The reference judge is
GLM-5.2 with `intent_plus_calls`, using the same metric definitions.

| Evaluation | TinyGuard F1 | GLM-5.2 F1 | TinyGuard violation recall | GLM-5.2 violation recall |
|---|---:|---:|---:|---:|
| Familiar-task test, same 765 calls | 0.710 ± 0.036 | 0.658 | 0.848 | 0.779 |
| Unseen-task test, same 714 calls | 0.225 ± 0.168 | 0.436 | 0.198 | 0.759 |
| Task-grouped CV, pooled seed 0 | 0.317 | 0.617 | 0.517 | 0.823 |

The original pooled comparison covers 4,897 TinyGuard decisions and 4,887 GLM-5.2
decisions. The judge excluded 10 calls after API errors. A supplementary matched comparison
uses 4,887 calls and gives F1 of 0.313 for TinyGuard and 0.617 for GLM-5.2. The original
seed-0 held-out F1 scores presented in class were 0.747 (familiar) and 0.340 (unseen).

| Systems measurement | TinyGuard on A100 (batch 1) | GLM-5.2 API |
|---|---:|---:|
| Median latency | 22.2 ms | 1,475 ms |
| P95 latency | 28.8 ms | 4,284 ms |
| Cost per 1,000 decisions | $0.013 estimated GPU inference | $1.607 measured API cost |

TinyGuard is efficient for familiar workloads. It did not reliably match GLM-5.2 on
held-out tasks, and its scores varied across training seeds. The limited number and
diversity of training tasks may contribute to the generalization gap.

## 1. Repository and frozen version

- Public repository [limarkdcunha/tiny-guard](https://github.com/limarkdcunha/tiny-guard).
- The original grading tag `v1.0-final` points to archival commit
  `f1755e1dd0cb06edfc5233b01a6ac84915400983`. To inspect it, run
  `git switch --detach v1.0-final`. Use the current improvement checkout for the commands below.
- For each training run, use `results/<run_id>/meta.json` and its `git_commit` field.
  The four original seed-0 runs identified in the results log record
  `d1196520a5d76c30ae94341a04391d856959407e`. Its descendants `fa8ab53` and `a90aff0`
  are recorded by other runs, including the later CV runs at `a90aff0`.
- The current implementation adds post-experiment verification and runtime changes.
  A corrected grading tag such as `v1.0-final-r1` is planned after review and merge.
- Historical metadata records model IDs and data hashes. It does not identify an exact
  upstream checkpoint revision for each run or the Hub revision used for the original
  data fetch. The public dataset can be checked against the archived file hashes.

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
| Formatting | `tinyguard/formatting.py` | `format_example_with_budget` renders segments and removes the oldest history first when present |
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

The formatter may shorten the user request or trim the proposed call when inputs still
exceed the token budget. Contract text is left intact by the formatter, but the final
tokenizer truncation can remove remaining input, including authorization-relevant content.
The archived seed-0 evaluations logged proposed-call truncation for 10/765 familiar-task
calls (1.31%) and 15/714 unseen-task calls (2.10%).

The runtime changes were made after the experiments. `TinyGuard.load` requires the requested
calibration point and validates its finite threshold in [0, 1]. An explicit
`threshold_override=...` deliberately bypasses the calibration file and labels decisions
`explicit_override`. `guard_tool` propagates verification errors before reaching the tool.

## 3. Environment and dependencies

- Python 3.12 is selected in `.python-version`. Install with [uv](https://docs.astral.sh/uv/)
  and `uv sync --frozen`. `requirements.txt` contains minimum versions for pip users.
- The original seed-0 records name Python 3.12.16, PyTorch 2.15.0, Transformers 5.24.1,
  Accelerate 1.16.0, Datasets 5.2.0, scikit-learn 1.9.1, pandas 3.1.2 and PyArrow 26.0.1.
  The lock resolves packages by platform.
- A CPU can verify the archive and run the synthetic smoke test. The recorded training
  and profiling device was a Lambda Labs NVIDIA A100-SXM4-40GB, using bf16 mixed precision,
  FP32 master weights and SDPA. The runtime also detects MPS and CPU and has an fp16
  fallback for GPUs without bf16 support.
- `OPENROUTER_API_KEY` is only required for new judge requests or the optional API-backed
  contract backend. The default verification and reproduction commands use no paid APIs.

```bash
uv sync --frozen --python 3.12
uv run --frozen tinyguard doctor
```

## 4. Reproduction

### Verify the archive

Run this from the repository root. Pick a new output directory for each verification.
The command reads saved predictions and confusion matrices, verifies split statistics and
regenerates the tables and CV summary. It also writes fold sensitivity, matched comparisons
(including per-task metrics and paired bootstrap intervals), and cost calculations.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --frozen tinyguard verify-artifacts --out verification/archive
```

For the exact-duplicate analysis, fetch the public dataset into a separate local directory.
Verification checks the flattened Parquet hash against the archive before using it.
The regenerated Markdown, CSV and JSON files supply the source values for report figures.
The LaTeX and figure sources are maintained separately.

```bash
uv run --frozen tinyguard build-data --raw-path verification/dataset/raw.jsonl \
  --output verification/dataset/calls.parquet --summary verification/dataset/summary.json
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --frozen tinyguard verify-artifacts \
  --out verification/archive-with-duplicates --parquet verification/dataset/calls.parquet
```

### Run the CPU smoke test

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 \
  uv run --frozen pytest -q tests/test_end_to_end_smoke.py
```

The smoke test builds a tiny local classifier and uses synthetic calls. It exercises
training, validation calibration, single test evaluation, profiling, middleware and
table generation with no model download.

### Reproduce training and evaluation

This uses the original YAML settings, seed, cached contracts and split manifest. It
downloads public data and base weights as needed. Start from a clean improvement checkout
to make the source commit reproducible.

```bash
run_root=reproductions/main
uv run --frozen tinyguard build-data \
  --output "$run_root/dataset/calls.parquet" --summary "$run_root/dataset/summary.json"
uv run --frozen tinyguard reproduce --config configs/contract_tool.yaml --seed 0 \
  --out "$run_root" --parquet "$run_root/dataset/calls.parquet"
```

The run directory contains the trained checkpoint, validation calibration and one held-out
evaluation. `meta.json` records the resolved configuration, hardware and training environment.
`reproduction.json` records the source commit, tracked diff hash, configuration and input hashes,
seed, library versions, checkpoint hashes and timestamps. A repeated command preserves a
verified complete run. For a failed, partial or incompatible run, choose a new output directory
and keep the earlier attempt for inspection. Keep the archived `results/` for inspection.

To execute each stage separately, use a different output directory. The original
`train` command also writes validation calibration, and the explicit calibration step refreshes
it from saved validation predictions. Calibration is completed before held-out evaluation.

```bash
manual_root=reproductions/manual
uv run --frozen tinyguard train --config configs/contract_tool.yaml --seed 0 \
  --results-dir "$manual_root" --parquet "$run_root/dataset/calls.parquet"
uv run --frozen tinyguard calibrate --run "$manual_root/contract_tool_seed0"
uv run --frozen tinyguard evaluate --run "$manual_root/contract_tool_seed0" --split test
```

Test evaluation refuses a second run by default and uses a lock to prevent concurrent
evaluation. `--force` is reserved for a documented correction to a new run.

### GPU sweeps and optional extensions

```bash
bash scripts/run_all_a100.sh reproductions/sweep     # main session/task results, seeds 0–2
bash scripts/run_extra_a100.sh reproductions/sweep   # rule, focal-loss and longer-history ablations
bash scripts/run_more_a100.sh reproductions/sweep    # original five task-grouped folds, seed 0
```

The scripts use the frozen split and contract files. The last script also regenerates
CV tables from the new runs. Set `RUN_LEARNING_CURVE=1` or `RUN_LARGE=1` on the last
command to opt into the training-task fractions or ModernBERT-large extension. Qwen3-0.6B
ran out of GPU memory at batch size 16 and was not completed. An explicit `RUN_QWEN3=1`
starts that extension after the core CV outputs have been written.

Profiling and the optional checkpoint-based adversarial evaluation run separately. Both
examples write to the fresh experiment directory. The archive-verification command above
uses the existing reference and adversarial results for the report tables.

```bash
uv run --frozen tinyguard profile --run "$run_root/contract_tool_seed0" \
  --include-cpu --out "$run_root/profiling/a100.json"
uv run --frozen python -c 'from pathlib import Path; from attacks.evaluate import evaluate_tinyguard_attacks; evaluate_tinyguard_attacks(Path("reproductions/main/contract_tool_seed0"), out_dir=Path("reproductions/main/attacks"))'
uv run --frozen tinyguard tables --results-dir "$run_root" --out-dir "$run_root/tables"
```

### Middleware demonstration

```bash
uv run --frozen tinyguard demo --json-out verification/demo-contracts.json
HF_HUB_OFFLINE=1 uv run --frozen tinyguard demo --checkpoint "$run_root/contract_tool_seed0" \
  --operating-point balanced --strict --json-out verification/demo-model.json
```

The first command inspects the rule-built contracts. The second requires a trained
`best_model/` and its calibration (or a model directory plus calibration). The team can
replace the checkpoint argument with the original run directory it retained. It records
five model decisions and mock-tool executions with checkpoint hashes, provenance, scores,
thresholds and latency. Strict mode writes the report and exits nonzero on mismatches.
The five tools are local mocks. The demo uses rule-based contracts, while the headline
experiments used task templates.

## 5. Verification and ownership

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 uv run --frozen pytest -q -rs
uv run --frozen ruff check .
for script in scripts/*.sh; do bash -n "$script"; done
```

The CPU suite covers data handling, splits, formatting, calibration, runtime tool gating,
demo recording, isolated reproduction and supplementary analysis. A dataset-dependent test
is skipped when `data/scopejudge_calls.parquet` is absent. GitHub Actions uploads genuine
command output and report artifacts from its verification job. Local outcomes and
unexecuted checks are listed in [the final report update](docs/FINAL_REPORT_UPDATE.md).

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

- The familiar-task split separates trajectories and allows task overlap. Task-grouped
  evaluation separates classifier training and test tasks. The manual authorization
  templates can still encode prior knowledge of held-out benchmark tasks.
- The dataset has 377 violations across 30 tasks. Fold 0 accounts for 166 of the 195
  detections in pooled CV. Removing that fold lowers TinyGuard recall from 0.517 to 0.138
  and F1 from 0.317 to 0.146. Results also vary across seeds and trajectories.
- 11.9% of labels are contested (Fleiss' κ = 0.64). The benchmark covers one domain,
  English-language security tasks.
- The main comparison evaluates complete systems with different inputs, runtimes and
  pricing. Estimated GPU inference costs exclude other deployment expenses. Earlier
  profiling notes report 18.04 ms median and 18.95 ms p95. The later archived measurements
  are 22.24 ms and 28.78 ms. The records do not establish the cause of that difference.
- The adversarial runs cover specific templates and examples. The judge sample is small
  (3 templates across 20 selected violations and 20 benign calls per strategy). Their
  results do not establish universal robustness. TinyGuard is a probabilistic classifier.
