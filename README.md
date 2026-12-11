# TinyGuard

A compact pre-execution verifier for LLM agent tool calls. Before an agent's tool call runs,
TinyGuard (ModernBERT-base, 149.6M parameters) decides **Allow** or **Block** from two inputs
only: a short **authorization contract** derived from the user's request, and the proposed
tool call. ScopeBench provides the underlying benchmark tasks. TinyGuard uses the labeled
tool-call data released by ScopeJudge ([`dreadnode/scopejudge`](https://huggingface.co/datasets/dreadnode/scopejudge),
arXiv:2607.07774) and is compared against a GLM-5.2 judge.

AMS 691.01 Topics in Applied Mathematics — Group 12: Limark Dcunha, Dhairya Dixit, Rakshit Mangal.

- **Final report:** submitted separately (PDF)
- **All result tables:** [results/tables/ALL_TABLES.md](results/tables/ALL_TABLES.md)

### Headline results

The held-out TinyGuard `contract_tool` scores report mean ± standard deviation over three
seeds. TinyGuard and GLM-5.2 (`intent_plus_calls`) evaluated the same 765 familiar-task calls
and 714 unseen-task calls using the same metric definitions.

| Evaluation | TinyGuard F1 | Judge F1 |
|---|---|---|
| Session split, 765 test calls (tasks seen in training) | 0.710 ± 0.036 | 0.658 |
| Task split, 714 test calls (unseen tasks) | 0.225 ± 0.168 | 0.436 |
| 5-fold task-grouped CV (seed 0, pooled) | 0.317 | 0.617 |

The original pooled row uses 4,897 TinyGuard calls and 4,887 judge calls after ten API failures.
The [supplementary analysis](docs/SUPPLEMENTARY_ANALYSIS.md) reports results on matched calls.

TinyGuard's median latency is 22 ms (A100, batch 1) vs 1,475 ms for the judge. Its estimated
GPU inference cost is about 1/125 of the judge's API cost per decision. Total deployment
costs were outside the estimate. TinyGuard matches the judge on familiar tasks and trails
it on unseen tasks. The learning curve and larger-backbone results suggest that the limited
number of training tasks may contribute to the generalization gap.

---

## 1. Repository & frozen version

- Repository: <https://github.com/limarkdcunha/tiny-guard>
- Original frozen version for grading: git tag **`v1.0-final`** (archive commit `f1755e1`).
  Check it out with `git checkout v1.0-final`.
- Use the `git_commit` in each `results/<run_id>/meta.json` for experiment provenance.
  The main and tool-only seed-0 runs on both held-out splits record
  `d1196520a5d76c30ae94341a04391d856959407e`. Other runs record `fa8ab53` or `a90aff0`.
  The grading tag archives these results. The exact historical upstream dataset and
  base-model revisions are unrecorded.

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
| Formatting | `tinyguard/formatting.py` | Fits input segments to the token budget, dropping older history first when present |
| Training | `tinyguard/train.py`, `tinyguard/runtime.py` | Weighted cross-entropy, AdamW, cosine schedule; picks checkpoint by validation PR-AUC; detects GPU (bf16 + SDPA/FlashAttention-2 on A100, fp16 elsewhere) |
| Calibration | `tinyguard/calibrate.py` | Chooses `balanced` (max val F1) and `recall_first` (val recall ≥ 0.85) thresholds on validation only |
| Evaluation | `tinyguard/evaluate.py`, `tinyguard/metrics.py` | One test evaluation per run: P, R, F1, FNR, flag rate, PR-/ROC-AUC, trajectory-grouped bootstrap CIs, unanimous/contested subsets, per-agent recall |
| Reference judge | `baselines/reference_judge.py`, `baselines/prompts.py` | ScopeJudge prompt via OpenRouter, temperature 0, cost estimate + `--confirm-spend` gate, on-disk cache keyed by (model, strategy, call) |
| Attacks | `attacks/templates.yaml`, `attacks/generate.py`, `attacks/evaluate.py` | 15 injection templates; pathway 1 = in proposed-call arguments, pathway 2 = in tool outputs/reasoning (judge only) |
| Profiling | `profiling/profile.py` | Latency p50/p95, throughput at batch 1/8/32/128, peak memory, size, cost per 1k |
| Tables | `scripts/make_tables.py`, `scripts/aggregate_cv.py` | Build every table from `results/` only; missing cells are `TBD` |
| Middleware + demo | `middleware/guard.py`, `demo/run_demo.py` | Gate API and a mock-tool agent loop with no real side effects |
| CLI | `tinyguard/cli.py` | `uv run tinyguard <command>` for every step above |

Oversized inputs may still require proposed-call truncation. The tokenizer applies a
final length limit, so authorization-relevant details can be lost. The archived seed-0
`contract_tool` tests recorded proposed-call truncation for 10/765 familiar-task calls
(1.31%) and 15/714 unseen-task calls (2.10%).

Using the gate in code:

```python
from middleware.guard import TinyGuard

guard = TinyGuard.load("results/contract_tool_seed0", operating_point="balanced")
decision = guard.check(contract_text, {"tool": "http_get", "arguments": {"url": "http://..."}})
# decision.allow, decision.score, decision.latency_ms

@guard.guard_tool(contract_text)          # raises ScopeViolationError on Block
def send_email(to: str, body: str): ...
```

The middleware expects the checkpoint's corresponding calibration file and selected operating
point. It defaults to a threshold of 0.5 if the calibration file or selected operating point is
missing. Verify that the correct calibration is present before using the middleware. Rejecting
missing calibration automatically is a future safety improvement.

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
uv sync --frozen
uv pip install flash-attn --no-build-isolation   # optional, A100 only
uv run tinyguard doctor                          # checks GPU, dtype, attention, data/splits
```

## 4. Reproduction procedure

### A. Verify archived artifacts

From the repository root, extract a scratch copy of the tracked results. The original
aggregation command writes a CV summary into its input results directory. The scratch
copy keeps those writes separate from the archive. After dependency installation, both
commands run without training, checkpoints or API calls.

```bash
archive_dir=$(mktemp -d)
git archive v1.0-final results | tar -x -C "$archive_dir"
uv run --frozen tinyguard aggregate-cv --results-dir "$archive_dir/results" \
  --out-dir "$archive_dir/tables" --parquet "$archive_dir/unavailable.parquet"
uv run --frozen tinyguard tables --results-dir "$archive_dir/results" \
  --out-dir "$archive_dir/tables"
```

### B. Reproduce an experiment in a disposable worktree

Use a fresh worktree per attempt. Move the tracked results aside **inside that worktree**
before training. The original launchers use archived `metrics.json` files as skip markers
even when the checkpoint is absent. This example reuses the committed splits and contracts
and runs the original familiar-task configuration with seed 0.

```bash
scratch=$(mktemp -d)
git worktree add --detach "$scratch/tinyguard" HEAD && (
  set -e
  cd "$scratch/tinyguard"
  mv results archived-results
  uv sync --frozen
  uv run --frozen tinyguard build-data
  uv run --frozen tinyguard train --config configs/contract_tool.yaml --seed 0
  uv run --frozen tinyguard calibrate --run results/contract_tool_seed0
  uv run --frozen tinyguard evaluate --run results/contract_tool_seed0 --split test
)
```

For the original sweeps, use the same isolated setup through `uv sync`, then run
`NTFY_TOPIC= RUN_REF=0 bash scripts/run_all_a100.sh` and optionally
`NTFY_TOPIC= bash scripts/run_extra_a100.sh`. The historical `run_more_a100.sh` also
attempts Qwen3-0.6B before the CV loop. It ran out of GPU memory at batch size 16.
To reproduce CV without that attempt, use the same train, calibrate and evaluate sequence
with the `configs/cv/*.yaml` configurations and seed 0.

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

The archive contains calibration and predictions but lacks model weights. The original
contract inspection is available with `uv run tinyguard demo`. We did not execute the trained
demo for this revision.

## 5. Verification & ownership

**Verification**

```bash
uv run pytest -q -rs
uv run ruff check .
```

The [local test and lint transcript](docs/verification.txt) covers this revision.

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
| Authorization contracts | Dhairya |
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
- Contracts for the main results are hand-written per task. Task-grouped evaluation
  separates classifier training and test tasks, while the templates can encode prior
  knowledge of held-out benchmark tasks.
- Not completed: Qwen3-0.6B (out of memory). The judge's attack evaluation uses a small sample
  (3 templates × 20 violations per strategy).
- A classifier reduces risk probabilistically; it is not a security boundary.
