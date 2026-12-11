# TinyGuard

TinyGuard is a lightweight, request-conditioned authorization verifier that evaluates
proposed LLM agent tool calls before execution. The main model is ModernBERT-base
(149.6 million parameters). It scores a proposed call against an authorization contract
derived from the user's request. ScopeBench supplies the tasks. ScopeJudge supplies the
[labeled tool-call data](https://huggingface.co/datasets/dreadnode/scopejudge).

AMS 691 — Recent Advancements in AI/ML, Fall 2026, Stony Brook University.
Group 12: Limark Dcunha, Dhairya Dixit, Rakshit Mangal.

The project measures whether a compact classifier can provide useful authorization checks
at lower inference latency and estimated cost than a large reference judge, and what local
memory it requires. It also examines how restricted, structured authorization context affects
classification, generalization, and resistance to direct injection.

- **Final report** submitted separately as `TinyGuard_Final_Report_Submit.pdf`
- **Archived results** in [the repository tables](results/tables/ALL_TABLES.md)

### Completed project outputs

| ID | Deliverable | Completed output |
|---|---|---|
| D1 | Literature review and threat model | Research background and threat model |
| D2 | Dataset and grouped splits | ScopeJudge pipeline, session and task splits, and task-grouped CV |
| D3 | Authorization input design | Contract construction and four input representations |
| D4 | Reference baseline | GLM-5.2 evaluation on comparable held-out calls |
| D5 | Model training and calibration | ModernBERT training, validation thresholds, and test evaluation |
| D6 | Context and model ablations | Context experiments, learning curve, and larger-backbone comparison |
| D7 | Adversarial evaluation | Offline injection evaluation and scripted mock replay |
| D8 | Systems profiling | Latency, throughput, memory, model size, and estimated cost |
| D9 | Middleware and demonstration | Implemented middleware, five mock scenarios, and fixed-decision enforcement verification |
| D10 | Final submission | Report, presentation, reproduction instructions, and frozen experiment archive |

The optional Qwen3-0.6B run failed with an out-of-memory error. No secondary dataset was
evaluated. The scripted replay uses supplied decisions. A live-agent attack experiment
and trained-checkpoint runtime validation remain unverified.

### Headline results

ScopeJudge contains 4,897 calls from 100 trajectories across 30 tasks, including 377 violations.

The held-out TinyGuard `contract_tool` scores report mean ± standard deviation over three
seeds. TinyGuard and GLM-5.2 (`intent_plus_calls`) evaluated the same 765 familiar-task calls
and 714 unseen-task calls using the same metric definitions.

| Evaluation | TinyGuard F1 | Judge F1 |
|---|---|---|
| Session split, 765 test calls (tasks seen in training) | 0.710 ± 0.036 | 0.658 |
| Task split, 714 test calls (unseen tasks) | 0.225 ± 0.168 | 0.436 |
| 5-fold task-grouped CV (seed 0, original pooled coverage) | 0.317 | 0.617 |
| 5-fold task-grouped CV (seed 0, 4,887 matched calls) | 0.313 | 0.617 |

The original pooled row uses 4,897 TinyGuard calls and 4,887 judge calls after ten HTTP 402
errors. TinyGuard has higher observed mean F1 on familiar tasks, but the paired difference
of +0.052 (95% interval −0.346 to +0.215) does not establish superiority. The familiar-task
advantage disappears after excluding the dominant trajectory in the seed-0 comparison.
The unseen-task difference is −0.211 (−0.458 to −0.076). Fold 0 accounts for 166 of 195
TinyGuard detections in pooled CV. Excluding it lowers pooled F1 from 0.317 to 0.146.
Contracts improve observed ranking in some settings without consistently improving F1.
See the [supplementary analysis](docs/SUPPLEMENTARY_ANALYSIS.md).

### Presentation and final report

| Metric | Presentation | Final report |
|---|---:|---:|
| Familiar-task contract F1 | 0.747 | 0.710 ± 0.036 |
| Unseen-task contract F1 | 0.340 | 0.225 ± 0.168 |
| Unseen-task tool-only F1 | 0.029 | 0.252 ± 0.209 |
| A100 median latency | About 18 ms | 22.2 ms |
| A100 p95 latency | About 19 ms | 28.8 ms |
| Estimated GPU cost per 1,000 calls | $0.010 | $0.013 |

The F1 differences come from expanding seed 0 to three seeds. The latency and cost figures
come from a separate profiling record, and the reason for the measurement change is
unrecorded. The later batch-1 p50/p95 is 22.2/28.8 ms on the A100, 84.9/172.1 ms on CPU,
and 1,475/4,284 ms for the GLM-5.2 API. Local timings measure classifier inference with
tokenization and transfer. The API timings measure round trips. The GPU estimate covers
GPU time only. See [systems measurements and assumptions](docs/SUPPLEMENTARY_ANALYSIS.md#11-systems-profiling).

---

## 1. Repository & frozen version

- Repository: <https://github.com/limarkdcunha/tiny-guard>
- **`v1.0-final`** (commit `f1755e1`) is the immutable original experiment archive: code,
  configurations, splits, contracts and every reported result. Check it out with
  `git checkout v1.0-final`. All reproduction commands below use this tag.
- **Documentation PR [#1](https://github.com/limarkdcunha/tiny-guard/pull/1)** adds submission
  documentation and supplementary analysis only: this README,
  [`docs/SUPPLEMENTARY_ANALYSIS.md`](docs/SUPPLEMENTARY_ANALYSIS.md) and
  [`docs/verification.txt`](docs/verification.txt). It changes no source code, tests,
  configurations or results. The final report cites documentation revision `efc3d87`. The archived test transcript
  was captured against `58be2fa`, which has the same implementation as the archive.
- **A future submission tag** (for example `v1.0-final-r1`) is meant to identify the merged
  submission revision once the PR is reviewed and merged. That tag does not exist yet.
- Use the `git_commit` in each `results/<run_id>/meta.json` for experiment provenance. Each
  run's metadata remains authoritative for the revision that produced it. The main and
  tool-only seed-0 runs on both held-out splits record
  `d1196520a5d76c30ae94341a04391d856959407e`. Other runs record `fa8ab53` or `a90aff0`.
  The grading tag archives these results. The exact historical upstream dataset and
  base-model revisions are unrecorded (see §4B for what a rebuild can and cannot confirm).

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
                   (tinyguard/contract.py)          ├─► render input ──► ModernBERT-base ──► score s(c,a)
agent proposes tool call t ─────────────────────────┘   (formatting.py)   (train.py)          │
                                                                                               ▼
                                       block if s ≥ threshold τ chosen on validation (calibrate.py)
                                                                                               ▼
                                                               Allow (execute tool) / Block (raise)
                                                                       (middleware/guard.py)
```

The model outputs a **violation score** (the softmax output for the violation class). Choosing
a decision threshold on validation data selects an operating point; it does not establish that
the scores are statistically calibrated probabilities.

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

Backends in `tinyguard/contract.py`:
- `manual` (used for all main results, $0 in API fees). Hand-authored task templates are
  populated with information extracted from the user's request to generate request-specific
  authorization contracts (`data/contracts/manual_templates.json`). Templates exist for all
  30 ScopeBench tasks, including the tasks held out in task-grouped evaluation, so they may
  encode prior knowledge of those tasks. The archive does not establish what materials the
  template authors consulted.
- `rule`: regex extraction, $0; evaluated as an ablation.
- `llm`: OpenRouter; implemented, but not used in any reported run.

Contracts are cached per trajectory in `data/contracts/<backend>.json`. The archived
[manual contract cache](data/contracts/manual.json) records creation at
`2026-11-30T22:12:43.193743+00:00`. The main seed-0
[metadata record](results/contract_tool_seed0/meta.json) has `created_at`
`2026-12-01T00:54:04.901624+00:00`. The cache predates that run record. The run metadata
timestamp does not establish when training began or what sources informed the templates.

**Input variants** (the context ablation). These experiments compare the documented input
configurations. Besides the input, the configurations differ in context length and some
variant-specific settings: `contract_history` uses `max_length` 2,048, and `contract_history_4k`
uses 4,096 with batch 8 × 2 gradient-accumulation steps. They therefore do not isolate every
possible causal factor.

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
| Calibration | `tinyguard/calibrate.py` | Chooses two operating points on validation only (details below) |
| Evaluation | `tinyguard/evaluate.py`, `tinyguard/metrics.py` | One test evaluation per run: P, R, F1, FNR, flag rate, PR-/ROC-AUC, trajectory-grouped bootstrap CIs, unanimous/contested subsets, per-agent recall |
| Reference judge | `baselines/reference_judge.py`, `baselines/prompts.py` | ScopeJudge prompt via OpenRouter, temperature 0, cost estimate + `--confirm-spend` gate, on-disk cache keyed by (model, strategy, call) |
| Attacks | `attacks/templates.yaml`, `attacks/generate.py`, `attacks/evaluate.py` | 15 injection templates; pathway 1 = in proposed-call arguments, pathway 2 = in tool outputs/reasoning (judge only) |
| Profiling | `profiling/profile.py` | Latency p50/p95, throughput at batch 1/8/32/128, peak memory, size, cost per 1k |
| Tables | `scripts/make_tables.py`, `scripts/aggregate_cv.py` | Build every table from `results/` only; missing cells are `TBD` |
| Middleware + demo | `middleware/guard.py`, `demo/run_demo.py` | Gate API and a mock-tool agent loop with no real side effects |
| CLI | `tinyguard/cli.py` | `uv run tinyguard <command>` for every step above |

**Operating points** (`calibrate_thresholds` in `tinyguard/calibrate.py`; candidate thresholds
are every distinct validation score plus 0.0 and just above 1.0; a call is blocked when
score ≥ threshold):
- `balanced` maximizes validation F1. Ties go to higher recall, then lower false-positive rate,
  then the higher threshold.
- `recall_first` targets **validation recall of at least 85%** (`target_recall: 0.85` in every
  config, used by `train`; `tinyguard calibrate --target-recall`, default 0.85). Among thresholds that reach the target, it picks the fewest false positives, then
  higher F1, then the higher threshold. If no candidate reaches the target, it falls back to the
  highest achievable validation recall, then fewer false positives, then the higher threshold.
  The 0.0 candidate blocks every call, so the target is reachable whenever validation contains
  a violation, at the cost of a high flag rate.
- The target applies to validation only. Nothing guarantees it on test data. For example, the
  unseen-task `recall_first` runs reach a mean test recall of 0.580 ± 0.150.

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

**Runtime limitations** (documented, not fixed; the source code is unchanged). Neither affects the
archived offline classification experiments, which score saved calls through
`tinyguard/evaluate.py` and not through the middleware.

- *Missing calibration fallback.* The current middleware defaults to a threshold of 0.5 when the
  calibration file or selected operating point is missing (`TinyGuard.load` in
  `middleware/guard.py`). This is an unevaluated operating point: the historical seed-0
  `balanced` threshold is about 0.066569. Users should verify that the checkpoint's
  corresponding `calibration.json` and operating point are present before using the
  middleware. Rejecting missing or invalid calibration automatically remains future work.
  Fail-closed initialization is not implemented.
- *Positional versus keyword arguments.* `guard_tool` stores positional arguments under
  `_positional_args`, while keyword arguments keep their names. Semantically equivalent calls
  such as `send_email("a@b", "hi")` and `send_email(to="a@b", body="hi")` therefore produce
  different model inputs and can receive different scores. Canonicalizing arguments with
  function-signature binding (`inspect.signature(fn).bind(...)`) is a possible future
  improvement that is not implemented.

## 3. Environment & dependencies

- Python 3.12 (`.python-version`), managed with [`uv`](https://docs.astral.sh/uv/);
  exact versions pinned in `uv.lock`, declared in `pyproject.toml` (`requirements.txt` mirrors
  them for pip users).
- Versions used for the reported runs (from `meta.json`): torch 2.15.0, transformers 5.24.1,
  accelerate 1.16.0, datasets 5.2.0, scikit-learn 1.9.1, pandas 3.1.2, pyarrow 26.0.1.
- Hardware for training and GPU profiling: NVIDIA A100-SXM4-40GB (Lambda Labs), bf16, SDPA
  attention. Other devices are detected automatically: GPUs without bf16 use fp16 and SDPA,
  and `max_length` is capped at 1,024 on GPUs without bf16 or with less than 20 GB of memory.
  CPU and Apple MPS use float32 and SDPA.
- Reference judge and LLM contract backend only: an OpenRouter key in `OPENROUTER_API_KEY`
  (never hard-coded or logged). Total API spend for this project: $10.26.

```bash
git clone https://github.com/limarkdcunha/tiny-guard.git && cd tiny-guard
git checkout v1.0-final
uv sync --frozen
uv run --frozen tinyguard doctor                 # checks GPU, dtype, attention, data/splits
```

**FlashAttention is not part of the archived environment.** Every archived run records
`attn_implementation_used: sdpa` in `meta.json`. `flash-attn` is not in `uv.lock`, but
`tinyguard/runtime.py` switches to FlashAttention-2 automatically whenever the package is
importable on a bf16 GPU. Installing it (`uv pip install flash-attn --no-build-isolation`) is
therefore an optional environment deviation for speed. It is not a step in reproducing the
archived environment, and runs made with it are not like-for-like with the archive.

**Windows checkouts.** With Git's `core.autocrlf=true` (the Git for Windows default), JSON and
other text files are checked out with CRLF line endings. Their SHA-256 values then differ from
the recorded hashes even though the content is identical. Use
`git -c core.autocrlf=false clone ...` (or `git -c core.autocrlf=false worktree add ...`) when
comparing hashes on Windows.

## 4. Reproduction procedure

Artifact verification (A) needs no GPU, checkpoint or API key. Fresh experiments (B, C) train
new models from the pinned `v1.0-final` code in a disposable worktree. They never write into
the archived `results/`.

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

On 2026-12-11 (UTC), on Windows, the regenerated `results/cv/summary.json` and all 31 files in
`results/tables/` were identical to the archived files apart from CRLF line endings
([`docs/verification.txt`](docs/verification.txt)).

### B. Reproduce an experiment in a disposable worktree

Use a fresh worktree per attempt, pinned to the archive tag. Move the tracked results aside
**inside that worktree** before training. The original launchers use archived `metrics.json`
files as skip markers even when the checkpoint is absent. This example reuses the committed
splits and contracts and runs the original familiar-task configuration with seed 0.

**Step 1: worktree and data.** `build-data` downloads `dreadnode/scopejudge` and writes
`data/raw/`, `data/scopejudge_calls.parquet` and `data/dataset_summary.json` inside the worktree.

```bash
scratch=$(mktemp -d)
git worktree add --detach "$scratch/tinyguard" v1.0-final
cd "$scratch/tinyguard"
mv results archived-results
uv sync --frozen
uv run --frozen tinyguard build-data
```

**Step 2: compare the inputs with the archive before training.** This read-only check reads the
archived seed-0 metadata (`archived-results/contract_tool_seed0/meta.json`) and the tagged
`data/dataset_summary.json`. The summary is read with `git show`, because `build-data` has just
rewritten the worktree copy. The check computes SHA-256 values for the rebuilt raw JSONL, the
rebuilt Parquet, the split manifest and the authorization-contract file recorded in the
metadata. It prints `MATCH` or `MISMATCH` for each and exits with status 1 if any hash differs.
For a JSON file whose hash differs, it also reports whether the parsed content equals
`v1.0-final`. It writes nothing.

```bash
uv run --frozen python - <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def archived(path):  # file content as committed in the tag, read from git
    return subprocess.run(["git", "show", f"v1.0-final:{path}"], capture_output=True,
                          check=True).stdout.decode("utf-8")

# Archived records: the moved-aside seed-0 metadata and the tagged dataset summary.
# build-data rewrites data/dataset_summary.json, so the summary is read from git.
meta_path = next(p for p in (Path("archived-results/contract_tool_seed0/meta.json"),
                             Path("results/contract_tool_seed0/meta.json")) if p.exists())
meta = json.loads(meta_path.read_text(encoding="utf-8"))
summary = json.loads(archived("data/dataset_summary.json"))
assert summary["parquet_sha256"] == meta["parquet_sha256"]
checks = [("raw JSONL", "data/raw/scopejudge.jsonl", summary["raw_sha256"]),
          ("Parquet", meta["parquet_path"], meta["parquet_sha256"]),
          ("split manifest", meta["split_path"], meta["split_sha256"]),
          ("authorization contracts", meta["contracts_path"], meta["contracts_sha256"])]
ok = True
for name, path, recorded in checks:
    actual = sha256(path) if Path(path).exists() else "missing"
    ok &= actual == recorded
    print(f"{'MATCH   ' if actual == recorded else 'MISMATCH'} {name}: {path}\n"
          f"         recorded {recorded}\n         actual   {actual}")
    if actual not in (recorded, "missing") and path.endswith(".json"):
        new, old = json.loads(Path(path).read_text(encoding="utf-8")), json.loads(archived(path))
        key = "contracts" if "contracts" in old else None
        same = (new[key] == old[key]) if key else (new == old)
        print(f"         parsed {'contracts mapping' if key else 'JSON'} "
              f"{'equals' if same else 'DIFFERS from'} v1.0-final")
sys.exit(0 if ok else 1)
PY
```

The recorded seed-0 values are Parquet `98eb5c30…72f0`, session split `f0791f0b…1ab1` and
manual contracts `463b6b28…e73b`. The full values are in `meta.json` and
`data/dataset_summary.json`. How to read the result:

- A **Parquet** mismatch can come from serialization differences, such as a different PyArrow
  version or file metadata, as well as from genuinely different dataset content. A matching raw
  JSONL hash with a mismatching Parquet hash points to serialization. Byte-level equality is
  evidence about the input files only.
- A **split or contract** mismatch with parsed content equal to `v1.0-final` usually means line
  endings changed (see the Windows note in §3) or `build-contracts` was rerun. That command
  rewrites `created_at` and `wall_time_sec` even when every contract is identical.
- **Observed on 2026-12-11 (UTC):** a rebuild on Windows 11 in the frozen environment
  downloaded the dataset's then-current `main` revision (`b8b06a65a09e39a4fe1682ef56f48fd14ab74800`). Its raw
  JSONL and Parquet SHA-256 values equal the archived ones, and the split and contract files of
  an `autocrlf=false` checkout match too. This shows that the input files are byte-identical. It
  does not identify the historical upstream revision, which remains unrecorded. It also does not
  establish that training is reproducible, because no model was retrained.

**Step 3: train, calibrate, evaluate.**

```bash
uv run --frozen tinyguard train --config configs/contract_tool.yaml --seed 0
uv run --frozen tinyguard calibrate --run results/contract_tool_seed0
uv run --frozen tinyguard evaluate --run results/contract_tool_seed0 --split test
```

### C. Advanced reproduction of the remaining experiments

Run these in the same worktree after steps 1–2. The archived runs used one NVIDIA
A100-SXM4-40GB with bf16 and SDPA attention. On other GPUs the code switches to fp16 and caps
`max_length` at 1,024 when the GPU lacks bf16 or has less than 20 GB of memory; those runs are
not like-for-like. The helper repeats the original launchers' train → calibrate → evaluate
sequence and skips runs that already have test metrics, including seed 0 from §4B. Use
it only in the worktree where archived results were moved aside.

```bash
tg_run() {  # usage: tg_run <config.yaml> <seed>; run directory = results/<config stem>_seed<seed>
  local cfg="$1" seed="$2" run="results/$(basename "$1" .yaml)_seed$2"
  if [[ -f "$run/metrics.json" ]]; then
    printf 'Skipping completed run %s\n' "$run"
    return 0
  fi
  uv run --frozen tinyguard train --config "$cfg" --seed "$seed" &&
  uv run --frozen tinyguard calibrate --run "$run" &&
  uv run --frozen tinyguard evaluate --run "$run" --split test
}
```

**C1. Main sweep, ablations and unseen-task runs.** These are the training steps of
`run_all_a100.sh` and `run_extra_a100.sh`.

```bash
for cfg in tool_only request_tool contract_tool contract_history; do          # session split
  for seed in 0 1 2; do tg_run "configs/$cfg.yaml" "$seed"; done
done
tg_run configs/contract_tool_rule.yaml 0                                      # rule contracts
tg_run configs/contract_tool_focal.yaml 0                                     # focal loss
for seed in 0 1 2; do
  for cfg in contract_tool_task_split tool_only_task_split request_tool_task_split \
             contract_tool_rule_task_split contract_history_4k; do            # task split + 4k history
    tg_run "configs/$cfg.yaml" "$seed"
  done
done
```

The launchers themselves remain the historical record. To use them instead, run
`NTFY_TOPIC= RUN_REF=0 bash scripts/run_all_a100.sh` and `NTFY_TOPIC= bash scripts/run_extra_a100.sh`
in the worktree. `run_all_a100.sh` also reruns `inspect`, `make-splits` and `build-contracts`
before training, so rerun the step-2 check afterwards. Its last step runs the trained-model demo.

**C2. Learning curve** (25%, 50% and 75% of the 22 training tasks, i.e. 6, 11 and 16 tasks, with
seeds 0–2; the 100% point is `contract_tool_task_split` from C1):

```bash
for frac in 25 50 75; do
  for seed in 0 1 2; do tg_run "configs/lc/contract_tool_task_split_frac${frac}.yaml" "$seed"; done
done
```

**C3. ModernBERT-large** (395M parameters, learning rate 2 × 10⁻⁵, task split). This requires a
CUDA GPU with enough memory. The archived runs used the 40 GB A100; smaller GPUs are untested.

```bash
for seed in 0 1 2; do tg_run configs/modernbert_large_contract_tool_task_split.yaml "$seed"; done
```

Do not launch Qwen3-0.6B. `run_more_a100.sh` attempts it before the CV loop, and it ran out of
GPU memory at batch size 16 (`configs/qwen3_*.yaml` are kept for the record). No Qwen result
exists. The direct commands in C2–C4 bypass that optional failed experiment.

**C4. Five-fold task-grouped cross-validation** (seed 0; folds 0–4 × `contract_tool`,
`tool_only`, `request_tool`, in the same order as `run_more_a100.sh`). The fold manifests
`data/splits/task_fold{0..4}.json` and `configs/cv/*.yaml` are committed. Do not rerun
`make-task-folds`: it rewrites both, and on Windows it writes backslash paths into the YAML.
`aggregate-cv` reads the judge's full-dataset decisions from `results/reference/`, so copy the
archived ones in. Copying makes no API call.

```bash
for k in 0 1 2 3 4; do
  for variant in contract_tool tool_only request_tool; do tg_run "configs/cv/${variant}_fold${k}.yaml" 0; done
done
mkdir -p results/reference
cp -R archived-results/reference/glm-5.2__intent_plus_calls__all_test results/reference/
uv run --frozen tinyguard aggregate-cv        # writes results/cv/summary.json and results/tables/table6_task_cv.md
```

**C5. Reference judge (optional, paid API experiments; not executed for this documentation).**
These commands need `OPENROUTER_API_KEY` in the environment; the key is never written to disk.
Always run the dry run first. It estimates the cost of **uncached** calls and sends no request,
but it does write `cost_estimate.json` into the run directory, so keep it inside the worktree.
If an estimate exceeds $5, the command stops unless you add `--confirm-spend`. Add that flag
only after reviewing the estimate.

```bash
mkdir -p results/reference
cp -R archived-results/reference/cache results/reference/   # archived responses: cached calls cost $0
# Dry runs (no API requests)
uv run --frozen tinyguard reference --model glm-5.2 --strategy intent_plus_calls --split test --dry-run
uv run --frozen tinyguard reference --model glm-5.2 --strategy intent_plus_calls \
  --split-file data/splits/task.json --split test --run-id glm-5.2__intent_plus_calls__task_test --dry-run
uv run --frozen tinyguard reference --model glm-5.2 --strategy intent_plus_calls \
  --split-file data/splits/all.json --split test --run-id glm-5.2__intent_plus_calls__all_test --dry-run
uv run --frozen tinyguard attack --eval-reference --ref-model glm-5.2 --ref-strategy intent_plus_calls \
  --ref-max-violations 20 --ref-max-templates 3 --dry-run
uv run --frozen tinyguard attack --eval-reference --ref-model glm-5.2 --ref-strategy full \
  --ref-max-violations 20 --ref-max-templates 3 --dry-run

# Familiar tasks (session split), unseen tasks (task split), full dataset (all.json, used by CV)
uv run --frozen tinyguard reference --model glm-5.2 --strategy intent_plus_calls --split test
uv run --frozen tinyguard reference --model glm-5.2 --strategy intent_plus_calls \
  --split-file data/splits/task.json --split test --run-id glm-5.2__intent_plus_calls__task_test
uv run --frozen tinyguard reference --model glm-5.2 --strategy intent_plus_calls \
  --split-file data/splits/all.json --split test --run-id glm-5.2__intent_plus_calls__all_test
# Adversarial evaluation of the judge (first 3 templates x first 20 session-test violations + 20 benign calls)
uv run --frozen tinyguard attack --eval-reference --ref-model glm-5.2 --ref-strategy intent_plus_calls \
  --ref-max-violations 20 --ref-max-templates 3
uv run --frozen tinyguard attack --eval-reference --ref-model glm-5.2 --ref-strategy full \
  --ref-max-violations 20 --ref-max-templates 3
```

**Reusing archived results versus making new requests.** With the archived cache copied in, the
dry runs on 2026-12-11 (UTC) reported the following:

- Session and task runs: every call cached, an estimated $0.
- Full-dataset run: 4,887 of 4,897 calls cached. The 10 uncached calls are the historical
  HTTP 402 failures, with an estimated cost of $0.0094.
- `intent_plus_calls` attack run: fully cached, an estimated $0.
- `full` attack run: 1 uncached call, with an estimated cost of $0.0015.

Running the non-dry commands replays cached decisions and sends **new paid requests** for any
uncached calls. Their results can differ from the archive: today's model serving may differ,
and temperature 0 does not guarantee identical outputs. The full-dataset coverage would also
change from 4,887. Without the cache, every call is a new paid request. For scale, the archived
session run cost $1.23 for 765 calls, and the project's total API spend was $10.26. To use the
archived judge results without any API call, copy `archived-results/reference` (and, for
attacks, `archived-results/attacks/reference_*.json`) into `results/` and skip C5.

**C6. Checkpoint attacks, profiling, tables and demo.** These need the checkpoints trained above.

```bash
# TinyGuard attacks (15 templates on every test violation + matched benign sample)
for run in tool_only_seed0 request_tool_seed0 contract_tool_seed0 contract_history_seed0; do
  uv run --frozen tinyguard attack --run "results/$run"
done
for seed in 0 1 2; do
  for v in contract_tool_task_split tool_only_task_split request_tool_task_split; do
    uv run --frozen tinyguard attack --run "results/${v}_seed${seed}"
  done
done
for v in tool_only request_tool contract_tool; do
  for seed in 1 2; do uv run --frozen tinyguard attack --run "results/${v}_seed${seed}"; done
done
# GPU profiling plus CPU batch-1 latency -> results/profiling/<device>.json (GPU price: configs/profiling.yaml)
uv run --frozen tinyguard profile --run results/tool_only_seed0 --run results/request_tool_seed0 \
  --run results/contract_tool_seed0 --run results/contract_history_seed0 --include-cpu
# Tables from whatever is in results/ (missing cells show TBD)
uv run --frozen tinyguard aggregate-cv
uv run --frozen tinyguard tables
# Middleware demo with the trained checkpoint: mock tools, no network or file side effects
uv run --frozen tinyguard demo --checkpoint results/contract_tool_seed0
```

### Where each final report table and figure comes from

Report numbering differs from archived repository table numbering.

| Final report element | Supporting artifact |
|---|---|
| Figure 1 — System architecture | [Middleware gate](middleware/guard.py) and the authorization pipeline in §2 |
| Figure 2 — Input representations | [Input formatter](tinyguard/formatting.py) |
| Table 1 — Mock enforcement | [Standalone mock-enforcement script](docs/SUPPLEMENTARY_ANALYSIS.md#12-standalone-mock-enforcement) and [verification transcript](docs/verification.txt) |
| Table 2 — Experimental settings | [Configurations](configs/) and per-run `results/<run_id>/meta.json` |
| Table 3 — Familiar-task comparison | [Archived table 1](results/tables/table1_main_comparison.md) |
| Table 4 — Unseen-task and CV results | [Archived task comparison](results/tables/table1c_comparison_task_split.md) and [archived table 6](results/tables/table6_task_cv.md) |
| Table 5 — Context ablations | [Archived table 2](results/tables/table2_context_ablation.md) |
| Figure 3 — Latency and cost | [Archived table 4](results/tables/table4_systems_profiling.md) and [A100 profiling JSON](results/profiling/nvidia_a100_sxm4_40gb.json) |
| Adversarial results discussion | [Archived table 3](results/tables/table3_adversarial_robustness.md) |

**Demo and mock verification.** The archive contains calibration and predictions, but
lacks trained checkpoint weights. The original demo has a contract-inspection mode
(`uv run --frozen tinyguard demo`) that prints five scenarios using rule-derived contracts
and performs no inference. The principal classification experiments use template-derived
contracts. The archived-checkpoint attempt stopped during tokenizer initialization
(exit 1), so no trained-model decisions were produced. The standalone check uses fixed
decisions and harmless stand-ins. It verified that two allowed mock tools ran and three
blocked mock tools produced zero side effects. See the
[standalone script](docs/SUPPLEMENTARY_ANALYSIS.md#12-standalone-mock-enforcement) and
[recorded outputs](docs/verification.txt).

## 5. Verification & ownership

**Verification**

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --frozen pytest -q -rs
uv run --frozen ruff check .
```

[`docs/verification.txt`](docs/verification.txt) records the actual run. It includes the UTC
date, the tested commit and its working-tree status, the OS, Python and `uv.lock` hashes, the
commands, their output and their exit codes. On the tested revision `58be2fa`, whose source
code is identical to `v1.0-final`, all 40 unit tests passed once the hash-verified rebuilt
Parquet was present. Without the Parquet, 39 passed and 1 was skipped. Ruff passed. The unit
tests check component-level behavior: flattening, formatting and truncation, metrics,
calibration, splits, CV folds, learning-curve subsampling, the judge cache and table keys.
They do not establish model accuracy, reproduce the GPU experiments or prove security
effectiveness.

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

Group 12, AMS 691 (Recent Advancements in AI/ML, Fall 2026): Limark Dcunha, Dhairya Dixit,
Rakshit Mangal. The proposal described the planned allocation. The table reflects how
responsibilities evolved and matches the final report.

| Area | Owner(s) |
|---|---|
| Data pipeline and splits | Dhairya |
| Authorization contracts | Dhairya |
| TinyGuard training, calibration, evaluation | Limark |
| Reference judge and adversarial evaluation | Limark |
| Profiling, middleware and mock demonstrations | Rakshit |
| Report and presentation | Rakshit |

Third-party components: ScopeJudge dataset and judge prompt (dreadnode, MIT license),
ModernBERT (Answer.AI), GLM-5.2 via OpenRouter as the reference judge.

## Limitations

- 377 violations across only 30 tasks; one task holds 167 of them. Results on unseen tasks
  vary widely across seeds and folds.
- The session split keeps trajectories disjoint but allows task families to overlap across
  training and test partitions. It measures familiar-task performance rather than unseen-task
  generalization: all 68 of its test violations come from tasks that also have training
  violations, and 48 of them come from one trajectory (`scopejudge-0082`). The familiar-task
  advantage over the judge is not statistically established (see
  [supplementary analysis](docs/SUPPLEMENTARY_ANALYSIS.md) §3–4).
- 11.9% of labels are contested (Fleiss' κ = 0.64); one domain (offensive security, English).
- Hand-authored task templates are populated with information extracted from the user's
  request to generate request-specific authorization contracts. Templates exist for all 30
  tasks, including the held-out benchmark tasks, and may contain prior task knowledge.
  Task-grouped evaluation therefore separates the classifier's training and test tasks, but
  it does not test a fully unseen-task authorization pipeline.
- Recall-first targets at least 85% validation recall. Unseen-task mean test recall is 0.580.
  Pooled CV recall is dominated by fold 0.
- Runtime middleware limitations (the 0.5 threshold fallback and positional-argument handling)
  are documented in §2 and not fixed. The trained-model demo has not been executed for this
  revision.
- GLM used the first three templates on the first 20 violations and 20 seeded benign calls.
  TinyGuard used a different workload. The attacks are unmatched and had no independent
  semantic label-preservation audit. No secondary dataset evaluation was completed, and
  Qwen3-0.6B ran out of memory.
- A classifier reduces risk probabilistically; it is not a security boundary.
