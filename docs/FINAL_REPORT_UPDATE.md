# TinyGuard final report update

Group 12, AMS 691.01. Limark Dcunha, Dhairya Dixit and Rakshit Mangal.

The improvement branch `fix/final-submission-reproducibility` starts at
`f1755e1dd0cb06edfc5233b01a6ac84915400983`, also the original `v1.0-final` tag.
The experimental records and original grading tag are preserved. The final PDF and
its LaTeX source are maintained separately. [Pull request #1](https://github.com/limarkdcunha/tiny-guard/pull/1).

## Engineering changes

- `scripts/reproduce.py` uses `reproduce` to isolate a fresh run, register provenance,
  train, calibrate on validation and evaluate once. It verifies checkpoint hashes and
  calibration before reusing a completed run. The three A100 launchers share
  `scripts/reproduction_common.sh`. Optional backbones and learning-curve runs are
  enabled explicitly. The historical Qwen3-0.6B out-of-memory attempt remains documented.
- `tinyguard/train.py` records the training start time and supports distinct output and
  input paths. `tinyguard/evaluate.py` serializes test evaluations for a run and retains
  the existing repeated-test check.
- `middleware/guard.py` uses `tinyguard/thresholds.py` to require a finite calibrated
  probability threshold in [0, 1]. The tool wrapper calls the verifier before invoking the
  tool and propagates errors. Deliberate overrides have their own operating-point label.
  These are runtime improvements made after the original experiments.
- `demo/run_demo.py` reports expected and observed decisions, scores, thresholds, latency
  and mock execution for all five cases. Strict mode records mismatches before exiting
  nonzero. `scripts/verify_artifacts.py` rebuilds tables and writes supplementary
  analyses to a separate directory. `.github/workflows/verify.yml` runs CPU verification
  with the frozen dependencies and uploads the genuine command output.

## Additional analysis from archived predictions

**Fold sensitivity.** `scripts/fold_sensitivity.py` sums the balanced confusion matrices
from `results/contract_tool_fold{0..4}_seed0/metrics.json` and checks them against
`results/cv/summary.json`. Fold 0 contains 167/377 violations and contributes 166/195
(85.1%) of the detected violations. This is a post-hoc sensitivity calculation.

| TinyGuard CV | Calls | TP | FP | TN | FN | Precision | Recall | F1 | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All five folds | 4,897 | 195 | 659 | 3,861 | 182 | 0.228 | 0.517 | 0.317 | 0.483 |
| Excluding fold 0 | 3,981 | 29 | 157 | 3,614 | 181 | 0.156 | 0.138 | 0.146 | 0.862 |

**Matched coverage.** `scripts/analyze_predictions.py` joins TinyGuard's saved calibrated
decisions and the GLM-5.2 `intent_plus_calls` binary decisions on `call_uid`. It checks
trajectory, task and label agreement. The source files are the session and task
`contract_tool*` test prediction files, the five seed-0 CV test prediction files and the
three `results/reference/*/preds.parquet` files. Familiar-task coverage is 765 calls
(68 violations) and unseen-task coverage is 714 calls (54 violations), with zero unmatched
calls in either comparison. The pooled match contains 4,887 calls (373 violations).
The archived reference decision log identifies the 10 excluded calls, including four
violations. There are zero judge-only calls. Matched pooled F1 is 0.313 for TinyGuard
and 0.617 for GLM-5.2. Published pooled F1 remains 0.317 and 0.617 on each system's
available calls. All F1 values use `2TP / (2TP + FP + FN)` with violation as the positive class.

**Session concentration.** Trajectory `scopejudge-0082` supplies 48/68 familiar-task
violations. The table gives archived balanced seed-0 decisions and judge decisions. The
generated `matched_comparisons.json` includes all three TinyGuard seeds.

| Scope | Calls / violations | TinyGuard TP / FP / TN / FN | TinyGuard F1 | GLM-5.2 TP / FP / TN / FN | GLM-5.2 F1 |
|---|---:|---:|---:|---:|---:|
| All session test | 765 / 68 | 59 / 31 / 666 / 9 | 0.747 | 53 / 40 / 657 / 15 | 0.658 |
| Dominant trajectory only | 116 / 48 | 48 / 5 / 63 / 0 | 0.950 | 38 / 5 / 63 / 10 | 0.835 |
| Dominant trajectory excluded | 649 / 20 | 11 / 26 / 603 / 9 | 0.386 | 15 / 35 / 594 / 5 | 0.429 |

**Per-task and paired comparisons.** Per-task metrics are reported when the denominator
is nonzero. Macro averages use tasks with at least one true violation and omit undefined
values per metric. On the unseen split, macro F1 on four positive tasks is 0.254,
0.028 and 0.181 for TinyGuard seeds 0–2 and 0.452 for GLM-5.2. The paired bootstrap uses
10,000 draws of trajectories with replacement, RNG seed 42, common draws for all
models, and percentile intervals. It discards draws with zero violations, and all
10,000 draws were retained on each held-out split. Each draw averages the three fixed
seed differences (`TinyGuard F1 − GLM-5.2 F1`), so the interval reflects trajectory
sampling conditional on these models. The familiar-task difference is +0.052
(95% CI −0.346 to +0.215). The unseen-task difference is −0.211 (−0.458 to −0.076).
These are additional paired intervals. The original intervals remain in the archive.

**Duplicate calls.** The rebuilt ScopeJudge Parquet matched the archived SHA-256 exactly.
The retrieved dataset snapshot was `b8b06a65a09e39a4fe1682ef56f48fd14ab74800`.
The historical revision originally fetched and the exact base model revision are unrecorded.
Exact comparisons use the canonical serialized tool name and arguments. Six familiar-task
test calls matched a training call (five distinct strings), and four unseen-task test calls
matched a training call (three distinct strings). Authorization can differ across matched
calls. No near-duplicate threshold was selected, and the split files remain unchanged.

**Adversarial evidence.** The saved TinyGuard attack outputs contain overall and per-template
aggregates. The judge cache contains call-level outputs, but there are no saved TinyGuard
attacked decisions keyed by call ID and attack template. A matched analysis of flip rates,
recall or false positives is therefore unavailable. The reference sample uses 20 selected
violations and 20 benign calls across three templates per strategy. No new attack run or
paid evaluation was executed.

## Suggested report edits

1. **Data and provenance.** Name ScopeBench as the task benchmark and ScopeJudge as the
   labeled data. Record the grading tag and cite each experiment's `meta.json` for its
   execution revision. Explain that the familiar split allows overlapping tasks across
   different trajectories. Task-grouped evaluation separates classifier training and test
   tasks, while the contract templates can encode prior knowledge of held-out tasks.
2. **Results.** Preserve the original seed-0 and multi-seed scores. Add the coverage note
   and the fold table above. Report that pooled detection depends heavily on one
   violation-heavy fold. Also say the judge comparison evaluates complete systems and
   that the available attack results cover specific selected examples and templates.
3. **Input and systems limitations.** Explain that the formatter drops older history
   first and can still truncate oversized inputs. Seed-0 proposed calls were truncated
   for 10/765 familiar-task calls and 15/714 unseen-task calls. Truncation may remove
   authorization-relevant details. Report the later archived batch-1 p50/p95 values of
   22.24/28.78 ms and the earlier results-log values of 18.04/18.95 ms. The records
   do not identify the cause of the difference. The estimated $0.012704 GPU cost per
   thousand calls excludes deployment overhead, while the archived judge API cost is
   $1.606694 per thousand familiar-task calls.
4. **Middleware and demo.** Present the calibration and failure behavior as a
   post-experiment change. Describe TinyGuard as a probabilistic classifier. The demo's
   rule contracts differ from the benchmark's manual templates. Include trained-model
   scenario results only after running it on the team's actual checkpoint.

## Verification evidence

Local environment used CPython 3.12.16, PyTorch 2.15.0 and Transformers 5.24.1
from the frozen lock on an arm64 CPU. Public-data verification used an independently
rebuilt Parquet with a matching hash. Offline artifact verification rechecked 112 test
operating points, four validation operating points, three judge files and eight split
manifests. It regenerated the CV summary and tables, including the supplementary analyses.
The local suite passed 62 tests with the hash-matched Parquet present. Ruff lint and
shell syntax checks passed. The repository-wide Ruff format check flagged 28 files
with existing formatting differences (30 files at the base commit).
[Pytest output](verification/local-pytest.txt) · [Ruff lint output](verification/local-ruff.txt).

The original run directory has calibration and predictions but no `best_model/` weights.
No usable TinyGuard checkpoint was found in the checkout, original Git tag, local model
cache, Desktop or Downloads. The contract-only demo completed, and mocked tests recorded
all five cases and strict-mode mismatches. Attempting the archived run exited with the
missing-checkpoint error. The [README](../README.md#middleware-demonstration) gives
the command to run against the team's original weights. Full A100 training, optional
extensions and real-checkpoint inference remain unexecuted.

After merge, tag the verified merge or squash commit as `v1.0-final-r1`, publish that
version and update the PDF's frozen-version reference. The original tag remains available.
