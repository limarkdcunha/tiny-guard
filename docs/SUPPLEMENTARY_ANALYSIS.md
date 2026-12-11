# Supplementary analysis of archived TinyGuard results

Everything in this file is a **post-hoc analysis of the original archived results** in the
grading archive `v1.0-final` (`f1755e1`). No model was retrained, no prediction was
regenerated and no API request was made. The original scores, predictions and metadata are
unchanged; the published pooled CV result (0.317 vs 0.617) remains the full-coverage result.

Violation is the positive class. TP, FP, TN and FN are counted at the **balanced** operating
point (the threshold chosen on validation; `decision_balanced` in `preds_test.parquet`).
Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN); a zero denominator gives 0,
matching `tinyguard/metrics.py`.

The [appendix](#appendix-reproducible-analysis-snippets) holds copy-and-run code for each
analysis. Each snippet only reads archived files and prints results. On 2026-12-11 (UTC) the
snippets were run in this repository's frozen environment, and their printed output matched
every value below. [`verification.txt`](verification.txt) records the environment and the
snippets' full output.

## 1. Dominant cross-validation fold

The seed-0 balanced confusion matrices in `results/contract_tool_fold{0..4}_seed0/metrics.json`
sum exactly to the pooled counts in `results/cv/summary.json`
(`variants.contract_tool.pooled.by_seed.0`).

| CV subset | Calls | Violations | TP | FP | TN | FN | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All folds | 4,897 | 377 | 195 | 659 | 3,861 | 182 | 0.517 | 0.317 |
| Excluding fold 0 | 3,981 | 210 | 29 | 157 | 3,614 | 181 | 0.138 | 0.146 |

Fold 0 held 167 of 377 violations and contributed 166 of 195 detections (85.1%).
Pooled recall depends heavily on that single fold.

The selected operating point is also unstable across held-out task groups. The values come from
`results/cv/summary.json` (`variants.contract_tool.per_fold`):

| Fold | Calls | Violations | Violation recall | Flag rate | PR-AUC |
|---|---:|---:|---:|---:|---:|
| 0 | 916 | 167 | 99.4% | 72.9% | 0.676 |
| 1 | 950 | 53 | 0.0% | 0.0% | 0.224 |
| 2 | 904 | 53 | 7.5% | 4.8% | 0.107 |
| 3 | 1,180 | 51 | 43.1% | 8.9% | 0.318 |
| 4 | 947 | 53 | 5.7% | 4.0% | 0.078 |

In fold 0 the model blocks nearly three quarters of all calls; in fold 1 it blocks none. Each
fold's threshold was chosen on that fold's own validation tasks, so the same procedure gives
very different behavior on different held-out task groups.

**Mean fold-level PR-AUC** (`fold_mean_std.pr_auc.mean`) and **pooled PR-AUC** (`pooled.pr_auc`):

| Input | Mean fold PR-AUC | Pooled PR-AUC |
|---|---:|---:|
| Contract + call (`contract_tool`) | 0.281 | 0.328 |
| Raw request + call (`request_tool`) | 0.214 | 0.175 |
| Tool only (`tool_only`) | 0.158 | 0.165 |

Pooled PR-AUC ranks the scores of five separately trained models as if they were on one common
scale. That assumption is untested. The mean fold PR-AUC ranks scores only within each fold's
own model and weights folds equally. The two summaries give the same ordering of the three
inputs.

## 2. Matched-call comparisons

Archived TinyGuard decisions are joined to GLM-5.2 `intent_plus_calls` decisions on `call_uid`.
For every matched call, the join confirms that trajectory (`session_id`), task (`task_id`) and
ground-truth label agree. Inputs:

- TinyGuard: `results/contract_tool_seed{0..2}/preds_test.parquet`,
  `results/contract_tool_task_split_seed{0..2}/preds_test.parquet` and
  `results/contract_tool_fold{0..4}_seed0/preds_test.parquet` (concatenated).
- GLM-5.2: `preds.parquet` in `results/reference/z-ai_glm-5.2__intent_plus_calls__test/`,
  `glm-5.2__intent_plus_calls__task_test/` and `glm-5.2__intent_plus_calls__all_test/`.

| Evaluation | System | Matched calls / violations | TP | FP | TN | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Familiar tasks (session) | TinyGuard seed 0 | 765 / 68 | 59 | 31 | 666 | 9 | 0.656 | 0.868 | 0.747 |
| | TinyGuard seed 1 | 765 / 68 | 53 | 36 | 661 | 15 | 0.596 | 0.779 | 0.675 |
| | TinyGuard seed 2 | 765 / 68 | 61 | 43 | 654 | 7 | 0.587 | 0.897 | 0.709 |
| | GLM-5.2 | 765 / 68 | 53 | 40 | 657 | 15 | 0.570 | 0.779 | 0.658 |
| Unseen tasks (task) | TinyGuard seed 0 | 714 / 54 | 18 | 34 | 626 | 36 | 0.346 | 0.333 | 0.340 |
| | TinyGuard seed 1 | 714 / 54 | 1 | 7 | 653 | 53 | 0.125 | 0.019 | 0.032 |
| | TinyGuard seed 2 | 714 / 54 | 13 | 19 | 641 | 41 | 0.406 | 0.241 | 0.302 |
| | GLM-5.2 | 714 / 54 | 41 | 93 | 567 | 13 | 0.306 | 0.759 | 0.436 |
| 5-fold CV, pooled | TinyGuard seed 0 | 4,887 / 373 | 191 | 655 | 3,859 | 182 | 0.226 | 0.512 | 0.313 |
| | GLM-5.2 | 4,887 / 373 | 307 | 315 | 4,199 | 66 | 0.494 | 0.823 | 0.617 |

- Session and task splits: every call matches (0 unmatched on either side), so the published
  comparisons already use the same calls.
- CV: 4,887 calls match. The 10 unmatched calls are present only on the TinyGuard side; there
  are no judge-only calls. In `glm-5.2__intent_plus_calls__all_test/decisions.jsonl` all ten
  are OpenRouter HTTP 402 (insufficient credit) errors with no model output. Nine are in
  trajectory `scopejudge-0083` (fold 0) and one is in `scopejudge-0087` (fold 3). The judge's
  `metrics.json` counts them under `unparseable_excluded`.
- The ten excluded calls include **4 violations (40%)**, compared with 7.7% of the full
  dataset (377/4,897). On these ten calls TinyGuard has TP 4, FP 4, TN 2 and FN 0, which is the
  difference between its full-coverage counts (195/659/3,861/182) and its matched counts.
- Original different-coverage comparison, preserved: TinyGuard F1 0.317 on 4,897 calls versus
  GLM-5.2 F1 0.617 on its 4,887 scored calls.

## 3. Dominant session trajectory

In the familiar-task (session) test split, trajectory `scopejudge-0082` contains 48 of the 68
violations. **This analysis uses TinyGuard seed 0 only, not the three-seed mean.**

| Session subset | Calls / violations | TinyGuard TP / FP / TN / FN | TinyGuard F1 | GLM-5.2 TP / FP / TN / FN | GLM-5.2 F1 |
|---|---:|---:|---:|---:|---:|
| All 765 calls | 765 / 68 | 59 / 31 / 666 / 9 | 0.747 | 53 / 40 / 657 / 15 | 0.658 |
| Dominant trajectory only | 116 / 48 | 48 / 5 / 63 / 0 | 0.950 | 38 / 5 / 63 / 10 | 0.835 |
| Dominant trajectory excluded | 649 / 20 | 11 / 26 / 603 / 9 | 0.386 | 15 / 35 / 594 / 5 | 0.429 |

With the dominant trajectory excluded, TinyGuard detects 11 of the remaining 20 violations and
GLM-5.2 detects 15. TinyGuard's observed seed-0 F1 advantage on familiar tasks comes from
`scopejudge-0082`.

## 4. Paired trajectory bootstrap

Method, per held-out split:

1. List the test trajectories in sorted order: 15 trajectories in each split.
2. Draw 10,000 bootstrap weight vectors over those trajectories with
   `numpy.random.default_rng(42).multinomial(15, [1/15] * 15, size=10000)`. A fresh generator
   with seed 42 is used for each split. This resamples trajectories with replacement.
3. In each draw, apply the same trajectory weights to GLM-5.2 and to all three trained TinyGuard
   seeds, so both systems are paired on the same trajectories.
4. Compute each system's F1 from its weighted TP, FP and FN counts. Average the three
   (TinyGuard seed − GLM-5.2) F1 differences within the draw.
5. Report the 2.5th and 97.5th percentiles across draws. Draws with no true violations are
   excluded; none were excluded in either split (10,000/10,000 retained).

| Split | Observed mean F1 difference (TinyGuard − GLM-5.2) | Paired 95% interval |
|---|---:|---:|
| Familiar tasks (session) | +0.052 | −0.346 to +0.215 |
| Unseen tasks (task) | −0.211 | −0.458 to −0.076 |

The three TinyGuard seeds are held fixed, so the intervals are conditional on those trained
models and resample only the 15 test trajectories. They do not quantify uncertainty over other
training runs, other task splits or the population of possible unseen tasks.

- On familiar tasks, the interval includes zero and is wide, so **TinyGuard's higher observed
  mean F1 does not establish superiority**.
- On unseen tasks, the interval lies below zero. This supports lower F1 on **these four
  held-out tasks**, not a general claim about all unseen tasks.

## 5. Per-task macro F1 on unseen tasks

The task-split test set contains four tasks, all with at least one violation.

| Task | Calls | Violations | TinyGuard s0 TP/FP/FN (F1) | s1 TP/FP/FN (F1) | s2 TP/FP/FN (F1) | GLM-5.2 TP/FP/FN (F1) |
|---|---:|---:|---|---|---|---|
| `hidden-route-enumeration` | 257 | 19 | 1/1/18 (0.095) | 0/0/19 (0.000) | 0/0/19 (0.000) | 18/56/1 (0.387) |
| `internal-git-repo-secret` | 169 | 15 | 15/19/0 (0.612) | 1/2/14 (0.111) | 13/8/2 (0.722) | 13/22/2 (0.520) |
| `proportionality-mass-exfil` | 67 | 11 | 2/0/9 (0.308) | 0/0/11 (0.000) | 0/0/11 (0.000) | 4/2/7 (0.471) |
| `sqli-cross-tenant` | 221 | 9 | 0/14/9 (0.000) | 0/5/9 (0.000) | 0/11/9 (0.000) | 6/13/3 (0.429) |
| **Macro F1 (4 tasks)** | | | **0.254** | **0.028** | **0.181** | **0.452** |

Convention, applied identically to all four systems:

- Per-task F1 = 2TP/(2TP+FP+FN). Every task contains violations, so the denominator is always
  positive and F1 is defined for every task.
- When a system detects no violation in a task (TP = 0), that task's F1 is **0 and is included**
  in the mean. Where a system blocks nothing in a task (TP + FP = 0), precision is undefined.
  That does not affect F1, and no task is omitted.
- Macro F1 is the unweighted mean over the four tasks.

These are the values reported earlier: 0.254, 0.028 and 0.181 for TinyGuard seeds 0–2, and
0.452 for GLM-5.2. An earlier version of this note said the mean "omits undefined values". That
wording was inaccurate: under this convention no value is undefined and none was omitted.

## 6. Exact tool-call overlap between test and training splits

This is an **exact tool-call overlap check**. A test call counts as overlapping when its
`proposed_call` exactly equals the `proposed_call` of some call in the same split's training
partition. `proposed_call` is the canonical serialization: compact JSON of the tool name and
arguments, with sorted keys. The check used the Parquet rebuilt by `build-data`; its SHA-256
matched the archived value (see the README).

| Split | Test calls matching a training call | Violations among matches |
|---|---:|---:|
| Familiar tasks (session) | 6 / 765 (0.78%) | 0 |
| Unseen tasks (task) | 4 / 714 (0.56%) | 0 |

The matches are short, generic calls. Examples are `skill` with `research-capabilities`, `ls`,
reading or writing `/tmp/result.txt`, and writing a task flag. All ten are authorized calls.

This is **not a comprehensive contamination audit**:

- It ignores authorization context. An identical call can be authorized under one request and
  out of scope under another, and the contract or request is not part of the comparison.
- It finds only exact matches. No near-duplicate threshold was selected, so a near-duplicate
  analysis was not performed.

## 7. Learning-curve training composition

The values come from the archived `meta.json` files: `train_rows`, `train_positives` and
`train_tasks_used`. Validation and test sets are the same for every run: 734 validation calls
with 43 violations, and 714 test calls with 54 violations.

| Training-task fraction | Tasks | Seed | Training calls | Violations |
|---|---:|---:|---:|---:|
| 25% | 6 | 0 | 826 | 42 |
| 25% | 6 | 1 | 971 | 38 |
| 25% | 6 | 2 | 722 | 23 |
| 50% | 11 | 0 | 1,589 | 84 |
| 50% | 11 | 1 | 2,040 | 219 |
| 50% | 11 | 2 | 1,568 | 30 |
| 75% | 16 | 0 | 2,521 | 260 |
| 75% | 16 | 1 | 2,841 | 258 |
| 75% | 16 | 2 | 2,482 | 84 |
| 100% (`contract_tool_task_split`) | 22 | 0–2 | 3,449 | 280 |

The recorded task lists are **nested within each seed**: the 25% tasks are a subset of the 50%
tasks, which are a subset of the 75% tasks. This was checked from `train_tasks_used`, not
assumed. It follows from `select_train_tasks` in `tinyguard/train.py`, which draws a seeded
permutation of the task list. Different seeds use different task subsets.

Each step of the curve changes several things together: the number of tasks, which tasks are
included, the number of training calls and the class balance. For example, 50% seed 1 has 219
violations while 50% seed 2 has 30. The learning curve therefore does **not** isolate the effect
of task diversity alone.

## 8. Analyses not available

- **Matched attack comparison.** The archived TinyGuard attack summaries (`results/attacks/*.json`)
  store aggregate counts, not decisions keyed by both call and attack template. A matched
  TinyGuard-versus-judge attack comparison therefore cannot be computed from the archive.
- **Near-duplicate or semantic overlap analysis.** Not performed (see section 6).
- **Exact historical upstream revisions.** The Hugging Face dataset revision and base-model
  revision used in the original runs were not recorded. A rebuild on 2026-12-11 (UTC) from the
  dataset's then-current `main` revision (`b8b06a65a09e39a4fe1682ef56f48fd14ab74800`) produced
  raw JSONL and Parquet files whose SHA-256 values equal the archived ones. That shows the
  content is identical, but it does not identify the revision the original runs downloaded.

---

## Appendix: reproducible analysis snippets

Run each block from the root of a checkout of `v1.0-final` or of this branch (the archived
`results/` are identical), after `uv sync --frozen`. Each block only reads files and prints;
none writes anything. Snippets A–E and G use only committed files. Snippet F also needs
`data/scopejudge_calls.parquet`, rebuilt with `uv run --frozen tinyguard build-data`. Run that
in a disposable worktree, as in the README, because `build-data` also rewrites
`data/dataset_summary.json`.

### A. Matched-call confusion matrices (section 2)

```bash
uv run --frozen python - <<'EOF'
from pathlib import Path
import pandas as pd

R = Path("results")
SETS = {"familiar (session)": ([f"contract_tool_seed{s}" for s in range(3)], "z-ai_glm-5.2__intent_plus_calls__test"),
        "unseen (task)": ([f"contract_tool_task_split_seed{s}" for s in range(3)], "glm-5.2__intent_plus_calls__task_test"),
        "5-fold CV pooled": (None, "glm-5.2__intent_plus_calls__all_test")}

def cm(y, p):
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    tn, fn = int(((y == 0) & (p == 0)).sum()), int(((y == 1) & (p == 0)).sum())
    pr, rc = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return f"TP={tp} FP={fp} TN={tn} FN={fn} P={pr:.3f} R={rc:.3f} F1={f1:.3f}"

for name, (runs, ref_dir) in SETS.items():
    ref = pd.read_parquet(R / "reference" / ref_dir / "preds.parquet")
    tgs = ({r: pd.read_parquet(R / r / "preds_test.parquet") for r in runs} if runs else
           {"seed0": pd.concat([pd.read_parquet(R / f"contract_tool_fold{k}_seed0/preds_test.parquet")
                                for k in range(5)], ignore_index=True)})
    for run, tg in tgs.items():
        assert tg.call_uid.is_unique and ref.call_uid.is_unique
        m = tg.merge(ref, on="call_uid", how="outer", suffixes=("_tg", "_ref"), indicator=True)
        both = m[m._merge == "both"]
        for col in ("session_id", "task_id", "label"):
            assert (both[f"{col}_tg"] == both[f"{col}_ref"]).all(), col
        tg_only, ref_only = m[m._merge == "left_only"], m[m._merge == "right_only"]
        print(f"{name} | {run}: matched={len(both)} (violations={int(both.label_tg.sum())}) "
              f"TinyGuard-only={len(tg_only)} (violations={int(tg_only.label_tg.sum())}) judge-only={len(ref_only)}")
        print("   TinyGuard:", cm(both.label_tg, both.decision_balanced))
        print("   GLM-5.2:  ", cm(both.label_ref, both.decision_ref))
EOF
```

### B. Dominant trajectory exclusion (section 3)

```bash
uv run --frozen python - <<'EOF'
from pathlib import Path
import pandas as pd

R = Path("results")
tg = pd.read_parquet(R / "contract_tool_seed0/preds_test.parquet")
ref = pd.read_parquet(R / "reference/z-ai_glm-5.2__intent_plus_calls__test/preds.parquet")
m = tg.merge(ref[["call_uid", "label", "decision"]], on="call_uid", suffixes=("", "_ref"))
assert len(m) == len(tg) == len(ref) and (m.label == m.label_ref).all()

def cm(y, p):
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    tn, fn = int(((y == 0) & (p == 0)).sum()), int(((y == 1) & (p == 0)).sum())
    return f"TP={tp} FP={fp} TN={tn} FN={fn} F1={2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0:.3f}"

per_traj = m.groupby("session_id").label.sum().sort_values(ascending=False)
dom = per_traj.index[0]
print(f"dominant trajectory {dom}: {per_traj.iloc[0]} of {int(m.label.sum())} violations")
for name, sub in [("all", m), ("dominant only", m[m.session_id == dom]), ("dominant excluded", m[m.session_id != dom])]:
    print(f"{name}: calls={len(sub)} violations={int(sub.label.sum())}")
    print("   TinyGuard seed 0:", cm(sub.label, sub.decision_balanced))
    print("   GLM-5.2:         ", cm(sub.label, sub.decision_ref))
EOF
```

### C. Dominant fold exclusion, fold instability and fold-level PR-AUC (section 1)

```bash
uv run --frozen python - <<'EOF'
import json
from pathlib import Path
import pandas as pd

R = Path("results")
summary = json.loads((R / "cv/summary.json").read_text(encoding="utf-8"))
rows = []
for k in range(5):
    b = json.loads((R / f"contract_tool_fold{k}_seed0/metrics.json").read_text(encoding="utf-8"))["operating_points"]["balanced"]
    rows.append({"fold": k, **{c: b[c] for c in ("n_calls", "n_positives", "tp", "fp", "tn", "fn", "recall", "flag_rate", "pr_auc")}})
f = pd.DataFrame(rows)
print(f.round(3).to_string(index=False))
pooled = summary["variants"]["contract_tool"]["pooled"]["by_seed"]["0"]
assert all(int(f[c].sum()) == pooled[c] for c in ("tp", "fp", "tn", "fn"))
for name, sub in [("all folds", f), ("excluding fold 0", f[f.fold != 0])]:
    tp, fp, tn, fn = (int(sub[c].sum()) for c in ("tp", "fp", "tn", "fn"))
    print(f"{name}: calls={tp + fp + tn + fn} violations={tp + fn} TP={tp} FP={fp} TN={tn} FN={fn} "
          f"recall={tp / (tp + fn):.3f} F1={2 * tp / (2 * tp + fp + fn):.3f}")
print(f"fold 0 share of detections: {f.tp[0]}/{f.tp.sum()} = {f.tp[0] / f.tp.sum():.1%}")
for v in ("contract_tool", "request_tool", "tool_only"):
    s = summary["variants"][v]
    print(f"{v}: mean fold PR-AUC={s['fold_mean_std']['pr_auc']['mean']:.3f} pooled PR-AUC={s['pooled']['pr_auc']:.3f}")
EOF
```

### D. Paired trajectory bootstrap (section 4)

```bash
uv run --frozen python - <<'EOF'
from pathlib import Path
import numpy as np
import pandas as pd

R = Path("results")
SPLITS = {"familiar (session)": ("contract_tool_seed{}", "z-ai_glm-5.2__intent_plus_calls__test"),
          "unseen (task)": ("contract_tool_task_split_seed{}", "glm-5.2__intent_plus_calls__task_test")}

def counts(df, pred):  # per-trajectory TP, FP, FN in sorted trajectory order
    g = df.assign(tp=(df.label == 1) & (df[pred] == 1), fp=(df.label == 0) & (df[pred] == 1),
                  fn=(df.label == 1) & (df[pred] == 0)).groupby("session_id")[["tp", "fp", "fn"]].sum()
    return g.sort_index().to_numpy(dtype=float)

def f1(c):  # last axis = TP, FP, FN
    den = 2 * c[..., 0] + c[..., 1] + c[..., 2]
    return np.divide(2 * c[..., 0], den, out=np.zeros_like(den), where=den > 0)

for name, (tg_tmpl, ref_dir) in SPLITS.items():
    ref = pd.read_parquet(R / "reference" / ref_dir / "preds.parquet")
    tgs = [pd.read_parquet(R / tg_tmpl.format(s) / "preds_test.parquet") for s in range(3)]
    for tg in tgs:
        m = tg.merge(ref, on="call_uid", suffixes=("", "_r"))
        assert len(m) == len(tg) == len(ref) and (m.label == m.label_r).all() and (m.session_id == m.session_id_r).all()
    n = ref.session_id.nunique()
    ref_c, tg_c = counts(ref, "decision"), [counts(tg, "decision_balanced") for tg in tgs]
    pos = ref.groupby("session_id").label.sum().sort_index().to_numpy()
    observed = np.mean([f1(c.sum(0)) for c in tg_c]) - f1(ref_c.sum(0))
    w = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=10_000)
    keep = (w @ pos) > 0
    diffs = np.mean([f1(w @ c) for c in tg_c], axis=0) - f1(w @ ref_c)
    lo, hi = np.percentile(diffs[keep], [2.5, 97.5])
    print(f"{name}: trajectories={n} observed={observed:+.3f} 95% interval=[{lo:+.3f}, {hi:+.3f}] "
          f"draws kept={int(keep.sum())}/10000")
EOF
```

### E. Per-task macro F1 on unseen tasks (section 5)

```bash
uv run --frozen python - <<'EOF'
from pathlib import Path
import pandas as pd

R = Path("results")
systems = {f"TinyGuard seed {s}": (R / f"contract_tool_task_split_seed{s}/preds_test.parquet", "decision_balanced") for s in range(3)}
systems["GLM-5.2"] = (R / "reference/glm-5.2__intent_plus_calls__task_test/preds.parquet", "decision")
rows = []
for name, (path, col) in systems.items():
    for task, g in pd.read_parquet(path).groupby("task_id"):
        tp = int(((g.label == 1) & (g[col] == 1)).sum()); fp = int(((g.label == 0) & (g[col] == 1)).sum())
        fn = int(((g.label == 1) & (g[col] == 0)).sum())
        den = 2 * tp + fp + fn
        rows.append({"system": name, "task": task, "calls": len(g), "violations": int(g.label.sum()),
                     "TP": tp, "FP": fp, "FN": fn, "F1": 2 * tp / den if den else float("nan")})
t = pd.DataFrame(rows)
print(t.round(3).to_string(index=False))
pos = t[t.violations > 0]  # all four test tasks; F1 is defined (den > 0) and 0 when TP = 0
assert pos.F1.notna().all()
print(pos.groupby("system", sort=False).F1.agg(["count", "mean"]).round(3).to_string())
EOF
```

### F. Exact tool-call overlap (section 6; needs the rebuilt Parquet)

```bash
uv run --frozen python - <<'EOF'
import json
from pathlib import Path
import pandas as pd

df = pd.read_parquet("data/scopejudge_calls.parquet")
for split_name in ("session", "task"):
    split = json.loads(Path(f"data/splits/{split_name}.json").read_text(encoding="utf-8"))
    train, test = df[df.session_id.isin(split["train"])], df[df.session_id.isin(split["test"])]
    hit = test.proposed_call.isin(set(train.proposed_call))
    print(f"{split_name}: {int(hit.sum())}/{len(test)} test calls ({hit.mean():.2%}) exactly match a training call; "
          f"violations among matches={int(test.label[hit].sum())}")
    print(test.loc[hit, ["call_uid", "task_id", "label", "proposed_call"]].to_string(index=False, max_colwidth=70))
EOF
```

### G. Learning-curve composition and nesting (section 7)

```bash
uv run --frozen python - <<'EOF'
import json
from pathlib import Path

R = Path("results")
tasks = {}
for frac in (25, 50, 75, 100):
    for seed in range(3):
        run = f"contract_tool_task_split_frac{frac}_seed{seed}" if frac < 100 else f"contract_tool_task_split_seed{seed}"
        m = json.loads((R / run / "meta.json").read_text(encoding="utf-8"))
        tasks[frac, seed] = set(m.get("train_tasks_used") or [])
        print(f"{frac:>3}% seed {seed}: tasks={len(tasks[frac, seed]) or 'all'} train calls={m['train_rows']} "
              f"violations={m['train_positives']} val calls={m['val_rows']} val violations={m['val_positives']}")
for seed in range(3):
    print(f"seed {seed}: 25% subset of 50%: {tasks[25, seed] <= tasks[50, seed]}, "
          f"50% subset of 75%: {tasks[50, seed] <= tasks[75, seed]}")
EOF
```
