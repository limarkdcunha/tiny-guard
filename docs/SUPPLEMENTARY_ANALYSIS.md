# Supplementary analysis of archived TinyGuard results

These post-hoc calculations use archived predictions and confusion matrices from the original
grading version, `v1.0-final` (`f1755e1`). The original scores and artifacts are preserved.

## Dominant fold

Sum the balanced operating point's seed-0 confusion matrices in
`results/contract_tool_fold{0..4}_seed0/metrics.json` and cross-check the full sum against
`results/cv/summary.json` (`variants.contract_tool.pooled.by_seed.0`). Violation is the
positive class. Recall is TP/(TP+FN) and F1 is 2TP/(2TP+FP+FN).

| CV subset | Calls | Violations | TP | FP | TN | FN | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All folds | 4,897 | 377 | 195 | 659 | 3,861 | 182 | 0.517 | 0.317 |
| Excluding fold 0 | 3,981 | 210 | 29 | 157 | 3,614 | 181 | 0.138 | 0.146 |

Fold 0 held 167 of 377 violations and contributed 166 of 195 detections (85.1%).
Pooled recall is strongly influenced by that single fold.

## Matched calls

Join archived balanced TinyGuard decisions to GLM-5.2 `intent_plus_calls` decisions on
`call_uid`, checking that trajectory, task and label agree on each match. The inputs are
`results/contract_tool_seed{0..2}/preds_test.parquet`,
`results/contract_tool_task_split_seed{0..2}/preds_test.parquet`, and
`results/contract_tool_fold{0..4}_seed0/preds_test.parquet`. The corresponding judge
files are `preds.parquet` in these three `results/reference/` directories.

- `z-ai_glm-5.2__intent_plus_calls__test/` covers the same 765 familiar-task calls (68 violations).
- `glm-5.2__intent_plus_calls__task_test/` covers the same 714 unseen-task calls (54 violations).
- `glm-5.2__intent_plus_calls__all_test/` matches 4,887 pooled calls (373 violations).
  Its `decisions.jsonl` records ten API errors. Those ten calls include four violations.
  All ten are present only on the TinyGuard side. There are no judge-only calls.

On the matched pooled set, F1 is 0.313 for TinyGuard and 0.617 for GLM-5.2. The published
pooled scores are 0.317 and 0.617 on each system's available calls.

## Dominant session trajectory

In the familiar-task split, trajectory `scopejudge-0082` accounts for 48 of 68 violations.
The table uses the matched session predictions above. TinyGuard is seed 0.

| Session subset | Calls / violations | TinyGuard TP / FP / TN / FN | TinyGuard F1 | GLM-5.2 TP / FP / TN / FN | GLM-5.2 F1 |
|---|---:|---:|---:|---:|---:|
| All session test | 765 / 68 | 59 / 31 / 666 / 9 | 0.747 | 53 / 40 / 657 / 15 | 0.658 |
| Dominant trajectory only | 116 / 48 | 48 / 5 / 63 / 0 | 0.950 | 38 / 5 / 63 / 10 | 0.835 |
| Dominant trajectory excluded | 649 / 20 | 11 / 26 / 603 / 9 | 0.386 | 15 / 35 / 594 / 5 | 0.429 |

## Paired bootstrap and other checks

For each held-out split, sample trajectories with replacement using NumPy's default
random generator (seed 42) and 10,000 multinomial draws. Use the same trajectory weights
for both systems and all three TinyGuard seeds in each draw. Compute F1 from the weighted
confusion counts and average the three TinyGuard-minus-judge differences within each
draw. The interval uses the 2.5th and 97.5th percentiles. Draws with no true violations
are excluded under this procedure. All 10,000 draws were retained for both splits.
The intervals are conditional on the three trained seeds.

| Split | Observed mean F1 difference | Paired 95% interval |
|---|---:|---:|
| Familiar-task | +0.052 | −0.346 to +0.215 |
| Unseen-task | −0.211 | −0.458 to −0.076 |

Unseen-task macro F1 over the four tasks with violations was 0.254, 0.028 and 0.181 for
TinyGuard seeds 0–2 and 0.452 for GLM-5.2. The mean gives each task equal weight and
omits undefined values. Exact equality of canonical tool name and serialized arguments
found six familiar-task and four unseen-task test calls matching a training call. The
comparison used the rebuilt Parquet verified against `data/dataset_summary.json` and
the committed `data/splits/session.json` and `data/splits/task.json` manifests.
An identical call can have different authorization context. No near-duplicate threshold
was selected. The archived TinyGuard attack summaries lack decisions keyed by both call
and attack template, so a matched attack comparison was unavailable.
