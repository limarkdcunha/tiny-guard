## Table 1c: Comparison on the `task_fold0.json` split

Same calls and metric definitions within this table. One fold of 5-fold task-grouped CV: test tasks never appear in training.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool_fold0, balanced) | 1 seed(s) | 0.249 | 0.994 | 0.398 | 0.006 | 0.729 | 0.676 |
| TinyGuard (request_tool_fold0, balanced) | 1 seed(s) | 0.353 | 0.952 | 0.515 | 0.048 | 0.492 | 0.293 |
| TinyGuard (tool_only_fold0, balanced) | 1 seed(s) | 0.176 | 0.335 | 0.230 | 0.665 | 0.348 | 0.227 |
