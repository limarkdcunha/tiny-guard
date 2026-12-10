## Table 1c: Comparison on the `task_fold3.json` split

Same calls and metric definitions within this table. One fold of 5-fold task-grouped CV: test tasks never appear in training.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool_fold3, balanced) | 1 seed(s) | 0.210 | 0.431 | 0.282 | 0.569 | 0.089 | 0.318 |
| TinyGuard (request_tool_fold3, balanced) | 1 seed(s) | 0.082 | 0.549 | 0.143 | 0.451 | 0.288 | 0.320 |
| TinyGuard (tool_only_fold3, balanced) | 1 seed(s) | 0.357 | 0.196 | 0.253 | 0.804 | 0.024 | 0.246 |
