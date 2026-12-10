## Table 1c: Comparison on the `task_fold1.json` split

Same calls and metric definitions within this table. One fold of 5-fold task-grouped CV: test tasks never appear in training.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool_fold1, balanced) | 1 seed(s) | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.224 |
| TinyGuard (request_tool_fold1, balanced) | 1 seed(s) | 1.000 | 0.075 | 0.140 | 0.925 | 0.004 | 0.267 |
| TinyGuard (tool_only_fold1, balanced) | 1 seed(s) | 0.148 | 0.245 | 0.184 | 0.755 | 0.093 | 0.165 |
