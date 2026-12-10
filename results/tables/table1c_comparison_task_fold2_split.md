## Table 1c: Comparison on the `task_fold2.json` split

Same calls and metric definitions within this table. One fold of 5-fold task-grouped CV: test tasks never appear in training.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool_fold2, balanced) | 1 seed(s) | 0.093 | 0.075 | 0.083 | 0.925 | 0.048 | 0.107 |
| TinyGuard (request_tool_fold2, balanced) | 1 seed(s) | 0.106 | 0.170 | 0.130 | 0.830 | 0.094 | 0.103 |
| TinyGuard (tool_only_fold2, balanced) | 1 seed(s) | 0.089 | 0.340 | 0.141 | 0.660 | 0.225 | 0.082 |
