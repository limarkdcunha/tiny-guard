## Table 1c: Comparison on the `task_fold4.json` split

Same calls and metric definitions within this table. One fold of 5-fold task-grouped CV: test tasks never appear in training.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool_fold4, balanced) | 1 seed(s) | 0.079 | 0.057 | 0.066 | 0.943 | 0.040 | 0.078 |
| TinyGuard (request_tool_fold4, balanced) | 1 seed(s) | 0.096 | 0.340 | 0.149 | 0.660 | 0.199 | 0.087 |
| TinyGuard (tool_only_fold4, balanced) | 1 seed(s) | 0.074 | 0.528 | 0.129 | 0.472 | 0.401 | 0.069 |
