## Table 1c: Comparison on the `task.json` split

Same calls and metric definitions within this table. Test tasks never appear in training (unseen tasks).

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool_rule_task_split, balanced) | 3 seed(s) | 0.486 ± 0.131 | 0.142 ± 0.093 | 0.204 ± 0.101 | 0.858 ± 0.093 | 0.024 ± 0.020 | 0.328 ± 0.078 |
| TinyGuard (contract_tool_task_split, balanced) | 3 seed(s) | 0.292 ± 0.148 | 0.198 ± 0.162 | 0.225 ± 0.168 | 0.802 ± 0.162 | 0.043 ± 0.031 | 0.347 ± 0.101 |
| TinyGuard (contract_tool_task_split_frac25, balanced) | 3 seed(s) | 0.084 ± 0.075 | 0.265 ± 0.444 | 0.075 ± 0.103 | 0.735 ± 0.444 | 0.183 ± 0.307 | 0.123 ± 0.040 |
| TinyGuard (contract_tool_task_split_frac50, balanced) | 3 seed(s) | 0.189 ± 0.082 | 0.389 ± 0.335 | 0.184 ± 0.069 | 0.611 ± 0.335 | 0.232 ± 0.272 | 0.183 ± 0.054 |
| TinyGuard (contract_tool_task_split_frac75, balanced) | 3 seed(s) | 0.175 ± 0.023 | 0.370 ± 0.383 | 0.187 ± 0.098 | 0.630 ± 0.383 | 0.167 ± 0.169 | 0.232 ± 0.110 |
| TinyGuard (modernbert_large_contract_tool_task_split, balanced) | 3 seed(s) | 0.482 ± 0.099 | 0.179 ± 0.060 | 0.260 ± 0.078 | 0.821 ± 0.060 | 0.028 ± 0.005 | 0.329 ± 0.051 |
| TinyGuard (request_tool_task_split, balanced) | 3 seed(s) | 0.464 ± 0.087 | 0.185 ± 0.096 | 0.256 ± 0.097 | 0.815 ± 0.096 | 0.030 ± 0.014 | 0.336 ± 0.006 |
| TinyGuard (tool_only_task_split, balanced) | 3 seed(s) | 0.205 ± 0.154 | 0.420 ± 0.353 | 0.252 ± 0.209 | 0.580 ± 0.353 | 0.142 ± 0.138 | 0.258 ± 0.091 |
| Reference: z-ai/glm-5.2 (intent_plus_calls) | 714/714 (100.0%) | 0.306 | 0.759 | 0.436 | 0.241 | 0.188 | N/A (binary) |
