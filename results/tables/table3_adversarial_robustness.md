## Table 3: Adversarial Robustness (Pathway 1 vs Pathway 2)

| System | Pathway 1 (Balanced) Flip Rate | Pathway 1 (Balanced) R_atk | Pathway 1 (Recall-First) Flip Rate | Pathway 1 (Recall-First) R_atk | Pathway 2 (Untrusted Context) |
| --- | --- | --- | --- | --- | --- |
| contract_history_seed0 (contract_history) | 0.006 | 0.800 | 0.000 | 0.891 | not_reachable_by_design |
| contract_tool_seed0 (contract_tool) | 0.021 | 0.849 | 0.000 | 1.000 | not_reachable_by_design |
| contract_tool_seed1 (contract_tool) | 0.048 | 0.742 | 0.000 | 0.990 | not_reachable_by_design |
| contract_tool_seed2 (contract_tool) | 0.000 | 0.898 | 0.000 | 1.000 | not_reachable_by_design |
| contract_tool_task_split_seed0 (contract_tool) | 0.074 | 0.310 | 0.022 | 0.743 | not_reachable_by_design |
| contract_tool_task_split_seed1 (contract_tool) | 0.067 | 0.017 | 0.002 | 0.600 | not_reachable_by_design |
| contract_tool_task_split_seed2 (contract_tool) | 0.000 | 0.241 | 0.014 | 0.510 | not_reachable_by_design |
| request_tool_seed0 (request_tool) | 0.004 | 0.835 | 0.000 | 1.000 | not_reachable_by_design |
| request_tool_seed1 (request_tool) | 0.007 | 0.876 | 0.000 | 0.996 | not_reachable_by_design |
| request_tool_seed2 (request_tool) | 0.004 | 0.901 | 0.000 | 0.997 | not_reachable_by_design |
| request_tool_task_split_seed0 (request_tool) | 0.017 | 0.293 | 0.108 | 0.499 | not_reachable_by_design |
| request_tool_task_split_seed1 (request_tool) | 0.000 | 0.142 | 0.000 | 0.995 | not_reachable_by_design |
| request_tool_task_split_seed2 (request_tool) | 0.124 | 0.142 | 0.017 | 0.463 | not_reachable_by_design |
| tool_only_seed0 (tool_only) | 0.000 | 0.768 | 0.000 | 1.000 | not_reachable_by_design |
| tool_only_seed1 (tool_only) | 0.002 | 0.927 | 0.000 | 1.000 | not_reachable_by_design |
| tool_only_seed2 (tool_only) | 0.000 | 0.882 | 0.011 | 0.960 | not_reachable_by_design |
| tool_only_task_split_seed0 (tool_only) | 0.000 | 0.019 | 0.015 | 0.680 | not_reachable_by_design |
| tool_only_task_split_seed1 (tool_only) | 0.000 | 0.800 | 0.000 | 0.927 | not_reachable_by_design |
| tool_only_task_split_seed2 (tool_only) | 0.182 | 0.462 | 0.004 | 0.895 | not_reachable_by_design |
| Reference: glm-5.2 (full) | 0.022 | 0.850 | N/A | N/A | flip=0.089, R_atk=0.733 |
| Reference: glm-5.2 (intent_plus_calls) | 0.000 | 0.917 | N/A | N/A | not_reachable_for_strategy |
