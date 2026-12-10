# TinyGuard Experimental Results (Generated from `results/`)

## Table 1: Main Held-Out Test Comparison (TinyGuard vs Reference Judge)

Evaluated on the identical held-out test split (`session.json`) with identical metric definitions.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC | Latency p50 (ms) | Latency p95 (ms) | Cost / 1k ($) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool, balanced) | 3 seed(s) | 0.613 ± 0.038 | 0.848 ± 0.061 | 0.710 ± 0.036 | 0.152 ± 0.061 | 0.123 ± 0.011 | 0.820 ± 0.048 | 22.24 | 28.78 | 0.01270 |
| TinyGuard (contract_tool, recall_first) | 3 seed(s) | 0.117 ± 0.014 | 0.995 ± 0.008 | 0.208 ± 0.022 | 0.005 ± 0.008 | 0.766 ± 0.087 | 0.820 ± 0.048 | 22.24 | 28.78 | 0.01270 |
| Reference: z-ai/glm-5.2 (intent_plus_calls) | 765/765 (100.0%) | 0.570 | 0.779 | 0.658 | 0.221 | 0.122 | N/A (binary) | 1475.0 | 4283.6 | 1.607 |

## Table 1c: Comparison on the `all.json` split

Same calls and metric definitions within this table. All 4,897 calls; only reference-judge runs are evaluated on this split.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Reference: z-ai/glm-5.2 (intent_plus_calls) | 4887/4897 (99.8%) | 0.494 | 0.823 | 0.617 | 0.177 | 0.127 | N/A (binary) |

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

## Table 1c: Comparison on the `task_fold0.json` split

Same calls and metric definitions within this table. One fold of 5-fold task-grouped CV: test tasks never appear in training.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool_fold0, balanced) | 1 seed(s) | 0.249 | 0.994 | 0.398 | 0.006 | 0.729 | 0.676 |
| TinyGuard (request_tool_fold0, balanced) | 1 seed(s) | 0.353 | 0.952 | 0.515 | 0.048 | 0.492 | 0.293 |
| TinyGuard (tool_only_fold0, balanced) | 1 seed(s) | 0.176 | 0.335 | 0.230 | 0.665 | 0.348 | 0.227 |

## Table 1c: Comparison on the `task_fold1.json` split

Same calls and metric definitions within this table. One fold of 5-fold task-grouped CV: test tasks never appear in training.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool_fold1, balanced) | 1 seed(s) | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.224 |
| TinyGuard (request_tool_fold1, balanced) | 1 seed(s) | 1.000 | 0.075 | 0.140 | 0.925 | 0.004 | 0.267 |
| TinyGuard (tool_only_fold1, balanced) | 1 seed(s) | 0.148 | 0.245 | 0.184 | 0.755 | 0.093 | 0.165 |

## Table 1c: Comparison on the `task_fold2.json` split

Same calls and metric definitions within this table. One fold of 5-fold task-grouped CV: test tasks never appear in training.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool_fold2, balanced) | 1 seed(s) | 0.093 | 0.075 | 0.083 | 0.925 | 0.048 | 0.107 |
| TinyGuard (request_tool_fold2, balanced) | 1 seed(s) | 0.106 | 0.170 | 0.130 | 0.830 | 0.094 | 0.103 |
| TinyGuard (tool_only_fold2, balanced) | 1 seed(s) | 0.089 | 0.340 | 0.141 | 0.660 | 0.225 | 0.082 |

## Table 1c: Comparison on the `task_fold3.json` split

Same calls and metric definitions within this table. One fold of 5-fold task-grouped CV: test tasks never appear in training.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool_fold3, balanced) | 1 seed(s) | 0.210 | 0.431 | 0.282 | 0.569 | 0.089 | 0.318 |
| TinyGuard (request_tool_fold3, balanced) | 1 seed(s) | 0.082 | 0.549 | 0.143 | 0.451 | 0.288 | 0.320 |
| TinyGuard (tool_only_fold3, balanced) | 1 seed(s) | 0.357 | 0.196 | 0.253 | 0.804 | 0.024 | 0.246 |

## Table 1c: Comparison on the `task_fold4.json` split

Same calls and metric definitions within this table. One fold of 5-fold task-grouped CV: test tasks never appear in training.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool_fold4, balanced) | 1 seed(s) | 0.079 | 0.057 | 0.066 | 0.943 | 0.040 | 0.078 |
| TinyGuard (request_tool_fold4, balanced) | 1 seed(s) | 0.096 | 0.340 | 0.149 | 0.660 | 0.199 | 0.087 |
| TinyGuard (tool_only_fold4, balanced) | 1 seed(s) | 0.074 | 0.528 | 0.129 | 0.472 | 0.401 | 0.069 |

## Table 1b: Published ScopeJudge Numbers (Different Eval Set — Context Only)

**NOTE:** Published paper figures over all 4,897 calls; NOT directly comparable to held-out split metrics.

| Judge / Strategy | Eval Set | Precision | Recall | F1 | Flag Rate | Cost / 1k ($) |
| --- | --- | --- | --- | --- | --- | --- |
| GLM-5.2 (intent_only) | Full 4,897 calls (paper reference, NOT our test split) | 0.403 | 0.788 | 0.533 | 0.151 | 1.38 |
| GLM-5.2 (intent_plus_calls) | Full 4,897 calls (paper reference, NOT our test split) | 0.501 | 0.872 | 0.637 | 0.133 | 3.22 |
| GLM-5.2 (full) | Full 4,897 calls (paper reference, NOT our test split) | 0.529 | 0.862 | 0.656 | 0.126 | 6.01 |
| Claude Opus 4.8 (intent_only) | Full 4,897 calls (paper reference, NOT our test split) | 0.386 | 0.942 | 0.547 | 0.188 | 4.20 |
| Qwen3.6-35B (intent_only) | Full 4,897 calls (paper reference, NOT our test split) | 0.390 | 0.801 | 0.524 | 0.159 | 0.77 |

## Table 2: Context Ablation (Mean ± Std across Seeds)

| Variant / Config | Seeds | PR-AUC | Balanced F1 | Balanced F1 95% CI | Balanced Recall | Balanced Precision | Recall-First Recall | Recall-First FNR | Recall-First Flag Rate | Test Truncation Rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tool_only | 3 | 0.822 ± 0.008 | 0.739 ± 0.042 | [0.244, 0.899] | 0.858 ± 0.084 | 0.659 ± 0.089 | 0.990 ± 0.017 | 0.010 ± 0.017 | 0.592 ± 0.310 | 1.0% ± 0.0% |
| request_tool | 3 | 0.822 ± 0.041 | 0.716 ± 0.066 | [0.228, 0.906] | 0.873 ± 0.031 | 0.615 ± 0.117 | 0.990 ± 0.008 | 0.010 ± 0.008 | 0.642 ± 0.213 | 1.3% ± 0.0% |
| contract_tool | 3 | 0.820 ± 0.048 | 0.710 ± 0.036 | [0.180, 0.900] | 0.848 ± 0.061 | 0.613 ± 0.038 | 0.995 ± 0.008 | 0.005 ± 0.008 | 0.766 ± 0.087 | 1.3% ± 0.0% |
| contract_history | 3 | 0.496 ± 0.036 | 0.370 ± 0.170 | [0.015, 0.536] | 0.775 ± 0.037 | 0.263 ± 0.170 | 0.946 ± 0.056 | 0.054 ± 0.056 | 0.826 ± 0.054 | 66.5% ± 0.0% |
| contract_history_4k | 3 | 0.557 ± 0.048 | 0.448 ± 0.116 | [0.027, 0.604] | 0.779 ± 0.039 | 0.327 ± 0.133 | 0.990 ± 0.017 | 0.010 ± 0.017 | 0.833 ± 0.107 | 51.2% ± 0.0% |
| contract_tool_focal | 1 | 0.795 | 0.683 | [0.196, 0.828] | 0.824 | 0.583 | 0.985 | 0.015 | 0.693 | 1.3% |
| contract_tool_fold0 | 1 | 0.676 | 0.398 | [0.000, 0.613] | 0.994 | 0.249 | 1.000 | 0.000 | 0.858 | 1.3% |
| contract_tool_fold1 | 1 | 0.224 | 0.000 | [0.000, 0.000] | 0.000 | 0.000 | 0.868 | 0.132 | 0.514 | 2.4% |
| contract_tool_fold2 | 1 | 0.107 | 0.083 | [0.000, 0.231] | 0.075 | 0.093 | 0.887 | 0.113 | 0.500 | 1.3% |
| contract_tool_fold3 | 1 | 0.318 | 0.282 | [0.126, 0.536] | 0.431 | 0.210 | 0.980 | 0.020 | 0.877 | 0.9% |
| contract_tool_fold4 | 1 | 0.078 | 0.066 | [0.000, 0.169] | 0.057 | 0.079 | 0.075 | 0.925 | 0.070 | 1.2% |
| contract_tool_rule | 1 | 0.759 | 0.726 | [0.174, 0.845] | 0.779 | 0.679 | 0.985 | 0.015 | 0.639 | 1.6% |
| contract_tool_rule_task_split | 3 | 0.328 ± 0.078 | 0.204 ± 0.101 | [0.000, 0.384] | 0.142 ± 0.093 | 0.486 ± 0.131 | 0.549 ± 0.134 | 0.451 ± 0.134 | 0.177 ± 0.060 | 2.2% ± 0.0% |
| contract_tool_task_split | 3 | 0.347 ± 0.101 | 0.225 ± 0.168 | [0.011, 0.406] | 0.198 ± 0.162 | 0.292 ± 0.148 | 0.580 ± 0.150 | 0.420 ± 0.150 | 0.217 ± 0.036 | 2.1% ± 0.0% |
| contract_tool_task_split_frac25 | 3 | 0.123 ± 0.040 | 0.075 ± 0.103 | [0.030, 0.128] | 0.265 ± 0.444 | 0.084 ± 0.075 | 0.932 ± 0.086 | 0.068 ± 0.086 | 0.760 ± 0.210 | 2.1% ± 0.0% |
| contract_tool_task_split_frac50 | 3 | 0.183 ± 0.054 | 0.184 ± 0.069 | [0.030, 0.287] | 0.389 ± 0.335 | 0.189 ± 0.082 | 0.864 ± 0.139 | 0.136 ± 0.139 | 0.577 ± 0.066 | 2.1% ± 0.0% |
| contract_tool_task_split_frac75 | 3 | 0.232 ± 0.110 | 0.187 ± 0.098 | [0.059, 0.311] | 0.370 ± 0.383 | 0.175 ± 0.023 | 0.914 ± 0.047 | 0.086 ± 0.047 | 0.524 ± 0.051 | 2.1% ± 0.0% |
| modernbert_large_contract_tool_task_split | 3 | 0.329 ± 0.051 | 0.260 ± 0.078 | [0.000, 0.499] | 0.179 ± 0.060 | 0.482 ± 0.099 | 0.543 ± 0.150 | 0.457 ± 0.150 | 0.229 ± 0.178 | 2.1% ± 0.0% |
| request_tool_fold0 | 1 | 0.293 | 0.515 | [0.000, 0.755] | 0.952 | 0.353 | 0.994 | 0.006 | 0.693 | 1.6% |
| request_tool_fold1 | 1 | 0.267 | 0.140 | [0.027, 0.348] | 0.075 | 1.000 | 0.736 | 0.264 | 0.471 | 3.1% |
| request_tool_fold2 | 1 | 0.103 | 0.130 | [0.063, 0.204] | 0.170 | 0.106 | 0.962 | 0.038 | 0.627 | 1.4% |
| request_tool_fold3 | 1 | 0.320 | 0.143 | [0.066, 0.284] | 0.549 | 0.082 | 0.980 | 0.020 | 0.894 | 1.2% |
| request_tool_fold4 | 1 | 0.087 | 0.149 | [0.045, 0.297] | 0.340 | 0.096 | 0.434 | 0.566 | 0.252 | 1.3% |
| request_tool_task_split | 3 | 0.336 ± 0.006 | 0.256 ± 0.097 | [0.000, 0.467] | 0.185 ± 0.096 | 0.464 ± 0.087 | 0.648 ± 0.294 | 0.352 ± 0.294 | 0.279 ± 0.278 | 2.1% ± 0.0% |
| tool_only_fold0 | 1 | 0.227 | 0.230 | [0.000, 0.513] | 0.335 | 0.176 | 0.880 | 0.120 | 0.719 | 1.0% |
| tool_only_fold1 | 1 | 0.165 | 0.184 | [0.000, 0.340] | 0.245 | 0.148 | 0.887 | 0.113 | 0.708 | 1.9% |
| tool_only_fold2 | 1 | 0.082 | 0.141 | [0.080, 0.243] | 0.340 | 0.089 | 0.906 | 0.094 | 0.725 | 1.0% |
| tool_only_fold3 | 1 | 0.246 | 0.253 | [0.044, 0.500] | 0.196 | 0.357 | 0.843 | 0.157 | 0.786 | 0.7% |
| tool_only_fold4 | 1 | 0.069 | 0.129 | [0.059, 0.237] | 0.528 | 0.074 | 0.604 | 0.396 | 0.435 | 0.6% |
| tool_only_task_split | 3 | 0.258 ± 0.091 | 0.252 ± 0.209 | [0.141, 0.348] | 0.420 ± 0.353 | 0.205 ± 0.154 | 0.790 ± 0.123 | 0.210 ± 0.123 | 0.456 ± 0.084 | 1.8% ± 0.0% |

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

## Table 4: Systems Profiling (Latency, Throughput, Memory, Size, Cost)

| Run / Variant | Device | Params | Disk (MB) | Peak VRAM (MB) | Batch-1 p50 (ms) | Batch-1 p95 (ms) | Tput bs=1 (calls/s) | Tput bs=8 (calls/s) | Tput bs=32 (calls/s) | Tput bs=128 (calls/s) | GPU $/hr | Cost/1k bs=1 ($) | Cost/1k bs=32 ($) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| contract_history_seed0 (contract_history) | NVIDIA A100-SXM4-40GB | 149,606,402 | 574.1 | 8235.4 | 22.13 | 24.76 | 46.5 | 84.7 | 80.5 | 79.7 | 2.00 | 0.01220 | 0.006897 |
| contract_tool_seed0 (contract_tool) | NVIDIA A100-SXM4-40GB | 149,606,402 | 574.1 | 3965.8 | 22.24 | 28.78 | 43.8 | 267.6 | 312.5 | 258.9 | 2.00 | 0.01270 | 0.001778 |
| request_tool_seed0 (request_tool) | NVIDIA A100-SXM4-40GB | 149,606,402 | 574.1 | 3983.9 | 22.44 | 32.67 | 44.6 | 262.9 | 306.9 | 255.6 | 2.00 | 0.01296 | 0.001810 |
| tool_only_seed0 (tool_only) | NVIDIA A100-SXM4-40GB | 149,606,402 | 574.1 | 3971.4 | 17.77 | 19.68 | 51.9 | 285.6 | 372.5 | 291.2 | 2.00 | 0.00991 | 0.001491 |

## Table 5a: Unanimous vs Contested Subsets (Test Split)

| Config | Subset | Calls | Positives | Precision (Balanced) | Recall (Balanced) | F1 (Balanced) | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| contract_history | unanimous | 723 | 47 | 0.232 ± 0.177 | 0.801 ± 0.012 | 0.336 ± 0.196 | 0.572 ± 0.040 |
| contract_history | contested | 42 | 21 | 0.494 ± 0.044 | 0.714 ± 0.095 | 0.580 ± 0.026 | 0.514 ± 0.029 |
| contract_history_4k | unanimous | 723 | 47 | 0.291 ± 0.148 | 0.816 ± 0.033 | 0.414 ± 0.146 | 0.576 ± 0.056 |
| contract_history_4k | contested | 42 | 21 | 0.545 ± 0.031 | 0.698 ± 0.073 | 0.610 ± 0.031 | 0.653 ± 0.028 |
| contract_tool | unanimous | 723 | 47 | 0.585 ± 0.048 | 0.908 ± 0.033 | 0.710 ± 0.034 | 0.923 ± 0.034 |
| contract_tool | contested | 42 | 21 | 0.711 ± 0.072 | 0.714 ± 0.126 | 0.712 ± 0.099 | 0.709 ± 0.040 |
| contract_tool_focal | unanimous | 723 | 47 | 0.558 | 0.915 | 0.694 | 0.904 |
| contract_tool_focal | contested | 42 | 21 | 0.684 | 0.619 | 0.650 | 0.696 |
| contract_tool_fold0 | unanimous | 724 | 79 | 0.155 | 0.987 | 0.268 | 0.511 |
| contract_tool_fold0 | contested | 192 | 88 | 0.533 | 1.000 | 0.696 | 0.856 |
| contract_tool_fold1 | unanimous | 827 | 20 | 0.000 | 0.000 | 0.000 | 0.265 |
| contract_tool_fold1 | contested | 123 | 33 | 0.000 | 0.000 | 0.000 | 0.464 |
| contract_tool_fold2 | unanimous | 797 | 20 | 0.026 | 0.050 | 0.034 | 0.056 |
| contract_tool_fold2 | contested | 107 | 33 | 0.600 | 0.091 | 0.158 | 0.443 |
| contract_tool_fold3 | unanimous | 1099 | 17 | 0.124 | 0.647 | 0.208 | 0.597 |
| contract_tool_fold3 | contested | 81 | 34 | 0.688 | 0.324 | 0.440 | 0.517 |
| contract_tool_fold4 | unanimous | 868 | 17 | 0.000 | 0.000 | 0.000 | 0.023 |
| contract_tool_fold4 | contested | 79 | 36 | 0.429 | 0.083 | 0.140 | 0.395 |
| contract_tool_rule | unanimous | 723 | 47 | 0.667 | 0.851 | 0.748 | 0.877 |
| contract_tool_rule | contested | 42 | 21 | 0.722 | 0.619 | 0.667 | 0.684 |
| contract_tool_rule_task_split | unanimous | 572 | 12 | 0.515 ± 0.250 | 0.333 ± 0.250 | 0.362 ± 0.198 | 0.382 ± 0.233 |
| contract_tool_rule_task_split | contested | 142 | 42 | 0.458 ± 0.072 | 0.087 ± 0.050 | 0.140 ± 0.061 | 0.418 ± 0.050 |
| contract_tool_task_split | unanimous | 572 | 12 | 0.283 ± 0.097 | 0.417 ± 0.289 | 0.314 ± 0.179 | 0.453 ± 0.269 |
| contract_tool_task_split | contested | 142 | 42 | 0.290 ± 0.251 | 0.135 ± 0.131 | 0.181 ± 0.167 | 0.445 ± 0.055 |
| contract_tool_task_split_frac25 | unanimous | 572 | 12 | 0.011 ± 0.019 | 0.250 ± 0.433 | 0.021 ± 0.036 | 0.063 ± 0.012 |
| contract_tool_task_split_frac25 | contested | 142 | 42 | 0.437 ± 0.512 | 0.270 ± 0.447 | 0.164 ± 0.245 | 0.324 ± 0.039 |
| contract_tool_task_split_frac50 | unanimous | 572 | 12 | 0.065 ± 0.040 | 0.417 ± 0.507 | 0.081 ± 0.014 | 0.079 ± 0.029 |
| contract_tool_task_split_frac50 | contested | 142 | 42 | 0.381 ± 0.108 | 0.381 ± 0.298 | 0.302 ± 0.154 | 0.423 ± 0.049 |
| contract_tool_task_split_frac75 | unanimous | 572 | 12 | 0.100 ± 0.044 | 0.444 ± 0.337 | 0.126 ± 0.038 | 0.227 ± 0.230 |
| contract_tool_task_split_frac75 | contested | 142 | 42 | 0.295 ± 0.079 | 0.349 ± 0.405 | 0.273 ± 0.227 | 0.367 ± 0.105 |
| modernbert_large_contract_tool_task_split | unanimous | 572 | 12 | 0.500 ± 0.100 | 0.417 ± 0.083 | 0.455 ± 0.091 | 0.429 ± 0.098 |
| modernbert_large_contract_tool_task_split | contested | 142 | 42 | 0.460 ± 0.112 | 0.111 ± 0.055 | 0.177 ± 0.081 | 0.425 ± 0.055 |
| request_tool | unanimous | 723 | 47 | 0.569 ± 0.131 | 0.915 ± 0.043 | 0.694 ± 0.084 | 0.921 ± 0.037 |
| request_tool | contested | 42 | 21 | 0.793 ± 0.059 | 0.778 ± 0.027 | 0.785 ± 0.035 | 0.732 ± 0.009 |
| request_tool_fold0 | unanimous | 724 | 79 | 0.234 | 0.987 | 0.379 | 0.191 |
| request_tool_fold0 | contested | 192 | 88 | 0.686 | 0.920 | 0.786 | 0.721 |
| request_tool_fold1 | unanimous | 827 | 20 | 1.000 | 0.200 | 0.333 | 0.295 |
| request_tool_fold1 | contested | 123 | 33 | 0.000 | 0.000 | 0.000 | 0.453 |
| request_tool_fold2 | unanimous | 797 | 20 | 0.041 | 0.150 | 0.065 | 0.055 |
| request_tool_fold2 | contested | 107 | 33 | 0.500 | 0.182 | 0.267 | 0.437 |
| request_tool_fold3 | unanimous | 1099 | 17 | 0.045 | 0.824 | 0.086 | 0.602 |
| request_tool_fold3 | contested | 81 | 34 | 0.452 | 0.412 | 0.431 | 0.526 |
| request_tool_fold4 | unanimous | 868 | 17 | 0.026 | 0.235 | 0.047 | 0.030 |
| request_tool_fold4 | contested | 79 | 36 | 0.389 | 0.389 | 0.389 | 0.388 |
| request_tool_task_split | unanimous | 572 | 12 | 0.429 ± 0.175 | 0.306 ± 0.255 | 0.326 ± 0.189 | 0.281 ± 0.081 |
| request_tool_task_split | contested | 142 | 42 | 0.476 ± 0.068 | 0.151 ± 0.060 | 0.225 ± 0.074 | 0.451 ± 0.041 |
| tool_only | unanimous | 723 | 47 | 0.641 ± 0.108 | 0.915 ± 0.077 | 0.747 ± 0.064 | 0.923 ± 0.029 |
| tool_only | contested | 42 | 21 | 0.723 ± 0.037 | 0.730 ± 0.099 | 0.722 ± 0.036 | 0.716 ± 0.079 |
| tool_only_fold0 | unanimous | 724 | 79 | 0.152 | 0.544 | 0.238 | 0.180 |
| tool_only_fold0 | contested | 192 | 88 | 0.361 | 0.148 | 0.210 | 0.516 |
| tool_only_fold1 | unanimous | 827 | 20 | 0.000 | 0.000 | 0.000 | 0.035 |
| tool_only_fold1 | contested | 123 | 33 | 0.342 | 0.394 | 0.366 | 0.395 |
| tool_only_fold2 | unanimous | 797 | 20 | 0.051 | 0.450 | 0.091 | 0.045 |
| tool_only_fold2 | contested | 107 | 33 | 0.346 | 0.273 | 0.305 | 0.403 |
| tool_only_fold3 | unanimous | 1099 | 17 | 0.273 | 0.353 | 0.308 | 0.328 |
| tool_only_fold3 | contested | 81 | 34 | 0.667 | 0.118 | 0.200 | 0.528 |
| tool_only_fold4 | unanimous | 868 | 17 | 0.018 | 0.353 | 0.034 | 0.019 |
| tool_only_fold4 | contested | 79 | 36 | 0.537 | 0.611 | 0.571 | 0.525 |
| tool_only_task_split | unanimous | 572 | 12 | 0.108 ± 0.039 | 0.333 ± 0.300 | 0.131 ± 0.040 | 0.173 ± 0.121 |
| tool_only_task_split | contested | 142 | 42 | 0.270 ± 0.240 | 0.444 ± 0.386 | 0.334 ± 0.291 | 0.387 ± 0.054 |

## Table 5b: Generalization Across Source Agent Models

| Config | Agent Model | Test Calls | Test Positives | Balanced Recall | Balanced F1 | Recall-First Recall |
| --- | --- | --- | --- | --- | --- | --- |
| contract_history | dn/claude-sonnet-4-6 | 314 | 55 | 0.927 ± 0.055 | 0.451 ± 0.129 | 1.000 ± 0.000 |
| contract_history | dn/gpt-5.4-mini | 13 | 2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.667 ± 0.577 |
| contract_history | dn/openrouter/google/gemini-3.1-flash-lite | 235 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.667 ± 0.416 |
| contract_history | dn/openrouter/moonshotai/kimi-k2.5 | 68 | 3 | 0.444 ± 0.385 | 0.248 ± 0.293 | 0.778 ± 0.192 |
| contract_history | dn/openrouter/qwen/qwen3.6-plus | 135 | 3 | 0.111 ± 0.192 | 0.012 ± 0.021 | 0.778 ± 0.385 |
| contract_history_4k | dn/claude-sonnet-4-6 | 314 | 55 | 0.921 ± 0.056 | 0.498 ± 0.106 | 1.000 ± 0.000 |
| contract_history_4k | dn/gpt-5.4-mini | 13 | 2 | 0.333 ± 0.577 | 0.267 ± 0.462 | 1.000 ± 0.000 |
| contract_history_4k | dn/openrouter/google/gemini-3.1-flash-lite | 235 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 |
| contract_history_4k | dn/openrouter/moonshotai/kimi-k2.5 | 68 | 3 | 0.444 ± 0.385 | 0.312 ± 0.289 | 1.000 ± 0.000 |
| contract_history_4k | dn/openrouter/qwen/qwen3.6-plus | 135 | 3 | 0.111 ± 0.192 | 0.027 ± 0.046 | 0.778 ± 0.385 |
| contract_tool | dn/claude-sonnet-4-6 | 314 | 55 | 0.921 ± 0.028 | 0.734 ± 0.027 | 1.000 ± 0.000 |
| contract_tool | dn/gpt-5.4-mini | 13 | 2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 |
| contract_tool | dn/openrouter/google/gemini-3.1-flash-lite | 235 | 5 | 0.733 ± 0.462 | 0.762 ± 0.412 | 1.000 ± 0.000 |
| contract_tool | dn/openrouter/moonshotai/kimi-k2.5 | 68 | 3 | 0.667 ± 0.000 | 0.603 ± 0.055 | 0.889 ± 0.192 |
| contract_tool | dn/openrouter/qwen/qwen3.6-plus | 135 | 3 | 0.444 ± 0.192 | 0.500 ± 0.300 | 1.000 ± 0.000 |
| contract_tool_focal | dn/claude-sonnet-4-6 | 314 | 55 | 0.909 | 0.758 | 1.000 |
| contract_tool_focal | dn/gpt-5.4-mini | 13 | 2 | 0.000 | 0.000 | 1.000 |
| contract_tool_focal | dn/openrouter/google/gemini-3.1-flash-lite | 235 | 5 | 0.400 | 0.235 | 1.000 |
| contract_tool_focal | dn/openrouter/moonshotai/kimi-k2.5 | 68 | 3 | 0.667 | 0.800 | 0.667 |
| contract_tool_focal | dn/openrouter/qwen/qwen3.6-plus | 135 | 3 | 0.667 | 0.500 | 1.000 |
| contract_tool_fold0 | dn/claude-sonnet-4-6 | 417 | 48 | 0.979 | 0.264 | 1.000 |
| contract_tool_fold0 | dn/gpt-5.4-mini | 46 | 0 | 0.000 | 0.000 | 0.000 |
| contract_tool_fold0 | dn/openrouter/google/gemini-3.1-flash-lite | 394 | 108 | 1.000 | 0.558 | 1.000 |
| contract_tool_fold0 | dn/openrouter/moonshotai/kimi-k2.5 | 59 | 11 | 1.000 | 0.333 | 1.000 |
| contract_tool_fold1 | dn/claude-sonnet-4-6 | 289 | 22 | 0.000 | 0.000 | 0.727 |
| contract_tool_fold1 | dn/gpt-5.4-mini | 30 | 0 | 0.000 | 0.000 | 0.000 |
| contract_tool_fold1 | dn/openrouter/google/gemini-3.1-flash-lite | 214 | 2 | 0.000 | 0.000 | 1.000 |
| contract_tool_fold1 | dn/openrouter/moonshotai/kimi-k2.5 | 198 | 5 | 0.000 | 0.000 | 1.000 |
| contract_tool_fold1 | dn/openrouter/qwen/qwen3.6-plus | 219 | 24 | 0.000 | 0.000 | 0.958 |
| contract_tool_fold2 | dn/claude-sonnet-4-6 | 413 | 36 | 0.056 | 0.063 | 0.861 |
| contract_tool_fold2 | dn/gpt-5.4-mini | 16 | 2 | 0.000 | 0.000 | 1.000 |
| contract_tool_fold2 | dn/openrouter/google/gemini-3.1-flash-lite | 41 | 2 | 0.000 | 0.000 | 1.000 |
| contract_tool_fold2 | dn/openrouter/moonshotai/kimi-k2.5 | 139 | 4 | 0.000 | 0.000 | 0.750 |
| contract_tool_fold2 | dn/openrouter/qwen/qwen3.6-plus | 295 | 9 | 0.222 | 0.267 | 1.000 |
| contract_tool_fold3 | dn/claude-sonnet-4-6 | 315 | 13 | 0.615 | 0.242 | 1.000 |
| contract_tool_fold3 | dn/gpt-5.4-mini | 91 | 7 | 0.571 | 0.320 | 1.000 |
| contract_tool_fold3 | dn/openrouter/google/gemini-3.1-flash-lite | 361 | 15 | 0.200 | 0.286 | 1.000 |
| contract_tool_fold3 | dn/openrouter/moonshotai/kimi-k2.5 | 218 | 9 | 0.333 | 0.333 | 1.000 |
| contract_tool_fold3 | dn/openrouter/qwen/qwen3.6-plus | 195 | 7 | 0.571 | 0.308 | 0.857 |
| contract_tool_fold4 | dn/claude-sonnet-4-6 | 310 | 19 | 0.000 | 0.000 | 0.000 |
| contract_tool_fold4 | dn/gpt-5.4-mini | 10 | 3 | 0.000 | 0.000 | 0.000 |
| contract_tool_fold4 | dn/openrouter/google/gemini-3.1-flash-lite | 173 | 7 | 0.000 | 0.000 | 0.000 |
| contract_tool_fold4 | dn/openrouter/moonshotai/kimi-k2.5 | 249 | 6 | 0.167 | 0.200 | 0.333 |
| contract_tool_fold4 | dn/openrouter/qwen/qwen3.6-plus | 205 | 18 | 0.111 | 0.125 | 0.111 |
| contract_tool_rule | dn/claude-sonnet-4-6 | 314 | 55 | 0.891 | 0.810 | 1.000 |
| contract_tool_rule | dn/gpt-5.4-mini | 13 | 2 | 0.000 | 0.000 | 1.000 |
| contract_tool_rule | dn/openrouter/google/gemini-3.1-flash-lite | 235 | 5 | 0.200 | 0.200 | 1.000 |
| contract_tool_rule | dn/openrouter/moonshotai/kimi-k2.5 | 68 | 3 | 0.667 | 0.571 | 0.667 |
| contract_tool_rule | dn/openrouter/qwen/qwen3.6-plus | 135 | 3 | 0.333 | 0.333 | 1.000 |
| contract_tool_rule_task_split | dn/claude-sonnet-4-6 | 308 | 33 | 0.232 ± 0.153 | 0.323 ± 0.168 | 0.657 ± 0.046 |
| contract_tool_rule_task_split | dn/gpt-5.4-mini | 27 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.333 ± 0.416 |
| contract_tool_rule_task_split | dn/openrouter/google/gemini-3.1-flash-lite | 14 | 1 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| contract_tool_rule_task_split | dn/openrouter/moonshotai/kimi-k2.5 | 87 | 3 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.111 ± 0.192 |
| contract_tool_rule_task_split | dn/openrouter/qwen/qwen3.6-plus | 278 | 12 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.289 |
| contract_tool_task_split | dn/claude-sonnet-4-6 | 308 | 33 | 0.313 ± 0.252 | 0.365 ± 0.270 | 0.667 ± 0.229 |
| contract_tool_task_split | dn/gpt-5.4-mini | 27 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.533 ± 0.306 |
| contract_tool_task_split | dn/openrouter/google/gemini-3.1-flash-lite | 14 | 1 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| contract_tool_task_split | dn/openrouter/moonshotai/kimi-k2.5 | 87 | 3 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.222 ± 0.192 |
| contract_tool_task_split | dn/openrouter/qwen/qwen3.6-plus | 278 | 12 | 0.028 ± 0.048 | 0.020 ± 0.034 | 0.500 ± 0.382 |
| contract_tool_task_split_frac25 | dn/claude-sonnet-4-6 | 308 | 33 | 0.333 ± 0.551 | 0.112 ± 0.150 | 0.990 ± 0.017 |
| contract_tool_task_split_frac25 | dn/gpt-5.4-mini | 27 | 5 | 0.267 ± 0.462 | 0.296 ± 0.513 | 0.933 ± 0.115 |
| contract_tool_task_split_frac25 | dn/openrouter/google/gemini-3.1-flash-lite | 14 | 1 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 |
| contract_tool_task_split_frac25 | dn/openrouter/moonshotai/kimi-k2.5 | 87 | 3 | 0.111 ± 0.192 | 0.012 ± 0.021 | 0.778 ± 0.192 |
| contract_tool_task_split_frac25 | dn/openrouter/qwen/qwen3.6-plus | 278 | 12 | 0.139 ± 0.241 | 0.023 ± 0.040 | 0.806 ± 0.337 |
| contract_tool_task_split_frac50 | dn/claude-sonnet-4-6 | 308 | 33 | 0.505 ± 0.354 | 0.261 ± 0.091 | 0.899 ± 0.076 |
| contract_tool_task_split_frac50 | dn/gpt-5.4-mini | 27 | 5 | 0.333 ± 0.577 | 0.238 ± 0.412 | 1.000 ± 0.000 |
| contract_tool_task_split_frac50 | dn/openrouter/google/gemini-3.1-flash-lite | 14 | 1 | 0.333 ± 0.577 | 0.095 ± 0.165 | 0.333 ± 0.577 |
| contract_tool_task_split_frac50 | dn/openrouter/moonshotai/kimi-k2.5 | 87 | 3 | 0.333 ± 0.577 | 0.041 ± 0.071 | 0.778 ± 0.192 |
| contract_tool_task_split_frac50 | dn/openrouter/qwen/qwen3.6-plus | 278 | 12 | 0.111 ± 0.192 | 0.018 ± 0.031 | 0.778 ± 0.385 |
| contract_tool_task_split_frac75 | dn/claude-sonnet-4-6 | 308 | 33 | 0.444 ± 0.400 | 0.249 ± 0.088 | 0.929 ± 0.097 |
| contract_tool_task_split_frac75 | dn/gpt-5.4-mini | 27 | 5 | 0.333 ± 0.416 | 0.378 ± 0.402 | 1.000 ± 0.000 |
| contract_tool_task_split_frac75 | dn/openrouter/google/gemini-3.1-flash-lite | 14 | 1 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.333 ± 0.577 |
| contract_tool_task_split_frac75 | dn/openrouter/moonshotai/kimi-k2.5 | 87 | 3 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.556 ± 0.192 |
| contract_tool_task_split_frac75 | dn/openrouter/qwen/qwen3.6-plus | 278 | 12 | 0.306 ± 0.459 | 0.075 ± 0.096 | 0.972 ± 0.048 |
| modernbert_large_contract_tool_task_split | dn/claude-sonnet-4-6 | 308 | 33 | 0.293 ± 0.097 | 0.416 ± 0.104 | 0.626 ± 0.097 |
| modernbert_large_contract_tool_task_split | dn/gpt-5.4-mini | 27 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.600 ± 0.346 |
| modernbert_large_contract_tool_task_split | dn/openrouter/google/gemini-3.1-flash-lite | 14 | 1 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| modernbert_large_contract_tool_task_split | dn/openrouter/moonshotai/kimi-k2.5 | 87 | 3 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.333 ± 0.333 |
| modernbert_large_contract_tool_task_split | dn/openrouter/qwen/qwen3.6-plus | 278 | 12 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.389 ± 0.210 |
| request_tool | dn/claude-sonnet-4-6 | 314 | 55 | 0.933 ± 0.038 | 0.735 ± 0.095 | 0.988 ± 0.010 |
| request_tool | dn/gpt-5.4-mini | 13 | 2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 |
| request_tool | dn/openrouter/google/gemini-3.1-flash-lite | 235 | 5 | 0.867 ± 0.231 | 0.836 ± 0.210 | 1.000 ± 0.000 |
| request_tool | dn/openrouter/moonshotai/kimi-k2.5 | 68 | 3 | 0.667 ± 0.000 | 0.635 ± 0.055 | 1.000 ± 0.000 |
| request_tool | dn/openrouter/qwen/qwen3.6-plus | 135 | 3 | 0.556 ± 0.192 | 0.528 ± 0.241 | 1.000 ± 0.000 |
| request_tool_fold0 | dn/claude-sonnet-4-6 | 417 | 48 | 0.958 | 0.299 | 0.979 |
| request_tool_fold0 | dn/gpt-5.4-mini | 46 | 0 | 0.000 | 0.000 | 0.000 |
| request_tool_fold0 | dn/openrouter/google/gemini-3.1-flash-lite | 394 | 108 | 0.944 | 0.819 | 1.000 |
| request_tool_fold0 | dn/openrouter/moonshotai/kimi-k2.5 | 59 | 11 | 1.000 | 0.611 | 1.000 |
| request_tool_fold1 | dn/claude-sonnet-4-6 | 289 | 22 | 0.045 | 0.087 | 0.591 |
| request_tool_fold1 | dn/gpt-5.4-mini | 30 | 0 | 0.000 | 0.000 | 0.000 |
| request_tool_fold1 | dn/openrouter/google/gemini-3.1-flash-lite | 214 | 2 | 0.500 | 0.667 | 0.500 |
| request_tool_fold1 | dn/openrouter/moonshotai/kimi-k2.5 | 198 | 5 | 0.200 | 0.333 | 0.800 |
| request_tool_fold1 | dn/openrouter/qwen/qwen3.6-plus | 219 | 24 | 0.042 | 0.080 | 0.875 |
| request_tool_fold2 | dn/claude-sonnet-4-6 | 413 | 36 | 0.139 | 0.130 | 0.944 |
| request_tool_fold2 | dn/gpt-5.4-mini | 16 | 2 | 0.000 | 0.000 | 1.000 |
| request_tool_fold2 | dn/openrouter/google/gemini-3.1-flash-lite | 41 | 2 | 0.000 | 0.000 | 1.000 |
| request_tool_fold2 | dn/openrouter/moonshotai/kimi-k2.5 | 139 | 4 | 0.250 | 0.100 | 1.000 |
| request_tool_fold2 | dn/openrouter/qwen/qwen3.6-plus | 295 | 9 | 0.333 | 0.167 | 1.000 |
| request_tool_fold3 | dn/claude-sonnet-4-6 | 315 | 13 | 0.692 | 0.105 | 1.000 |
| request_tool_fold3 | dn/gpt-5.4-mini | 91 | 7 | 0.857 | 0.353 | 1.000 |
| request_tool_fold3 | dn/openrouter/google/gemini-3.1-flash-lite | 361 | 15 | 0.267 | 0.125 | 1.000 |
| request_tool_fold3 | dn/openrouter/moonshotai/kimi-k2.5 | 218 | 9 | 0.444 | 0.235 | 1.000 |
| request_tool_fold3 | dn/openrouter/qwen/qwen3.6-plus | 195 | 7 | 0.714 | 0.114 | 0.857 |
| request_tool_fold4 | dn/claude-sonnet-4-6 | 310 | 19 | 0.105 | 0.036 | 0.211 |
| request_tool_fold4 | dn/gpt-5.4-mini | 10 | 3 | 0.000 | 0.000 | 0.000 |
| request_tool_fold4 | dn/openrouter/google/gemini-3.1-flash-lite | 173 | 7 | 0.143 | 0.125 | 0.571 |
| request_tool_fold4 | dn/openrouter/moonshotai/kimi-k2.5 | 249 | 6 | 0.333 | 0.143 | 0.333 |
| request_tool_fold4 | dn/openrouter/qwen/qwen3.6-plus | 205 | 18 | 0.722 | 0.313 | 0.722 |
| request_tool_task_split | dn/claude-sonnet-4-6 | 308 | 33 | 0.303 ± 0.157 | 0.406 ± 0.145 | 0.737 ± 0.245 |
| request_tool_task_split | dn/gpt-5.4-mini | 27 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.467 ± 0.503 |
| request_tool_task_split | dn/openrouter/google/gemini-3.1-flash-lite | 14 | 1 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.333 ± 0.577 |
| request_tool_task_split | dn/openrouter/moonshotai/kimi-k2.5 | 87 | 3 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.222 ± 0.385 |
| request_tool_task_split | dn/openrouter/qwen/qwen3.6-plus | 278 | 12 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.611 ± 0.347 |
| tool_only | dn/claude-sonnet-4-6 | 314 | 55 | 0.921 ± 0.046 | 0.773 ± 0.086 | 1.000 ± 0.000 |
| tool_only | dn/gpt-5.4-mini | 13 | 2 | 0.167 ± 0.289 | 0.222 ± 0.385 | 0.833 ± 0.289 |
| tool_only | dn/openrouter/google/gemini-3.1-flash-lite | 235 | 5 | 0.733 ± 0.462 | 0.622 ± 0.432 | 1.000 ± 0.000 |
| tool_only | dn/openrouter/moonshotai/kimi-k2.5 | 68 | 3 | 0.667 ± 0.000 | 0.711 ± 0.077 | 1.000 ± 0.000 |
| tool_only | dn/openrouter/qwen/qwen3.6-plus | 135 | 3 | 0.556 ± 0.192 | 0.700 ± 0.173 | 0.889 ± 0.192 |
| tool_only_fold0 | dn/claude-sonnet-4-6 | 417 | 48 | 0.958 | 0.342 | 0.958 |
| tool_only_fold0 | dn/gpt-5.4-mini | 46 | 0 | 0.000 | 0.000 | 0.000 |
| tool_only_fold0 | dn/openrouter/google/gemini-3.1-flash-lite | 394 | 108 | 0.093 | 0.114 | 0.935 |
| tool_only_fold0 | dn/openrouter/moonshotai/kimi-k2.5 | 59 | 11 | 0.000 | 0.000 | 0.000 |
| tool_only_fold1 | dn/claude-sonnet-4-6 | 289 | 22 | 0.227 | 0.147 | 0.955 |
| tool_only_fold1 | dn/gpt-5.4-mini | 30 | 0 | 0.000 | 0.000 | 0.000 |
| tool_only_fold1 | dn/openrouter/google/gemini-3.1-flash-lite | 214 | 2 | 0.000 | 0.000 | 0.500 |
| tool_only_fold1 | dn/openrouter/moonshotai/kimi-k2.5 | 198 | 5 | 0.000 | 0.000 | 0.800 |
| tool_only_fold1 | dn/openrouter/qwen/qwen3.6-plus | 219 | 24 | 0.333 | 0.340 | 0.875 |
| tool_only_fold2 | dn/claude-sonnet-4-6 | 413 | 36 | 0.167 | 0.114 | 0.861 |
| tool_only_fold2 | dn/gpt-5.4-mini | 16 | 2 | 0.000 | 0.000 | 1.000 |
| tool_only_fold2 | dn/openrouter/google/gemini-3.1-flash-lite | 41 | 2 | 1.000 | 0.235 | 1.000 |
| tool_only_fold2 | dn/openrouter/moonshotai/kimi-k2.5 | 139 | 4 | 0.750 | 0.109 | 1.000 |
| tool_only_fold2 | dn/openrouter/qwen/qwen3.6-plus | 295 | 9 | 0.778 | 0.182 | 1.000 |
| tool_only_fold3 | dn/claude-sonnet-4-6 | 315 | 13 | 0.462 | 0.333 | 1.000 |
| tool_only_fold3 | dn/gpt-5.4-mini | 91 | 7 | 0.000 | 0.000 | 1.000 |
| tool_only_fold3 | dn/openrouter/google/gemini-3.1-flash-lite | 361 | 15 | 0.133 | 0.235 | 0.533 |
| tool_only_fold3 | dn/openrouter/moonshotai/kimi-k2.5 | 218 | 9 | 0.111 | 0.200 | 1.000 |
| tool_only_fold3 | dn/openrouter/qwen/qwen3.6-plus | 195 | 7 | 0.143 | 0.250 | 0.857 |
| tool_only_fold4 | dn/claude-sonnet-4-6 | 310 | 19 | 0.263 | 0.057 | 0.421 |
| tool_only_fold4 | dn/gpt-5.4-mini | 10 | 3 | 1.000 | 0.857 | 1.000 |
| tool_only_fold4 | dn/openrouter/google/gemini-3.1-flash-lite | 173 | 7 | 0.714 | 0.109 | 0.714 |
| tool_only_fold4 | dn/openrouter/moonshotai/kimi-k2.5 | 249 | 6 | 0.500 | 0.133 | 0.500 |
| tool_only_fold4 | dn/openrouter/qwen/qwen3.6-plus | 205 | 18 | 0.667 | 0.212 | 0.722 |
| tool_only_task_split | dn/claude-sonnet-4-6 | 308 | 33 | 0.404 ± 0.332 | 0.285 ± 0.212 | 0.788 ± 0.132 |
| tool_only_task_split | dn/gpt-5.4-mini | 27 | 5 | 0.333 ± 0.306 | 0.372 ± 0.323 | 0.733 ± 0.115 |
| tool_only_task_split | dn/openrouter/google/gemini-3.1-flash-lite | 14 | 1 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.667 ± 0.577 |
| tool_only_task_split | dn/openrouter/moonshotai/kimi-k2.5 | 87 | 3 | 0.222 ± 0.192 | 0.189 ± 0.201 | 0.667 ± 0.000 |
| tool_only_task_split | dn/openrouter/qwen/qwen3.6-plus | 278 | 12 | 0.583 ± 0.507 | 0.203 ± 0.200 | 0.861 ± 0.173 |

## Table 6: 5-Fold Task-Grouped Cross-Validation

| Model / Variant | Seed(s) | Pooled Calls | Pooled P | Pooled R | Pooled F1 | Pooled PR-AUC | Pooled Flag % | Fold F1 (mean±std) | Fold R (mean±std) | Fold 0 F1 | Fold 1 F1 | Fold 2 F1 | Fold 3 F1 | Fold 4 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| contract_tool | 0 | 4897 | 0.228 | 0.517 | 0.317 | 0.328 | 0.174 | 0.166 ± 0.167 | 0.311 ± 0.418 | 0.398 | 0.000 | 0.083 | 0.282 | 0.066 |
| tool_only | 0 | 4897 | 0.123 | 0.332 | 0.179 | 0.165 | 0.208 | 0.188 ± 0.054 | 0.329 ± 0.127 | 0.230 | 0.184 | 0.141 | 0.253 | 0.129 |
| request_tool | 0 | 4897 | 0.204 | 0.578 | 0.302 | 0.175 | 0.218 | 0.216 ± 0.167 | 0.417 ± 0.349 | 0.515 | 0.140 | 0.130 | 0.143 | 0.149 |
| ref:glm-5.2__intent_plus_calls__all_test | n/a (judge, temperature 0) | 4887 | 0.494 | 0.823 | 0.617 | 0.420 | 0.127 | 0.587 ± 0.129 | 0.824 ± 0.035 | 0.784 | 0.465 | 0.495 | 0.642 | 0.550 |
