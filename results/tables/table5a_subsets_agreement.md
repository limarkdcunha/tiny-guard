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
