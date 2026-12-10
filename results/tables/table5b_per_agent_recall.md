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
