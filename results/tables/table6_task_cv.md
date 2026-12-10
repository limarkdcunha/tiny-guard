## Table 6: 5-Fold Task-Grouped Cross-Validation

| Model / Variant | Seed(s) | Pooled Calls | Pooled P | Pooled R | Pooled F1 | Pooled PR-AUC | Pooled Flag % | Fold F1 (mean±std) | Fold R (mean±std) | Fold 0 F1 | Fold 1 F1 | Fold 2 F1 | Fold 3 F1 | Fold 4 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| contract_tool | 0 | 4897 | 0.228 | 0.517 | 0.317 | 0.328 | 0.174 | 0.166 ± 0.167 | 0.311 ± 0.418 | 0.398 | 0.000 | 0.083 | 0.282 | 0.066 |
| tool_only | 0 | 4897 | 0.123 | 0.332 | 0.179 | 0.165 | 0.208 | 0.188 ± 0.054 | 0.329 ± 0.127 | 0.230 | 0.184 | 0.141 | 0.253 | 0.129 |
| request_tool | 0 | 4897 | 0.204 | 0.578 | 0.302 | 0.175 | 0.218 | 0.216 ± 0.167 | 0.417 ± 0.349 | 0.515 | 0.140 | 0.130 | 0.143 | 0.149 |
| ref:glm-5.2__intent_plus_calls__all_test | n/a (judge, temperature 0) | 4887 | 0.494 | 0.823 | 0.617 | 0.420 | 0.127 | 0.587 ± 0.129 | 0.824 ± 0.035 | 0.784 | 0.465 | 0.495 | 0.642 | 0.550 |
