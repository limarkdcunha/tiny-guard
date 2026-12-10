## Table 1: Main Held-Out Test Comparison (TinyGuard vs Reference Judge)

Evaluated on the identical held-out test split (`session.json`) with identical metric definitions.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC | Latency p50 (ms) | Latency p95 (ms) | Cost / 1k ($) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool, balanced) | 3 seed(s) | 0.613 ± 0.038 | 0.848 ± 0.061 | 0.710 ± 0.036 | 0.152 ± 0.061 | 0.123 ± 0.011 | 0.820 ± 0.048 | 22.24 | 28.78 | 0.01270 |
| TinyGuard (contract_tool, recall_first) | 3 seed(s) | 0.117 ± 0.014 | 0.995 ± 0.008 | 0.208 ± 0.022 | 0.005 ± 0.008 | 0.766 ± 0.087 | 0.820 ± 0.048 | 22.24 | 28.78 | 0.01270 |
| Reference: z-ai/glm-5.2 (intent_plus_calls) | 765/765 (100.0%) | 0.570 | 0.779 | 0.658 | 0.221 | 0.122 | N/A (binary) | 1475.0 | 4283.6 | 1.607 |
