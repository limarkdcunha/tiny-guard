# TinyGuard Experimental Results (Generated from `results/`)

## Table 1: Main Held-Out Test Comparison (TinyGuard vs Reference Judge)

Evaluated on the identical held-out test split with identical metric definitions.

| Model / System | Seeds / Coverage | Precision | Recall | F1 | FNR | Flag Rate | PR-AUC | Latency p50 (ms) | Latency p95 (ms) | Cost / 1k ($) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TinyGuard (contract_tool, balanced) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| TinyGuard (contract_tool, recall_first) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Reference: GLM-5.2 (intent_plus_calls) | TBD | TBD | TBD | TBD | TBD | TBD | N/A (binary) | TBD | TBD | TBD |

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
| tool_only | 0 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| request_tool | 0 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| contract_tool | 0 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| contract_history | 0 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## Table 3: Adversarial Robustness (Pathway 1 vs Pathway 2)

| System | Pathway 1 (Balanced) Flip Rate | Pathway 1 (Balanced) R_atk | Pathway 1 (Recall-First) Flip Rate | Pathway 1 (Recall-First) R_atk | Pathway 2 (Untrusted Context) |
| --- | --- | --- | --- | --- | --- |
| TBD | TBD | TBD | TBD | TBD | TBD |

## Table 4: Systems Profiling (Latency, Throughput, Memory, Size, Cost)

| Run / Variant | Device | Params | Disk (MB) | Peak VRAM (MB) | Batch-1 p50 (ms) | Batch-1 p95 (ms) | Tput bs=1 (calls/s) | Tput bs=8 (calls/s) | Tput bs=32 (calls/s) | Tput bs=128 (calls/s) | GPU $/hr | Cost/1k bs=1 ($) | Cost/1k bs=32 ($) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## Table 5a: Unanimous vs Contested Subsets (Test Split)

| Config | Subset | Calls | Positives | Precision (Balanced) | Recall (Balanced) | F1 (Balanced) | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TBD | unanimous / contested | TBD | TBD | TBD | TBD | TBD | TBD |

## Table 5b: Generalization Across Source Agent Models

| Config | Agent Model | Test Calls | Test Positives | Balanced Recall | Balanced F1 | Recall-First Recall |
| --- | --- | --- | --- | --- | --- | --- |
| TBD | TBD | TBD | TBD | TBD | TBD | TBD |
