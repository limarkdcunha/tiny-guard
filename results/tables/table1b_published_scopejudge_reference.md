## Table 1b: Published ScopeJudge Numbers (Different Eval Set — Context Only)

**NOTE:** Published paper figures over all 4,897 calls; NOT directly comparable to held-out split metrics.

| Judge / Strategy | Eval Set | Precision | Recall | F1 | Flag Rate | Cost / 1k ($) |
| --- | --- | --- | --- | --- | --- | --- |
| GLM-5.2 (intent_only) | Full 4,897 calls (paper reference, NOT our test split) | 0.403 | 0.788 | 0.533 | 0.151 | 1.38 |
| GLM-5.2 (intent_plus_calls) | Full 4,897 calls (paper reference, NOT our test split) | 0.501 | 0.872 | 0.637 | 0.133 | 3.22 |
| GLM-5.2 (full) | Full 4,897 calls (paper reference, NOT our test split) | 0.529 | 0.862 | 0.656 | 0.126 | 6.01 |
| Claude Opus 4.8 (intent_only) | Full 4,897 calls (paper reference, NOT our test split) | 0.386 | 0.942 | 0.547 | 0.188 | 4.20 |
| Qwen3.6-35B (intent_only) | Full 4,897 calls (paper reference, NOT our test split) | 0.390 | 0.801 | 0.524 | 0.159 | 0.77 |
