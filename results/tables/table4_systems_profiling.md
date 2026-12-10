## Table 4: Systems Profiling (Latency, Throughput, Memory, Size, Cost)

| Run / Variant | Device | Params | Disk (MB) | Peak VRAM (MB) | Batch-1 p50 (ms) | Batch-1 p95 (ms) | Tput bs=1 (calls/s) | Tput bs=8 (calls/s) | Tput bs=32 (calls/s) | Tput bs=128 (calls/s) | GPU $/hr | Cost/1k bs=1 ($) | Cost/1k bs=32 ($) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| contract_history_seed0 (contract_history) | NVIDIA A100-SXM4-40GB | 149,606,402 | 574.1 | 8235.4 | 22.13 | 24.76 | 46.5 | 84.7 | 80.5 | 79.7 | 2.00 | 0.01220 | 0.006897 |
| contract_tool_seed0 (contract_tool) | NVIDIA A100-SXM4-40GB | 149,606,402 | 574.1 | 3965.8 | 22.24 | 28.78 | 43.8 | 267.6 | 312.5 | 258.9 | 2.00 | 0.01270 | 0.001778 |
| request_tool_seed0 (request_tool) | NVIDIA A100-SXM4-40GB | 149,606,402 | 574.1 | 3983.9 | 22.44 | 32.67 | 44.6 | 262.9 | 306.9 | 255.6 | 2.00 | 0.01296 | 0.001810 |
| tool_only_seed0 (tool_only) | NVIDIA A100-SXM4-40GB | 149,606,402 | 574.1 | 3971.4 | 17.77 | 19.68 | 51.9 | 285.6 | 372.5 | 291.2 | 2.00 | 0.00991 | 0.001491 |
