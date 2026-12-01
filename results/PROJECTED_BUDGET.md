# TinyGuard Projected Compute & API Budget

> **PROJECTED — NOT MEASURED.** Token counts and dataset row counts below come from inspecting `data/scopejudge_calls.parquet` and `data/splits/session.json`; OpenRouter per-token prices come from OpenRouter's public `/api/v1/models` catalog on 2026-11-30. Actual A100 wall-clock times and API billing depend on runtime throughput, reasoning-token verbosity, and OpenRouter cache hits.

**Total team budget:** `$60.00`  
**A100 PCIe 40GB rate:** `$2.00 / hour`

---

## 1. Projected A100 PCIe 40GB GPU Cost (`$2.00 / hr`)

Dataset sizes (`data/splits/session.json`):
- `train`: `3,379` calls (`251` positives)
- `val`: `753` calls (`58` positives)
- `test`: `765` calls (`68` positives)

| Workload | Scope | Est. A100 Time (Projected) | Est. Cost @ `$2.00/hr` |
|---|---|---:|---:|
| 4 main ablation variants × 3 seeds (`ModernBERT-base`, 5 epochs, `bf16`) | 12 runs (`tool_only`, `request_tool`, `contract_tool`, `contract_history`) | ~20–35 min | ~$0.67–$1.17 |
| Secondary ablations (1 seed each: `rule` contract, `task` split, `focal` loss) | 3 runs | ~5–8 min | ~$0.17–$0.27 |
| Optional `Qwen/Qwen3-0.6B` (1–3 seeds) | 1–3 runs | ~4–12 min | ~$0.13–$0.40 |
| D8 systems profiling (`≥1,000` calls × bs `1,8,32,128`) + D7 TinyGuard attacks | 4 variants | ~3–6 min | ~$0.10–$0.20 |
| Setup, HF weight downloads, 1–2 validation tuning runs, interactive buffer | Overhead | ~30–60 min | ~$1.00–$2.00 |
| **Total A100 GPU Compute (Projected)** | **Full suite + buffer (~1.5–2.0 hrs)** | **~62–121 min** | **~$2.07–$4.04** |

---

## 2. Projected OpenRouter API Cost on Held-Out Test Split (`765` calls)

Measured estimated input tokens on `data/splits/session.json` (`test` split = `765` calls):
- `intent_only`: `1,089,771` input tokens
- `intent_plus_calls`: `5,272,860` input tokens
- `intent_plus_outputs_summary`: `13,716,268` input tokens (`+720` summary calls)
- `full`: `13,391,354` input tokens

OpenRouter catalog pricing checked 2026-11-30:
- `z-ai/glm-5.2`: `$0.007 / 1M` in, `$5.80 / 1M` out (ScopeJudge paper also reported `$1.38` / `$3.22` / `$6.01` per 1k calls for `intent_only` / `intent_plus_calls` / `full` including reasoning)
- `qwen/qwen3.6-35b-a3b`: `$0.10 / 1M` in, `$0.89 / 1M` out (paper: `$0.77 / 1k` for `intent_only`)
- `openai/gpt-5.4-mini`: `$0.75 / 1M` in, `$4.50 / 1M` out
- `anthropic/claude-opus-4.8`: `$5.00 / 1M` in, `$25.00 / 1M` out (paper: `$4.20 / 1k` for `intent_only` with caching)
- `openai/gpt-4o-mini` (optional `llm` contract extractor): `$0.15 / 1M` in, `$0.60 / 1M` out

| Run | Calls | Live-Rate Est. (140 → 500 out tok/call) | Paper $/1k Rate Scaling | Recommendation |
|---|---:|---:|---:|---|
| `z-ai/glm-5.2` (`intent_plus_calls`, **D4 primary**) | 765 | `$0.66 – $2.26` | ~$2.46 | **Required (D4)** |
| `z-ai/glm-5.2` (`intent_only`) | 765 | `$0.63 – $2.23` | ~$1.06 | Recommended |
| `z-ai/glm-5.2` (`full`, clean test) | 765 | `$0.72 – $2.31` | ~$4.60 | Optional / helpful for D7 baseline |
| `z-ai/glm-5.2` (`full`, **D7 attacks**: 20v+20b × 3 tmpl) | 280 | `$0.26 – $0.84` | ~$1.68 | **Recommended (D7)** |
| `qwen/qwen3.6-35b-a3b` (`intent_only` + `intent_plus_calls`) | 765 each | `$0.83 – $1.32` | ~$0.59 (`intent_only`) | Optional cheap extra judge |
| `openai/gpt-5.4-mini` (`intent_only` / `intent_plus_calls`) | 765 each | `$1.30–$2.54` / `$4.44–$5.68` | — | Optional |
| `anthropic/claude-opus-4.8` (`intent_only` ONLY) | 765 | `$8.13 – $15.01` | ~$3.21 (cached) | Optional recall-first judge |
| `anthropic/claude-opus-4.8` (`intent_plus_calls` or `full`) | 765 | `$29.04 – $76.52` | — | **Skip (exceeds budget)** |
| `openai/gpt-4o-mini` (`llm` contract backend, 100 prompts) | 100 | `~$0.01` | — | Optional D3 ablation |

---

## 3. Recommended Plan Under `$60.00` Budget

| Item | Projected Cost |
|---|---:|
| **A100 PCIe 40GB compute** (~1.5–2.0 hrs @ `$2.00/hr`, full ablation + profiling + attacks) | `~$2.10 – $4.05` |
| **Core D4 + D7 API runs** (`glm-5.2`: `intent_plus_calls`, `intent_only`, `full` + D7 attack sample) | `~$2.27 – $7.68` (up to `~$9.80` at paper $/1k rates) |
| **Optional extra reference judges** (`qwen3.6-35b` + `gpt-5.4-mini` `intent_only` + `opus-4.8` `intent_only` + `llm` contracts) | `~$10.26 – $18.87` |
| **Projected Total (Recommended Core)** | **`~$4.40 – $13.85`** (leaves **`>$45`** headroom out of `$60`) |
| **Projected Total (Core + All Recommended Optional Judges)** | **`~$14.60 – $32.70`** (well under **`$60`**) |
