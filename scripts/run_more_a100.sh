#!/usr/bin/env bash
set -euo pipefail
source scripts/reproduction_common.sh "${1:-}"

for fold in 0 1 2 3 4; do
  for variant in contract_tool tool_only request_tool; do
    run_variant "configs/cv/${variant}_fold${fold}.yaml" 0
  done
done

if [[ "${RUN_LEARNING_CURVE:-0}" == "1" ]]; then
  for fraction in 25 50 75; do
    for seed in 0 1 2; do
      run_variant "configs/lc/contract_tool_task_split_frac${fraction}.yaml" "$seed"
    done
  done
fi

if [[ "${RUN_LARGE:-0}" == "1" ]]; then
  for seed in 0 1 2; do
    run_variant configs/modernbert_large_contract_tool_task_split.yaml "$seed"
  done
fi

# The historical Qwen3 run ran out of GPU memory. Run it last when explicitly selected.
uv run --frozen tinyguard aggregate-cv --results-dir "$REPRO_ROOT" --parquet "$PARQUET"
uv run --frozen tinyguard tables --results-dir "$REPRO_ROOT" --out-dir "$REPRO_ROOT/tables"
if [[ "${RUN_QWEN3:-0}" == "1" ]]; then
  run_variant configs/qwen3_contract_tool.yaml 0
  for seed in 0 1 2; do
    run_variant configs/qwen3_contract_tool_task_split.yaml "$seed"
  done
fi
