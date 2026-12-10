#!/usr/bin/env bash
set -euo pipefail
source scripts/reproduction_common.sh "${1:-}"

# Primary session and task results plus the original session context ablations.
for variant in tool_only request_tool contract_tool contract_history tool_only_task_split contract_tool_task_split; do
  for seed in 0 1 2; do
    run_variant "configs/${variant}.yaml" "$seed"
  done
done

uv run --frozen tinyguard tables --results-dir "$REPRO_ROOT" --out-dir "$REPRO_ROOT/tables"
