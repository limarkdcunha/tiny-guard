#!/usr/bin/env bash
set -euo pipefail
source scripts/reproduction_common.sh "${1:-}"

# Follow-up task-split ablations and longer session history.
run_variant configs/contract_tool_rule.yaml 0
run_variant configs/contract_tool_focal.yaml 0
for variant in request_tool_task_split contract_tool_rule_task_split contract_history_4k; do
  for seed in 0 1 2; do
    run_variant "configs/${variant}.yaml" "$seed"
  done
done

uv run --frozen tinyguard tables --results-dir "$REPRO_ROOT" --out-dir "$REPRO_ROOT/tables"
