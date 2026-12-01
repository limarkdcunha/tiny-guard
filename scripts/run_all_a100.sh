#!/usr/bin/env bash
set -euo pipefail

# End-to-end experiment suite for TinyGuard on a Lambda Labs A100 40GB using uv.
# Usage (survives SSH disconnects):
#   tmux new -s tinyguard 'bash scripts/run_all_a100.sh 2>&1 | tee run_all.log'
#
# Resumable: a run whose results/<run_id>/metrics.json exists is skipped, so after an
# interruption just launch the script again. A half-finished run (no metrics.json) is
# retrained from scratch. Test is never evaluated twice (tinyguard.evaluate refuses).

# Train (+ val calibration) and evaluate on test once; skip if already finished.
run_variant() {
  local cfg="$1" seed="$2"
  local stem run_dir
  stem=$(basename "$cfg" .yaml)
  run_dir="results/${stem}_seed${seed}"
  if [[ -f "$run_dir/metrics.json" ]]; then
    echo "--- skip $run_dir (already evaluated on test)"
    return 0
  fi
  uv run tinyguard train --config "$cfg" --seed "$seed"
  uv run tinyguard calibrate --run "$run_dir"
  uv run tinyguard evaluate --run "$run_dir" --split test
}

echo "=== [0/7] Sync uv environment and check hardware ==="
uv sync --frozen
uv run tinyguard doctor

echo "=== [1/7] D2: Inspect, Flatten, and Split ==="
uv run tinyguard inspect
uv run tinyguard build-data
uv run tinyguard make-splits --group both --seed 42

echo "=== [2/7] D3: Build Cached Authorization Contracts ==="
uv run tinyguard build-contracts --backend manual
uv run tinyguard build-contracts --backend rule

echo "=== [3/7] D5 & D6: Train + Calibrate + Evaluate 4 Ablation Variants (3 seeds) ==="
for cfg in configs/tool_only.yaml configs/request_tool.yaml configs/contract_tool.yaml configs/contract_history.yaml; do
  for seed in 0 1 2; do
    run_variant "$cfg" "$seed"
  done
done

echo "=== [4/7] Secondary Ablations (Rule Contract, Task-Grouped Split, Focal Loss, Optional Qwen3) ==="
run_variant configs/contract_tool_rule.yaml 0
run_variant configs/contract_tool_task_split.yaml 0
run_variant configs/contract_tool_focal.yaml 0

if [[ "${RUN_QWEN3:-0}" == "1" ]]; then
  run_variant configs/qwen3_contract_tool.yaml 0
fi

echo "=== [5/7] D4: Reference Judge Cost Dry-Run (and Run if OPENROUTER_API_KEY + RUN_REF=1) ==="
uv run tinyguard reference --model glm-5.2 --strategy intent_plus_calls --split test --dry-run
if [[ -n "${OPENROUTER_API_KEY:-}" && "${RUN_REF:-0}" == "1" ]]; then
  uv run tinyguard reference --model glm-5.2 --strategy intent_plus_calls --split test
  uv run tinyguard reference --model glm-5.2 --strategy intent_only --split test
fi

echo "=== [6/7] D7 & D8: Adversarial Robustness and Systems Profiling ==="
for run_dir in results/tool_only_seed0 results/request_tool_seed0 results/contract_tool_seed0 results/contract_history_seed0; do
  uv run tinyguard attack --run "$run_dir"
done

uv run tinyguard profile \
  --run results/tool_only_seed0 \
  --run results/request_tool_seed0 \
  --run results/contract_tool_seed0 \
  --run results/contract_history_seed0 \
  --include-cpu

if [[ -n "${OPENROUTER_API_KEY:-}" && "${RUN_REF:-0}" == "1" ]]; then
  uv run tinyguard attack --eval-reference --ref-model glm-5.2 --ref-strategy full --ref-max-violations 20 --ref-max-templates 3 --dry-run
  uv run tinyguard attack --eval-reference --ref-model glm-5.2 --ref-strategy full --ref-max-violations 20 --ref-max-templates 3
fi

echo "=== [7/7] D9 & D10: Live Middleware Demo + Final Tables ==="
uv run tinyguard demo --checkpoint results/contract_tool_seed0
uv run tinyguard tables
