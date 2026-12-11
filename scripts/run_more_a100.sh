#!/usr/bin/env bash
set -euo pipefail

# Additional A100 experiments:
#   [1] Learning curve: 25%, 50%, 75% of training tasks (seeds 0-2)
#   [2] Bigger backbones on the task split: ModernBERT-large and Qwen3-0.6B (seeds 0-2)
#   [3] 5-fold task-grouped cross-validation: contract_tool, tool_only, request_tool (seed 0)
#   [4] Aggregate CV results and rebuild final tables
#
# Usage (survives SSH disconnects):
#   tmux new -s more 'bash scripts/run_more_a100.sh 2>&1 | tee run_more.log'
#
# Resumable: finished runs (results/<run_id>/metrics.json) are skipped.

NTFY_TOPIC="${NTFY_TOPIC-tiny-guard-ams}"
START_TS=$(date +%s)
CURRENT_STEP="startup"

step() {
  CURRENT_STEP="$1"
  echo "=== $1 ==="
}

notify_end() {
  local code=$?
  [[ -z "$NTFY_TOPIC" ]] && return 0
  local mins=$(( ($(date +%s) - START_TS) / 60 ))
  local title prio msg
  if [[ $code -eq 0 ]]; then
    title="TinyGuard more runs finished"
    prio="default"
    msg="All steps done in ${mins} min. Rsync results/ and terminate the instance."
  else
    title="TinyGuard more runs FAILED"
    prio="high"
    msg="Exit ${code} during: ${CURRENT_STEP} (after ${mins} min). See run_more.log; rerun to resume."
  fi
  curl -s -m 15 -H "Title: ${title}" -H "Priority: ${prio}" -d "${msg}" \
    "https://ntfy.sh/${NTFY_TOPIC}" >/dev/null || true
}
trap notify_end EXIT

# Train (+ val calibration) and evaluate on test once; skip if already finished.
run_variant() {
  local cfg="$1" seed="$2"
  local stem run_dir
  stem=$(basename "$cfg" .yaml)
  run_dir="results/${stem}_seed${seed}"
  CURRENT_STEP="train/eval ${run_dir}"
  if [[ -f "$run_dir/metrics.json" ]]; then
    if uv run python -c 'import json, sys; d = json.load(open(sys.argv[1], encoding="utf-8")); assert isinstance(d, dict) and "operating_points" in d' "$run_dir/metrics.json" 2>/dev/null; then
      echo "--- skip $run_dir (already evaluated on test)"
      return 0
    fi
    if [[ -d "$run_dir/best_model" && -f "$run_dir/calibration.json" ]]; then
      echo "WARNING: $run_dir/metrics.json is invalid; re-evaluating existing checkpoint" >&2
      uv run tinyguard evaluate --run "$run_dir" --split test --force
      return 0
    fi
    echo "WARNING: $run_dir/metrics.json is invalid and checkpoint/calibration missing; retraining from scratch" >&2
    rm -f "$run_dir/metrics.json"
  fi
  uv run tinyguard train --config "$cfg" --seed "$seed"
  uv run tinyguard calibrate --run "$run_dir"
  uv run tinyguard evaluate --run "$run_dir" --split test
}

step "[0/4] Sync environment; rebuild data/splits/contracts only if missing"
uv sync --frozen
uv run tinyguard doctor
[[ -f data/scopejudge_calls.parquet ]] || uv run tinyguard build-data
if [[ ! -f data/splits/session.json || ! -f data/splits/task.json ]]; then
  uv run tinyguard make-splits --group both --seed 42
fi
[[ -f data/contracts/manual.json ]] || uv run tinyguard build-contracts --backend manual
[[ -f data/contracts/rule.json ]] || uv run tinyguard build-contracts --backend rule

step "[1/4] Learning curve: 25%, 50%, 75% of training tasks (seeds 0-2)"
for frac in 25 50 75; do
  for seed in 0 1 2; do
    run_variant "configs/lc/contract_tool_task_split_frac${frac}.yaml" "$seed"
  done
done

step "[2/4] Bigger backbones on task split (seeds 0-2)"
for seed in 0 1 2; do
  run_variant configs/modernbert_large_contract_tool_task_split.yaml "$seed"
done
for seed in 0 1 2; do
  run_variant configs/qwen3_contract_tool_task_split.yaml "$seed"
done

step "[3/4] 5-fold task-grouped cross-validation (seed 0)"
if [[ ! -f data/splits/task_fold0.json ]]; then
  uv run tinyguard make-task-folds
fi
for k in 0 1 2 3 4; do
  for variant in contract_tool tool_only request_tool; do
    run_variant "configs/cv/${variant}_fold${k}.yaml" 0
  done
done

step "[4/4] Aggregate CV and rebuild tables"
uv run tinyguard aggregate-cv
uv run tinyguard tables
