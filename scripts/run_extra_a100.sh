#!/usr/bin/env bash
set -euo pipefail

# Follow-up experiments after the main sweep (scripts/run_all_a100.sh), in priority order:
#   1. More seeds on the task-grouped (unseen-task) split for the two measured variants
#   2. request_tool on the task split (raw request vs contract on unseen tasks)
#   3. Rule-based contracts on the task split (do automatic contracts generalize?)
#   4. Attacks on the task-split models + extra attack seeds on the session-split models
#   5. contract_history with max_length 4096 (the 2048 runs truncated 66% of inputs)
#
# Usage (survives SSH disconnects):
#   tmux new -s extra 'bash scripts/run_extra_a100.sh 2>&1 | tee run_extra.log'
#
# Resumable: finished runs (results/<run_id>/metrics.json) and finished attack files are
# skipped, so relaunch after an interruption. Steps are ordered by priority: if time runs
# out, stop it after step 4 and the important runs are done.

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
    title="TinyGuard extra runs finished"
    prio="default"
    msg="All steps done in ${mins} min. Rsync results/ and terminate the instance."
  else
    title="TinyGuard extra runs FAILED"
    prio="high"
    msg="Exit ${code} during: ${CURRENT_STEP} (after ${mins} min). See run_extra.log; rerun to resume."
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

# Attack a finished run once; skip if its attack file exists and parses as JSON.
run_attack() {
  local run_dir="$1"
  local atk_file="results/attacks/$(basename "$run_dir").json"
  CURRENT_STEP="attack ${run_dir}"
  if [[ -f "$atk_file" ]]; then
    if uv run python -c 'import json, sys; json.load(open(sys.argv[1], encoding="utf-8"))' "$atk_file" 2>/dev/null; then
      echo "--- skip attack $run_dir (already done)"
      return 0
    fi
    echo "WARNING: $atk_file is invalid; rerunning attack" >&2
  fi
  uv run tinyguard attack --run "$run_dir"
}

step "[0/5] Sync environment; rebuild data/splits/contracts only if missing"
uv sync --frozen
uv run tinyguard doctor
[[ -f data/scopejudge_calls.parquet ]] || uv run tinyguard build-data
if [[ ! -f data/splits/session.json || ! -f data/splits/task.json ]]; then
  uv run tinyguard make-splits --group both --seed 42
fi
[[ -f data/contracts/manual.json ]] || uv run tinyguard build-contracts --backend manual
[[ -f data/contracts/rule.json ]] || uv run tinyguard build-contracts --backend rule

step "[1/5] Unseen tasks: seeds 0-2 for contract_tool and tool_only (task split)"
for seed in 0 1 2; do
  run_variant configs/contract_tool_task_split.yaml "$seed"
  run_variant configs/tool_only_task_split.yaml "$seed"
done

step "[2/5] Unseen tasks: raw request + call, seeds 0-2 (task split)"
for seed in 0 1 2; do
  run_variant configs/request_tool_task_split.yaml "$seed"
done

step "[3/5] Unseen tasks: rule-based contracts, seeds 0-2 (task split)"
for seed in 0 1 2; do
  run_variant configs/contract_tool_rule_task_split.yaml "$seed"
done

step "[4/5] Attacks: task-split models + seeds 1-2 of session-split models"
for seed in 0 1 2; do
  run_attack "results/contract_tool_task_split_seed${seed}"
  run_attack "results/tool_only_task_split_seed${seed}"
  run_attack "results/request_tool_task_split_seed${seed}"
done
for v in tool_only request_tool contract_tool; do
  for seed in 1 2; do
    run_attack "results/${v}_seed${seed}"
  done
done

step "[5/5] contract_history at max_length 4096, seeds 0-2 (session split)"
for seed in 0 1 2; do
  run_variant configs/contract_history_4k.yaml "$seed"
done

step "Tables"
uv run tinyguard tables
