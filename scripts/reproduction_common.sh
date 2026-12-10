#!/usr/bin/env bash
# Shared setup for the A100 sweeps. Run from the repository root.
REPRO_ROOT="${1:?Usage: bash scripts/run_*_a100.sh reproductions/<name>}"
if [[ ! "$REPRO_ROOT" =~ ^reproductions/[A-Za-z0-9][A-Za-z0-9._-]*$ || -L reproductions || -L "$REPRO_ROOT" ]]; then
  echo "Use a dedicated output directory reproductions/<name> (without symlinks)." >&2
  exit 2
fi

uv sync --frozen
uv run --frozen tinyguard doctor
PARQUET="$REPRO_ROOT/dataset/calls.parquet"
if [[ ! -s "$PARQUET" || ! -s "$REPRO_ROOT/dataset/summary.json" ]]; then
  uv run --frozen tinyguard build-data --output "$PARQUET" --summary "$REPRO_ROOT/dataset/summary.json"
fi

run_variant() {
  uv run --frozen tinyguard reproduce --config "$1" --seed "$2" --out "$REPRO_ROOT" --parquet "$PARQUET"
}
