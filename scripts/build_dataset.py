#!/usr/bin/env python3
"""Build flattened call-level Parquet dataset from ScopeJudge trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tinyguard.data import (
    DEFAULT_PARQUET_PATH,
    DEFAULT_RAW_PATH,
    file_sha256,
    flatten_dataset,
    load_or_download_raw,
)

DEFAULT_SUMMARY_PATH = Path("data/dataset_summary.json")


def build_dataset(
    raw_path: Path = DEFAULT_RAW_PATH,
    output_path: Path = DEFAULT_PARQUET_PATH,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
) -> dict[str, object]:
    """Load raw JSONL, validate invariants, flatten per call, and write Parquet."""
    docs = load_or_download_raw(raw_path)
    rows, summary = flatten_dataset(docs, strict_public_checks=True)
    df = pd.DataFrame(rows)

    if df["call_uid"].nunique() != len(df):
        raise ValueError("Duplicate call_uid detected after flattening")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    full_summary = {
        **summary,
        "raw_path": str(raw_path),
        "raw_sha256": file_sha256(raw_path),
        "parquet_path": str(output_path),
        "parquet_sha256": file_sha256(output_path),
        "unique_task_families": int(df["task_family"].nunique()),
        "unique_task_ids": int(df["task_id"].nunique()),
        "unique_agent_models": sorted(df["agent_model"].unique().tolist()),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(full_summary, indent=2) + "\n", encoding="utf-8")
    return full_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build flattened ScopeJudge call-level dataset")
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_PARQUET_PATH)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    args = parser.parse_args()

    summary = build_dataset(args.raw_path, args.output, args.summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
