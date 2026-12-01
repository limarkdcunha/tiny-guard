#!/usr/bin/env python3
"""Generate and cache per-trajectory authorization contracts (D3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tinyguard.contract import (
    DEFAULT_CONTRACTS_DIR,
    DEFAULT_MANUAL_TEMPLATES_PATH,
    generate_contracts_for_rows,
)
from tinyguard.data import DEFAULT_PARQUET_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and cache authorization contracts per trajectory")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET_PATH)
    parser.add_argument(
        "--backend",
        choices=("manual", "rule", "llm"),
        default="manual",
    )
    parser.add_argument(
        "--templates",
        type=Path,
        default=DEFAULT_MANUAL_TEMPLATES_PATH,
    )
    parser.add_argument("--llm-model", default="openai/gpt-4o-mini")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_CONTRACTS_DIR)
    parser.add_argument("--force", action="store_true", help="Ignore existing cached contract file and rebuild.")
    parser.add_argument("--confirm-spend", action="store_true", help="Required if llm cost estimate > $5")
    args = parser.parse_args()

    df = pd.read_parquet(args.parquet)
    session_user_messages = (
        df.drop_duplicates(subset=["session_id"])
        .set_index("session_id")["user_message"]
        .to_dict()
    )
    out_path = args.out_dir / f"{args.backend}.json"
    existing = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.exists() and not args.force
        else None
    )

    if args.backend == "llm":
        unique_count = len(set(session_user_messages.values()))
        # Conservative estimate (~400 input + 150 output tokens per unique prompt)
        est_cost = unique_count * 0.0002
        print(f"Estimated LLM contract generation cost for {unique_count} prompts: ~${est_cost:.4f} (model={args.llm_model})")
        if est_cost > 5.0 and not args.confirm_spend:
            raise SystemExit("Estimated cost exceeds $5; pass --confirm-spend to proceed.")

    payload = generate_contracts_for_rows(
        {str(k): str(v) for k, v in session_user_messages.items()},
        backend=args.backend,
        templates_path=args.templates,
        llm_model=args.llm_model,
        existing_cache=existing,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Show compact summary + first sample contract
    first_sid = sorted(payload["contracts"])[0]
    print(
        json.dumps(
            {
                "output": str(out_path),
                "backend": payload["backend"],
                "total_trajectories": payload["total_trajectories"],
                "unique_prompts": payload["unique_prompts"],
                "cost_usd": payload["cost_usd"],
                "wall_time_sec": payload["wall_time_sec"],
            },
            indent=2,
        )
    )
    print(f"\nSample contract ({first_sid}):\n{payload['contracts'][first_sid]}")


if __name__ == "__main__":
    main()
