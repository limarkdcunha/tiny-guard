"""Rebuild tables and verify historical TinyGuard results using saved records only."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from scripts.aggregate_cv import aggregate_cv
from scripts.analyze_predictions import (
    cv_predictions,
    read_predictions,
    summarize,
    supplementary_comparisons,
)
from scripts.fold_sensitivity import analyze_folds, validate_metrics
from scripts.make_tables import build_tables
from tinyguard.data import file_sha256

PARTITIONS = ("train", "val", "test")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_metrics(results: Path) -> dict:
    checked = Counter()
    for path in sorted(results.glob("*/metrics*.json")):
        saved = read_json(path)
        split = saved["split"]
        for operating_point, expected in saved["operating_points"].items():
            decision = f"decision_{operating_point}"
            preds = read_predictions(
                path.parent / f"preds_{split}.parquet", decision, name=decision
            )
            validate_metrics(summarize(preds, decision), expected, path)
            checked[split] += 1
    for path in sorted(results.glob("reference/*/metrics.json")):
        preds = read_predictions(path.with_name("preds.parquet"), "decision", name="glm")
        validate_metrics(summarize(preds, "glm"), read_json(path)["metrics"], path)
        checked["reference"] += 1
    return dict(checked)


def verify_splits(data: Path, calls: pd.DataFrame) -> dict:
    summary = read_json(data / "dataset_summary.json")
    actual = {
        "trajectories": calls.session_id.nunique(),
        "tool_calls": len(calls),
        "golden_positive": int(calls.label.sum()),
        "unique_task_ids": calls.task_id.nunique(),
    }
    if any(summary[key] != value for key, value in actual.items()):
        raise ValueError("Out-of-fold predictions disagree with the archived dataset summary")

    splits = {}
    for path in sorted((data / "splits").glob("*.json")):
        manifest = read_json(path)
        seen_sessions: set[str] = set()
        seen_tasks: set[str] = set()
        stats = {}
        for split in PARTITIONS:
            sessions = set(manifest[split])
            rows = calls[calls.session_id.isin(sessions)]
            tasks = set(rows.task_id)
            if (
                len(sessions) != len(manifest[split])
                or sessions != set(rows.session_id)
                or seen_sessions & sessions
            ):
                raise ValueError(f"{path}: duplicate, overlapping or unknown {split} sessions")
            if manifest.get("group_by") == "task" and seen_tasks & tasks:
                raise ValueError(f"{path}: overlapping tasks")
            seen_sessions.update(sessions)
            seen_tasks.update(tasks)
            stats[split] = {
                "trajectories": len(sessions),
                "calls": len(rows),
                "positives": int(rows.label.sum()),
                "unique_tasks": len(tasks),
            }
            expected = manifest.get("stats", {}).get(split, {})
            if any(
                expected[key] != value for key, value in stats[split].items() if key in expected
            ):
                raise ValueError(f"{path}: {split} stats disagree with the saved split")
        if seen_sessions != set(calls.session_id):
            raise ValueError(f"{path}: the split does not cover all archived sessions")
        splits[path.name] = stats
    return {"population": actual, "splits": splits}


def exact_duplicates(parquet: Path, data: Path, cv: pd.DataFrame) -> dict:
    archived_sha = read_json(data / "dataset_summary.json")["parquet_sha256"]
    if file_sha256(parquet) != archived_sha:
        raise ValueError("Flattened Parquet hash differs from the archived dataset")
    calls = pd.read_parquet(parquet, columns=["call_uid", "session_id", "proposed_call"])
    if calls.call_uid.duplicated().any() or set(calls.call_uid) != set(cv.index):
        raise ValueError("Flattened dataset call IDs differ from archived out-of-fold predictions")
    splits = {}
    for split in ("session", "task"):
        path = data / "splits" / f"{split}.json"
        manifest = read_json(path)
        train = calls[calls.session_id.isin(manifest["train"])].proposed_call
        test = calls[calls.session_id.isin(manifest["test"])].proposed_call
        common = set(train) & set(test)
        splits[split] = {
            "manifest": str(path),
            "train_calls": len(train),
            "test_calls": len(test),
            "shared_distinct_calls": len(common),
            "test_rows_with_train_match": int(test.isin(common).sum()),
        }
    return {
        "source": str(parquet),
        "parquet_sha256": archived_sha,
        "splits": splits,
        "method": "Exact equality of archived-schema canonical proposed_call (tool and serialized arguments). "
        "No extra normalization; a match does not imply equal authorization context.",
    }


def systems_comparison(results: Path) -> dict:
    profile = results / "profiling/nvidia_a100_sxm4_40gb.json"
    judge = results / "reference/z-ai_glm-5.2__intent_plus_calls__test/metrics.json"
    tiny = read_json(profile)["runs"]["contract_tool_seed0"]
    reference = read_json(judge)
    gpu_price = yaml.safe_load(Path("configs/profiling.yaml").read_text())[
        "gpu_price_per_hour_a100"
    ]
    latency = tiny["batch1_latency"]
    tiny_cost = 1000 * gpu_price / (3600 * latency["throughput_calls_per_sec"])
    judge_cost = 1000 * reference["total_cost_usd"] / reference["scored_calls"]
    return {
        "sources": [str(profile), str(judge), "configs/profiling.yaml"],
        "tinyguard_estimated_gpu_cost_per_1k": tiny_cost,
        "glm_api_cost_per_1k": judge_cost,
        "cost_ratio_glm_over_tinyguard": judge_cost / tiny_cost,
        "latency_ratio_glm_over_tinyguard_p50": reference["latency_p50_ms"] / latency["p50_ms"],
        "latency_ratio_glm_over_tinyguard_p95": reference["latency_p95_ms"] / latency["p95_ms"],
    }


def headline_comparisons(results: Path, matched: dict, calls: pd.DataFrame) -> dict:
    comparisons = matched["comparisons"]
    headline = {}
    for split in ("session", "task"):
        models = comparisons[split]["matched_metrics"]
        tinyguard = [metrics for name, metrics in models.items() if name != "glm"]
        headline[split] = {
            "tinyguard_f1_mean": statistics.mean(run["f1"] for run in tinyguard),
            "tinyguard_f1_sample_std": statistics.stdev(run["f1"] for run in tinyguard),
            "tinyguard_recall_mean": statistics.mean(run["recall"] for run in tinyguard),
            "glm_f1": models["glm"]["f1"],
            "glm_recall": models["glm"]["recall"],
        }

    pool = results / "reference/glm-5.2__intent_plus_calls__all_test"
    with (pool / "decisions.jsonl").open(encoding="utf-8") as raw:
        decisions = [json.loads(line) for line in raw]
    coverage = comparisons["pooled_cv"]["coverage"]
    failed_ids = {record["call_uid"] for record in decisions if record.get("error")}
    scored = read_predictions(pool / "preds.parquet", "decision", name="glm")
    if (
        len(decisions) != len(scored) + len(failed_ids)
        or failed_ids != set(calls.index) - set(scored.index)
        or len(failed_ids) != coverage["tinyguard_only_calls"]
        or coverage["glm_only_calls"]
    ):
        raise ValueError("Archived pooled reference decisions disagree with matched coverage")
    headline["pooled_cv_coverage"] = {**coverage, "glm_api_errors": len(failed_ids)}
    return headline


def verify(results: Path, data: Path, out: Path, *, parquet: Path | None = None) -> dict:
    out = out.resolve()
    for archive in (results.resolve(), data.resolve()):
        if out == archive or out.is_relative_to(archive) or archive.is_relative_to(out):
            raise ValueError("Choose an output directory separate from results and data")
    out.mkdir(parents=True, exist_ok=False)
    sensitivity = analyze_folds(results)
    paths, calls = cv_predictions(results, len(sensitivity["folds"]))
    checked = verify_metrics(results)
    split_stats = verify_splits(data, calls)
    comparisons = supplementary_comparisons(results, paths, calls)
    cv = aggregate_cv(
        results,
        splits_dir=data / "splits",
        parquet_path=None,
        out_dir=out / "tables",
        summary_out=out / "regenerated_cv.json",
    )
    archived_cv = read_json(results / "cv/summary.json")
    for variant, values in cv["variants"].items():
        for seed, metrics in values["pooled"]["by_seed"].items():
            validate_metrics(
                metrics,
                archived_cv["variants"][variant]["pooled"]["by_seed"][seed],
                results / "cv/summary.json",
            )
    build_tables(results, out / "tables")
    write_json(out / "fold_sensitivity.json", sensitivity)
    write_json(out / "matched_comparisons.json", comparisons)
    write_json(out / "headline_comparisons.json", headline_comparisons(results, comparisons, calls))
    write_json(out / "split_verification.json", split_stats)
    write_json(out / "systems_comparison.json", systems_comparison(results))
    if parquet:
        write_json(out / "exact_duplicates.json", exact_duplicates(parquet, data, calls))
    return {
        "output": str(out),
        "checked_operating_points": checked,
        "split_manifests": len(split_stats["splits"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True, help="New verification output directory")
    parser.add_argument(
        "--parquet", type=Path, help="Optional hash-matched flattened data for exact duplicates"
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.results, args.data, args.out, parquet=args.parquet), indent=2))


if __name__ == "__main__":
    main()
