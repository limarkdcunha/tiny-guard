"""Supplementary analyses of archived binary tool-call decisions."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

COUNTS = ("tp", "fp", "tn", "fn")
IDENTITY = ("call_uid", "session_id", "task_id", "label")
SEED = 42
RESAMPLES = 10_000


def from_counts(tp: int, fp: int, tn: int, fn: int) -> dict:
    def ratio(num: int, denom: int) -> float | None:
        return num / denom if denom else None

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n_calls": tp + fp + tn + fn,
        "n_positives": tp + fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "fnr": ratio(fn, tp + fn),
    }


def sum_counts(records: Iterable[dict]) -> dict:
    records = list(records)
    return from_counts(*(sum(entry[key] for entry in records) for key in COUNTS))


def summarize(df: pd.DataFrame, decision: str) -> dict:
    actual = df.label.eq(1)
    predicted = df[decision].eq(1)
    return from_counts(
        int((actual & predicted).sum()),
        int((~actual & predicted).sum()),
        int((~actual & ~predicted).sum()),
        int((actual & ~predicted).sum()),
    )


def read_predictions(path: Path, decision: str, *, name: str) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=[*IDENTITY, decision])
    if df.isna().any().any() or df.call_uid.duplicated().any():
        raise ValueError(f"{path}: missing values or duplicate call_uid")
    if not df[["label", decision]].isin([0, 1]).all().all():
        raise ValueError(f"{path}: nonbinary label or decision")
    return df.set_index("call_uid").sort_index().rename(columns={decision: name})


def align(left: pd.DataFrame, right: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    ids = left.index.intersection(right.index, sort=True)
    if ids.empty:
        raise ValueError("Prediction records have no matching call_uid")
    identity = list(IDENTITY[1:])
    if not left.loc[ids, identity].eq(right.loc[ids, identity]).all().all():
        raise ValueError("Matched calls disagree on label, task or trajectory")
    left_only = left.loc[left.index.difference(ids), "label"]
    right_only = right.loc[right.index.difference(ids), "label"]
    return left.loc[ids].join(right.loc[ids].drop(columns=identity)), {
        "matched_calls": len(ids),
        "matched_positives": int(left.loc[ids, "label"].sum()),
        "tinyguard_only_calls": len(left_only),
        "tinyguard_only_positives": int(left_only.sum()),
        "glm_only_calls": len(right_only),
        "glm_only_positives": int(right_only.sum()),
    }


def by_task(df: pd.DataFrame, models: list[str]) -> dict:
    tasks = {
        str(task): {model: summarize(rows, model) for model in models}
        for task, rows in df.groupby("task_id", sort=True)
    }
    macro: dict = {}
    for model in models:
        positive_tasks = [stats[model] for stats in tasks.values() if stats[model]["n_positives"]]
        macro[model] = {}
        for key in ("precision", "recall", "f1"):
            values = [stats[key] for stats in positive_tasks if stats[key] is not None]
            macro[model][key] = {
                "mean": float(np.mean(values)) if values else None,
                "tasks": len(values),
            }
    return {"by_task": tasks, "macro_over_positive_tasks_with_defined_metric": macro}


def paired_bootstrap(
    df: pd.DataFrame, models: list[str], *, seed: int = SEED, n: int = RESAMPLES
) -> dict:
    groups = list(df.groupby("session_id", sort=True))
    models_with_judge = [*models, "glm"]
    counts = np.array(
        [
            [
                [summary[key] for key in COUNTS]
                for summary in (summarize(group, model) for model in models_with_judge)
            ]
            for _, group in groups
        ]
    )
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=n)
    pooled = np.einsum("rg,gmc->rmc", weights, counts)
    tp, fp, _, fn = pooled.transpose(2, 0, 1)
    valid = (tp[:, 0] + fn[:, 0]) > 0
    # With at least one true violation the F1 denominator is positive for every model.
    f1 = (2 * tp[valid]) / (2 * tp[valid] + fp[valid] + fn[valid])
    differences = f1[:, :-1] - f1[:, [-1]]
    point = np.array([summarize(df, model)["f1"] for model in models_with_judge], dtype=float)
    point_diff = point[:-1] - point[-1]

    def interval(values: np.ndarray, estimate: float) -> dict:
        return {
            "observed_difference": float(estimate) if np.isfinite(estimate) else None,
            "percentile_ci_95": np.quantile(values, [0.025, 0.975]).tolist()
            if len(values)
            else None,
        }

    return {
        "seed": seed,
        "requested_resamples": n,
        "used_resamples": int(valid.sum()),
        "trajectory_count": len(groups),
        "group_key": "session_id",
        "dropped_resamples": "Samples with zero violations in the ground-truth labels",
        "per_seed": {
            model: interval(differences[:, i], point_diff[i]) for i, model in enumerate(models)
        },
        "mean_seed_difference": interval(differences.mean(axis=1), point_diff.mean()),
    }


def cv_predictions(results: Path, n_folds: int) -> tuple[list[Path], pd.DataFrame]:
    paths = [
        results / f"contract_tool_fold{fold}_seed0/preds_test.parquet" for fold in range(n_folds)
    ]
    pooled = pd.concat(
        [read_predictions(path, "decision_balanced", name="tinyguard_seed0") for path in paths]
    )
    if pooled.index.has_duplicates:
        raise ValueError("CV test folds contain duplicate call_uid")
    return paths, pooled.sort_index()


def supplementary_comparisons(results: Path, cv_paths: list[Path], cv: pd.DataFrame) -> dict:
    comparisons = {}
    splits = {
        "session": ("contract_tool", "z-ai_glm-5.2__intent_plus_calls__test"),
        "task": ("contract_tool_task_split", "glm-5.2__intent_plus_calls__task_test"),
        "pooled_cv": (None, "glm-5.2__intent_plus_calls__all_test"),
    }
    for split, (prefix, reference) in splits.items():
        glm = results / "reference" / reference / "preds.parquet"
        if prefix is None:
            paths, tg, models = cv_paths, cv, ["tinyguard_seed0"]
        else:
            paths = [results / f"{prefix}_seed{seed}/preds_test.parquet" for seed in range(3)]
            models = [f"tinyguard_seed{seed}" for seed in range(len(paths))]
            seed_frames = [
                read_predictions(path, "decision_balanced", name=model)
                for path, model in zip(paths, models, strict=True)
            ]
            tg = seed_frames[0]
            for seed_frame in seed_frames[1:]:
                tg, coverage = align(tg, seed_frame)
                if coverage["tinyguard_only_calls"] or coverage["glm_only_calls"]:
                    raise ValueError(f"{split}: TinyGuard seeds cover different call IDs")
        df, coverage = align(tg, read_predictions(glm, "decision", name="glm"))
        system_names = [*models, "glm"]
        comparison = {
            "sources": [str(path) for path in [*paths, glm]],
            "coverage": coverage,
            "matched_metrics": {model: summarize(df, model) for model in system_names},
            **by_task(df, system_names),
        }
        if prefix is not None:
            if coverage["tinyguard_only_calls"] or coverage["glm_only_calls"]:
                raise ValueError(f"{split}: held-out judge and TinyGuard coverage differs")
            comparison["paired_trajectory_bootstrap"] = paired_bootstrap(df, models)
        if split == "session":
            dominant = df.groupby("session_id").label.sum().idxmax()
            is_dominant = df.session_id.eq(dominant)
            comparison["dominant_trajectory"] = {
                "session_id": dominant,
                "only": {model: summarize(df[is_dominant], model) for model in system_names},
                "excluded": {model: summarize(df[~is_dominant], model) for model in system_names},
            }
        comparisons[split] = comparison
    return {
        "join_key": "call_uid",
        "agreement_checks": ["session_id", "task_id", "label"],
        "method": "Archived balanced TinyGuard decisions and binary judge decisions; violation is positive. "
        "Confusion counts pooled over calls; zero-denominator metrics are null. "
        "Macro over tasks with at least one violation, omitting undefined metrics separately. "
        "Bootstrap pairs all predictions within each resampled trajectory, holds training seeds fixed, "
        "and averages their F1 differences within each draw.",
        "comparisons": comparisons,
    }
