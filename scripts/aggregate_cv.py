#!/usr/bin/env python3
"""Aggregate 5-fold task-grouped cross-validation results and reference judge baseline."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.make_tables import _df_to_markdown
from tinyguard.metrics import compute_binary_metrics

CV_VARIANTS = ("contract_tool", "tool_only", "request_tool")
METRIC_KEYS = ("precision", "recall", "f1", "pr_auc", "flag_rate")


def _fmt(val: Any, fmt_spec: str = ".3f") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "TBD"
    if isinstance(val, str):
        return val
    return format(val, fmt_spec)


def _fmt_mean_std(vals: list[float], fmt_spec: str = ".3f") -> str:
    if not vals:
        return "TBD"
    if len(vals) == 1:
        return format(vals[0], fmt_spec)
    return f"{np.mean(vals):{fmt_spec}} ± {np.std(vals, ddof=1):{fmt_spec}}"


def _load_preds_df(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "decision_balanced" in df.columns:
        df = df.assign(_pred=df["decision_balanced"].astype(int))
    elif "decision" in df.columns:
        df = df.assign(_pred=df["decision"].astype(int))
    else:
        raise KeyError(f"Expected 'decision_balanced' or 'decision' column in {path}")
    return df


def _discover_cv_runs(results_dir: Path, variants: tuple[str, ...]) -> dict[str, dict[int, dict[int, Path]]]:
    """Return mapping: variant -> seed -> fold -> preds_test.parquet path."""
    found: dict[str, dict[int, dict[int, Path]]] = {v: {} for v in variants}
    if not results_dir.exists():
        return found
    pattern = re.compile(r"^(.+)_fold(\d+)_seed(\d+)$")
    for sub in sorted(results_dir.iterdir()):
        if not sub.is_dir():
            continue
        m = pattern.match(sub.name)
        if not m:
            continue
        variant, fold_str, seed_str = m.group(1), m.group(2), m.group(3)
        if variant not in found:
            continue
        preds_path = sub / "preds_test.parquet"
        if not preds_path.exists():
            continue
        fold = int(fold_str)
        seed = int(seed_str)
        found[variant].setdefault(seed, {})[fold] = preds_path
    return found


def _find_all_split_reference_runs(ref_dir: Path) -> list[tuple[str, Path]]:
    """Find reference judge runs evaluated on data/splits/all.json."""
    matches: list[tuple[str, Path]] = []
    if not ref_dir.exists():
        return matches
    for sub in sorted(ref_dir.iterdir()):
        if not sub.is_dir():
            continue
        meta_path = sub / "meta.json"
        preds_path = sub / "preds.parquet"
        if not (meta_path.exists() and preds_path.exists()):
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        split_file = str(meta.get("split_file", ""))
        if Path(split_file).name == "all.json":
            matches.append((sub.name, preds_path))
    return matches


def _fold_call_uids_from_splits(splits_dir: Path, n_folds: int, parquet_path: Path | None) -> dict[int, set[str]]:
    """Fallback call_uid lookup per fold using split JSON + parquet if model preds are missing."""
    if parquet_path is None or not parquet_path.exists():
        return {}
    df: pd.DataFrame | None = None
    out: dict[int, set[str]] = {}
    for k in range(n_folds):
        spath = splits_dir / f"task_fold{k}.json"
        if not spath.exists():
            continue
        if df is None:
            df = pd.read_parquet(parquet_path, columns=["call_uid", "session_id"])
        test_sessions = set(json.loads(spath.read_text(encoding="utf-8")).get("test", []))
        out[k] = set(df[df["session_id"].isin(test_sessions)]["call_uid"].astype(str))
    return out


def aggregate_cv(
    results_dir: Path = Path("results"),
    *,
    splits_dir: Path = Path("data/splits"),
    parquet_path: Path | None = Path("data/scopejudge_calls.parquet"),
    out_dir: Path | None = None,
    n_folds: int = 5,
    summary_out: Path | None = None,
    variants: tuple[str, ...] = CV_VARIANTS,
) -> dict[str, Any]:
    """Compute per-fold, fold mean±std, and pooled CV metrics plus reference judge comparison."""
    tables_dir = out_dir or (results_dir / "tables")
    summary_path = summary_out or (results_dir / "cv/summary.json")
    tables_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    discovered = _discover_cv_runs(results_dir, variants)
    fold_call_uids: dict[int, set[str]] = {}

    variant_summaries: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []

    for variant in variants:
        seeds_map = discovered.get(variant, {})
        per_fold_all_seeds: dict[int, list[dict[str, Any]]] = {k: [] for k in range(n_folds)}
        pooled_by_seed: dict[int, dict[str, Any]] = {}

        for seed, fold_map in sorted(seeds_map.items()):
            seed_dfs: list[pd.DataFrame] = []
            for k in range(n_folds):
                if k not in fold_map:
                    continue
                fdf = _load_preds_df(fold_map[k])
                if "call_uid" in fdf.columns:
                    fold_call_uids.setdefault(k, set()).update(fdf["call_uid"].astype(str))
                m = compute_binary_metrics(
                    fdf["label"].to_numpy(dtype=int),
                    fdf["score"].to_numpy(dtype=float),
                    fdf["_pred"].to_numpy(dtype=int),
                )
                per_fold_all_seeds[k].append(m)
                seed_dfs.append(fdf)

            if len(fold_map) == n_folds and len(seed_dfs) == n_folds:
                pooled_df = pd.concat(seed_dfs, ignore_index=True)
                pooled_by_seed[seed] = compute_binary_metrics(
                    pooled_df["label"].to_numpy(dtype=int),
                    pooled_df["score"].to_numpy(dtype=float),
                    pooled_df["_pred"].to_numpy(dtype=int),
                )

        per_fold_summary: dict[str, Any] = {}
        fold_means_for_agg: dict[str, list[float]] = {mk: [] for mk in METRIC_KEYS}
        for k in range(n_folds):
            runs_k = per_fold_all_seeds[k]
            if not runs_k:
                per_fold_summary[str(k)] = None
                continue
            fold_entry: dict[str, Any] = {"n_seeds": len(runs_k), "n_calls": runs_k[0]["n_calls"], "n_positives": runs_k[0]["n_positives"]}
            for mk in METRIC_KEYS:
                vals = [float(r[mk]) for r in runs_k if r[mk] is not None]
                fold_entry[mk] = float(np.mean(vals)) if vals else None
                fold_entry[f"{mk}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                if vals:
                    fold_means_for_agg[mk].extend(vals)
            per_fold_summary[str(k)] = fold_entry

        all_folds_present = all(per_fold_summary[str(k)] is not None for k in range(n_folds))
        fold_mean_std: dict[str, Any] = {}
        for mk in METRIC_KEYS:
            vals = fold_means_for_agg[mk]
            if all_folds_present and vals:
                fold_mean_std[mk] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                }
            else:
                fold_mean_std[mk] = None

        pooled_summary: dict[str, Any] | None = None
        if pooled_by_seed:
            pooled_summary = {
                "n_seeds": len(pooled_by_seed),
                "n_calls": next(iter(pooled_by_seed.values()))["n_calls"],
                "n_positives": next(iter(pooled_by_seed.values()))["n_positives"],
                "by_seed": {str(s): m for s, m in sorted(pooled_by_seed.items())},
            }
            for mk in METRIC_KEYS:
                vals = [float(m[mk]) for m in pooled_by_seed.values() if m[mk] is not None]
                pooled_summary[mk] = float(np.mean(vals)) if vals else None
                pooled_summary[f"{mk}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

        variant_summaries[variant] = {
            "seeds_found": sorted(seeds_map.keys()),
            "per_fold": per_fold_summary,
            "fold_mean_std": fold_mean_std,
            "pooled": pooled_summary,
        }

        # Build table row(s): Pooled + Fold Mean±Std + Per-fold F1
        row: dict[str, Any] = {
            "Model / Variant": variant,
            "Seed(s)": ",".join(str(s) for s in sorted(seeds_map.keys())) if seeds_map else "TBD",
            "Pooled Calls": pooled_summary["n_calls"] if pooled_summary else "TBD",
            "Pooled P": _fmt_mean_std(
                [float(m["precision"]) for m in pooled_by_seed.values()]
            ) if pooled_by_seed else "TBD",
            "Pooled R": _fmt_mean_std(
                [float(m["recall"]) for m in pooled_by_seed.values()]
            ) if pooled_by_seed else "TBD",
            "Pooled F1": _fmt_mean_std(
                [float(m["f1"]) for m in pooled_by_seed.values()]
            ) if pooled_by_seed else "TBD",
            "Pooled PR-AUC": _fmt_mean_std(
                [float(m["pr_auc"]) for m in pooled_by_seed.values() if m["pr_auc"] is not None]
            ) if pooled_by_seed else "TBD",
            "Pooled Flag %": _fmt_mean_std(
                [float(m["flag_rate"]) for m in pooled_by_seed.values()]
            ) if pooled_by_seed else "TBD",
            "Fold F1 (mean±std)": _fmt_mean_std(fold_means_for_agg["f1"]) if all_folds_present else "TBD",
            "Fold R (mean±std)": _fmt_mean_std(fold_means_for_agg["recall"]) if all_folds_present else "TBD",
        }
        for k in range(n_folds):
            fk = per_fold_summary[str(k)]
            row[f"Fold {k} F1"] = _fmt(fk["f1"]) if fk else "TBD"
        table_rows.append(row)

    # Reference judge comparison on all.json
    if len(fold_call_uids) < n_folds:
        fallback_uids = _fold_call_uids_from_splits(splits_dir, n_folds, parquet_path)
        for k, uids in fallback_uids.items():
            fold_call_uids.setdefault(k, uids)

    ref_runs = _find_all_split_reference_runs(results_dir / "reference")
    ref_summaries: dict[str, Any] = {}
    if ref_runs:
        for ref_name, ref_preds_path in ref_runs:
            rdf = _load_preds_df(ref_preds_path)
            pooled_m = compute_binary_metrics(
                rdf["label"].to_numpy(dtype=int),
                rdf["score"].to_numpy(dtype=float),
                rdf["_pred"].to_numpy(dtype=int),
            )
            ref_per_fold: dict[str, Any] = {}
            ref_fold_f1s: list[float] = []
            ref_fold_recs: list[float] = []
            for k in range(n_folds):
                uids = fold_call_uids.get(k)
                if not uids or "call_uid" not in rdf.columns:
                    ref_per_fold[str(k)] = None
                    continue
                sub = rdf[rdf["call_uid"].astype(str).isin(uids)]
                if len(sub) == 0:
                    ref_per_fold[str(k)] = None
                    continue
                fm = compute_binary_metrics(
                    sub["label"].to_numpy(dtype=int),
                    sub["score"].to_numpy(dtype=float),
                    sub["_pred"].to_numpy(dtype=int),
                )
                ref_per_fold[str(k)] = fm
                ref_fold_f1s.append(float(fm["f1"]))
                ref_fold_recs.append(float(fm["recall"]))

            ref_summaries[ref_name] = {
                "pooled": pooled_m,
                "per_fold": ref_per_fold,
            }
            all_ref_folds = all(ref_per_fold[str(k)] is not None for k in range(n_folds))
            rrow: dict[str, Any] = {
                "Model / Variant": f"ref:{ref_name}",
                "Seed(s)": "n/a (judge, temperature 0)",
                "Pooled Calls": pooled_m["n_calls"],
                "Pooled P": _fmt(pooled_m["precision"]),
                "Pooled R": _fmt(pooled_m["recall"]),
                "Pooled F1": _fmt(pooled_m["f1"]),
                "Pooled PR-AUC": _fmt(pooled_m["pr_auc"]),
                "Pooled Flag %": _fmt(pooled_m["flag_rate"]),
                "Fold F1 (mean±std)": _fmt_mean_std(ref_fold_f1s) if all_ref_folds else "TBD",
                "Fold R (mean±std)": _fmt_mean_std(ref_fold_recs) if all_ref_folds else "TBD",
            }
            for k in range(n_folds):
                fk = ref_per_fold[str(k)]
                rrow[f"Fold {k} F1"] = _fmt(fk["f1"]) if fk else "TBD"
            table_rows.append(rrow)
    else:
        tbd_row: dict[str, Any] = {
            "Model / Variant": "ref:TBD",
            "Seed(s)": "TBD",
            "Pooled Calls": "TBD",
            "Pooled P": "TBD",
            "Pooled R": "TBD",
            "Pooled F1": "TBD",
            "Pooled PR-AUC": "TBD",
            "Pooled Flag %": "TBD",
            "Fold F1 (mean±std)": "TBD",
            "Fold R (mean±std)": "TBD",
        }
        for k in range(n_folds):
            tbd_row[f"Fold {k} F1"] = "TBD"
        table_rows.append(tbd_row)

    summary = {
        "n_folds": n_folds,
        "variants": variant_summaries,
        "reference": ref_summaries if ref_summaries else "TBD",
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    table_df = pd.DataFrame(table_rows)
    table_df.to_csv(tables_dir / "table6_task_cv.csv", index=False)
    md = (
        "## Table 6: 5-Fold Task-Grouped Cross-Validation\n\n"
        "Pooled metrics use each system's available calls. Check Pooled Calls for coverage "
        "differences from excluded reference responses.\n\n"
        + _df_to_markdown(table_df) + "\n"
    )
    (tables_dir / "table6_task_cv.md").write_text(md, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate 5-fold task-grouped CV results")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--parquet", type=Path, default=Path("data/scopejudge_calls.parquet"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--summary-out", type=Path, help="Write summary to a separate path")
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()

    summary = aggregate_cv(
        args.results_dir,
        splits_dir=args.splits_dir,
        parquet_path=args.parquet,
        out_dir=args.out_dir,
        n_folds=args.n_folds,
        summary_out=args.summary_out,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
