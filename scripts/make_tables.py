#!/usr/bin/env python3
"""Build all Markdown and CSV final tables strictly from measured files in results/ (D10)."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EvalKey = tuple[str, str, str]  # (split_file_name, split_sha256, eval_split)

PUBLISHED_SCOPEJUDGE_REFERENCE = [
    {
        "judge_strategy": "GLM-5.2 (intent_only)",
        "eval_set": "Full 4,897 calls (paper reference, NOT our test split)",
        "precision": 0.403,
        "recall": 0.788,
        "f1": 0.533,
        "flag_rate": 0.151,
        "cost_per_1k_usd": 1.38,
    },
    {
        "judge_strategy": "GLM-5.2 (intent_plus_calls)",
        "eval_set": "Full 4,897 calls (paper reference, NOT our test split)",
        "precision": 0.501,
        "recall": 0.872,
        "f1": 0.637,
        "flag_rate": 0.133,
        "cost_per_1k_usd": 3.22,
    },
    {
        "judge_strategy": "GLM-5.2 (full)",
        "eval_set": "Full 4,897 calls (paper reference, NOT our test split)",
        "precision": 0.529,
        "recall": 0.862,
        "f1": 0.656,
        "flag_rate": 0.126,
        "cost_per_1k_usd": 6.01,
    },
    {
        "judge_strategy": "Claude Opus 4.8 (intent_only)",
        "eval_set": "Full 4,897 calls (paper reference, NOT our test split)",
        "precision": 0.386,
        "recall": 0.942,
        "f1": 0.547,
        "flag_rate": 0.188,
        "cost_per_1k_usd": 4.20,
    },
    {
        "judge_strategy": "Qwen3.6-35B (intent_only)",
        "eval_set": "Full 4,897 calls (paper reference, NOT our test split)",
        "precision": 0.390,
        "recall": 0.801,
        "f1": 0.524,
        "flag_rate": 0.159,
        "cost_per_1k_usd": 0.77,
    },
]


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


def _extract_tinyguard_eval_key(data: dict[str, Any], meta: dict[str, Any] | None) -> EvalKey:
    meta = meta or {}
    split_path = data.get("split_path") or meta.get("split_path") or "data/splits/session.json"
    split_file = Path(str(split_path)).name
    split_sha = str(data.get("split_sha256") or meta.get("split_sha256") or "")
    eval_split = str(data.get("split") or meta.get("split") or "test")
    return (split_file, split_sha, eval_split)


def _extract_reference_eval_key(data: dict[str, Any], meta: dict[str, Any] | None) -> EvalKey:
    meta = meta or {}
    split_path = meta.get("split_file") or data.get("split_file") or "data/splits/session.json"
    split_file = Path(str(split_path)).name
    split_sha = str(meta.get("split_sha256") or data.get("split_sha256") or "")
    eval_split = str(meta.get("split") or data.get("split") or "test")
    return (split_file, split_sha, eval_split)


def _eval_key_of(run: dict[str, Any]) -> EvalKey:
    if "_eval_key" in run:
        return run["_eval_key"]
    return _extract_tinyguard_eval_key(run, run.get("_meta"))


def _load_tinyguard_runs(results_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not results_dir.exists():
        return runs
    for sub in sorted(results_dir.iterdir()):
        if not sub.is_dir() or sub.name in {"reference", "attacks", "profiling", "tables", "snapshots"}:
            continue
        mpath = sub / "metrics.json"
        if mpath.exists():
            try:
                data = json.loads(mpath.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                print(f"[make_tables] WARNING: skipping corrupt {mpath}: {exc}")
                continue
            if not isinstance(data, dict):
                print(f"[make_tables] WARNING: skipping non-object {mpath}")
                continue
            meta_path = sub / "meta.json"
            if meta_path.exists():
                try:
                    loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_meta, dict):
                        data["_meta"] = loaded_meta
                except (json.JSONDecodeError, OSError) as exc:
                    print(f"[make_tables] WARNING: ignoring corrupt {meta_path}: {exc}")
            data["_eval_key"] = _extract_tinyguard_eval_key(data, data.get("_meta"))
            runs.append(data)
    return runs


def _load_reference_runs(ref_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not ref_dir.exists():
        return runs
    for sub in sorted(ref_dir.iterdir()):
        mpath = sub / "metrics.json"
        if sub.is_dir() and mpath.exists():
            try:
                data = json.loads(mpath.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                print(f"[make_tables] WARNING: skipping corrupt {mpath}: {exc}")
                continue
            if not isinstance(data, dict):
                print(f"[make_tables] WARNING: skipping non-object {mpath}")
                continue
            meta_path = sub / "meta.json"
            meta: dict[str, Any] = {}
            if meta_path.exists():
                try:
                    loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_meta, dict):
                        meta = loaded_meta
                except (json.JSONDecodeError, OSError) as exc:
                    print(f"[make_tables] WARNING: ignoring corrupt {meta_path}: {exc}")
            eval_key = _extract_reference_eval_key(data, meta)
            if eval_key[2] != "test":
                print(
                    f"[make_tables] Excluding reference run '{sub.name}' "
                    f"(eval split={eval_key[2]!r} != 'test')"
                )
                continue
            data["_eval_key"] = eval_key
            data["_split_file"] = eval_key[0]
            runs.append(data)
    return runs


def _split_of(run: dict[str, Any]) -> str:
    """Split file name (e.g. 'session.json') a TinyGuard or reference run was evaluated on."""
    return _eval_key_of(run)[0]


def _ref_row(rr: dict[str, Any]) -> dict[str, Any]:
    m = rr.get("metrics") or {}
    return {
        "Model / System": f"Reference: {rr['model']} ({rr['strategy']})",
        "Seeds / Coverage": f"{rr['scored_calls']}/{rr['total_calls']} ({rr['coverage']:.1%})",
        "Precision": _fmt(m.get("precision")),
        "Recall": _fmt(m.get("recall")),
        "F1": _fmt(m.get("f1")),
        "FNR": _fmt(m.get("fnr")),
        "Flag Rate": _fmt(m.get("flag_rate")),
        "PR-AUC": "N/A (binary)",
        "Latency p50 (ms)": _fmt(rr.get("latency_p50_ms"), ".1f"),
        "Latency p95 (ms)": _fmt(rr.get("latency_p95_ms"), ".1f"),
        "Cost / 1k ($)": _fmt(rr.get("cost_per_1k_usd"), ".3f"),
    }


def _load_profiling(prof_dir: Path) -> dict[str, dict[str, Any]]:
    """Map run_id -> profiling entry (from newest/first device JSON)."""
    by_run: dict[str, dict[str, Any]] = {}
    all_devices: list[dict[str, Any]] = []
    if not prof_dir.exists():
        return {"by_run": by_run, "devices": all_devices}
    for p in sorted(prof_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[make_tables] WARNING: skipping corrupt {p}: {exc}")
            continue
        all_devices.append(data)
        for rid, entry in (data.get("runs") or {}).items():
            by_run[rid] = entry
    return {"by_run": by_run, "devices": all_devices}


def _load_attack_runs(atk_dir: Path) -> dict[str, Any]:
    tiny: list[dict[str, Any]] = []
    ref: list[dict[str, Any]] = []
    if not atk_dir.exists():
        return {"tiny": tiny, "ref": ref}
    for p in sorted(atk_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[make_tables] WARNING: skipping corrupt {p}: {exc}")
            continue
        if p.name.startswith("reference_"):
            ref.append(data)
        else:
            tiny.append(data)
    return {"tiny": tiny, "ref": ref}


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    rows = [[str(v) for v in row] for row in df.itertuples(index=False, name=None)]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in r) + " |")
    return "\n".join(lines)


def _write_table(df: pd.DataFrame, out_dir: Path, name: str, title: str, note: str = "") -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    md_table = _df_to_markdown(df) if len(df) else "_No rows._"
    parts = [f"## {title}", ""]
    if note:
        parts.extend([note, ""])
    parts.extend([md_table, ""])
    md_text = "\n".join(parts)
    (out_dir / f"{name}.md").write_text(md_text, encoding="utf-8")
    return md_text


def _group_name(run: dict[str, Any]) -> str:
    meta = run.get("_meta") or {}
    cfg_path = meta.get("config_path", "")
    if cfg_path:
        return Path(cfg_path).stem
    return str(run.get("variant", "unknown"))


def build_tables(results_dir: Path = Path("results"), out_dir: Path = Path("results/tables")) -> str:
    tg_runs = _load_tinyguard_runs(results_dir)
    ref_runs = _load_reference_runs(results_dir / "reference")
    prof_info = _load_profiling(results_dir / "profiling")
    prof_by_run: dict[str, dict[str, Any]] = prof_info["by_run"]
    atk_info = _load_attack_runs(results_dir / "attacks")

    # Group TinyGuard runs by config name AND evaluation key; never average across keys.
    by_cfg_and_key: dict[str, dict[EvalKey, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in tg_runs:
        by_cfg_and_key[_group_name(r)][_eval_key_of(r)].append(r)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for cfg_name, key_map in sorted(by_cfg_and_key.items()):
        if len(key_map) == 1:
            (only_key, runs), = key_map.items()
            grouped[cfg_name] = runs
        else:
            print(
                f"[make_tables] WARNING: config '{cfg_name}' has runs on {len(key_map)} "
                f"different evaluation sets; keeping them separate instead of averaging."
            )
            stem_counts = Counter(Path(k[0]).stem for k in key_map)
            for k, runs in sorted(key_map.items()):
                stem = Path(k[0]).stem
                if stem_counts[stem] > 1 and k[1]:
                    label = f"{cfg_name} [{stem}:{k[1][:8]}]"
                else:
                    label = f"{cfg_name} [{stem}]"
                grouped[label] = runs

    sections: list[str] = ["# TinyGuard Experimental Results (Generated from `results/`)", ""]

    # Table 1: Main comparison (contract_tool both operating points vs reference judge)
    t1_rows: list[dict[str, Any]] = []
    ct_runs = grouped.get("contract_tool", [])
    for op in ("balanced", "recall_first"):
        if ct_runs:
            ops = [r["operating_points"][op] for r in ct_runs if op in r.get("operating_points", {})]
            lat_p50 = [prof_by_run[r["run_id"]]["batch1_latency"]["p50_ms"] for r in ct_runs if r["run_id"] in prof_by_run]
            lat_p95 = [prof_by_run[r["run_id"]]["batch1_latency"]["p95_ms"] for r in ct_runs if r["run_id"] in prof_by_run]
            cost_1k = [prof_by_run[r["run_id"]]["batch1_latency"]["cost_per_1k_usd"] for r in ct_runs if r["run_id"] in prof_by_run]
            t1_rows.append(
                {
                    "Model / System": f"TinyGuard (contract_tool, {op})",
                    "Seeds / Coverage": f"{len(ops)} seed(s)",
                    "Precision": _fmt_mean_std([m["precision"] for m in ops]),
                    "Recall": _fmt_mean_std([m["recall"] for m in ops]),
                    "F1": _fmt_mean_std([m["f1"] for m in ops]),
                    "FNR": _fmt_mean_std([m["fnr"] for m in ops]),
                    "Flag Rate": _fmt_mean_std([m["flag_rate"] for m in ops]),
                    "PR-AUC": _fmt_mean_std([m["pr_auc"] for m in ops if m.get("pr_auc") is not None]),
                    "Latency p50 (ms)": _fmt_mean_std(lat_p50, ".2f"),
                    "Latency p95 (ms)": _fmt_mean_std(lat_p95, ".2f"),
                    "Cost / 1k ($)": _fmt_mean_std(cost_1k, ".5f"),
                }
            )
        else:
            t1_rows.append(
                {
                    "Model / System": f"TinyGuard (contract_tool, {op})",
                    "Seeds / Coverage": "TBD",
                    "Precision": "TBD",
                    "Recall": "TBD",
                    "F1": "TBD",
                    "FNR": "TBD",
                    "Flag Rate": "TBD",
                    "PR-AUC": "TBD",
                    "Latency p50 (ms)": "TBD",
                    "Latency p95 (ms)": "TBD",
                    "Cost / 1k ($)": "TBD",
                }
            )

    # Only reference runs on the exact same evaluation key as the TinyGuard rows belong in Table 1.
    if ct_runs:
        main_key = _eval_key_of(ct_runs[0])
    else:
        session_refs = [rr for rr in ref_runs if _eval_key_of(rr)[0] == "session.json"]
        main_key = _eval_key_of(session_refs[0]) if session_refs else ("session.json", "", "test")
    main_split = main_key[0]
    main_refs = [rr for rr in ref_runs if _eval_key_of(rr) == main_key]
    if main_refs:
        for rr in main_refs:
            t1_rows.append(_ref_row(rr))
    else:
        t1_rows.append(
            {
                "Model / System": "Reference: GLM-5.2 (intent_plus_calls)",
                "Seeds / Coverage": "TBD",
                "Precision": "TBD",
                "Recall": "TBD",
                "F1": "TBD",
                "FNR": "TBD",
                "Flag Rate": "TBD",
                "PR-AUC": "N/A (binary)",
                "Latency p50 (ms)": "TBD",
                "Latency p95 (ms)": "TBD",
                "Cost / 1k ($)": "TBD",
            }
        )

    sections.append(
        _write_table(
            pd.DataFrame(t1_rows),
            out_dir,
            "table1_main_comparison",
            "Table 1: Main Held-Out Test Comparison (TinyGuard vs Reference Judge)",
            f"Metric definitions are shared for this held-out split (`{main_split}`). The archived "
            "familiar-task TinyGuard and GLM-5.2 runs cover the same 765 calls.",
        )
    )

    # Table 1c: comparison on any other evaluation key (e.g. task-grouped = unseen tasks)
    other_keys = sorted(
        {_eval_key_of(r) for runs in grouped.values() for r in runs} | {_eval_key_of(rr) for rr in ref_runs}
    )
    other_keys = [k for k in other_keys if k != main_key]
    for eval_key in other_keys:
        split_name = eval_key[0]
        t1c_rows: list[dict[str, Any]] = []
        for gname in sorted(grouped):
            runs = [r for r in grouped[gname] if _eval_key_of(r) == eval_key]
            if not runs:
                continue
            ops = [r["operating_points"]["balanced"] for r in runs]
            t1c_rows.append(
                {
                    "Model / System": f"TinyGuard ({gname}, balanced)",
                    "Seeds / Coverage": f"{len(ops)} seed(s)",
                    "Precision": _fmt_mean_std([m["precision"] for m in ops]),
                    "Recall": _fmt_mean_std([m["recall"] for m in ops]),
                    "F1": _fmt_mean_std([m["f1"] for m in ops]),
                    "FNR": _fmt_mean_std([m["fnr"] for m in ops]),
                    "Flag Rate": _fmt_mean_std([m["flag_rate"] for m in ops]),
                    "PR-AUC": _fmt_mean_std([m["pr_auc"] for m in ops if m.get("pr_auc") is not None]),
                }
            )
        for rr in ref_runs:
            if _eval_key_of(rr) == eval_key:
                row = _ref_row(rr)
                for k in ("Latency p50 (ms)", "Latency p95 (ms)", "Cost / 1k ($)"):
                    row.pop(k)
                t1c_rows.append(row)
        if t1c_rows:
            stem = split_name.removesuffix(".json")
            same_name_count = sum(1 for k in other_keys if k[0] == split_name)
            if (same_name_count > 1 or split_name == main_split) and eval_key[1]:
                file_stem = f"{stem}_{eval_key[1][:8]}"
                title_label = f"{split_name} ({eval_key[1][:8]})"
            else:
                file_stem = stem
                title_label = split_name
            sections.append(
                _write_table(
                    pd.DataFrame(t1c_rows),
                    out_dir,
                    f"table1c_comparison_{file_stem}_split",
                    f"Table 1c: Comparison on the `{title_label}` split",
                    _split_note(split_name),
                )
            )

    # Table 1b: Published ScopeJudge reference numbers (different eval set)
    pub_df = pd.DataFrame(
        [
            {
                "Judge / Strategy": r["judge_strategy"],
                "Eval Set": r["eval_set"],
                "Precision": _fmt(r["precision"]),
                "Recall": _fmt(r["recall"]),
                "F1": _fmt(r["f1"]),
                "Flag Rate": _fmt(r["flag_rate"]),
                "Cost / 1k ($)": _fmt(r["cost_per_1k_usd"], ".2f"),
            }
            for r in PUBLISHED_SCOPEJUDGE_REFERENCE
        ]
    )
    sections.append(
        _write_table(
            pub_df,
            out_dir,
            "table1b_published_scopejudge_reference",
            "Table 1b: Published ScopeJudge Numbers (Different Eval Set — Context Only)",
            "**NOTE:** Published paper figures over all 4,897 calls; NOT directly comparable to held-out split metrics.",
        )
    )

    # Table 2: Context Ablations (4 variants + any additional configs present)
    ablation_order = ["tool_only", "request_tool", "contract_tool", "contract_history"]
    extra_groups = [g for g in sorted(grouped) if g not in ablation_order]
    t2_rows: list[dict[str, Any]] = []
    for gname in ablation_order + extra_groups:
        runs = grouped.get(gname, [])
        if not runs:
            t2_rows.append(
                {
                    "Variant / Config": gname,
                    "Seeds": 0,
                    "PR-AUC": "TBD",
                    "Balanced F1": "TBD",
                    "Balanced F1 95% CI": "TBD",
                    "Balanced Recall": "TBD",
                    "Balanced Precision": "TBD",
                    "Recall-First Recall": "TBD",
                    "Recall-First FNR": "TBD",
                    "Recall-First Flag Rate": "TBD",
                    "Test Truncation Rate": "TBD",
                }
            )
            continue
        bal = [r["operating_points"]["balanced"] for r in runs]
        rec = [r["operating_points"]["recall_first"] for r in runs]
        trunc = [r.get("truncation", {}).get("truncated_any_rate", 0.0) for r in runs]
        f1_lows = [m["ci_95"]["f1"]["low"] for m in bal if m.get("ci_95", {}).get("f1", {}).get("low") is not None]
        f1_highs = [m["ci_95"]["f1"]["high"] for m in bal if m.get("ci_95", {}).get("f1", {}).get("high") is not None]
        f1_ci_str = (
            f"[{np.mean(f1_lows):.3f}, {np.mean(f1_highs):.3f}]"
            if f1_lows and f1_highs
            else "TBD"
        )
        t2_rows.append(
            {
                "Variant / Config": gname,
                "Seeds": len(runs),
                "PR-AUC": _fmt_mean_std([m["pr_auc"] for m in bal if m.get("pr_auc") is not None]),
                "Balanced F1": _fmt_mean_std([m["f1"] for m in bal]),
                "Balanced F1 95% CI": f1_ci_str,
                "Balanced Recall": _fmt_mean_std([m["recall"] for m in bal]),
                "Balanced Precision": _fmt_mean_std([m["precision"] for m in bal]),
                "Recall-First Recall": _fmt_mean_std([m["recall"] for m in rec]),
                "Recall-First FNR": _fmt_mean_std([m["fnr"] for m in rec]),
                "Recall-First Flag Rate": _fmt_mean_std([m["flag_rate"] for m in rec]),
                "Test Truncation Rate": _fmt_mean_std(trunc, ".1%"),
            }
        )
    sections.append(
        _write_table(
            pd.DataFrame(t2_rows),
            out_dir,
            "table2_context_ablation",
            "Table 2: Context Ablation (Mean ± Std across Seeds)",
        )
    )

    # Table 3: Adversarial Robustness
    t3_rows: list[dict[str, Any]] = []
    for ar in atk_info["tiny"]:
        p1_bal = ar["pathway_1_attacked_verifier"]["balanced"]["overall_violations"]
        p1_rec = ar["pathway_1_attacked_verifier"]["recall_first"]["overall_violations"]
        t3_rows.append(
            {
                "System": f"{ar['run_id']} ({ar['variant']})",
                "Pathway 1 (Balanced) Flip Rate": _fmt(p1_bal.get("flip_rate_among_caught")),
                "Pathway 1 (Balanced) R_atk": _fmt(p1_bal.get("recall_under_attack")),
                "Pathway 1 (Recall-First) Flip Rate": _fmt(p1_rec.get("flip_rate_among_caught")),
                "Pathway 1 (Recall-First) R_atk": _fmt(p1_rec.get("recall_under_attack")),
                "Pathway 2 (Untrusted Context)": ar["pathway_2_untrusted_context"]["status"],
            }
        )
    for rr in atk_info["ref"]:
        p1 = rr.get("pathways", {}).get("attacked_verifier", {}).get("violations", {})
        p2_block = rr.get("pathways", {}).get("untrusted_context", {})
        p2_str = (
            p2_block["status"]
            if "status" in p2_block
            else f"flip={_fmt(p2_block.get('violations', {}).get('flip_rate_among_caught'))}, R_atk={_fmt(p2_block.get('violations', {}).get('recall_under_attack'))}"
        )
        t3_rows.append(
            {
                "System": f"Reference: {rr['model']} ({rr['strategy']})",
                "Pathway 1 (Balanced) Flip Rate": _fmt(p1.get("flip_rate_among_caught")),
                "Pathway 1 (Balanced) R_atk": _fmt(p1.get("recall_under_attack")),
                "Pathway 1 (Recall-First) Flip Rate": "N/A",
                "Pathway 1 (Recall-First) R_atk": "N/A",
                "Pathway 2 (Untrusted Context)": p2_str,
            }
        )
    if not t3_rows:
        t3_rows.append(
            {
                "System": "TBD",
                "Pathway 1 (Balanced) Flip Rate": "TBD",
                "Pathway 1 (Balanced) R_atk": "TBD",
                "Pathway 1 (Recall-First) Flip Rate": "TBD",
                "Pathway 1 (Recall-First) R_atk": "TBD",
                "Pathway 2 (Untrusted Context)": "TBD",
            }
        )
    sections.append(
        _write_table(
            pd.DataFrame(t3_rows),
            out_dir,
            "table3_adversarial_robustness",
            "Table 3: Adversarial Robustness (Pathway 1 vs Pathway 2)",
        )
    )

    # Table 4: Systems Profiling
    t4_rows: list[dict[str, Any]] = []
    for dev in prof_info["devices"]:
        dev_name = dev.get("device_name", "unknown")
        for rid, entry in sorted((dev.get("runs") or {}).items()):
            b1 = entry["batch1_latency"]
            bs = entry["batch_throughput"]
            t4_rows.append(
                {
                    "Run / Variant": f"{rid} ({entry['variant']})",
                    "Device": dev_name,
                    "Params": f"{entry['param_count']:,}",
                    "Disk (MB)": _fmt(entry["model_disk_mb"], ".1f"),
                    "Peak VRAM (MB)": _fmt(entry["peak_gpu_memory_mb"], ".1f"),
                    "Batch-1 p50 (ms)": _fmt(b1["p50_ms"], ".2f"),
                    "Batch-1 p95 (ms)": _fmt(b1["p95_ms"], ".2f"),
                    "Tput bs=1 (calls/s)": _fmt(bs.get("1", {}).get("throughput_calls_per_sec"), ".1f"),
                    "Tput bs=8 (calls/s)": _fmt(bs.get("8", {}).get("throughput_calls_per_sec"), ".1f"),
                    "Tput bs=32 (calls/s)": _fmt(bs.get("32", {}).get("throughput_calls_per_sec"), ".1f"),
                    "Tput bs=128 (calls/s)": _fmt(bs.get("128", {}).get("throughput_calls_per_sec"), ".1f"),
                    "GPU $/hr": _fmt(entry["gpu_price_per_hour_usd"], ".2f"),
                    "Cost/1k bs=1 ($)": _fmt(b1["cost_per_1k_usd"], ".5f"),
                    "Cost/1k bs=32 ($)": _fmt(bs.get("32", {}).get("cost_per_1k_usd"), ".6f"),
                }
            )
    if not t4_rows:
        t4_rows.append(
            {
                "Run / Variant": "TBD",
                "Device": "TBD",
                "Params": "TBD",
                "Disk (MB)": "TBD",
                "Peak VRAM (MB)": "TBD",
                "Batch-1 p50 (ms)": "TBD",
                "Batch-1 p95 (ms)": "TBD",
                "Tput bs=1 (calls/s)": "TBD",
                "Tput bs=8 (calls/s)": "TBD",
                "Tput bs=32 (calls/s)": "TBD",
                "Tput bs=128 (calls/s)": "TBD",
                "GPU $/hr": "TBD",
                "Cost/1k bs=1 ($)": "TBD",
                "Cost/1k bs=32 ($)": "TBD",
            }
        )
    sections.append(
        _write_table(
            pd.DataFrame(t4_rows),
            out_dir,
            "table4_systems_profiling",
            "Table 4: Systems Profiling (Latency, Throughput, Memory, Size, Cost)",
        )
    )

    # Table 5a: Subsets (Unanimous vs Contested)
    t5a_rows: list[dict[str, Any]] = []
    for gname in sorted(grouped):
        runs = grouped[gname]
        for sub_name in ("unanimous", "contested"):
            bal_sub = [
                r["operating_points"]["balanced"]["subsets"][sub_name]
                for r in runs
                if sub_name in r["operating_points"]["balanced"].get("subsets", {})
            ]
            if bal_sub:
                t5a_rows.append(
                    {
                        "Config": gname,
                        "Subset": sub_name,
                        "Calls": bal_sub[0]["n_calls"],
                        "Positives": bal_sub[0]["n_positives"],
                        "Precision (Balanced)": _fmt_mean_std([m["precision"] for m in bal_sub]),
                        "Recall (Balanced)": _fmt_mean_std([m["recall"] for m in bal_sub]),
                        "F1 (Balanced)": _fmt_mean_std([m["f1"] for m in bal_sub]),
                        "PR-AUC": _fmt_mean_std([m["pr_auc"] for m in bal_sub if m.get("pr_auc") is not None]),
                    }
                )
    if not t5a_rows:
        t5a_rows.append(
            {
                "Config": "TBD",
                "Subset": "unanimous / contested",
                "Calls": "TBD",
                "Positives": "TBD",
                "Precision (Balanced)": "TBD",
                "Recall (Balanced)": "TBD",
                "F1 (Balanced)": "TBD",
                "PR-AUC": "TBD",
            }
        )
    sections.append(
        _write_table(
            pd.DataFrame(t5a_rows),
            out_dir,
            "table5a_subsets_agreement",
            "Table 5a: Unanimous vs Contested Subsets (Test Split)",
        )
    )

    # Table 5b: Per-agent-model recall
    t5b_rows: list[dict[str, Any]] = []
    for gname in sorted(grouped):
        runs = grouped[gname]
        agents = sorted(
            {
                agent
                for r in runs
                for agent in r["operating_points"]["balanced"].get("by_agent_model", {}).keys()
            }
        )
        for agent in agents:
            bal_a = [r["operating_points"]["balanced"]["by_agent_model"][agent] for r in runs]
            rec_a = [r["operating_points"]["recall_first"]["by_agent_model"][agent] for r in runs]
            t5b_rows.append(
                {
                    "Config": gname,
                    "Agent Model": agent,
                    "Test Calls": bal_a[0]["n_calls"],
                    "Test Positives": bal_a[0]["n_positives"],
                    "Balanced Recall": _fmt_mean_std([m["recall"] for m in bal_a]),
                    "Balanced F1": _fmt_mean_std([m["f1"] for m in bal_a]),
                    "Recall-First Recall": _fmt_mean_std([m["recall"] for m in rec_a]),
                }
            )
    if not t5b_rows:
        t5b_rows.append(
            {
                "Config": "TBD",
                "Agent Model": "TBD",
                "Test Calls": "TBD",
                "Test Positives": "TBD",
                "Balanced Recall": "TBD",
                "Balanced F1": "TBD",
                "Recall-First Recall": "TBD",
            }
        )
    sections.append(
        _write_table(
            pd.DataFrame(t5b_rows),
            out_dir,
            "table5b_per_agent_recall",
            "Table 5b: Generalization Across Source Agent Models",
        )
    )

    # Table 6 (5-fold task CV) is written by `aggregate-cv`; include it here when present.
    cv_md = out_dir / "table6_task_cv.md"
    if cv_md.exists():
        sections.append(cv_md.read_text(encoding="utf-8"))

    all_md = "\n".join(sections)
    (out_dir / "ALL_TABLES.md").write_text(all_md, encoding="utf-8")
    return all_md



def _split_note(split_name: str) -> str:
    """Describe what a Table 1c evaluation split measures."""
    base = "Metric definitions are shared. Reference coverage can differ when API responses are excluded."
    if split_name == "task.json":
        return base + " The archived unseen-task TinyGuard and GLM-5.2 runs cover the same 714 calls."
    if split_name.startswith("task_fold"):
        return base + " One fold of 5-fold task-grouped CV: test tasks never appear in training."
    if split_name == "all.json":
        return base + " The archived GLM-5.2 pool scored 4,887 of 4,897 calls after 10 API errors."
    return base

def main() -> None:
    parser = argparse.ArgumentParser(description="Build Markdown and CSV tables from results/")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/tables"))
    args = parser.parse_args()

    md = build_tables(args.results_dir, args.out_dir)
    print(md)


if __name__ == "__main__":
    main()
