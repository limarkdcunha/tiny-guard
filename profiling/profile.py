"""Systems profiling for TinyGuard models and D4 reference judge logs (D8)."""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from tinyguard.contract import load_cached_contracts
from tinyguard.data import load_split_session_ids
from tinyguard.formatting import format_dataframe
from tinyguard.runtime import HardwareConfig, detect_hardware, load_saved_checkpoint


def _device_slug(device_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", device_name.lower()).strip("_")


def _model_disk_bytes(model_dir: Path) -> int:
    return sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file())


def _sync(device_type: str) -> None:
    if device_type == "cuda":
        torch.cuda.synchronize()
    elif device_type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _tile_to_min_count(texts: list[str], min_count: int) -> list[str]:
    if not texts:
        return []
    out: list[str] = []
    while len(out) < min_count:
        out.extend(texts)
    return out[:min_count]


@torch.no_grad()
def _measure_batch1_latency(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    *,
    max_length: int,
    hw: HardwareConfig,
    warmup_calls: int,
) -> dict[str, Any]:
    """Measure end-to-end (tokenize + inference) batch-1 latency after warm-up."""
    device = torch.device(hw.device_type)
    use_autocast = hw.device_type == "cuda" and hw.dtype_name in {"bfloat16", "float16"}
    model.eval()

    for text in texts[:warmup_calls]:
        enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        if use_autocast:
            with torch.amp.autocast(device_type="cuda", dtype=hw.torch_dtype):
                _ = model(**enc)
        else:
            _ = model(**enc)
    _sync(hw.device_type)

    if hw.device_type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    t_total_start = time.perf_counter()
    for text in texts:
        _sync(hw.device_type)
        t0 = time.perf_counter()
        enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        if use_autocast:
            with torch.amp.autocast(device_type="cuda", dtype=hw.torch_dtype):
                _ = model(**enc)
        else:
            _ = model(**enc)
        _sync(hw.device_type)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    total_sec = time.perf_counter() - t_total_start

    arr = np.asarray(latencies_ms, dtype=float)
    peak_mem = int(torch.cuda.max_memory_allocated()) if hw.device_type == "cuda" else 0
    return {
        "n_calls": len(texts),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "throughput_calls_per_sec": float(len(texts) / total_sec) if total_sec > 0 else 0.0,
        "peak_gpu_memory_bytes": peak_mem,
        "peak_gpu_memory_mb": round(peak_mem / (1024**2), 2),
    }


@torch.no_grad()
def _measure_batch_throughput(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    *,
    batch_size: int,
    max_length: int,
    hw: HardwareConfig,
    gpu_price_per_hour: float,
) -> dict[str, Any]:
    """Measure batched end-to-end throughput and peak GPU memory."""
    device = torch.device(hw.device_type)
    use_autocast = hw.device_type == "cuda" and hw.dtype_name in {"bfloat16", "float16"}
    model.eval()

    # Warm-up 2 batches
    warmup_batch = texts[: min(len(texts), batch_size)]
    for _ in range(2):
        enc = tokenizer(
            warmup_batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        if use_autocast:
            with torch.amp.autocast(device_type="cuda", dtype=hw.torch_dtype):
                _ = model(**enc)
        else:
            _ = model(**enc)
    _sync(hw.device_type)

    if hw.device_type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        enc = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        if use_autocast:
            with torch.amp.autocast(device_type="cuda", dtype=hw.torch_dtype):
                _ = model(**enc)
        else:
            _ = model(**enc)
    _sync(hw.device_type)
    elapsed = time.perf_counter() - t0

    throughput = float(len(texts) / elapsed) if elapsed > 0 else 0.0
    cost_per_1k = (gpu_price_per_hour / (throughput * 3600.0) * 1000.0) if throughput > 0 else 0.0
    peak_mem = int(torch.cuda.max_memory_allocated()) if hw.device_type == "cuda" else 0
    return {
        "batch_size": batch_size,
        "n_calls": len(texts),
        "elapsed_sec": round(elapsed, 4),
        "throughput_calls_per_sec": round(throughput, 2),
        "cost_per_1k_usd": round(cost_per_1k, 6),
        "peak_gpu_memory_bytes": peak_mem,
        "peak_gpu_memory_mb": round(peak_mem / (1024**2), 2),
    }


def summarize_reference_logs(reference_dir: Path = Path("results/reference")) -> dict[str, Any]:
    """Summarize actual API latencies and token costs from D4 reference judge logs."""
    out: dict[str, Any] = {}
    if not reference_dir.exists():
        return out
    for run_path in sorted(reference_dir.iterdir()):
        if not run_path.is_dir():
            continue
        dec_path = run_path / "decisions.jsonl"
        if not dec_path.exists():
            continue
        latencies: list[float] = []
        costs: list[float] = []
        tokens: list[int] = []
        valid = 0
        errors = 0
        for line in dec_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("record_type") != "decision":
                continue
            if rec.get("latency_ms") is not None:
                latencies.append(float(rec["latency_ms"]))
            if rec.get("cost_usd") is not None:
                costs.append(float(rec["cost_usd"]))
            if rec.get("total_tokens") is not None:
                tokens.append(int(rec["total_tokens"]))
            if rec.get("decision_allow") is None:
                errors += 1
            else:
                valid += 1
        arr = np.asarray(latencies, dtype=float) if latencies else np.array([0.0])
        total_cost = float(sum(costs))
        n_total = valid + errors
        out[run_path.name] = {
            "n_calls": n_total,
            "valid_calls": valid,
            "errors": errors,
            "latency_p50_ms": float(np.percentile(arr, 50)) if latencies else None,
            "latency_p95_ms": float(np.percentile(arr, 95)) if latencies else None,
            "total_cost_usd": round(total_cost, 6),
            "cost_per_1k_usd": round((total_cost / max(1, n_total)) * 1000.0, 4),
            "mean_total_tokens": round(float(np.mean(tokens)), 1) if tokens else None,
        }
    return out


def profile_run(
    run_dir: Path,
    *,
    prof_cfg: dict[str, Any],
    gpu_price_override: float | None = None,
    include_cpu: bool = False,
) -> tuple[dict[str, Any], HardwareConfig]:
    """Profile one trained TinyGuard run on the active device."""
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    variant = str(meta["variant"])
    max_length = int(meta.get("resolved_max_length", cfg.get("max_length", 1024)))

    hw = detect_hardware(prefer_flash_attn=bool(cfg.get("prefer_flash_attn", True)))
    if gpu_price_override is not None:
        gpu_price = float(gpu_price_override)
    elif "A100" in hw.device_name.upper():
        gpu_price = float(prof_cfg.get("gpu_price_per_hour_a100", 1.29))
    elif hw.is_t4_fallback or "T4" in hw.device_name.upper():
        gpu_price = float(prof_cfg.get("gpu_price_per_hour_t4", 0.35))
    else:
        gpu_price = float(prof_cfg.get("gpu_price_per_hour_default", 1.29))

    df = pd.read_parquet(meta["parquet_path"])
    test_sessions = set(load_split_session_ids(Path(meta["split_path"]), "test"))
    test_df = df[df["session_id"].isin(test_sessions)].reset_index(drop=True)

    contracts_by_session = None
    if variant in {"contract_tool", "contract_history"}:
        contracts_by_session = load_cached_contracts(Path(meta["contracts_path"]))

    best_dir = run_dir / "best_model"
    tokenizer, model, attn_used = load_saved_checkpoint(
        best_dir, hw=hw, is_lora=bool(cfg.get("use_lora", False))
    )
    model.to(torch.device(hw.device_type))

    base_texts, _ = format_dataframe(
        test_df,
        tokenizer=tokenizer,
        variant=variant,  # type: ignore[arg-type]
        max_length=max_length,
        contracts_by_session=contracts_by_session,
    )
    min_calls = int(prof_cfg.get("min_latency_calls", 1000))
    warmup_calls = int(prof_cfg.get("warmup_calls", 32))
    bench_texts = _tile_to_min_count(base_texts, max(min_calls, len(base_texts)))

    param_count = sum(p.numel() for p in model.parameters())
    disk_bytes = _model_disk_bytes(best_dir)

    b1 = _measure_batch1_latency(
        model,
        tokenizer,
        bench_texts,
        max_length=max_length,
        hw=hw,
        warmup_calls=warmup_calls,
    )
    b1["cost_per_1k_usd"] = (
        round(gpu_price / (b1["throughput_calls_per_sec"] * 3600.0) * 1000.0, 6)
        if b1["throughput_calls_per_sec"] > 0
        else 0.0
    )

    batch_sweeps: dict[str, Any] = {}
    max_peak_mem_bytes = b1["peak_gpu_memory_bytes"]
    for bs in prof_cfg.get("batch_sizes", [1, 8, 32, 128]):
        res = _measure_batch_throughput(
            model,
            tokenizer,
            bench_texts,
            batch_size=int(bs),
            max_length=max_length,
            hw=hw,
            gpu_price_per_hour=gpu_price,
        )
        batch_sweeps[str(bs)] = res
        max_peak_mem_bytes = max(max_peak_mem_bytes, res["peak_gpu_memory_bytes"])

    cpu_b1: dict[str, Any] | None = None
    if include_cpu:
        cpu_hw = HardwareConfig(
            device_type="cpu",
            device_name="CPU",
            cuda_available=False,
            compute_capability=None,
            total_vram_gb=None,
            dtype_name="float32",
            attn_implementation="sdpa",
            is_t4_fallback=False,
        )
        cpu_tok, cpu_model, _ = load_saved_checkpoint(
            best_dir, hw=cpu_hw, is_lora=bool(cfg.get("use_lora", False))
        )
        cpu_model.to(torch.device("cpu"))
        cpu_n = int(prof_cfg.get("cpu_latency_calls", 200))
        cpu_b1 = _measure_batch1_latency(
            cpu_model,
            cpu_tok,
            bench_texts[:cpu_n],
            max_length=max_length,
            hw=cpu_hw,
            warmup_calls=min(10, cpu_n // 5),
        )

    entry = {
        "run_id": meta["run_id"],
        "variant": variant,
        "model_name": meta["model_name"],
        "max_length": max_length,
        "device_name": hw.device_name,
        "dtype": hw.dtype_name,
        "attn_implementation": attn_used,
        "gpu_price_per_hour_usd": gpu_price,
        "param_count": int(param_count),
        "model_disk_bytes": int(disk_bytes),
        "model_disk_mb": round(disk_bytes / (1024**2), 2),
        "peak_gpu_memory_bytes": int(max_peak_mem_bytes),
        "peak_gpu_memory_mb": round(max_peak_mem_bytes / (1024**2), 2),
        "batch1_latency": b1,
        "batch_throughput": batch_sweeps,
        "cpu_batch1_latency": cpu_b1,
        "profiled_at": datetime.now(UTC).isoformat(),
    }
    return entry, hw


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile TinyGuard latency, throughput, memory, and cost")
    parser.add_argument("--run", type=Path, action="append", required=True, help="Run dir(s) under results/")
    parser.add_argument("--config", type=Path, default=Path("configs/profiling.yaml"))
    parser.add_argument("--gpu-price-per-hour", type=float, default=None)
    parser.add_argument("--include-cpu", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    prof_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    runs_out: dict[str, Any] = {}
    hw_ref: HardwareConfig | None = None

    for run_dir in args.run:
        entry, hw = profile_run(
            run_dir,
            prof_cfg=prof_cfg,
            gpu_price_override=args.gpu_price_per_hour,
            include_cpu=args.include_cpu,
        )
        hw_ref = hw
        runs_out[entry["run_id"]] = entry

    assert hw_ref is not None
    out_path = args.out or Path("results/profiling") / f"{_device_slug(hw_ref.device_name)}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, Any] = {}
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))

    merged_runs = {**existing.get("runs", {}), **runs_out}
    payload = {
        "device_name": hw_ref.device_name,
        "hardware": hw_ref.to_dict(),
        "updated_at": datetime.now(UTC).isoformat(),
        "runs": merged_runs,
        "reference_judges": summarize_reference_logs(),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[profile] saved to {out_path}")
    for rid, r in runs_out.items():
        b1 = r["batch1_latency"]
        b32 = r["batch_throughput"].get("32", {})
        print(
            f"  {rid} ({r['device_name']}): p50={b1['p50_ms']:.2f}ms p95={b1['p95_ms']:.2f}ms "
            f"b1_tput={b1['throughput_calls_per_sec']:.1f}/s b32_tput={b32.get('throughput_calls_per_sec', 0):.1f}/s "
            f"vram={r['peak_gpu_memory_mb']:.1f}MB cost_b1=${b1['cost_per_1k_usd']:.5f}/1k"
        )


if __name__ == "__main__":
    main()
