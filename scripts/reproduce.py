"""Run the archived experiment configuration in a separate reproduction directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from tinyguard.calibrate import calibrate_run
from tinyguard.data import atomic_write_text, file_sha256
from tinyguard.evaluate import evaluate_run
from tinyguard.runtime import get_git_commit, get_library_versions, load_yaml_config
from tinyguard.thresholds import load_thresholds
from tinyguard.train import train_run

POINTS = ("balanced", "recall_first")


def checkpoint_hashes(run_dir: Path) -> dict[str, str]:
    model = run_dir / "best_model"
    files = (
        sorted(p for p in model.iterdir() if p.is_file() and p.stat().st_size > 0)
        if model.is_dir()
        else []
    )
    names = {path.name for path in files}
    full = "config.json" in names and any(
        path.match("model*.safetensors") or path.match("pytorch_model*.bin") for path in files
    )
    adapter = "adapter_config.json" in names and bool(
        {"adapter_model.safetensors", "adapter_model.bin"} & names
    )
    if not (full or adapter) or "tokenizer_config.json" not in names:
        raise ValueError(f"No complete checkpoint structure in {model}")
    return {path.name: file_sha256(path) for path in files}


def reproduce(config_path: Path, seed: int, output: Path, *, parquet: Path | None = None) -> Path:
    root = Path.cwd()
    output = output.resolve()
    isolated_root = root / "reproductions"
    output_parent = output.parent
    if output_parent != isolated_root:
        raise ValueError("Use a dedicated output directory reproductions/<name>")

    config = load_yaml_config(config_path)
    name = str(config.get("name") or config_path.stem)
    run_id = f"{name}_seed{seed}"
    if Path(run_id).name != run_id or "/" in name or not name:
        raise ValueError(f"Invalid experiment name {name!r}")
    run_dir = output / run_id
    if run_dir.resolve() != run_dir:
        raise ValueError(f"Refusing redirected run directory {run_dir}")
    config["results_dir"] = str(output)
    if parquet is not None:
        config["parquet_path"] = str(parquet.resolve())

    commit = get_git_commit()
    manifest = run_dir / "reproduction.json"
    metadata = {
        "kind": "fresh_reproduction",
        "source_commit": commit,
        "tracked_diff_sha256": hashlib.sha256(
            subprocess.check_output(["git", "diff", "--binary", "HEAD", "--"])
        ).hexdigest(),
        "config_file": str(config_path),
        "config_sha256": file_sha256(config_path),
        "seed": seed,
        "versions": get_library_versions(),
        "inputs_sha256": {
            key: file_sha256(Path(config[key]))
            for key in ("parquet_path", "split_path", "contracts_path")
            if config.get(key)
        },
    }

    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        try:
            prior = json.loads(manifest.read_text(encoding="utf-8"))
            if prior["status"] != "complete" or any(prior.get(k) != v for k, v in metadata.items()):
                raise ValueError("Run is partial or its provenance differs")
            if checkpoint_hashes(run_dir) != prior["checkpoint_sha256"]:
                raise ValueError("Checkpoint contents differ from the completed run")
            calibration = load_thresholds(run_dir / "calibration.json", *POINTS)
            if calibration != load_thresholds(run_dir / "best_model/calibration.json", *POINTS):
                raise ValueError("Checkpoint and run calibrations disagree")
            report = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            if report.get("run_id") != run_id or report.get("split") != "test":
                raise ValueError("Test results belong to a different run or split")
            if any(
                report["operating_points"][point]["threshold"] != calibration[point]
                for point in POINTS
            ):
                raise ValueError("Test thresholds differ from validation calibration")
            for artifact in (
                "meta.json",
                "preds_val.parquet",
                "preds_test.parquet",
                "test_eval_log.jsonl",
            ):
                if not (run_dir / artifact).is_file() or (run_dir / artifact).stat().st_size == 0:
                    raise ValueError(f"Missing or empty {artifact}")
        except (OSError, TypeError, KeyError, ValueError) as exc:
            raise RuntimeError(
                f"{run_dir} is archived, incomplete, or incompatible ({exc}). "
                "Choose a new reproduction directory to preserve the existing attempt."
            ) from exc
        print(f"[reproduce] complete; keeping existing checkpoint and test results in {run_dir}")
        return run_dir

    metadata.update(status="running", started_at=datetime.now(UTC).isoformat())
    atomic_write_text(manifest, json.dumps(metadata, indent=2) + "\n")
    try:
        train_run(config, config_path=config_path, seed=seed, run_id=run_id)
        calibrate_run(run_dir, target_recall=float(config.get("target_recall", 0.85)))
        load_thresholds(run_dir / "calibration.json", *POINTS)
        metadata["checkpoint_sha256"] = checkpoint_hashes(run_dir)
        evaluate_run(run_dir, split="test")
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    else:
        metadata["status"] = "complete"
    finally:
        metadata["finished_at"] = datetime.now(UTC).isoformat()
        atomic_write_text(manifest, json.dumps(metadata, indent=2) + "\n")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True, help="reproductions/<name>")
    parser.add_argument(
        "--parquet", type=Path, help="Override input with a separately rebuilt dataset"
    )
    args = parser.parse_args()
    try:
        reproduce(args.config, args.seed, args.out, parquet=args.parquet)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Reproduction failed: {exc}\n")


if __name__ == "__main__":
    main()
