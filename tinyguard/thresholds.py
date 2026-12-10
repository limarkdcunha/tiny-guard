"""Strict loading of calibrated violation-probability thresholds."""

import json
import math
from pathlib import Path


def validate_threshold(value: object, *, source: str) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value):
        raise ValueError(f"{source}: expected a finite numeric threshold in [0, 1], got {value!r}")
    return float(value)


def load_thresholds(path: Path, *operating_points: str) -> dict[str, float]:
    try:
        calibration = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Calibration file missing: {path}. Calibrate the checkpoint first."
        ) from exc
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"Malformed calibration JSON in {path}: {exc}") from exc
    if not isinstance(calibration, dict):
        raise ValueError(f"Malformed calibration in {path}: expected an object")

    thresholds = {}
    for point in operating_points:
        if point not in calibration:
            raise ValueError(f"Operating point {point!r} unavailable in {path}")
        entry = calibration[point]
        if not isinstance(entry, dict) or "threshold" not in entry:
            raise ValueError(f"Malformed operating point {point!r} in {path}: missing threshold")
        thresholds[point] = validate_threshold(entry["threshold"], source=f"{path} ({point})")
    return thresholds
