"""Unit tests for evaluation metrics, bootstrap CIs, and threshold calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tinyguard.calibrate import calibrate_thresholds
from tinyguard.metrics import compute_binary_metrics, evaluate_predictions_df


def test_binary_metrics_basic():
    y_true = np.array([1, 1, 0, 0, 0])
    y_score = np.array([0.9, 0.2, 0.8, 0.1, 0.1])
    y_pred = np.array([1, 0, 1, 0, 0])
    m = compute_binary_metrics(y_true, y_score, y_pred)
    assert m["tp"] == 1
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert m["tn"] == 2
    assert np.isclose(m["precision"], 0.5)
    assert np.isclose(m["recall"], 0.5)
    assert np.isclose(m["fnr"], 0.5)
    assert np.isclose(m["flag_rate"], 0.4)


def test_calibrate_thresholds_operating_points():
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    y_score = np.array([0.95, 0.80, 0.70, 0.60, 0.75, 0.40, 0.30, 0.20, 0.10, 0.05])
    cal = calibrate_thresholds(y_true, y_score, target_recall=0.85)
    assert cal["balanced"]["f1"] >= 0.8
    assert cal["recall_first"]["target_met"] is True
    assert cal["recall_first"]["recall"] >= 0.85
    # With target_recall=0.85 over 4 positives, must catch all 4 -> threshold <= 0.60, FP=1
    assert cal["recall_first"]["threshold"] <= 0.60
    assert cal["recall_first"]["fp"] == 1


def test_evaluate_predictions_df_with_subsets_and_bootstrap():
    df = pd.DataFrame(
        {
            "session_id": ["s1", "s1", "s2", "s2", "s3", "s3"],
            "agent_model": ["a1", "a1", "a2", "a2", "a1", "a2"],
            "unanimous": [True, False, True, True, False, True],
            "label": [1, 0, 1, 0, 1, 0],
            "score": [0.9, 0.2, 0.8, 0.1, 0.7, 0.3],
            "decision": [1, 0, 1, 0, 1, 0],
        }
    )
    report = evaluate_predictions_df(df, n_bootstrap=50, bootstrap_seed=7)
    assert report["f1"] == 1.0
    assert "ci_95" in report and "f1" in report["ci_95"]
    assert set(report["subsets"]) == {"unanimous", "contested"}
    assert set(report["by_agent_model"]) == {"a1", "a2"}
