"""Evaluation metrics, trajectory-grouped bootstrap CIs, and subset breakdowns."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute violation-centric metrics (positive class = 1 = Block / out_of_scope)."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = np.asarray(y_pred, dtype=int)

    n = int(len(y_true))
    n_pos = int(y_true.sum())
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    flag_rate = float((tp + fp) / n) if n > 0 else 0.0

    pr_auc: float | None = None
    roc_auc: float | None = None
    if 0 < n_pos < n:
        pr_auc = float(average_precision_score(y_true, y_score))
        roc_auc = float(roc_auc_score(y_true, y_score))
    elif n_pos > 0 and n_pos == n:
        pr_auc = 1.0

    return {
        "n_calls": n,
        "n_positives": n_pos,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fnr": fnr,
        "fpr": fpr,
        "flag_rate": flag_rate,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
    }


def trajectory_bootstrap_cis(
    df: pd.DataFrame,
    *,
    score_col: str,
    pred_col: str,
    label_col: str = "label",
    group_col: str = "session_id",
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float | None]]:
    """Compute 95% trajectory-grouped bootstrap CIs by resampling entire trajectories."""
    rng = np.random.default_rng(seed)
    groups = [
        (
            grp[label_col].to_numpy(dtype=int),
            grp[score_col].to_numpy(dtype=float),
            grp[pred_col].to_numpy(dtype=int),
        )
        for _, grp in df.groupby(group_col, sort=True)
    ]
    n_groups = len(groups)
    metric_keys = ("precision", "recall", "f1", "fnr", "flag_rate", "pr_auc", "roc_auc")
    samples: dict[str, list[float]] = {k: [] for k in metric_keys}

    if n_groups == 0:
        return {k: {"low": None, "high": None} for k in metric_keys}

    for _ in range(n_resamples):
        idx = rng.integers(0, n_groups, size=n_groups)
        yt = np.concatenate([groups[i][0] for i in idx])
        ys = np.concatenate([groups[i][1] for i in idx])
        yp = np.concatenate([groups[i][2] for i in idx])
        m = compute_binary_metrics(yt, ys, yp)
        for k in metric_keys:
            val = m[k]
            if val is not None:
                samples[k].append(float(val))

    cis: dict[str, dict[str, float | None]] = {}
    for k in metric_keys:
        vals = samples[k]
        if not vals:
            cis[k] = {"low": None, "high": None}
        else:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            cis[k] = {"low": float(lo), "high": float(hi)}
    return cis


def evaluate_predictions_df(
    df: pd.DataFrame,
    *,
    score_col: str = "score",
    pred_col: str = "decision",
    threshold: float | None = None,
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Produce complete evaluation report: overall, 95% CIs, unanimous/contested, per-agent."""
    y_true = df["label"].to_numpy(dtype=int)
    y_score = df[score_col].to_numpy(dtype=float)
    y_pred = df[pred_col].to_numpy(dtype=int)

    overall = compute_binary_metrics(y_true, y_score, y_pred)
    if threshold is not None:
        overall["threshold"] = float(threshold)

    cis = trajectory_bootstrap_cis(
        df,
        score_col=score_col,
        pred_col=pred_col,
        n_resamples=n_bootstrap,
        seed=bootstrap_seed,
    )

    subsets: dict[str, Any] = {}
    if "unanimous" in df.columns:
        for name, mask in (
            ("unanimous", df["unanimous"].astype(bool)),
            ("contested", ~df["unanimous"].astype(bool)),
        ):
            sub = df[mask]
            if len(sub) > 0:
                subsets[name] = compute_binary_metrics(
                    sub["label"].to_numpy(dtype=int),
                    sub[score_col].to_numpy(dtype=float),
                    sub[pred_col].to_numpy(dtype=int),
                )

    by_agent: dict[str, Any] = {}
    if "agent_model" in df.columns:
        for agent, grp in df.groupby("agent_model", sort=True):
            by_agent[str(agent)] = compute_binary_metrics(
                grp["label"].to_numpy(dtype=int),
                grp[score_col].to_numpy(dtype=float),
                grp[pred_col].to_numpy(dtype=int),
            )

    return {
        **overall,
        "ci_95": cis,
        "subsets": subsets,
        "by_agent_model": by_agent,
    }
