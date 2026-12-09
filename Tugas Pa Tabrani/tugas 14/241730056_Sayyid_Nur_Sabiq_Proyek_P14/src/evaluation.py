"""Modul perhitungan metrik diskriminasi, probabilitas, dan biaya klasifikasi."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import SIMULATION_COST_FN_USD, SIMULATION_COST_FP_USD


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Menghitung Expected Calibration Error (ECE) uniform n-bin tanpa mengklaim kalibrasi."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(y_true_arr)
    for idx in range(n_bins):
        low, high = bins[idx], bins[idx + 1]
        if idx < n_bins - 1:
            mask = (y_prob_arr >= low) & (y_prob_arr < high)
        else:
            mask = (y_prob_arr >= low) & (y_prob_arr <= high)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(y_prob_arr[mask].mean())
            avg_acc = float(y_true_arr[mask].mean())
            ece += (count / total) * abs(avg_acc - avg_conf)
    return float(ece)


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    cost_fp: float = SIMULATION_COST_FP_USD,
    cost_fn: float = SIMULATION_COST_FN_USD,
) -> dict[str, Any]:
    """Menghitung seluruh metrik peringkat, kalibrasi mentah, dan klasifikasi pada threshold."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    y_pred = (y_p >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()
    total = int(len(y_t))
    flag_rate_pct = ((tp + fp) / total) * 100.0 if total > 0 else 0.0
    sim_cost = float(fp * cost_fp + fn * cost_fn)

    # Clip log_loss eps ringan untuk probabilitas ekstrem 0/1 dari DummyClassifier
    y_p_clipped = np.clip(y_p, 1e-15, 1.0 - 1e-15)

    return {
        "Threshold": round(float(threshold), 2),
        "ROC_AUC": float(roc_auc_score(y_t, y_p)),
        "PR_AUC": float(average_precision_score(y_t, y_p)),
        "Brier_Score": float(brier_score_loss(y_t, y_p)),
        "Log_Loss": float(log_loss(y_t, y_p_clipped, labels=[0, 1])),
        "ECE_10Bin": float(compute_ece(y_t, y_p, n_bins=10)),
        "Accuracy": float(accuracy_score(y_t, y_pred)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_t, y_pred)),
        "Precision": float(precision_score(y_t, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_t, y_pred, zero_division=0)),
        "F1_Score": float(f1_score(y_t, y_pred, zero_division=0)),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "Flag_Rate_Pct": float(flag_rate_pct),
        "Expected_Cost_USD": sim_cost,
    }


def wilson_ci_95(successes: int, n_trials: int) -> tuple[float, float]:
    """Menghitung 95% Wilson score interval untuk proporsi dengan ukuran sampel kecil."""
    if n_trials == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / n_trials
    denom = 1.0 + (z**2) / n_trials
    center = (p + (z**2) / (2.0 * n_trials)) / denom
    margin = (z * np.sqrt((p * (1.0 - p) + (z**2) / (4.0 * n_trials)) / n_trials)) / denom
    return (max(0.0, float(center - margin)), min(1.0, float(center + margin)))
