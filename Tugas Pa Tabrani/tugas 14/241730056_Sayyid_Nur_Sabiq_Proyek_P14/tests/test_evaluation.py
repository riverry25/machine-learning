"""Pengujian perhitungan metrik, biaya simulasi, flag rate, dan seleksi threshold."""

from __future__ import annotations

import numpy as np

from src.evaluation import evaluate_binary_predictions
from src.threshold_analysis import select_threshold_from_outer_train_oof


def test_metrics_cost_and_flag_rate_exactness() -> None:
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_prob = np.array([0.9, 0.2, 0.8, 0.1, 0.6, 0.3])

    res = evaluate_binary_predictions(
        y_true=y_true,
        y_prob=y_prob,
        threshold=0.50,
        cost_fp=20.0,
        cost_fn=120.0,
    )
    # Prediksi pada t=0.50 -> [1, 0, 1, 0, 1, 0] => TP=2, FN=1, FP=1, TN=2
    assert res["TP"] == 2
    assert res["FN"] == 1
    assert res["FP"] == 1
    assert res["TN"] == 2
    assert res["TP"] + res["FP"] + res["TN"] + res["FN"] == len(y_true)
    assert np.isclose(res["Flag_Rate_Pct"], (3 / 6) * 100.0)
    assert np.isclose(res["Expected_Cost_USD"], 1 * 20.0 + 1 * 120.0)
    assert 0.0 <= res["ROC_AUC"] <= 1.0
    assert 0.0 <= res["PR_AUC"] <= 1.0


def test_threshold_selection_respects_capacity_and_fallback() -> None:
    rng = np.random.default_rng(42)
    y_train = np.array([0] * 70 + [1] * 30)
    probs = np.where(y_train == 1, rng.uniform(0.35, 0.90, size=100), rng.uniform(0.05, 0.45, size=100))

    sel = select_threshold_from_outer_train_oof(
        y_outer_train=y_train,
        oof_train_probs=probs,
        max_capacity_pct=40.0,
        cost_fp=20.0,
        cost_fn=120.0,
    )
    assert sel.train_flag_rate_pct <= 40.0
    assert 0.10 <= sel.selected_threshold <= 0.80

    # Uji skenario fallback bila semua probabilitas tinggi (>= 0.90) melampaui kuota 40%
    high_probs = np.full(100, 0.95)
    sel_fb = select_threshold_from_outer_train_oof(
        y_outer_train=y_train,
        oof_train_probs=high_probs,
        max_capacity_pct=40.0,
    )
    assert "fallback" in sel_fb.rule_used
