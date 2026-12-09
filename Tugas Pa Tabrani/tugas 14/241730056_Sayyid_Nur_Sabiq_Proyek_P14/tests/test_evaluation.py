"""Pengujian perhitungan metrik, biaya simulasi, rentang penuh threshold, dan fallback."""

from __future__ import annotations

import numpy as np

from src.evaluation import evaluate_binary_predictions
from src.threshold_analysis import select_threshold_from_calibration_split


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
    assert res["TP"] == 2
    assert res["FN"] == 1
    assert res["FP"] == 1
    assert res["TN"] == 2
    assert res["TP"] + res["FP"] + res["TN"] + res["FN"] == len(y_true)
    assert np.isclose(res["Flag_Rate_Pct"], (3 / 6) * 100.0)
    assert np.isclose(res["Expected_Cost_USD"], 1 * 20.0 + 1 * 120.0)
    assert 0.0 <= res["ROC_AUC"] <= 1.0
    assert 0.0 <= res["Average_Precision"] <= 1.0


def test_threshold_selection_full_range_and_fallback_minimizes_flag_rate() -> None:
    rng = np.random.default_rng(42)
    y_cal = np.array([0] * 70 + [1] * 30)
    probs = np.where(y_cal == 1, rng.uniform(0.35, 0.90, size=100), rng.uniform(0.05, 0.45, size=100))

    sel = select_threshold_from_calibration_split(
        y_cal=y_cal,
        cal_probs=probs,
        max_capacity_pct=40.0,
        cost_fp=20.0,
        cost_fn=120.0,
    )
    assert sel.cal_flag_rate_pct <= 40.0
    assert 0.0 <= sel.selected_threshold <= 1.0

    # Pada rentang penuh [0.00, 1.00], probabilitas 0.95 tetap feasible (flag_rate = 0% pada t >= 0.96)
    sel_high_feasible = select_threshold_from_calibration_split(
        y_cal=y_cal,
        cal_probs=np.full(100, 0.95),
        max_capacity_pct=40.0,
    )
    assert sel_high_feasible.cal_flag_rate_pct == 0.0
    assert sel_high_feasible.selected_threshold >= 0.96
    assert "fallback" not in sel_high_feasible.rule_used

    # Uji fallback sejati: 70% sampel bernilai 1.00 dan 30% bernilai 0.99.
    # Pada rentang [0.00, 1.00], flag rate minimum yang dapat dicapai adalah 70.0% (di t = 1.00).
    extreme_probs = np.array([0.99] * 30 + [1.00] * 70)
    sel_fb = select_threshold_from_calibration_split(
        y_cal=y_cal,
        cal_probs=extreme_probs,
        max_capacity_pct=40.0,
    )
    assert "fallback" in sel_fb.rule_used
    assert sel_fb.selected_threshold == 1.00
    assert np.isclose(sel_fb.cal_flag_rate_pct, 70.0)
