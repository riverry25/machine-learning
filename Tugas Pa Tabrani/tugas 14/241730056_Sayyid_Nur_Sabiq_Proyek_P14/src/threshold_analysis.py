"""Modul seleksi threshold tanpa kebocoran data dan simulasi biaya asimetris CRM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CRM_CAPACITY_MAX_PCT,
    SIMULATION_COST_FN_USD,
    SIMULATION_COST_FP_USD,
    THRESHOLD_GRID,
)


@dataclass(frozen=True)
class ThresholdSelectionResult:
    """Hasil seleksi threshold berbasis prediksi OOF pada data outer-training."""

    selected_threshold: float
    rule_used: str
    train_flag_rate_pct: float
    train_expected_cost_usd: float


def compute_threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
    cost_fp: float = SIMULATION_COST_FP_USD,
    cost_fn: float = SIMULATION_COST_FN_USD,
) -> pd.DataFrame:
    """Menghitung metrik simulasi biaya & flag rate secara vektorisasi untuk grid threshold."""
    if thresholds is None:
        start, stop, step = THRESHOLD_GRID
        thresholds = np.round(np.arange(start, stop + step / 2.0, step), 2)

    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    total = len(y_t)
    pos_total = int(y_t.sum())

    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        pred = (y_p >= thr).astype(int)
        tp = int(((pred == 1) & (y_t == 1)).sum())
        fp = int(((pred == 1) & (y_t == 0)).sum())
        fn = int(pos_total - tp)
        tn = int((total - pos_total) - fp)

        flag_rate_pct = ((tp + fp) / total) * 100.0 if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        expected_cost = float(fp * cost_fp + fn * cost_fn)

        rows.append(
            {
                "Threshold": float(thr),
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "Flag_Rate_Pct": flag_rate_pct,
                "Expected_Cost_USD": expected_cost,
                "Within_CRM_Capacity": bool(flag_rate_pct <= CRM_CAPACITY_MAX_PCT),
            }
        )

    return pd.DataFrame(rows)


def select_threshold_from_outer_train_oof(
    y_outer_train: np.ndarray,
    oof_train_probs: np.ndarray,
    max_capacity_pct: float = CRM_CAPACITY_MAX_PCT,
    cost_fp: float = SIMULATION_COST_FP_USD,
    cost_fn: float = SIMULATION_COST_FN_USD,
) -> ThresholdSelectionResult:
    """Memilih threshold optimal hanya dari prediksi OOF outer-training (tanpa melihat outer-val).

    Aturan seleksi:
    1. Pilih kandidat threshold dengan flag_rate <= max_capacity_pct (40%) yang
       menghasilkan expected simulation cost terendah. Jika seri, pilih recall tertinggi
       lalu threshold terbesar agar tidak boros kuota.
    2. Fallback jika tidak ada threshold yang memenuhi <= 40%: pilih threshold dengan
       flag_rate terendah (pelanggaran kapasitas paling kecil), kemudian biaya terendah.
    """
    sweep_df = compute_threshold_sweep(
        y_true=y_outer_train,
        y_prob=oof_train_probs,
        cost_fp=cost_fp,
        cost_fn=cost_fn,
    )

    feasible = sweep_df[sweep_df["Flag_Rate_Pct"] <= max_capacity_pct].copy()
    if not feasible.empty:
        feasible = feasible.sort_values(
            by=["Expected_Cost_USD", "Recall", "Threshold"],
            ascending=[True, False, False],
        )
        chosen = feasible.iloc[0]
        rule_used = f"min_cost_within_capacity_{max_capacity_pct:.0f}pct"
    else:
        fallback = sweep_df.sort_values(
            by=["Flag_Rate_Pct", "Expected_Cost_USD", "Threshold"],
            ascending=[True, True, False],
        )
        chosen = fallback.iloc[0]
        rule_used = "fallback_min_flag_rate_exceeding_capacity"

    return ThresholdSelectionResult(
        selected_threshold=round(float(chosen["Threshold"]), 2),
        rule_used=rule_used,
        train_flag_rate_pct=round(float(chosen["Flag_Rate_Pct"]), 2),
        train_expected_cost_usd=round(float(chosen["Expected_Cost_USD"]), 2),
    )
