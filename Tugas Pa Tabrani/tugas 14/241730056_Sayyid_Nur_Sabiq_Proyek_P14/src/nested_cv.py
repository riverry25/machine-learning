"""Implementasi Nested Cross-Validation (5-Fold Outer x 3-Fold Inner) yang adil."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from src.churn_pipeline import ModelSpec, build_model_specs, build_pipeline_for_spec
from src.config import (
    CRM_CAPACITY_MAX_PCT,
    INNER_FOLDS,
    OUTER_FOLDS,
    SEED,
    SIMULATION_COST_FN_USD,
    SIMULATION_COST_FP_USD,
    THRESHOLD_DEFAULT,
    THRESHOLD_HISTORICAL_P11,
)
from src.evaluation import evaluate_binary_predictions
from src.threshold_analysis import select_threshold_from_outer_train_oof


@dataclass
class NestedCVOutputs:
    """Wadah keluaran terstruktur dari eksekusi Nested Cross-Validation."""

    summary_df: pd.DataFrame
    per_fold_df: pd.DataFrame
    threshold_ops_df: pd.DataFrame
    oof_probs_by_model: dict[str, np.ndarray]
    oof_selected_thresholds_by_model: dict[str, np.ndarray]
    best_params_per_model_fold: dict[str, list[dict[str, Any]]]
    convergence_warnings_log: list[dict[str, Any]]


def run_nested_cross_validation(
    X_dev: pd.DataFrame,
    y_dev: pd.Series | np.ndarray,
    seed: int = SEED,
    outer_splits: int = OUTER_FOLDS,
    inner_splits: int = INNER_FOLDS,
    numeric_impute_strategy: str = "median",
) -> NestedCVOutputs:
    """Menjalankan Nested Cross-Validation lengkap dengan seleksi threshold bebas leakage.

    Pada setiap outer fold:
    - Model yang tunable menjalani GridSearchCV (inner_splits=3, 12 kandidat) hanya di outer-train.
    - Threshold operasional dipilih dari prediksi inner-OOF pada outer-train (<= 40% CRM).
    - Evaluasi dilakukan pada outer-validation pada t=0.50, t_terpilih, dan t=0.30 (referensi historis).
    """
    y_dev_arr = np.asarray(y_dev, dtype=int)
    outer_cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    specs: list[ModelSpec] = build_model_specs(seed=seed, numeric_impute_strategy=numeric_impute_strategy)

    summary_rows: list[dict[str, Any]] = []
    per_fold_rows: list[dict[str, Any]] = []
    threshold_ops_rows: list[dict[str, Any]] = []
    oof_probs_by_model: dict[str, np.ndarray] = {}
    oof_selected_thresholds_by_model: dict[str, np.ndarray] = {}
    best_params_log: dict[str, list[dict[str, Any]]] = {}
    warning_log: list[dict[str, Any]] = []

    outer_indices = list(outer_cv.split(X_dev, y_dev_arr))

    for spec in specs:
        oof_probs = np.zeros(len(X_dev), dtype=float)
        oof_thr_selected = np.zeros(len(X_dev), dtype=float)
        fold_best_params: list[dict[str, Any]] = []
        fold_metrics_default: list[dict[str, Any]] = []
        fold_metrics_selected: list[dict[str, Any]] = []
        fold_metrics_hist030: list[dict[str, Any]] = []
        fold_times: list[float] = []

        for fold_idx, (train_idx, val_idx) in enumerate(outer_indices, start=1):
            # Pastikan tidak ada irisan antara outer-train dan outer-validation
            assert set(train_idx).isdisjoint(set(val_idx)), "Overlap outer train/val terdeteksi!"

            X_tr = X_dev.iloc[train_idx]
            y_tr = y_dev_arr[train_idx]
            X_va = X_dev.iloc[val_idx]
            y_va = y_dev_arr[val_idx]

            base_pipe = build_pipeline_for_spec(spec, numeric_impute_strategy=numeric_impute_strategy)

            t_start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always", ConvergenceWarning)

                if spec.is_tunable and spec.param_grid is not None:
                    search = GridSearchCV(
                        estimator=base_pipe,
                        param_grid=spec.param_grid,
                        cv=inner_cv,
                        scoring="roc_auc",
                        n_jobs=1,
                        refit=True,
                    )
                    search.fit(X_tr, y_tr)
                    best_estimator = search.best_estimator_
                    chosen_params = dict(search.best_params_)
                    inner_cv_auc = float(search.best_score_)
                else:
                    best_estimator = base_pipe.fit(X_tr, y_tr)
                    chosen_params = {"strategy": "most_frequent"}
                    inner_cv_auc = 0.5000

                # Prediksi OOF pada outer-training untuk memilih threshold secara bebas leakage
                inner_oof_probs = cross_val_predict(
                    clone(best_estimator),
                    X_tr,
                    y_tr,
                    cv=inner_cv,
                    method="predict_proba",
                    n_jobs=1,
                )[:, 1]

            elapsed_fold = time.perf_counter() - t_start
            fold_times.append(elapsed_fold)

            conv_count = sum(1 for w in caught_warnings if issubclass(w.category, ConvergenceWarning))
            if conv_count > 0:
                warning_log.append(
                    {
                        "Model": spec.display_name,
                        "Outer_Fold": fold_idx,
                        "ConvergenceWarning_Count": int(conv_count),
                        "Sample_Message": str(caught_warnings[0].message),
                    }
                )

            thr_sel = select_threshold_from_outer_train_oof(
                y_outer_train=y_tr,
                oof_train_probs=inner_oof_probs,
                max_capacity_pct=CRM_CAPACITY_MAX_PCT,
                cost_fp=SIMULATION_COST_FP_USD,
                cost_fn=SIMULATION_COST_FN_USD,
            )

            prob_va = best_estimator.predict_proba(X_va)[:, 1]
            oof_probs[val_idx] = prob_va
            oof_thr_selected[val_idx] = thr_sel.selected_threshold

            m_def = evaluate_binary_predictions(y_va, prob_va, threshold=THRESHOLD_DEFAULT)
            m_sel = evaluate_binary_predictions(y_va, prob_va, threshold=thr_sel.selected_threshold)
            m_hist = evaluate_binary_predictions(y_va, prob_va, threshold=THRESHOLD_HISTORICAL_P11)

            fold_metrics_default.append(m_def)
            fold_metrics_selected.append(m_sel)
            fold_metrics_hist030.append(m_hist)
            fold_best_params.append({"outer_fold": fold_idx, "inner_auc": inner_cv_auc, "params": chosen_params})

            per_fold_rows.append(
                {
                    "Model": spec.display_name,
                    "Outer_Fold": fold_idx,
                    "Inner_Best_ROC_AUC": round(inner_cv_auc, 4),
                    "Outer_ROC_AUC": round(m_def["ROC_AUC"], 4),
                    "Outer_PR_AUC": round(m_def["PR_AUC"], 4),
                    "Outer_Brier": round(m_def["Brier_Score"], 4),
                    "Outer_LogLoss": round(m_def["Log_Loss"], 4),
                    "Outer_ECE": round(m_def["ECE_10Bin"], 4),
                    "F1_t050": round(m_def["F1_Score"], 4),
                    "Recall_t050": round(m_def["Recall"], 4),
                    "Precision_t050": round(m_def["Precision"], 4),
                    "Balanced_Acc_t050": round(m_def["Balanced_Accuracy"], 4),
                    "Selected_Threshold_OOF": thr_sel.selected_threshold,
                    "Selection_Rule": thr_sel.rule_used,
                    "F1_Selected": round(m_sel["F1_Score"], 4),
                    "Recall_Selected": round(m_sel["Recall"], 4),
                    "Flag_Rate_Selected_Pct": round(m_sel["Flag_Rate_Pct"], 2),
                    "Sim_Cost_Selected_USD": round(m_sel["Expected_Cost_USD"], 2),
                    "Sim_Cost_t050_USD": round(m_def["Expected_Cost_USD"], 2),
                    "Sim_Cost_Hist_t030_USD": round(m_hist["Expected_Cost_USD"], 2),
                    "Fold_Total_Time_Sec": round(elapsed_fold, 3),
                    "Best_Params": str(chosen_params),
                }
            )

            for label_mode, m_obj in [
                ("Default (t=0.50)", m_def),
                ("OOF Outer-Train Selected", m_sel),
                ("Historical Ref (t=0.30)", m_hist),
            ]:
                threshold_ops_rows.append(
                    {
                        "Model": spec.display_name,
                        "Outer_Fold": fold_idx,
                        "Mode": label_mode,
                        "Threshold": m_obj["Threshold"],
                        "TP": m_obj["TP"],
                        "FP": m_obj["FP"],
                        "TN": m_obj["TN"],
                        "FN": m_obj["FN"],
                        "Precision": round(m_obj["Precision"], 4),
                        "Recall": round(m_obj["Recall"], 4),
                        "F1": round(m_obj["F1_Score"], 4),
                        "Flag_Rate_Pct": round(m_obj["Flag_Rate_Pct"], 2),
                        "Expected_Cost_USD": round(m_obj["Expected_Cost_USD"], 2),
                        "CRM_Capacity_Pct": CRM_CAPACITY_MAX_PCT,
                    }
                )

        oof_probs_by_model[spec.key] = oof_probs
        oof_selected_thresholds_by_model[spec.key] = oof_thr_selected
        best_params_log[spec.key] = fold_best_params

        aucs = [m["ROC_AUC"] for m in fold_metrics_default]
        prs = [m["PR_AUC"] for m in fold_metrics_default]
        f1s = [m["F1_Score"] for m in fold_metrics_default]
        recs = [m["Recall"] for m in fold_metrics_default]
        precs = [m["Precision"] for m in fold_metrics_default]
        bals = [m["Balanced_Accuracy"] for m in fold_metrics_default]
        briers = [m["Brier_Score"] for m in fold_metrics_default]
        losses = [m["Log_Loss"] for m in fold_metrics_default]
        eces = [m["ECE_10Bin"] for m in fold_metrics_default]

        # Kolom wajib sesuai spesifikasi §5.5 + informasi tambahan berguna
        summary_rows.append(
            {
                "Model": spec.display_name,
                "ROC-AUC Mean": round(float(np.mean(aucs)), 4),
                "ROC-AUC Std": round(float(np.std(aucs, ddof=1)), 4),
                "PR-AUC Mean": round(float(np.mean(prs)), 4),
                "F1 Mean": round(float(np.mean(f1s)), 4),
                "Recall Mean": round(float(np.mean(recs)), 4),
                "Precision Mean": round(float(np.mean(precs)), 4),
                "Balanced Accuracy": round(float(np.mean(bals)), 4),
                "Fit Time": round(float(np.mean(fold_times)), 3),
                "Brier Mean": round(float(np.mean(briers)), 4),
                "LogLoss Mean": round(float(np.mean(losses)), 4),
                "ECE Mean": round(float(np.mean(eces)), 4),
                "Total_5Fold_Time_Sec": round(float(np.sum(fold_times)), 2),
            }
        )

    return NestedCVOutputs(
        summary_df=pd.DataFrame(summary_rows),
        per_fold_df=pd.DataFrame(per_fold_rows),
        threshold_ops_df=pd.DataFrame(threshold_ops_rows),
        oof_probs_by_model=oof_probs_by_model,
        oof_selected_thresholds_by_model=oof_selected_thresholds_by_model,
        best_params_per_model_fold=best_params_log,
        convergence_warnings_log=warning_log,
    )
