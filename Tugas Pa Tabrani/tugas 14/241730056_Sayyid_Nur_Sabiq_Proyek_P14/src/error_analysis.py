"""Modul analisis kesalahan segmen dan inspeksi kasus anonim konkret."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.evaluation import wilson_ci_95


def compute_subgroup_performance(
    X_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    """Menghitung metrik per segmen termasuk ukuran sampel dan interval Wilson 95%."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)

    segments: list[tuple[str, pd.Series]] = [
        ("Contract = Month-to-month", X_df["Contract"] == "Month-to-month"),
        ("Contract = One year", X_df["Contract"] == "One year"),
        ("Contract = Two year", X_df["Contract"] == "Two year"),
        ("Tenure <= 24 bulan", X_df["tenure"] <= 24),
        ("Tenure > 24 bulan", X_df["tenure"] > 24),
        ("SeniorCitizen = 1", X_df["SeniorCitizen"] == 1),
        ("SeniorCitizen = 0", X_df["SeniorCitizen"] == 0),
        ("InternetService = Fiber optic", X_df["InternetService"] == "Fiber optic"),
    ]

    rows: list[dict[str, Any]] = []
    for label, mask in segments:
        idx = mask.to_numpy(dtype=bool)
        yt_s = y_t[idx]
        yp_s = y_p[idx]

        tn, fp, fn, tp = confusion_matrix(yt_s, yp_s, labels=[0, 1]).ravel()
        n_samples = int(idx.sum())
        n_churn = int(yt_s.sum())
        n_non_churn = n_samples - n_churn

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        miss_rate = fn / (tp + fn) if (tp + fn) > 0 else 0.0

        rec_ci_lo, rec_ci_hi = wilson_ci_95(int(tp), n_churn)
        sample_note = "Sampel churn kecil (<50)" if n_churn < 50 else "Sampel memadai"

        rows.append(
            {
                "Segmen": label,
                "Jumlah_Sampel": n_samples,
                "Jumlah_Churn": n_churn,
                "TP": int(tp),
                "FP": int(fp),
                "FN": int(fn),
                "TN": int(tn),
                "Recall": round(recall, 4),
                "Recall_95CI": f"[{rec_ci_lo:.3f}; {rec_ci_hi:.3f}]",
                "Precision": round(precision, 4),
                "False_Positive_Rate": round(fpr, 4),
                "Miss_Rate": round(miss_rate, 4),
                "Catatan_Sampel": f"{sample_note} (Non-churn={n_non_churn})",
            }
        )

    return pd.DataFrame(rows)


def extract_concrete_error_cases(
    X_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    """Mengambil 3 kasus anonim (FP, FN, Borderline) dengan deskripsi profil & hipotesis kualitatif."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    thr = np.asarray(thresholds, dtype=float)
    y_pred = (y_p >= thr).astype(int)

    df_case = X_df.copy().reset_index(drop=True)
    df_case["Actual_Churn"] = y_t
    df_case["Pred_Prob"] = np.round(y_p, 4)
    df_case["Applied_Threshold"] = np.round(thr, 2)
    df_case["Pred_Label"] = y_pred
    df_case["Abs_Dist_To_Threshold"] = np.abs(y_p - thr)

    selected_rows: list[dict[str, Any]] = []

    fp_pool = df_case[(df_case["Actual_Churn"] == 0) & (df_case["Pred_Label"] == 1)].sort_values(
        by="Pred_Prob", ascending=False
    )
    if not fp_pool.empty:
        r = fp_pool.iloc[0]
        selected_rows.append(
            {
                "Case_ID_Anonim": "CASE_FP_01",
                "Tipe_Kasus": "False Positive (High-Confidence)",
                "Actual_Churn": int(r["Actual_Churn"]),
                "Pred_Prob": float(r["Pred_Prob"]),
                "Threshold_Fold_Dipakai": float(r["Applied_Threshold"]),
                "Contract": r["Contract"],
                "tenure_bln": int(r["tenure"]),
                "MonthlyCharges": float(r["MonthlyCharges"]),
                "InternetService": r["InternetService"],
                "SeniorCitizen": int(r["SeniorCitizen"]),
                "Profil_Teramati_dan_Hipotesis_Kualitatif": (
                    f"Profil teramati: Contract={r['Contract']}, tenure={int(r['tenure'])} bln, "
                    f"Internet={r['InternetService']}, MonthlyCharges=${float(r['MonthlyCharges']):.2f}. "
                    "Hipotesis kualitatif (bukan bukti atribusi SHAP/koefisien): profil fitur ini "
                    "sering muncul pada kelas Churn=Yes di data latih meskipun akun aktual berstatus No."
                ),
            }
        )

    fn_pool = df_case[(df_case["Actual_Churn"] == 1) & (df_case["Pred_Label"] == 0)].sort_values(
        by="Pred_Prob", ascending=True
    )
    if not fn_pool.empty:
        r = fn_pool.iloc[0]
        selected_rows.append(
            {
                "Case_ID_Anonim": "CASE_FN_01",
                "Tipe_Kasus": "False Negative (Missed Churn)",
                "Actual_Churn": int(r["Actual_Churn"]),
                "Pred_Prob": float(r["Pred_Prob"]),
                "Threshold_Fold_Dipakai": float(r["Applied_Threshold"]),
                "Contract": r["Contract"],
                "tenure_bln": int(r["tenure"]),
                "MonthlyCharges": float(r["MonthlyCharges"]),
                "InternetService": r["InternetService"],
                "SeniorCitizen": int(r["SeniorCitizen"]),
                "Profil_Teramati_dan_Hipotesis_Kualitatif": (
                    f"Profil teramati: Contract={r['Contract']}, tenure={int(r['tenure'])} bln, "
                    f"Internet={r['InternetService']}, MonthlyCharges=${float(r['MonthlyCharges']):.2f}. "
                    "Hipotesis kualitatif (bukan bukti atribusi SHAP/koefisien): profil kontrak panjang/"
                    "tenure tinggi umumnya berasosiasi dengan status No sehingga probabilitas skor rendah."
                ),
            }
        )

    border_pool = df_case.sort_values(by="Abs_Dist_To_Threshold", ascending=True)
    if not border_pool.empty:
        r = border_pool.iloc[0]
        selected_rows.append(
            {
                "Case_ID_Anonim": "CASE_AMB_01",
                "Tipe_Kasus": "Borderline / Ambigu Dekat Threshold",
                "Actual_Churn": int(r["Actual_Churn"]),
                "Pred_Prob": float(r["Pred_Prob"]),
                "Threshold_Fold_Dipakai": float(r["Applied_Threshold"]),
                "Contract": r["Contract"],
                "tenure_bln": int(r["tenure"]),
                "MonthlyCharges": float(r["MonthlyCharges"]),
                "InternetService": r["InternetService"],
                "SeniorCitizen": int(r["SeniorCitizen"]),
                "Profil_Teramati_dan_Hipotesis_Kualitatif": (
                    f"Profil teramati: Contract={r['Contract']}, tenure={int(r['tenure'])} bln, "
                    f"Internet={r['InternetService']}, MonthlyCharges=${float(r['MonthlyCharges']):.2f}. "
                    "Hipotesis kualitatif (bukan bukti atribusi SHAP/koefisien): nilai probabilitas berada "
                    "sangat dekat ambang fold sehingga keputusan klasifikasi sensitif terhadap perubahan kecil."
                ),
            }
        )

    return pd.DataFrame(selected_rows)
