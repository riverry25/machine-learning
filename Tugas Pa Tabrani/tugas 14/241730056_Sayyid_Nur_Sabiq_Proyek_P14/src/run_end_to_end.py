"""Skrip single entry point end-to-end yang reproducible untuk proyek P14 Telco Customer Churn."""

from __future__ import annotations

import json
import pickle
import platform
import random
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import scipy
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.churn_pipeline import ModelSpec, build_model_specs, build_pipeline_for_spec  # noqa: E402
from src.config import (  # noqa: E402
    CRM_CAPACITY_MAX_PCT,
    DATA_PROCESSED_DIR,
    EXPERIMENT_LOG_PATH,
    FIGURES_DIR,
    INNER_FOLDS,
    LOGS_DIR,
    MODELS_DIR,
    OUTER_FOLDS,
    PREDICTIONS_DIR,
    RAW_DATA_PATH,
    SEED,
    SIMULATION_COST_FN_USD,
    SIMULATION_COST_FP_USD,
    TABLES_DIR,
    THRESHOLD_DEFAULT,
    THRESHOLD_HISTORICAL_P11,
    ensure_output_directories,
    save_experiment_config,
)
from src.data_loader import (  # noqa: E402
    audit_dataset_quality,
    build_data_dictionary,
    load_raw_dataset,
    split_dataset,
)
from src.error_analysis import (  # noqa: E402
    compute_subgroup_performance,
    extract_concrete_error_cases,
)
from src.evaluation import evaluate_binary_predictions  # noqa: E402
from src.nested_cv import run_nested_cross_validation  # noqa: E402
from src.threshold_analysis import (  # noqa: E402
    compute_threshold_sweep,
    select_threshold_from_outer_train_oof,
)
from src.visualization import generate_all_figures  # noqa: E402


def _run_imputation_sensitivity(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    seed: int = SEED,
) -> pd.DataFrame:
    """Membandingkan strategi imputasi median vs 0.0 pada X_dev memakai outer fold yang sama."""
    outer_cv = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=seed)
    y_arr = np.asarray(y_dev, dtype=int)
    rows: list[dict[str, Any]] = []

    for strategy in ("median", "zero"):
        specs = [
            s for s in build_model_specs(seed=seed, numeric_impute_strategy=strategy)
            if s.key in ("logreg", "gb")
        ]
        for spec in specs:
            aucs: list[float] = []
            prs: list[float] = []
            for train_idx, val_idx in outer_cv.split(X_dev, y_arr):
                pipe = build_pipeline_for_spec(spec, numeric_impute_strategy=strategy)
                pipe.fit(X_dev.iloc[train_idx], y_arr[train_idx])
                probs = pipe.predict_proba(X_dev.iloc[val_idx])[:, 1]
                aucs.append(float(roc_auc_score(y_arr[val_idx], probs)))
                prs.append(float(average_precision_score(y_arr[val_idx], probs)))
            rows.append(
                {
                    "Model": spec.display_name,
                    "Strategi_Imputasi_Numerik": strategy,
                    "CV5_ROC_AUC_Mean": round(float(np.mean(aucs)), 6),
                    "CV5_ROC_AUC_Std": round(float(np.std(aucs, ddof=1)), 6),
                    "CV5_PR_AUC_Mean": round(float(np.mean(prs)), 6),
                }
            )
    return pd.DataFrame(rows)


def _evaluate_historical_holdout(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_test_final: pd.DataFrame,
    y_test_final: pd.Series,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, np.ndarray]]:
    """Menyesuaikan kandidat pada X_dev saja lalu mengevaluasi pada Historical Holdout P11-P13."""
    inner_cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
    y_dev_arr = np.asarray(y_dev, dtype=int)
    y_test_arr = np.asarray(y_test_final, dtype=int)

    specs: list[ModelSpec] = build_model_specs(seed=seed, numeric_impute_strategy="median")
    holdout_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    holdout_probs: dict[str, np.ndarray] = {}

    for spec in specs:
        pipe = build_pipeline_for_spec(spec, numeric_impute_strategy="median")
        with warnings.catch_warnings():
            warnings.simplefilter("always", ConvergenceWarning)
            if spec.is_tunable and spec.param_grid is not None:
                search = GridSearchCV(
                    estimator=pipe,
                    param_grid=spec.param_grid,
                    cv=inner_cv,
                    scoring="roc_auc",
                    n_jobs=1,
                    refit=True,
                )
                search.fit(X_dev, y_dev_arr)
                fitted = search.best_estimator_
            else:
                fitted = pipe.fit(X_dev, y_dev_arr)

        dev_oof_probs = cross_val_predict(
            clone(fitted), X_dev, y_dev_arr, cv=inner_cv, method="predict_proba", n_jobs=1
        )[:, 1]
        thr_dev = select_threshold_from_outer_train_oof(
            y_outer_train=y_dev_arr,
            oof_train_probs=dev_oof_probs,
            max_capacity_pct=CRM_CAPACITY_MAX_PCT,
            cost_fp=SIMULATION_COST_FP_USD,
            cost_fn=SIMULATION_COST_FN_USD,
        )

        test_probs = fitted.predict_proba(X_test_final)[:, 1]
        fitted_models[spec.key] = fitted
        holdout_probs[spec.key] = test_probs

        # Evaluasi di Historical Holdout pada t=0.50, t_terpilih_X_dev, dan referensi historis t=0.30
        seen_t = set()
        for label_t, t_val in [
            ("Default (t=0.50)", THRESHOLD_DEFAULT),
            ("Selected from X_dev OOF", thr_dev.selected_threshold),
            ("Historical Ref (t=0.30)", THRESHOLD_HISTORICAL_P11),
        ]:
            key_pair = (label_t, round(t_val, 2))
            if key_pair in seen_t:
                continue
            seen_t.add(key_pair)
            res = evaluate_binary_predictions(y_test_arr, test_probs, threshold=t_val)
            holdout_rows.append(
                {
                    "Model": spec.display_name,
                    "Evaluation_Scope": "Historical Holdout Evaluation (P11-P13)",
                    "Threshold_Mode": label_t,
                    "Threshold": res["Threshold"],
                    "ROC_AUC": round(res["ROC_AUC"], 4),
                    "PR_AUC": round(res["PR_AUC"], 4),
                    "Brier_Score": round(res["Brier_Score"], 4),
                    "Log_Loss": round(res["Log_Loss"], 4),
                    "ECE_10Bin": round(res["ECE_10Bin"], 4),
                    "F1_Score": round(res["F1_Score"], 4),
                    "Recall": round(res["Recall"], 4),
                    "Precision": round(res["Precision"], 4),
                    "Flag_Rate_Pct": round(res["Flag_Rate_Pct"], 2),
                    "Expected_Sim_Cost_USD": round(res["Expected_Cost_USD"], 2),
                }
            )

    # Paired bootstrap (3.000 ulangan) antara GradientBoosting dan LogisticRegression pada holdout historis
    rng = np.random.default_rng(seed)
    n_test = len(y_test_arr)
    n_boot = 3000
    diffs_auc = np.empty(n_boot, dtype=float)
    diffs_pr = np.empty(n_boot, dtype=float)
    diffs_cost = np.empty(n_boot, dtype=float)

    p_gb = holdout_probs["gb"]
    p_lr = holdout_probs["logreg"]
    for idx in range(n_boot):
        boot_idx = rng.integers(0, n_test, size=n_test)
        yb = y_test_arr[boot_idx]
        if yb.min() == yb.max():
            diffs_auc[idx] = 0.0
            diffs_pr[idx] = 0.0
            diffs_cost[idx] = 0.0
            continue
        pb_gb = p_gb[boot_idx]
        pb_lr = p_lr[boot_idx]
        diffs_auc[idx] = roc_auc_score(yb, pb_gb) - roc_auc_score(yb, pb_lr)
        diffs_pr[idx] = average_precision_score(yb, pb_gb) - average_precision_score(yb, pb_lr)
        pred_gb_03 = pb_gb >= THRESHOLD_HISTORICAL_P11
        pred_lr_03 = pb_lr >= THRESHOLD_HISTORICAL_P11
        cost_gb = ((pred_gb_03 & (yb == 0)).sum() * SIMULATION_COST_FP_USD) + (((~pred_gb_03) & (yb == 1)).sum() * SIMULATION_COST_FN_USD)
        cost_lr = ((pred_lr_03 & (yb == 0)).sum() * SIMULATION_COST_FP_USD) + (((~pred_lr_03) & (yb == 1)).sum() * SIMULATION_COST_FN_USD)
        diffs_cost[idx] = cost_gb - cost_lr

    boot_df = pd.DataFrame(
        [
            {
                "Perbandingan": "GradientBoosting - LogisticRegression (Historical Holdout)",
                "Metrik": "ROC_AUC",
                "Selisih_Observasi": round(float(roc_auc_score(y_test_arr, p_gb) - roc_auc_score(y_test_arr, p_lr)), 4),
                "CI_95_Bawah": round(float(np.percentile(diffs_auc, 2.5)), 4),
                "CI_95_Atas": round(float(np.percentile(diffs_auc, 97.5)), 4),
                "Signifikan_95": bool((np.percentile(diffs_auc, 2.5) > 0) or (np.percentile(diffs_auc, 97.5) < 0)),
            },
            {
                "Perbandingan": "GradientBoosting - LogisticRegression (Historical Holdout)",
                "Metrik": "PR_AUC",
                "Selisih_Observasi": round(float(average_precision_score(y_test_arr, p_gb) - average_precision_score(y_test_arr, p_lr)), 4),
                "CI_95_Bawah": round(float(np.percentile(diffs_pr, 2.5)), 4),
                "CI_95_Atas": round(float(np.percentile(diffs_pr, 97.5)), 4),
                "Signifikan_95": bool((np.percentile(diffs_pr, 2.5) > 0) or (np.percentile(diffs_pr, 97.5) < 0)),
            },
            {
                "Perbandingan": "GradientBoosting - LogisticRegression (Historical Holdout t=0.30)",
                "Metrik": "Expected_Sim_Cost_USD",
                "Selisih_Observasi": round(
                    float(
                        evaluate_binary_predictions(y_test_arr, p_gb, THRESHOLD_HISTORICAL_P11)["Expected_Cost_USD"]
                        - evaluate_binary_predictions(y_test_arr, p_lr, THRESHOLD_HISTORICAL_P11)["Expected_Cost_USD"]
                    ),
                    2,
                ),
                "CI_95_Bawah": round(float(np.percentile(diffs_cost, 2.5)), 2),
                "CI_95_Atas": round(float(np.percentile(diffs_cost, 97.5)), 2),
                "Signifikan_95": bool((np.percentile(diffs_cost, 2.5) > 0) or (np.percentile(diffs_cost, 97.5) < 0)),
            },
        ]
    )

    return pd.DataFrame(holdout_rows), boot_df, fitted_models, holdout_probs


def main() -> None:
    """Menjalankan seluruh eksperimen akhir secara end-to-end tanpa state tersembunyi."""
    random.seed(SEED)
    np.random.seed(SEED)
    ensure_output_directories()
    save_experiment_config()

    # 1. Data Loading & Provenance
    df_work, source_used, sha256_hash = load_raw_dataset(RAW_DATA_PATH)
    X, y, X_dev, X_test_final, y_dev, y_test_final = split_dataset(df_work, seed=SEED)

    build_data_dictionary(df_work).to_csv(DATA_PROCESSED_DIR / "data_dictionary.csv", index=False)
    split_manifest = {
        "seed": SEED,
        "source": source_used,
        "raw_csv_sha256": sha256_hash,
        "total_rows": int(len(df_work)),
        "n_features_raw": int(X.shape[1]),
        "x_dev_rows": int(len(X_dev)),
        "x_dev_churn_rate": round(float(y_dev.mean()), 6),
        "x_test_final_rows": int(len(X_test_final)),
        "x_test_final_churn_rate": round(float(y_test_final.mean()), 6),
        "holdout_note": "Historical Holdout Evaluation (sudah pernah diperiksa pada P11-P13; tidak dipakai untuk tuning).",
    }
    (DATA_PROCESSED_DIR / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    # 2. Data Quality Audit
    audit_df = audit_dataset_quality(df_work, X_dev, X_test_final)
    audit_df.to_csv(TABLES_DIR / "00_data_audit.csv", index=False)

    # 3. Nested Cross-Validation (Evaluasi Utama)
    nested_out = run_nested_cross_validation(X_dev=X_dev, y_dev=y_dev, seed=SEED)
    nested_out.summary_df.to_csv(TABLES_DIR / "01_nested_cv_comparison.csv", index=False)
    nested_out.per_fold_df.to_csv(TABLES_DIR / "02_nested_cv_per_fold.csv", index=False)
    nested_out.threshold_ops_df.to_csv(TABLES_DIR / "05_threshold_operations_per_fold.csv", index=False)

    # 4. Imputation Sensitivity (median vs 0.0 untuk TotalCharges)
    sens_df = _run_imputation_sensitivity(X_dev=X_dev, y_dev=y_dev, seed=SEED)
    sens_df.to_csv(TABLES_DIR / "03_imputation_sensitivity.csv", index=False)

    # 5. Historical Holdout Evaluation (Terpisah)
    holdout_df, boot_df, fitted_models, holdout_probs = _evaluate_historical_holdout(
        X_dev=X_dev,
        y_dev=y_dev,
        X_test_final=X_test_final,
        y_test_final=y_test_final,
        seed=SEED,
    )
    holdout_df.to_csv(TABLES_DIR / "04_historical_holdout_evaluation.csv", index=False)
    boot_df.to_csv(TABLES_DIR / "04b_historical_holdout_bootstrap.csv", index=False)

    # 6. Tentukan model dengan ROC-AUC Nested CV tertinggi + analisis segmen & kasus konkret
    active_summary = nested_out.summary_df[~nested_out.summary_df["Model"].str.contains("Dummy")].sort_values(
        by="ROC-AUC Mean", ascending=False
    )
    top_model_name = str(active_summary.iloc[0]["Model"])
    specs = build_model_specs(seed=SEED)
    key_by_name = {s.display_name: s.key for s in specs}
    name_by_key = {s.key: s.display_name for s in specs}
    top_key = key_by_name[top_model_name]

    top_oof_probs = nested_out.oof_probs_by_model[top_key]
    top_oof_thr = nested_out.oof_selected_thresholds_by_model[top_key]
    top_oof_preds = (top_oof_probs >= top_oof_thr).astype(int)
    median_selected_thr = float(np.median(top_oof_thr))

    # Ringkasan threshold operasional agregat per model & mode
    ops_summary = (
        nested_out.threshold_ops_df.groupby(["Model", "Mode"], sort=False)
        .agg(
            Mean_Threshold=("Threshold", "mean"),
            TP_Sum=("TP", "sum"),
            FP_Sum=("FP", "sum"),
            TN_Sum=("TN", "sum"),
            FN_Sum=("FN", "sum"),
            Precision_Mean=("Precision", "mean"),
            Recall_Mean=("Recall", "mean"),
            F1_Mean=("F1", "mean"),
            Flag_Rate_Mean_Pct=("Flag_Rate_Pct", "mean"),
            Expected_Cost_Sum_USD=("Expected_Cost_USD", "sum"),
        )
        .reset_index()
    )
    ops_summary.to_csv(TABLES_DIR / "05b_threshold_operations_summary.csv", index=False)

    subgroup_df = compute_subgroup_performance(
        X_df=X_dev,
        y_true=y_dev.to_numpy(dtype=int),
        y_pred=top_oof_preds,
    )
    subgroup_df.to_csv(TABLES_DIR / "06_subgroup_performance.csv", index=False)

    cases_df = extract_concrete_error_cases(
        X_df=X_dev,
        y_true=y_dev.to_numpy(dtype=int),
        y_prob=top_oof_probs,
        thresholds=top_oof_thr,
    )
    cases_df.to_csv(TABLES_DIR / "07_concrete_error_cases.csv", index=False)

    sweep_top_df = compute_threshold_sweep(y_true=y_dev.to_numpy(dtype=int), y_prob=top_oof_probs)
    sweep_top_df.to_csv(TABLES_DIR / "05c_threshold_sweep_oof.csv", index=False)

    # 7. Simpan Artefak Model & Prediksi (outputs/models/, outputs/predictions/)
    for m_key, m_pipe in fitted_models.items():
        with (MODELS_DIR / f"pipeline_{m_key}.pkl").open("wb") as handle:
            pickle.dump(m_pipe, handle)

    oof_export = pd.DataFrame({"y_true": y_dev.to_numpy(dtype=int)})
    for m_key, probs in nested_out.oof_probs_by_model.items():
        oof_export[f"prob_{m_key}"] = np.round(probs, 6)
    oof_export[f"selected_thr_{top_key}"] = top_oof_thr
    oof_export.to_csv(PREDICTIONS_DIR / "oof_nested_cv_predictions.csv", index=False)

    holdout_export = pd.DataFrame({"y_true": y_test_final.to_numpy(dtype=int)})
    for m_key, probs in holdout_probs.items():
        holdout_export[f"prob_{m_key}"] = np.round(probs, 6)
    holdout_export.to_csv(PREDICTIONS_DIR / "historical_holdout_predictions.csv", index=False)

    # 8. Evidence Chain (outputs/tables/evidence_chain.csv)
    lr_row = nested_out.summary_df[nested_out.summary_df["Model"] == "LogisticRegression"].iloc[0]
    gb_row = nested_out.summary_df[nested_out.summary_df["Model"] == "GradientBoostingClassifier"].iloc[0]
    mlp_row = nested_out.summary_df[nested_out.summary_df["Model"] == "MLPClassifier (Early Stopping)"].iloc[0]
    dt_row = nested_out.summary_df[nested_out.summary_df["Model"] == "DecisionTreeClassifier"].iloc[0]
    dummy_row = nested_out.summary_df[nested_out.summary_df["Model"] == "DummyClassifier (Baseline Majority)"].iloc[0]

    two_yr_row = subgroup_df[subgroup_df["Segmen"] == "Contract = Two year"].iloc[0]
    one_yr_row = subgroup_df[subgroup_df["Segmen"] == "Contract = One year"].iloc[0]
    senior_row = subgroup_df[subgroup_df["Segmen"] == "SeniorCitizen = 1"].iloc[0]
    nonsenior_row = subgroup_df[subgroup_df["Segmen"] == "SeniorCitizen = 0"].iloc[0]

    top_ops_def = ops_summary[(ops_summary["Model"] == top_model_name) & (ops_summary["Mode"] == "Default (t=0.50)")].iloc[0]
    top_ops_sel = ops_summary[(ops_summary["Model"] == top_model_name) & (ops_summary["Mode"] == "OOF Outer-Train Selected")].iloc[0]

    evidence_rows = [
        {
            "Claim ID": "C01",
            "Klaim": "Dataset Telco berjumlah 7.043 baris memiliki 11 missing value TotalCharges (semua tenure=0) dan 18 profil fitur berlabel konflik; tidak tersedia data temporal.",
            "Artefak Bukti": "outputs/tables/00_data_audit.csv, outputs/figures/02_missing_values.png",
            "Nilai": "7.043 x 21; 11 NaN (tenure=0); 18 profil beda label; 40 duplikat fitur",
            "Interpretasi": "Masalah penelitian sah dirumuskan sebagai klasifikasi status snapshot, bukan prediksi prospektif.",
            "Batas Klaim": "Tidak dapat memverifikasi kausalitas atau urutan waktu kejadian churn.",
        },
        {
            "Claim ID": "C02",
            "Klaim": "Seluruh algoritma aktif jauh mengungguli baseline naif DummyClassifier pada Nested CV, namun selisih GradientBoosting vs LogisticRegression sangat tipis.",
            "Artefak Bukti": "outputs/tables/01_nested_cv_comparison.csv, outputs/figures/03_nested_cv_comparison.png",
            "Nilai": (
                f"GB AUC={gb_row['ROC-AUC Mean']:.4f}±{gb_row['ROC-AUC Std']:.4f} vs "
                f"LogReg={lr_row['ROC-AUC Mean']:.4f}±{lr_row['ROC-AUC Std']:.4f} vs "
                f"MLP={mlp_row['ROC-AUC Mean']:.4f} vs DT={dt_row['ROC-AUC Mean']:.4f} vs Dummy={dummy_row['ROC-AUC Mean']:.4f}"
            ),
            "Interpretasi": "Anggaran tuning setara (12 kandidat) menunjukkan model linear LogisticRegression kompetitif dengan kompleksitas dan waktu jauh lebih hemat.",
            "Batas Klaim": "Evaluasi terbatas pada partisi X_dev (5.634 baris) tanpa uji eksternal.",
        },
        {
            "Claim ID": "C03",
            "Klaim": "Sensitivitas imputasi median vs 0.0 pada TotalCharges di dalam Pipeline tidak menghasilkan pergeseran performa berarti.",
            "Artefak Bukti": "outputs/tables/03_imputation_sensitivity.csv",
            "Nilai": (
                f"LogReg median={sens_df[(sens_df['Model']=='LogisticRegression') & (sens_df['Strategi_Imputasi_Numerik']=='median')]['CV5_ROC_AUC_Mean'].iloc[0]:.4f} "
                f"vs zero={sens_df[(sens_df['Model']=='LogisticRegression') & (sens_df['Strategi_Imputasi_Numerik']=='zero')]['CV5_ROC_AUC_Mean'].iloc[0]:.4f}"
            ),
            "Interpretasi": "Hanya 11 baris (0,16%) yang terdampak sehingga strategi median dan 0.0 memberi hasil konsisten.",
            "Batas Klaim": "Tetap mempertahankan imputasi di dalam Pipeline untuk mencegah kebocoran pada kondisi umum.",
        },
        {
            "Claim ID": "C04",
            "Klaim": "Penyesuaian threshold berbasis OOF outer-training (kendala CRM <=40%) menurunkan biaya simulasi dibandingkan t=0.50.",
            "Artefak Bukti": "outputs/tables/05b_threshold_operations_summary.csv, outputs/figures/08_threshold_cost_analysis.png",
            "Nilai": (
                f"{top_model_name}: Biaya t=0.50=${top_ops_def['Expected_Cost_Sum_USD']:,.0f} vs "
                f"OOF Selected (mean t={top_ops_sel['Mean_Threshold']:.2f})=${top_ops_sel['Expected_Cost_Sum_USD']:,.0f} "
                f"(Flag={top_ops_sel['Flag_Rate_Mean_Pct']:.2f}%)"
            ),
            "Interpretasi": "Pemilihan threshold tanpa menyentuh outer-validation menjaga kepatuhan kapasitas CRM dan menurunkan biaya kesalahan simulasi.",
            "Batas Klaim": "Angka biaya berbasis asumsi simulasi FP=$20 & FN=$120, bukan penghematan finansial perusahaan terverifikasi.",
        },
        {
            "Claim ID": "C05",
            "Klaim": "Model final mengalami kegagalan deteksi pada kontrak jangka panjang dan disparitas false alarm pada segmen senior.",
            "Artefak Bukti": "outputs/tables/06_subgroup_performance.csv, outputs/tables/07_concrete_error_cases.csv, outputs/figures/09_subgroup_performance.png",
            "Nilai": (
                f"Two year Recall={two_yr_row['Recall']:.2%} (n_churn={int(two_yr_row['Jumlah_Churn'])}); "
                f"One year Recall={one_yr_row['Recall']:.2%}; "
                f"Senior FPR={senior_row['False_Positive_Rate']:.2%} vs Non-senior FPR={nonsenior_row['False_Positive_Rate']:.2%}"
            ),
            "Interpretasi": "Model kurang andal menangkap sinyal churn pelanggan kontrak tahunan dan lebih sering memberi false alarm pada pelanggan senior.",
            "Batas Klaim": "Subgrup Two year memiliki sampel churn kecil (n=39) sehingga interval ketidakpastian lebar; bukan bukti diskriminasi kausal.",
        },
        {
            "Claim ID": "C06",
            "Klaim": "Evaluasi Holdout Historis P11-P13 (N=1.409) bersifat konsisten namun uji bootstrap menunjukkan selisih ROC-AUC & biaya GB vs LogReg tidak signifikan 95%.",
            "Artefak Bukti": "outputs/tables/04_historical_holdout_evaluation.csv, outputs/tables/04b_historical_holdout_bootstrap.csv",
            "Nilai": (
                f"ROC-AUC diff={boot_df.iloc[0]['Selisih_Observasi']} CI=[{boot_df.iloc[0]['CI_95_Bawah']}; {boot_df.iloc[0]['CI_95_Atas']}]; "
                f"Cost diff=${boot_df.iloc[2]['Selisih_Observasi']} CI=[{boot_df.iloc[2]['CI_95_Bawah']}; {boot_df.iloc[2]['CI_95_Atas']}]"
            ),
            "Interpretasi": "Hasil negatif ini mendukung pelaporan jujur bahwa model sederhana LogisticRegression tetap menjadi pembanding yang sangat layak.",
            "Batas Klaim": "X_test_final telah pernah diperiksa pada P11-P13 sehingga tidak diklaim sebagai uji buta baru.",
        },
    ]
    pd.DataFrame(evidence_rows).to_csv(TABLES_DIR / "evidence_chain.csv", index=False)

    # 9. Hasilkan Seluruh 10 Grafik Standar
    generated_figs = generate_all_figures(
        figs_dir=FIGURES_DIR,
        df_work=df_work,
        y_dev=y_dev.to_numpy(dtype=int),
        summary_df=nested_out.summary_df,
        oof_probs_by_model=nested_out.oof_probs_by_model,
        model_names_by_key=name_by_key,
        best_model_key=top_key,
        best_oof_preds_selected=top_oof_preds,
        sweep_best_oof_df=sweep_top_df,
        subgroup_df=subgroup_df,
        concrete_cases_df=cases_df,
        selected_threshold_median=median_selected_thr,
    )

    # 10. Experiment Log JSON (diperbarui dengan hasil Nested CV & convergence log)
    experiment_log = {
        "experiment_id": "uas_p14_end_to_end_nested_cv_v2",
        "student": "Sayyid Nur Sabiq (241730056)",
        "problem_framing": "Klasifikasi Status Churn Pelanggan Berdasarkan Karakteristik pada Dataset Snapshot",
        "dataset": {
            "path": "data/raw/Telco-Customer-Churn.csv",
            "sha256": sha256_hash,
            "source_used": source_used,
            "rows": int(len(df_work)),
            "columns": int(df_work.shape[1]),
        },
        "validation": {
            "primary_protocol": f"Nested CV ({OUTER_FOLDS}-fold Stratified outer x {INNER_FOLDS}-fold Stratified inner)",
            "tuning_budget": "12 kandidat per model aktif (DummyClassifier untuned)",
            "holdout_protocol": "Historical Holdout Evaluation (X_test_final, N=1.409, P11-P13)",
            "random_state": SEED,
        },
        "simulation_assumptions": {
            "cost_fp_usd": SIMULATION_COST_FP_USD,
            "cost_fn_usd": SIMULATION_COST_FN_USD,
            "crm_capacity_max_pct": CRM_CAPACITY_MAX_PCT,
            "threshold_selection_method": "OOF inner cross-validation pada setiap outer-training fold",
            "historical_reference_threshold": THRESHOLD_HISTORICAL_P11,
        },
        "top_nested_cv_model": top_model_name,
        "best_params_per_model_fold": nested_out.best_params_per_model_fold,
        "convergence_warnings_count": len(nested_out.convergence_warnings_log),
        "convergence_warnings_detail": nested_out.convergence_warnings_log,
        "generated_figures": generated_figs,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
        },
        "status": "completed",
    }
    EXPERIMENT_LOG_PATH.write_text(json.dumps(experiment_log, indent=2), encoding="utf-8")

    print("Eksekusi end-to-end src/run_end_to_end.py selesai!")
    print(f"Top Nested CV Model: {top_model_name}")
    print(f"Convergence warnings recorded: {len(nested_out.convergence_warnings_log)}")
    print(f"Generated figures ({len(generated_figs)}): {', '.join(generated_figs)}")


if __name__ == "__main__":
    main()
