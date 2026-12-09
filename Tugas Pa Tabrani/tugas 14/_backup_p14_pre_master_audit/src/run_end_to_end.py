"""Skrip eksekusi end-to-end yang reproducible untuk proyek UAS Telco Customer Churn (Pertemuan 14)."""

import json
import platform
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_predict, cross_validate

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.churn_pipeline import (  # noqa: E402
    C_FN,
    C_FP,
    KAPASITAS_CRM_MAKS_PCT,
    SEED,
    THRESHOLD_DEFAULT,
    THRESHOLD_OPERASIONAL,
    build_candidate_pipelines,
    build_cv,
    build_data_dictionary,
    compute_ece,
    eval_at_threshold,
    load_raw_dataset,
    split_dataset,
)


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    raw_path = ROOT_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"
    proc_dir = ROOT_DIR / "data" / "processed"
    tables_dir = ROOT_DIR / "outputs" / "tables"
    figs_dir = ROOT_DIR / "outputs" / "figures"
    for d in (proc_dir, tables_dir, figs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Muat data mentah & simpan metadata processed (tanpa memodifikasi data/raw)
    df_work, source_used = load_raw_dataset(raw_path)
    X, y, X_dev, X_test_final, y_dev, y_test_final = split_dataset(df_work, seed=SEED)

    data_dict = build_data_dictionary(df_work)
    data_dict.to_csv(proc_dir / "data_dictionary.csv", index=False)

    split_manifest = {
        "seed": SEED,
        "source": source_used,
        "total_rows": int(len(df_work)),
        "n_features_raw": int(X.shape[1]),
        "x_dev_rows": int(len(X_dev)),
        "x_dev_churn_rate": round(float(y_dev.mean()), 6),
        "x_test_final_rows": int(len(X_test_final)),
        "x_test_final_churn_rate": round(float(y_test_final.mean()), 6),
        "note_holdout": "Holdout Historis P11-P13 (tidak dipakai untuk tuning maupun pemilihan model).",
    }
    (proc_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2), encoding="utf-8"
    )

    # 2. Audit kualitas data & duplikasi
    dev_tuples = set(X_dev.itertuples(index=False, name=None))
    in_dev_mask = np.array(
        [r in dev_tuples for r in X_test_final.itertuples(index=False, name=None)]
    )
    audit_df = pd.DataFrame(
        [
            {
                "Pemeriksaan": "Jumlah baris & kolom dataset mentah",
                "Nilai": f"{len(df_work)} baris x {df_work.shape[1]} kolom",
                "Catatan": "customerID dibuang sebelum pemodelan (tersisa 19 fitur + 1 target).",
            },
            {
                "Pemeriksaan": "Missing value TotalCharges (tenure=0)",
                "Nilai": int(df_work["TotalCharges"].isna().sum()),
                "Catatan": "Diimputasi median di dalam ColumnTransformer pada setiap fold latih.",
            },
            {
                "Pemeriksaan": "Duplikat baris penuh (dengan customerID)",
                "Nilai": int(df_work.duplicated().sum()),
                "Catatan": "0 ID pelanggan ganda.",
            },
            {
                "Pemeriksaan": "Duplikat fitur + label (tanpa customerID)",
                "Nilai": int(df_work.drop(columns=["customerID"]).duplicated().sum()),
                "Catatan": "Profil paket identik pada pelanggan baru (tenure=1).",
            },
            {
                "Pemeriksaan": "Baris X_test_final identik fitur dengan X_dev",
                "Nilai": int(in_dev_mask.sum()),
                "Catatan": "Split P10-P13 dipertahankan agar perbandingan lintas pertemuan konsisten.",
            },
        ]
    )
    audit_df.to_csv(tables_dir / "01_audit_data.csv", index=False)

    # 3. Validasi silang 5-fold + benchmark waktu terkontrol (warm-up + 3 ulangan)
    cv_5 = build_cv(seed=SEED)
    scoring_dict = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "brier": "neg_brier_score",
        "log_loss": "neg_log_loss",
        "f1": "f1",
        "recall": "recall",
    }

    # Warm-up pass
    for _, pipe_wu in build_candidate_pipelines(seed=SEED).items():
        pipe_wu.fit(X_dev, y_dev)
        _ = pipe_wu.predict_proba(X_test_final)

    cv_rows = []
    n_repeats = 3
    for name, _ in build_candidate_pipelines(seed=SEED).items():
        res = cross_validate(
            build_candidate_pipelines(seed=SEED)[name],
            X_dev,
            y_dev,
            cv=cv_5,
            scoring=scoring_dict,
            return_train_score=True,
            n_jobs=1,
        )
        fit1_times, cv5_times = [], []
        for _ in range(n_repeats):
            p1 = build_candidate_pipelines(seed=SEED)[name]
            t0 = time.perf_counter()
            p1.fit(X_dev, y_dev)
            fit1_times.append(time.perf_counter() - t0)

            t1 = time.perf_counter()
            _ = cross_validate(
                build_candidate_pipelines(seed=SEED)[name],
                X_dev,
                y_dev,
                cv=cv_5,
                scoring=scoring_dict,
                n_jobs=1,
            )
            cv5_times.append(time.perf_counter() - t1)

        tr_auc = float(res["train_roc_auc"].mean())
        va_auc = float(res["test_roc_auc"].mean())
        cv_rows.append(
            {
                "Model": name,
                "CV_Train_ROC_AUC": round(tr_auc, 4),
                "CV_Val_ROC_AUC": round(va_auc, 4),
                "CV_ROC_AUC_Std": round(float(res["test_roc_auc"].std(ddof=0)), 4),
                "Gap_Train_Val": round(tr_auc - va_auc, 4),
                "CV_PR_AUC": round(float(res["test_pr_auc"].mean()), 4),
                "CV_Brier": round(float(-res["test_brier"].mean()), 4),
                "CV_LogLoss": round(float(-res["test_log_loss"].mean()), 4),
                "CV_F1_t05": round(float(res["test_f1"].mean()), 4),
                "CV_Recall_t05": round(float(res["test_recall"].mean()), 4),
                "Fit1_Median_dtk": round(float(np.median(fit1_times)), 3),
                "CV5_Median_dtk": round(float(np.median(cv5_times)), 2),
                "CV5_Min_Max_dtk": f"[{min(cv5_times):.2f}-{max(cv5_times):.2f}]",
            }
        )
    df_cv = pd.DataFrame(cv_rows)
    df_cv.to_csv(tables_dir / "02_perbandingan_cv_5fold.csv", index=False)

    # 4. Evaluasi pada Holdout Historis P11-P13 (t=0.50 dan t=0.30 terpisah) + Inferensi
    holdout_rows = []
    holdout_probs = {}
    for name, pipe in build_candidate_pipelines(seed=SEED).items():
        pipe.fit(X_dev, y_dev)
        t_inf0 = time.perf_counter()
        probs = pipe.predict_proba(X_test_final)[:, 1]
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
        holdout_probs[name] = probs

        roc_t = float(roc_auc_score(y_test_final, probs))
        pr_t = float(average_precision_score(y_test_final, probs))
        brier_t = float(brier_score_loss(y_test_final, probs))
        ece_t = compute_ece(y_test_final, probs, n_bins=10)

        ths = [THRESHOLD_DEFAULT] if "Dummy" in name else [THRESHOLD_DEFAULT, THRESHOLD_OPERASIONAL]
        for th in ths:
            m = eval_at_threshold(y_test_final, probs, th, c_fp=C_FP, c_fn=C_FN)
            holdout_rows.append(
                {
                    "Model": name,
                    "Threshold": th,
                    "Holdout_ROC_AUC": round(roc_t, 4),
                    "Holdout_PR_AUC": round(pr_t, 4),
                    "Holdout_Brier": round(brier_t, 4),
                    "Holdout_ECE_10Bin": round(ece_t, 4),
                    "Recall": round(m["Recall"], 4),
                    "Specificity": round(m["Specificity"], 4),
                    "Precision": round(m["Precision"], 4),
                    "F1": round(m["F1"], 4),
                    "Flag_Rate_Pct": round(m["Flag_Rate_Pct"], 2),
                    "TP": m["TP"],
                    "FP": m["FP"],
                    "FN": m["FN"],
                    "Biaya_Holdout_USD": m["Biaya_Kesalahan_USD"],
                    "Inferensi_ms": round(inf_ms, 2),
                }
            )
    df_holdout = pd.DataFrame(holdout_rows)
    df_holdout.to_csv(tables_dir / "03_evaluasi_holdout_historis_p11_p13.csv", index=False)

    # 5. Paired Bootstrap 3.000 ulangan: Final GradientBoosting (P12) vs LogReg, DecisionTree, MLP
    rng = np.random.RandomState(SEED)
    y_arr = np.asarray(y_test_final)
    p_final = holdout_probs["Model 4 (Final): GradientBoosting Tuned (P12)"]
    refs = [
        ("GB (P12) vs LogisticRegression (P11)", "Model 1: LogisticRegression (P11 Terkalibrasi)"),
        ("GB (P12) vs DecisionTree (depth=5)", "Model 2: DecisionTree (max_depth=5, leaf=20)"),
        ("GB (P12) vs MLP (32,) (P13)", "Model 3: MLPClassifier (32,) Early Stopping (P13)"),
    ]
    boot_rows = []
    n_test = len(y_arr)
    def _fast_cost(yt_arr, prob_arr, th):
        pred = prob_arr >= th
        fp_cnt = int(np.sum(pred & (yt_arr == 0)))
        fn_cnt = int(np.sum((~pred) & (yt_arr == 1)))
        return fp_cnt * C_FP + fn_cnt * C_FN

    for comp_lbl, ref_name in refs:
        p_ref = holdout_probs[ref_name]
        d_roc, d_pr, d_cost = [], [], []
        for _ in range(3000):
            idx = rng.randint(0, n_test, size=n_test)
            yt = y_arr[idx]
            if yt.min() == yt.max():
                continue
            pf_i = p_final[idx]
            pr_i = p_ref[idx]
            d_roc.append(roc_auc_score(yt, pf_i) - roc_auc_score(yt, pr_i))
            d_pr.append(
                average_precision_score(yt, pf_i)
                - average_precision_score(yt, pr_i)
            )
            d_cost.append(
                _fast_cost(yt, pf_i, THRESHOLD_OPERASIONAL)
                - _fast_cost(yt, pr_i, THRESHOLD_OPERASIONAL)
            )

        obs_roc = roc_auc_score(y_arr, p_final) - roc_auc_score(y_arr, p_ref)
        obs_pr = average_precision_score(y_arr, p_final) - average_precision_score(y_arr, p_ref)
        obs_cost = (
            eval_at_threshold(y_arr, p_final, THRESHOLD_OPERASIONAL)["Biaya_Kesalahan_USD"]
            - eval_at_threshold(y_arr, p_ref, THRESHOLD_OPERASIONAL)["Biaya_Kesalahan_USD"]
        )
        for m_lbl, arr, obs_v in [
            ("Selisih ROC-AUC (GB - Ref)", d_roc, obs_roc),
            ("Selisih PR-AUC (GB - Ref)", d_pr, obs_pr),
            ("Selisih Biaya t=0.30 USD (GB - Ref)", d_cost, obs_cost),
        ]:
            lo, hi = np.percentile(arr, [2.5, 97.5])
            sig = "Ya (tidak mencakup 0)" if (lo > 0 or hi < 0) else "Tidak (menyeberangi 0)"
            boot_rows.append(
                {
                    "Pembandingan": comp_lbl,
                    "Metrik_Selisih": m_lbl,
                    "Nilai_Teramati": round(float(obs_v), 4),
                    "CI_95_Bawah": round(float(lo), 4),
                    "CI_95_Atas": round(float(hi), 4),
                    "Signifikan_95Pct": sig,
                }
            )
    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(tables_dir / "04_bootstrap_ci_holdout.csv", index=False)

    # 6. Error Analysis segmen pada OOF 5-fold CV X_dev (model final GB P12, t=0.30)
    final_pipe_oof = build_candidate_pipelines(seed=SEED)["Model 4 (Final): GradientBoosting Tuned (P12)"]
    oof_probs_gb = cross_val_predict(
        final_pipe_oof, X_dev, y_dev, cv=cv_5, method="predict_proba", n_jobs=1
    )[:, 1]
    oof_preds_gb_03 = (oof_probs_gb >= THRESHOLD_OPERASIONAL).astype(int)

    seg_defs = [
        ("Contract = Month-to-month", X_dev["Contract"] == "Month-to-month"),
        ("Contract = One year", X_dev["Contract"] == "One year"),
        ("Contract = Two year", X_dev["Contract"] == "Two year"),
        ("Tenure > 24 bulan", X_dev["tenure"] > 24),
        ("Tenure <= 24 bulan", X_dev["tenure"] <= 24),
        ("SeniorCitizen = 1", X_dev["SeniorCitizen"] == 1),
        ("SeniorCitizen = 0", X_dev["SeniorCitizen"] == 0),
        ("InternetService = Fiber optic", X_dev["InternetService"] == "Fiber optic"),
    ]
    seg_rows = []
    for s_lbl, mask_s in seg_defs:
        yt_s = y_dev[mask_s.values]
        yp_s = oof_preds_gb_03[mask_s.values]
        tn_s, fp_s, fn_s, tp_s = confusion_matrix(yt_s, yp_s, labels=[0, 1]).ravel()
        rec_s = tp_s / (tp_s + fn_s) if (tp_s + fn_s) > 0 else 0.0
        fpr_s = fp_s / (fp_s + tn_s) if (fp_s + tn_s) > 0 else 0.0
        miss_s = fn_s / (tp_s + fn_s) if (tp_s + fn_s) > 0 else 0.0
        seg_rows.append(
            {
                "Segmen_X_dev": s_lbl,
                "N_Akun": int(mask_s.sum()),
                "Churn_Aktual": int(yt_s.sum()),
                "TP": int(tp_s),
                "FP": int(fp_s),
                "FN": int(fn_s),
                "Recall_Pct": round(rec_s * 100.0, 2),
                "FPR_Pct": round(fpr_s * 100.0, 2),
                "Miss_Rate_FN_Pct": round(miss_s * 100.0, 2),
            }
        )
    df_seg = pd.DataFrame(seg_rows)
    df_seg.to_csv(tables_dir / "05_analisis_kesalahan_segmen.csv", index=False)

    # 7. Tiga Grafik Standar Artikel (outputs/figures/)
    # Gambar 1: CV ROC-AUC & Median Waktu Komputasi
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    df_cv_active = df_cv[~df_cv["Model"].str.contains("Dummy")].copy()
    short_m = ["LogReg\n(P11)", "DecisionTree\n(depth=5)", "MLP (32,)\n(P13)", "GradBoost\n(P12 Final)"]
    x_m = np.arange(len(short_m))
    axes[0].errorbar(
        x_m,
        df_cv_active["CV_Val_ROC_AUC"],
        yerr=df_cv_active["CV_ROC_AUC_Std"],
        fmt="o-",
        capsize=6,
        lw=2.0,
        markersize=8,
        color="#1f77b4",
        label="Mean ± Std 5-Fold CV ROC-AUC",
    )
    for i, (auc_v, std_v) in enumerate(zip(df_cv_active["CV_Val_ROC_AUC"], df_cv_active["CV_ROC_AUC_Std"])):
        axes[0].text(i, auc_v + std_v + 0.002, f"{auc_v:.4f}\n(±{std_v:.4f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x_m)
    axes[0].set_xticklabels(short_m, fontsize=9.5)
    axes[0].set_ylim(0.80, 0.875)
    axes[0].set_ylabel("5-Fold CV ROC-AUC (X_dev, N=5.634)")
    axes[0].set_title("Panel A: Performa 5-Fold CV ROC-AUC Antar-Model", fontsize=11.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    colors_b = ["#1f77b4", "#ff7f0e", "#9467bd", "#2ca02c"]
    bars = axes[1].bar(short_m, df_cv_active["CV5_Median_dtk"], color=colors_b, edgecolor="black", alpha=0.85)
    for b, t_cv, t_f1 in zip(bars, df_cv_active["CV5_Median_dtk"], df_cv_active["Fit1_Median_dtk"]):
        axes[1].text(b.get_x() + b.get_width() / 2, t_cv + 0.06, f"CV5={t_cv:.2f}s\nFit1={t_f1:.3f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_ylabel("Median Waktu 5-Fold CV (detik, 3 Run, n_jobs=1)")
    axes[1].set_ylim(0, max(df_cv_active["CV5_Median_dtk"]) * 1.25)
    axes[1].set_title("Panel B: Biaya Waktu Komputasi Terkontrol (Warm-Up + 3 Run)", fontsize=11.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Evaluasi 5-Fold Stratified CV dan Efisiensi Komputasi (X_dev, N=5.634)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(figs_dir / "01_perbandingan_cv_dan_tradeoff_waktu.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Gambar 2: ROC Curve & Reliability Diagram pada Holdout Historis
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    styles = [
        ("Baseline: DummyClassifier (Majority)", "#7f7f7f", ":"),
        ("Model 2: DecisionTree (max_depth=5, leaf=20)", "#ff7f0e", "-."),
        ("Model 1: LogisticRegression (P11 Terkalibrasi)", "#1f77b4", "--"),
        ("Model 3: MLPClassifier (32,) Early Stopping (P13)", "#9467bd", "-"),
        ("Model 4 (Final): GradientBoosting Tuned (P12)", "#2ca02c", "-"),
    ]
    for m_name, col, ls in styles:
        p = holdout_probs[m_name]
        fpr, tpr, _ = roc_curve(y_test_final, p)
        auc_v = roc_auc_score(y_test_final, p)
        axes[0].plot(fpr, tpr, color=col, ls=ls, lw=2.1, label=f"{m_name.split(':')[0]} (AUC={auc_v:.4f})")
    axes[0].set_title("Panel A: Kurva ROC Holdout Historis (N=1.409, SEED=42)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.3, loc="lower right")

    from sklearn.calibration import calibration_curve
    axes[1].plot([0, 1], [0, 1], "k:", lw=1.5, label="Kalibrasi Sempurna")
    for m_name, col, ls in styles[1:]:
        p = holdout_probs[m_name]
        prob_true, prob_pred = calibration_curve(y_test_final, p, n_bins=10, strategy="uniform")
        ece_v = compute_ece(y_test_final, p, n_bins=10)
        axes[1].plot(prob_pred, prob_true, marker="o", color=col, ls=ls, lw=1.8, label=f"{m_name.split(':')[0]} (ECE={ece_v:.4f})")
    axes[1].set_title("Panel B: Kurva Kalibrasi Probabilitas (10-Bin, N=1.409)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Rata-rata Probabilitas Prediksi")
    axes[1].set_ylabel("Proporsi Churn Aktual")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.3, loc="upper left")
    fig.suptitle("Diskriminasi ROC dan Kalibrasi Probabilitas pada Holdout Historis (N=1.409)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(figs_dir / "02_kurva_roc_pr_dan_kalibrasi_holdout.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Gambar 3: Biaya Operasional (t=0.50 vs t=0.30) & Error Analysis Segmen OOF
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    active_names = [
        "Model 1: LogisticRegression (P11 Terkalibrasi)",
        "Model 2: DecisionTree (max_depth=5, leaf=20)",
        "Model 3: MLPClassifier (32,) Early Stopping (P13)",
        "Model 4 (Final): GradientBoosting Tuned (P12)",
    ]
    c05 = [df_holdout[(df_holdout["Model"] == m) & (df_holdout["Threshold"] == 0.50)]["Biaya_Holdout_USD"].iloc[0] for m in active_names]
    c03 = [df_holdout[(df_holdout["Model"] == m) & (df_holdout["Threshold"] == 0.30)]["Biaya_Holdout_USD"].iloc[0] for m in active_names]
    xc = np.arange(len(active_names))
    wc = 0.36
    axes[0].bar(xc - wc / 2, c05, width=wc, color="#b0b0b0", edgecolor="black", label="Threshold Default t=0.50")
    axes[0].bar(xc + wc / 2, c03, width=wc, color="#2b8cbe", edgecolor="black", label="Threshold Operasional t=0.30 (Kunci P11)")
    for i, (v5, v3) in enumerate(zip(c05, c03)):
        axes[0].text(i - wc / 2, v5 + 350, f"${v5:,.0f}", ha="center", va="bottom", fontsize=8.4)
        axes[0].text(i + wc / 2, v3 + 350, f"${v3:,.0f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(["LogReg\n(P11)", "DecisionTree\n(depth=5)", "MLP (32,)\n(P13)", "GradBoost\n(P12 Final)"], fontsize=9.2)
    axes[0].set_ylim(0, max(c05) * 1.18)
    axes[0].set_ylabel("Total Biaya Kesalahan Holdout ($, FP=$20, FN=$120)")
    axes[0].set_title("Panel A: Dampak Pergeseran Threshold t=0.50 vs t=0.30", fontsize=11.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8.3)

    seg_plot = df_seg.iloc[::-1]
    y_s = np.arange(len(seg_plot))
    axes[1].barh(y_s - 0.18, seg_plot["Recall_Pct"], height=0.35, color="#2ca02c", label="Recall Churn (%)")
    axes[1].barh(y_s + 0.18, seg_plot["FPR_Pct"], height=0.35, color="#d62728", alpha=0.85, label="False Positive Rate (%)")
    axes[1].set_yticks(y_s)
    axes[1].set_yticklabels(seg_plot["Segmen_X_dev"], fontsize=8.8)
    axes[1].set_xlabel("Persentase (%) pada OOF 5-Fold CV X_dev (t=0.30)")
    axes[1].set_xlim(0, 108)
    axes[1].set_ylim(-0.6, len(seg_plot) + 0.35)
    axes[1].set_title("Panel B: Analisis Kesalahan per Segmen (Model Final GB P12)", fontsize=11.5, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(loc="upper right", bbox_to_anchor=(0.99, 0.72), fontsize=8.3, framealpha=0.95)
    fig.suptitle("Evaluasi Dampak Biaya Operasional dan Audit Segmen Kesalahan", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(figs_dir / "03_biaya_operasional_dan_analisis_segmen.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 8. Experiment Log JSON (sesuai format Modul 14 halaman 19)
    experiment_log = {
        "experiment_id": "uas_p14_end_to_end_v1",
        "student": "Sayyid Nur Sabiq (241730056)",
        "dataset": "data/raw/Telco-Customer-Churn.csv",
        "split": "train_test_split 80/20 stratified + StratifiedKFold 5-fold",
        "random_state": SEED,
        "primary_metric": "roc_auc",
        "secondary_metrics": ["pr_auc", "brier_score", "ece_10bin", "biaya_kesalahan_usd_t030"],
        "operational_constraints": {
            "c_fp_usd": C_FP,
            "c_fn_usd": C_FN,
            "threshold_locked": THRESHOLD_OPERASIONAL,
            "crm_capacity_max_pct": KAPASITAS_CRM_MAKS_PCT,
        },
        "final_model": "GradientBoostingClassifier(n_estimators=80, learning_rate=0.10, max_depth=2, subsample=1.0)",
        "companion_baseline": "LogisticRegression(max_iter=1000)",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
        },
        "status": "completed",
    }
    (ROOT_DIR / "experiment_log.json").write_text(
        json.dumps(experiment_log, indent=2), encoding="utf-8"
    )
    print("Eksekusi end-to-end src/run_end_to_end.py selesai tanpa error!")


if __name__ == "__main__":
    main()
