"""Modul visualisasi ilmiah standar artikel untuk 10 grafik proyek Telco Customer Churn."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import CRM_CAPACITY_MAX_PCT, SIMULATION_COST_FN_USD, SIMULATION_COST_FP_USD
from src.evaluation import compute_ece

PALETTE: dict[str, str] = {
    "DummyClassifier (Baseline Majority)": "#7f7f7f",
    "LogisticRegression": "#1f77b4",
    "DecisionTreeClassifier": "#ff7f0e",
    "MLPClassifier (Early Stopping)": "#9467bd",
    "GradientBoostingClassifier": "#2ca02c",
}


def generate_all_figures(
    figs_dir: Path,
    df_work: pd.DataFrame,
    y_dev: np.ndarray,
    summary_df: pd.DataFrame,
    oof_probs_by_model: dict[str, np.ndarray],
    model_names_by_key: dict[str, str],
    best_model_key: str,
    best_oof_preds_selected: np.ndarray,
    sweep_best_oof_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
    concrete_cases_df: pd.DataFrame,
    selected_threshold_median: float,
    actual_perfold_mean_threshold: float,
    actual_perfold_total_cost_usd: float,
    actual_perfold_flag_rate_pct: float,
) -> list[str]:
    """Menghasilkan seluruh 10 gambar ilmiah beresolusi 180 DPI dari hasil eksperimen aktual."""
    figs_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#333333"})
    generated_files: list[str] = []

    # 1. Distribusi Target
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    counts = df_work["Churn"].value_counts().reindex(["No", "Yes"])
    bars = ax.bar(
        ["Tidak Churn (No)", "Churn (Yes)"],
        counts.to_numpy(),
        color=["#4c78a8", "#e45756"],
        edgecolor="black",
        width=0.52,
    )
    total_n = int(counts.sum())
    for bar, val in zip(bars, counts.to_numpy()):
        pct = (val / total_n) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + total_n * 0.015,
            f"{val:,} ({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.16)
    ax.set_ylabel("Jumlah Akun Pelanggan")
    ax.set_title(f"Distribusi Kelas Target Churn pada Dataset Snapshot (N = {total_n:,})", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    fig.text(0.5, -0.02, "Sumber: IBM Telco Customer Churn (rasio ketidakseimbangan ~1 : 2,77)", ha="center", fontsize=8.5, color="#555555")
    plt.tight_layout()
    out1 = figs_dir / "01_target_distribution.png"
    plt.savefig(out1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(out1.name)

    # 2. Missing Values & Anomali Tenure=0
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    miss_counts = df_work.isna().sum().sort_values(ascending=True)
    nonzero_cols = miss_counts[miss_counts > 0]
    plot_series = pd.concat([miss_counts.head(4), nonzero_cols]) if not nonzero_cols.empty else miss_counts.tail(6)
    plot_series = plot_series[~plot_series.index.duplicated(keep="last")]
    colors_m = ["#e45756" if v > 0 else "#4c78a8" for v in plot_series.to_numpy()]
    bars2 = ax.barh(plot_series.index, plot_series.to_numpy(), color=colors_m, edgecolor="black")
    for bar, v in zip(bars2, plot_series.to_numpy()):
        ax.text(v + 0.25, bar.get_y() + bar.get_height() / 2.0, f"{int(v)} ({v / len(df_work) * 100:.2f}%)", va="center", fontsize=9)
    ax.set_xlim(0, max(plot_series.max() * 1.35, 3))
    ax.set_xlabel("Jumlah Nilai Hilang (Baris)")
    ax.set_title(f"Audit Nilai Hilang Dataset Telco Customer Churn (N = {len(df_work):,})", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.text(0.5, -0.02, "Catatan: Seluruh 11 nilai kosong terjadi pada kolom TotalCharges saat tenure = 0.", ha="center", fontsize=8.5, color="#555555")
    plt.tight_layout()
    out2 = figs_dir / "02_missing_values.png"
    plt.savefig(out2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(out2.name)

    # 3. Perbandingan Nested CV (ROC-AUC & Total Selection/Training Time per Outer Fold)
    active_df = summary_df[~summary_df["Model"].str.contains("Dummy")].copy()
    short_lbls = [m.replace(" (Early Stopping)", "\n(EarlyStop)").replace("Classifier", "") for m in active_df["Model"]]
    x_pos = np.arange(len(active_df))
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.0))
    axes[0].errorbar(
        x_pos,
        active_df["ROC-AUC Mean"],
        yerr=active_df["ROC-AUC Std"],
        fmt="o-",
        capsize=6,
        lw=2.0,
        markersize=8,
        color="#1f77b4",
        label="Mean ± Std Outer 5-Fold Nested CV",
    )
    for idx, (auc_m, auc_s) in enumerate(zip(active_df["ROC-AUC Mean"], active_df["ROC-AUC Std"])):
        axes[0].text(idx, auc_m + auc_s + 0.0025, f"{auc_m:.4f}\n(±{auc_s:.4f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(short_lbls, fontsize=9)
    axes[0].set_ylim(0.79, 0.88)
    axes[0].set_ylabel("Outer 5-Fold ROC-AUC (X_dev, N = 5.634)")
    axes[0].set_title("Panel A: Performa Nested CV ROC-AUC", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="lower right", fontsize=8.5)

    bar_cols = [PALETTE.get(m, "#1f77b4") for m in active_df["Model"]]
    sel_times = active_df["Total Selection/Training Time (s/fold)"]
    fit_times = active_df["Single Best Fit Time (s/fold)"]
    bars3 = axes[1].bar(x_pos, sel_times, color=bar_cols, edgecolor="black", alpha=0.88)
    for bar, st, rt in zip(bars3, sel_times, fit_times):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            st + max(sel_times) * 0.02,
            f"Sel+Tr={st:.2f}s\nFit={rt:.3f}s",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(short_lbls, fontsize=9)
    axes[1].set_ylim(0, max(sel_times) * 1.28)
    axes[1].set_ylabel("Total Selection/Training Time per Outer Fold (detik)")
    axes[1].set_title("Panel B: Beban Waktu Seleksi + Pelatihan (12 Kandidat/Model)", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle(f"Evaluasi Utama Nested CV (5 Outer x 3 Inner) pada X_dev (N = {len(y_dev):,})", fontweight="bold", y=1.02)
    plt.tight_layout()
    out3 = figs_dir / "03_nested_cv_comparison.png"
    plt.savefig(out3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(out3.name)

    # 4. ROC Curve (Outer OOF Nested CV)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.plot([0, 1], [0, 1], "k:", lw=1.2, label="Acak (AUC = 0.5000)")
    for key, probs in oof_probs_by_model.items():
        mname = model_names_by_key[key]
        fpr, tpr, _ = roc_curve(y_dev, probs)
        auc_v = roc_auc_score(y_dev, probs)
        ax.plot(fpr, tpr, lw=2.0, color=PALETTE.get(mname, "#333333"), label=f"{mname} (OOF AUC={auc_v:.4f})")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(f"Kurva ROC Out-of-Fold Nested CV (X_dev, N = {len(y_dev):,})", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.3)
    plt.tight_layout()
    out4 = figs_dir / "04_roc_curve.png"
    plt.savefig(out4, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(out4.name)

    # 5. Precision-Recall Curve & Average Precision (AP) (Outer OOF Nested CV)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    baseline_rate = float(np.mean(y_dev))
    ax.axhline(baseline_rate, color="#555555", linestyle=":", lw=1.3, label=f"Baseline Prevalensi Churn ({baseline_rate:.4f})")
    for key, probs in oof_probs_by_model.items():
        mname = model_names_by_key[key]
        prec_c, rec_c, _ = precision_recall_curve(y_dev, probs)
        ap_v = average_precision_score(y_dev, probs)
        ax.plot(rec_c, prec_c, lw=2.0, color=PALETTE.get(mname, "#333333"), label=f"{mname} (OOF AP={ap_v:.4f})")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_title(f"Kurva Precision-Recall & Average Precision (AP) OOF Nested CV (N = {len(y_dev):,})", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.1)
    fig.text(0.5, -0.02, "Metrik AP dihitung dengan sklearn.metrics.average_precision_score (bukan integrasi trapesium).", ha="center", fontsize=8.1, color="#555555")
    plt.tight_layout()
    out5 = figs_dir / "05_precision_recall_curve.png"
    plt.savefig(out5, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(out5.name)

    # 6. Calibration / Reliability Curve (Probabilitas Mentah)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.plot([0, 1], [0, 1], "k:", lw=1.4, label="Garis Kalibrasi Ideal")
    for key, probs in oof_probs_by_model.items():
        if key == "dummy":
            continue
        mname = model_names_by_key[key]
        prob_true, prob_pred = calibration_curve(y_dev, probs, n_bins=10, strategy="uniform")
        ece_v = compute_ece(y_dev, probs, n_bins=10)
        ax.plot(prob_pred, prob_true, marker="o", lw=1.8, color=PALETTE.get(mname, "#333333"), label=f"{mname} (OOF ECE={ece_v:.4f})")
    ax.set_xlabel("Rata-rata Probabilitas Prediksi Mentah")
    ax.set_ylabel("Proporsi Churn Aktual")
    ax.set_title(f"Reliability Diagram Probabilitas Mentah 10-Bin OOF (N = {len(y_dev):,})", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.3)
    fig.text(0.5, -0.02, "Evaluasi probabilitas mentah (tidak memakai CalibratedClassifierCV).", ha="center", fontsize=8.3, color="#555555")
    plt.tight_layout()
    out6 = figs_dir / "06_calibration_curve.png"
    plt.savefig(out6, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(out6.name)

    # 7. Confusion Matrix (membedakan jelas t=0.50 vs kebijakan per-fold aktual)
    best_name = model_names_by_key[best_model_key]
    best_probs = oof_probs_by_model[best_model_key]
    cm_def = confusion_matrix(y_dev, (best_probs >= 0.50).astype(int), labels=[0, 1])
    cm_sel = confusion_matrix(y_dev, best_oof_preds_selected, labels=[0, 1])
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    for ax_cm, cm_val, sub_t in [
        (axes[0], cm_def, "Threshold Global Default (t = 0.50)"),
        (
            axes[1],
            cm_sel,
            f"Kebijakan Threshold Per-Fold Aktual\n(t_k berbeda tiap fold; ringkasan median = {selected_threshold_median:.2f})",
        ),
    ]:
        ax_cm.imshow(cm_val, cmap="Blues", aspect="auto")
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Pred: No", "Pred: Yes"])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_yticklabels(["Aktual: No", "Aktual: Yes"])
        ax_cm.set_title(sub_t, fontweight="bold", fontsize=10.0)
        thresh_c = cm_val.max() / 2.0
        for r in range(2):
            for c in range(2):
                ax_cm.text(
                    c, r, f"{cm_val[r, c]:,}", ha="center", va="center",
                    color="white" if cm_val[r, c] > thresh_c else "black",
                    fontsize=11.5, fontweight="bold",
                )
    fig.suptitle(f"Confusion Matrix OOF Nested CV — {best_name} (N = {len(y_dev):,})", fontweight="bold", y=1.03)
    plt.tight_layout()
    out7 = figs_dir / "07_confusion_matrix.png"
    plt.savefig(out7, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(out7.name)

    # 8. Threshold-Cost Analysis: memisahkan jelas kurva sweep global pooled vs titik realisasi per-fold
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2))
    axes[0].plot(
        sweep_best_oof_df["Threshold"],
        sweep_best_oof_df["Expected_Cost_USD"],
        color="#1f77b4",
        lw=2.1,
        label="Sweep Threshold Global (Pooled OOF)",
    )
    axes[0].scatter(
        [actual_perfold_mean_threshold],
        [actual_perfold_total_cost_usd],
        color="#d62728",
        marker="*",
        s=190,
        zorder=5,
        label=f"Realisasi Kebijakan Per-Fold Aktual (mean t={actual_perfold_mean_threshold:.2f}, ${actual_perfold_total_cost_usd:,.0f})",
    )
    axes[0].axvline(selected_threshold_median, color="#2ca02c", linestyle="--", lw=1.4, label=f"Ringkasan Visual Median t_k ({selected_threshold_median:.2f})")
    axes[0].axvline(0.50, color="#7f7f7f", linestyle=":", lw=1.4, label="Default Global (t = 0.50)")
    axes[0].set_xlabel("Threshold Probabilitas [0.00 - 1.00]")
    axes[0].set_ylabel(f"Simulasi Expected Cost (USD; FP=${SIMULATION_COST_FP_USD:.0f}, FN=${SIMULATION_COST_FN_USD:.0f})")
    axes[0].set_title(f"Panel A: Kurva Sweep Global vs Realisasi Per-Fold ({best_name})", fontweight="bold")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper left", fontsize=7.9)

    axes[1].plot(
        sweep_best_oof_df["Threshold"],
        sweep_best_oof_df["Flag_Rate_Pct"],
        color="#ff7f0e",
        lw=2.1,
        label="Flag Rate Sweep Global (Pooled OOF)",
    )
    axes[1].scatter(
        [actual_perfold_mean_threshold],
        [actual_perfold_flag_rate_pct],
        color="#d62728",
        marker="*",
        s=190,
        zorder=5,
        label=f"Realisasi Per-Fold Aktual (Flag={actual_perfold_flag_rate_pct:.2f}%)",
    )
    axes[1].axhline(CRM_CAPACITY_MAX_PCT, color="#d62728", linestyle="--", lw=1.5, label=f"Batas Simulasi Proporsi Flag ({CRM_CAPACITY_MAX_PCT:.0f}%)")
    axes[1].axvline(selected_threshold_median, color="#2ca02c", linestyle="--", lw=1.4, label=f"Ringkasan Visual Median t_k ({selected_threshold_median:.2f})")
    axes[1].set_xlabel("Threshold Probabilitas [0.00 - 1.00]")
    axes[1].set_ylabel("Flag Rate (%)")
    axes[1].set_title("Panel B: Flag Rate Sweep Global vs Realisasi Kebijakan Per-Fold", fontweight="bold")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right", fontsize=7.9)
    fig.suptitle(f"Simulasi Kebijakan Threshold Biaya Asimetris pada OOF Nested CV (N = {len(y_dev):,})", fontweight="bold", y=1.02)
    fig.text(0.5, -0.02, "Catatan: Garis kurva memakai satu threshold global pada pooled OOF; tanda bintang menunjukkan realisasi aktual kebijakan threshold spesifik per fold (Tabel 05b).", ha="center", fontsize=8.1, color="#555555")
    plt.tight_layout()
    out8 = figs_dir / "08_threshold_cost_analysis.png"
    plt.savefig(out8, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(out8.name)

    # 9. Subgroup Performance
    seg_plot = subgroup_df.iloc[::-1].copy()
    y_s = np.arange(len(seg_plot))
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.barh(y_s - 0.25, seg_plot["Recall"] * 100.0, height=0.24, color="#2ca02c", label="Recall (%)")
    ax.barh(y_s, seg_plot["Precision"] * 100.0, height=0.24, color="#1f77b4", label="Precision (%)")
    ax.barh(y_s + 0.25, seg_plot["False_Positive_Rate"] * 100.0, height=0.24, color="#d62728", alpha=0.85, label="False Positive Rate (%)")
    ax.set_yticks(y_s)
    ax.set_yticklabels([f"{s} (n={n}, pos={p})" for s, n, p in zip(seg_plot["Segmen"], seg_plot["Jumlah_Sampel"], seg_plot["Jumlah_Churn"])], fontsize=8.8)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Persentase (%) pada Prediksi OOF Nested CV (Kebijakan Threshold Per-Fold)")
    ax.set_title(f"Performa Subgrup {best_name} (N = {len(y_dev):,})", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.6)
    plt.tight_layout()
    out9 = figs_dir / "09_subgroup_performance.png"
    plt.savefig(out9, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(out9.name)

    # 10. Error Analysis
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.9))
    probs_neg = best_probs[y_dev == 0]
    probs_pos = best_probs[y_dev == 1]
    axes[0].hist(probs_neg, bins=25, alpha=0.65, color="#4c78a8", density=True, label="Aktual: No Churn")
    axes[0].hist(probs_pos, bins=25, alpha=0.65, color="#e45756", density=True, label="Aktual: Churn")
    axes[0].axvline(selected_threshold_median, color="#2ca02c", linestyle="--", lw=1.8, label=f"Ringkasan Visual Median t_k ({selected_threshold_median:.2f})")
    axes[0].set_xlabel("Probabilitas Prediksi OOF")
    axes[0].set_ylabel("Densitas")
    axes[0].set_title("Panel A: Sebaran Skor Probabilitas Kelas Aktual vs Prediksi", fontweight="bold")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.2)

    miss_seg = subgroup_df.sort_values(by="Miss_Rate", ascending=True)
    bars_e = axes[1].barh(miss_seg["Segmen"], miss_seg["Miss_Rate"] * 100.0, color="#e45756", edgecolor="black", alpha=0.85)
    for b, mr in zip(bars_e, miss_seg["Miss_Rate"] * 100.0):
        axes[1].text(mr + 1.2, b.get_y() + b.get_height() / 2.0, f"{mr:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xlim(0, 112)
    axes[1].set_xlabel("Miss Rate / False Negative Rate (%)")
    axes[1].set_title(f"Panel B: Miss Rate per Segmen ({len(concrete_cases_df)} Kasus Anonim Diaudit)", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.25)
    fig.suptitle(f"Audit Pola Kesalahan Prediksi OOF Nested CV — {best_name} (N = {len(y_dev):,})", fontweight="bold", y=1.02)
    plt.tight_layout()
    out10 = figs_dir / "10_error_analysis.png"
    plt.savefig(out10, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(out10.name)

    return generated_files
