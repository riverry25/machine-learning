# Draf Bagian Hasil Artikel UAS

*(Seluruh angka pada dokumen ini berasal langsung dari keluaran eksekusi v3 `python src/run_end_to_end.py` pada berkas di `outputs/tables/` dan `outputs/figures/`.)*

---

## 1. Karakteristik dan Kualitas Data
Dataset *Telco Customer Churn* terdiri atas `7.043` baris dan `21` kolom (`outputs/tables/00_data_audit.csv`, `outputs/figures/01_target_distribution.png`), dengan prevalensi `Churn = Yes` sebesar `26,54%` (`1.869` akun) dan `Churn = No` sebesar `73,46%` (`5.174` akun). Validasi *checksum* kanonis (LF) lolos terhadap hash resmi IBM (`16320C9C1EC7...`). Terdapat `11` nilai hilang (`0,16%`) yang seluruhnya berada pada `TotalCharges` saat `tenure = 0` (`outputs/figures/02_missing_values.png`), `0` duplikasi `customerID`, `22` duplikasi fitur+label, `40` duplikasi fitur tanpa label dengan `18` profil berlabel konflik (`42` baris), serta `0` *outlier* `1.5x IQR`. Uji sensitivitas strategi imputasi (`outputs/tables/03_imputation_sensitivity.csv`) memperlihatkan selisih `CV5 ROC-AUC` antara `median` dan `0.0` sangat kecil (`LogisticRegression`: `0,8461` vs `0,8462`; `GradientBoosting`: `0,8477` vs `0,8476`).

## 2. Perbandingan Model pada Nested Cross-Validation (`X_dev`, $N = 5.634$)
Hasil evaluasi utama pada `outputs/tables/01_nested_cv_comparison.csv` (`outputs/figures/03_nested_cv_comparison.png`, `04_roc_curve.png`, `05_precision_recall_curve.png`, `06_calibration_curve.png`) dengan threshold dasar `t = 0,50`:

| Model | ROC-AUC Mean ± Std | PR-AUC | F1 (`t=0.50`) | Recall (`t=0.50`) | Balanced Acc | Brier | ECE | Total Selection/Train (dtk/fold) | Final Refit (dtk/fold) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DummyClassifier` | `0,5000 ± 0,0000` | `0,2654` | `0,0000` | `0,0000` | `0,5000` | `0,2654` | `0,2654` | `0,066` | `0,029` |
| `LogisticRegression` | `0,8463 ± 0,0142` | `0,6603` | `0,5974` | `0,5505` | `0,7227` | `0,1350` | **`0,0301`** | `1,838` | `0,054` |
| `DecisionTreeClassifier` | `0,8293 ± 0,0105` | `0,6084` | `0,5386` | `0,4662` | `0,6861` | `0,1415` | `0,0316` | `1,454` | `0,037` |
| `MLPClassifier` | `0,8451 ± 0,0123` | `0,6598` | **`0,6014`** | **`0,5525`** | **`0,7254`** | `0,1354` | `0,0330` | `11,671` | `0,604` |
| `GradientBoostingClassifier` | **`0,8481 ± 0,0158`** | **`0,6654`** | `0,5702` | `0,4896` | `0,7039` | **`0,1345`** | `0,0357` | `10,359` | `0,387` |

Seluruh proses berjalan dengan **`0` *ConvergenceWarning*** tercatat pada `experiment_log.json`. Pemisahan metrik waktu memperlihatkan bahwa sebagian besar beban komputasi `MLP` (`11,671 dtk/fold`) dan `GradientBoosting` (`10,359 dtk/fold`) berasal dari pencarian `12` kandidat × `3` lipatan dalam, sementara waktu *refit* akhir satu model berkisar antara `0,054 dtk` (`LogisticRegression`) hingga `0,604 dtk` (`MLP`).

## 3. Simulasi Kebijakan Threshold Per-Fold (`outputs/tables/05b_threshold_operations_summary.csv`)
Pemilihan threshold `t_k` pada *internal calibration split* (`20%` dari *outer-training*, rentang `[0.00, 1.00]`, batas simulasi `<= 40%`) menurunkan total biaya simulasi 5 fold secara drastis dibandingkan threshold bawaan `t = 0,50` (`outputs/figures/07_confusion_matrix.png`, `08_threshold_cost_analysis.png`):
- **`LogisticRegression` (rata-rata `t = 0,278`):** total biaya simulasi 5 fold turun dari `$89.340` menjadi **`$58.020`** (`Recall = 0,7946`, **`F1 = 0,6351`**) dengan realisasi *Flag Rate* *outer-validation* sebesar **`39,88%`**, tetap patuh di bawah batas simulasi `40%`.
- **`GradientBoostingClassifier` (rata-rata `t = 0,272`):** total biaya simulasi 5 fold turun dari `$98.340` menjadi **`$58.480`** (`Recall = 0,7940`, `F1 = 0,6319`), namun realisasi *Flag Rate* *outer-validation* sebesar **`40,17%`** sedikit melampaui batas `40%` (`+0,17` poin persentase) akibat variansi antar-fold.
- **`MLPClassifier` (rata-rata `t = 0,280`):** biaya simulasi turun dari `$88.700` ke `$62.480` (`Flag Rate = 39,74%`).

Pada `outputs/figures/08_threshold_cost_analysis.png`, titik realisasi aktual kebijakan per-fold ditampilkan terpisah dari garis kurva *sweep* threshold global pada *pooled OOF*, menegaskan bahwa penerapan threshold spesifik per-fold tidak identik dengan satu threshold global.

## 4. Evaluasi Holdout Historis P11–P13 ($N = 1.409$) dan Hasil Negatif
Pada partisi `X_test_final` (`outputs/tables/04_historical_holdout_evaluation.csv`), `GradientBoostingClassifier` mencatat `ROC-AUC = 0,8455`, `PR-AUC = 0,6578`, dan `ECE = 0,0140` (biaya simulasi `$14.660` pada `t = 0,26` dengan `Flag Rate = 41,80%`; dan `$15.480` pada referensi `t = 0,30` dengan `Flag Rate = 39,25%`), sementara `LogisticRegression` mencatat `ROC-AUC = 0,8407`, `PR-AUC = 0,6267`, `ECE = 0,0272` (biaya `$15.660` pada `t = 0,28` dengan `Flag Rate = 39,89%`).

Sebagai pelaporan objektif atas **hasil negatif**:
1. Dalam skema Nested CV beranggaran *tuning* setara, keunggulan rata-rata `ROC-AUC` `GradientBoosting` (`0,8481`) atas `LogisticRegression` (`0,8463`) hanyalah **`+0,0018`**. Sebaliknya, pada kebijakan simulasi biaya asimetris, `LogisticRegression` mencatat biaya simulasi 5 fold lebih rendah (`$58.020` vs `$58.480`), `F1` lebih tinggi (`0,6351` vs `0,6319`), `ECE` lebih rendah (`0,0301` vs `0,0357`), kepatuhan penuh pada batas simulasi `<= 40%` (`39,88%` vs `40,17%`), serta beban waktu seleksi+pelatihan ~5,6× lebih cepat.
2. Uji *paired bootstrap* `3.000` ulangan pada holdout historis (`outputs/tables/04b_historical_holdout_bootstrap.csv`) mengonfirmasi selisih `GradientBoosting - LogisticRegression` **tidak signifikan 95%** pada `ROC-AUC` (`+0,0047`, 95% CI `[-0,0018; 0,0114]`) maupun biaya simulasi di `t = 0,30` (`-$1.040`, 95% CI `[-$2.380; +$300]`), dan hanya signifikan pada `PR-AUC` (`+0,0311`, 95% CI `[0,0071; 0,0524]`).

## 5. Audit Kesalahan Subgrup dan Kasus Anonim
Evaluasi OOF Nested CV `GradientBoostingClassifier` pada kebijakan threshold per-fold (`outputs/tables/06_subgroup_performance.csv`, `outputs/figures/09_subgroup_performance.png`, `10_error_analysis.png`) menunjukkan:
- **Kontrak `Two year` (`n = 1.359`, `n_churn = 39`):** `Recall = 0,00%` (`95% CI [0,000; 0,090]`, `Miss Rate = 100,00%`), dengan ketidakpastian lebar karena jumlah sampel positif kecil (`< 50`).
- **Kontrak `One year` (`n = 1.173`, `n_churn = 130`):** `Recall = 11,54%` (`95% CI [0,071; 0,182]`, `Miss Rate = 88,46%`).
- **`Tenure > 24` bulan (`n = 3.079`, `n_churn = 439`):** `Recall = 53,99%`, `Miss Rate = 46,01%` vs `tenure <= 24` (`Recall = 89,96%`, `Miss Rate = 10,04%`).
- **`SeniorCitizen = 1` (`n = 920`, `n_churn = 378`):** `FPR = 45,94%`, dua kali lipat `SeniorCitizen = 0` (`22,99%`).

Tiga kasus anonim pada `outputs/tables/07_concrete_error_cases.csv` (`CASE_FP_01`: kontrak bulanan, `tenure=1`, `Fiber optic`, `$72.10`, prob `0,8631` namun `Churn=0`; `CASE_FN_01`: kontrak `Two year`, `tenure=59`, `$19.35`, prob `0,0187` namun `Churn=1`; `CASE_AMB_01`: kontrak bulanan, `tenure=17`, `$90.20`, prob `0,2800` tepat pada batas `0,28`) disajikan sebagai profil fitur teramati dan hipotesis kualitatif (bukan bukti atribusi kausal/SHAP).

## 6. Implikasi Akademis dan Keterbatasan
Untuk artikel UAS, temuan utama menegaskan bahwa pada dataset *snapshot* tabular `N = 7.043`, **penyelarasan *threshold* berbasis simulasi biaya asimetris jauh lebih dominan daripada peningkatan kompleksitas algoritma**, dan `LogisticRegression` merupakan model yang sangat kuat serta efisien di samping `GradientBoostingClassifier`. Keterbatasan mencakup ketiadaan *timestamp* (sehingga model bukan alat retensi prospektif), tidak adanya validasi eksternal, ketiadaan kalibrasi probabilitas eksplisit, serta ketidakpastian status redistribusi dataset (lihat [docs/limitations.md](../docs/limitations.md)).
