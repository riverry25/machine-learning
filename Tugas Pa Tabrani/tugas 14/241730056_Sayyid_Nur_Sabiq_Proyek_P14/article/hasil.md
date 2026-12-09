# Draf Bagian Hasil Artikel UAS

*(Seluruh angka pada naskah ini berasal langsung dari keluaran eksekusi v4 `python src/run_end_to_end.py` pada berkas di `outputs/tables/` dan `outputs/figures/`.)*

---

## 1. Karakteristik dan Kualitas Data
Dataset *Telco Customer Churn* (IBM, [@ibm_telco_churn_repo]) memuat `7.043` baris dan `21` kolom (`outputs/tables/00_data_audit.csv`, `outputs/figures/01_target_distribution.png`), dengan prevalensi `Churn = Yes` sebesar `26,54%` (`1.869` akun) dan `Churn = No` sebesar `73,46%` (`5.174` akun). Validasi aktif *checksum* kanonis (LF) lolos terhadap hash resmi IBM (`16320C9C1EC7...`). Ditemukan `11` nilai hilang (`0,16%`) yang seluruhnya berada pada `TotalCharges` saat `tenure = 0` (`outputs/figures/02_missing_values.png`), `0` duplikasi `customerID`, `22` duplikasi fitur+label, `40` duplikasi fitur tanpa label dengan `18` profil berlabel konflik (`42` baris), serta `0` *outlier* `1.5x IQR`. Uji sensitivitas imputasi di dalam `Pipeline` (Pedregosa et al., 2011 [@pedregosa2011scikit]; `outputs/tables/03_imputation_sensitivity.csv`) memperlihatkan selisih `CV5 ROC-AUC` antara `median` dan `0.0` sangat kecil (`LogisticRegression`: `0,8461` vs `0,8462`; `GradientBoosting`: `0,8477` vs `0,8476`).

## 2. Perbandingan Model pada Nested Cross-Validation (`X_dev`, $N = 5.634$)
Hasil evaluasi utama pada `outputs/tables/01_nested_cv_comparison.csv` (`outputs/figures/03_nested_cv_comparison.png`, `04_roc_curve.png`, `05_precision_recall_curve.png`, `06_calibration_curve.png`) dengan threshold dasar `t = 0,50` dan model konsisten antara seleksi threshold dan evaluasi:

| Model | ROC-AUC Mean ± Std | Average Precision (AP) | F1 (`t=0.50`) | Recall (`t=0.50`) | Balanced Acc | Brier | ECE | Total Selection/Train (dtk/fold)* | Single Best Fit (dtk/fold)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DummyClassifier` | `0,5000 ± 0,0000` | `0,2654` | `0,0000` | `0,0000` | `0,5000` | `0,2654` | `0,2654` | `0,075` | `0,051` |
| `LogisticRegression` | `0,8455 ± 0,0138` | `0,6607` | **`0,5989`** | **`0,5512`** | **`0,7235`** | `0,1353` | `0,0312` | `3,407` | `0,082` |
| `DecisionTreeClassifier` | `0,8220 ± 0,0162` | `0,6020` | `0,5464` | `0,4876` | `0,6905` | `0,1437` | **`0,0284`** | `3,161` | `0,069` |
| `MLPClassifier` | `0,8358 ± 0,0117` | `0,6452` | `0,5864` | `0,5391` | `0,7159` | `0,1391` | `0,0334` | `19,618` | `0,533` |
| `GradientBoostingClassifier` | **`0,8468 ± 0,0150`** | **`0,6637`** | `0,5643` | `0,4809` | `0,7002` | **`0,1351`** | `0,0337` | `9,384` | `0,297` |

*\*Catatan: Durasi komputasi merupakan benchmark satu kali eksekusi CLI pada lingkungan pengujian (Windows, Python `3.14.5`) dan dapat bervariasi antar-mesin maupun antar-run. Seluruh pelatihan mencatat **`0` *ConvergenceWarning***.*

Temuan ini selaras dengan literatur perbandingan model tabular berukuran menengah yang menunjukkan model berbasis *gradient boosting* dan model linear terregulasi cenderung lebih kompetitif serta lebih efisien dibandingkan jaringan saraf pada data tabular terstruktur (Grinsztajn et al., 2022 [@grinsztajn2022tree]).

## 3. Simulasi Kebijakan Threshold Per-Fold dan Variansi Batas 40%
Pemilihan threshold `t_k` pada *internal calibration split* `20%` (rentang `[0.00, 1.00]`, batas simulasi `<= 40%`) menurunkan total biaya simulasi 5 fold secara nyata dibanding `t = 0,50` (`outputs/tables/05b_threshold_operations_summary.csv`, `outputs/figures/07_confusion_matrix.png`, `08_threshold_cost_analysis.png`):
- **`GradientBoostingClassifier` (rata-rata `t = 0,272`):** total biaya simulasi 5 fold turun dari `$99.780` menjadi **`$58.340`** (`Recall = 0,7946`, `F1 = 0,6323`), dengan *Flag Rate* rata-rata `40,17%` (rentang antar-fold **`38,01%–41,17%`**, hanya **`1/5` fold `<= 40%`**).
- **`LogisticRegression` (rata-rata `t = 0,278`):** total biaya simulasi 5 fold turun dari `$89.140` menjadi **`$59.140`** (`Recall = 0,7907`, `F1 = 0,6296`), dengan *Flag Rate* rata-rata `40,13%` (rentang antar-fold **`36,86%–42,86%`**, hanya **`2/5` fold `<= 40%`**).
- **Referensi Historis `t = 0,30`:** karena menyisakan margin keamanan di bawah ambang `40%`, baik `GradientBoosting` (`37,01%`, rentang `35,67%–38,42%`, **`5/5` fold `<= 40%`**, biaya `$63.740`) maupun `LogisticRegression` (`38,06%`, rentang `36,86%–39,84%`, **`5/5` fold `<= 40%`**, biaya `$60.440`) memenuhi batas di seluruh 5 fold.

Temuan penting ini menegaskan bahwa **rata-rata *flag rate* lintas fold bukan jaminan kepatuhan kapasitas pada setiap fold atau batch tunggal**. Apabila `40%` diperlakukan sebagai *hard cap* pada setiap batch penggunaan, kebijakan probabilitas tetap perlu diganti dengan pemeringkatan *top-k* beserta aturan penanganan skor seri (*tie handling*).

## 4. Evaluasi Holdout Historis P11–P13 ($N = 1.409$) dan Hasil Negatif
Pada partisi `X_test_final` (`outputs/tables/04_historical_holdout_evaluation.csv`), `GradientBoostingClassifier` meraih `ROC-AUC = 0,8463`, `AP = 0,6602`, `ECE = 0,0144` (biaya simulasi `$14.360` pada `t = 0,26` dengan `Flag Rate = 41,73%`; `$15.820` pada `t = 0,30` dengan `Flag Rate = 37,97%`), sedangkan `LogisticRegression` meraih `ROC-AUC = 0,8406`, `AP = 0,6250`, `ECE = 0,0256` (biaya `$15.900` pada `t = 0,28` dengan `Flag Rate = 39,74%`).

Sebagai pelaporan jujur atas **hasil negatif** (Tabrani, [@tabrani_modul_p14]):
1. Di bawah Nested CV beranggaran *tuning* setara (`12` kandidat), keunggulan rata-rata `ROC-AUC` `GradientBoosting` (`0,8468`) atas `LogisticRegression` (`0,8455`) hanyalah **`+0,0013`** (`AP`: `+0,0030`), sementara `LogisticRegression` unggul pada `F1` (`0,5989` vs `0,5643`), `Recall` (`0,5512` vs `0,4809`), `Balanced Accuracy` (`0,7235` vs `0,7002`), dan efisiensi waktu (~`2,8×` lebih cepat pada total seleksi dan ~`3,6×` lebih cepat pada *single fit*).
2. Uji *paired bootstrap* `3.000` ulangan pada holdout historis (`outputs/tables/04b_historical_holdout_bootstrap.csv`) menunjukkan selisih `GradientBoosting - LogisticRegression` **tidak signifikan pada taraf 95%** untuk `ROC-AUC` (`+0,0057`, 95% CI `[-0,0013; 0,0128]`) maupun biaya simulasi pada `t = 0,30` (`-$900`, 95% CI `[-$2.300; +$440,5]`), dan hanya signifikan pada `Average Precision` (`+0,0352`, 95% CI `[0,0106; 0,0566]`).

## 5. Audit Kesalahan Subgrup dan Kasus Anonim
Evaluasi OOF Nested CV `GradientBoostingClassifier` pada kebijakan threshold per-fold (`outputs/tables/06_subgroup_performance.csv`, `outputs/figures/09_subgroup_performance.png`, `10_error_analysis.png`) mencatat:
- **Kontrak `Two year` (`n = 1.359`, `n_churn = 39`):** `Recall = 0,00%` (`95% CI [0,000; 0,090]`, `Miss Rate = 100,00%`), dengan interval ketidakpastian lebar karena jumlah kasus positif kecil (`< 50`).
- **Kontrak `One year` (`n = 1.173`, `n_churn = 130`):** `Recall = 12,31%` (`95% CI [0,077; 0,191]`, `Miss Rate = 87,69%`).
- **`Tenure > 24` bulan (`n = 3.079`, `n_churn = 439`):** `Recall = 55,35%`, `Miss Rate = 44,65%` vs `tenure <= 24` (`Recall = 89,49%`).
- **`SeniorCitizen = 1` (`n = 920`, `n_churn = 378`):** `FPR = 44,83%` vs `SeniorCitizen = 0` (`23,13%`).

Tiga kasus anonim (`outputs/tables/07_concrete_error_cases.csv`: `CASE_FP_01`, `CASE_FN_01`, `CASE_AMB_01`) disajikan sebagai profil fitur teramati beserta **hipotesis kualitatif** (bukan hasil atribusi SHAP atau koefisien kausal).

## 6. Implikasi Akademis dan Keterbatasan
Untuk artikel UAS, temuan utama menunjukkan bahwa penentuan *threshold* berbasis simulasi biaya asimetris jauh lebih dominan terhadap penurunan biaya simulasi dibanding peningkatan kompleksitas model, sementara `LogisticRegression` tetap menjadi pembanding sederhana yang sangat kuat di samping `GradientBoostingClassifier` (Sculley et al., 2015 [@sculley2015hidden]). Keterbatasan meliputi sifat *snapshot* tanpa *timestamp*, ketiadaan evaluasi eksternal, belum adanya kalibrasi probabilitas eksplisit, variansi *flag rate* antar-fold, serta izin redistribusi CSV yang belum terverifikasi ([docs/limitations.md](../docs/limitations.md)).

---

## Daftar Pustaka (Sinkron dengan `article/references.bib`)
1. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track*. (`grinsztajn2022tree`)
2. IBM. *Telco Customer Churn Sample Dataset (IBM ICP4D Repository)*. https://github.com/IBM/telco-customer-churn-on-icp4d (`ibm_telco_churn_repo`)
3. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. (`pedregosa2011scikit`)
4. Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). Hidden Technical Debt in Machine Learning Systems. *Advances in Neural Information Processing Systems (NeurIPS)*, 28. (`sculley2015hidden`)
5. Tabrani, A. *Modul Pembelajaran Mandiri Pertemuan 14: Implementasi Proyek Pembelajaran Mesin*. Program Studi Informatika, UIN Sultan Maulana Hasanuddin Banten. (`tabrani_modul_p14`)
