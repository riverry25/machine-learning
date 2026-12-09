# Draf Bagian Hasil Artikel UAS

*(Setiap angka dalam naskah ini berasal langsung dari keluaran eksekusi `python src/run_end_to_end.py` pada berkas di `outputs/tables/` dan `outputs/figures/`.)*

---

## 1. Karakteristik dan Kualitas Data
Dataset *Telco Customer Churn* memuat `7.043` baris dan `21` kolom (`outputs/tables/00_data_audit.csv`, `outputs/figures/01_target_distribution.png`), dengan proporsi target tidak seimbang sebesar `26,54%` (`1.869` akun `Yes`) dan `73,46%` (`5.174` akun `No`). Pemeriksaan kualitas mengonfirmasi `11` nilai hilang (`0,16%`) yang seluruhnya terjadi pada `TotalCharges` untuk pelanggan `tenure = 0` (`outputs/figures/02_missing_values.png`). Tidak ada `customerID` ganda (`0`), tetapi terdapat `22` duplikasi kombinasi fitur+label serta `40` duplikasi profil fitur tanpa label yang memuat `18` profil berlabel konflik (`42` baris). Uji sensitivitas strategi imputasi (`outputs/tables/03_imputation_sensitivity.csv`) menunjukkan selisih skor `CV5 ROC-AUC` antara imputasi `median` dan `0.0` di dalam `Pipeline` sangat kecil, yakni `0,8461` vs `0,8462` pada `LogisticRegression` dan `0,8477` vs `0,8476` pada `GradientBoostingClassifier`.

## 2. Perbandingan Model pada Nested Cross-Validation (`X_dev`, $N = 5.634$)
Hasil utama pada `outputs/tables/01_nested_cv_comparison.csv` (`outputs/figures/03_nested_cv_comparison.png`, `04_roc_curve.png`, `05_precision_recall_curve.png`, `06_calibration_curve.png`) menunjukkan seluruh algoritma aktif jauh mengungguli baseline naif `DummyClassifier` (`ROC-AUC = 0,5000 ± 0,0000`; `PR-AUC = 0,2654`):

| Model | ROC-AUC Mean ± Std | PR-AUC | F1 (`t=0.50`) | Recall (`t=0.50`) | Precision (`t=0.50`) | Balanced Acc | Brier Score | ECE 10-Bin | Mean Fit Time/Fold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DummyClassifier` | `0,5000 ± 0,0000` | `0,2654` | `0,0000` | `0,0000` | `0,0000` | `0,5000` | `0,2654` | `0,2654` | `0,131 dtk` |
| `LogisticRegression` | `0,8463 ± 0,0144` | `0,6607` | **`0,5974`** | **`0,5498`** | `0,6552` | **`0,7226`** | `0,1349` | **`0,0298`** | `2,000 dtk` |
| `DecisionTreeClassifier` | `0,8283 ± 0,0116` | `0,6118` | `0,5442` | `0,4769` | `0,6352` | `0,6891` | `0,1421` | `0,0300` | `1,706 dtk` |
| `MLPClassifier` | `0,8452 ± 0,0130` | `0,6574` | `0,5906` | `0,5351` | `0,6610` | `0,7180` | `0,1354` | `0,0304` | `12,388 dtk` |
| `GradientBoostingClassifier` | **`0,8479 ± 0,0138`** | **`0,6635`** | `0,5826` | `0,5077` | **`0,6848`** | `0,7113` | **`0,1345`** | `0,0313` | `12,184 dtk` |

Seluruh pelatihan berjalan dengan `0` *ConvergenceWarning* tercatat di `experiment_log.json`. Variasi antar-fold pada `outputs/tables/02_nested_cv_per_fold.csv` berkisar antara `0,8251`–`0,8636` untuk `LogisticRegression` dan `0,8295`–`0,8631` untuk `GradientBoostingClassifier`, memperlihatkan kestabilan performa yang berdekatan di seluruh lima lipatan luar.

## 3. Simulasi Threshold Operasional dan Kapasitas CRM
Penyeleksian threshold secara bebas *leakage* pada *inner-OOF outer-training* (`outputs/tables/05b_threshold_operations_summary.csv`, `outputs/figures/07_confusion_matrix.png`, `08_threshold_cost_analysis.png`) menurunkan total biaya simulasi 5 fold dibandingkan threshold bawaan `t = 0,50`:
- Pada `GradientBoostingClassifier`, pergeseran ke rata-rata threshold terpilih `0,27` menurunkan total biaya simulasi 5 fold dari `$95.360` menjadi **`$58.060`** (`Recall = 0,7966`, `F1 = 0,6328`). Namun, rata-rata *Flag Rate* di *outer-validation* sedikit melampaui kuota ke angka **`40,29%`** akibat fluktuasi antar-lipatan saat ambang dikunci hanya dari data latih.
- Pada `LogisticRegression`, rata-rata threshold terpilih `0,28` menurunkan total biaya simulasi 5 fold dari `$89.420` menjadi **`$59.260`** (`Recall = 0,7860`, **`F1 = 0,6329`**) dengan *Flag Rate* **`39,37%`** yang tetap berada di bawah batas kapasitas `40%`. Sebagai referensi historis P11 (`t = 0,30`), biaya simulasi 5 fold tercatat `$61.040` untuk `LogisticRegression` dan `$62.620` untuk `GradientBoosting`.

## 4. Evaluasi Holdout Historis P11–P13 ($N = 1.409$) dan Hasil Negatif
Pada partisi `X_test_final` (`outputs/tables/04_historical_holdout_evaluation.csv`), `GradientBoostingClassifier` mencatat `ROC-AUC = 0,8454` (`PR-AUC = 0,6607`, biaya `$15.500` pada `t = 0,29` dan `$15.960` di referensi `t = 0,30`), sedangkan `LogisticRegression` mencatat `ROC-AUC = 0,8407` (`PR-AUC = 0,6267`, biaya `$15.660` pada `t = 0,28` dan `$16.520` di `t = 0,30`).

Sebagai pelaporan objektif atas **hasil negatif**, penelitian ini menemukan dua bukti yang tidak mendukung dugaan awal keunggulan telak model kompleks:
1. Dalam skema Nested CV yang menyetarakan anggaran *tuning* (`12` kandidat per model), keunggulan rata-rata `ROC-AUC` `GradientBoostingClassifier` (`0,8479`) atas `LogisticRegression` (`0,8463`) hanya terpaut **`0,0016`**, sementara `LogisticRegression` justru unggul pada `F1` (`0,5974` vs `0,5826`), `Recall` (`0,5498` vs `0,5077`), `Balanced Accuracy` (`0,7226` vs `0,7113`), `ECE` (`0,0298` vs `0,0313`), kepatuhan kuota CRM pada *outer-validation* (`39,37%` vs `40,29%`), dan kecepatan komputasi (~`6×` lebih cepat: `10,00 dtk` vs `60,92 dtk`).
2. Uji *paired bootstrap* `3.000` ulangan pada holdout historis (`outputs/tables/04b_historical_holdout_bootstrap.csv`) mengonfirmasi bahwa selisih `GradientBoosting - LogisticRegression` tidak signifikan pada `ROC-AUC` (`+0,0046`, 95% CI `[-0,0024; 0,0118]`) maupun selisih biaya simulasi di `t = 0,30` (`-$560`, 95% CI `[-$1.940; +$820]`), dan hanya signifikan pada `PR-AUC` (`+0,0340`, 95% CI `[0,0068; 0,0578]`).

## 5. Audit Kesalahan Subgrup dan Kasus Konkret
Evaluasi OOF Nested CV model `GradientBoostingClassifier` pada threshold terpilih (`outputs/tables/06_subgroup_performance.csv`, `outputs/figures/09_subgroup_performance.png`, `10_error_analysis.png`) memperlihatkan kesenjangan performa yang nyata:
- **Kontrak `Two year` (`n = 1.359`, `n_churn = 39`):** `Recall = 0,00%` (`95% CI [0,000; 0,090]`, `Miss Rate = 100,00%`). Mengingat ukuran sampel positif kecil (`< 50`), rentang ketidakpastian estimasi lebar.
- **Kontrak `One year` (`n = 1.173`, `n_churn = 130`):** `Recall = 16,15%` (`95% CI [0,108; 0,234]`, `Miss Rate = 83,85%`).
- **`Tenure > 24` bulan (`n = 3.079`, `n_churn = 439`):** `Recall = 56,95%`, `Miss Rate = 43,05%` (jauh lebih buruk dibanding `tenure <= 24` yang meraih `Recall = 89,11%`).
- **`SeniorCitizen = 1` (`n = 920`, `n_churn = 378`):** `False Positive Rate = 46,31%`, dua kali lebih tinggi dibandingkan `SeniorCitizen = 0` (`23,02%`). Perbedaan ini dicatat sebagai disparitas performa statistik yang perlu diselidiki lebih lanjut.

Pemeriksaan tiga kasus anonim konkret (`outputs/tables/07_concrete_error_cases.csv`) mengilustrasikan akar kesalahan: (1) `CASE_FP_01` (kontrak bulanan, `tenure=1`, `Fiber optic`, `MonthlyCharges=$84.6`, probabilitas `0,8842` namun aktual tidak *churn*); (2) `CASE_FN_01` (kontrak `Two year`, `tenure=53`, `MonthlyCharges=$19.75`, probabilitas `0,0196` sehingga terlewat meski aktual *churn*); serta (3) `CASE_AMB_01` (probabilitas `0,2800` persis di batas threshold `0,28`, menunjukkan ambiguitas sinyal campuran).

## 6. Implikasi Praktis dan Keterbatasan
Untuk artikel UAS, temuan utama menunjukkan bahwa **penentuan *threshold* berbasis asumsi biaya asimetris jauh lebih menentukan penurunan biaya simulasi (hingga ~34%–39% dibanding `t = 0,50`) dibandingkan kompleksitas model**, dan `LogisticRegression` merupakan kandidat pendamping yang sangat kompetitif bila transparansi koefisien serta kecepatan diutamakan. Keterbatasan utama meliputi ketiadaan data temporal untuk klaim prospektif, tidak tersedianya evaluasi eksternal, belum adanya kalibrasi probabilitas eksplisit, serta perlunya investigasi fitur penahan pada segmen kontrak jangka panjang (lihat [docs/limitations.md](../docs/limitations.md)).
