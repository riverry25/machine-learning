# Model Card — Klasifikasi Status Historis *Telco Customer Churn*

**Versi Dokumen:** 4.0 (Final Pasca-Audit Siklus 3 — Konsistensi Model Threshold & Pengemasan Teruji)  
**Mahasiswa / Pengembang:** Sayyid Nur Sabiq (`NIM: 241730056`, Kelas `5 INF B`)  
**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*) — Dosen: Ahmad Tabrani  
**Kandidat Peringkat Tertinggi (ROC-AUC Nested CV):** `GradientBoostingClassifier` (`0,8468 ± 0,0150`, `AP = 0,6637`)  
**Kandidat Pendamping Sederhana:** `LogisticRegression` (`ROC-AUC = 0,8455 ± 0,0138`, `AP = 0,6607`, `F1 = 0,5989` di `t=0,50`, lebih cepat & langsung dapat diinterpretasikan)  

---

## A. Tujuan dan Ruang Lingkup Model
- **Tujuan yang Dituju:** Analisis **klasifikasi status *churn* historis pada dataset *snapshot*** serta eksperimen akademik metodologi pembelajaran mesin (perbandingan diskriminasi, probabilitas mentah, dan simulasi sensitivitas kebijakan *threshold* biaya asimetris).
- **Bukan Tujuan Model:** Dokumentasi resmi IBM menjelaskan bahwa `Churn` menandai pelanggan yang telah meninggalkan perusahaan dalam bulan terakhir tanpa *timestamp* fitur vs kejadian. Model **tidak dibenarkan** untuk daftar kontak retensi prospektif atau *win-back*.
- **Jenis Permasalahan & Target:** Klasifikasi biner atas status `Churn` (`Yes = 1`, `No = 0`).

## B. Sumber dan Karakteristik Data
- **Nama Dataset:** *Telco Customer Churn Dataset* (`data/raw/Telco-Customer-Churn.csv`).
- **Sumber Resmi:** Repositori GitHub IBM ICP4D (`IBM/telco-customer-churn-on-icp4d`), dokumentasi IBM Cognos Analytics, serta Kaggle (`blastchar/telco-customer-churn`).
- **Unduhan Atomik & Validasi Checksum (`SHA-256`):** `load_raw_dataset()` mengunduh ke `.part` sementara, memvalidasi *checksum* kanonis LF terhadap `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`, lalu memindahkannya secara atomik hanya bila valid. Target kosong (`NaN`) ditolak secara eksplisit oleh `split_dataset()`.
- **Status Lisensi:** Repositori kode sumber IBM berlisensi Apache License 2.0, namun **lisensi atau izin redistribusi dataset belum dapat diverifikasi secara independen**. Berkas CSV mentah dikecualikan dari arsip `.zip` distribusi oleh `scripts/package_submission.py`.
- **Jumlah Sampel & Karakteristik:** `7.043` baris × `21` kolom (`1.869` `Yes` / `26,54%`, `5.174` `No` / `73,46%`); `19` fitur (`4` numerik + `15` kategorikal); `customerID` dibuang; `11` nilai kosong `TotalCharges` (`tenure = 0`); `0` duplikasi `customerID`; `22` duplikasi fitur+label; `40` duplikasi fitur tanpa label dengan `18` profil berlabel konflik (`42` baris); serta `13` profil fitur di `X_test_final` yang muncul juga di `X_dev`.

## C. Pengguna dan Konteks Penggunaan
- **Pengguna yang Dituju:** Dosen peninjau, peneliti/mahasiswa pembelajaran mesin, dan auditor metodologi eksperimen tabular.
- **Konteks Penggunaan:** Pembelajaran akademik, reproduksi klasifikasi status historis, serta simulasi teoretis pengaruh bobot biaya asimetris (`FP = $20`, `FN = $120`, batas simulasi `40%`) terhadap *threshold*.

## D. Metode dan Pipeline
- **Pipeline Anti-Leakage (`ColumnTransformer` + `Pipeline`):** Numerik (`SimpleImputer("median")` + `StandardScaler()`); Kategorikal (`SimpleImputer("most_frequent")` + `OneHotEncoder(drop="first", handle_unknown="ignore")`).
- **Pembagian Data:** `train_test_split` `80:20` *stratified* (`SEED = 42`): `X_dev` (`5.634`) untuk Nested CV dan `X_test_final` (`1.409`) sebagai **Historical Holdout Evaluation (P11–P13)**.
- **Nested CV & Konsistensi Model Threshold:** `5-fold` luar × `3-fold` dalam (`12` kandidat `GridSearchCV` per model aktif; `DummyClassifier` tanpa tuning). `outer-training` dipecah `80%` (`X_tune_tr`) untuk tuning dan `20%` (`X_thr_cal`) untuk memilih `t_k` pada `[0.00, 1.00]`. **Model yang identik (`fold_model` hasil fit `X_tune_tr`, tanpa refit pada `X_thr_cal`) digunakan untuk memilih `t_k` sekaligus mengevaluasi `X_outer_val`**, mencegah pergeseran distribusi skor akibat refit ulang.
- **Probabilitas Mentah:** Tidak memakai `CalibratedClassifierCV`; Brier, Log-Loss, dan ECE merefleksikan probabilitas mentah. Metrik PR dilaporkan secara akurat sebagai **Average Precision (AP)** (`average_precision_score`).

## E. Performa Model (Output Aktual v4 `outputs/tables/`)
1. **Nested CV (`X_dev`, `N = 5.634`, threshold dasar `t = 0,50`):**
   - `GradientBoostingClassifier`: `ROC-AUC = 0,8468 ± 0,0150`, `AP = 0,6637`, `F1 = 0,5643`, `Recall = 0,4809`, `Balanced Acc = 0,7002`, `Brier = 0,1351`, `ECE = 0,0337` (`Total Sel+Tr = 9,384 dtk/fold`, `Single Fit = 0,297 dtk/fold`).
   - `LogisticRegression`: `ROC-AUC = 0,8455 ± 0,0138`, `AP = 0,6607`, `F1 = 0,5989`, `Recall = 0,5512`, `Balanced Acc = 0,7235`, `Brier = 0,1353`, `ECE = 0,0312` (`Total Sel+Tr = 3,407 dtk/fold`, `Single Fit = 0,082 dtk/fold`).
   - `MLPClassifier (Early Stopping)`: `ROC-AUC = 0,8358 ± 0,0117`, `AP = 0,6452`, `F1 = 0,5864`, `Recall = 0,5391` (`0` *ConvergenceWarning*).
   - `DecisionTreeClassifier`: `ROC-AUC = 0,8220 ± 0,0162`, `AP = 0,6020`, `F1 = 0,5464`.
   - `DummyClassifier`: `ROC-AUC = 0,5000 ± 0,0000`, `AP = 0,2654`, `F1 = 0,0000`.
2. **Simulasi Kebijakan Threshold Per-Fold & Kepatuhan Batas 40% (`05b_threshold_operations_summary.csv`):**
   - `GradientBoostingClassifier` (rata-rata `t = 0,272`): biaya 5 fold turun dari `$99.780` menjadi `$58.340` (`Flag Rate mean = 40,17%`, rentang `38,01%–41,17%`, **`1/5` fold `<= 40%`**).
   - `LogisticRegression` (rata-rata `t = 0,278`): biaya 5 fold turun dari `$89.140` menjadi `$59.140` (`Flag Rate mean = 40,13%`, rentang `36,86%–42,86%`, **`2/5` fold `<= 40%`**).
   - Referensi historis `t = 0,30`: kedua model patuh **`5/5` fold `<= 40%`** (`GB 35,67%–38,42%`, `LogReg 36,86%–39,84%`). Rata-rata *flag rate* lintas fold bukan jaminan kepatuhan pada setiap fold/batch tunggal.
3. **Hasil Negatif (`04b_historical_holdout_bootstrap.csv`):**
   - Selisih `GradientBoosting - LogisticRegression` pada Nested CV `ROC-AUC` hanya `+0,0013`. Pada *paired bootstrap* `3.000` ulangan di holdout historis (`N=1.409`), selisih `ROC-AUC` (`+0,0057`, 95% CI `[-0,0013; 0,0128]`) dan biaya simulasi `t=0,30` (`-$900`, CI `[-$2.300; +$440,5]`) tidak signifikan 95%; hanya `AP` yang signifikan (`+0,0352`, CI `[0,0106; 0,0566]`).

## F. Risiko, Subgrup, dan Keadilan (`outputs/tables/06_subgroup_performance.csv`)
Pada prediksi OOF Nested CV `GradientBoostingClassifier` dengan kebijakan threshold per-fold:
- **Kontrak `Two year` (`n = 1.359`, `n_churn = 39`):** `Recall = 0,00%` (`95% CI [0,000; 0,090]`), sampel positif kecil (`<50`).
- **Kontrak `One year` (`n = 1.173`, `n_churn = 130`):** `Recall = 12,31%` (`95% CI [0,077; 0,191]`).
- **Tenure > 24 bulan (`n = 3.079`, `n_churn = 439`):** `Recall = 55,35%`, `Miss Rate = 44,65%` vs `tenure <= 24` (`Recall = 89,49%`).
- **SeniorCitizen = 1 (`n = 920`) vs `0` (`n = 4.714`):** `FPR = 44,83%` vs `23,13%` (disparitas statistik, bukan bukti kausal).

## G. Privasi dan Keamanan
- Tidak memuat PII; `customerID` dibuang; tidak ada kredensial/token; *absolute path* lokal disanitasi dari `outputs/logs/final_test_report.txt` dan diperiksa otomatis oleh `scripts/package_submission.py`.

## H. Batas Penggunaan dan Kondisi Larangan
- **DILARANG** digunakan untuk daftar kontak retensi prospektif, *win-back*, atau keputusan otomatis merugikan pelanggan.
- **TIDAK LAYAK** diterapkan lintas perusahaan/periode tanpa dataset ber-*timestamp* dan kalibrasi ulang lokal.

## I. Rencana Pemantauan (*Monitoring Plan* — Rancangan Akademik, Belum Berjalan)
> **Penegasan Status:** Rancangan tata kelola berikut bersifat konseptual dan belum berjalan pada sistem produksi.

1. **Data Drift & Concept Drift:** Pantau pergeseran fitur, prevalensi target, *Brier Score*, dan *ECE*.
2. **Audit Subgrup & Batas Batch:** Evaluasi `Recall` kontrak tahunan, `FPR` segmen senior, dan terapkan pembatasan *top-k* berbasis ranking bila kuota batch merupakan *hard cap*.
3. **Pemicu Evaluasi:** Tinjauan berkala dengan pemicu *retraining* bila `ROC-AUC` turun `> 0,03` atau skema paket berubah.
