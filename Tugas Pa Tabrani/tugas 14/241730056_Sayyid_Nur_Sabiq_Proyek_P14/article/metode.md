# Draf Bagian Metode Artikel UAS

**Rancangan Target Publikasi (SINTA 4):** *Jurnal SNATI UII* (`E-ISSN 2807-5935`)  
**Penulis:** Sayyid Nur Sabiq (`NIM: 241730056`, Program Studi Informatika, Kelas `5 INF B`)  
**Rancangan Judul:** *Evaluasi Reproducible Klasifikasi Status Historis Telco Customer Churn pada Dataset Snapshot dengan Nested Cross-Validation dan Simulasi Kebijakan Threshold Biaya Asimetris*

---

## 1. Jenis Penelitian dan Perumusan Masalah
Penelitian ini adalah studi eksperimental kuantitatif pada data tabular terstruktur dengan perumusan masalah **klasifikasi biner status *churn* historis berdasarkan karakteristik pada dataset *snapshot***. Merujuk dokumentasi resmi IBM *Telco Customer Churn*, kolom target `Churn` menunjukkan apakah pelanggan telah meninggalkan perusahaan dalam bulan terakhir, tanpa informasi tanggal pencatatan setiap fitur maupun tanggal kejadian *churn*. Karena tidak terdapat bukti urutan temporal antara fitur dan kejadian, ruang lingkup studi ini dibatasi secara tegas pada **analisis klasifikasi status historis untuk tujuan akademik**—bukan perancangan daftar kontak retensi prospektif maupun kampanye *win-back*.

## 2. Dataset, Provenance, dan Validasi Checksum
Data berasal dari berkas *Telco Customer Churn* (`Telco-Customer-Churn.csv`, IBM Cognos Analytics / repositori GitHub `IBM/telco-customer-churn-on-icp4d`) berukuran `7.043` baris × `21` kolom. Repositori kode asal berlisensi Apache License 2.0, namun **lisensi atau izin redistribusi berkas dataset tersendiri belum dapat diverifikasi secara independen**, sehingga berkas CSV mentah tidak disertakan dalam arsip distribusi proyek dan diperoleh langsung dari sumber resmi. Modul `src/data_loader.py` menjalankan **validasi aktif *checksum* `SHA-256` kanonis (normalisasi akhir baris LF)** terhadap nilai `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91` dan menolak berkas yang berubah atau rusak. Unit analisis adalah satu akun pelanggan dengan distribusi target tidak seimbang (`1.869` `Yes` / `26,54%` dan `5.174` `No` / `73,46%`).

## 3. Fitur, Audit Kualitas, dan Pembersihan Awal
Pengenal `customerID` dibuang sebelum pemodelan sehingga tersisa `19` fitur masukan (`4` numerik: `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`; `15` kategorikal). Sebanyak `11` entri spasi pada `TotalCharges` (seluruhnya `tenure = 0`) dikonversi menjadi `NaN` untuk ditangani di dalam `Pipeline`. Audit kualitas mendata `0` duplikasi `customerID`, `22` duplikasi fitur+label, `40` duplikasi fitur tanpa label termasuk `18` profil berlabel konflik (`42` baris), serta `0` *outlier* `1.5x IQR`.

## 4. Pembagian Data dan Pipeline Preprocessing Anti-Leakage
Partisi awal memakai `train_test_split` rasio `80:20` berstrata (`SEED = 42`) menghasilkan himpunan pengembangan `X_dev` (`5.634` baris) dan partisi uji historis `X_test_final` (`1.409` baris). Seluruh transformasi berada di dalam `ColumnTransformer` dan `Pipeline`: `SimpleImputer(strategy="median")` + `StandardScaler()` untuk numerik, dan `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(drop="first", handle_unknown="ignore")` untuk kategorikal. Uji sensitivitas strategi imputasi (`median` vs konstanta `0.0`) pada `TotalCharges` juga dilakukan pada lipatan CV yang sama di dalam `Pipeline`.

## 5. Algoritma, Baseline, dan Kesetaraan Anggaran Tuning
Lima konfigurasi dibandingkan pada `Pipeline` dan *outer fold* identik:
1. `DummyClassifier(strategy="most_frequent")` sebagai baseline naif tanpa *tuning*.
2. `LogisticRegression(max_iter=1000)` dengan `12` kandidat nilai `C` (`0.005` s.d. `50.0`).
3. `DecisionTreeClassifier` dengan `12` kandidat (`max_depth` `{3,4,5,6}` × `min_samples_leaf` `{10,20,40}`).
4. `MLPClassifier` (`relu`, `adam`, `batch_size=64`, `max_iter=300`, `early_stopping=True`, `validation_fraction=0.15`, `n_iter_no_change=15`) dengan `12` kandidat (`hidden_layer_sizes` `{(16,),(32,),(64,)}` × `alpha` `{0.0005,0.005}` × `learning_rate_init` `{0.001,0.003}`).
5. `GradientBoostingClassifier(subsample=1.0)` dengan `12` kandidat (`n_estimators` `{50,80,120}` × `learning_rate` `{0.05,0.10}` × `max_depth` `{2,3}`).

## 6. Nested Cross-Validation dan Seleksi Threshold Terpisah
Evaluasi utama memakai **Nested Cross-Validation (`5` outer fold × `3` inner fold, `StratifiedKFold`, `SEED = 42`)** pada `X_dev`. Pada setiap *outer fold*, data *outer-training* dipisahkan secara berstrata menjadi dua himpunan saling lepas: **`80%` (`X_tune_tr`)** untuk `GridSearchCV` (`3-fold inner CV`, skor `roc_auc`) dan **`20%` (`X_thr_cal`)** yang sama sekali tidak disentuh `GridSearchCV` maupun *outer-validation*, khusus untuk mengunci *threshold* simulasi `t_k`. Setelah `best_params_` dan `t_k` terpilih, `clone(best_estimator)` di-*refit* pada penuh *outer-training* dan diuji pada *outer-validation*. Durasi dicatat terpisah sebagai **Total Selection/Training Time per Outer Fold** dan **Final Refit Time per Outer Fold**. Partisi `X_test_final` (`1.409` baris) sudah pernah dilihat pada P11–P13 sehingga dilaporkan terpisah sebagai **Historical Holdout Evaluation** bersama *paired bootstrap* `3.000` ulangan.

## 7. Metrik Evaluasi dan Simulasi Kebijakan Threshold
Metrik meliputi `ROC-AUC`, `PR-AUC`, `Precision`, `Recall`, `F1-Score`, `Balanced Accuracy`, serta metrik probabilitas mentah (`Brier Score`, `Log-Loss`, `ECE 10-bin`; tanpa prosedur kalibrasi `CalibratedClassifierCV`). Untuk mengeksplorasi sensitivitas ambang keputusan secara akademik, diterapkan **asumsi simulasi** biaya `C_FP = $20`, `C_FN = $120`, dan batas proporsi *flag* `<= 40%` pada rentang penuh **`[0.00, 1.00]`** (langkah `0.01`), dengan aturan *fallback* ke *flag rate* minimum yang dapat dicapai bila tidak ada kandidat yang memenuhi batas. Nilai `t = 0,30` dari P11 turut disajikan sebagai referensi historis.

## 8. Analisis Kesalahan dan Reproduksi
Analisis subgrup menghitung metrik 8 segmen lengkap dengan 95% Wilson score interval pada prediksi OOF Nested CV (`N = 5.634`), dilengkapi 3 contoh kasus anonim (*False Positive*, *False Negative*, dan *borderline*) yang dideskripsikan sebagai profil teramati beserta **hipotesis kualitatif** (bukan atribusi SHAP). Seluruh alur teruji oleh `13` unit test `pytest` pada Python `>= 3.11` (lingkungan uji Python `3.14.5`) melalui satu perintah `python src/run_end_to_end.py`.
