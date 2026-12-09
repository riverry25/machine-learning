# Protokol Eksperimen dan Validasi

## 1. Perumusan Masalah & Konteks Penggunaan
Masalah dirumuskan sebagai **Klasifikasi Status Historis *Churn* Pelanggan Berdasarkan Karakteristik pada Dataset *Snapshot***. Sesuai dokumentasi resmi IBM *Telco Customer Churn*, kolom `Churn` menandai apakah pelanggan telah meninggalkan layanan dalam bulan terakhir tanpa *timestamp* pencatatan fitur versus kejadian *churn*. Ruang lingkup studi dibatasi pada **analisis klasifikasi status historis dan eksperimen akademik metodologi pembelajaran mesin** (bukan alat retensi prospektif atau daftar kontak *win-back*).

## 2. Skema Pembagian Data & Validasi Target
- `load_raw_dataset()` melakukan unduhan atomik (`.part` → validasi checksum `SHA-256` kanonis LF → *atomic replace*).
- `split_dataset()` menolak secara eksplisit apabila kolom target `Churn` mengandung `NaN` atau label di luar `{'Yes', 'No'}`.
- **Outer Split (`80:20`, `SEED = 42`, Stratified):** `X_dev` (`5.634` baris) untuk **Nested Cross-Validation**, dan `X_test_final` (`1.409` baris) berstatus **Historical Holdout Evaluation (P11–P13)**.

## 3. Nested Cross-Validation & Konsistensi Model Threshold
Pada setiap *outer fold* (`k = 1..5`):
1. `X_outer_train` dipisahkan secara berstrata menjadi dua himpunan saling lepas (*disjoint*):
   - **`X_tune_tr` (`80%` dari `X_outer_train`):** dipakai untuk `GridSearchCV` (`3-fold StratifiedKFold`, `12` kandidat per model aktif, skor `roc_auc`, `refit=True`).
   - **`X_thr_cal` (`20%` dari `X_outer_train`):** tidak disentuh oleh `GridSearchCV` maupun *outer-validation*, dipakai mengunci *threshold* simulasi `t_k`.
2. **Konsistensi Model (Tanpa Refit Shift):** Model terbaik hasil `GridSearchCV` pada `X_tune_tr` (`fold_model`) dipertahankan **tanpa refit ulang pada `X_thr_cal`** sehingga distribusi probabilitas saat memilih `t_k` identik dengan distribusi saat mengevaluasi `X_outer_val`. (Konsekuensinya: `80%` dari `outer-train` dipakai untuk melatih model agar `20%` murni didedikasikan bagi kalibrasi *threshold*.)
3. Durasi dicatat terpisah menjadi **Total Selection/Training Time (s/fold)** dan **Single Best Fit Time (s/fold)** (`search.refit_time_`), keduanya merupakan benchmark yang bergantung lingkungan/run.

## 4. Simulasi Kebijakan Threshold & Metrik Average Precision
- Metrik PR dihitung melalui `sklearn.metrics.average_precision_score` dan dilabeli secara akurat sebagai **Average Precision (AP)** (bukan integrasi trapesium kurva PR).
- Kandidat *threshold* disapu pada **rentang penuh `[0.00, 1.00]`** (langkah `0.01`) dengan asumsi simulasi `C_FP = $20`, `C_FN = $120`, dan batas simulasi proporsi *flag* `<= 40%` (dengan *fallback* ke *flag rate* minimum yang dapat dicapai).
- Kepatuhan batas `<= 40%` dilaporkan hingga rentang `min–max` antar-fold dan jumlah fold yang patuh (`Folds_Within_40Pct`). Apabila `40%` merupakan *hard cap* pada setiap batch operasional, diperlukan pembatasan *top-k* berbasis peringkat beserta aturan *tie handling*.
