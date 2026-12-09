# Protokol Eksperimen dan Validasi

## 1. Perumusan Masalah & Konteks Penggunaan
Masalah dirumuskan sebagai **Klasifikasi Status Historis *Churn* Pelanggan Berdasarkan Karakteristik pada Dataset *Snapshot***. Sesuai dokumentasi resmi IBM *Telco Customer Churn*, kolom `Churn` menandai apakah pelanggan telah meninggalkan layanan dalam bulan terakhir, tanpa *timestamp* pencatatan fitur maupun tanggal kejadian *churn*. Karena itu, ruang lingkup proyek dibatasi pada **analisis klasifikasi status historis dan eksperimen akademik metodologi pembelajaran mesin** (bukan alat operasional penyusunan daftar kontak retensi prospektif atau *win-back*).

## 2. Skema Pembagian Data
- **Outer Split (`80:20`, `SEED = 42`, Stratified):**
  - `X_dev` (`5.634` baris): digunakan untuk **Nested Cross-Validation** (`5` outer fold × `3` inner fold) sebagai evaluasi utama.
  - `X_test_final` (`1.409` baris): berstatus **Historical Holdout Evaluation (P11–P13)** karena telah pernah diperiksa pada pertemuan sebelumnya; tidak digunakan untuk pemilihan model maupun penyetelan *hyperparameter*.

## 3. Nested Cross-Validation & Keadilan Pencarian Hyperparameter
Pada setiap *outer fold* (`k = 1..5`):
1. `X_outer_train` dipisahkan secara berstrata menjadi dua bagian saling lepas (*disjoint*):
   - **`X_tune_tr` (`80%` dari `X_outer_train`):** dipakai untuk `GridSearchCV` (`3-fold StratifiedKFold`, skor `roc_auc`, `refit=True`).
   - **`X_thr_cal` (`20%` dari `X_outer_train`):** sama sekali tidak disentuh oleh `GridSearchCV` maupun *outer-validation*, khusus dipakai untuk mengunci *threshold* simulasi `t_k`.
2. Seluruh *preprocessing* (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) berada di dalam `Pipeline`.
3. Setelah `best_params_` dan `t_k` terkunci, `clone(best_estimator)` di-*refit* pada penuh `X_outer_train` lalu dievaluasi pada `X_outer_val`.
4. Durasi dicatat terpisah menjadi **Total Selection/Training Time per Outer Fold** (tuning + seleksi threshold + refit) dan **Final Refit Time per Outer Fold** (waktu *fit* satu model akhir).

**Anggaran Tuning Setara (`12` kandidat per model aktif):**
- `DummyClassifier`: tanpa tuning (baseline naif).
- `LogisticRegression`: `C` pada 12 nilai (`0.005` s.d. `50.0`), `max_iter=1000`.
- `DecisionTreeClassifier`: `max_depth` `{3,4,5,6}` × `min_samples_leaf` `{10,20,40}` = `12` kandidat.
- `MLPClassifier`: `hidden_layer_sizes` `{(16,),(32,),(64,)}` × `alpha` `{0.0005,0.005}` × `learning_rate_init` `{0.001,0.003}` = `12` kandidat (`early_stopping=True`, `validation_fraction=0.15`, `max_iter=300`).
- `GradientBoostingClassifier`: `n_estimators` `{50,80,120}` × `learning_rate` `{0.05,0.10}` × `max_depth` `{2,3}` = `12` kandidat.

## 4. Simulasi Kebijakan Threshold Biaya Asimetris
- Pada `X_thr_cal`, kandidat *threshold* disapu pada **rentang penuh `[0.00, 1.00]`** (langkah `0.01`).
- Aturan utama memilih *threshold* dengan `Flag Rate <= 40%` yang meminimalkan **asumsi biaya simulasi** (`C_FP = $20`, `C_FN = $120`).
- Aturan *fallback* (bila tidak ada *threshold* pada `[0.00, 1.00]` yang mencapai `<= 40%`): memilih *threshold* dengan *Flag Rate* minimum yang dapat dicapai, lalu biaya terendah.
- Realisasi *Flag Rate* pada *outer-validation* dapat sedikit menyimpang dari `40%` karena variansi sampel antar-fold; angka aktual dilaporkan apa adanya tanpa klaim kepatuhan mutlak.
