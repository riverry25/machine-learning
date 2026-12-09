# Protokol Eksperimen dan Validasi

## 1. Perumusan Masalah
Masalah dirumuskan sebagai **Klasifikasi Status Churn Pelanggan Berdasarkan Karakteristik pada Dataset Snapshot**. Karena tidak ada tanggal observasi fitur maupun tanggal kejadian *churn*, model tidak diklaim melakukan prediksi prospektif masa depan.

## 2. Skema Pembagian Data
- **Outer Split (`80:20`, `SEED = 42`, Stratified):**
  - `X_dev` (`5.634` baris): digunakan untuk **Nested Cross-Validation** (`5` outer fold × `3` inner fold) sebagai evaluasi utama serta pelatihan model akhir yang dievaluasi pada holdout historis.
  - `X_test_final` (`1.409` baris): berstatus **Historical Holdout Evaluation (P11–P13)** karena telah pernah dilihat pada tugas sebelumnya. Tidak digunakan untuk pemilihan model maupun penyetelan hyperparameter.

## 3. Nested Cross-Validation & Keadilan Pencarian Hyperparameter
Setiap outer fold memisahkan `X_outer_train` dan `X_outer_val`:
- Seluruh preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) berada di dalam `Pipeline` sehingga dipelajari hanya dari data latih.
- **Anggaran Tuning Setara (`12` kandidat per model aktif lewat `GridSearchCV`, inner 3-fold Stratified, skor `roc_auc`):**
  - `DummyClassifier`: tanpa tuning (baseline naif).
  - `LogisticRegression`: `C` dalam 12 nilai (`0.005` hingga `50.0`), `max_iter=1000`.
  - `DecisionTreeClassifier`: 4 nilai `max_depth` (`3,4,5,6`) × 3 nilai `min_samples_leaf` (`10,20,40`) = `12` kandidat.
  - `MLPClassifier`: 3 `hidden_layer_sizes` (`(16,),(32,),(64,)`) × 2 `alpha` (`0.0005,0.005`) × 2 `learning_rate_init` (`0.001,0.003`) = `12` kandidat (`early_stopping=True`, `validation_fraction=0.15`, `max_iter=300`).
  - `GradientBoostingClassifier`: 3 `n_estimators` (`50,80,120`) × 2 `learning_rate` (`0.05,0.10`) × 2 `max_depth` (`2,3`) = `12` kandidat.

## 4. Seleksi Threshold Bebas Leakage & Asumsi Simulasi Biaya
- Pada setiap outer fold, prediksi inner-OOF di `X_outer_train` disapu pada grid threshold `0.10..0.80` (step `0.01`).
- Aturan utama memilih threshold dengan `Flag Rate <= 40%` (kapasitas CRM simulasi) yang meminimalkan **asumsi biaya simulasi** (`C_FP = $20`, `C_FN = $120`).
- Aturan *fallback* (bila tak ada threshold `<= 40%`): pilih threshold dengan `Flag Rate` terendah, lalu biaya simulasi terendah.
- Threshold terkunci kemudian dievaluasi pada `X_outer_val`. Nilai `t = 0.30` dari P11 hanya dipertahankan sebagai pembanding referensi historis.
