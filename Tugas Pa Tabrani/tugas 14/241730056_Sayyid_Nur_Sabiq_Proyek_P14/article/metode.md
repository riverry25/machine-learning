# Draf Bagian Metode Artikel UAS

**Rancangan Target Publikasi (SINTA 4):** *Jurnal SNATI UII* (`E-ISSN 2807-5935`)  
**Penulis:** Sayyid Nur Sabiq (`NIM: 241730056`, Program Studi Informatika, Kelas `5 INF B`)  
**Rancangan Judul:** *Klasifikasi Status Telco Customer Churn pada Dataset Snapshot dengan Nested Cross-Validation, Seleksi Threshold Berbasis Simulasi Biaya, dan Audit Kesalahan Subgrup*

---

## 1. Jenis Penelitian dan Perumusan Masalah
Penelitian ini merupakan eksperimen komparatif kuantitatif pada data tabular terstruktur dengan perumusan masalah **klasifikasi biner status *churn* pelanggan berdasarkan karakteristik pada dataset *snapshot***. Karena dataset sumber tidak menyediakan tanggal pengamatan setiap fitur maupun tanggal kejadian *churn*, penelitian ini membatasi interpretasi pada pengenalan pola status *churn* di dalam *snapshot* dan secara tegas tidak mengklaim kemampuan prediksi prospektif masa depan.

## 2. Dataset dan Unit Analisis
Data berasal dari berkas publik *Telco Customer Churn* (`Telco-Customer-Churn.csv`, IBM Cognos Analytics / repositori GitHub `IBM/telco-customer-churn-on-icp4d`, checksum SHA-256 `88BE4B93FBE0CC83421AF1C503794C97C342ECA914C1576DB7C276E61D61358A`) yang terdiri atas `7.043` baris dan `21` kolom. Repositori kode asal mencantumkan Apache License 2.0, namun izin redistribusi dataset tersendiri belum dapat diverifikasi secara independen. Unit analisis adalah **satu akun pelanggan**. Target biner `Churn` berdistribusi tidak seimbang dengan `1.869` akun berstatus `Yes` (`26,54%`) dan `5.174` akun berstatus `No` (`73,46%`).

## 3. Fitur, Audit Kualitas, dan Pembersihan Awal
Kolom pengenal `customerID` dibuang sebelum pemodelan, menyisakan `19` fitur masukan: `4` fitur numerik (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`) dan `15` fitur kategorikal profil layanan serta demografis. Sebanyak `11` entri spasi pada `TotalCharges` (seluruhnya pada `tenure = 0`) dikonversi secara deterministik menjadi `NaN` agar dapat ditangani di dalam alur validasi silang tanpa kebocoran data. Audit kualitas juga mendata `0` duplikasi penuh, `22` duplikasi fitur+label, serta `40` duplikasi profil fitur (mengabaikan label) yang mencakup `18` profil berlabel konflik (`42` baris).

## 4. Pembagian Data dan Pipeline Preprocessing Anti-Leakage
Partisi awal dilakukan menggunakan `train_test_split` rasio `80:20` berstrata (`SEED = 42`) menjadi himpunan pengembangan `X_dev` (`5.634` baris) dan partisi uji historis `X_test_final` (`1.409` baris). Seluruh transformasi fitur dienkapsulasi di dalam `ColumnTransformer` dan `Pipeline`: fitur numerik melewati `SimpleImputer(strategy="median")` dan `StandardScaler()`, sementara fitur kategorikal melewati `SimpleImputer(strategy="most_frequent")` dan `OneHotEncoder(drop="first", handle_unknown="ignore")`. Untuk memeriksa dampak strategi imputasi terhadap `11` baris `TotalCharges` yang hilang, dijalankan pula uji sensitivitas membandingkan imputasi `median` vs konstanta `0.0` pada lipatan CV yang sama di dalam `Pipeline`.

## 5. Algoritma, Baseline, dan Keadilan Anggaran Hyperparameter
Lima model dievaluasi pada `Pipeline` dan skema lipatan identik:
1. `DummyClassifier(strategy="most_frequent")` sebagai **baseline naif** (tanpa *tuning*).
2. `LogisticRegression(max_iter=1000)` dengan penyetelan `C` pada `12` nilai kandidat (`0.005` s.d. `50.0`).
3. `DecisionTreeClassifier` dengan `12` kandidat (`max_depth` `{3,4,5,6}` × `min_samples_leaf` `{10,20,40}`).
4. `MLPClassifier` (`activation="relu"`, `solver="adam"`, `batch_size=64`, `max_iter=300`, `early_stopping=True`, `validation_fraction=0.15`, `n_iter_no_change=15`) dengan `12` kandidat (`hidden_layer_sizes` `{(16,),(32,),(64,)}` × `alpha` `{0.0005,0.005}` × `learning_rate_init` `{0.001,0.003}`).
5. `GradientBoostingClassifier(subsample=1.0)` dengan `12` kandidat (`n_estimators` `{50,80,120}` × `learning_rate` `{0.05,0.10}` × `max_depth` `{2,3}`).

Seluruh algoritma aktif memperoleh anggaran pencarian yang sama persis (`12` kandidat per model aktif), menjaga kesetaraan eksperimen dan mencatat peringatan konvergensi secara eksplisit tanpa penekanan diam-diam.

## 6. Nested Cross-Validation dan Status Holdout Historis
Evaluasi utama memakai **Nested Cross-Validation** pada `X_dev`: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` sebagai *outer loop* dan `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` sebagai *inner loop* (`GridSearchCV`, skor `roc_auc`, `refit=True`). Seluruh statistik *preprocessing*, pemilihan *hyperparameter*, serta pemilihan *threshold* dikerjakan hanya di data *outer-training* tanpa mengakses *outer-validation*. Partisi `X_test_final` (`1.409` baris) sudah pernah diperiksa pada Pertemuan 11–13 sehingga dilaporkan terpisah sebagai **Historical Holdout Evaluation**, lengkap dengan *paired bootstrap* `3.000` ulangan (`SEED = 42`), dan tidak diperlakukan sebagai uji independen baru.

## 7. Metrik Evaluasi, Seleksi Threshold, dan Asumsi Biaya
Metrik utama meliputi `ROC-AUC`, `PR-AUC`, `Precision`, `Recall`, `F1-Score`, `Balanced Accuracy`, serta metrik probabilitas mentah (`Brier Score`, `Log-Loss`, dan `ECE 10-bin` tanpa klaim model terkalibrasi) beserta waktu komputasi tiap fold. Untuk analisis operasional, diterapkan **asumsi simulasi** biaya `C_FP = $20`, `C_FN = $120`, dan batas kapasitas CRM `<= 40%`. Pada setiap *outer fold*, prediksi *inner out-of-fold* pada *outer-training* disapu pada rentang threshold `0.10–0.80` (langkah `0.01`) guna mengunci threshold dengan biaya simulasi terendah yang masih memenuhi `Flag Rate <= 40%` (dengan aturan *fallback* ke *flag rate* minimum bila tidak ada yang memenuhi), lalu diterapkan ke *outer-validation*. Nilai `t = 0,30` dari P11 turut disajikan sebagai pembanding referensi historis.

## 8. Analisis Kesalahan dan Reproduksi
Analisis kesalahan menggunakan prediksi *out-of-fold* Nested CV (`N = 5.634`) untuk mengevaluasi 8 subgrup pelanggan (`Contract`, `tenure`, `SeniorCitizen`, `InternetService`) lengkap dengan 95% Wilson score interval untuk segmen berjumlah positif kecil, serta memeriksa tiga contoh kasus anonim konkret (*False Positive*, *False Negative*, dan *borderline*). Seluruh alur dikemas dalam modul terpisah (`src/`), dikunci dengan `SEED = 42`, diverifikasi lewat `pytest`, dan dapat dijalankan ulang melalui satu perintah `python src/run_end_to_end.py`.
