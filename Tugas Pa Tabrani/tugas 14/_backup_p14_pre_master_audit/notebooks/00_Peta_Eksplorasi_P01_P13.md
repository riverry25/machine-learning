# Peta Eksplorasi Proyek UAS (Pertemuan 01 – Pertemuan 13)

Folder ini mendokumentasikan kesinambungan artefak sebelum penyatuan *end-to-end* pada Pertemuan 14 (`241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb` di direktori root proyek):

- **P01–P03 (Perumusan Masalah, Kamus Data, & Audit Pembersihan):** Mengidentifikasi `Telco-Customer-Churn.csv` (`7.043 x 21`), memisahkan `customerID`, dan menemukan `11` nilai spasi pada `TotalCharges` saat `tenure = 0`.
- **P04–P05 (Regresi & Estimasi Tagihan):** Eksperimen pendamping regresi pada `MonthlyCharges` (tidak digabung dengan klasifikasi `Churn` di P14).
- **P06–P09 (Klasifikasi Dasar, Klasterisasi K-Means, UTS, & PCA):** Menetapkan partisi `80/20` *stratified* (`SEED = 42`) dan membungkus seluruh transformasi di dalam `ColumnTransformer` + `Pipeline`.
- **P10 (Validasi Silang & Kurva Belajar):** Membekukan protokol `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` pada `X_dev` (`5.634` baris).
- **P11 (Evaluasi Probabilitas, Kalibrasi, & Threshold Berbasis Biaya):** Mengunci ambang operasional **`t = 0,30`** di bawah matriks biaya `C_FP = $20`, `C_FN = $120` dan kendala kapasitas CRM `<= 40%`, serta memilih target jurnal SINTA 4 (**Jurnal SNATI UII**).
- **P12 (*Hyperparameter Tuning* Terkendali):** Melakukan `GridSearchCV` 24 kandidat (`121` fit) pada `GradientBoostingClassifier` (`n_estimators=80, learning_rate=0.10, max_depth=2, subsample=1.0`), menghasilkan `CV ROC-AUC = 0,8495 ± 0,0132` (kenaikan `+0,0018` dibanding default, selisih holdout tidak signifikan pada CI *bootstrap* 95%).
- **P13 (MLP vs Baseline & Diagnosis Overfitting):** Menguji `MLPClassifier((32,), early_stopping=True)` lintas 5 *seed* (`CV ROC-AUC = 0,8431 ± 0,00204`), menunjukkan `MLP` lebih lambat, kurang stabil (`8,73%` akun berubah keputusan di `t = 0,30`), dan tidak mengungguli `LogisticRegression` maupun `GradientBoosting`.
- **P14 (Integrasi Proyek *End-to-End* yang Reproducible):** Menyatukan seluruh alur kode modular (`src/`), metadata (`data/processed/`), notebook final, tabel/grafik (`outputs/`), *Model Card*, dan draf artikel UAS (`reports/`).
