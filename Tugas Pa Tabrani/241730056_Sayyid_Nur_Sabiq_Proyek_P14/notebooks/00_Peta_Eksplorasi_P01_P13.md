# Peta Eksplorasi Proyek UAS (Pertemuan 01 – Pertemuan 13)

Folder ini mendokumentasikan kesinambungan artefak sebelum penyatuan *end-to-end* pada Pertemuan 14 (`241730056_Sayyid_Nur_Sabiq_Proyek_P14.ipynb` di direktori root proyek):

- **P01–P03 (Perumusan Masalah, Kamus Data, & Audit Pembersihan):** Mengidentifikasi `Telco-Customer-Churn.csv` (`7.043 x 21`), memisahkan `customerID`, dan menemukan `11` nilai spasi pada `TotalCharges` saat `tenure = 0`.
- **P04–P05 (Regresi & Estimasi Tagihan):** Eksperimen pendamping regresi pada `MonthlyCharges` (tidak digabung dengan klasifikasi `Churn` di P14).
- **P06–P09 (Klasifikasi Dasar, Klasterisasi K-Means, UTS, & PCA):** Menetapkan partisi `80/20` *stratified* (`SEED = 42`) dan membungkus seluruh transformasi di dalam `ColumnTransformer` + `Pipeline`.
- **P10 (Validasi Silang & Kurva Belajar):** Membekukan protokol `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` pada `X_dev` (`5.634` baris).
- **P11 (Evaluasi Probabilitas, Kalibrasi, & Threshold Berbasis Biaya):** Mengunci ambang operasional **`t = 0,30`** di bawah matriks biaya `C_FP = $20`, `C_FN = $120` dan kendala kapasitas CRM `<= 40%`, serta memilih target jurnal SINTA 4 (**Jurnal SNATI UII**).
- **P12 (*Hyperparameter Tuning* Terkendali):** Melakukan `GridSearchCV` 24 kandidat (`121` fit) pada `GradientBoostingClassifier` (`n_estimators=80, learning_rate=0.10, max_depth=2, subsample=1.0`), menghasilkan `CV ROC-AUC = 0,8495 ± 0,0132` (kenaikan `+0,0018` dibanding default, selisih holdout tidak signifikan pada CI *bootstrap* 95%).
- **P13 (MLP vs Baseline & Diagnosis Overfitting):** Menguji `MLPClassifier((32,), early_stopping=True)` lintas 5 *seed* (`CV ROC-AUC = 0,8431 ± 0,00204`), menunjukkan `MLP` lebih lambat, kurang stabil (`8,73%` akun berubah keputusan di `t = 0,30`), dan tidak mengungguli `LogisticRegression` maupun `GradientBoosting`.
- **P14 (Integrasi Proyek *End-to-End* yang Reproducible):** Menyatukan seluruh alur kode modular (`src/`), metadata (`data/processed/`), notebook final, tabel/grafik (`outputs/`), *Model Card*, dan draf artikel UAS (`article/`).


Catatan: seluruh angka P01–P13 di atas merupakan riwayat, bukan hasil P14 revisi. P14 memakai nested StratifiedGroupKFold, bukan StratifiedKFold P10; holdout P11–P13 tidak independen. Lihat `../outputs/tables/01_nested_cv.csv` untuk angka yang berlaku pada P14.

## Rekonsiliasi audit 17 Desember 2026
### Jawaban — kesinambungan P01–P13 (riwayat, bukan metrik P14)
| Pertemuan | Pelajaran yang digunakan dalam P14 |
|---|---|
| P01–P03 | Tujuan, baseline, audit missing, pemisahan target dan pipeline. |
| P04–P05 | Regresi tagihan dan diagnosis galat; target berbeda sehingga tidak digabung dengan klasifikasi. |
| P06–P08 | Decision Tree dan baseline dipertahankan; KNN/klasterisasi tidak diwajibkan untuk pertanyaan komparatif ini. |
| P09 | PCA diuji sebelumnya; fitur penuh dipakai untuk mempertahankan informasi dan interpretabilitas. |
| P10 | Validasi silang dan diagnosis generalisasi; ditingkatkan menjadi group-aware nested CV. |
| P11 | Biaya FP 20/FN 120 dan kapasitas 40% merupakan simulasi; threshold 0,30 sebagai pembanding. |
| P12 | Tuning Gradient Boosting; anggaran P14 disamakan menjadi 12 kandidat tiap model aktif. |
| P13 | MLP dan diagnosis overfitting, sensitivitas seed dan early stopping; dipertahankan sebagai pembanding. |

P13 menguji beberapa seed dan menunjukkan MLP tidak otomatis unggul. P14 memakai `early_stopping=False` dengan regularisasi dan batas iterasi tetap karena split internal early stopping tidak group-aware dan preprocessing telah dipelajari sebelum split internal. Ini bukan klaim bahwa early stopping selalu buruk. Warning konvergensi dicatat; diagnosis AUC/F1 P14 dihitung pada fold P14, bukan menyalin angka P13.

Penggunaan holdout pada P11–P13 terkonfirmasi. P02, P03, P06, P08, P09 dan P10 juga menggunakan split klasifikasi stratified 80/20 seed 42; kesamaan anggota partisi bergantung pada data dan urutan baris identik, belum diverifikasi per salinan. Lihat `notebooks/00_Peta_Eksplorasi_P01_P13.md`.

Audit kode notebook P01–P13, bukan pengulangan training atau verifikasi setiap salinan CSV. P04–P05 menggunakan target regresi dan bukan bukti holdout klasifikasi yang sama. P14 mempertahankan protokol yang sudah diverifikasi; hanya dokumentasi diperluas.

### Bukti P13 yang diverifikasi dari output notebook
Tabel 2B (X_dev, seed 42): gap AUC train–validation 0,0119 dengan early stopping, 0,0848 tanpa early stopping (max_iter 300), 0,2169 combined stress test. Konfigurasi stress mengubah kapasitas, regularisasi dan iterasi; bukan bukti kausal satu faktor. P14 tidak menyalin hasil itu: max_iter 120, ruang pencarian baru yang setara, split grup, dan gap AUC/F1 langsung pada outer fold. Tabel 6 P13 juga mencatat 13 baris holdout dengan profil identik di development; P14 mengeluarkan 14 baris development terkait agar holdout tetap historis dan tidak ada overlap exact-profile.
