# Changelog — Proyek UAS Pertemuan 14

## v3.0.0 — 2026-12-09 (Penyelesaian 13 Temuan Audit Eksternal Siklus 2)
- **A01 (Distribusi Dataset):** Memastikan `data/raw/Telco-Customer-Churn.csv` mutlak dikecualikan dari `dist/241730056_Sayyid_Nur_Sabiq_Proyek_P14.zip` dengan verifikasi programatik `assert` dan `ZipFile.testzip()`.
- **A02 (Konteks Penggunaan):** Mengubah ruang lingkup di seluruh dokumentasi (`README.md`, `MODEL_CARD.md`, `article/`, `docs/`, notebook) dari penyusunan daftar retensi CRM menjadi **analisis klasifikasi status *churn* historis dan eksperimen akademik simulasi *threshold* biaya asimetris** (merujuk dokumentasi resmi IBM).
- **A03 (Validasi Checksum):** Menambahkan validasi aktif *checksum* `SHA-256` kanonis (normalisasi CRLF→LF) di `src/data_loader.py` terhadap `16320C9C...`, melempar `ValueError` bila berkas termodifikasi, serta mencatat *raw hash* dan *canonical hash* secara terpisah.
- **A04 (Seleksi Threshold Bebas Tuning):** Mengganti `cross_val_predict` pasca-`GridSearchCV` dengan **internal stratified calibration split (`20%` dari `outer-training`)** yang benar-benar terpisah dari `GridSearchCV` (`80%`) maupun `outer-validation`.
- **A05 (Klaim Kepatuhan C04):** Memperbarui `evidence_chain.csv` dan naskah hasil secara programatik agar melaporkan realisasi *Flag Rate* *outer-validation* secara jujur (`GradientBoosting = 40,17%` sedikit melampaui `40%`, `LogisticRegression = 39,88% <= 40%` dan biaya simulasi lebih rendah `$58.020` vs `$58.480`).
- **A06 (Rentang Threshold & Fallback):** Memperluas `THRESHOLD_GRID` ke rentang penuh **`[0.00, 1.00]`** (langkah `0.01`) dan menambahkan uji unit bahwa *fallback* benar-benar memilih *flag rate* minimum yang dapat dicapai.
- **A07 (Penamaan Waktu Komputasi):** Memisahkan kolom waktu menjadi **`Total Selection/Training Time (s/fold)`** dan **`Final Refit Time (s/fold)`**.
- **A08 (Minimum Python):** Memperbaiki minimum Python menjadi **`>= 3.11`** (mengikuti syarat `numpy 2.4.4`, `pandas 3.0.6`, `scikit-learn 1.9.1`) dengan lingkungan uji terpin `Python 3.14.5`.
- **A09 (Sanitasi Path Test Report):** Menyaring seluruh *absolute path* komputer lokal dari `outputs/logs/final_test_report.txt`.
- **A10 (Ekspansi Unit Test):** Menambah 3 unit test baru (`13` total) yang langsung menguji `run_nested_cross_validation()` pada subset mini berstrata, verifikasi *disjointness* split, penolakan *checksum* rusak, dan normalisasi CRLF/LF.
- **A11 (Kasus Error):** Mengubah kolom `Kemungkinan_Penyebab` menjadi `Profil_Teramati_dan_Hipotesis_Kualitatif` dengan penegasan bukan hasil SHAP/koefisien.
- **A12 (Visual Threshold):** Memisahkan garis *sweep* global *pooled OOF* dengan penanda bintang **Realisasi Kebijakan Per-Fold Aktual** pada `08_threshold_cost_analysis.png` serta melabeli *median threshold* sekadar ringkasan visual.
- **A13 (Audit Report):** Menambahkan bagian resolusi pasca-revisi lengkap (`A01`–`A22` dan `R01`–`R13`) di `AUDIT_REPORT.md`.

## v2.0.0 — 2026-12-09 (Audit Awal & Refactoring Nested CV)
- Mengubah prediksi prospektif ke klasifikasi *snapshot*, menerapkan Nested CV `5 × 3` dengan 12 kandidat per model aktif, menghapus label palsu `"LogisticRegression Terkalibrasi"`, memodularisasi `src/`, menambahkan 10 gambar dan 10 unit test awal.

## v1.0.0 — Pra-Audit (Cadangan `_backup_p14_pre_master_audit`)
- Penyatuan awal P01–P13 dengan simple 5-fold CV, parameter ter-tuning P12, dan threshold `t=0,30` P11.
