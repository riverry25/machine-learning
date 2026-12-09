# Changelog — Proyek UAS Pertemuan 14

## v2.0.0 — 2026-12-09 (Audit Menyeluruh & Refactoring Metodologi)
### Perbaikan Kritis Metodologi
- Mengubah perumusan masalah dari prediksi prospektif masa depan menjadi **Klasifikasi Status Churn Pelanggan Berdasarkan Karakteristik pada Dataset Snapshot** karena tidak ada metadata tanggal observasi/kejadian.
- Mengganti evaluasi simple CV dengan **Nested Cross-Validation (`5` outer × `3` inner StratifiedKFold)** serta menyetarakan anggaran *tuning* (`12` kandidat `GridSearchCV` per model aktif; `DummyClassifier` tetap tanpa tuning).
- Menghapus klaim keliru *"LogisticRegression Terkalibrasi"* (karena tidak ada kalibrasi eksplisit) dan melaporkan metrik probabilitas mentah secara jujur.
- Mengganti *threshold* hardcoded `t = 0,30` dengan seleksi threshold berbasis prediksi **inner-OOF outer-training** (kendala simulasi CRM `<= 40%`) serta menegaskan biaya `FP=$20, FN=$120` sebagai asumsi simulasi.
- Memisahkan evaluasi utama Nested CV (`X_dev`) dari **Historical Holdout Evaluation** (`X_test_final`, P11–P13).
- Menambahkan audit konflik label (`18` profil identik berlabel berbeda), audit outlier IQR (`0`), serta uji sensitivitas imputasi `TotalCharges` (`median` vs `0.0`).

### Perbaikan Struktur, Reproducibility, & Testing
- Memecah kode menjadi modul terstruktur di `src/` (`config.py`, `data_loader.py`, `preprocessing.py`, `churn_pipeline.py`, `nested_cv.py`, `threshold_analysis.py`, `error_analysis.py`, `evaluation.py`, `visualization.py`, `run_end_to_end.py`).
- Menjadikan `python src/run_end_to_end.py` sebagai *single entry point* penghasil seluruh tabel (termasuk `evidence_chain.csv`), 10 grafik PNG, model tersimpan, prediksi OOF/holdout, serta log konvergensi (`0` warning).
- Menambahkan 5 berkas uji `pytest` di `tests/` (`10` kasus uji lolos) beserta `outputs/logs/final_test_report.txt`.
- Memisahkan lisensi kode repo Apache 2.0 vs izin redistribusi dataset yang belum terverifikasi di `DATA_PROVENANCE_DAN_LISENSI.md` dengan *checksum* `SHA-256`.
- Menyusun notebook EDA (`notebooks/01_exploratory_data_analysis.ipynb`), notebook eksperimen akhir 22 bagian (`notebooks/02_final_end_to_end.ipynb` & salinan terpadu `241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb`), `MODEL_CARD.md`, `article/`, serta `docs/`.

## v1.0.0 — Pra-Audit (Tersimpan di Cadangan `_backup_p14_pre_master_audit`)
- Penyatuan awal kode P01–P13 dengan simple 5-fold CV, parameter ter-tuning P12 pada Gradient Boosting, threshold `t=0,30` P11, 3 grafik gabungan, dan dokumentasi awal.
