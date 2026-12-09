# AUDIT REPORT — Proyek UAS Pembelajaran Mesin Pertemuan 14

**Tanggal Audit Awal (v1 → v2):** 2026-12-09  
**Tanggal Audit Eksternal Siklus 2 (v2 → v3) & Siklus 3 (v3 → v4):** 2026-12-09  
**Proyek:** `241730056_Sayyid_Nur_Sabiq_Proyek_P14` (Telco Customer Churn — Sayyid Nur Sabiq, NIM `241730056`, `5 INF B`)  
**Salinan Cadangan Pra-Audit:** `../_backup_p14_pre_master_audit`  

---

## 1. Ringkasan Status Terkini (v4.0.0)

| Siklus Audit | Total Temuan | PASS (Terverifikasi) | NOT VERIFIED (Batas Eksternal) | FAIL Tersisa |
|---|---:|---:|---:|---:|
| **Siklus 1 — Audit Internal (`A01`–`A22`)** | 22 | 20 | 2 (`A21`, `A22`) | **0** |
| **Siklus 2 — Audit Eksternal (`R01`–`R13`)** | 13 | 13 | 0 | **0** |
| **Siklus 3 — Audit Eksternal (`S01`–`S09`)** | 9 | 9 | 0 | **0** |

> **Catatan Penting Status PASS Arsip ZIP (`S01`):** Status **PASS** hanya berlaku untuk berkas arsip hasil skrip resmi **`python scripts/package_submission.py`** (`dist/241730056_Sayyid_Nur_Sabiq_Proyek_P14.zip`), bukan arsip manual dari folder kerja yang masih menyimpan `data/raw/Telco-Customer-Churn.csv`.

---

## 2. Resolusi Temuan Audit Eksternal Siklus 3 (`S01`–`S09`, v3 → v4.0.0)

| ID | Prioritas | Temuan Audit Siklus 3 | Status v4 | Tindakan & Bukti Verifikasi |
|---|---|---|---|---|
| **S01** | **P0** | Arsip unggahan lama masih memuat `data/raw/Telco-Customer-Churn.csv`, `.gitignore` belum mengecualikan `data/raw/*.csv`, dan skrip packaging tidak ada di repositori | **PASS** | Ditambahkan `data/raw/*.csv` ke `.gitignore` dan dibuat `scripts/package_submission.py` (teruji oleh `test_package_submission_script_excludes_raw_csv`) yang membangun & memverifikasi `dist/241730056_Sayyid_Nur_Sabiq_Proyek_P14.zip` tanpa CSV mentah. |
| **S02** | **P1** | Artikel belum memiliki sitasi inline yang menautkan teks ke `article/references.bib` | **PASS** | Seluruh 5 kunci BibTeX (`ibm_telco_churn_repo`, `pedregosa2011scikit`, `sculley2015hidden`, `grinsztajn2022tree`, `tabrani_modul_p14`) kini disitasi inline pada `article/metode.md` & `article/hasil.md` disertai `Daftar Pustaka`. |
| **S03** | **P1** | Threshold dipilih pada model `X_tune` tetapi diterapkan ke model refit pada `X_tr_full` | **PASS** | Refit pada `X_thr_cal` dihapus di `src/nested_cv.py` dan `_evaluate_historical_holdout()`; model identik (`fold_model`, teraudit `eval_uses_same_model_as_threshold_cal=True`) dipakai untuk kalibrasi threshold sekaligus evaluasi. |
| **S04** | **P1** | Rata-rata flag rate `<= 40%` bukan jaminan batas terpenuhi di setiap fold | **PASS** | Ditambahkan `Flag_Rate_Min_Pct`, `Flag_Rate_Max_Pct`, dan `Folds_Within_40Pct` pada `05b_threshold_operations_summary.csv` serta pelaporan eksplisit di `C04`, `article/hasil.md`, dan `MODEL_CARD.md` (termasuk rekomendasi ranking *top-k* bila 40% adalah *hard cap*). |
| **S05** | **P2** | Notebook final duplikat dengan output waktu berbeda antar-run | **PASS** | Duplikat `notebooks/02_final_end_to_end.ipynb` dihapus; ditetapkan satu notebook final kanonik `241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb` (plus `notebooks/01_exploratory_data_analysis.ipynb`), dengan label waktu sebagai benchmark bergantung lingkungan/run. |
| **S06** | **P2** | Loader belum menolak secara eksplisit nilai target `Churn` yang kosong (`NaN`) | **PASS** | Ditambahkan pemeriksaan eksplisit `df_work[TARGET_COL].isna().any()` yang melempar `ValueError` di `src/data_loader.py` + unit test `test_split_dataset_rejects_missing_target`. |
| **S07** | **P2** | Unduhan dataset belum atomik (file rusak bisa tertinggal bila checksum gagal) | **PASS** | Diimplementasikan unduhan atomik via `.part` → validasi checksum → `replace()` (dengan `unlink` saat gagal) + unit test `test_atomic_download_cleans_up_part_file_on_checksum_failure`. |
| **S08** | **P2** | Label `PR-AUC` menyamakan `average_precision_score` dengan integrasi trapesium | **PASS** | Seluruh kolom tabel, grafik (`05_precision_recall_curve.png`), kode, dan naskah kini memakai label akurat **`Average Precision (AP)`** beserta keterangan `sklearn.metrics.average_precision_score`. |
| **S09** | **P2** | Laporan tes masih perlu jaminan mutlak bebas *absolute path* lokal | **PASS** | Sanitizer menangani `/` maupun `\` pada `outputs/logs/final_test_report.txt` dan diverifikasi otomatis oleh `scripts/package_submission.py`. |

---

## 3. Ringkasan Histori Siklus 1 (`A01`–`A22`) & Siklus 2 (`R01`–`R13`)
- **Siklus 1 (`A01`–`A20` PASS; `A21` izin redistribusi CSV & `A22` validasi eksternal tetap NOT VERIFIED):** Perumusan *snapshot*, Nested CV `5 × 3` adil (12 kandidat/model aktif), penghapusan label palsu `"LogisticRegression Terkalibrasi"`, *single entry point* CLI, 10 gambar standar, sensitivitas imputasi, audit konflik label (`18` profil), dan *Model Card* 9 bagian.
- **Siklus 2 (`R01`–`R13` PASS):** Konteks penggunaan historis akademik (bukan daftar retensi), validasi aktif checksum kanonis LF, rentang threshold `[0.00, 1.00]` + uji fallback sejati, pemisahan waktu seleksi vs *single fit*, koreksi minimum Python `>= 3.11`, hipotesis kualitatif kasus error (bukan SHAP), serta pemisahan visual kurva *pooled sweep* vs penanda realisasi per-fold.
