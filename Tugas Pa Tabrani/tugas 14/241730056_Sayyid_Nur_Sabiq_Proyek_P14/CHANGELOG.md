# Changelog — Proyek UAS Pertemuan 14

## v4.0.0 — 2026-12-09 (Penyelesaian Temuan Audit Siklus 3 — Final Submission Ready)
- **P0 (Pengemasan & `.gitignore`):** Menambahkan `data/raw/*.csv` dan `data/raw/*.part` ke `.gitignore`; menambahkan skrip pengemasan resmi `scripts/package_submission.py` di dalam repositori lengkap dengan unit test verifikasi pengecualian CSV dan sanitasi path lokal.
- **P1 (Sitasi Inline Artikel):** Menambahkan sitasi inline lengkap (`[@ibm_telco_churn_repo]`, `[@pedregosa2011scikit]`, `[@sculley2015hidden]`, `[@grinsztajn2022tree]`, `[@tabrani_modul_p14]`) pada `article/metode.md` dan `article/hasil.md` beserta bagian `Daftar Pustaka`.
- **P1 (Konsistensi Model Threshold vs Evaluasi):** Menghilangkan refit ulang pada `X_thr_cal` di `src/nested_cv.py` dan `_evaluate_historical_holdout()` sehingga model yang sama persis (`fold_model`) dipakai saat memilih *threshold* `t_k` sekaligus mengevaluasi *outer-validation* (menghindari pergeseran distribusi skor akibat refit).
- **P1 (Kepatuhan Batas 40% Per-Fold):** Menambahkan kolom `Flag_Rate_Min_Pct`, `Flag_Rate_Max_Pct`, dan `Folds_Within_40Pct` pada `05b_threshold_operations_summary.csv` serta menyatakan secara eksplisit di `evidence_chain.csv`, `article/hasil.md`, dan `MODEL_CARD.md` bahwa rata-rata lintas fold bukan jaminan batas terpenuhi pada setiap fold (`GB 1/5` fold, `LogReg 2/5` fold; referensi `t=0,30` patuh `5/5` fold).
- **P2 (Notebook Kanonik Tunggal):** Menghapus duplikasi `notebooks/02_final_end_to_end.ipynb` sehingga `241730056_Sayyid_Nur_Sabiq_Proyek_P14/241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb` menjadi satu-satunya notebook final kanonik (didampingi `notebooks/01_exploratory_data_analysis.ipynb`), dengan catatan waktu sebagai benchmark bergantung lingkungan/run.
- **P2 (Robustness Loader):** Menambahkan penolakan eksplisit target `NaN` pada `split_dataset()` dan unduhan atomik via `.part` pada `load_raw_dataset()` (dibersihkan otomatis bila checksum gagal).
- **P2 (Label Metrik AP & Sanitasi):** Menyeragamkan label `Average Precision (AP)` (`average_precision_score`) di seluruh tabel, grafik, dan naskah; memastikan `outputs/logs/final_test_report.txt` bersih dari path mesin lokal; memperluas `pytest` menjadi `16` tes.

## v3.0.0 — 2026-12-09 (Penyelesaian 13 Temuan Audit Siklus 2)
- Konteks penggunaan historis *snapshot*, validasi checksum kanonis LF, *internal calibration split* `20%`, rentang threshold `[0.00, 1.00]`, pemisahan metrik waktu, Python `>= 3.11`, sanitasi test report, hipotesis kualitatif kasus error, pemisahan visual sweep global vs realisasi per-fold.

## v2.0.0 — 2026-12-09 (Audit Awal & Refactoring Nested CV)
- Nested CV `5 × 3`, 12 kandidat per model aktif, penghapusan klaim `"LogisticRegression Terkalibrasi"`, modularisasi `src/`, 10 grafik, dan 10 unit test awal.

## v1.0.0 — Pra-Audit (Cadangan `_backup_p14_pre_master_audit`)
- Penyatuan awal P01–P13 dengan simple 5-fold CV, parameter P12, dan threshold `t=0,30` P11.
