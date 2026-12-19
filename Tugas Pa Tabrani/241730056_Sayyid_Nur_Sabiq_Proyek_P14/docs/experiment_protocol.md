# Protokol eksperimen P14 (revisi)
1. Bekukan snapshot, checksum, 19 fitur dan target. Konversi tipe TotalCharges deterministik; statistik tidak dipelajari sebelum split.
2. Partisi historis stratified 80:20 seed 42. Keluarkan baris development yang berbagi hash profil dengan holdout. Grup memakai fitur tanpa ID/target. Tidak ada penghapusan pada raw CSV.
3. Outer StratifiedGroupKFold 5, inner 3; outer-train dibagi lagi dengan 1 dari 5 group folds untuk pemilihan threshold. Split identik untuk seluruh model. Semua transformasi terpelajar di pipeline.
4. Baseline mayoritas dan LR, DT, MLP, GB; 12 kandidat per model aktif. Seleksi hyperparameter ROC-AUC. Pemilihan model: mean outer ROC-AUC, AP, lalu nama.
5. Threshold dipilih dari calibration dengan biaya FP=20, FN=120 dan cap 40%; threshold tidak menjamin cap pada batch lain. Top-K 40% eksperimen diagnostik, tie-break indeks urutan snapshot. Tidak digunakan mengubah model final.
6. Fit final pada bagian tuning development, threshold dipilih pada calibration terpisah; model tidak di-refit setelah threshold. Evaluasi historis hanya satu model sesudah dikunci, bukan test baru.
7. Sensitivitas imputasi dan ablation SeniorCitizen menggunakan outer folds yang sama; keduanya diagnostik, bukan bukti kausal.
8. Simpan semua hasil termasuk kegagalan, catat seed, versi, waktu dan warning.

Rujuk `experiment_config.json`, `experiment_log.json`, `outputs/tables/` dan `outputs/models/final_model_manifest.json`.

## Diagnosis generalisasi
Pada estimator terbaik inner CV, hitung AUC tuning (in-sample), calibration, outer validation, dan F1 tuning/validation pada threshold 0,50. Gap = tuning minus validation; ringkas mean dan maksimum AUC gap dari lima fold. Gunakan estimator yang sama, tanpa tuning tambahan atau mengakses holdout untuk diagnosis. Hasil deskriptif bukan uji signifikansi.
