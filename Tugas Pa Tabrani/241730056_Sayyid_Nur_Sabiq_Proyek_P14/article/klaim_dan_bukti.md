# Jejak bukti artikel
| ID | Klaim | Bukti | Partisi |
| --- | --- | --- | --- |
| C01 | Model vs baseline | 01_nested_cv.csv | Development CV |
| C02 | GB vs LR dan waktu | 01_nested_cv.csv | Development CV |
| C03 | Biaya/kapasitas | 05b_threshold.csv | Outer validation |
| C04 | Kontrak/senior | 06_subgroups.csv | OOF |
| C05 | Ablation | 06b_ablation.csv | OOF |
| C06 | Evaluasi historis | 04_historical_selected.csv | Historical holdout |
| C07 | Diagnosis generalisasi AUC/F1 | 10_overfit_summary.csv | Development tuning vs outer validation |
| C08 | Sensitivitas imputasi | 03_imputation.csv | Development CV |
| C09 | Warning konvergensi MLP | 02_fit_log.csv | Outer tuning/refit |
| C10 | Kasus FP, FN dan borderline | 07_errors.csv | OOF development |
| C11 | Audit overlap profil | 00_split_audit.csv | Development folds |

Semua nama CSV merujuk `../outputs/tables/`. Jangan menggunakan hasil P01–P13 sebagai hasil P14.
