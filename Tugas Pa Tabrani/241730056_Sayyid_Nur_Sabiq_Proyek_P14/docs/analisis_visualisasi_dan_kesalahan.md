# Laporan visualisasi dan analisis kesalahan
## Cara membaca bukti
Laporan ini memisahkan perbandingan model (mean 5 outer folds pada threshold 0,50), diagnosis OOF (threshold per-fold) dan evaluasi historical holdout (threshold tetap 0.26). Ketiganya tidak boleh disamakan. Data development N=5,620; historical holdout N=1,409. Sumber seluruh angka: outputs/tables/ pada run P14-revisi-group-v1, kecuali bila disebutkan lain. Hasil tidak berasal dari test independen.

| Model | ROC-AUC ± SD | AP | F1 | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| Gradient Boosting | 0.8481 ± 0.0110 | 0.6673 | 0.5747 | 49.76% | 68.30% |
| Logistic Regression | 0.8463 ± 0.0111 | 0.6613 | 0.6002 | 55.27% | 65.76% |
| MLP | 0.8423 ± 0.0114 | 0.6574 | 0.5897 | 54.43% | 64.56% |
| Decision Tree | 0.8223 ± 0.0146 | 0.6138 | 0.5595 | 50.54% | 64.05% |
| Dummy | 0.5000 ± 0.0000 | 0.2651 | 0.0000 | 0.00% | 0.00% |

| Model | Balanced acc. | Brier | Log loss | Detik/fold | Warning |
| --- | --- | --- | --- | --- | --- |
| Gradient Boosting | 0.7070 | 0.1344 | 0.4156 | 14.43 | 0 |
| Logistic Regression | 0.7244 | 0.1348 | 0.4166 | 2.94 | 0 |
| MLP | 0.7181 | 0.1366 | 0.4211 | 62.35 | 185 |
| Decision Tree | 0.7000 | 0.1428 | 0.5039 | 2.36 | 0 |
| Dummy | 0.5000 | 0.2651 | 9.5560 | 0.04 | 0 |


Tabel menunjukkan trade-off: ROC-AUC dipakai untuk pemilihan, sedangkan F1, recall, Brier, log loss dan durasi membantu menilai konsekuensi. MLP mencatat 185 warning; LR lebih efisien. Skor tidak membuktikan model terbaik secara statistik.

<!-- pagebreak -->
## Gambar 1. Distribusi target development
![Distribusi target development](../outputs/figures/01_target.png)

*Distribusi target development*

**Interpretasi.** 1,490 positif dan 4,130 negatif dari 5,620 baris (26.51% positif). Accuracy saja dapat menyesatkan; AP dan recall membantu membaca kelas minoritas.

**Sumber bukti.** 00_partitions.csv; outputs/figures/01_target.png.

**Batasan.** Snapshot tidak mewakili prevalensi masa depan.


## Gambar 2. Missing values development
![Missing values development](../outputs/figures/02_missing.png)

*Missing values development*

**Interpretasi.** TotalCharges adalah fitur yang mengalami missing; median dipelajari pada fit subset setiap fold. Pilihan imputasi dibandingkan terpisah menggunakan estimator default.

**Sumber bukti.** 00_dictionary.csv (audit seluruh snapshot); 03_imputation.csv; outputs/figures/02_missing.png.

**Batasan.** Grafik development dan tabel audit seluruh snapshot berbeda partisi; penyebab missing belum diketahui.

<!-- pagebreak -->
## Gambar 3. Perbandingan ROC-AUC
![Perbandingan ROC-AUC](../outputs/figures/03_cv.png)

*Perbandingan ROC-AUC*

**Interpretasi.** Gradient Boosting 0.8481 ± 0.0110, LR 0.8463. Selisih +0.0017 kecil; baca bersama F1, AP dan biaya komputasi.

**Sumber bukti.** 01_nested_cv.csv; 02_outer_folds.csv; outputs/figures/03_cv.png.

**Batasan.** Error bar SD antar-fold, bukan CI independen.

<!-- pagebreak -->
## Gambar 4. Kurva ROC pooled OOF
![Kurva ROC pooled OOF](../outputs/figures/ROC.png)

*Kurva ROC pooled OOF*

**Interpretasi.** Sumbu X false positive rate, sumbu Y true positive rate. Kurva menilai kemampuan ranking; garis diagonal pembanding acak.

**Sumber bukti.** 01_nested_cv.csv (mean per fold, bukan AUC pooled); outputs/figures/ROC.png.

**Batasan.** Skor pooled tidak identik dengan mean CV; bukan test independen.

<!-- pagebreak -->
## Gambar 5. Kurva precision-recall pooled OOF
![Kurva precision-recall pooled OOF](../outputs/figures/PR.png)

*Kurva precision-recall pooled OOF*

**Interpretasi.** Precision–recall memperlihatkan trade-off pada kelas positif minoritas. Referensi prevalensi development 26.51%.

**Sumber bukti.** 01_nested_cv.csv; 00_partitions.csv; outputs/figures/PR.png.

**Batasan.** Kurva pooled OOF bukan mean AP per-fold; tidak menentukan threshold final.

<!-- pagebreak -->
## Gambar 6. Reliabilitas skor mentah
![Reliabilitas skor mentah](../outputs/figures/Reliability.png)

*Reliabilitas skor mentah*

**Interpretasi.** Bandingkan rata-rata probabilitas dengan proporsi positif teramati per bin. Garis diagonal menggambarkan kecocokan ideal. Brier dan log loss tersedia sebagai pelengkap.

**Sumber bukti.** 01_nested_cv.csv; outputs/figures/Reliability.png.

**Batasan.** Tidak dilakukan kalibrasi Platt/isotonic; ukuran bin dan distribusi sampel memengaruhi kurva.

<!-- pagebreak -->
## Gambar 7. Simulasi biaya keputusan
![Simulasi biaya keputusan](../outputs/figures/08_cost.png)

*Simulasi biaya keputusan*

**Interpretasi.** Default USD 96,920, selected USD 58,140, Top-K USD 57,540. Top-K patuh 5/5 fold; selected 3/5.

**Sumber bukti.** 05b_threshold.csv; 05_per_fold.csv; outputs/figures/08_cost.png.

**Batasan.** Biaya asumsi FP=20 dan FN=120; bukan penghematan riil.

<!-- pagebreak -->
## Gambar 8. Confusion matrix OOF model terpilih
![Confusion matrix OOF model terpilih](../outputs/figures/07_confusion.png)

*Confusion matrix OOF model terpilih*

**Interpretasi.** Dari OOF threshold per fold, TP=1175, FN=315, FP=1017, TN=3113. Kesalahan perlu dibaca bersama biaya dan segmentasi.

**Sumber bukti.** 06_subgroups.csv (senior dan non-senior merupakan partisi lengkap); 05_per_fold.csv; outputs/figures/07_confusion.png.

**Batasan.** Ini OOF development, berbeda dari confusion matrix historical holdout.


## Gambar 9. Recall antarsegmen
![Recall antarsegmen](../outputs/figures/09_subgroups.png)

*Recall antarsegmen*

**Interpretasi.** Kontrak dua tahun hanya 2.56% recall; tenure panjang 54.67%; kontrak bulanan 87.96%. Periksa jumlah positif, FPR dan interval deskriptif sebelum menarik kesimpulan.

**Sumber bukti.** 06_subgroups.csv; outputs/figures/09_subgroups.png.

**Batasan.** Segmen tumpang tindih; tidak membuktikan sebab akibat.

<!-- pagebreak -->
## Diagnosis tiga kasus konkret
### FP — outer fold 1
Aktual 0, prediksi 1; skor 0.86072, threshold 0.28. Bukti: Kontrak=Month-to-month; margin=0.58072. Hipotesis: Profil non-churn mirip churn. Kategori masalah: Representasi/model. Rencana pengujian: Bandingkan distribusi skor dan model sederhana. Hipotesis tersebut belum merupakan penyebab yang terbukti.

### FN — outer fold 2
Aktual 1, prediksi 0; skor 0.01550, threshold 0.29. Bukti: Kontrak=Two year; margin=0.27450. Hipotesis: Informasi fitur tidak cukup membedakan label. Kategori masalah: Data/model. Rencana pengujian: Uji class weighting dan kontrak panjang. Hipotesis tersebut belum merupakan penyebab yang terbukti.

### Borderline — outer fold 5
Aktual 0, prediksi 0; skor 0.26995, threshold 0.27. Bukti: Kontrak=One year; margin=0.00005. Hipotesis: Margin skor terhadap threshold kecil. Kategori masalah: Threshold. Rencana pengujian: Uji Top-K dan perubahan threshold pada development. Hipotesis tersebut belum merupakan penyebab yang terbukti.

Kasus dipilih berdasarkan skor ekstrem dan margin terkecil, bukan acak. Usulan uji belum dilakukan kecuali Top-K, ablation dan sensitivitas yang tercatat. Jangan mengekspor profil pelanggan lengkap.

## Segmen penting dan keterbatasan
| Segmen | N | Positif | TP | FN | Recall | FPR |
| --- | --- | --- | --- | --- | --- | --- |
| Contract=Month-to-month | 3088 | 1321 | 1162 | 159 | 87.96% | 54.61% |
| Contract=One year | 1173 | 130 | 12 | 118 | 9.23% | 4.89% |
| Contract=Two year | 1359 | 39 | 1 | 38 | 2.56% | 0.08% |
| Tenure <=24 | 2541 | 1051 | 935 | 116 | 88.96% | 45.77% |
| Tenure >24 | 3079 | 439 | 240 | 199 | 54.67% | 12.69% |
| Senior=1 | 919 | 377 | 329 | 48 | 87.27% | 42.44% |
| Senior=0 | 4701 | 1113 | 846 | 267 | 76.01% | 21.93% |
| Fiber optic | 2480 | 1043 | 927 | 116 | 88.88% | 49.48% |

Sumber: 06_subgroups.csv. Recall kontrak dua tahun 2.56% dengan interval Wilson deskriptif 0.45%–13.18%. FPR senior lebih tinggi 20.50 pp. Segmen tidak selalu independen.
<!-- pagebreak -->
## Diagnostik dan rekomendasi yang ditopang bukti
| Kebijakan | Biaya USD* | Recall | Precision | Flag mean | Fold patuh |
| --- | --- | --- | --- | --- | --- |
| Default 0.50 | 96,920 | 49.76% | 68.30% | 19.33% | 5/5 |
| Historical 0.30 | 61,700 | 75.93% | 54.91% | 36.69% | 4/5 |
| Selected | 58,140 | 78.78% | 53.64% | 39.01% | 3/5 |
| Top-K 40% | 57,540 | 79.70% | 52.85% | 39.96% | 5/5 |

Sumber: 05b_threshold.csv; biaya simulasi.

| Fitur | ROC-AUC | AP | FPR senior | FPR non-senior | Gap |
| --- | --- | --- | --- | --- | --- |
| Dengan SeniorCitizen | 0.8481 | 0.6673 | 42.44% | 21.93% | 20.50 pp |
| Tanpa SeniorCitizen | 0.8479 | 0.6658 | 40.41% | 22.21% | 18.19 pp |

Sumber: 06b_ablation.csv; penghilangan fitur tidak membuktikan kausalitas.

| Model | Imputation | ROC_AUC | AP |
| --- | --- | --- | --- |
| Gradient Boosting | median | 0.8448 | 0.6605 |
| Gradient Boosting | zero | 0.8462 | 0.6661 |
| Logistic Regression | median | 0.8459 | 0.6625 |
| Logistic Regression | zero | 0.8460 | 0.6622 |

Sumber: 03_imputation.csv; estimator default, bukan tuned.

1. Pertahankan model terpilih sesuai ROC-AUC, tetapi laporkan LR sebagai alternatif (01_nested_cv.csv, 02_fit_log.csv, 03_cv.png).
2. Evaluasi kuota dengan Top-K bila hard cap diperlukan (05_per_fold.csv, 05b_threshold.csv, 08_cost.png); jangan mengklaim manfaat riil.
3. Prioritaskan kontrak panjang dan disparitas senior (06_subgroups.csv, 06b_ablation.csv, 07_errors.csv); uji pada data baru berizin.

## Evaluasi historis terpisah
| Aktual / Prediksi | No churn | Churn |
| --- | --- | --- |
| No churn | 743 | 292 |
| Churn | 77 | 297 |

| Ukuran | Nilai |
| --- | --- |
| ROC-AUC | 0.8430 |
| Average Precision | 0.6568 |
| F1 | 0.6168 |
| Recall | 79.41% |
| Precision | 50.42% |
| Balanced accuracy | 0.7560 |
| Brier | 0.1368 |
| Log loss | 0.4188 |
| Flag rate | 41.80% |
| Biaya simulasi | USD 15,080 |

Sumber: 04_historical_selected.csv. Historical holdout bukan test independen baru. Jangan mengubah model berdasarkan angka ini.

<!-- pagebreak -->
## Diagnosis generalisasi (indikasi overfitting)
| Model | Train_AUC | Validation_AUC | AUC_gap | Train_F1 | Validation_F1 | F1_gap |
| --- | --- | --- | --- | --- | --- | --- |
| Gradient Boosting | 0.8652 | 0.8481 | 0.0172 | 0.5967 | 0.5747 | 0.0219 |
| Logistic Regression | 0.8508 | 0.8463 | 0.0045 | 0.6065 | 0.6002 | 0.0063 |
| MLP | 0.8657 | 0.8423 | 0.0235 | 0.6207 | 0.5897 | 0.0310 |
| Decision Tree | 0.8512 | 0.8223 | 0.0289 | 0.5846 | 0.5595 | 0.0252 |
| Dummy | 0.5000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Sumber: 10_overfit_per_fold.csv dan 10_overfit_summary.csv, lima outer folds development. Skor training adalah skor in-sample pada tuning subset dari estimator terbaik inner CV yang sama; F1 memakai threshold 0,50.

Model Gradient Boosting memiliki mean gap ROC-AUC 0.0172 dan F1 0.0219; LR 0.0045, DT 0.0289, dan MLP 0.0235 untuk ROC-AUC. Gap DT relatif lebih besar pada run ini. Warning optimisasi MLP berbeda dari overfitting. Tidak ditemukan penurunan ekstrem pada fold yang diuji, tetapi tidak ada ambang universal bebas overfitting. Baseline konstan memiliki gap nol namun diskriminasi acak. Diagnosis tidak digunakan mengubah model final atau menggantikan test independen.

![Gambar 10. Mean gap tuning vs outer validation.](../outputs/figures/10_generalization_gap.png)

*Gambar 10. Mean gap tuning vs outer validation.*

Interpretasi: gap membandingkan penurunan skor estimator yang sama. Batasan: gap deskriptif bukan jaminan generalisasi eksternal.
