# 3. Hasil dan Pembahasan
## 3.1 Perbandingan model pada development set
**Tabel 1. Perbandingan model pada development set**

| Model | ROC-AUC ± SD | AP | F1 | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| Gradient Boosting | 0.8481 ± 0.0110 | 0.6673 | 0.5747 | 49.76% | 68.30% |
| Logistic Regression | 0.8463 ± 0.0111 | 0.6613 | 0.6002 | 55.27% | 65.76% |
| MLP | 0.8423 ± 0.0114 | 0.6574 | 0.5897 | 54.43% | 64.56% |
| Decision Tree | 0.8223 ± 0.0146 | 0.6138 | 0.5595 | 50.54% | 64.05% |
| Dummy | 0.5000 ± 0.0000 | 0.2651 | 0.0000 | 0.00% | 0.00% |

Catatan. Rata-rata lima outer fold, threshold 0,50. Sumber: 01_nested_cv.csv. AP baseline mendekati proporsi positif; F1/recall/precision dummy nol karena baseline mayoritas tidak menandai kelas positif.

Model Gradient Boosting mencapai ROC-AUC 0.8481 dan AP 0.6673, di atas dummy (0,5000 ROC-AUC). Dengan demikian fitur mempunyai daya diskriminasi terhadap label historis. Perbedaannya terhadap LR hanya +0.0017 ROC-AUC, sementara LR mencapai F1 0.6002 dibanding 0.5747 pada threshold 0,50. Keunggulan statistik model kompleks tidak terbukti. Pemilihan tetap mengikuti aturan ROC-AUC yang telah ditetapkan, bukan mengganti kriteria setelah melihat hasil.

Pada perbandingan berpasangan, Gradient Boosting memiliki AUC lebih tinggi pada 3 dari 5 outer fold; selisih per-fold berkisar -0.0036 hingga +0.0073. Selisih rata-rata +0.0017 perlu dibaca bersama variasi antarfold dan keterkaitan data latih. Ini merupakan analisis deskriptif dari 02_outer_folds.csv, bukan uji signifikansi. Temuan model pohon yang kompetitif selaras secara umum dengan konteks studi data tabular [3], tetapi satu dataset ini tidak cukup untuk menyimpulkan dominasi model pohon secara universal.

![Gambar 1. Rata-rata ROC-AUC ± SD pada lima outer fold development.](../outputs/figures/03_cv.png)

*Gambar 1. Rata-rata ROC-AUC ± SD pada lima outer fold development.*


## 3.2 Efisiensi dan kualitas skor
**Tabel 2. Metrik tambahan dan efisiensi komputasi**

| Model | Balanced acc. | Brier | Log loss | Detik/fold | Warning |
| --- | --- | --- | --- | --- | --- |
| Gradient Boosting | 0.7070 | 0.1344 | 0.4156 | 14.43 | 0 |
| Logistic Regression | 0.7244 | 0.1348 | 0.4166 | 2.94 | 0 |
| MLP | 0.7181 | 0.1366 | 0.4211 | 62.35 | 185 |
| Decision Tree | 0.7000 | 0.1428 | 0.5039 | 2.36 | 0 |
| Dummy | 0.5000 | 0.2651 | 9.5560 | 0.04 | 0 |

Catatan. Metrik tambahan, durasi seleksi+fit rata-rata per fold dan jumlah warning outer fit. Sumber: 01_nested_cv.csv.

LR memerlukan 2.94 detik/fold dibanding 14.43 untuk model terpilih. MLP memerlukan 62.35 detik/fold dan mencatat 185 ConvergenceWarning; ini bukan bukti bahwa semua konfigurasi gagal, tetapi menunjukkan keterbatasan iterasi. Brier dan log loss perlu dibaca bersama kurva reliabilitas; probabilitas belum dikalibrasi eksplisit. Durasi bukan benchmark universal. Pada lingkungan pengujian, waktu seleksi dan fit GB sekitar 4.90 kali LR; oleh karena itu pertimbangan efisiensi dapat menghasilkan preferensi berbeda dari aturan seleksi berbasis AUC. Brier dan log loss adalah ukuran kualitas skor, bukan bukti bahwa probabilitas telah terkalibrasi.
<!-- pagebreak -->
## 3.3 Trade-off threshold dan kapasitas
**Tabel 3. Kebijakan threshold dan kapasitas**

| Kebijakan | Biaya USD* | Recall | Precision | Flag mean | Fold patuh |
| --- | --- | --- | --- | --- | --- |
| Default 0.50 | 96,920 | 49.76% | 68.30% | 19.33% | 5/5 |
| Historical 0.30 | 61,700 | 75.93% | 54.91% | 36.69% | 4/5 |
| Selected | 58,140 | 78.78% | 53.64% | 39.01% | 3/5 |
| Top-K 40% | 57,540 | 79.70% | 52.85% | 39.96% | 5/5 |

Catatan. Model Gradient Boosting; biaya dijumlahkan dari lima outer-validation, metrik lain mean per fold. Sumber: 05b_threshold.csv. *USD simulasi.

Threshold terpilih menghasilkan biaya USD 58,140, dibanding USD 96,920 untuk default. Recall naik dari 49.76% menjadi 78.78%, tetapi precision turun dari 68.30% menjadi 53.64%. Threshold terpilih memenuhi cap hanya 3/5 fold; flag maksimum 43.35%. Ini tidak mendukung dugaan bahwa cap calibration otomatis terpenuhi pada validation. Dibanding default, pengurangan biaya simulasi threshold terpilih sebesar 40.01% disertai kenaikan recall 29.01 poin persentase dan penurunan precision 14.65 poin persentase. Ketiga ukuran harus dibaca bersama; meminimalkan biaya asumsi tidak identik dengan memaksimalkan F1 atau menjamin kuota.

![Gambar 2. Biaya simulasi agregat lima outer fold development.](../outputs/figures/08_cost.png)

*Gambar 2. Biaya simulasi agregat lima outer fold development.*


Top-K memenuhi cap 5/5 fold, dengan biaya USD 57,540 atau 40.63% lebih rendah daripada default. Hasil bersyarat pada FP=20, FN=120 serta kuota 40%, bukan keuntungan aktual atau jaminan optimal pada data lain. Top-K tetap diagnostik; pipeline final menggunakan threshold tetap dari calibration, bukan Top-K.
<!-- pagebreak -->
## 3.4 Analisis segmen dan kesalahan
**Tabel 4. Evaluasi berdasarkan segmen pelanggan**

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

Catatan. Prediksi OOF development, threshold terpilih per-fold; N=5,620. Sumber: 06_subgroups.csv. Segmen berbeda dapat tumpang tindih sehingga N tidak boleh dijumlahkan lintas seluruh tabel.

Kontrak dua tahun mendeteksi 1 dari 39 positif (recall 2.56%), dibanding kontrak bulanan 87.96%. Rentang Wilson deskriptif 0.45%–13.18% menunjukkan ketidakpastian akibat sedikit positif. Tenure >24 bulan memiliki recall 54.67% dibanding 88.96% pada tenure pendek. Kemungkinan representasi kurang memadai dan threshold global perlu diuji, bukan diasumsikan sebagai sebab.

FPR senior 42.44% (230 dari 542 negatif) dan non-senior 21.93% (787 dari 3588 negatif), selisih 20.50 poin persentase. Disparitas deskriptif perlu dievaluasi sebelum penggunaan yang berdampak terhadap pelanggan; tidak membuktikan sebab akibat.

### FP — outer fold 1
Aktual 0, prediksi 1; skor 0.86072, threshold 0.28. Bukti: Kontrak=Month-to-month; margin=0.58072. Hipotesis: Profil non-churn mirip churn. Kategori masalah: Representasi/model. Rencana pengujian: Bandingkan distribusi skor dan model sederhana. Hipotesis tersebut belum merupakan penyebab yang terbukti.

### FN — outer fold 2
Aktual 1, prediksi 0; skor 0.01550, threshold 0.29. Bukti: Kontrak=Two year; margin=0.27450. Hipotesis: Informasi fitur tidak cukup membedakan label. Kategori masalah: Data/model. Rencana pengujian: Uji class weighting dan kontrak panjang. Hipotesis tersebut belum merupakan penyebab yang terbukti.

### Borderline — outer fold 5
Aktual 0, prediksi 0; skor 0.26995, threshold 0.27. Bukti: Kontrak=One year; margin=0.00005. Hipotesis: Margin skor terhadap threshold kecil. Kategori masalah: Threshold. Rencana pengujian: Uji Top-K dan perubahan threshold pada development. Hipotesis tersebut belum merupakan penyebab yang terbukti.
Sumber kasus: 07_errors.csv. Kasus borderline dapat benar pada threshold saat ini namun sensitif terhadap perubahan kecil; identitas dan profil lengkap tidak dipublikasikan.
<!-- pagebreak -->
## 3.5 Eksperimen tambahan dan hasil negatif
**Tabel 5. Ablation atribut SeniorCitizen**

| Fitur | ROC-AUC | AP | FPR senior | FPR non-senior | Gap |
| --- | --- | --- | --- | --- | --- |
| Dengan SeniorCitizen | 0.8481 | 0.6673 | 42.44% | 21.93% | 20.50 pp |
| Tanpa SeniorCitizen | 0.8479 | 0.6658 | 40.41% | 22.21% | 18.19 pp |

Catatan. Ablation SeniorCitizen, outer OOF; sumber: 06b_ablation.csv. Tanpa tuning ulang; grup tetap berdasarkan 19 fitur awal sehingga overlap profil pada representasi yang direduksi belum dijamin nol.

Gap FPR berubah dari 20.50 menjadi 18.19 poin persentase. ROC-AUC berubah dari 0.8481 ke 0.8479. Menghapus fitur langsung tidak menghilangkan disparitas. Fitur lain mungkin berkorelasi dengan usia atau karakteristik layanan, tetapi mekanisme proxy belum diuji sehingga tidak boleh dianggap penyebab yang terbukti. Penelitian lanjutan perlu membandingkan distribusi skor, interval subgroup, dan dampak kebijakan, bukan sekadar menghilangkan atribut.

**Tabel 6. Sensitivitas strategi imputasi**

| Model | Imputasi | ROC-AUC | AP |
| --- | --- | --- | --- |
| Gradient Boosting | median | 0.8448 | 0.6605 |
| Gradient Boosting | zero | 0.8462 | 0.6661 |
| Logistic Regression | median | 0.8459 | 0.6625 |
| Logistic Regression | zero | 0.8460 | 0.6622 |

Catatan. Sensitivitas imputasi estimator default; sumber: 03_imputation.csv. Tidak identik dengan hasil utama tuned. Selisih kecil tidak mendukung klaim bahwa imputasi nol meningkatkan performa secara material.

## 3.6 Evaluasi model terkunci pada historical holdout
Model Gradient Boosting; parameter learning_rate=0.1, max_depth=3, n_estimators=50; threshold 0.26. Pipeline dan aturan telah disimpan sebelum pengukuran historis.

**Tabel 7. Confusion matrix pada historical holdout**

| Aktual / Prediksi | No churn | Churn |
| --- | --- | --- |
| No churn | 743 | 292 |
| Churn | 77 | 297 |

Catatan. Confusion matrix historical holdout, N=1,409; sumber: 04_historical_selected.csv.

**Tabel 8. Metrik model final pada historical holdout**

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

Catatan. Evaluasi deskriptif historical holdout (bukan test independen), sumber sama. Dari 374 positif, 297 terdeteksi dan 77 terlewat. Dari 1035 negatif, 292 keliru ditandai. Skor ini tidak dapat mengkonfirmasi generalisasi secara independen karena holdout sudah digunakan pada P11–P13.
<!-- pagebreak -->
## 3.7 Diagnosis generalisasi (indikasi overfitting)
**Tabel 9. Diagnosis generalisasi pada development set**

| Model | AUC latih | AUC validasi | Gap AUC | F1 latih | F1 validasi | Gap F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Gradient Boosting | 0.8652 | 0.8481 | 0.0172 | 0.5967 | 0.5747 | 0.0219 |
| Logistic Regression | 0.8508 | 0.8463 | 0.0045 | 0.6065 | 0.6002 | 0.0063 |
| MLP | 0.8657 | 0.8423 | 0.0235 | 0.6207 | 0.5897 | 0.0310 |
| Decision Tree | 0.8512 | 0.8223 | 0.0289 | 0.5846 | 0.5595 | 0.0252 |
| Dummy | 0.5000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Catatan. Diagnosis generalisasi lima outer fold. Sumber: 10_overfit_per_fold.csv dan 10_overfit_summary.csv, lima outer folds development. Skor training adalah skor in-sample pada tuning subset dari estimator terbaik inner CV yang sama; F1 memakai threshold 0,50.

Model Gradient Boosting memiliki mean gap ROC-AUC 0.0172 dan F1 0.0219; LR 0.0045, DT 0.0289, dan MLP 0.0235 untuk ROC-AUC. Gap DT relatif lebih besar pada run ini. Warning optimisasi MLP berbeda dari overfitting. Tidak ditemukan penurunan ekstrem pada fold yang diuji, tetapi tidak ada ambang universal bebas overfitting. Baseline konstan memiliki gap nol namun diskriminasi acak. Diagnosis tidak digunakan mengubah model final atau menggantikan test independen.

![Gambar 3. Gap ROC-AUC dan F1 antara tuning dan outer validation.](../outputs/figures/10_generalization_gap.png)

*Gambar 3. Gap ROC-AUC dan F1 antara tuning dan outer validation.*

## 3.8 Keterbatasan dan implikasi
Validitas klaim terbatas pada status snapshot: tidak ada urutan waktu pencatatan atribut, ada grup berlabel konflik, dan exact-profile grouping tidak menjamin near-duplicate terpisah. Holdout historis bukan blind test dan belum tersedia data eksternal. Performa berbeda antarkelompok serta jumlah positif kecil membatasi kesimpulan fairness. Selain itu, pemilihan keluarga model menggunakan mean outer CV dapat menghasilkan optimisme seleksi model terbaik. Seluruh hasil CV digunakan sebagai bukti komparatif internal, bukan estimasi independen untuk prosedur pemilihan model akhir. Holdout yang sudah pernah diperiksa tidak mengatasi keterbatasan tersebut. Biaya adalah asumsi, dan estimasi durasi dipengaruhi perangkat. MLP belum mencapai konvergensi untuk sejumlah fit. Pemanfaatan nyata memerlukan data baru berizin, bertimestamp, evaluasi independen dan pemantauan risiko [5].

Rekomendasi akademik pertama adalah mempertahankan Gradient Boosting berdasarkan aturan seleksi, sekaligus melaporkan LR sebagai alternatif efisien (Tabel 1–2). Kedua, uji kebijakan kapasitas secara terpisah karena kegagalan cap fixed threshold (Tabel 3). Ketiga, prioritaskan kontrak panjang dan risiko penandaan senior dalam diagnosis (Tabel 4–5 dan kasus konkret). Ketiga rekomendasi tidak merupakan otorisasi deployment.

## Daftar Pustaka
[1] IBM. Telco Customer Churn Sample Dataset. https://github.com/IBM/telco-customer-churn-on-icp4d.

[2] Pedregosa, F., dkk. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.

[3] Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? NeurIPS Datasets and Benchmarks.

[4] Tabrani, A. Modul Pembelajaran Mandiri Pertemuan 14: Implementasi Proyek Pembelajaran Mesin. Materi internal perkuliahan.

[5] Sculley, D., dkk. (2015). Hidden Technical Debt in Machine Learning Systems. NeurIPS, 28.

[6] Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics, 7, 91. https://doi.org/10.1186/1471-2105-7-91

[7] Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLOS ONE, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

Catatan integritas: identitas referensi Pedregosa, Grinsztajn, Sculley, Varma dan Saito diperiksa pada laman penerbit atau indeks bibliografis resmi; lisensi khusus CSV belum dipastikan. Kode diadaptasi dari P14 sebelumnya; ChatGPT membantu audit, group split, Top-K, ablation, visualisasi dan penyusunan dokumentasi; Antigravity membantu versi terdahulu. Mahasiswa wajib memeriksa angka, sumber dan menjelaskan prosedur. Format jurnal tujuan belum ditentukan.
