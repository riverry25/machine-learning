# 2. Metode Penelitian
## 2.1 Desain, tujuan dan ruang lingkup
Penelitian ini menggunakan desain eksperimen komparatif terawasi untuk menguji apakah 19 atribut pelanggan pada snapshot IBM Telco Customer Churn dapat membedakan label historis Churn (Yes/No). Unit analisis adalah satu baris pelanggan pada snapshot. Keluaran berupa skor kelas positif dan keputusan biner berdasarkan aturan yang dibekukan. Pengguna yang dituju adalah mahasiswa, dosen dan peneliti untuk menilai pilihan algoritma dan konsekuensi kesalahan dalam simulasi akademik. Penelitian tidak mengestimasi waktu churn mendatang karena tanggal pencatatan fitur terhadap peristiwa churn tidak tersedia. Kesalahan false negative (FN) berarti status positif terlewat, sedangkan false positive (FP) berarti status negatif keliru ditandai.

Pertanyaan penelitian diarahkan pada tiga aspek: (1) daya diskriminasi model dibanding baseline mayoritas; (2) perubahan kinerja dan biaya simulasi ketika ambang keputusan serta kapasitas diperhitungkan; dan (3) kestabilan model serta pola kesalahan antarkelompok. Kriteria utama ditetapkan pada ROC-AUC, sedangkan metrik klasifikasi, efisiensi dan risiko segmen dipakai untuk menilai konsekuensi pemilihan. Penelitian ini tidak menguji efek kausal intervensi retensi.

## 2.2 Sumber, karakteristik dan audit data
Dataset berasal dari repositori contoh IBM [1]. Snapshot berisi 7,043 baris dan 21 kolom, termasuk customerID dan Churn. Sebanyak 1,869 baris berlabel positif (26.54%). Identifier tidak digunakan untuk prediksi maupun diekspor. Data diakses melalui petunjuk resmi pada DATA_PROVENANCE_DAN_LISENSI.md; SHA-256 kanonis diverifikasi setelah normalisasi CRLF ke LF. Izin redistribusi CSV belum diverifikasi secara independen, sehingga data mentah tidak disertakan dalam arsip.

**Tabel M1. Audit kualitas dataset snapshot**

| Pemeriksaan | Nilai |
| --- | --- |
| Baris | 7043 |
| Kolom | 21 |
| Positif | 1869 |
| Missing TotalCharges | 11 |
| Duplikat ID | 0 |
| Duplikat fitur+label tambahan | 22 |
| Duplikat fitur tambahan | 40 |
| Grup konflik | 18 |
| Baris grup konflik | 42 |

Sumber: 00_quality.csv, seluruh snapshot. Duplikasi fitur merupakan jumlah baris tambahan setelah pengelompokan profil, bukan bukti pelanggan yang sama. 18 grup dengan 42 baris berlabel bertentangan dipertahankan sebagai bukti keterbatasan representasi. TotalCharges dikonversi secara deterministik ke numerik; nilai tidak terbaca menjadi missing.

## 2.3 Representasi fitur dan pipeline
Empat fitur numerik adalah SeniorCitizen (indikator biner), tenure, MonthlyCharges dan TotalCharges. Lima belas fitur kategorikal mencakup atribut demografi, rumah tangga, layanan telepon/internet, keamanan, dukungan, streaming, kontrak, tagihan dan metode pembayaran. Daftar lengkap dan missing count tersedia pada data/processed/data_dictionary.csv. Tidak ada customerID atau Churn pada X. Kolom target dikodekan Yes=1 dan No=0.

ColumnTransformer menggabungkan dua jalur: median imputation dan StandardScaler untuk numerik; most_frequent imputation dan OneHotEncoder(drop='first', handle_unknown='ignore') untuk kategorikal. Transformer dan classifier disusun dalam Pipeline scikit-learn [2]. Statistik imputasi, mean, skala dan kategori dipelajari hanya ketika estimator di-fit pada bagian training. Transformasi deterministik sebelum split tidak mempelajari statistik seluruh dataset. Unknown category diabaikan, bukan dasar untuk menganggap model robust terhadap drift.
<!-- pagebreak -->
## 2.4 Protokol validasi dan pengendalian leakage
Stratified split historis 80:20 dengan seed 42 dipertahankan untuk kontinuitas eksperimen P11–P13. Skema sejenis juga ditemukan pada P02, P03, P06, P08, P09, P10; kesamaan anggota split belum diverifikasi tiap salinan. Riwayat dan alasan perubahan P01–P13: notebooks/00_Peta_Eksplorasi_P01_P13.md. Hash profil dibentuk dari 19 fitur yang telah dinormalisasi tipenya, tanpa ID dan label. 14 baris development dengan hash yang juga muncul di holdout dikeluarkan; raw data tidak diubah. Ini mengurangi ketergantungan profil identik, tetapi bukan jaminan tidak ada near-duplicate atau temporal leakage. Holdout sudah pernah diperiksa pada P11–P13 dan bukan blind test.

**Tabel M2. Pembagian partisi data**

| Partisi | N | Positif |
| --- | --- | --- |
| Development awal | 5634 | 1495 |
| Development setelah penyaringan | 5620 | 1490 |
| Historical holdout | 1409 | 374 |
| Development dikeluarkan | 14 | 5 |

Sumber: 00_partitions.csv. Development awal = development revisi + baris dikeluarkan; holdout tidak diubah.

Pemisahan proses seleksi hyperparameter dan penilaian luar mengikuti prinsip nested cross-validation untuk mengurangi bias seleksi [6]. Nested StratifiedGroupKFold memiliki lima outer fold dan tiga inner fold. Outer-train dibagi memakai satu split dari group CV lima bagian, menjadi tuning dan calibration threshold. Inner CV dilakukan hanya pada tuning set, dengan estimator terbaik di-fit ulang pada tuning set. Calibration menentukan threshold tanpa refitting; outer-validation memberikan prediksi OOF untuk perbandingan. Assertion menguji disjoint indeks dan grup pada split, serta keberadaan kedua kelas. Ukuran partisi aktual:

**Tabel M3. Ukuran partisi pada lima outer fold**

| Fold | Tuning | Calibration | Validation | Overlap grup |
| --- | --- | --- | --- | --- |
| 1 | 3601 | 896 | 1123 | 0 |
| 2 | 3593 | 902 | 1125 | 0 |
| 3 | 3593 | 900 | 1127 | 0 |
| 4 | 3598 | 898 | 1124 | 0 |
| 5 | 3598 | 901 | 1121 | 0 |

Sumber: 00_split_audit.csv. Stratifikasi grup berupaya menjaga komposisi kelas, bukan menjamin proporsi persis. Outer-training antar-fold bertumpang tindih, sehingga SD hanya deskriptif.

## 2.5 Model pembanding dan ruang pencarian
Baseline mayoritas mengukur manfaat minimum menggunakan DummyClassifier(most_frequent). Logistic Regression menyediakan model linear relatif mudah ditafsirkan. Decision Tree menyediakan aturan non-linear, MLP membandingkan satu hidden layer, dan Gradient Boosting menguji ensemble pohon pada data tabular. Literatur tabular [3] menjadi konteks, bukan dasar memutuskan pemenang sebelum eksperimen.

**Tabel M4. Ruang pencarian hyperparameter**

| Model | Grid pencarian | Kandidat |
| --- | --- | --- |
| Dummy | most_frequent | 1 |
| Logistic Regression | C: 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 50 | 12 |
| Decision Tree | max_depth: 3,4,5,6; min_samples_leaf: 10,20,40 | 12 |
| MLP | hidden: 16,32,64; alpha: 0.0005,0.005; learning_rate_init: 0.001,0.003 | 12 |
| Gradient Boosting | n_estimators: 50,80,120; learning_rate: 0.05,0.1; max_depth: 2,3 | 12 |

Sumber: src/experiment.py, specs(). LR max_iter=1000; MLP max_iter=120, batch_size=128, early_stopping=False untuk menghindari split internal yang mengabaikan grup. GridSearchCV memakai ROC-AUC yang sama. Semua model memakai split dan preprocessing yang sama; waktu dan kompleksitas pencarian berbeda.
<!-- pagebreak -->
## 2.6 Metrik dan pemilihan model
ROC-AUC mengukur pemeringkatan skor positif terhadap negatif. AP merangkum precision-recall dan menjadi metrik pendamping pada kelas tidak seimbang; precision-recall membantu membaca kualitas prediksi positif ketika kelas negatif lebih dominan [7]. Recall = TP/(TP+FN), precision = TP/(TP+FP), F1 = 2 × precision × recall/(precision+recall), balanced accuracy = (recall positif + recall negatif)/2. FPR = FP/(FP+TN). Brier score mengukur rata-rata kuadrat selisih skor dan label; log loss mengukur penalti probabilistik. Pada perbandingan utama, metrik label dihitung dengan threshold 0,50; ROC-AUC dan AP tidak bergantung pada threshold tersebut. Mean lima outer fold dan SD ROC-AUC dilaporkan, bukan interval kepercayaan independen. Model dipilih berdasarkan mean ROC-AUC, lalu AP, lalu nama model jika seri.

## 2.7 Kebijakan keputusan dan analisis diagnostik
Biaya simulasi C = 20 × FP + 120 × FN (USD) merupakan asumsi akademik, bukan biaya perusahaan terukur. Calibration menguji threshold 0–1 dengan langkah 0,01 plus satu nilai di atas 1 untuk kebijakan tanpa flag. Kandidat harus memenuhi flag rate ≤40% pada calibration; biaya minimum dipilih, lalu threshold terbesar bila seri. Kebijakan default 0,50 dan historical 0,30 menjadi pembanding. Top-K menandai maksimum floor(0,40 × N) skor tertinggi per batch; posisi sumber memecahkan skor seri. Cap calibration tidak menjamin cap validation. Threshold calibration tidak sama dengan kalibrasi probabilitas (tidak ada isotonic/Platt scaling).

Eksperimen diagnostik terpisah meliputi sensitivitas median versus nol pada estimator default LR dan GB, ablation SeniorCitizen dengan hyperparameter terpilih per fold tanpa tuning ulang, serta analisis subgroup berdasarkan prediksi OOF. Kasus FP ekstrem, FN ekstrem dan borderline dipilih untuk diagnosis, bukan sampel representatif. Analisis tidak digunakan untuk memilih ulang model memakai holdout. Grup ablation tetap didefinisikan dari 19 fitur awal; setelah SeniorCitizen dihapus, profil yang sebelumnya berbeda dapat menjadi identik. Karena itu ablation merupakan diagnostik pada partisi yang sama, bukan uji independensi profil representasi tereduksi.

## 2.8 Pipeline final dan reproduksibilitas
Setelah seleksi development, split final group-aware menggunakan seed 142. Model dipilih ulang parameternya lewat inner CV pada 4,494 baris tuning, lalu threshold dipilih pada 1,126 baris calibration. Estimator tidak di-fit ulang setelah threshold ditentukan. Pipeline joblib dan manifest menyimpan konfigurasi, checksum dan versi sebelum evaluasi historis satu model. Historical holdout 1,409 baris hanya mendukung evaluasi deskriptif.

Lingkungan eksperimen: Python 3.13.18; seed 42; numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, scikit-learn 1.6.1, matplotlib 3.10.0, joblib 1.6.0, threadpoolctl 3.8.0, ipykernel 6.17.1. Notebook merupakan sumber kode utama. CSV, grafik, log, konfigurasi, dan dokumentasi dibuat dari run yang sama. Prosedur ini mengikuti prinsip jejak bukti P14 [4]. Instalasi bersih dan unduhan otomatis belum diverifikasi; lihat README dan docs/verification_report.md.

## 2.9 Diagnosis generalisasi
Estimator terbaik inner CV pada masing-masing outer fold digunakan untuk menghitung skor tuning in-sample, calibration dan outer validation. Gap ROC-AUC dan F1 (threshold 0,50) tuning minus validation dihitung per fold. Diagnosis tidak mengubah aturan seleksi atau menggunakan historical holdout. Fold berkorelasi; gap bukan uji statistik.
