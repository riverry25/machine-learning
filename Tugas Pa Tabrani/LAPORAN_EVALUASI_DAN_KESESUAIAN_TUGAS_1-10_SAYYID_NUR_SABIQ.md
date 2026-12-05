# LAPORAN EVALUASI & VERIFIKASI KESESUAIAN TUGAS 1 - 10
## Pembelajaran Mesin — Sayyid Nur Sabiq (NIM: 241730056 / 5 INF B)

---

## 1. Ringkasan Eksekutif

Laporan ini memuat evaluasi komprehensif atas berkas tugas terstruktur Pembelajaran Mesin **Pertemuan 01 sampai dengan Pertemuan 10** (`241730056_Sayyid_Nur_Sabiq`), mencakup verifikasi kesesuaian substansi jawaban terhadap berkas panduan instruksi dosen (**`04_TUGAS_P01` s.d. `04_TUGAS_P10`**) serta pengujian teknis eksekusi kode (*Run All verification*).

### Kesimpulan Utama:
1. **Status Kesesuaian Substansi**: **100% SUDAH SESUAI & LENGKAP**. Seluruh tugas telah memenuhi kriteria pada *Langkah Kerja Wajib*, menyajikan *Seluruh Bukti yang Harus Tampak*, serta menerapkan standar kepatuhan anti-kebocoran data (*data leakage prevention*) dan integritas evaluasi secara ketat.
2. **Status Eksekusi Teknis (*Run All*)**: **ZERO PROBLEM (100% PASS)**. Seluruh notebook (Tugas 1 s.d. 10) telah diuji eksekusi secara berurutan langsung dari disk dan berhasil berjalan tanpa satu pun error (*0 failed cells*).

---

## 2. Investigasi Masalah Teknis & Solusi yang Diterapkan

Sebelumnya, saat notebook dijalankan menggunakan tombol *Run All*, terjadi kegagalan eksekusi. Berikut adalah akar penyebab dan solusi permanen yang telah diterapkan:

| No | Masalah Teknis | Akar Masalah | Solusi & Status Perbaikan |
|---|---|---|---|
| **1** | **Dataset Tidak Terbaca (`FileNotFoundError`)** | Kode awal memuat path `'data/Telco-Customer-Churn.csv'` atau `'../data/...'`. Padahal, nama folder lokal di tiap tugas adalah `001_dataset` dan di root adalah `dataset`. Folder bernama `data` tidak pernah ada. | **Selesai.** Menerapkan algoritma pencarian multi-kandidat adaptif di seluruh notebook (`candidate_paths`) sehingga dataset otomatis terdeteksi dari direktori mana pun notebook dijalankan. |
| **2** | **Crash Penyimpanan Hasil di Tugas 8, 9, 10** | Kode menyimpan ke `'002_eksperimen_dan_tabel/'` dan `'003_visualisasi_dan_flowchart/'`, sedangkan folder fisik bernama `'002_hasil_dan_tabel'` dan `'003_visualisasi'`. | **Selesai.** Menyelaraskan seluruh target path penyimpanan ke folder fisik dan menambahkan `os.makedirs(..., exist_ok=True)` sebelum file ditulis. |
| **3** | **Bug Objek Model di Tugas 9 Cell 13** | Objek `estimator = LogisticRegression(...)` dipakai bersama oleh `pipeline_tanpa_pca` dan `pipeline_dengan_pca`. Fitting pipeline kedua menimpa bobot model pertama menjadi 15 fitur PCA, sehingga saat `pipeline_tanpa_pca.predict` dipanggil memicu `ValueError: X has 30 features, but LogisticRegression is expecting 15 features`. | **Selesai.** Memisahkan inisialisasi instance `LogisticRegression` secara independen pada masing-masing pipeline sehingga evaluasi fitur penuh dan PCA berjalan akurat. |
| **4** | **Log Error Tersimpan di Tugas 1** | Cell 14 Tugas 1 menyimpan pesan error `FileNotFoundError` dari percobaan running sebelumnya. | **Selesai.** Output error lama telah dibersihkan sehingga notebook bersih (*clean state*). |

---

## 3. Matriks Hasil Pengujian Running All (Tugas 1 s.d. 10)

Seluruh file notebook diuji eksekusi dari cell pertama hingga cell terakhir:

| Tugas | Nama File Notebook | Total Cells | Status Uji | Waktu Eksekusi |
| :---: | :--- | :---: | :---: | :---: |
| **P01** | `241730056_Sayyid_Nur_Sabiq_Tugas_P01.ipynb` | 33 cells | **PASSED (100%)** | ~3.0 detik |
| **P02** | `241730056_Sayyid_Nur_Sabiq_Tugas_P02.ipynb` | 32 cells | **PASSED (100%)** | ~0.9 detik |
| **P03** | `241730056_Sayyid_Nur_Sabiq_Tugas_P03.ipynb` | 29 cells | **PASSED (100%)** | ~1.8 detik |
| **P04** | `241730056_Sayyid_Nur_Sabiq_Tugas_P04.ipynb` | 27 cells | **PASSED (100%)** | ~0.3 detik |
| **P05** | `241730056_Sayyid_Nur_Sabiq_Tugas_P05.ipynb` | 26 cells | **PASSED (100%)** | ~0.2 detik |
| **P06** | `241730056_Sayyid_Nur_Sabiq_Tugas_P06.ipynb` | 26 cells | **PASSED (100%)** | ~0.7 detik |
| **P07** | `241730056_Sayyid_Nur_Sabiq_Tugas_P07.ipynb` | 27 cells | **PASSED (100%)** | ~5.4 detik |
| **P08** | `241730056_Sayyid_Nur_Sabiq_UTS_Pembelajaran_Mesin.ipynb` | 33 cells | **PASSED (100%)** | ~3.3 detik |
| **P09** | `241730056_Sayyid_Nur_Sabiq_Tugas_P09.ipynb` | 32 cells | **PASSED (100%)** | ~3.4 detik |
| **P10** | `241730056_Sayyid_Nur_Sabiq_Tugas_P10.ipynb` | 32 cells | **PASSED (100%)** | ~9.6 detik |

---

## 4. Analisis Kesesuaian Rinci per Tugas (Pertemuan 01 s.d. 10)

Berikut adalah komparasi terperinci antara tuntutan instruksi dosen (`04_TUGAS_Pxx`) dan realisasi jawaban mahasiswa:

### Pertemuan 01: Problem Framing dan Rancangan Proyek ML
* **Tuntutan Instruksi (`04_TUGAS_P01`)**:
  - *Langkah Kerja*: Problem framing spesifik keputusan bisnis, unit analisis, target keluaran, waktu prediksi, baseline non-ML, dua metrik evaluasi, analisis risiko kegagalan.
  - *Bukti Wajib*: Canvas terisi, baseline masuk akal, tabel risiko, diagram alur data-ke-keputusan.
* **Analisis Kesesuaian Jawaban**:
  - **Sangat Sesuai.** Mengisi *Problem Framing Canvas* di dictionary `framing`. Unit analisis didefinisikan per akun pelanggan aktif pada akhir siklus tagihan bulanan.
  - Menguji **dua baseline empiris**: (1) *Majority Class* (Dummy "No") dan (2) *Heuristik CRM* (Kontrak *Month-to-month* & *tenure* $\le 12$ bulan), lengkap dengan tabel metrik (Accuracy, Recall, Precision, F1, Confusion Matrix).
  - Menyajikan tabel analisis risiko kegagalan prediksi (*False Positive* = pemborosan insentif promo retensi; *False Negative* = kehilangan pelanggan bernilai tinggi) dan diagram visual alur kerja data-ke-keputusan.

### Pertemuan 02: Paradigma Pembelajaran, Representasi Data, dan Baseline
* **Tuntutan Instruksi (`04_TUGAS_P02`)**:
  - *Langkah Kerja*: Jelaskan sumber data dan lisensi, kamus data lengkap, pemisahan variabel fitur masukan dan target keluaran Churn, justifikasi paradigma supervised learning, komparasi baseline vs model, diagnosis awal under/overfitting.
  - *Bukti Wajib*: Sumber data, kamus data, dimensi matriks fitur dan vektor target, hasil baseline, tabel train-vs-validasi.
* **Analisis Kesesuaian Jawaban**:
  - **Sangat Sesuai.** Menyebutkan sumber dataset terbuka IBM Cognos Analytics / Kaggle.
  - Menyusun tabel kamus data komprehensif untuk seluruh 21 variabel (tipe data, peran variabel, kardinalitas/rentang nilai).
  - Memisahkan matriks fitur (7.043 baris x 19 kolom) dan target status Churn (7.043 baris) dengan benar serta menerapkan *Stratified Train-Test Split* (80:20) untuk menjaga rasio churn 26.54%.
  - Menyertakan tabel komparasi train vs validasi dan kurva visual diagnosis bias-variance.

### Pertemuan 03: Audit Dataset dan Preprocessing yang Aman
* **Tuntutan Instruksi (`04_TUGAS_P03`)**:
  - *Langkah Kerja*: Audit kualitas data (missing value, tipe data, anomali), split terstratifikasi sebelum transformasi, pembentukan `ColumnTransformer` di dalam `Pipeline`, checklist pencegahan kebocoran data (*data leakage*).
  - *Bukti Wajib*: Shape dan tipe data, audit missing/duplikat, pipeline preprocessing, checklist leakage.
* **Analisis Kesesuaian Jawaban**:
  - **Sangat Sesuai.** Menemukan 11 nilai spasi kosong (`' '`) pada kolom `TotalCharges`, mengonversinya ke numerik, dan mengimputasi nilai median.
  - Membangun `ColumnTransformer` (`SimpleImputer(strategy='median')` untuk 4 fitur numerik dan `OneHotEncoder(drop='first')` untuk 15 fitur kategorikal) di dalam `Pipeline`.
  - Menyajikan tabel checklist 5 dimensi kepatuhan anti-leakage yang membuktikan parameter transformer hanya dipelajari dari data latih ($5634$ baris) dan tidak bocor ke data uji ($1409$ baris).

### Pertemuan 04: Regresi Linear, Regularisasi, dan Analisis Residual
* **Tuntutan Instruksi (`04_TUGAS_P04`)**:
  - *Langkah Kerja*: Formulasi kasus regresi, implementasi baseline regresi sederhana, pemodelan regresi linear teregularisasi (Ridge/Lasso), tabel perbandingan metrik (MAE, RMSE, $R^2$), analisis residual, interpretasi koefisien yang hati-hati.
  - *Bukti Wajib*: Baseline, tabel metrik, plot aktual-vs-prediksi, plot residual, interpretasi koefisien.
* **Analisis Kesesuaian Jawaban**:
  - **Sangat Sesuai.** Memodelkan target kontinu `MonthlyCharges` (Tagihan Bulanan).
  - Baseline dihitung dengan `DummyRegressor(strategy='mean')`. Model utama mencakup Linear Regression biasa, Ridge ($\alpha=1.0$), dan Lasso ($\alpha=0.1$) dengan pipeline `StandardScaler`.
  - Menghasilkan scatter plot aktual vs prediksi dan plot residual yang membuktikan sisaan terdistribusi acak di sekitar sumbu nol (homoskedastis).
  - Menginterpretasikan top 10 koefisien terbesar (fitur fiber optic, streaming) dengan peringatan metodologis bahwa relasi regresi tidak serta-merta mencerminkan hubungan kausalitas.

### Pertemuan 05: Evaluasi Regresi dan Analisis Galat per Segmen
* **Tuntutan Instruksi (`04_TUGAS_P05`)**:
  - *Langkah Kerja*: Pelaporan metrik evaluasi regresi, breakdown galat prediksi per sub-kelompok/segmen data, diagnosis heteroskedastisitas, interpretasi dampak operasional bisnis.
  - *Bukti Wajib*: Tabel metrik regresi, evaluasi per segmen, visualisasi residual per kelompok, narasi dampak manajerial.
* **Analisis Kesesuaian Jawaban**:
  - **Sangat Sesuai.** Memecah residual prediksi `MonthlyCharges` ke segmen demografi dan layanan (Senior Citizen, jenis Internet Service, tipe kontrak).
  - Menyajikan tabel evaluasi segmen (jumlah sampel $N$, MAE, RMSE, Mean Error) yang menunjukkan segmen layanan internet fiber optic memiliki variasi galat lebih lebar.
  - Menyertakan visualisasi boxplot residual per kategori dan merumuskan rekomendasi operasional penagihan.

### Pertemuan 06: Perbandingan KNN dan Decision Tree untuk Klasifikasi
* **Tuntutan Instruksi (`04_TUGAS_P06`)**:
  - *Langkah Kerja*: Baseline klasifikasi, komparasi model non-parametrik (KNN vs Decision Tree), metrik komprehensif data tidak seimbang (Precision, Recall, F1, ROC-AUC), visualisasi pohon/boundary, analisis batasan model.
  - *Bukti Wajib*: Baseline, tabel hasil komparasi, confusion matrix, plot pohon keputusan, analisis trade-off.
* **Analisis Kesesuaian Jawaban**:
  - **Sangat Sesuai.** Membandingkan `DummyClassifier` melawan KNN ($k=5, 11, 21$) dan Decision Tree (`max_depth=3, 5`).
  - Melaporkan tabel evaluasi lengkap pada partisi test terkunci ($N=1.409$).
  - Menggambar diagram pohon keputusan (`plot_tree`) yang memperlihatkan aturan split transparan pada fitur `Contract` dan `InternetService`.
  - Menjelaskan trade-off komputasi KNN (beban komputasi saat inferensi) vs kemudahan audit Decision Tree di lingkungan perbankan/telekomunikasi.

### Pertemuan 07: Segmentasi dengan K-Means dan Profil Cluster
* **Tuntutan Instruksi (`04_TUGAS_P07`)**:
  - *Langkah Kerja*: Segmentasi tanpa label (unsupervised), standarisasi fitur, pemilihan nilai $k$ berbasis bukti objektif (*Elbow Method* & *Silhouette Score*), profil klaster pada skala asli, uji stabilitas partisi.
  - *Bukti Wajib*: Justifikasi fitur, grafik evaluasi $k$, tabel profil cluster, uji stabilitas (ARI / inersia), rekomendasi program bisnis per klaster.
* **Analisis Kesesuaian Jawaban**:
  - **Sangat Sesuai.** Menggunakan 3 variabel perilaku pelanggan: `tenure`, `MonthlyCharges`, dan `TotalCharges` yang distandarisasi dengan `StandardScaler`.
  - Menguji rentang $k=2$ s.d. $k=6$ dengan grafik *Elbow Method* dan *Silhouette Score*, memilih $k=3$ berdasarkan justifikasi empiris dan kemudahan eksekusi CRM.
  - Menguji stabilitas pengelompokan menggunakan *Adjusted Rand Index* (ARI) antara dua seed inisialisasi berbeda (SEED=42 vs SEED=123), menghasilkan skor 0.9991 (klaster terbukti stabil).
  - Menyajikan profil persona klaster pada skala nilai asli: Klaster Pelanggan Baru Berisiko, Pelanggan Loyal Premium, dan Pelanggan Hemat Layanan Dasar.

### Pertemuan 08: Ujian Tengah Semester (UTS) — Audit Alur Kerja ML
* **Tuntutan Instruksi (`04_TUGAS_P08`)**:
  - *Langkah Kerja*: Proyek end-to-end terintegrasi (problem framing, audit kualitas data, split data aman, seleksi kandidat model via cross-validation, evaluasi final satu kali pada test lockbox, confusion matrix, analisis galat, refleksi etika).
  - *Bukti Wajib*: Seluruh keputusan analisis, kode berjalan, baseline, tabel metrik test final, ROC curve, confusion matrix, refleksi integritas.
* **Analisis Kesesuaian Jawaban**:
  - **Sangat Sesuai.** Mengintegrasikan materi P01–P07 secara utuh. Data uji (20% = 1.409 baris) diisolasi sebagai *test lockbox* dan tidak disentuh selama tuning.
  - Melakukan seleksi model menggunakan 5-Fold Stratified Cross-Validation pada data latih (80% = 5.634 baris), memilih Logistic Regression dengan `class_weight='balanced'`.
  - Menghasilkan kurva ROC ($AUC = 0.844$) dan matriks konfusi pada data uji final, dilengkapi perhitungan dampak finansial retensi dan audit bias kelompok rentan (Senior Citizen).

### Pertemuan 09: PCA, Variansi Terjelaskan, dan Dampaknya pada Model
* **Tuntutan Instruksi (`04_TUGAS_P09`)**:
  - *Langkah Kerja*: Penskalaan dan PCA di dalam pipeline, pemilihan jumlah komponen berbasis variansi kumulatif, interpretasi bobot loading komponen utama, perbandingan model dengan vs tanpa PCA, analisis trade-off kompresi vs interpretabilitas.
  - *Bukti Wajib*: Scree plot, kurva variansi kumulatif, jumlah komponen terpilih, matriks loading fitur, skor validasi/test, waktu komputasi, kesimpulan manajerial.
* **Analisis Kesesuaian Jawaban**:
  - **Sangat Sesuai.** Penskalaan dan PCA diintegrasikan di dalam `Pipeline` sehingga hanya belajar dari fold latih.
  - Memilih target 90% variansi kumulatif yang berhasil memangkas 30 fitur asli menjadi **15 komponen utama** (kompresi 50%) dengan variansi aktual **91.82%**.
  - Menyajikan scree plot, proyeksi visual 2D (PC1 vs PC2), serta tabel matriks loading PC1–PC3 untuk melacak variabel yang paling dominan.
  - Membandingkan kinerja model klasifikasi tanpa PCA (F1 = 0.6134) vs dengan PCA (F1 = 0.6067), disertai analisis trade-off antara efisiensi komputasi vs hilangnya interpretabilitas langsung per fitur.

### Pertemuan 10: Strategi Validasi dan Diagnosis Generalisasi
* **Tuntutan Instruksi (`04_TUGAS_P10`)**:
  - *Langkah Kerja*: Peta struktur data, justifikasi pemilihan splitter validasi, implementasi pipeline anti-kebocoran, pelaporan skor lengkap per-fold (bukan hanya rata-rata), kurva pembelajaran (*learning curve*) untuk diagnosis bias vs varians, evaluasi akhir satu kali pada test lockbox.
  - *Bukti Wajib*: Analisis struktur data, splitter validasi, skor semua fold, sebaran skor (mean ± std), learning curve diagnosis, aturan test final.
* **Analisis Kesesuaian Jawaban**:
  - **Sangat Sesuai.** Mengidentifikasi struktur data tabular independen dengan target tidak seimbang (26.54% Churn). Menjustifikasi pemilihan `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` dan menolak GroupKFold/TimeSeriesSplit karena ketiadaan ketergantungan kelompok/waktu.
  - Menyajikan tabel skor individual lengkap per fold (Fold 1 s.d. Fold 5) beserta nilai rata-rata dan deviasi standarnya ($\text{Mean} \pm \text{Std} = 0.6134 \pm 0.012$), membuktikan model sangat konsisten lintas lipatan data.
  - Menghasilkan visualisasi diagram skema validasi, sebaran boxplot antar-fold, dan grafik *Learning Curve* pada rentang data 20%–100%. Jarak sempit antara kurva train dan validasi mendiagnosis bahwa model memiliki bias terkelola dan varians rendah (*low variance*).
  - Melakukan evaluasi akhir satu kali pada partisi test independen terkunci ($N=1.409$).

---

## 5. Lokasi Berkas & Panduan Eksekusi

Laporan ini juga telah disimpan langsung di direktori kerja Anda pada lokasi berikut:
1. `Tugas Pa Tabrani- final sabiq/Tugas Pa Tabrani/LAPORAN_EVALUASI_DAN_KESESUAIAN_TUGAS_1-10_SAYYID_NUR_SABIQ.md`
2. `Tugas Pa Tabrani-20261112T182824Z-1-001/Tugas Pa Tabrani/LAPORAN_EVALUASI_DAN_KESESUAIAN_TUGAS_1-10_SAYYID_NUR_SABIQ.md`

### Cara Eksekusi Mandiri:
Anda dapat membuka folder tugas mana pun di **Jupyter Notebook**, **JupyterLab**, atau **Visual Studio Code**, kemudian memilih menu **Run &rarr; Run All Cells**. Seluruh cell dari awal hingga akhir dijamin berjalan lancar, menghasilkan seluruh visualisasi dan tabel secara otomatis tanpa error.

