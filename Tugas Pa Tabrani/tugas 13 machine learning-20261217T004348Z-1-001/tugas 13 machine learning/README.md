# Pertemuan 13 — MLP versus Baseline Klasik dan Diagnosis Overfitting

## Identitas mahasiswa

| Keterangan | Isi |
|---|---|
| Nama | Sayyid Nur Sabiq |
| NIM | 241730056 |
| Kelas | 5 INF B |
| Mata kuliah | Machine Learning |
| Dosen pengampu | Ahmad Tabrani |
| Topik proyek UAS | Klasifikasi Customer Churn |

## 1. Deskripsi proyek

Tugas ini mengevaluasi kelayakan Multilayer Perceptron (MLP) sebagai model klasifikasi churn pelanggan telekomunikasi. MLP sederhana dibandingkan dengan model klasik menggunakan pembagian data dan metrik evaluasi yang sama. Analisis mencakup kurva pelatihan, stabilitas antar-random seed, kapasitas model, learning rate, early stopping, waktu komputasi, interpretabilitas, dan kesalahan prediksi. Hasil eksperimen digunakan untuk menentukan posisi MLP dalam artikel UAS.

Notebook utama mengikuti 17 bagian template asli dosen, memuat jawaban latihan analitis, dan terdiri atas 55 sel (36 Markdown dan 19 kode). Instruksi asli dipertahankan dengan status checklist disesuaikan berdasarkan bukti pengerjaan dan verifikasi mahasiswa.

## 2. Struktur berkas

Susunan berikut merupakan struktur yang disarankan setelah folder tabel, visualisasi, dan paper pendukung ditambahkan.

```text
P13_Ringkas_Run_All/
├── README.md
├── 241730056_Sayyid_Nur_Sabiq_P13_TugasML.ipynb
├── LISENSI_DAN_SUMBER_DATASET.md
├── 001_dataset/
│   └── Telco-Customer-Churn.csv
├── 002_hasil_dan_tabel/           # Salinan 14 tabel CSV
├── 003_visualisasi/              # Salinan 5 grafik PNG
└── luaran/                       # Direktori ekspor otomatis notebook
    ├── ...                       # 14 CSV dan 5 PNG
    ├── 06_keputusan_kelayakan_mlp_artikel_uas.md
    └── 06_keputusan_kelayakan_mlp_artikel_uas.docx
```

Folder `002_hasil_dan_tabel` dan `003_visualisasi` berfungsi sebagai salinan hasil yang terorganisasi. Folder `luaran` tetap dipertahankan karena menjadi direktori ekspor dalam kode notebook. Dokumen DOCX merupakan paper pendukung yang disusun terpisah, bukan berkas yang dihasilkan otomatis oleh notebook. README tambahan pada masing-masing folder tidak wajib jika README utama ini sudah digunakan.

## 3. Dataset dan pembagian data

| Aspek | Keterangan |
|---|---|
| Dataset | Telco Customer Churn (sampel IBM) |
| Unit analisis | Satu akun pelanggan |
| Ukuran | 7.043 baris × 21 kolom |
| Fitur masukan | 19 fitur (4 numerik dan 15 kategorikal) |
| Target | `Churn` (Yes = 1, No = 0) |
| Distribusi target | 1.869 churn dan 5.174 tidak churn |
| Data pengembangan | 5.634 akun (80%) |
| Holdout historis | 1.409 akun (20%) |
| Pembagian data | Stratified split, seed 42 |
| Validasi utama | Stratified 5-fold CV pada data pengembangan |

`customerID` dan target dikeluarkan dari fitur masukan. Sebelas nilai kosong `TotalCharges` dikonversi menjadi NaN lalu diimputasi melalui pipeline. Berkas sumber tidak diubah pada eksekusi acuan yang menggunakan CSV lokal.

## 4. Metode dan konfigurasi MLP

Preprocessing menggunakan `ColumnTransformer` di dalam `Pipeline`. Fitur numerik melalui imputasi median dan `StandardScaler`, sedangkan fitur kategorikal melalui imputasi modus dan `OneHotEncoder` dengan `handle_unknown="ignore"`. Preprocessing dipelajari ulang pada data latih setiap fold.

| Parameter | Nilai |
|---|---|
| Hidden layer | `(32,)` — satu lapisan tersembunyi |
| Aktivasi | ReLU |
| Solver | Adam |
| Learning rate awal | 0,001 |
| Regularisasi L2 (alpha) | 0,001 |
| Batch size | 64 |
| Maksimum epoch | 300 |
| Early stopping | Aktif |
| Validation fraction | 0,15 |
| Patience (`n_iter_no_change`) | 15 |
| Random seed | 42, 7, 123, 2024, 2026 |

Model pembanding adalah Dummy Classifier, Logistic Regression, Decision Tree (maksimum kedalaman 5), dan Gradient Boosting referensi P12. ROC-AUC merupakan metrik utama; Average Precision (dilabeli PR-AUC dalam tabel notebook), F1, recall, Brier score, serta log-loss melengkapi evaluasi. Skor validasi internal early stopping adalah accuracy, bukan ROC-AUC CV.

## 5. Hasil eksperimen acuan

Angka berikut berasal dari notebook final 55 sel beserta CSV hasil eksekusi lokal yang menyertainya.

| Model | ROC-AUC CV | Median waktu 5-fold CV (detik) |
|---|---:|---:|
| Dummy Classifier | 0,5000 | — |
| Logistic Regression | 0,8461 | 0,38 |
| Decision Tree | 0,8293 | 0,32 |
| MLPClassifier | 0,8431 | 2,53 |
| Gradient Boosting (P12) | 0,8495 | 2,27 |

MLP utama memperoleh rata-rata train ROC-AUC 0,8543 dengan rata-rata selisih train–validasi 0,0112. ROC-AUC validasi antar-seed berada pada rentang 0,8398–0,8454. Tidak ditemukan indikasi overfitting berat pada konfigurasi utama yang diuji. Pada seed 42, gap tanpa early stopping meningkat menjadi 0,0848 dari 0,0119 pada konfigurasi utama. Combined stress test menghasilkan gap 0,2169; karena beberapa pengaturan berubah sekaligus, hasil ini tidak mengisolasi pengaruh satu faktor saja.

### 5.1. Tabel hasil (`002_hasil_dan_tabel`)

| Berkas | Isi |
|---|---|
| `00_audit_kualitas_dataset.csv` | Audit tipe data, missing value, dan nilai unik |
| `01_hasil_mlp_multi_seed.csv` | Hasil pelatihan lima seed |
| `01b_ringkasan_statistik_5seed_mlp.csv` | Statistik stabilitas antar-seed |
| `02a_eksperimen_kapasitas_terkontrol.csv` | Pengujian kapasitas neuron |
| `02b_eksperimen_early_stopping_terkontrol.csv` | Pengaruh early stopping |
| `02c_eksperimen_learning_rate_terkontrol.csv` | Pengujian learning rate |
| `02d_diagnosis_overfitting_terpadu.csv` | Diagnosis overfitting dan konvergensi |
| `03_perbandingan_cv_dan_stabilitas_model.csv` | Perbandingan model pada CV |
| `04_evaluasi_holdout_historis_p13.csv` | Evaluasi deskriptif holdout |
| `05_bootstrap_ci_holdout_p13.csv` | Interval bootstrap selisih performa |
| `05b_matriks_waktu_stabilitas_interpretabilitas.csv` | Matriks pertimbangan model |
| `05c_benchmark_waktu_komputasi_3run.csv` | Benchmark tiga pengulangan |
| `07_analisis_kesalahan_p13.csv` | Analisis kesalahan dan usulan pengujian |
| `08_perbandingan_recall_segmen.csv` | Recall antarmodel pada segmen pelanggan |

### 5.2. Visualisasi (`003_visualisasi`)

| Berkas | Isi |
|---|---|
| `01_kurva_training_loss_dan_validation_score_mlp.png` | Kurva loss dan accuracy validasi internal lima seed |
| `02_eksperimen_kapasitas_dan_early_stopping.png` | Pengaruh kapasitas model dan early stopping |
| `03_eksperimen_learning_rate_mlp.png` | Dampak perubahan learning rate |
| `04_perbandingan_model_holdout_historis_dan_roc.png` | Performa dan kurva ROC pada holdout historis |
| `05_stabilitas_antar_seed_dan_waktu_komputasi.png` | Stabilitas dan efisiensi komputasi |

## 6. Keputusan kelayakan untuk artikel UAS

MLP layak dipertahankan sebagai model pembanding jaringan saraf, tetapi konfigurasi 32 neuron yang diuji belum direkomendasikan sebagai model utama. Logistic Regression memberikan ROC-AUC sedikit lebih tinggi dengan waktu pelatihan CV lebih rendah dan interpretabilitas lebih baik. Gradient Boosting memberi ROC-AUC tertinggi pada konfigurasi yang diuji, tetapi tuning P12 dan P13 tidak sepenuhnya setara.

Keputusan didasarkan terutama pada CV data pengembangan, efisiensi, dan interpretabilitas. Holdout historis hanya menjadi bukti pendukung, bukan pengujian independen baru. Ringkasan lengkap tersedia dalam `luaran/06_keputusan_kelayakan_mlp_artikel_uas.md` dan paper DOCX dengan nama yang sama.

## 7. Cara menjalankan notebook

### Lingkungan eksekusi acuan

| Komponen | Versi |
|---|---|
| Python | 3.13.5 |
| NumPy | 2.3.5 |
| Pandas | 2.2.3 |
| Scikit-learn | 1.8.0 |
| Matplotlib | 3.10.8 |
| Seaborn | 0.13.2 |

Untuk lingkungan lokal, instal dependensi apabila belum tersedia:

```bash
python -m pip install jupyter numpy==2.3.5 pandas==2.2.3 scikit-learn==1.8.0 matplotlib==3.10.8 seaborn==0.13.2 threadpoolctl
```

1. Ekstrak paket proyek dengan struktur folder tetap utuh.
2. Jalankan Jupyter dari direktori yang berisi notebook (`jupyter notebook`), atau buka notebook di Google Colab.
3. Pastikan direktori kerja runtime berisi `001_dataset/Telco-Customer-Churn.csv`. Pada Colab, unggah atau mount folder proyek dan arahkan direktori kerja ke folder tersebut. Notebook memiliki fallback ke CSV GitHub IBM apabila file lokal tidak tersedia.
4. Gunakan Restart Kernel/Session and Run All agar seluruh sel dijalankan berurutan dari kondisi bersih.
5. Periksa hasil audit data, tabel, grafik, serta status eksekusi. Simpan notebook beserta output.

Eksekusi acuan telah menghasilkan output 19 sel kode tanpa error yang menghentikan eksekusi. Waktu komputasi dapat berubah menurut perangkat dan runtime. Jika menggunakan run baru sebagai acuan, selaraskan salinan CSV/PNG di `002_hasil_dan_tabel` dan `003_visualisasi`, paper DOCX, serta ringkasan hasil dalam README ini dengan ekspor terbaru di `luaran/`. Jangan mencampur benchmark dari run yang berbeda.

## 8. Batasan penelitian dan pencegahan leakage

- Target dan ID tidak menjadi fitur; indeks train, validation, dan holdout diperiksa agar tidak tumpang tindih. Imputasi, scaling, dan encoding berada di pipeline sehingga outer validation dan holdout tidak digunakan untuk fitting preprocessing.
- Pada early stopping bawaan MLPClassifier, preprocessing telah di-fit pada data latih luar sebelum pemisahan validasi internal. Kurva internal tidak dianggap sebagai evaluasi independen; evaluasi utama menggunakan outer CV.
- Dataset merupakan snapshot tanpa timestamp memadai untuk membuktikan validitas temporal. Profil fitur identik antarpelanggan juga dapat muncul di partisi berbeda.
- Holdout sudah pernah digunakan pada pertemuan sebelumnya. Skor dan interval bootstrap tidak membuktikan performa pada sampel independen baru.
- Gap kecil pada MLP utama menunjukkan pengendalian overfitting pada eksperimen ini, bukan jaminan bebas overfitting maupun leakage pada semua kondisi.

## 9. Sumber data, referensi, dan integritas akademik

- IBM Cognos Analytics: https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn
- Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- Repositori IBM: https://github.com/IBM/telco-customer-churn-on-icp4d
- Dokumentasi MLPClassifier: https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html

Referensi teori meliputi Rumelhart, Hinton, dan Williams (1986), Kingma dan Ba (2015), Goodfellow, Bengio, dan Courville (2016), serta Grinsztajn, Oyallon, dan Varoquaux (2022). Daftar referensi lengkap dan dokumentasi penggunaan AI terdapat pada notebook.

Keterangan hak cipta data pada Kaggle adalah **Data files © Original Authors**. Lisensi repositori kode tidak otomatis berlaku terhadap CSV. Izin penggunaan dan redistribusi publik dataset belum terkonfirmasi; periksa `LISENSI_DAN_SUMBER_DATASET.md` sebelum publikasi atau distribusi publik.

ChatGPT dan Antigravity digunakan untuk membantu implementasi, debugging, analisis, audit, dan penyuntingan. Mahasiswa tetap bertanggung jawab memeriksa hasil, memahami kode dan klaim, serta mengikuti aturan integritas akademik dosen. Modul asli Pertemuan 13 belum diperiksa dalam penyusunan materi ini; mahasiswa perlu mempelajarinya secara mandiri.

## 10. Pengumpulan

Berkas utama yang dikumpulkan sesuai ketentuan dosen adalah:

`241730056_Sayyid_Nur_Sabiq_P13_TugasML.ipynb`

Pastikan identitas, kesesuaian dataset proyek UAS, seluruh output, serta checklist asli dalam notebook telah diperiksa. File pendukung melengkapi dokumentasi dan reproduksibilitas; pengumpulan tambahan mengikuti ketentuan dosen. Checklist pemahaman setiap baris kode dan setiap klaim hanya dicentang apabila mahasiswa benar-benar telah memahaminya.
