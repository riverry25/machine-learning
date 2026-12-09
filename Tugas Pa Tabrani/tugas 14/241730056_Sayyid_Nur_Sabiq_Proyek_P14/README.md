# Klasifikasi Status *Telco Customer Churn* Berbasis Dataset *Snapshot* (Proyek End-to-End Pertemuan 14)

## 1. Nama Proyek
**Evaluasi Reproducible Klasifikasi Status *Telco Customer Churn* dengan Nested Cross-Validation, Seleksi Threshold Biaya Asimetris, dan Audit Kesalahan Subgrup**  
- **Mahasiswa:** Sayyid Nur Sabiq (`NIM: 241730056`, Kelas `5 INF B`)  
- **Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*) — Dosen: Ahmad Tabrani

## 2. Deskripsi
Proyek UAS Pertemuan 14 ini mengintegrasikan perumusan masalah, audit kualitas data, *pipeline preprocessing* bebas *data leakage*, baseline dan perbandingan empat algoritma klasifikasi melalui **Nested Cross-Validation**, seleksi threshold tanpa kebocoran data, audit subgrup dan kasus kesalahan konkret, *evidence chain*, *Model Card*, pengujian otomatis `pytest`, serta draf bagian **Metode** dan **Hasil** artikel ilmiah.

## 3. Tujuan
1. Membangun proyek pembelajaran mesin *end-to-end* yang dapat dijalankan ulang dari awal pada lingkungan bersih tanpa *hidden state*.
2. Mengevaluasi kelayakan algoritma tabular (`LogisticRegression`, `DecisionTreeClassifier`, `MLPClassifier`, `GradientBoostingClassifier`) melawan baseline `DummyClassifier` secara adil menggunakan **Nested CV (`5 outer × 3 inner`)** dengan anggaran tuning setara (`12` kandidat per model aktif).
3. Mengukur dampak seleksi *threshold* berbasis prediksi OOF *outer-training* di bawah asumsi simulasi biaya (`FP = $20`, `FN = $120`) dan batas kapasitas CRM `<= 40%`.
4. Melaporkan temuan secara transparan termasuk hasil negatif, keterbatasan sifat data *snapshot*, serta kesenjangan performa antar-subgrup.

## 4. Pertanyaan Penelitian
1. Bagaimana perbandingan diskriminasi, kualitas probabilitas mentah, dan efisiensi waktu komputasi keempat model terhadap baseline di bawah *Nested Cross-Validation* beranggaran *tuning* setara?
2. Seberapa besar pergeseran biaya simulasi operasional yang dihasilkan seleksi *threshold* berbasis OOF *outer-training* (kendala CRM `<= 40%`) dibandingkan ambang bawaan `t = 0,50`?
3. Pada subgrup pelanggan apa model utama mengalami kegagalan deteksi atau disparitas *false alarm* paling mencolok?

## 5. Struktur Folder
```text
241730056_Sayyid_Nur_Sabiq_Proyek_P14/
├── 241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb   # Notebook final tersinkronisasi (format nama dosen)
├── README.md                                      # Panduan lengkap proyek (berkas ini)
├── requirements.txt                               # Versi pustaka teruji (pip)
├── environment.yml                                # Spesifikasi environment Conda/Pip
├── .gitignore
├── AUDIT_REPORT.md                                # Hasil audit awal (A01-A22) & tindak lanjut
├── CHANGELOG.md                                   # Catatan perubahan v1 -> v2
├── DATA_PROVENANCE_DAN_LISENSI.md                 # Sumber resmi, checksum SHA-256, status lisensi
├── MODEL_CARD.md                                  # Model Card 9 bagian (A-I)
├── experiment_config.json                         # Konfigurasi eksperimen terkunci
├── experiment_log.json                            # Log aktual runtime, parameter, & warning
├── data/
│   ├── raw/Telco-Customer-Churn.csv               # Data mentah read-only (7.043 x 21)
│   ├── processed/                                 # data_dictionary.csv & split_manifest.json
│   └── README.md
├── notebooks/
│   ├── 00_Peta_Eksplorasi_P01_P13.md              # Riwayat P01-P13
│   ├── 01_exploratory_data_analysis.ipynb         # Notebook EDA & audit kualitas data
│   └── 02_final_end_to_end.ipynb                  # Notebook eksperimen akhir 22 bagian
├── src/                                           # Kode modular Python ber-type-hint & docstring
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── churn_pipeline.py
│   ├── nested_cv.py
│   ├── threshold_analysis.py
│   ├── error_analysis.py
│   ├── evaluation.py
│   ├── visualization.py
│   └── run_end_to_end.py                          # Single entry point CLI
├── tests/                                         # Pengujian otomatis pytest (10 tes)
│   ├── test_data_validation.py
│   ├── test_preprocessing.py
│   ├── test_pipeline.py
│   ├── test_evaluation.py
│   └── test_reproducibility.py
├── outputs/
│   ├── tables/                                    # Tabel audit, Nested CV, holdout, segmen, evidence_chain.csv
│   ├── figures/                                   # 10 gambar PNG (01..10)
│   ├── models/                                    # Pipeline terlatih (.pkl) pada X_dev
│   ├── predictions/                               # Prediksi probabilitas OOF & holdout historis (.csv)
│   └── logs/                                      # final_test_report.txt
├── article/
│   ├── metode.md                                  # Draf Metode artikel UAS
│   ├── hasil.md                                   # Draf Hasil artikel UAS
│   ├── references.bib                             # Referensi BibTeX terverifikasi
│   └── klaim_dan_bukti.md                         # Matriks klaim -> bukti
└── docs/
    ├── experiment_protocol.md
    ├── data_dictionary.md
    ├── reproducibility.md
    └── limitations.md
```

## 6. Dataset
- **Berkas:** `data/raw/Telco-Customer-Churn.csv` (`7.043` baris × `21` kolom).
- **Unit Analisis:** Satu akun pelanggan (`customerID`, dibuang sebelum pemodelan).
- **Target (`Churn`):** `1.869` `Yes` (`26,54%`) dan `5.174` `No` (`73,46%`).
- **Kualitas:** `11` nilai kosong pada `TotalCharges` (seluruhnya `tenure = 0`), `0` duplikasi penuh, `22` duplikasi fitur+label, `40` duplikasi profil fitur yang mencakup `18` profil berlabel konflik (`42` baris).
- **Status Lisensi:** Repositori kode IBM berlisensi Apache 2.0, namun **lisensi atau izin redistribusi dataset belum dapat diverifikasi secara independen**.

## 7. Cara Memperoleh Dataset
Unduh dari sumber resmi berikut (atau biarkan `load_raw_dataset()` mengunduh otomatis jika berkas lokal belum tersedia):
- GitHub IBM ICP4D: `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- Artikel IBM Community: `https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113`
- Kaggle: `https://www.kaggle.com/datasets/blastchar/telco-customer-churn`

Verifikasi integritas berkas hasil unduhan langsung dari GitHub IBM (`970.457` byte) dengan *checksum* `SHA-256`: `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91` (salinan kerja lokal Windows CRLF `977.501` byte ber-hash `88BE4B93FBE0CC83421AF1C503794C97C342ECA914C1576DB7C276E61D61358A`). Karena izin redistribusi dataset tersendiri belum diverifikasi secara independen, berkas CSV mentah tidak dibundel di dalam arsip `.zip` dan diunduh otomatis saat menjalankan `python src/run_end_to_end.py`. Detail lengkap ada di [DATA_PROVENANCE_DAN_LISENSI.md](DATA_PROVENANCE_DAN_LISENSI.md).

## 8. Data Dictionary
Daftar lengkap 21 kolom tersedia di [docs/data_dictionary.md](docs/data_dictionary.md) dan berkas otomatis [data/processed/data_dictionary.csv](data/processed/data_dictionary.csv).

## 9. Persyaratan Lingkungan
- **Versi Python Minimum Kompatibel:** Python `>= 3.10`
- **Lingkungan Pengujian Terverifikasi:** **Python `3.14.5`** dengan paket terkunci pada [requirements.txt](requirements.txt) (`numpy==2.4.4`, `pandas==3.0.6`, `scikit-learn==1.9.1`, `scipy==1.17.1`, `matplotlib==3.10.9`, `seaborn==0.13.2`, `pytest==9.2.0`, `nbformat==5.11.1`, `nbclient==0.11.0`, `ipykernel==7.4.0`).

## 10. Instalasi dan Urutan Eksekusi Awal
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_end_to_end.py
python -m pytest tests/ -v
```
*(Jalankan `python src/run_end_to_end.py` terlebih dahulu setelah mengekstrak ZIP agar `data/raw/Telco-Customer-Churn.csv` terunduh otomatis sebelum `pytest` dijalankan.)*

## 11. Konfigurasi
Seluruh parameter eksperimen (`SEED = 42`, `TEST_SIZE = 0.20`, `OUTER_FOLDS = 5`, `INNER_FOLDS = 3`, anggaran `12` kandidat/model, asumsi biaya `FP = $20`, `FN = $120`, kapasitas CRM `40%`) tersentralisasi di [src/config.py](src/config.py) dan diekspor ke [experiment_config.json](experiment_config.json).

## 12. Cara Menjalankan Eksperimen (*Single Entry Point*)
```bash
python src/run_end_to_end.py
```
Satu perintah ini menjalankan keseluruhan alur: audit data, *Nested Cross-Validation* (`5 × 3`), uji sensitivitas imputasi (`median` vs `0.0`), evaluasi *Historical Holdout* + *paired bootstrap*, seleksi *threshold* bebas *leakage*, audit subgrup + kasus konkret anonim, pembuatan `evidence_chain.csv`, ekspor model (`outputs/models/`), prediksi (`outputs/predictions/`), pembuatan **10 gambar PNG**, serta pembaruan `experiment_log.json`.

Untuk menjalankan pengujian otomatis:
```bash
python -m pytest tests/ -v
```

## 13. Cara Menjalankan Notebook
1. Buka Jupyter Lab / VS Code dengan direktori kerja di root `241730056_Sayyid_Nur_Sabiq_Proyek_P14/`.
2. Jalankan [notebooks/01_exploratory_data_analysis.ipynb](notebooks/01_exploratory_data_analysis.ipynb) untuk inspeksi data awal, lalu [notebooks/02_final_end_to_end.ipynb](notebooks/02_final_end_to_end.ipynb) (atau berkas tersinkronisasi [241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb](241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb)).
3. Pilih **Kernel → Restart Kernel and Run All Cells** (seluruh sel berdiri sendiri tanpa *hidden state*).

## 14. Cara Menghasilkan Tabel
Seluruh tabel CSV otomatis ditulis ulang ke `outputs/tables/` saat menjalankan `python src/run_end_to_end.py`:
- `00_data_audit.csv`, `01_nested_cv_comparison.csv`, `02_nested_cv_per_fold.csv`, `03_imputation_sensitivity.csv`, `04_historical_holdout_evaluation.csv`, `04b_historical_holdout_bootstrap.csv`, `05_threshold_operations_per_fold.csv`, `05b_threshold_operations_summary.csv`, `05c_threshold_sweep_oof.csv`, `06_subgroup_performance.csv`, `07_concrete_error_cases.csv`, dan `evidence_chain.csv`.

## 15. Cara Menghasilkan Grafik
Seluruh 10 grafik ilmiah otomatis disimpan ke `outputs/figures/` (180 DPI) oleh `python src/run_end_to_end.py`:
`01_target_distribution.png` hingga `10_error_analysis.png`.

## 16. Cara Membaca Hasil
- Utamakan [outputs/tables/01_nested_cv_comparison.csv](outputs/tables/01_nested_cv_comparison.csv) untuk membandingkan performa antar-algoritma (`ROC-AUC`, `PR-AUC`, `F1`, `Recall`, `Balanced Accuracy`, `Fit Time`).
- Periksa [outputs/tables/05b_threshold_operations_summary.csv](outputs/tables/05b_threshold_operations_summary.csv) untuk dampak asumsi simulasi biaya vs batas kapasitas `40%`.
- Periksa [outputs/tables/06_subgroup_performance.csv](outputs/tables/06_subgroup_performance.csv) & [outputs/tables/07_concrete_error_cases.csv](outputs/tables/07_concrete_error_cases.csv) untuk memahami titik kegagalan model.
- Rangkuman klaim beserta batasannya tersusun di [article/klaim_dan_bukti.md](article/klaim_dan_bukti.md).

## 17. Metodologi Validasi
Seluruh transformasi (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) berada di dalam `ColumnTransformer` dan `Pipeline`. Evaluasi utama memakai **5-fold Outer × 3-fold Inner Nested CV** pada `X_dev` (`5.634` baris). Partisi `X_test_final` (`1.409` baris) sudah pernah dilihat pada P11–P13 sehingga dipisahkan dan dilabeli jujur sebagai **Historical Holdout Evaluation**. Detail lengkap ada di [docs/experiment_protocol.md](docs/experiment_protocol.md).

## 18. Random Seed
Seluruh eksperimen mengunci **`SEED = 42`** untuk pembagian data 80/20, `StratifiedKFold` outer dan inner, estimator (`LogisticRegression`, `DecisionTreeClassifier`, `MLPClassifier`, `GradientBoostingClassifier`), serta `3.000` ulangan *paired bootstrap*.

## 19. Keterbatasan
Dataset bersifat *snapshot* (tanpa tanggal kejadian *churn*), selisih performa `GradientBoosting` (`ROC-AUC 0,8479`) vs `LogisticRegression` (`0,8463`) sangat tipis, segmen kontrak `Two year` mencatat `Recall 0,00%` (`n_churn = 39`), segmen `SeniorCitizen = 1` mengalami `FPR = 46,31%` vs `23,02%` non-senior, belum ada evaluasi eksternal maupun kalibrasi probabilitas eksplisit, serta status redistribusi dataset belum terverifikasi. Uraian lengkap tersedia di [docs/limitations.md](docs/limitations.md).

## 20. Model Card
Dokumentasi lengkap 9 bagian (*tujuan, data, pengguna, metode, performa, risiko/keadilan, privasi, larangan penggunaan, rencana monitoring*) tersedia di [MODEL_CARD.md](MODEL_CARD.md).

## 21. Referensi
Daftar sitasi BibTeX yang terverifikasi tersedia di [article/references.bib](article/references.bib) (Tabrani Modul P14; Sculley et al., 2015; Pedregosa et al., 2011; Grinsztajn et al., 2022; IBM Telco Repo).

## 22. Atribusi Kode
Skema *cost-matrix* (`FP = $20`, `FN = $120`), batas kapasitas CRM `40%`, pemisahan partisi `80:20` (`SEED = 42`), dan arsitektur dasar kandidat diadaptasi dari pekerjaan mandiri mahasiswa Pertemuan 10–13 serta template resmi Modul 14 dosen Ahmad Tabrani. Refaktor modular, Nested CV, seleksi threshold *inner-OOF*, sensitivitas imputasi, serta unit test dikembangkan pada proyek P14 ini.

## 23. Penggunaan AI
Perangkat AI **Antigravity** dan **ChatGPT** digunakan secara transparan sebagai alat bantu audit kode dan metodologi, refaktor struktur proyek modular, penyusunan skrip uji `pytest`, serta penyuntingan dokumentasi berbahasa Indonesia akademik. Mahasiswa tetap bertanggung jawab penuh atas keputusan metodologis, eksekusi ulang kode dari awal, pemeriksaan langsung seluruh berkas keluaran CSV/PNG, verifikasi sitasi, serta interpretasi akhir.

## 24. Catatan Reproduksibilitas
- Seluruh path pada kode dan dokumentasi menggunakan path relatif berbasis `PROJECT_ROOT`.
- Tidak ada kredensial, API key, maupun data pribadi di dalam repositori.
- Pengujian `pytest` menghasilkan `10 passed` tersimpan di [outputs/logs/final_test_report.txt](outputs/logs/final_test_report.txt). Panduan detail tersedia di [docs/reproducibility.md](docs/reproducibility.md).
