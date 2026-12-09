# Klasifikasi Status Historis *Telco Customer Churn* pada Dataset *Snapshot* (Proyek End-to-End Pertemuan 14)

## 1. Nama Proyek
**Evaluasi Reproducible Klasifikasi Status Historis *Telco Customer Churn* dengan Nested Cross-Validation, Simulasi Kebijakan Threshold Biaya Asimetris, dan Audit Kesalahan Subgrup**  
- **Mahasiswa:** Sayyid Nur Sabiq (`NIM: 241730056`, Kelas `5 INF B`)  
- **Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*) — Dosen: Ahmad Tabrani

## 2. Deskripsi
Proyek UAS Pertemuan 14 ini menyatukan perumusan masalah akademik, validasi integritas data berbasis *checksum* `SHA-256`, *pipeline preprocessing* anti-*leakage*, baseline dan perbandingan empat algoritma klasifikasi melalui **Nested Cross-Validation (`5 outer × 3 inner`)**, simulasi kebijakan *threshold* berbasis *internal calibration split* terpisah, audit subgrup serta kasus kesalahan anonim, *evidence chain*, *Model Card*, `13` unit test `pytest`, serta draf bagian **Metode** dan **Hasil** artikel UAS.

## 3. Tujuan
1. Menyediakan eksperimen klasifikasi status *churn* historis pada dataset *snapshot* yang **reproducible** dari lingkungan bersih tanpa *hidden state*.
2. Membandingkan empat algoritma aktif (`LogisticRegression`, `DecisionTreeClassifier`, `MLPClassifier`, `GradientBoostingClassifier`) terhadap baseline `DummyClassifier` dengan anggaran *tuning* setara (`12` kandidat per model aktif) di bawah **Nested Cross-Validation**.
3. Mengukur secara akademik pengaruh simulasi kebijakan *thresholding* biaya asimetris (`FP = $20`, `FN = $120`, batas simulasi proporsi *flag* `<= 40%`) yang dipilih pada *internal calibration split* terpisah dari proses *tuning*.
4. Melaporkan seluruh keterbatasan, hasil negatif, dan disparitas subgrup secara jujur (dengan menegaskan bahwa model **bukan** alat retensi prospektif atau daftar kontak *win-back*).

## 4. Pertanyaan Penelitian
1. Bagaimana perbandingan diskriminasi, probabilitas mentah, dan beban waktu (`Total Selection/Training Time` vs `Final Refit Time`) keempat model melawan baseline pada *Nested Cross-Validation*?
2. Bagaimana dampak simulasi kebijakan *threshold* biaya asimetris pada rentang `[0.00, 1.00]` terhadap total biaya simulasi serta realisasi *flag rate* pada *outer-validation*?
3. Pada subgrup pelanggan apa model mengalami tingkat luput (*Miss Rate*) atau *False Positive Rate* paling mencolok?

## 5. Struktur Folder
```text
241730056_Sayyid_Nur_Sabiq_Proyek_P14/
├── 241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb   # Notebook final tersinkronisasi (format nama dosen)
├── README.md                                      # Panduan lengkap proyek (berkas ini)
├── requirements.txt                               # Versi pustaka teruji (pip; Python >= 3.11)
├── environment.yml                                # Spesifikasi environment Conda/Pip
├── .gitignore
├── AUDIT_REPORT.md                                # Audit awal (A01-A22) + status resolusi pasca-revisi (R01-R13)
├── CHANGELOG.md                                   # Catatan perubahan v1 -> v2 -> v3
├── DATA_PROVENANCE_DAN_LISENSI.md                 # Sumber resmi, validasi checksum kanonis LF, status lisensi
├── MODEL_CARD.md                                  # Model Card 9 bagian (A-I)
├── experiment_config.json                         # Konfigurasi eksperimen terkunci
├── experiment_log.json                            # Log aktual runtime, hash, parameter, & warning
├── data/
│   ├── raw/                                       # Kosong di ZIP distribusi; CSV diunduh resmi + divalidasi SHA-256
│   ├── processed/                                 # data_dictionary.csv & split_manifest.json
│   └── README.md
├── notebooks/
│   ├── 00_Peta_Eksplorasi_P01_P13.md              # Riwayat P01-P13
│   ├── 01_exploratory_data_analysis.ipynb         # Notebook EDA & audit kualitas data
│   └── 02_final_end_to_end.ipynb                  # Notebook eksperimen akhir 22 bagian
├── src/                                           # Kode modular Python ber-type-hint & docstring
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py                             # Unduh resmi + validasi aktif SHA-256 kanonis LF
│   ├── preprocessing.py
│   ├── churn_pipeline.py
│   ├── nested_cv.py                               # Nested CV + split kalibrasi threshold 20% terpisah
│   ├── threshold_analysis.py                      # Sweep rentang penuh [0.00, 1.00] + fallback
│   ├── error_analysis.py                          # Audit subgrup Wilson CI + hipotesis kualitatif kasus
│   ├── evaluation.py
│   ├── visualization.py                           # 10 gambar standar (sweep global vs realisasi per-fold)
│   └── run_end_to_end.py                          # Single entry point CLI
├── tests/                                         # 13 unit test pytest (termasuk Nested CV mini & checksum)
│   ├── test_data_validation.py
│   ├── test_preprocessing.py
│   ├── test_pipeline.py
│   ├── test_evaluation.py
│   └── test_reproducibility.py
├── outputs/
│   ├── tables/                                    # 12 tabel CSV termasuk evidence_chain.csv
│   ├── figures/                                   # 10 gambar PNG (01..10)
│   ├── models/                                    # Pipeline terlatih (.pkl) pada X_dev
│   ├── predictions/                               # Prediksi probabilitas OOF & holdout historis (.csv)
│   └── logs/                                      # final_test_report.txt (path lokal disanitasi)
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
- **Berkas:** `data/raw/Telco-Customer-Churn.csv` (`7.043` baris × `21` kolom; **tidak dibundel di dalam arsip `.zip` distribusi**).
- **Definisi Target (`Churn`):** Menurut dokumentasi resmi IBM, menandai apakah pelanggan telah meninggalkan perusahaan dalam bulan terakhir (`1.869` `Yes` / `26,54%`; `5.174` `No` / `73,46%`). Dataset bersifat *snapshot* tanpa *timestamp* pencatatan fitur vs kejadian *churn*.
- **Kualitas:** `11` nilai kosong `TotalCharges` (`tenure = 0`), `0` duplikasi `customerID`, `22` duplikasi fitur+label, `40` duplikasi profil fitur dengan `18` profil berlabel konflik (`42` baris).
- **Status Lisensi:** Repositori kode IBM berlisensi Apache 2.0, namun **lisensi atau izin redistribusi dataset belum dapat diverifikasi secara independen**.

## 7. Cara Memperoleh Dataset & Validasi Checksum
Sumber resmi:
- GitHub IBM ICP4D: `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- Dokumentasi IBM Cognos Analytics: `https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn`
- Kaggle: `https://www.kaggle.com/datasets/blastchar/telco-customer-churn`

Saat menjalankan `python src/run_end_to_end.py`, fungsi `load_raw_dataset()` mengunduh berkas biner langsung dari URL GitHub IBM jika belum tersedia di `data/raw/Telco-Customer-Churn.csv`, lalu **memvalidasi secara aktif** *checksum* `SHA-256` kanonis (normalisasi akhir baris LF) terhadap **`16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`** (berkas yang diubah atau rusak akan ditolak dengan `ValueError`). *Raw hash* lokal CRLF (`88BE4B...`) dicatat terpisah di `split_manifest.json`. Lihat [DATA_PROVENANCE_DAN_LISENSI.md](DATA_PROVENANCE_DAN_LISENSI.md).

## 8. Data Dictionary
Daftar lengkap 21 kolom tersedia di [docs/data_dictionary.md](docs/data_dictionary.md) dan berkas otomatis [data/processed/data_dictionary.csv](data/processed/data_dictionary.csv).

## 9. Persyaratan Lingkungan
- **Versi Python Minimum Kompatibel:** **Python `>= 3.11`** (disyaratkan oleh `numpy==2.4.4`, `pandas==3.0.6`, dan `scikit-learn==1.9.1`).
- **Lingkungan Pengujian Terpin:** **Python `3.14.5`** (dicatat sebagai lingkungan uji untuk reproduksibilitas, bukan klaim versi terbaru) dengan paket terkunci pada [requirements.txt](requirements.txt).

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
*(Jalankan `python src/run_end_to_end.py` terlebih dahulu setelah mengekstrak ZIP agar `data/raw/Telco-Customer-Churn.csv` terunduh dari sumber resmi dan tervalidasi checksum kanonisnya sebelum `pytest` dijalankan.)*

## 11. Konfigurasi
Seluruh konfigurasi (`SEED = 42`, `OUTER_FOLDS = 5`, `INNER_FOLDS = 3`, `THRESHOLD_CAL_FRACTION = 0.20`, `12` kandidat/model, rentang threshold `[0.00, 1.00]`, asumsi simulasi `FP=$20, FN=$120`, batas simulasi `40%`) ada pada [src/config.py](src/config.py) dan diekspor ke [experiment_config.json](experiment_config.json).

## 12. Cara Menjalankan Eksperimen (*Single Entry Point*)
```bash
python src/run_end_to_end.py
```
Satu perintah ini menjalankan validasi checksum, audit data, *Nested Cross-Validation* (`5 × 3`), uji sensitivitas imputasi (`median` vs `0.0`), evaluasi *Historical Holdout* + *paired bootstrap*, simulasi kebijakan *threshold* per-fold, audit subgrup + 3 kasus anonim, pembuatan `evidence_chain.csv`, ekspor model (`.pkl`), prediksi (`.csv`), pembuatan **10 gambar PNG**, serta pembaruan `experiment_log.json`.

## 13. Cara Menjalankan Notebook
1. Pastikan `data/raw/Telco-Customer-Churn.csv` sudah tersedia (melalui `python src/run_end_to_end.py` atau unduh resmi).
2. Buka Jupyter Lab / VS Code di root folder proyek.
3. Jalankan [notebooks/01_exploratory_data_analysis.ipynb](notebooks/01_exploratory_data_analysis.ipynb) lalu [notebooks/02_final_end_to_end.ipynb](notebooks/02_final_end_to_end.ipynb) (atau [241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb](241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb)) dengan **Kernel → Restart Kernel and Run All Cells**.

## 14. Cara Menghasilkan Tabel
Seluruh 12 tabel CSV otomatis dihasilkan ulang di `outputs/tables/` oleh `python src/run_end_to_end.py`:
`00_data_audit.csv`, `01_nested_cv_comparison.csv`, `02_nested_cv_per_fold.csv`, `03_imputation_sensitivity.csv`, `04_historical_holdout_evaluation.csv`, `04b_historical_holdout_bootstrap.csv`, `05_threshold_operations_per_fold.csv`, `05b_threshold_operations_summary.csv`, `05c_threshold_sweep_oof.csv`, `06_subgroup_performance.csv`, `07_concrete_error_cases.csv`, dan `evidence_chain.csv`.

## 15. Cara Menghasilkan Grafik
Seluruh 10 grafik ilmiah otomatis disimpan ke `outputs/figures/` (180 DPI) oleh `python src/run_end_to_end.py`: `01_target_distribution.png` hingga `10_error_analysis.png`.

## 16. Cara Membaca Hasil
- Utamakan [outputs/tables/01_nested_cv_comparison.csv](outputs/tables/01_nested_cv_comparison.csv) untuk perbandingan model (`ROC-AUC`, `PR-AUC`, `F1`, `Recall`, `Balanced Accuracy`, `Total Selection/Training Time`, dan `Final Refit Time`).
- Periksa [outputs/tables/05b_threshold_operations_summary.csv](outputs/tables/05b_threshold_operations_summary.csv) dan `08_threshold_cost_analysis.png` (yang memisahkan kurva *sweep* global vs titik realisasi kebijakan per-fold).
- Periksa [outputs/tables/06_subgroup_performance.csv](outputs/tables/06_subgroup_performance.csv) & [outputs/tables/07_concrete_error_cases.csv](outputs/tables/07_concrete_error_cases.csv) untuk pola kesalahan.
- Peta klaim dan batasannya tercantum di [article/klaim_dan_bukti.md](article/klaim_dan_bukti.md).

## 17. Metodologi Validasi
Seluruh transformasi (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) berada di dalam `ColumnTransformer` + `Pipeline`. Evaluasi utama memakai **5-fold Outer × 3-fold Inner Nested CV** pada `X_dev` dengan **20% internal calibration split** terpisah dari `GridSearchCV` untuk memilih *threshold* simulasi. `X_test_final` (`1.409` baris) dilabeli jujur sebagai **Historical Holdout Evaluation (P11–P13)**. Lihat [docs/experiment_protocol.md](docs/experiment_protocol.md).

## 18. Random Seed
Seluruh pembagian data, lipatan CV luar/dalam, *internal calibration split* (`42 + fold`), estimator, serta `3.000` ulangan *paired bootstrap* dikunci pada basis **`SEED = 42`**.

## 19. Keterbatasan
Dataset berupa *snapshot* historis tanpa *timestamp* (tidak mendukung prediksi prospektif maupun penjangkauan retensi), keunggulan `GradientBoosting` (`ROC-AUC 0,8481`) vs `LogisticRegression` (`0,8463`) sangat tipis (malah `LogisticRegression` mencatat biaya simulasi 5 fold lebih rendah `$58.020` vs `$58.480` dan realisasi *Flag Rate* patuh `39,88%` vs `40,17%`), `Contract = Two year` mencatat `Recall 0,00%` (`n_churn = 39`), tidak ada validasi eksternal maupun kalibrasi probabilitas eksplisit, serta izin redistribusi CSV belum terverifikasi. Rincian lengkap ada di [docs/limitations.md](docs/limitations.md).

## 20. Model Card
Dokumentasi lengkap 9 bagian (`A–I`) tersedia di [MODEL_CARD.md](MODEL_CARD.md).

## 21. Referensi
Sitasi BibTeX terverifikasi tersedia di [article/references.bib](article/references.bib).

## 22. Atribusi Kode
Skema *cost-matrix* (`FP = $20`, `FN = $120`), pembagian `80:20` (`SEED = 42`), dan arsitektur dasar diadaptasi dari pekerjaan mahasiswa Pertemuan 10–13 serta modul resmi Pertemuan 14 dosen Ahmad Tabrani. Modularisasi `src/`, validasi checksum kanonis, Nested CV dengan *internal calibration split*, *sweep* `[0.00, 1.00]`, dan 13 unit test dibangun pada revisi P14 ini.

## 23. Penggunaan AI
Perangkat AI **Antigravity** dan **ChatGPT** digunakan secara transparan untuk audit metodologi dan kode, refaktorisasi struktur proyek, penyusunan unit test, serta penyuntingan bahasa akademik. Mahasiswa memverifikasi langsung eksekusi ulang kode, hasil tabel/grafik, referensi, dan seluruh kesimpulan akhir.

## 24. Catatan Reproduksibilitas
- Seluruh path pada kode dan laporan pengujian yang disanitasi bebas *absolute path* komputer lokal.
- Tidak ada kredensial, data pribadi, maupun berkas CSV mentah tak berizin di dalam arsip `.zip`.
- Pengujian `pytest` menghasilkan **`13 passed`** (tersimpan tersanitasi di [outputs/logs/final_test_report.txt](outputs/logs/final_test_report.txt)). Lihat [docs/reproducibility.md](docs/reproducibility.md).
