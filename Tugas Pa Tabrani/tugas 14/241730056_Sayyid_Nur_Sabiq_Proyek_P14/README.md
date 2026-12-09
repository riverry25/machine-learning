# Klasifikasi Status Historis *Telco Customer Churn* pada Dataset *Snapshot* (Proyek End-to-End Pertemuan 14)

## 1. Nama Proyek
**Evaluasi Reproducible Klasifikasi Status Historis *Telco Customer Churn* dengan Nested Cross-Validation, Simulasi Kebijakan Threshold Biaya Asimetris, dan Audit Kesalahan Subgrup**  
- **Mahasiswa:** Sayyid Nur Sabiq (`NIM: 241730056`, Kelas `5 INF B`)  
- **Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*) — Dosen: Ahmad Tabrani

## 2. Deskripsi
Proyek UAS Pertemuan 14 ini menyatukan perumusan masalah akademik, unduhan atomik dan validasi *checksum* `SHA-256`, *pipeline preprocessing* anti-*leakage*, baseline dan perbandingan empat algoritma klasifikasi melalui **Nested Cross-Validation (`5 outer × 3 inner`)**, seleksi *threshold* menggunakan model yang identik pada *internal calibration split*, audit subgrup serta kasus kesalahan anonim, *evidence chain*, *Model Card*, `16` unit test `pytest`, skrip pengemasan otomatis (`scripts/package_submission.py`), serta draf bagian **Metode** dan **Hasil** artikel UAS dengan sitasi inline lengkap.

## 3. Tujuan
1. Menyediakan eksperimen klasifikasi status *churn* historis pada dataset *snapshot* yang **reproducible** dari lingkungan bersih tanpa *hidden state*.
2. Membandingkan empat algoritma aktif (`LogisticRegression`, `DecisionTreeClassifier`, `MLPClassifier`, `GradientBoostingClassifier`) terhadap baseline `DummyClassifier` dengan anggaran *tuning* setara (`12` kandidat/model aktif) di bawah **Nested Cross-Validation**.
3. Mengukur secara akademik pengaruh simulasi kebijakan *thresholding* biaya asimetris (`FP = $20`, `FN = $120`, batas simulasi proporsi *flag* `<= 40%`) serta mengevaluasi variansi realisasi *flag rate* antar-fold.
4. Melaporkan seluruh keterbatasan, hasil negatif, dan disparitas subgrup secara jujur (menegaskan bahwa model **bukan** alat retensi prospektif atau daftar kontak *win-back*).

## 4. Pertanyaan Penelitian
1. Bagaimana perbandingan diskriminasi (`ROC-AUC`, `Average Precision`), probabilitas mentah, dan beban waktu (`Total Selection/Training Time` vs `Single Best Fit Time`) keempat model melawan baseline pada *Nested Cross-Validation*?
2. Bagaimana dampak simulasi kebijakan *threshold* biaya asimetris pada rentang `[0.00, 1.00]` terhadap biaya simulasi dan kepatuhan batas `<= 40%` pada setiap fold?
3. Pada subgrup pelanggan apa model mengalami *Miss Rate* atau *False Positive Rate* paling mencolok?

## 5. Struktur Folder
```text
241730056_Sayyid_Nur_Sabiq_Proyek_P14/
├── 241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb   # SATU notebook final kanonik (22 bagian, format nama dosen)
├── README.md                                      # Panduan lengkap proyek (berkas ini)
├── requirements.txt                               # Versi pustaka teruji (pip; Python >= 3.11)
├── environment.yml                                # Spesifikasi environment Conda/Pip
├── .gitignore                                     # Mengecualikan cache & data/raw/*.csv
├── AUDIT_REPORT.md                                # Audit Siklus 1 (A01-A22), Siklus 2 (R01-R13), Siklus 3 (V4)
├── CHANGELOG.md                                   # Catatan perubahan v1 -> v2 -> v3 -> v4
├── DATA_PROVENANCE_DAN_LISENSI.md                 # Sumber resmi, validasi checksum kanonis LF, status lisensi
├── MODEL_CARD.md                                  # Model Card 9 bagian (A-I)
├── experiment_config.json                         # Konfigurasi eksperimen terkunci
├── experiment_log.json                            # Log aktual runtime, hash, parameter, & warning
├── data/
│   ├── raw/                                       # Kosong di ZIP distribusi; CSV diunduh atomik + validasi SHA-256
│   ├── processed/                                 # data_dictionary.csv & split_manifest.json
│   └── README.md
├── notebooks/
│   ├── 00_Peta_Eksplorasi_P01_P13.md              # Riwayat P01-P13
│   └── 01_exploratory_data_analysis.ipynb         # Notebook EDA & audit kualitas data
├── scripts/
│   ├── __init__.py
│   └── package_submission.py                      # Skrip pengemasan ZIP resmi (mengecualikan raw CSV & cache)
├── src/                                           # Kode modular Python ber-type-hint & docstring
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py                             # Unduh atomik (.part) + validasi aktif SHA-256 + cek target NaN
│   ├── preprocessing.py
│   ├── churn_pipeline.py
│   ├── nested_cv.py                               # Nested CV (model identik untuk kalibrasi threshold & evaluasi)
│   ├── threshold_analysis.py                      # Sweep rentang penuh [0.00, 1.00] + fallback
│   ├── error_analysis.py                          # Audit subgrup Wilson CI + hipotesis kualitatif kasus
│   ├── evaluation.py                              # ROC-AUC, Average Precision (AP), Brier, LogLoss, ECE
│   ├── visualization.py                           # 10 gambar standar (sweep global vs realisasi per-fold)
│   └── run_end_to_end.py                          # Single entry point CLI
├── tests/                                         # 16 unit test pytest (termasuk Nested CV, atomic download, packaging)
│   ├── test_data_validation.py
│   ├── test_preprocessing.py
│   ├── test_pipeline.py
│   ├── test_evaluation.py
│   └── test_reproducibility.py
├── outputs/
│   ├── tables/                                    # 12 tabel CSV termasuk evidence_chain.csv
│   ├── figures/                                   # 10 gambar PNG (01..10)
│   ├── models/                                    # Pipeline terlatih (.pkl) pada X_dev_tune
│   ├── predictions/                               # Prediksi probabilitas OOF & holdout historis (.csv)
│   └── logs/                                      # final_test_report.txt (path lokal disanitasi)
├── article/
│   ├── metode.md                                  # Draf Metode artikel UAS (dengan sitasi inline)
│   ├── hasil.md                                   # Draf Hasil artikel UAS (dengan sitasi inline & Daftar Pustaka)
│   ├── references.bib                             # Referensi BibTeX terverifikasi
│   └── klaim_dan_bukti.md                         # Matriks klaim -> bukti
└── docs/
    ├── experiment_protocol.md
    ├── data_dictionary.md
    ├── reproducibility.md
    └── limitations.md
```

## 6. Dataset
- **Berkas:** `data/raw/Telco-Customer-Churn.csv` (`7.043` baris × `21` kolom; **tidak disertakan dalam arsip `.zip` distribusi**).
- **Definisi Target (`Churn`):** Menurut dokumentasi resmi IBM, menandai apakah pelanggan telah meninggalkan perusahaan dalam bulan terakhir (`1.869` `Yes` / `26,54%`; `5.174` `No` / `73,46%`). Dataset bersifat *snapshot* tanpa *timestamp*.
- **Kualitas:** `11` nilai kosong `TotalCharges` (`tenure = 0`), `0` duplikasi `customerID`, `22` duplikasi fitur+label, `40` duplikasi profil fitur dengan `18` profil berlabel konflik (`42` baris).
- **Status Lisensi:** Repositori kode IBM berlisensi Apache 2.0, namun **lisensi atau izin redistribusi dataset belum dapat diverifikasi secara independen**.

## 7. Cara Memperoleh Dataset & Validasi Checksum
Sumber resmi:
- GitHub IBM ICP4D: `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- Dokumentasi IBM Cognos Analytics: `https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn`
- Kaggle: `https://www.kaggle.com/datasets/blastchar/telco-customer-churn`

Saat menjalankan `python src/run_end_to_end.py`, fungsi `load_raw_dataset()` mengunduh berkas secara atomik ke `.part`, **memvalidasi secara aktif** *checksum* `SHA-256` kanonis (LF) terhadap **`16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`**, lalu memindahkannya ke `data/raw/Telco-Customer-Churn.csv` hanya bila valid (berkas rusak langsung dihapus dan melempar `ValueError`). Lihat [DATA_PROVENANCE_DAN_LISENSI.md](DATA_PROVENANCE_DAN_LISENSI.md).

## 8. Data Dictionary
Daftar lengkap 21 kolom tersedia di [docs/data_dictionary.md](docs/data_dictionary.md) dan berkas otomatis [data/processed/data_dictionary.csv](data/processed/data_dictionary.csv).

## 9. Persyaratan Lingkungan
- **Versi Python Minimum Kompatibel:** **Python `>= 3.11`** (disyaratkan oleh `numpy==2.4.4`, `pandas==3.0.6`, dan `scikit-learn==1.9.1`).
- **Lingkungan Pengujian Terpin:** **Python `3.14.5`** (dicatat sebagai lingkungan uji untuk reproduksibilitas, bukan klaim versi terbaru) dengan paket terkunci pada [requirements.txt](requirements.txt).

## 10. Instalasi, Eksekusi, dan Pengemasan Ulang
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_end_to_end.py
python -m pytest tests/ -v
python scripts/package_submission.py
```
*(Jalankan `python src/run_end_to_end.py` terlebih dahulu setelah mengekstrak ZIP agar `data/raw/Telco-Customer-Churn.csv` terunduh atomik dan tervalidasi checksum kanonisnya sebelum `pytest` dijalankan. Gunakan `python scripts/package_submission.py` untuk membangun arsip `.zip` distribusi tanpa CSV mentah.)*

## 11. Konfigurasi
Seluruh parameter (`SEED = 42`, `OUTER_FOLDS = 5`, `INNER_FOLDS = 3`, `THRESHOLD_CAL_FRACTION = 0.20`, `12` kandidat/model, rentang `[0.00, 1.00]`, asumsi simulasi `FP=$20, FN=$120`, batas simulasi `40%`) ada pada [src/config.py](src/config.py) dan diekspor ke [experiment_config.json](experiment_config.json).

## 12. Cara Menjalankan Eksperimen (*Single Entry Point*)
```bash
python src/run_end_to_end.py
```
Menjalankan validasi checksum, audit data, *Nested Cross-Validation* (`5 × 3`), uji sensitivitas imputasi (`median` vs `0.0`), evaluasi *Historical Holdout* + *paired bootstrap*, simulasi kebijakan *threshold* per-fold, audit subgrup + 3 kasus anonim, pembuatan `evidence_chain.csv`, ekspor model (`.pkl`), prediksi (`.csv`), **10 gambar PNG**, serta pembaruan `experiment_log.json`. *(Catatan: durasi eksekusi bergantung pada spesifikasi mesin/run.)*

## 13. Cara Menjalankan Notebook
Proyek ini menyediakan **dua notebook dengan peran terpisah dan tanpa duplikasi**:
1. [notebooks/01_exploratory_data_analysis.ipynb](notebooks/01_exploratory_data_analysis.ipynb) — eksplorasi data awal & audit kualitas data.
2. [241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb](241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb) — **satu-satunya notebook final kanonik** (22 bagian, sesuai format nama dosen `NIM_Nama_P14_TugasML.ipynb`).

Jalankan keduanya dengan **Kernel → Restart Kernel and Run All Cells** setelah `data/raw/Telco-Customer-Churn.csv` tersedia (atau biarkan sel pertama mengunduhnya otomatis). Angka waktu komputasi di notebook merupakan benchmark pada run tertentu dan dapat berbeda dari run CLI.

## 14. Cara Menghasilkan Tabel
Seluruh 12 tabel CSV otomatis dihasilkan ulang ke `outputs/tables/` oleh `python src/run_end_to_end.py`.

## 15. Cara Menghasilkan Grafik
Seluruh 10 grafik ilmiah otomatis disimpan ke `outputs/figures/` (180 DPI) oleh `python src/run_end_to_end.py`: `01_target_distribution.png` hingga `10_error_analysis.png`.

## 16. Cara Membaca Hasil
- Utamakan [outputs/tables/01_nested_cv_comparison.csv](outputs/tables/01_nested_cv_comparison.csv) untuk perbandingan `ROC-AUC`, `Average Precision (AP)` (dihitung dengan `average_precision_score`, bukan integrasi trapesium PR-AUC), `F1`, `Recall`, `Balanced Accuracy`, `Total Selection/Training Time`, dan `Single Best Fit Time`.
- Periksa [outputs/tables/05b_threshold_operations_summary.csv](outputs/tables/05b_threshold_operations_summary.csv) yang menyajikan `Flag_Rate_Mean_Pct`, `Flag_Rate_Min_Pct`, `Flag_Rate_Max_Pct`, serta `Folds_Within_40Pct`.
- Periksa [outputs/tables/06_subgroup_performance.csv](outputs/tables/06_subgroup_performance.csv) & [outputs/tables/07_concrete_error_cases.csv](outputs/tables/07_concrete_error_cases.csv) untuk pola kesalahan.

## 17. Metodologi Validasi
Seluruh transformasi (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) berada di dalam `ColumnTransformer` + `Pipeline`. Evaluasi utama memakai **5-fold Outer × 3-fold Inner Nested CV** pada `X_dev` dengan **20% internal calibration split** terpisah dari `GridSearchCV`; model yang sama (tanpa refit pada split kalibrasi) digunakan untuk memilih *threshold* dan mengevaluasi `X_outer_val`. `X_test_final` (`1.409` baris) dilabeli sebagai **Historical Holdout Evaluation (P11–P13)**. Lihat [docs/experiment_protocol.md](docs/experiment_protocol.md).

## 18. Random Seed
Seluruh pembagian data, lipatan CV luar/dalam, *internal calibration split* (`42 + fold`), estimator, serta `3.000` ulangan *paired bootstrap* dikunci pada basis **`SEED = 42`**.

## 19. Keterbatasan
Dataset berupa *snapshot* historis tanpa *timestamp* (bukan prediksi prospektif maupun penjangkauan retensi), keunggulan `GradientBoosting` (`ROC-AUC 0,8468`) vs `LogisticRegression` (`0,8455`) sangat tipis (`+0,0013`), rata-rata *flag rate* antar-fold bukan jaminan batas `<= 40%` di setiap fold (`GB 1/5` fold, `LogReg 2/5` fold), `Contract = Two year` mencatat `Recall 0,00%` (`n_churn = 39`), tidak ada validasi eksternal maupun kalibrasi probabilitas eksplisit, serta izin redistribusi CSV belum terverifikasi. Rincian lengkap ada di [docs/limitations.md](docs/limitations.md).

## 20. Model Card
Dokumentasi lengkap 9 bagian (`A–I`) tersedia di [MODEL_CARD.md](MODEL_CARD.md).

## 21. Referensi
Sitasi BibTeX terverifikasi tersedia di [article/references.bib](article/references.bib) dan tertaut secara inline pada [article/metode.md](article/metode.md) serta [article/hasil.md](article/hasil.md).

## 22. Atribusi Kode
Skema *cost-matrix* (`FP = $20`, `FN = $120`), pembagian `80:20` (`SEED = 42`), dan arsitektur dasar diadaptasi dari pekerjaan mahasiswa Pertemuan 10–13 serta modul resmi Pertemuan 14 dosen Ahmad Tabrani. Modularisasi `src/`, unduhan atomik & validasi checksum kanonis, Nested CV bermodel konsisten, `scripts/package_submission.py`, dan `16` unit test dibangun pada proyek P14 ini.

## 23. Penggunaan AI
Perangkat AI **Antigravity** dan **ChatGPT** digunakan secara transparan untuk audit metodologi/kode, refaktorisasi struktur proyek, penyusunan unit test, serta penyuntingan bahasa akademik. Mahasiswa memverifikasi langsung eksekusi kode, hasil tabel/grafik, referensi, dan seluruh simpulan akhir.

## 24. Catatan Reproduksibilitas
- Seluruh berkas bebas *absolute path* komputer lokal (diperiksa otomatis oleh `scripts/package_submission.py`).
- Tidak ada kredensial, data pribadi, maupun berkas CSV mentah tak berizin di dalam arsip `.zip`.
- Pengujian `pytest` menghasilkan **`16 passed`** (tersimpan tersanitasi di [outputs/logs/final_test_report.txt](outputs/logs/final_test_report.txt); 1 *expected UserWarning* dari uji kategori tak dikenal `OneHotEncoder(handle_unknown='ignore')`). Lihat [docs/reproducibility.md](docs/reproducibility.md).
