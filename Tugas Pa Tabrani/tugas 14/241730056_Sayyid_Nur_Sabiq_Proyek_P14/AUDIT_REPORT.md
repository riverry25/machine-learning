# AUDIT REPORT — Proyek UAS Pembelajaran Mesin Pertemuan 14

**Tanggal Audit Awal:** 2026-12-09 (v1 → v2)  
**Tanggal Audit Ulang Eksternal & Penyelesaian Siklus 2:** 2026-12-09 (v2 → v3)  
**Proyek:** `241730056_Sayyid_Nur_Sabiq_Proyek_P14` (Telco Customer Churn — Sayyid Nur Sabiq, NIM `241730056`, `5 INF B`)  
**Salinan Cadangan Pra-Audit:** `../_backup_p14_pre_master_audit`  

---

## 1. Ringkasan Status Terkini (Pasca-Revisi v3.0.0)

| Siklus Audit | Total Temuan | PASS (Selesai & Terverifikasi) | WARNING (Keterbatasan Transparan) | NOT VERIFIED (Batas Eksternal) | FAIL Tersisa |
|---|---:|---:|---:|---:|---:|
| **Audit Internal Siklus 1 (`A01`–`A22`)** | 22 | 20 | 0 | 2 (`A21`, `A22`) | **0** |
| **Audit Eksternal Siklus 2 (`R01`–`R13`)** | 13 | 13 | 0 | 0 | **0** |

---

## 2. Histori Temuan Audit Awal (`A01`–`A22`, Versi v1 Pra-Refactoring)

| ID | File/Lokasi (v1) | Status Awal | Status v3 | Ringkasan Temuan & Resolusi |
|---|---|---|---|---|
| A01 | `README.md`, `MODEL_CARD.md`, Notebook | **FAIL** | **PASS** | Klaim prediksi prospektif diubah total menjadi klasifikasi status historis *snapshot*. |
| A02 | `src/churn_pipeline.py`, `src/run_end_to_end.py` | **FAIL** | **PASS** | Diterapkan Nested CV (`5 outer × 3 inner`) untuk evaluasi utama. |
| A03 | `src/churn_pipeline.py` | **FAIL** | **PASS** | Anggaran *tuning* disetarakan: `12` kandidat per model aktif (`Dummy` untuned). |
| A04 | `README.md`, `MODEL_CARD.md`, CSV | **FAIL** | **PASS** | Label keliru `"Terkalibrasi"` dihapus; probabilitas dilaporkan sebagai probabilitas mentah. |
| A05 | `src/run_end_to_end.py`, Draf Artikel | **FAIL** | **PASS** | Threshold hardcoded `t=0,30` diganti seleksi pada *internal calibration split* `20%` outer-train; biaya dilabeli simulasi akademik. |
| A06 | `README.md` vs `src/run_end_to_end.py` | **FAIL** | **PASS** | `python src/run_end_to_end.py` menghasilkan seluruh 12 tabel (termasuk `evidence_chain.csv`), 10 gambar, model, prediksi, & log. |
| A07 | `DATA_PROVENANCE_DAN_LISENSI.md` | **FAIL** | **PASS** | Lisensi kode Apache 2.0 dipisah dari status dataset; validasi checksum kanonis LF ditambahkan & CSV dikeluarkan dari ZIP. |
| A08 | `tests/` | **FAIL** | **PASS** | Dibangun `13` unit test `pytest` lintas 5 modul + laporan tersanitasi. |
| A09 | Struktur folder & `src/` | **FAIL** | **PASS** | Direfaktor menjadi struktur modular `src/`, `docs/`, `article/`, `tests/`, `outputs/`. |
| A10 | `outputs/figures/` | **FAIL** | **PASS** | Dihasilkan 10 gambar standar (`01_target_distribution.png` .. `10_error_analysis.png`). |
| A11 | `notebooks/` | **FAIL** | **PASS** | Dibuat `01_exploratory_data_analysis.ipynb`, `02_final_end_to_end.ipynb`, dan sinkronisasi root `.ipynb`, seluruhnya lolos eksekusi kernel bersih. |
| A12 | Audit data & imputasi | **WARNING** | **PASS** | Diverifikasi `40` duplikasi fitur, `18` profil konflik (`42` baris), `0` outlier IQR, dan uji sensitivitas imputasi `median` vs `0.0`. |
| A13 | `MODEL_CARD.md` | **WARNING** | **PASS** | Diperbarui menjadi 9 komponen `A–I` dengan penegasan *monitoring* hanyalah rancangan akademik. |
| A14 | `requirements.txt`, `environment.yml` | **WARNING** | **PASS** | Ditambahkan `scipy`, `pytest`, `environment.yml`, dan minimum Python dikoreksi ke `>= 3.11`. |
| A15 | `MLPClassifier` warnings | **WARNING** | **PASS** | `ConvergenceWarning` dicatat eksplisit ke `experiment_log.json` (`0` warning). |
| A16 | Error analysis | **WARNING** | **PASS** | Ditambahkan 95% Wilson CI per subgrup dan 3 kasus anonim (`CASE_FP_01`, `CASE_FN_01`, `CASE_AMB_01`). |
| A17 | Holdout historis | **WARNING** | **PASS** | Dipisahkan tegas sebagai `Historical Holdout Evaluation (P11–P13)`. |
| A18 | `split_dataset()` | **PASS** | **PASS** | Split `80/20` stratified `SEED=42` & penghapusan `customerID` dipertahankan. |
| A19 | `build_preprocessor()` | **PASS** | **PASS** | Seluruh transformasi di dalam `ColumnTransformer` + `Pipeline`, diuji otomatis. |
| A20 | Transparansi AI | **PASS** | **PASS** | Peran **Antigravity** dan **ChatGPT** serta verifikasi mahasiswa dicatat jujur. |
| A21 | Izin redistribusi CSV | **NOT VERIFIED** | **NOT VERIFIED** | Tetap dicatat belum terverifikasi independen; CSV mentah tidak disertakan dalam ZIP distribusi. |
| A22 | Validasi eksternal / temporal | **NOT VERIFIED** | **NOT VERIFIED** | Tetap dicatat secara transparan sebagai keterbatasan utama penelitian. |

---

## 3. Resolusi Audit Eksternal Siklus 2 (`R01`–`R13`, v2 → v3.0.0)

| ID | Temuan Audit Eksternal (v2) | Tingkat Risiko | Status v3 | Tindakan & Bukti Verifikasi |
|---|---|---|---|---|
| R01 | `Telco-Customer-Churn.csv` masih terbawa pada arsip unggahan lama walau dokumentasi menyebut tidak dibundel | **FAIL** | **PASS** | Skrip pengemasan ZIP v3 memfilter dan mengeksekusi `assert` bahwa `Telco-Customer-Churn.csv` tidak ada di dalam `dist/...zip`, ditambah uji ekstraksi + unduh resmi otomatis. |
| R02 | Tujuan penggunaan masih menyiratkan daftar kontak retensi/CRM prospektif meski data *snapshot* mencatat pelanggan yang sudah pergi | **HIGH** | **PASS** | Seluruh `README.md`, `MODEL_CARD.md`, `article/`, `docs/`, `src/config.py`, dan notebook diubah ke **analisis klasifikasi status historis & simulasi akademik**; penggunaan retensi/win-back dilarang eksplisit di `MODEL_CARD.md` §H. |
| R03 | `load_raw_dataset()` hanya menghitung SHA-256 tanpa memvalidasinya | **HIGH** | **PASS** | Ditambahkan `validate_dataset_checksum()` pada `src/data_loader.py` (normalisasi LF kanonis `16320C9C...`, melempar `ValueError` bila gagal) + penyimpanan terpisah `raw_file_sha256` & `canonical_lf_sha256`. |
| R04 | Seleksi threshold memakai `cross_val_predict` setelah `GridSearchCV` pada `X_tr` yang sama | **HIGH** | **PASS** | Diubah di `src/nested_cv.py` menjadi **dedicated stratified internal calibration split (`20%` outer-train)** yang benar-benar terpisah dari `GridSearchCV` (`80%`) maupun `outer-val`, dengan audit *disjointness* di `experiment_log.json`. |
| R05 | Klaim `C04` menyebut kepatuhan kapasitas CRM `<=40%` padahal realisasi GB `>40%` | **HIGH** | **PASS** | `C04` dibuat programatik di `src/run_end_to_end.py`: melaporkan jujur bahwa GB mencatat realisasi `40,17%` (`+0,17 pp` di atas 40%), sementara `LogisticRegression` patuh `39,88%` dan lebih hemat (`$58.020` vs `$58.480`). |
| R06 | Rentang threshold `0.10–0.80` membatasi uji *fallback* | **MEDIUM** | **PASS** | `THRESHOLD_GRID` diperluas ke **`[0.00, 1.00]`** (step `0.01`); `test_evaluation.py` memverifikasi bahwa probabilitas `0,95` kini *feasible* dan *fallback* mencapai *flag rate* minimum sejati (`70,0%` pada skenario `70%` prob `1.0`). |
| R07 | Nama kolom `Fit Time` mencakup durasi tuning dan prediksi OOF | **MEDIUM** | **PASS** | Dipecah di `src/nested_cv.py`, tabel, grafik, & dokumen menjadi **`Total Selection/Training Time (s/fold)`** dan **`Final Refit Time (s/fold)`**. |
| R08 | Minimum Python ditulis `>=3.10` padahal paket pin mensyaratkan `>=3.11` | **MEDIUM** | **PASS** | Dikoreksi menjadi **`Python >= 3.11`** di `requirements.txt`, `README.md`, dan `docs/reproducibility.md` (lingkungan uji terpin `Python 3.14.5`). |
| R09 | `outputs/logs/final_test_report.txt` memuat *absolute path* komputer lokal | **MEDIUM** | **PASS** | Seluruh *path* lokal disanitasi (`<PROJECT_ROOT>`, `<PYTHON_EXE>`, `<SITE_PACKAGES>`) dengan mempertahankan OS, versi paket, daftar tes, status, dan durasi. |
| R10 | Unit test belum menguji `run_nested_cross_validation()` & penolakan checksum | **MEDIUM** | **PASS** | Ditambahkan 3 unit test baru (`13` total) yang langsung memanggil `run_nested_cross_validation()` pada subset mini (`N=240`) dan menguji penolakan berkas rusak (`ValueError`) serta normalisasi CRLF/LF. |
| R11 | Kolom `Kemungkinan_Penyebab` kasus error terkesan sebagai penjelasan kausal model | **MEDIUM** | **PASS** | Diganti menjadi `Profil_Teramati_dan_Hipotesis_Kualitatif` di `src/error_analysis.py` dengan penegasan bukan hasil SHAP/koefisien. |
| R12 | Grafik threshold menyamakan kurva *pooled sweep* dengan kebijakan *per-fold* | **MEDIUM** | **PASS** | `08_threshold_cost_analysis.png` kini memisahkan kurva *sweep* global *pooled OOF* dari tanda bintang **Realisasi Kebijakan Per-Fold Aktual**; *median threshold* dilabeli sebagai ringkasan visual. |
| R13 | `AUDIT_REPORT.md` belum memiliki status resolusi terkini | **LOW** | **PASS** | Ditambahkan Bagian 1 & Bagian 3 yang merinci status resolusi seluruh temuan Siklus 1 dan Siklus 2. |
