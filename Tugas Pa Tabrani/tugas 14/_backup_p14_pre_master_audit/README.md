# Proyek End-to-End Prediksi *Telco Customer Churn* (Pertemuan 14)

**Mahasiswa:** Sayyid Nur Sabiq  
**NIM:** `241730056` | **Kelas:** `5 INF B`  
**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*) — Dosen: Ahmad Tabrani  

Proyek ini menyatukan seluruh tahapan eksperimen UAS (P01–P13) menjadi satu repositori yang **reproducible**, bebas kebocoran data (*anti-leakage Pipeline*), memiliki jejak bukti (*evidence chain*), dilengkapi *Model Card*, serta draf bagian **Metode** dan **Hasil** untuk artikel UAS (target SINTA 4: *Jurnal SNATI UII*).

---

## 1. Struktur Folder Proyek

```text
241730056_Sayyid_Nur_Sabiq_Proyek_P14/
├── 241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb   <-- Notebook final end-to-end (siap dijalankan dari awal)
├── README.md                                      <-- Panduan lengkap menjalankan ulang proyek
├── requirements.txt                               <-- Spesifikasi versi pustaka Python
├── experiment_log.json                            <-- Log konfigurasi & lingkungan eksperimen
│
├── data/
│   ├── raw/
│   │   ├── Telco-Customer-Churn.csv               <-- Data mentah read-only (tidak dimodifikasi)
│   │   └── DATA_PROVENANCE_DAN_LISENSI.md         <-- Sumber resmi, petunjuk unduh, & status lisensi
│   └── processed/
│       ├── data_dictionary.csv                    <-- Kamus data 21 kolom (dibuat otomatis dari kode)
│       └── split_manifest.json                    <-- Manifest partisi 80/20 stratified (SEED=42)
│
├── notebooks/
│   └── 00_Peta_Eksplorasi_P01_P13.md              <-- Ringkasan riwayat eksplorasi P01–P13
│
├── src/
│   ├── __init__.py
│   ├── churn_pipeline.py                          <-- Modul tunggal preprocessing, model, & metrik
│   └── run_end_to_end.py                          <-- Skrip CLI end-to-end tanpa state tersembunyi
│
├── outputs/
│   ├── tables/                                    <-- Tabel CSV hasil audit, CV, holdout, bootstrap, & segmen
│   └── figures/                                   <-- Grafik PNG (180 DPI) siap artikel
│
└── reports/
    ├── MODEL_CARD.md                              <-- Model Card lengkap (8 komponen wajib)
    └── DRAF_METODE_HASIL_ARTIKEL_UAS.md           <-- Draf Metode & Hasil artikel ilmiah UAS
```

---

## 2. Petunjuk Sumber Data & Privasi
- Berkas data mentah (`data/raw/Telco-Customer-Churn.csv`, `7.043` baris × `21` kolom) berasal dari contoh dataset publik **IBM Cognos Analytics / GitHub IBM ICP4D** ([URL GitHub](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) | [URL Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)).
- Tidak memuat data pribadi (PII); kolom pengenal anonim `customerID` langsung dibuang sebelum pemodelan.
- Jika `data/raw/Telco-Customer-Churn.csv` dihapus atau belum tersedia, kode di `src/churn_pipeline.py` dan notebook otomatis mengunduhnya dari repositori GitHub IBM.

---

## 3. Cara Menjalankan Ulang Proyek (*Reproducibility Guide*)

### Prasyarat Lingkungan
Disarankan memakai Python 3.10 atau lebih baru (proyek diuji pada **Python `3.14.5`** dengan **`SEED = 42`**).

1. **Masuk ke folder proyek dan pasang pustaka:**
   ```bash
   cd 241730056_Sayyid_Nur_Sabiq_Proyek_P14
   pip install -r requirements.txt
   ```
   *(Catatan: Jika versi pustaka pada `requirements.txt` berbeda minor di sistem Anda, paket inti yang dibutuhkan hanyalah `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `nbformat`, `nbclient`, dan `ipykernel`.)*

2. **Opsi A — Menjalankan Skrip Pipeline End-to-End (CLI):**
   ```bash
   python src/run_end_to_end.py
   ```
   Perintah ini otomatis memuat data mentah, membagi partisi `80/20` (`SEED = 42`), melatih baseline dan keempat model di dalam `Pipeline`, menghitung *paired bootstrap* 3.000 ulangan, menganalisis segmen OOF `X_dev`, serta menghasilkan seluruh tabel (`outputs/tables/`), grafik (`outputs/figures/`), metadata (`data/processed/`), dan `experiment_log.json`.

3. **Opsi B — Menjalankan Notebook Final dari Awal Hingga Akhir:**
   - Buka `241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb` di Jupyter Lab / VS Code (pastikan *working directory* berada di root folder `241730056_Sayyid_Nur_Sabiq_Proyek_P14`).
   - Pilih **Kernel → Restart Kernel and Run All Cells**.
   - Seluruh sel akan berjalan berurutan tanpa bergantung pada variabel atau *state* tersembunyi.

---

## 4. Ringkasan Hasil Utama & Kejujuran Metodologi
- **Model Utama Terpilih:** `GradientBoostingClassifier` ter-tuning P12 (`n_estimators=80, learning_rate=0.10, max_depth=2, subsample=1.0`) mencatat **5-fold CV ROC-AUC = `0,8495 ± 0,0132`** dan **PR-AUC = `0,6672`**, didampingi `LogisticRegression` P11 (`0,8461 ± 0,0125`, sangat cepat & mudah dijelaskan) serta mengungguli `DummyClassifier` (`0,5000`), `DecisionTree (max_depth=5)` (`0,8293`), dan `MLPClassifier (32,)` (`0,8398`).
- **Catatan Holdout Historis & Hasil Negatif:** Partisi `X_test_final` (`1.409` baris) sudah pernah dilihat pada P11–P13 sehingga dilabeli jujur sebagai **Holdout Historis** (tidak dipakai untuk *tuning*). Pada *paired bootstrap* 3.000 ulangan di holdout, keunggulan `GradientBoosting` atas `LogisticRegression` belum signifikan pada `ROC-AUC` (`+0,0035`) maupun biaya kesalahan pada `t = 0,30` (`$15.480` vs `$16.260`), namun signifikan pada `PR-AUC` (`+0,0230`). Segmen kontrak `Two year` masih memiliki `Recall 0,00%` pada `t = 0,30`.
