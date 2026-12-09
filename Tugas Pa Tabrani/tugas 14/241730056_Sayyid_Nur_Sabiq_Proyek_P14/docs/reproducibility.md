# Reproducibility Guide

## 1. Lingkungan Terverifikasi
Seluruh eksperimen dan pengujian proyek dijalankan dan diverifikasi pada:
- **Sistem Operasi Pengujian:** Windows
- **Minimum Versi Python:** **Python `>= 3.11`** (disyaratkan oleh `numpy==2.4.4`, `pandas==3.0.6`, dan `scikit-learn==1.9.1`)
- **Versi Python Lingkungan Uji:** `3.14.5` (dicatat sebagai lingkungan uji terpin untuk reproduksibilitas, bukan klaim versi terbaru)
- **Pustaka Utama (`requirements.txt`):**
  - `numpy==2.4.4`
  - `pandas==3.0.6`
  - `scikit-learn==1.9.1`
  - `scipy==1.17.1`
  - `matplotlib==3.10.9`
  - `seaborn==0.13.2`
  - `pytest==9.2.0`
  - `nbformat==5.11.1`
  - `nbclient==0.11.0`
  - `ipykernel==7.4.0`

## 2. Pengendalian Random Seed & Validasi Checksum
- Seluruh proses pembagian data (`train_test_split`), validasi silang luar & dalam (`StratifiedKFold`), *internal threshold calibration split* (`seed + fold_idx`), inisialisasi estimator, dan *paired bootstrap* (`3.000` ulangan) menggunakan basis **`SEED = 42`**.
- `load_raw_dataset()` melakukan **validasi aktif checksum SHA-256 kanonis (normalisasi LF)** terhadap nilai `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91` dan melempar `ValueError` jika berkas rusak atau termodifikasi.

## 3. Cara Menjalankan Ulang dari Lingkungan Bersih
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_end_to_end.py
python -m pytest tests/ -v
```
Skrip `src/run_end_to_end.py` otomatis mengunduh `data/raw/Telco-Customer-Churn.csv` dari sumber resmi GitHub IBM jika belum tersedia lokal, memvalidasi checksum kanonisnya, membangun seluruh direktori `outputs/`, menjalankan Nested CV + evaluasi holdout historis, menyimpan seluruh CSV ke `outputs/tables/`, 10 gambar PNG ke `outputs/figures/`, artefak model ke `outputs/models/`, prediksi ke `outputs/predictions/`, serta `experiment_config.json` dan `experiment_log.json`.
