# Reproducibility Guide

## 1. Lingkungan Terverifikasi
Seluruh eksperimen dan pengujian proyek dijalankan dan diverifikasi pada:
- **Sistem Operasi Pengujian:** Windows
- **Versi Python:** `3.14.5` (kompatibel dengan Python `>= 3.10`)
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

## 2. Pengendalian Random Seed
- Seluruh proses pembagian data (`train_test_split`), validasi silang luar & dalam (`StratifiedKFold`), inisialisasi bobot/estimator, dan *paired bootstrap* (`3.000` ulangan) menggunakan **`SEED = 42`**.
- Pengaturan `random.seed(42)` dan `np.random.seed(42)` dijalankan di awal `src/run_end_to_end.py` dan di sel awal notebook.

## 3. Cara Menjalankan Ulang dari Lingkungan Bersih
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_end_to_end.py
python -m pytest tests/ -v
```
Skrip `src/run_end_to_end.py` otomatis membangun seluruh direktori `outputs/`, membaca `data/raw/Telco-Customer-Churn.csv` secara *read-only*, menjalankan Nested CV serta evaluasi holdout historis, menyimpan seluruh CSV ke `outputs/tables/`, 10 gambar PNG ke `outputs/figures/`, artefak model ke `outputs/models/`, prediksi ke `outputs/predictions/`, serta `experiment_config.json` dan `experiment_log.json`.
