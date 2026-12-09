# Provenance, Petunjuk Akses, Validasi Checksum, dan Lisensi Dataset

## 1. Identitas Dataset & Validasi Checksum (`SHA-256`)
- **Nama Dataset:** *Telco Customer Churn Dataset* (`Telco-Customer-Churn.csv`)
- **Checksum Kanonis (Normalisasi Akhir Baris LF, `970.457` byte — Divalidasi Aktif oleh `src/data_loader.py`):**  
  `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`
- **Raw Hash Salinan Kerja Windows CRLF (`977.501` byte — Dicatat Terpisah pada `split_manifest.json`):**  
  `88BE4B93FBE0CC83421AF1C503794C97C342ECA914C1576DB7C276E61D61358A`
- **Lokasi Relatif Kerja:** `data/raw/Telco-Customer-Churn.csv` (`read-only`, tidak dimodifikasi oleh skrip apapun)

## 2. Sumber Resmi dan Cara Memperoleh Dataset
1. **Repositori GitHub IBM ICP4D (URL Unduhan Biner Resmi):**  
   `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
2. **Dokumentasi Resmi IBM Cognos Analytics (Definisi Target `Churn`):**  
   `https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn`
3. **Halaman Kaggle (BlastChar):**  
   `https://www.kaggle.com/datasets/blastchar/telco-customer-churn`

## 3. Pemisahan Lisensi Kode vs Izin Redistribusi Dataset
- **Lisensi Kode Repositori Sumber:** Repositori GitHub `IBM/telco-customer-churn-on-icp4d` menyertakan **Apache License 2.0** untuk kode dan contoh implementasi.
- **Status Lisensi Dataset:** Lisensi kode tersebut **tidak otomatis** memberikan izin redistribusi berkas CSV datanya, dan tidak ditemukan berkas lisensi data terpisah di repositori tersebut.
- **Pernyataan Kepatuhan:** **"Lisensi atau izin redistribusi dataset belum dapat diverifikasi secara independen."** Oleh karena itu, **`data/raw/Telco-Customer-Churn.csv` dikecualikan secara tegas dari arsip `.zip` distribusi (`dist/241730056_Sayyid_Nur_Sabiq_Proyek_P14.zip`)**.
- **Cara Memperoleh & Memverifikasi Secara Otomatis / Manual:**
  - Menjalankan `python src/run_end_to_end.py` otomatis mengunduh biner asli dari URL resmi GitHub IBM ke `data/raw/Telco-Customer-Churn.csv` dan **langsung memvalidasi checksum kanonis LF** (melempar `ValueError` jika tidak cocok).
  - Verifikasi manual setelah mengunduh dari GitHub IBM:
    - Windows PowerShell: `Get-FileHash data\raw\Telco-Customer-Churn.csv -Algorithm SHA256`
    - Linux / macOS: `sha256sum data/raw/Telco-Customer-Churn.csv`
    - Cocokkan dengan `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`.

## 4. Karakteristik Privasi dan Definisi Target
- Menurut dokumentasi resmi IBM, kolom `Churn` menandai apakah pelanggan telah meninggalkan perusahaan dalam bulan terakhir pada skenario telekomunikasi fiktif (*snapshot* tanpa *timestamp*).
- Tidak memuat PII (nama, alamat, nomor telepon); `customerID` dibuang sebelum pemodelan; tidak ada kredensial atau token di dalam proyek.
