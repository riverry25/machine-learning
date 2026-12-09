# Provenance, Petunjuk Akses, dan Lisensi Dataset

## 1. Identitas Dataset
- **Nama Dataset:** *Telco Customer Churn Dataset* (`Telco-Customer-Churn.csv`)
- **Checksum Integritas (`SHA-256`):**
  - Unduhan biner langsung dari GitHub IBM (baris LF, `970.457` byte): `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`
  - Salinan kerja lokal berformat Windows CRLF (`977.501` byte): `88BE4B93FBE0CC83421AF1C503794C97C342ECA914C1576DB7C276E61D61358A`
- **Lokasi Relatif:** `data/raw/Telco-Customer-Churn.csv` (`read-only`, tidak dimodifikasi oleh skrip apapun)

## 2. Sumber Resmi dan Cara Memperoleh Dataset
1. **Repositori GitHub IBM ICP4D:**  
   `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
2. **Artikel Katalog IBM Community / Cognos Analytics:**  
   `https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113`
3. **Halaman Kaggle (BlastChar):**  
   `https://www.kaggle.com/datasets/blastchar/telco-customer-churn`

Jika `data/raw/Telco-Customer-Churn.csv` belum ada secara lokal, fungsi `load_raw_dataset()` pada `src/data_loader.py` dapat mengunduhnya otomatis dari URL resmi GitHub IBM di atas dan langsung memverifikasi kelengkapan kolom serta *checksum* SHA-256.

## 3. Pemisahan Lisensi Kode vs Izin Redistribusi Dataset
- **Lisensi Kode Repositori Sumber:** Repositori GitHub `IBM/telco-customer-churn-on-icp4d` menyertakan berkas lisensi **Apache License 2.0** untuk kode dan contoh implementasi repositori tersebut.
- **Status Lisensi Dataset:** Lisensi Apache License 2.0 pada repositori kode **tidak otomatis** membuktikan izin redistribusi komersial atas berkas CSV datanya. Tidak ditemukan berkas lisensi data terpisah di dalam repositori tersebut.
- **Pernyataan Kepatuhan:** **"Lisensi atau izin redistribusi dataset belum dapat diverifikasi secara independen."** Karena izin redistribusi berkas data tersendiri belum dapat dibuktikan, `data/raw/Telco-Customer-Churn.csv` tidak disertakan di dalam arsip distribusi `.zip` (`dist/241730056_Sayyid_Nur_Sabiq_Proyek_P14.zip`). Proyek ini hanya digunakan untuk riset akademik dan edukasi non-komersial dengan menyediakan tautan sumber resmi serta verifikasi integritas:
  - Menjalankan `python src/run_end_to_end.py` otomatis mengunduh berkas dari URL resmi GitHub IBM ke `data/raw/Telco-Customer-Churn.csv` apabila belum ada secara lokal.
  - Verifikasi *checksum* manual setelah mengunduh:
    - Windows PowerShell: `Get-FileHash data\raw\Telco-Customer-Churn.csv -Algorithm SHA256`
    - Linux / macOS: `sha256sum data/raw/Telco-Customer-Churn.csv`
    - Pastikan nilai hash sama persis dengan `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91` (berkas LF resmi GitHub IBM).

## 4. Ketentuan Privasi dan Atribusi
- Data berasal dari skenario contoh perusahaan telekomunikasi fiktif IBM Cognos Analytics dalam format *snapshot* statis tanpa tanggal kalender.
- Tidak mengandung *Personally Identifiable Information* (PII) seperti nama, alamat, atau nomor telepon; pengenal `customerID` langsung dibuang sebelum tahap pemodelan.
- Tidak ada kredensial, token API, ataupun kata sandi di dalam proyek ini.
