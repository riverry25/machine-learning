# Provenance, Petunjuk Akses, dan Lisensi Dataset

- **Nama Dataset:** *Telco Customer Churn Dataset* (`Telco-Customer-Churn.csv`)
- **Sumber Resmi & Cara Memperoleh Data:**
  1. **Repositori GitHub IBM ICP4D:**  
     `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
  2. **Halaman Katalog IBM Cognos Analytics:**  
     `https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113`
  3. **Repositori Publik Kaggle (BlastChar):**  
     `https://www.kaggle.com/datasets/blastchar/telco-customer-churn`
- **Petunjuk Reproduksi Tanpa Mengubah Data Mentah:**
  - Berkas `data/raw/Telco-Customer-Churn.csv` bersifat **read-only / tidak dimodifikasi**.
  - Apabila berkas `data/raw/Telco-Customer-Churn.csv` belum tersedia secara lokal, skrip `src/churn_pipeline.py` maupun notebook `241730056_Sayyid_Nur_Sabiq_P14_TugasML.ipynb` otomatis mengunduhnya dari tautan GitHub resmi IBM di atas ke `data/raw/Telco-Customer-Churn.csv`.
- **Karakteristik & Status Privasi:**
  - Ukuran: `7.043` baris × `21` kolom (`19` fitur masukan + `customerID` + target `Churn`).
  - Data contoh perusahaan telekomunikasi fiktif berupa *snapshot* satu waktu tanpa tanggal kalender; `customerID` bersifat pengenal anonim tanpa informasi identitas pribadi (PII) dan langsung dihapus sebelum pemodelan.
- **Status Lisensi:**
  - Repositori GitHub IBM tempat berkas diambil berlisensi **Apache License 2.0**, sedangkan berkas lisensi data terpisah tidak ditemukan pada repositori tersebut. Data hanya digunakan untuk riset akademik dan edukasi non-komersial.
