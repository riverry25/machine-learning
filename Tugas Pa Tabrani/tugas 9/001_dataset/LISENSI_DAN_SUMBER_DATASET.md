# LISENSI DAN SITASI SUMBER DATASET RESMI
**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Tugas:** Pertemuan 09 — *Reduksi Dimensi Menggunakan Principal Component Analysis (PCA)*  
**Mahasiswa:** Sayyid Nur Sabiq | **NIM:** 241730056 | **Kelas:** 5 INF B  

---

## 1. Identitas Dataset
* **Nama Dataset:** *Telco Customer Churn Dataset*
* **Format File:** Comma-Separated Values (`.csv`)
* **Ukuran Data Mentah:** 7.043 baris $\times$ 21 kolom
* **Ukuran Data Transformasi PCA:** 7.043 baris $\times$ 15 Komponen Utama (`Telco_Churn_P09_PCA_15_Komponen.csv`)
* **Status Berkas:** Legal, bebas hak cipta komersial rahasia, dan terbuka untuk penelitian ilmiah serta pengujian algoritma reduksi dimensi.

---

## 2. Sumber Resmi Dataset (Data Provenance)
1. **Penerbit Asli (Original Provider):**
   * **Institusi:** IBM Corporation / IBM Cognos Analytics Community
   * **Katalog:** *IBM Business Analytics Accelerator Catalog - Sample Data Sets*
   * **URL IBM:** [IBM Cognos Analytics Community Sample Data](https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113)

2. **Repositori Publik (Kaggle Benchmark):**
   * **Platform:** Kaggle Datasets
   * **Kurator:** BlastChar
   * **URL Kaggle:** [https://www.kaggle.com/datasets/blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---

## 3. Ketentuan Lisensi (License Terms)
* **Jenis Lisensi:** **Apache License 2.0 / Open Data Commons / Creative Commons CC0 (Public Domain Dedication)**
* **Hak Penggunaan:**
  - [x] Diizinkan penuh untuk eksperimen reduksi dimensi (PCA), dekomposisi matriks kovarians/SVD, dan evaluasi model klasifikasi.
  - [x] Diizinkan untuk diekstraksi, distandarisasi (*StandardScaler*), diproyeksikan ke ruang eigen, dan disimpan sebagai matriks komponen terkompresi.
  - [x] Bebas didistribusikan bersama berkas kode tugas akademik.

---

## 4. Perlindungan Data Pribadi (Privasi & Anonimitas)
* **Anonimisasi ID:** Kolom pengenal akun pelanggan (`customerID`) berupa kode acak alfanumerik terenkripsi tanpa arti personal.
* **Bebas Data Sensitif (No PII):** Tidak ada nama lengkap, nomor KTP, alamat tinggal, nomor kontak telepon asli, maupun data perbankan.
* Transformasi PCA yang menghasilkan kombinasi linier ortogonal memberikan lapisan privasi tambahan (*privacy-preserving projection*) karena data tidak lagi merepresentasikan nilai mentah atribut personal.

---

## 5. Format Sitasi Akademik Formal

### Format APA (American Psychological Association):
> IBM Corporation. (2019). *Telco Customer Churn: Sample data sets for customer retention analysis*. IBM Cognos Analytics Community. Retrieved November 13, 2026, from https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### Format IEEE:
> IBM Corp., "Telco Customer Churn Dataset," *IBM Business Analytics Accelerator*, 2019. [Online]. Available: https://www.kaggle.com/datasets/blastchar/telco-customer-churn. [Accessed: Nov. 13, 2026].
