# Dokumentasi Dataset: Tugas 10 (P10)
### Strategi Validasi Silang (Stratified K-Fold) dan Diagnosis Generalisasi Model

**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Mahasiswa:** Sayyid Nur Sabiq | **NIM:** 241730056 | **Kelas:** 5 INF B  
**Tanggal Pengerjaan:** 13 November 2026  

---

## 1. Ringkasan Berkas Data di Folder Ini

Di dalam folder `001_dataset/`, tersimpan dua berkas dataset utama:

1. **`Telco-Customer-Churn.csv`** *(Dataset Mentah Asli)*  
   * **Sumber Data:** IBM Cognos Analytics Community / Kaggle Open Dataset
   * **Ukuran Dimensi:** 7.043 baris x 21 kolom (Data Cross-Sectional Mentah)
   * **Karakteristik:** Berkas mentah apa adanya (*as-is*) yang memuat data demografi, langganan produk telekomunikasi, dan status churn pelanggan.

2. **`Telco_Churn_P10_Skema_Partisi_Validasi.csv`** *(Dataset Hasil Olahan)*  
   * **Ukuran Dimensi:** 7.043 baris x 23 kolom (+2 kolom protokol validasi)
   * **Karakteristik:** Berkas data yang telah diproses, dibersihkan, atau ditambah kolom evaluasinya sesuai fokus materi Pertemuan 10.

---

## 2. Tabel Perbandingan Cepat

| Parameter Perbandingan | Dataset Mentah Asli | Dataset Hasil Olahan |
| :--- | :--- | :--- |
| **Nama Berkas** | `Telco-Customer-Churn.csv` | `Telco_Churn_P10_Skema_Partisi_Validasi.csv` |
| **Dimensi Data** | 7.043 baris x 21 kolom (Data Cross-Sectional Mentah) | 7.043 baris x 23 kolom (+2 kolom protokol validasi) |
| **Kolom customerID** | Kolom string mentah | Dipertahankan sebagai penanda kepatuhan partisi per akun |
| **Penanganan Nilai Kosong** | Terdapat 11 spasi pada `TotalCharges` | Ditangani di dalam pipeline terisolasi pada setiap fold |
| **Format Target / Label** | String 'Yes' / 'No' | Status Churn ('Yes' / 'No') |
| **Kolom Tambahan / Olahan** | Tidak ada (hanya 21 kolom asli) | +2 kolom: Label Partisi Evaluasi & Penugasan Fold CV (1-5) |
| **Fungsi Utama Modul** | Data acuan awal (*ground truth*) | Transparansi skema validasi silang 5 lipatan dan isolasi test lockbox |

---

## 3. Rincian Perbedaan & Transformasi Data

### A. Kolom `Partisi_Evaluasi`
Memisahkan seluruh populasi data secara terstratifikasi ke dalam dua batas yang tegas:
* **`Development_Set` (5.634 akun / 80%):** Tempat seluruh eksperimen pemilihan algoritma, pipeline, dan cross-validation dijalankan.
* **`Test_Lockbox` (1.409 akun / 20%):** Brankas uji yang hanya dibuka satu kali di akhir riset untuk validasi final.

### B. Kolom `Fold_CV_Stratified`
* Membagi 5.634 data pengembangan ke dalam 5 lipatan independen (`Fold 1` sampai `Fold 5`).
* **Jaminan Keseimbangan:** Setiap fold memiliki ukuran seimbang ($N pprox 1.127$) dengan proporsi pelanggan churn terjaga konsisten di angka **26,51% s.d. 26,55%**.
* **Keandalan:** Menghasilkan rata-rata skor F1 validasi silang sebesar 0.6298 +/- 0.0225 yang terbukti akurat memprediksi performa uji sesungguhnya ($0,6176$).

---

## 4. Jaminan Mutu Data & Anti-Leakage
* **Isolasi Prapemrosesan:** Seluruh transformasi (imputasi, standarisasi, maupun reduksi dimensi) hanya dipelajari dari data latih (*Train Set*) dan tidak pernah menyentuh data validasi/uji.
* **Perlindungan Privasi:** Data telah dianonimkan penuh dan bebas dari data pribadi sensitif (*No Personally Identifiable Information*).
* **Reproducibility 100%:** Seluruh perubahan data dapat direplikasi secara instan dengan menjalankan *notebook* [241730056_Sayyid_Nur_Sabiq_Tugas_P10.ipynb](../241730056_Sayyid_Nur_Sabiq_Tugas_P10.ipynb).

---
*Dokumen ini disusun sebagai panduan resmi pembacaan data pada modul tugas Pembelajaran Mesin.*
