# Dokumentasi Dataset: Tugas 04 (P04)
### Regresi Linear, Regularisasi (Ridge/Lasso), dan Analisis Nilai Tagihan Bulanan

**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Mahasiswa:** Sayyid Nur Sabiq | **NIM:** 241730056 | **Kelas:** 5 INF B  
**Tanggal Pengerjaan:** 13 November 2026  

---

## 1. Ringkasan Berkas Data di Folder Ini

Di dalam folder `001_dataset/`, tersimpan dua berkas dataset utama:

1. **`Telco-Customer-Churn.csv`** *(Dataset Mentah Asli)*  
   * **Sumber Data:** IBM Cognos Analytics Community / Kaggle Open Dataset
   * **Ukuran Dimensi:** 7.043 baris x 21 kolom (Studi Kasus Klasifikasi)
   * **Karakteristik:** Berkas mentah apa adanya (*as-is*) yang memuat data demografi, langganan produk telekomunikasi, dan status churn pelanggan.

2. **`Telco_Churn_P04_Regresi_MonthlyCharges.csv`** *(Dataset Hasil Olahan)*  
   * **Ukuran Dimensi:** 7.043 baris x 9 kolom (Studi Kasus Regresi Finansial)
   * **Karakteristik:** Berkas data yang telah diproses, dibersihkan, atau ditambah kolom evaluasinya sesuai fokus materi Pertemuan 04.

---

## 2. Tabel Perbandingan Cepat

| Parameter Perbandingan | Dataset Mentah Asli | Dataset Hasil Olahan |
| :--- | :--- | :--- |
| **Nama Berkas** | `Telco-Customer-Churn.csv` | `Telco_Churn_P04_Regresi_MonthlyCharges.csv` |
| **Dimensi Data** | 7.043 baris x 21 kolom (Studi Kasus Klasifikasi) | 7.043 baris x 9 kolom (Studi Kasus Regresi Finansial) |
| **Kolom customerID** | Kolom string mentah | Dipertahankan untuk pencocokan tagihan per pelanggan |
| **Penanganan Nilai Kosong** | Terdapat 11 spasi pada `TotalCharges` | Fitur TotalCharges dibuang untuk menghindari target leakage |
| **Format Target / Label** | String 'Yes' / 'No' | Nilai tagihan kontinu `MonthlyCharges` (18.25 s.d. 118.75) |
| **Kolom Tambahan / Olahan** | Tidak ada (hanya 21 kolom asli) | +2 kolom estimasi: `Prediksi_MonthlyCharges` & `Residual_Error` |
| **Fungsi Utama Modul** | Data acuan awal (*ground truth*) | Audit akurasi penagihan dan pengujian asumsi residual regresi linear |

---

## 3. Rincian Perbedaan & Transformasi Data

### A. Pengalihan Paradigma ke Kasus Regresi Kontinu
* **Tujuan Bisnis:** Memprediksi beban tagihan bulanan pelanggan (`MonthlyCharges`) berdasarkan kombinasi portofolio layanan internet, telepon, dan add-on yang diaktifkan.
* **Pencegahan Kebocoran Target:** Kolom `TotalCharges` dan `Churn` sengaja dieliminasi dari data pelatihan karena nilainya berkorelasi langsung dengan akumulasi tagihan bulanan.

### B. Kolom Evaluasi `Prediksi_MonthlyCharges` dan `Residual_Error`
* **`Prediksi_MonthlyCharges`:** Nilai estimasi biaya tagihan bulanan yang dihasilkan oleh model regresi linier teregularisasi.
* **`Residual_Error`:** Selisih antara nilai riil tagihan dikurangi nilai prediksi (galat e = y_aktual - y_prediksi).
* **Hasil Temuan:** Model mencapai R2 = 0.9988 dengan rata-rata galat mutlak (MAE) hanya USD 0.79, membuktikan bahwa tagihan telekomunikasi tersusun secara linier-aditif dari tarif per layanan.

---

## 4. Jaminan Mutu Data & Anti-Leakage
* **Isolasi Prapemrosesan:** Seluruh transformasi (imputasi, standarisasi, maupun reduksi dimensi) hanya dipelajari dari data latih (*Train Set*) dan tidak pernah menyentuh data validasi/uji.
* **Perlindungan Privasi:** Data telah dianonimkan penuh dan bebas dari data pribadi sensitif (*No Personally Identifiable Information*).
* **Reproducibility 100%:** Seluruh perubahan data dapat direplikasi secara instan dengan menjalankan *notebook* [241730056_Sayyid_Nur_Sabiq_Tugas_P04.ipynb](../241730056_Sayyid_Nur_Sabiq_Tugas_P04.ipynb).

---
*Dokumen ini disusun sebagai panduan resmi pembacaan data pada modul tugas Pembelajaran Mesin.*
