# Dokumentasi Dataset: Tugas 03 (P03)
### Audit Kualitas Data, Preprocessing Pipeline, dan Pencegahan Data Leakage

**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Mahasiswa:** Sayyid Nur Sabiq | **NIM:** 241730056 | **Kelas:** 5 INF B  
**Tanggal Pengerjaan:** 13 November 2026  

---

## 1. Ringkasan Berkas Data di Folder Ini

Di dalam folder `001_dataset/`, tersimpan dua berkas dataset utama:

1. **`Telco-Customer-Churn.csv`** *(Dataset Mentah Asli)*  
   * **Sumber Data:** IBM Cognos Analytics Community / Kaggle Open Dataset
   * **Ukuran Dimensi:** 7.043 baris x 21 kolom (Fitur Mentah Heterogen)
   * **Karakteristik:** Berkas mentah apa adanya (*as-is*) yang memuat data demografi, langganan produk telekomunikasi, dan status churn pelanggan.

2. **`Telco_Churn_P03_Preprocessed_Pipeline.csv`** *(Dataset Hasil Olahan)*  
   * **Ukuran Dimensi:** 7.043 baris x 32 kolom (+11 kolom bersih)
   * **Karakteristik:** Berkas data yang telah diproses, dibersihkan, atau ditambah kolom evaluasinya sesuai fokus materi Pertemuan 03.

---

## 2. Tabel Perbandingan Cepat

| Parameter Perbandingan | Dataset Mentah Asli | Dataset Hasil Olahan |
| :--- | :--- | :--- |
| **Nama Berkas** | `Telco-Customer-Churn.csv` | `Telco_Churn_P03_Preprocessed_Pipeline.csv` |
| **Dimensi Data** | 7.043 baris x 21 kolom (Fitur Mentah Heterogen) | 7.043 baris x 32 kolom (+11 kolom bersih) |
| **Kolom customerID** | Kolom string mentah | Disimpan terpisah di akhir tabel sebagai acuan audit |
| **Penanganan Nilai Kosong** | Terdapat 11 spasi pada `TotalCharges` | 11 spasi kosong TotalCharges diimputasi nilai tengah (median) |
| **Format Target / Label** | String 'Yes' / 'No' | Target biner Churn_Target terisolasi dari proses fit |
| **Kolom Tambahan / Olahan** | Tidak ada (hanya 21 kolom asli) | 30 kolom fitur numerik hasil encoding One-Hot & scaling |
| **Fungsi Utama Modul** | Data acuan awal (*ground truth*) | Menghasilkan data bersih siap latih yang 100% bebas kebocoran (zero leakage) |

---

## 3. Rincian Perbedaan & Transformasi Data

### A. Penanganan 11 Baris Spasi Kosong `TotalCharges`
* **Temuan Audit:** Seluruh 11 pelanggan dengan `TotalCharges` berupa spasi memiliki masa langganan `tenure = 0` (pelanggan baru mendaftar yang belum melewati siklus penagihan pertama).
* **Tindakan Higienis:** Nilai spasi diubah menjadi format angka dan diimputasi menggunakan nilai tengah (*median*) yang dihitung murni dari data latih, tanpa menyentuh data validasi/uji.

### B. Rekayasa Fitur via ColumnTransformer Pipeline
* **Standarisasi Numerik:** 4 fitur numerik (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`) diskalakan menggunakan `StandardScaler` (rata-rata = 0, simpangan baku = 1).
* **One-Hot Encoding Kategorikal:** 15 fitur kategori diubah menjadi kolom biner dengan parameter `drop='first'` guna mengeliminasi korelasi redundan (*dummy variable trap*), menghasilkan total 30 fitur prediktor bersih.

---

## 4. Jaminan Mutu Data & Anti-Leakage
* **Isolasi Prapemrosesan:** Seluruh transformasi (imputasi, standarisasi, maupun reduksi dimensi) hanya dipelajari dari data latih (*Train Set*) dan tidak pernah menyentuh data validasi/uji.
* **Perlindungan Privasi:** Data telah dianonimkan penuh dan bebas dari data pribadi sensitif (*No Personally Identifiable Information*).
* **Reproducibility 100%:** Seluruh perubahan data dapat direplikasi secara instan dengan menjalankan *notebook* [241730056_Sayyid_Nur_Sabiq_Tugas_P03.ipynb](../241730056_Sayyid_Nur_Sabiq_Tugas_P03.ipynb).

---
*Dokumen ini disusun sebagai panduan resmi pembacaan data pada modul tugas Pembelajaran Mesin.*
