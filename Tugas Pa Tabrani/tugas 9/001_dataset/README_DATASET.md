# Dokumentasi Dataset: Tugas 09 (P09)
### Reduksi Dimensi Fitur Menggunakan Principal Component Analysis (PCA)

**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Mahasiswa:** Sayyid Nur Sabiq | **NIM:** 241730056 | **Kelas:** 5 INF B  
**Tanggal Pengerjaan:** 13 November 2026  

---

## 1. Ringkasan Berkas Data di Folder Ini

Di dalam folder `001_dataset/`, tersimpan dua berkas dataset utama:

1. **`Telco-Customer-Churn.csv`** *(Dataset Mentah Asli)*  
   * **Sumber Data:** IBM Cognos Analytics Community / Kaggle Open Dataset
   * **Ukuran Dimensi:** 7.043 baris x 21 kolom (Setara 30 Fitur Setelah One-Hot)
   * **Karakteristik:** Berkas mentah apa adanya (*as-is*) yang memuat data demografi, langganan produk telekomunikasi, dan status churn pelanggan.

2. **`Telco_Churn_P09_PCA_15_Komponen.csv`** *(Dataset Hasil Olahan)*  
   * **Ukuran Dimensi:** 7.043 baris x 17 kolom (15 Komponen Utama + ID & Churn)
   * **Karakteristik:** Berkas data yang telah diproses, dibersihkan, atau ditambah kolom evaluasinya sesuai fokus materi Pertemuan 09.

---

## 2. Tabel Perbandingan Cepat

| Parameter Perbandingan | Dataset Mentah Asli | Dataset Hasil Olahan |
| :--- | :--- | :--- |
| **Nama Berkas** | `Telco-Customer-Churn.csv` | `Telco_Churn_P09_PCA_15_Komponen.csv` |
| **Dimensi Data** | 7.043 baris x 21 kolom (Setara 30 Fitur Setelah One-Hot) | 7.043 baris x 17 kolom (15 Komponen Utama + ID & Churn) |
| **Kolom customerID** | Kolom string mentah | Dipertahankan untuk melacak proyeksi ruang komponen per akun |
| **Penanganan Nilai Kosong** | Terdapat 11 spasi pada `TotalCharges` | Diproses dalam pipeline scaling sebelum dekomposisi matriks |
| **Format Target / Label** | String 'Yes' / 'No' | Status Churn ('Yes' / 'No') dipertahankan untuk komparasi |
| **Kolom Tambahan / Olahan** | Tidak ada (hanya 21 kolom asli) | 15 Komponen Utama ortogonal (`PC1` s.d. `PC15`) |
| **Fungsi Utama Modul** | Data acuan awal (*ground truth*) | Reduksi dimensi 50%, eliminasi multikolinearitas, dan percepatan inferensi |

---

## 3. Rincian Perbedaan & Transformasi Data

### A. Transformasi 15 Komponen Utama (`PC1` s.d. `PC15`)
* **Kompresi Informasi:** Mereduksi 30 dimensi fitur masukan menjadi 15 dimensi komponen ortogonal independen.
* **Retensi Variansi Kumulatif:** 15 komponen ini berhasil mempertahankan **91,82%** dari seluruh informasi variansi data mentah.
* **Eliminasi Dimensi Redundan:** 8 dimensi fitur dengan nilai eigen nol (akibat multikolinearitas biner sempurna) otomatis tereliminasi secara matematis.

### B. Manfaat Operasional dan Trade-Off Bisnis
* **Keunggulan:** Kecepatan inferensi komputasi meningkat 2x lipat dan privasi data lebih terlindungi karena atribut asli terproyeksi ke kombinasi linier abstrak.
* **Trade-Off:** Hilangnya keterbacaan langsung per kolom asli bagi manajemen non-teknis (bobot model kini merujuk pada campuran aljabar PC).

---

## 4. Jaminan Mutu Data & Anti-Leakage
* **Isolasi Prapemrosesan:** Seluruh transformasi (imputasi, standarisasi, maupun reduksi dimensi) hanya dipelajari dari data latih (*Train Set*) dan tidak pernah menyentuh data validasi/uji.
* **Perlindungan Privasi:** Data telah dianonimkan penuh dan bebas dari data pribadi sensitif (*No Personally Identifiable Information*).
* **Reproducibility 100%:** Seluruh perubahan data dapat direplikasi secara instan dengan menjalankan *notebook* [241730056_Sayyid_Nur_Sabiq_Tugas_P09.ipynb](../241730056_Sayyid_Nur_Sabiq_Tugas_P09.ipynb).

---
*Dokumen ini disusun sebagai panduan resmi pembacaan data pada modul tugas Pembelajaran Mesin.*
