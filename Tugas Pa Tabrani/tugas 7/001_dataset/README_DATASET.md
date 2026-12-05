# Dokumentasi Dataset: Tugas 07 (P07)
### Segmentasi Pelanggan Unsupervised Menggunakan K-Means dan Profil Klaster

**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Mahasiswa:** Sayyid Nur Sabiq | **NIM:** 241730056 | **Kelas:** 5 INF B  
**Tanggal Pengerjaan:** 13 November 2026  

---

## 1. Ringkasan Berkas Data di Folder Ini

Di dalam folder `001_dataset/`, tersimpan dua berkas dataset utama:

1. **`Telco-Customer-Churn.csv`** *(Dataset Mentah Asli)*  
   * **Sumber Data:** IBM Cognos Analytics Community / Kaggle Open Dataset
   * **Ukuran Dimensi:** 7.043 baris x 21 kolom (Data Tanpa Label Segmen)
   * **Karakteristik:** Berkas mentah apa adanya (*as-is*) yang memuat data demografi, langganan produk telekomunikasi, dan status churn pelanggan.

2. **`Telco_Churn_P07_Segmentasi_KMeans_Cluster.csv`** *(Dataset Hasil Olahan)*  
   * **Ukuran Dimensi:** 7.043 baris x 23 kolom (+2 kolom persona segmen)
   * **Karakteristik:** Berkas data yang telah diproses, dibersihkan, atau ditambah kolom evaluasinya sesuai fokus materi Pertemuan 07.

---

## 2. Tabel Perbandingan Cepat

| Parameter Perbandingan | Dataset Mentah Asli | Dataset Hasil Olahan |
| :--- | :--- | :--- |
| **Nama Berkas** | `Telco-Customer-Churn.csv` | `Telco_Churn_P07_Segmentasi_KMeans_Cluster.csv` |
| **Dimensi Data** | 7.043 baris x 21 kolom (Data Tanpa Label Segmen) | 7.043 baris x 23 kolom (+2 kolom persona segmen) |
| **Kolom customerID** | Kolom string mentah | Dipertahankan untuk mapping program CRM ke akun pelanggan |
| **Penanganan Nilai Kosong** | Terdapat 11 spasi pada `TotalCharges` | Fitur perilaku distandarisasi menggunakan StandardScaler |
| **Format Target / Label** | String 'Yes' / 'No' | Tidak menggunakan target supervisi (Unsupervised Learning) |
| **Kolom Tambahan / Olahan** | Tidak ada (hanya 21 kolom asli) | +2 kolom: ID Klaster (0, 1, 2) & Nama Profil Persona Klaster |
| **Fungsi Utama Modul** | Data acuan awal (*ground truth*) | Menghasilkan segmentasi pelanggan berbasis perilaku penggunaan dan finansial |

---

## 3. Rincian Perbedaan & Transformasi Data

### A. Kolom `Cluster_KMeans`
* Menampung nomor kelompok hasil klasterisasi K-Means (k=3) yang dibangun berdasarkan kombinasi 3 fitur perilaku: lama berlangganan (`tenure`), tagihan bulanan (`MonthlyCharges`), dan total biaya akumulatif (`TotalCharges`).

### B. Kolom `Nama_Profil_Klaster`
Mengubah penomoran klaster teknis menjadi persona pelanggan operasional untuk strategi bisnis CRM:
* **Klaster 0 — Pelanggan Baru Berisiko Tinggi:** Masa langganan singkat (rata-rata 10 bulan), kontrak bulanan, tingkat churn tertinggi (47,5%).
* **Klaster 1 — Pelanggan Loyal Bernilai Tinggi:** Masa langganan panjang (rata-rata 56 bulan), tagihan bulanan tinggi ($90+), tingkat churn sangat rendah (12,8%).
* **Klaster 2 — Pelanggan Hemat Layanan Dasar:** Masa langganan moderat (rata-rata 33 bulan), tagihan ekonomis ($20-$40), tingkat retensi stabil.

---

## 4. Jaminan Mutu Data & Anti-Leakage
* **Isolasi Prapemrosesan:** Seluruh transformasi (imputasi, standarisasi, maupun reduksi dimensi) hanya dipelajari dari data latih (*Train Set*) dan tidak pernah menyentuh data validasi/uji.
* **Perlindungan Privasi:** Data telah dianonimkan penuh dan bebas dari data pribadi sensitif (*No Personally Identifiable Information*).
* **Reproducibility 100%:** Seluruh perubahan data dapat direplikasi secara instan dengan menjalankan *notebook* [241730056_Sayyid_Nur_Sabiq_Tugas_P07.ipynb](../241730056_Sayyid_Nur_Sabiq_Tugas_P07.ipynb).

---
*Dokumen ini disusun sebagai panduan resmi pembacaan data pada modul tugas Pembelajaran Mesin.*
