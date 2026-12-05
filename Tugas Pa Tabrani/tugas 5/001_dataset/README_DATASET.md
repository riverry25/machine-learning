# Dokumentasi Dataset: Tugas 05 (P05)
### Evaluasi Regresi Multi-Metrik dan Analisis Galat per Sub-Grup Pelanggan

**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Mahasiswa:** Sayyid Nur Sabiq | **NIM:** 241730056 | **Kelas:** 5 INF B  
**Tanggal Pengerjaan:** 13 November 2026  

---

## 1. Ringkasan Berkas Data di Folder Ini

Di dalam folder `001_dataset/`, tersimpan dua berkas dataset utama:

1. **`Telco-Customer-Churn.csv`** *(Dataset Mentah Asli)*  
   * **Sumber Data:** IBM Cognos Analytics Community / Kaggle Open Dataset
   * **Ukuran Dimensi:** 7.043 baris x 21 kolom
   * **Karakteristik:** Berkas mentah apa adanya (*as-is*) yang memuat data demografi, langganan produk telekomunikasi, dan status churn pelanggan.

2. **`Telco_Churn_P05_Regresi_Analisis_Segmen.csv`** *(Dataset Hasil Olahan)*  
   * **Ukuran Dimensi:** 7.043 baris x 13 kolom (+4 kolom segmen audit)
   * **Karakteristik:** Berkas data yang telah diproses, dibersihkan, atau ditambah kolom evaluasinya sesuai fokus materi Pertemuan 05.

---

## 2. Tabel Perbandingan Cepat

| Parameter Perbandingan | Dataset Mentah Asli | Dataset Hasil Olahan |
| :--- | :--- | :--- |
| **Nama Berkas** | `Telco-Customer-Churn.csv` | `Telco_Churn_P05_Regresi_Analisis_Segmen.csv` |
| **Dimensi Data** | 7.043 baris x 21 kolom | 7.043 baris x 13 kolom (+4 kolom segmen audit) |
| **Kolom customerID** | Kolom string mentah | Dipertahankan untuk melacak akun per segmen |
| **Penanganan Nilai Kosong** | Terdapat 11 spasi pada `TotalCharges` | Bersih dan terstandarisasi |
| **Format Target / Label** | String 'Yes' / 'No' | Nilai tagihan kontinu `MonthlyCharges` |
| **Kolom Tambahan / Olahan** | Tidak ada (hanya 21 kolom asli) | +4 kolom: 3 segmen demografi/kontrak & 1 kategori galat |
| **Fungsi Utama Modul** | Data acuan awal (*ground truth*) | Audit keadilan performa model (disaggregated error analysis) lintas sub-kelompok |

---

## 3. Rincian Perbedaan & Transformasi Data

### A. Penambahan Kolom Segmentasi Layanan
Untuk memastikan model tidak memiliki bias performa pada kelompok pelanggan tertentu, ditambahkan kolom subgrup:
* **`Segmen_Kontrak`:** Membedakan pelanggan kontrak bulanan (*Month-to-month*) dengan kontrak jangka panjang (1 atau 2 tahun).
* **`Segmen_Internet`:** Membedakan pengguna koneksi *Fiber Optic*, *DSL*, dan *Tanpa Internet*.
* **`Segmen_Senior`:** Membedakan pelanggan lansia (*Senior Citizen*) dengan pelanggan non-lansia.

### B. Kolom `Kategori_Galat`
* Mengelompokkan pelanggan ke dalam dua kategori akurasi penagihan:
  1. **Galat Wajar (|galat| <= USD 2.0):** Mayoritas akun (92,4%) dengan prediksi sangat presisi.
  2. **Galat Tinggi (|galat| > USD 2.0):** Terkonsentrasi pada pengguna *Fiber Optic* yang memiliki banyak paket add-on dinamis.

---

## 4. Jaminan Mutu Data & Anti-Leakage
* **Isolasi Prapemrosesan:** Seluruh transformasi (imputasi, standarisasi, maupun reduksi dimensi) hanya dipelajari dari data latih (*Train Set*) dan tidak pernah menyentuh data validasi/uji.
* **Perlindungan Privasi:** Data telah dianonimkan penuh dan bebas dari data pribadi sensitif (*No Personally Identifiable Information*).
* **Reproducibility 100%:** Seluruh perubahan data dapat direplikasi secara instan dengan menjalankan *notebook* [241730056_Sayyid_Nur_Sabiq_Tugas_P05.ipynb](../241730056_Sayyid_Nur_Sabiq_Tugas_P05.ipynb).

---
*Dokumen ini disusun sebagai panduan resmi pembacaan data pada modul tugas Pembelajaran Mesin.*
