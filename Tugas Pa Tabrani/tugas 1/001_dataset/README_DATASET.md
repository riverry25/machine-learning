# Dokumentasi Dataset: Tugas 01 (P01)
### Problem Framing, Analisis Unit Bisnis, dan Evaluasi Baseline Heuristik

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

2. **`Telco_Churn_P01_Heuristik_Baseline.csv`** *(Dataset Hasil Olahan)*  
   * **Ukuran Dimensi:** 7.043 baris x 23 kolom (+2 kolom)
   * **Karakteristik:** Berkas data yang telah diproses, dibersihkan, atau ditambah kolom evaluasinya sesuai fokus materi Pertemuan 01.

---

## 2. Tabel Perbandingan Cepat

| Parameter Perbandingan | Dataset Mentah Asli | Dataset Hasil Olahan |
| :--- | :--- | :--- |
| **Nama Berkas** | `Telco-Customer-Churn.csv` | `Telco_Churn_P01_Heuristik_Baseline.csv` |
| **Dimensi Data** | 7.043 baris x 21 kolom | 7.043 baris x 23 kolom (+2 kolom) |
| **Kolom customerID** | Kolom string mentah | Dipertahankan sebagai kunci pelacak akun |
| **Penanganan Nilai Kosong** | Terdapat 11 spasi pada `TotalCharges` | Spasi kosong pada TotalCharges diidentifikasi untuk audit |
| **Format Target / Label** | String 'Yes' / 'No' | Status Churn ('Yes' / 'No') |
| **Kolom Tambahan / Olahan** | Tidak ada (hanya 21 kolom asli) | +2 kolom: Prediksi Heuristik CRM & Kategori Evaluasi |
| **Fungsi Utama Modul** | Data acuan awal (*ground truth*) | Mengukur kinerja awal strategi bisnis non-ML sebagai patokan pembanding |

---

## 3. Rincian Perbedaan & Transformasi Data

### A. Kolom `Baseline_Prediksi_Heuristik`
Menampung hasil tebakan *churn* berbasis aturan bisnis CRM yang umum diterapkan di industri telekomunikasi:
* **Logika Aturan Bisnis:** Pelanggan dengan kontrak bulanan (*Month-to-month*) dan masa langganan <= 12 bulan diprediksi akan berhenti (**Yes**). Pelanggan lainnya diprediksi bertahan (**No**).
* **Tujuan Pengujian:** Mengetahui efektivitas aturan konvensional sebelum digantikan oleh model Machine Learning.

### B. Kolom `Kategori_Evaluasi_Baseline`
Mengelompokkan kecocokan antara tebakan aturan bisnis terhadap kondisi aktual di lapangan:
* **True Positive (TP) — 1.024 pelanggan:** Pelanggan yang benar-benar berhenti dan berhasil terdeteksi.
* **False Positive (FP) — 2.339 pelanggan:** Pelanggan setia yang keliru ditebak berhenti (pemborosan anggaran promo).
* **False Negative (FN) — 845 pelanggan:** Pelanggan yang berhenti tetapi luput dari deteksi (kehilangan pendapatan).
* **True Negative (TN) — 2.835 pelanggan:** Pelanggan setia yang diprediksi dengan benar.

---

## 4. Jaminan Mutu Data & Anti-Leakage
* **Isolasi Prapemrosesan:** Seluruh transformasi (imputasi, standarisasi, maupun reduksi dimensi) hanya dipelajari dari data latih (*Train Set*) dan tidak pernah menyentuh data validasi/uji.
* **Perlindungan Privasi:** Data telah dianonimkan penuh dan bebas dari data pribadi sensitif (*No Personally Identifiable Information*).
* **Reproducibility 100%:** Seluruh perubahan data dapat direplikasi secara instan dengan menjalankan *notebook* [241730056_Sayyid_Nur_Sabiq_Tugas_P01.ipynb](../241730056_Sayyid_Nur_Sabiq_Tugas_P01.ipynb).

---
*Dokumen ini disusun sebagai panduan resmi pembacaan data pada modul tugas Pembelajaran Mesin.*
