# Dokumentasi Dataset: Tugas 06 (P06)
### Klasifikasi Non-Parametrik: Perbandingan K-Nearest Neighbors dan Decision Tree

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

2. **`Telco_Churn_P06_Klasifikasi_KNN_DecisionTree.csv`** *(Dataset Hasil Olahan)*  
   * **Ukuran Dimensi:** 7.043 baris x 9 kolom (Set Uji Terkunci)
   * **Karakteristik:** Berkas data yang telah diproses, dibersihkan, atau ditambah kolom evaluasinya sesuai fokus materi Pertemuan 06.

---

## 2. Tabel Perbandingan Cepat

| Parameter Perbandingan | Dataset Mentah Asli | Dataset Hasil Olahan |
| :--- | :--- | :--- |
| **Nama Berkas** | `Telco-Customer-Churn.csv` | `Telco_Churn_P06_Klasifikasi_KNN_DecisionTree.csv` |
| **Dimensi Data** | 7.043 baris x 21 kolom | 7.043 baris x 9 kolom (Set Uji Terkunci) |
| **Kolom customerID** | Kolom string mentah | Dipertahankan sebagai kunci identifikasi sampel uji |
| **Penanganan Nilai Kosong** | Terdapat 11 spasi pada `TotalCharges` | Ditangani secara otomatis di dalam pipeline model |
| **Format Target / Label** | String 'Yes' / 'No' | Status Churn aktual ('Yes' / 'No') |
| **Kolom Tambahan / Olahan** | Tidak ada (hanya 21 kolom asli) | +4 kolom: Prediksi & Probabilitas Risiko (KNN & Decision Tree) |
| **Fungsi Utama Modul** | Data acuan awal (*ground truth*) | Membandingkan keandalan model berbasis jarak (KNN) vs pohon keputusan |

---

## 3. Rincian Perbedaan & Transformasi Data

### A. Perbandingan Model Berbasis Jarak vs Pohon
* **Model KNN (k=11):** Mengklasifikasikan risiko churn berdasarkan kedekatan jarak fitur dengan 11 tetangga terdekat di ruang terstandarisasi.
* **Model Decision Tree (Kedalaman Teratur `max_depth=5`):** Menghasilkan aturan keputusan transparan berbasis percabangan jenis kontrak dan masa berlangganan.

### B. Penambahan Kolom Prediksi dan Probabilitas
* **`Prediksi_KNN` & `Prob_Churn_KNN`:** Tebakan biner dan nilai probabilitas risiko churn dari algoritma KNN.
* **`Prediksi_DecisionTree` & `Prob_Churn_DecisionTree`:** Tebakan biner dan nilai probabilitas risiko dari Pohon Keputusan.
* **Kesimpulan Kinerja:** Decision Tree dengan bobot kelas seimbang (*balanced*) mencapai Recall **80,75%**, jauh lebih unggul dalam menangkap pelanggan berisiko churn dibanding KNN.

---

## 4. Jaminan Mutu Data & Anti-Leakage
* **Isolasi Prapemrosesan:** Seluruh transformasi (imputasi, standarisasi, maupun reduksi dimensi) hanya dipelajari dari data latih (*Train Set*) dan tidak pernah menyentuh data validasi/uji.
* **Perlindungan Privasi:** Data telah dianonimkan penuh dan bebas dari data pribadi sensitif (*No Personally Identifiable Information*).
* **Reproducibility 100%:** Seluruh perubahan data dapat direplikasi secara instan dengan menjalankan *notebook* [241730056_Sayyid_Nur_Sabiq_Tugas_P06.ipynb](../241730056_Sayyid_Nur_Sabiq_Tugas_P06.ipynb).

---
*Dokumen ini disusun sebagai panduan resmi pembacaan data pada modul tugas Pembelajaran Mesin.*
