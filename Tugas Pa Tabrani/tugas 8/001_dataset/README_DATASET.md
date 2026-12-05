# Dokumentasi Dataset: Tugas 08 (P08)
### Ujian Tengah Semester (UTS): Audit Alur Kerja Integratif dan Evaluasi Test Lockbox

**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Mahasiswa:** Sayyid Nur Sabiq | **NIM:** 241730056 | **Kelas:** 5 INF B  
**Tanggal Pengerjaan:** 13 November 2026  

---

## 1. Ringkasan Berkas Data di Folder Ini

Di dalam folder `001_dataset/`, tersimpan dua berkas dataset utama:

1. **`Telco-Customer-Churn.csv`** *(Dataset Mentah Asli)*  
   * **Sumber Data:** IBM Cognos Analytics Community / Kaggle Open Dataset
   * **Ukuran Dimensi:** 7.043 baris x 21 kolom (Data Mentah Awal)
   * **Karakteristik:** Berkas mentah apa adanya (*as-is*) yang memuat data demografi, langganan produk telekomunikasi, dan status churn pelanggan.

2. **`Telco_Churn_P08_Evaluasi_Akhir_UTS.csv`** *(Dataset Hasil Olahan)*  
   * **Ukuran Dimensi:** 7.043 baris x 10 kolom (Data Audit Integratif)
   * **Karakteristik:** Berkas data yang telah diproses, dibersihkan, atau ditambah kolom evaluasinya sesuai fokus materi Pertemuan 08.

---

## 2. Tabel Perbandingan Cepat

| Parameter Perbandingan | Dataset Mentah Asli | Dataset Hasil Olahan |
| :--- | :--- | :--- |
| **Nama Berkas** | `Telco-Customer-Churn.csv` | `Telco_Churn_P08_Evaluasi_Akhir_UTS.csv` |
| **Dimensi Data** | 7.043 baris x 21 kolom (Data Mentah Awal) | 7.043 baris x 10 kolom (Data Audit Integratif) |
| **Kolom customerID** | Kolom string mentah | Dipertahankan sebagai kunci verifikasi audit pengujian final |
| **Penanganan Nilai Kosong** | Terdapat 11 spasi pada `TotalCharges` | Audit menyeluruh terhadap missing value & duplikasi |
| **Format Target / Label** | String 'Yes' / 'No' | Status Churn aktual ('Yes' / 'No') |
| **Kolom Tambahan / Olahan** | Tidak ada (hanya 21 kolom asli) | +5 kolom: Status Partisi, Prediksi Model, & Probabilitas Risiko |
| **Fungsi Utama Modul** | Data acuan awal (*ground truth*) | Membuktikan kepatuhan integritas alur kerja ML dan evaluasi data uji terkunci |

---

## 3. Rincian Perbedaan & Transformasi Data

### A. Kolom Protokol `Alokasi_Partisi`
* **`Train_Development_Set` (80% = 5.634 akun):** Data pengembangan yang digunakan murni untuk eksperimen pemodelan, tuning hyperparameter, dan validasi silang (5-Fold CV).
* **`Test_Lockbox` (20% = 1.409 akun):** Partisi uji independen yang dikunci rapat dan tidak pernah disentuh selama tahapan eksplorasi model.

### B. Bukti Evaluasi Final Satu Kali (One-Time Final Test)
* Menampilkan hasil prediksi dan probabilitas risiko dari model terpilih (Logistic Regression Balanced).
* Evaluasi pada data uji terkunci menghasilkan Recall **80,75%** dan ROC-AUC **0,8417**, mendarat tepat pada interval estimasi validasi silang tanpa indikasi kebocoran data (*zero overfitting*).

---

## 4. Jaminan Mutu Data & Anti-Leakage
* **Isolasi Prapemrosesan:** Seluruh transformasi (imputasi, standarisasi, maupun reduksi dimensi) hanya dipelajari dari data latih (*Train Set*) dan tidak pernah menyentuh data validasi/uji.
* **Perlindungan Privasi:** Data telah dianonimkan penuh dan bebas dari data pribadi sensitif (*No Personally Identifiable Information*).
* **Reproducibility 100%:** Seluruh perubahan data dapat direplikasi secara instan dengan menjalankan *notebook* [241730056_Sayyid_Nur_Sabiq_UTS_Pembelajaran_Mesin.ipynb](../241730056_Sayyid_Nur_Sabiq_UTS_Pembelajaran_Mesin.ipynb).

---
*Dokumen ini disusun sebagai panduan resmi pembacaan data pada modul tugas Pembelajaran Mesin.*
