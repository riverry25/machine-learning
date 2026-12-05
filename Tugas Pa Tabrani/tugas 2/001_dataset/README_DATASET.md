# Dokumentasi Dataset: Tugas 02 (P02)
### Representasi Data Supervised, Pemisahan Fitur/Target, dan Kamus Data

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

2. **`Telco_Churn_P02_Representasi_Supervised.csv`** *(Dataset Hasil Olahan)*  
   * **Ukuran Dimensi:** 7.043 baris x 21 kolom (Format Terstruktur)
   * **Karakteristik:** Berkas data yang telah diproses, dibersihkan, atau ditambah kolom evaluasinya sesuai fokus materi Pertemuan 02.

---

## 2. Tabel Perbandingan Cepat

| Parameter Perbandingan | Dataset Mentah Asli | Dataset Hasil Olahan |
| :--- | :--- | :--- |
| **Nama Berkas** | `Telco-Customer-Churn.csv` | `Telco_Churn_P02_Representasi_Supervised.csv` |
| **Dimensi Data** | 7.043 baris x 21 kolom | 7.043 baris x 21 kolom (Format Terstruktur) |
| **Kolom customerID** | Kolom string mentah | Dihapus dari matriks fitur masukan |
| **Penanganan Nilai Kosong** | Terdapat 11 spasi pada `TotalCharges` | 11 baris spasi TotalCharges diisolasi pada masa langganan 0 bulan |
| **Format Target / Label** | String 'Yes' / 'No' | Dikonversi ke biner: 1 (Berhenti) dan 0 (Bertahan) |
| **Kolom Tambahan / Olahan** | Tidak ada (hanya 21 kolom asli) | +1 kolom target numerik `Churn_Target_Biner` (menggantikan ID) |
| **Fungsi Utama Modul** | Data acuan awal (*ground truth*) | Menyiapkan matriks fitur masukan dan target supervised yang higienis |

---

## 3. Rincian Perbedaan & Transformasi Data

### A. Penghapusan Kolom `customerID`
* **Alasan:** Nomor ID acak berupa string unik tidak memiliki korelasi prediktif terhadap perilaku pelanggan. Mempertahankan ID di dalam data pelatihan berisiko menyebabkan model menghafal identitas (*overfitting pada noise*).

### B. Konversi Kolom `Churn_Target_Biner`
* **Format:** Mengubah label teks `'Yes'` menjadi angka **1** (positif berhenti) dan `'No'` menjadi angka **0** (negatif bertahan).
* **Distribusi:** Terdiri dari 1.869 akun kelas positif (26,54%) dan 5.174 akun kelas negatif (73,46%).
* **Manfaat:** Memungkinkan penerapan pembagian partisi terstratifikasi (*Stratified Split* 80% Train : 20% Validasi) sehingga proporsi 26,54% terjaga persis sama di kedua partisi.

---

## 4. Jaminan Mutu Data & Anti-Leakage
* **Isolasi Prapemrosesan:** Seluruh transformasi (imputasi, standarisasi, maupun reduksi dimensi) hanya dipelajari dari data latih (*Train Set*) dan tidak pernah menyentuh data validasi/uji.
* **Perlindungan Privasi:** Data telah dianonimkan penuh dan bebas dari data pribadi sensitif (*No Personally Identifiable Information*).
* **Reproducibility 100%:** Seluruh perubahan data dapat direplikasi secara instan dengan menjalankan *notebook* [241730056_Sayyid_Nur_Sabiq_Tugas_P02.ipynb](../241730056_Sayyid_Nur_Sabiq_Tugas_P02.ipynb).

---
*Dokumen ini disusun sebagai panduan resmi pembacaan data pada modul tugas Pembelajaran Mesin.*
