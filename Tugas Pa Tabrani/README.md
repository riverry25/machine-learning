# PORTOFOLIO PRAKTIKUM PEMBELAJARAN MESIN (P01 – P10 / UTS)
**Program Studi:** Informatika / Ilmu Komputer  
**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  

---

### Identitas Mahasiswa
* **Nama Lengkap:** Sayyid Nur Sabiq
* **Nomor Induk Mahasiswa (NIM):** 241730056
* **Kelas:** 5 INF B
* **Dataset Utama:** `Telco-Customer-Churn.csv` (IBM Cognos Analytics / Kaggle Open Dataset)
* **Status Portofolio:** Selesai, Teruji, dan Bebas Error (*Bebas Kebocoran Data & Seluruh Kode Berjalan 100% Sempurna*)

---

## Ringkasan Proyek
Repositori ini memuat kompilasi lengkap 10 modul praktikum Pembelajaran Mesin yang berfokus pada studi kasus nyata: **Prediksi Risiko Retensi Pelanggan Telekomunikasi (*Customer Churn*) dan Estimasi Beban Tagihan (*Billing Estimation*)**. 

Seluruh alur kerja menerapkan standar rekayasa machine learning yang higienis dan profesional:
1. **Pemisahan Partisi Terisolasi:** Pembagian data latih dan data uji (rasio 80:20) selalu dilakukan di awal sebelum tahapan pembersihan atau rekayasa fitur apa pun.
2. **Pencegahan Kebocoran Data (Anti-Leakage Pipeline):** Seluruh proses transformasi data (pengisian nilai kosong, standarisasi skala numerik, pengkodean kategori biner, hingga reduksi dimensi) dibungkus menggunakan pipeline pra-pemrosesan terpadu, menjamin data uji tidak pernah tersentuh selama proses pembelajaran model.
3. **Evaluasi Berbasis Risiko Finansial:** Kinerja model dinilai berdasarkan metrik bisnis yang selaras dengan risiko operasional, mengoptimalkan tingkat kepekaan deteksi risiko (*Recall*), skor keseimbangan harmonik (*F1-Score*), area kurva ketepatan (*ROC-AUC*), serta analisis diagnosis kesalahan per segmen pelanggan.
4. **Kelengkapan Dokumen Pendukung & Lisensi Resmi:** Setiap pertemuan dilengkapi dengan dokumen produk akhir formal (`BERKAS_PENDUKUNG_PRODUK_AKHIR_Pxx.md`) serta dokumen lisensi dan sitasi resmi dataset (`LISENSI_DAN_SUMBER_DATASET.md`).

---

## Peta Modul Praktikum (Pertemuan 01 s.d. Pertemuan 10)

| Pertemuan | Berkas Notebook Utama | Berkas Dokumen Pendukung | Hasil Kunci & Ringkasan Metrik Operasional |
| :---: | :--- | :--- | :--- |
| **P01** | `tugas 1/241730056_Sayyid_Nur_Sabiq_Tugas_P01.ipynb` | `BERKAS_PENDUKUNG_PRODUK_AKHIR_P01.md` | Problem framing lengkap, Canvas 9-blok, dan evaluasi aturan praktis CRM: tingkat deteksi risiko 54,79% (1.024 pelanggan terdeteksi benar dan 845 pelanggan luput). |
| **P02** | `tugas 2/241730056_Sayyid_Nur_Sabiq_Tugas_P02.ipynb` | `BERKAS_PENDUKUNG_PRODUK_AKHIR_P02.md` | Kamus data lengkap 21 variabel, pemisahan variabel fitur masukan dan target keluaran Churn, serta diagnosis awal penghafalan data (overfitting) pada pohon keputusan bebas. |
| **P03** | `tugas 3/241730056_Sayyid_Nur_Sabiq_Tugas_P03.ipynb` | `BERKAS_PENDUKUNG_PRODUK_AKHIR_P03.md` | Audit 11 nilai kosong pada total tagihan, rekayasa pipeline pembersihan 30 fitur bersih, serta bukti perbandingan visual sebelum dan sesudah transformasi data. |
| **P04** | `tugas 4/241730056_Sayyid_Nur_Sabiq_Tugas_P04.ipynb` | `BERKAS_PENDUKUNG_PRODUK_AKHIR_P04.md` | Pemodelan regresi OLS, Ridge, dan Lasso untuk estimasi tagihan bulanan: akurasi determinasi mencapai 99,88% dengan rata-rata kesalahan tagihan hanya 0,79 dollar AS. |
| **P05** | `tugas 5/241730056_Sayyid_Nur_Sabiq_Tugas_P05.ipynb` | `BERKAS_PENDUKUNG_PRODUK_AKHIR_P05.md` | Justifikasi metrik evaluasi regresi (rata-rata galat mutlak, akar kuadrat galat, dan koefisien determinasi), sebaran galat simetris, dan analisis kesalahan pada 8 kelompok pelanggan. |
| **P06** | `tugas 6/241730056_Sayyid_Nur_Sabiq_Tugas_P06.ipynb` | `BERKAS_PENDUKUNG_PRODUK_AKHIR_P06.md` | Klasifikasi non-parametrik: perbandingan KNN dan Decision Tree teroptimasi dengan tingkat deteksi risiko (Recall) mencapai 80,75% dan skor keseimbangan F1 61,76%. |
| **P07** | `tugas 7/241730056_Sayyid_Nur_Sabiq_Tugas_P07.ipynb` | `BERKAS_PENDUKUNG_PRODUK_AKHIR_P07.md` | Segmentasi pelanggan tanpa label menjadi 3 kelompok profil perilaku, standarisasi data, dan uji kestabilan pengelompokan yang sangat tinggi (skor stabilitas ARI 0,9991). |
| **P08 (UTS)** | `tugas 8/241730056_Sayyid_Nur_Sabiq_UTS_Pembelajaran_Mesin.ipynb` | `BERKAS_PENDUKUNG_PRODUK_AKHIR_P08.md` | Audit alur kerja terpadu Pertemuan 1 sampai 7, validasi silang 5 lipatan pada data latih, dan evaluasi data uji terkunci dengan keberhasilan deteksi risiko 80,75%. |
| **P09** | `tugas 9/241730056_Sayyid_Nur_Sabiq_Tugas_P09.ipynb` | `BERKAS_PENDUKUNG_PRODUK_AKHIR_P09.md` | Reduksi dimensi PCA, grafik Scree Plot, kompresi optimal 15 komponen utama (merangkum lebih dari 91,82% informasi data), dan eliminasi 8 dimensi data berulang. |
| **P10** | `tugas 10/241730056_Sayyid_Nur_Sabiq_Tugas_P10.ipynb` | `BERKAS_PENDUKUNG_PRODUK_AKHIR_P10.md` | Strategi validasi silang berstrata 5 lipatan, analisis kurva belajar bias dan variansi, serta protokol pengujian akhir pada data uji terkunci dengan generalisasi stabil. |

---

## Struktur Direktori Repositori

```text
Tugas Pa Tabrani/
├── dataset/                                   <-- Berkas data induk Telco-Customer-Churn.csv
├── README.md                                  <-- Panduan navigasi dan dokumentasi portofolio
├── requirements.txt                           <-- Spesifikasi pustaka lingkungan Python
├── KESESUAIAN_JAWABAN_TUGAS_1-10.md           <-- Laporan verifikasi kesesuaian rubrik tugas
│
├── tugas 1/ s.d. tugas 10/                    <-- Folder kerja per pertemuan praktikum
│   ├── 001_dataset/                           <-- Dataset mentah, dataset olahan, & lisensi resmi
│   ├── 002_hasil_dan_tabel/                   <-- Tabel evaluasi, ringkasan metrik, & log ekspor
│   ├── 003_visualisasi/                       <-- Gambar grafik hasil visualisasi dan alur kerja
│   ├── 241730056_Sayyid_Nur_Sabiq_Tugas_Pxx.ipynb <-- Notebook jawaban mahasiswa (Siap Dijalankan)
│   ├── BERKAS_PENDUKUNG_PRODUK_AKHIR_Pxx.md   <-- Dokumen produk akhir formal per pertemuan
│   ├── README_DATASET.md                      <-- Dokumentasi perbandingan data mentah vs data olahan
│   └── LISENSI_DAN_SUMBER_DATASET.md          <-- Dokumen lisensi dan sitasi resmi dataset
```

---

## Petunjuk Menjalankan Notebook (*Reproducibility Guide*)

1. **Persiapan Lingkungan (Environment):**
   Disarankan menggunakan Python versi 3.10 atau yang lebih baru. Pasang seluruh pustaka dependensi dengan menjalankan perintah:
   ```bash
   pip install -r requirements.txt
   ```

2. **Eksekusi Notebook:**
   * Buka folder pertemuan yang diinginkan (misalnya `tugas 8` atau `tugas 10`).
   * Buka notebook jawaban mahasiswa (`241730056_Sayyid_Nur_Sabiq_Tugas_Pxx.ipynb`) menggunakan VS Code atau Jupyter Lab.
   * Pilih menu **Kernel** → **Restart Kernel and Run All Cells** (Jalankan Ulang Seluruh Sel Kode).
   * Seluruh sel akan dieksekusi secara berurutan dari atas ke bawah menghasilkan seluruh tabel dan grafik yang relevan tanpa galat.

---

## Integritas Akademik & Lisensi Data
* **Sumber Data Resmi:** IBM Cognos Analytics Community Sample Data Sets / Kaggle Open Benchmark Database.
* **Lisensi Data:** Apache License 2.0 / Open Data Commons / Creative Commons CC0 (Bebas royalti untuk riset akademik dan edukasi).
* **Pernyataan Mahasiswa:** Seluruh kode pemodelan, pembagian partisi, kalkulasi metrik empiris, penulisan interpretasi, serta refleksi kritis disusun secara mandiri oleh mahasiswa (**Sayyid Nur Sabiq** | NIM: **241730056**) dengan mematuhi kaidah integritas akademik.
