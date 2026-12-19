# Proyek UAS Pembelajaran Mesin — Pertemuan 14

## Klasifikasi Status Historis Telco Customer Churn

**Sayyid Nur Sabiq | 241730056 | 5 INF B**  
Mata kuliah: Pembelajaran Mesin · Dosen: Ahmad Tabrani

## 1. Cara termudah menjalankan proyek — Google Colab

**Cukup unggah satu file notebook.** Tidak perlu mengunggah ZIP, dataset CSV, `requirements.txt`, folder `src`, atau menghubungkan Google Drive untuk menjalankan eksperimen utama.

1. Buka folder proyek Tugas 14 (ekstrak ZIP terlebih dahulu jika masih berbentuk arsip).
2. Buka [Google Colab](https://colab.research.google.com/), pilih **File → Upload notebook (Upload notebook / Unggah notebook)**.
3. Pilih file [241730056_Sayyid_Nur_Sabiq_Proyek_P14.ipynb](241730056_Sayyid_Nur_Sabiq_Proyek_P14.ipynb) dari folder proyek.
4. Pilih **Runtime → Run all** (Jalankan semua). Gunakan runtime Python dengan CPU; GPU tidak diperlukan. Tunggu semua sel selesai.

Notebook akan mencoba mengunduh dataset langsung dari sumber IBM, memeriksa checksum, menjalankan preprocessing dan eksperimen, serta menampilkan tabel, grafik, analisis kesalahan dan kesimpulan secara otomatis. Koneksi internet dan pustaka Python yang diperlukan harus tersedia pada runtime Colab.

**Tanda berhasil:** 14 sel kode selesai tanpa traceback. Sel terakhir menampilkan `Pemeriksaan internal lulus; test independen belum tersedia.` dan pesan `Notebook mandiri: artefak tersedia di outputs; gunakan paket proyek untuk sinkronisasi root.`

Jika diperlukan, buka panel **Files** di Colab untuk melihat folder `outputs/` yang dihasilkan. Dalam mode notebook mandiri, dokumen Word dan berkas di folder proyek asli tidak dibangun ulang; seluruh luaran tersebut sudah tersedia di ZIP pengumpulan.

## 2. Catatan reproduksi dan bantuan

- Untuk membaca hasil yang sudah tersimpan, cukup buka notebook dan dokumen dalam ZIP; tidak perlu Run All.
- Colab dapat menggunakan versi Python dan pustaka berbeda. Notebook mencatat versi aktual, sehingga skor, konfigurasi final, dan threshold dapat berbeda dari hasil referensi dalam ZIP. Jangan mencampurkan hasil kedua run.
- Jika terjadi kendala unduhan dataset atau pustaka, atau ingin mereproduksi lingkungan referensi (Python 3.13.18 dan versi pada `requirements.txt`), gunakan [panduan teknis reproduksibilitas](docs/reproducibility.md). Unduhan otomatis dan eksekusi Colab belum diverifikasi secara independen pada runtime Colab baru.

## 3. Panduan membaca hasil tanpa training ulang

| Urutan | Berkas | Isi yang diperiksa |
|---:|---|---|
| 1 | [Notebook final](241730056_Sayyid_Nur_Sabiq_Proyek_P14.ipynb) | Instruksi asli dosen, jawaban, kode, output dan kesimpulan. |
| 2 | [Tabel perbandingan model](outputs/tables/01_nested_cv.csv) | Baseline, empat model, mean ROC-AUC, AP dan F1. |
| 3 | [Laporan visualisasi dan analisis kesalahan](docs/Analisis_Visualisasi_dan_Kesalahan.docx) | Grafik, interpretasi, kasus kesalahan, subgroup dan batasan. |
| 4 | [Model card](docs/Model_Card_P14.docx) | Delapan aspek yang diminta dosen. |
| 5 | [Draf Metode dan Hasil artikel UAS](article/Draf_Metode_dan_Hasil_Artikel_UAS_P14.docx) | Metodologi, hasil, pembahasan, tabel, grafik dan referensi. |
| 6 | [Matriks klaim dan bukti](article/klaim_dan_bukti.md) | Hubungan klaim dengan tabel penelitian. |
| 7 | [Checklist kepatuhan](docs/checklist_kepatuhan_P14.md) dan [laporan verifikasi](docs/verification_report.md) | Bukti pemeriksaan dan keterbatasan. |

Tautan relatif berlaku setelah ZIP diekstrak dengan struktur aslinya.

## 4. Gambaran penelitian

Penelitian membandingkan klasifikasi biner status churn historis pada IBM Telco Customer Churn (7.043 baris, 19 fitur). Unit analisis satu pelanggan, target `Churn` (Yes/No), pengguna mahasiswa, dosen dan peneliti. Tujuannya memilih metode berdasarkan bukti, bukan membuat keputusan otomatis terhadap pelanggan.

Alur penelitian: audit data → pemisahan development dan historical holdout → pipeline preprocessing → Nested StratifiedGroupKFold 5 × 3 → pemilihan model dan threshold → penguncian model → evaluasi historis → analisis kesalahan. Seed utama 42. Lihat [protokol](docs/experiment_protocol.md) dan [kamus data](docs/data_dictionary.md).

## 5. Hasil penelitian yang tersimpan

### 5.1 Perbandingan model

| Model | ROC-AUC (mean ± SD) | AP | F1-score |
|---|---:|---:|---:|

Sumber: `outputs/tables/01_nested_cv.csv`. Mean dan SD dari lima outer fold development; F1 pada threshold 0,50. SD bukan interval kepercayaan independen. Pemilihan berdasarkan ROC-AUC, bukan keunggulan pada semua metrik.

### 5.2 Evaluasi historis model final

| Metrik historical holdout | Nilai |
|---|---:|

Sumber: `outputs/tables/04_historical_selected.csv`. Holdout pernah diperiksa pada tugas sebelumnya, sehingga bukan test independen baru.

### 5.3 Bukti tambahan

- Audit grup: [00_split_audit.csv](outputs/tables/00_split_audit.csv).
- Kebijakan threshold dan Top-K: [05b_threshold.csv](outputs/tables/05b_threshold.csv).
- Analisis kelompok dan kesalahan: [06_subgroups.csv](outputs/tables/06_subgroups.csv), [07_errors.csv](outputs/tables/07_errors.csv).
- Hasil negatif, termasuk warning MLP: [02_fit_log.csv](outputs/tables/02_fit_log.csv).

## 6. Struktur folder proyek

| Lokasi | Fungsi |
|---|---|
| Folder utama | Notebook final, README, requirements, model card dan konfigurasi. |
| `data/` | Petunjuk memperoleh data dan manifest partisi. |
| `notebooks/` | Eksplorasi data dan riwayat P01–P13. |
| `src/`, `scripts/`, `tests/` | Pipeline, sinkronisasi, pemeriksaan dan pengujian. |
| `outputs/tables/`, `outputs/figures/` | Tabel dan grafik eksperimen. |
| `outputs/models/` | Pipeline final dan manifest. |
| `outputs/docs/` | Ringkasan hasil yang dihasilkan notebook. |
| `docs/` | Laporan analisis, model card dan panduan. |
| `article/` | Draf artikel UAS, referensi dan matriks bukti. |

## 7. Status pengujian dan batasan

- Instruksi Markdown asli dosen dipertahankan. Bukti pengujian dan status aktual tersedia pada [laporan verifikasi](docs/verification_report.md).
- Hasil referensi berasal dari notebook dan arsip output Colab yang diserahkan mahasiswa. Gunakan versi pustaka pada requirements.txt untuk konsistensi hasil; versi runtime Colab yang berbeda dapat menghasilkan skor berbeda. Instalasi bersih dan Run All Colab baru belum diverifikasi secara independen.
- Dataset berupa snapshot historis; waktu pengukuran fitur terhadap churn tidak diketahui. Tidak ada test independen baru. Model tidak untuk deployment, prediksi prospektif atau keputusan pelanggan nyata.
- CSV mentah tidak dikemas. Lisensi khusus redistribusi CSV belum dipastikan. Jangan unggah data pribadi, kredensial, atau `.venv`.
- Bantuan AI dicatat dalam notebook dan dokumen proyek. Mahasiswa bertanggung jawab memahami dan memverifikasi kode, angka, sumber, dan interpretasi.
