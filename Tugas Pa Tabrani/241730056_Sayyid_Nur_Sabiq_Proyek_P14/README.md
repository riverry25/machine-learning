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

- **Menjalankan proyek secara lokal:** Jika ingin menjalankan proyek di komputer pribadi (tanpa Google Colab), buka dan ikuti [panduan teknis reproduksibilitas (`docs/reproducibility.md`)](docs/reproducibility.md). Gunakan versi pustaka sesuai `requirements.txt` untuk memperoleh hasil eksperimen yang konsisten. Durasi komputasi dapat berbeda bergantung pada perangkat dan lingkungan eksekusi yang digunakan.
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
| Gradient Boosting | 0,8481 ± 0,0110 | 0,6673 | 0,5747 |
| Logistic Regression | 0,8463 ± 0,0111 | 0,6613 | 0,6002 |
| MLP | 0,8423 ± 0,0114 | 0,6574 | 0,5897 |
| Decision Tree | 0,8223 ± 0,0146 | 0,6138 | 0,5595 |
| Dummy | 0,5000 ± 0,0000 | 0,2651 | 0,0000 |

Sumber: `outputs/tables/01_nested_cv.csv`. Mean dan SD dari lima outer fold development; F1 pada threshold 0,50. SD bukan interval kepercayaan independen. Pemilihan berdasarkan ROC-AUC, bukan keunggulan pada semua metrik.

### 5.2 Evaluasi historis model final

| Metrik historical holdout | Nilai |
|---|---:|
| Model terpilih | Gradient Boosting |
| Threshold | 0.26 |
| ROC-AUC | 0,8430 |
| Average Precision | 0,6568 |
| F1-score | 0,6168 |
| Recall | 79.41% |
| Precision | 50.42% |
| Proporsi ditandai churn | 41.80% |

Sumber: `outputs/tables/04_historical_selected.csv`. Holdout pernah diperiksa pada tugas sebelumnya, sehingga bukan test independen baru.

### 5.3 Bukti tambahan

- Audit grup: [00_split_audit.csv](outputs/tables/00_split_audit.csv).
- Kebijakan threshold dan Top-K: [05b_threshold.csv](outputs/tables/05b_threshold.csv).
- Analisis kelompok dan kesalahan: [06_subgroups.csv](outputs/tables/06_subgroups.csv), [07_errors.csv](outputs/tables/07_errors.csv).
- Hasil negatif, termasuk warning MLP: [02_fit_log.csv](outputs/tables/02_fit_log.csv).

### 5.4 Diagnosis overfitting

| Model | AUC tuning | AUC validation | Gap AUC | Gap F1 |
|---|---:|---:|---:|---:|
| Gradient Boosting | 0,8652 | 0,8481 | 0,0172 | 0,0219 |
| Logistic Regression | 0,8508 | 0,8463 | 0,0045 | 0,0063 |
| MLP | 0,8657 | 0,8423 | 0,0235 | 0,0310 |
| Decision Tree | 0,8512 | 0,8223 | 0,0289 | 0,0252 |
| Dummy | 0,5000 | 0,5000 | 0,0000 | 0,0000 |

Sumber: `outputs/tables/10_overfit_summary.csv`; lima outer fold development. Gap Gradient Boosting = 0,0172. Gap kecil bukan jaminan bebas overfitting; F1 memakai threshold 0,50. Lihat `outputs/figures/10_generalization_gap.png`.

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

## 8. Pengumpulan
Ketentuan Google Classroom: `241730056_Sayyid_Nur_Sabiq_Proyek_P14.zip`. Kumpulkan paket utuh; jangan sertakan CSV mentah, `.venv`, atau kredensial.
