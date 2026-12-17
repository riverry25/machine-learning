# 002_hasil_dan_tabel

**Tugas 13 — Perceptron dan Jaringan Saraf Dasar**  
Mahasiswa: Sayyid Nur Sabiq (241730056) — 5 INF B  
Dataset: Telco Customer Churn  
Acuan: `241730056_Sayyid_Nur_Sabiq_P13_TugasML.ipynb` (versi 55 cell), paket `P13_Ringkas_Run_All.zip`.

## Tujuan

Folder ini berisi 14 tabel CSV asli hasil eksekusi notebook final. Tabel dipisahkan dari grafik untuk memudahkan penelusuran bukti eksperimen, pemeriksaan hasil, dan penyusunan artikel UAS.

## Daftar file

| Nama file | Baris data | Isi |
|---|---:|---|
| `00_audit_kualitas_dataset.csv` | 21 | Audit tipe data, nilai hilang, jumlah nilai unik, dan string kosong sebelum konversi. |
| `01_hasil_mlp_multi_seed.csv` | 5 | Hasil lima seed: epoch, loss, skor validasi internal, metrik CV, gap dan waktu komputasi. |
| `01b_ringkasan_statistik_5seed_mlp.csv` | 10 | Rata-rata, standar deviasi, minimum, maksimum, dan rentang metrik antar-seed. |
| `02a_eksperimen_kapasitas_terkontrol.csv` | 3 | Perbandingan kapasitas jaringan dan jumlah parameter. |
| `02b_eksperimen_early_stopping_terkontrol.csv` | 3 | Perbandingan early stopping dan konfigurasi uji tekanan overfitting. |
| `02c_eksperimen_learning_rate_terkontrol.csv` | 4 | Pengaruh empat learning rate terhadap pelatihan dan generalisasi. |
| `02d_diagnosis_overfitting_terpadu.csv` | 8 | Ringkasan diagnosis berdasarkan loss, gap, skor validasi dan peringatan konvergensi. |
| `03_perbandingan_cv_dan_stabilitas_model.csv` | 5 | Perbandingan lima model pada CV, stabilitas antar-fold dan antar-seed, serta waktu. |
| `04_evaluasi_holdout_historis_p13.csv` | 9 | Metrik, threshold, kesalahan, biaya simulasi dan waktu pada holdout historis. |
| `05_bootstrap_ci_holdout_p13.csv` | 9 | Interval kepercayaan bootstrap berpasangan untuk selisih metrik pada holdout historis. |
| `05b_matriks_waktu_stabilitas_interpretabilitas.csv` | 7 | Matriks perbandingan efisiensi, stabilitas, dan interpretabilitas empat model. |
| `05c_benchmark_waktu_komputasi_3run.csv` | 4 | Median, standar deviasi, dan rentang waktu fit, CV dan inferensi dari tiga pengulangan. |
| `07_analisis_kesalahan_p13.csv` | 4 | Empat contoh atau segmen kesalahan, bukti, dugaan penyebab, dan usulan pengujian. |
| `08_perbandingan_recall_segmen.csv` | 9 | Perbandingan recall model pada segmen kontrak pelanggan. |

## Cara membaca hasil

- Utamakan hasil cross-validation pada data pengembangan (`03_perbandingan_cv_dan_stabilitas_model.csv`) untuk membandingkan model.
- Gunakan tabel multi-seed, diagnosis, dan benchmark untuk menilai stabilitas, indikasi overfitting, serta biaya komputasi.
- Waktu komputasi bergantung pada lingkungan eksekusi; satuan detik dan milidetik mengikuti nama kolom.
- Holdout historis pernah digunakan pada pertemuan sebelumnya; hasilnya bukan pengujian independen baru.
- Model utama MLP tidak menunjukkan overfitting berat pada konfigurasi yang diuji, tetapi risiko leakage temporal dan independensi validasi internal early stopping tetap menjadi keterbatasan.

## Reproduksibilitas

Seluruh CSV disalin tanpa perubahan dari paket acuan, bukan hasil pelatihan baru. Notebook menghasilkan ekspor asli ke `luaran/` ketika dijalankan. Folder ini merupakan salinan terorganisasi; pertahankan folder `luaran/` agar struktur notebook dan daftar berkas aslinya tetap sesuai. Jika Run All menghasilkan data baru, sinkronkan kedua salinan dan dokumen keputusan.
