# Verifikasi paket P14 — hasil referensi Colab

- Sumber hasil: notebook yang diserahkan mahasiswa dan arsip `P14_outputs.zip`. Seluruh 36 file output tersedia; CRC ZIP valid. CSV, grafik, model dan manifest berasal dari arsip tersebut.
- Notebook 50 sel, 14 sel kode; 18 sel instruksi dosen sesuai manifest setelah normalisasi tanda centang yang diisi mahasiswa. Tidak ditemukan output traceback tersimpan.
- Metrik tabel yang tersimpan pada notebook cocok dengan CSV hingga 4 desimal. Waktu komputasi pada tabel ringkasan dan manifest diselaraskan dengan arsip output referensi. Dokumentasi dibangun ulang dari CSV/manifest, tanpa training baru.
- Referensi: Python 3.13.18, scikit-learn 1.6.1, seed 42. Gradient Boosting, mean ROC-AUC 0.8481, AP 0.6673, threshold 0.26. Historical ROC-AUC 0.8430; holdout bukan test independen.
- Pemuatan model dalam environment referensi, instalasi bersih, dan Run All pada runtime Colab baru tidak diuji secara independen dalam penyelarasan ini. Versi pustaka tercatat, tetapi konsistensi run berikutnya belum dibuktikan. CSV mentah tidak disertakan; izin redistribusi khusus CSV belum terverifikasi.

- Pemeriksaan saat pengemasan: konsistensi numerik (agregasi fold, biaya, cap, audit grup, manifest, gap), 15 tabel notebook, source parity, 35 berkas output identik byte, dan tiga DOCX dapat dibuka. Seluruh inventaris proyek sama dengan arsip acuan kecuali nama notebook. Pemeriksaan dilakukan tanpa pelatihan; suite pytest lengkap dan validasi kernel baru tidak dijalankan di lingkungan penyelarasan ini.

## Riwayat pengujian versi terdahulu (bukan hasil atau angka referensi paket ini)

## Pemeriksaan panduan menjalankan proyek
- README utama disusun ulang menjadi dua jalur: membaca hasil tersimpan atau menjalankan ulang dari folder lengkap menggunakan VS Code. Template README dan generator diselaraskan agar panduan tidak hilang ketika sinkronisasi dijalankan.
- `scripts/check_environment.py` diuji tanpa CSV (berhenti dengan status 1 dan instruksi yang jelas), lalu dengan CSV lokal sesuai checksum (status 0; Python 3.13.5 dan 12/12 versi pustaka cocok).
- `python -m src.verify_artifacts` lulus; `python -m pytest -q` lulus 12/12. Notebook, kode eksperimen, seluruh tabel/grafik/model dan artikel tidak diubah. Tidak ada training ulang atau uji GUI Windows/Colab/instalasi baru dalam perubahan panduan ini.
- CSV pengujian dikeluarkan kembali sebelum pengemasan; panduan tidak menjamin akses jaringan atau ketersediaan installer pada perangkat lain.

## Penyelarasan tampilan terakhir — 17 Desember 2026
- Template terbaru `(4).ipynb`: 18 sel Markdown instruksi asli dipertahankan verbatim dan terurut. Pengantar, tujuan, skenario, langkah, bukti dan rubrik tidak diberi jawaban administratif berulang. Notebook kini 50 sel, 14 sel kode dengan urutan yang sama.
- Semua kode komputasi dan output numerik dari run sebelumnya dipertahankan; satu perubahan kode hanya judul tampilan kesimpulan (nomor yang keliru). Ringkasan model card ditempatkan pada bagian 11, peta visual pada bagian 12. Tampilan kode dapat dilipat pada klien Jupyter yang mendukung metadata ini.
- Tidak dilakukan training/Run All baru untuk revisi tata letak; execution count dan hasil tersimpan berasal dari pengujian sebelumnya. Perubahan judul juga diterapkan pada keluaran Markdown tersimpan.

# Laporan verifikasi penyelarasan P14 — 17 Desember 2026

## Pengujian aktual revisi terbaru
- Perbandingan langsung dengan template asli: 18/18 sel Markdown identik karakter demi karakter dan urutannya sama; pembuka dan 17 bagian dipertahankan. Lima sel starter code diganti dengan implementasi lengkap sesuai izin bagian 9. Total notebook 56 sel, 14 sel kode.
- Kernel baru: 14/14 sel kode tereksekusi berurutan tanpa output error, termasuk ekspansi evidence chain menjadi 11 klaim dan sinkronisasi luaran. Pengujian dari salinan ZIP dengan environment yang sudah tersedia; bukan instalasi environment baru.
- Semua 25 pasangan model/fold ROC-AUC dibandingkan dengan run sebelumnya: selisih absolut maksimum 0. Algoritma, hyperparameter grid, seed, group split, threshold dan aturan seleksi tidak berubah. Hanya kode pembuatan matriks bukti yang diperluas.
- Data lokal dari folder Sabiq Machine Learning cocok checksum LF. Versi 12 paket requirements cocok dengan versi terpasang. CSV mentah tidak dikemas.
- Percobaan instalasi pada venv kosong gagal: indeks paket tidak menyediakan kandidat numpy==2.3.5 di lingkungan ini; unduhan URL IBM melalui urllib gagal karena DNS. Jadi clean install dan unduhan otomatis belum terbukti berhasil. Colab belum diuji.
- Referensi utama diperiksa pada laman JMLR dan NeurIPS; IBM menyediakan data contoh dan mengonfirmasi lisensi Apache 2.0 untuk code pattern, bukan konfirmasi izin redistribusi khusus CSV. Lihat DATA_PROVENANCE_DAN_LISENSI.md.
- Audit P01–P13: penggunaan holdout P11–P13 terkonfirmasi; split serupa juga ditemukan pada P02, P03, P06, P08, P09, P10. Identitas setiap partisi belum dibuktikan terhadap setiap salinan dataset. Tidak ada test independen baru dan tidak ada bukti waktu pencatatan fitur.
- Tugas P01–P13 dan folder Drive asli tidak diubah. Semua revisi dilakukan hanya pada salinan P14.

## Batas penggunaan
Model hanya untuk eksperimen akademik status historis. Tidak ada klaim bebas mutlak leakage/overfitting, performa maksimum global, atau kesiapan produksi. Mahasiswa wajib membaca, menguji, memahami dan memverifikasi atribusi sendiri.

## Riwayat verifikasi sebelumnya
# Laporan verifikasi akhir P14 — 12 Desember 2026

## Pengujian aktual pada paket ini
- Notebook final dijalankan dari awal sampai akhir menggunakan `python -m src.run_end_to_end` (NotebookClient, kernel baru). Sel kode 1–14 tereksekusi berurutan, tanpa output error. Sel sinkronisasi terakhir lulus dan `src.verify_artifacts` lulus. Output yang sudah ada diperbarui melalui eksekusi tersebut; ini bukan pengujian pada instalasi OS/environment baru.
- CSV lokal IBM diverifikasi SHA-256 setelah normalisasi LF: `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`. Data mentah tidak dibagikan dalam folder/ZIP akhir.
- Nested Group CV dijalankan ulang seluruhnya, termasuk grid 12 kandidat setiap model aktif, calibration, final fit, dan eksperimen diagnostik. Semua 25 nilai outer validation ROC-AUC identik dengan hasil sebelumnya (selisih absolut maksimum 0 pada CSV). Durasi fit berubah sebagaimana wajar. Model final tetap Gradient Boosting, threshold 0,29.
- Diagnosis baru: 25 baris fold-model, lima ringkasan model, AUC tuning/calibration/validation, F1 tuning/validation pada threshold 0,50, dan grafik gap. Unit test memeriksa kesesuaian dengan metrik outer validation dan rumus gap. Mean gap AUC GB 0,0167; LR 0,0072; MLP 0,0219; DT 0,0302. Tidak menunjukkan penurunan ekstrem pada fold ini, tetapi bukan jaminan bebas overfitting.
- `python -m pytest -q`: 11 passed (termasuk konsistensi sumber, pipeline, grup, metrik, cap, dan luaran).
- Lima outer fold memiliki overlap grup 0. Pengelompokan berdasarkan seluruh 19 fitur; tidak menjamin semua near-duplicate atau representasi hasil ablation terpisah. Holdout historis pernah digunakan P11–P13; bukan test independen baru. Waktu pencatatan fitur terhadap churn tidak diketahui.
- Hasil negatif: 185 ConvergenceWarning MLP pada seleksi/refit outer, recall kontrak dua tahun 2,56%, disparitas FPR, dan cap threshold tetap tidak selalu terpenuhi. Tidak ada klaim hasil maksimum global atau kesiapan deployment.
- Kesimpulan: 298 kata termasuk judul; 17 tabel CSV, 10 grafik, model terkunci dan manifest tersedia. Ketiga DOCX dihasilkan ulang dan dirender untuk pemeriksaan tata letak.
- EDA pendukung dari revisi sebelumnya tetap tersedia; notebook final, bukan EDA, adalah sumber kanonik hasil. Seluruh tabel dan grafik penelitian utama ditulis ulang pada run ini.

## Batas verifikasi
Instalasi dari environment kosong, unduhan otomatis, Colab, lisensi redistribusi dan referensi belum diuji atau diverifikasi secara independen. Tidak tersedia test independen baru. Mahasiswa tetap perlu meninjau dan mampu menjelaskan kode/hasil serta memastikan integritas dan atribusi. Instruksi dosen meminta ZIP; folder Drive adalah alternatif hanya jika dosen mengizinkan. Tidak ada instruksi yang diubah.


- Pengujian setelah penyelarasan: `python -m pytest -q` — 12/12 lulus (termasuk pengujian keutuhan teks instruksi asli).


## Pemeriksaan tampilan notebook dan draf artikel
- Instruksi asli: 18 sel Markdown tetap identik karakter demi karakter, berurutan; 50 sel total, 14 sel kode.
- Dua sel tampilan (konfigurasi pipeline serta ringkasan dokumentasi) dieksekusi secara terarah menggunakan definisi pipeline dan artefak eksperimen tersimpan, bukan training ulang. Execution count historis tetap merekam run eksperimen sebelumnya; tidak dilakukan Run All baru setelah perubahan tampilan.
- Semua 17 CSV eksperimen, 10 gambar, dan kedua artefak model cocok byte-per-byte dengan paket sebelumnya. Algoritma, grid, split, threshold, dan parameter tetap.
- Metode dan Hasil dihasilkan ulang dari CSV/manifest. Tambahan analisis berpasangan ROC-AUC GB/LR bersifat deskriptif; rujukan Varma & Simon (2006) dan Saito & Rehmsmeier (2015) diperiksa di laman penerbit/indeks resmi. Tidak ada uji inferensial atau data baru.
- Naskah Word artikel dirender menjadi 8 halaman dan ditinjau tata letaknya. Verifikasi artefak dan 12 unit test lulus. Ketiga batasan (holdout historis, instalasi bersih, lisensi CSV) tetap berlaku.
