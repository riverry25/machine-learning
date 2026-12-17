# Sumber, lisensi, dan penggunaan dataset

**Mata kuliah:** Machine Learning — Pertemuan 13  
**Mahasiswa:** Sayyid Nur Sabiq | **NIM:** 241730056 | **Kelas:** 5 INF B

## 1. Identitas dan partisi

- Dataset: *Telco Customer Churn*, berkas `001_dataset/Telco-Customer-Churn.csv` (salinan asli dari folder proyek Google Drive, tidak diubah).
- 7.043 akun × 21 kolom; 19 fitur masukan, satu pengenal `customerID` dan satu label biner `Churn`.
- `X_dev`: 5.634 akun untuk 5-fold stratified CV. `X_test_final`: 1.409 akun sebagai holdout historis P11–P12, bukan blind test independen baru. Seed pembagian: 42.
- Periode kalender pengumpulan data tidak tersedia dalam CSV; data merupakan snapshot, sehingga validitas urutan waktu fitur dan label tidak dapat dipastikan.
- Sebelas string kosong pada `TotalCharges` dikonversi menjadi NaN oleh kode, lalu diimputasi di dalam pipeline. CSV mentah tetap tidak berubah.

## 2. Sumber dan asal dataset

Dataset *Telco Customer Churn* merupakan data contoh yang dikaitkan dengan IBM Cognos Analytics. Dokumentasi IBM menjelaskan bahwa sampel tersebut menggambarkan churn pelanggan pada perusahaan telekomunikasi fiktif. Dataset ini tidak diperlakukan sebagai data operasional aktual suatu perusahaan.

| Sumber | Peran dalam proyek |
|---|---|
| [IBM Cognos Analytics — Telco customer churn](https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn) | Dokumentasi resmi mengenai konteks dataset contoh. |
| [IBM Community — Telco customer churn (11.1.3+)](https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113) | Rujukan asal data yang juga disebutkan pada halaman Kaggle. |
| [BlastChar — Telco Customer Churn, Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) | Halaman distribusi publik dan rujukan informasi lisensi. |
| [IBM — Telco Customer Churn CSV, GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) | Sumber alternatif berkas CSV dalam repositori resmi IBM, digunakan sebagai rujukan/fallback notebook. |

Eksekusi verifikasi notebook ringkas menggunakan CSV lokal `001_dataset/Telco-Customer-Churn.csv`. SHA-256 dicetak pada output notebook. Run All mahasiswa sebelumnya menggunakan fallback GitHub IBM; kesamaan byte dengan unduhan tersebut belum dapat dibuktikan. Dokumentasi IBM juga mencakup versi sampel yang dikembangkan lebih lanjut; tidak semua atribut versi tersebut tersedia dalam CSV proyek.

## 3. Status lisensi dan ketentuan penggunaan

**Tanggal pemeriksaan sumber: 10 Desember 2026.**

| Aspek | Hasil verifikasi |
|---|---|
| Keterangan lisensi pada halaman Kaggle BlastChar | **Data files © Original Authors** (hak cipta file data berada pada pemilik aslinya). |
| Lisensi kode repositori IBM | Apache License 2.0, sebagaimana dinyatakan untuk *code pattern* pada README repositori. |
| Lisensi terbuka khusus CSV | Belum dapat dipastikan dari sumber yang diperiksa. |
| Status CC0 atau Open Data Commons untuk CSV | Tidak terkonfirmasi; tidak diklaim dalam proyek. |
| Izin redistribusi publik CSV | Belum terkonfirmasi. |

Keterangan Kaggle dapat diperiksa pada [halaman distribusi BlastChar](https://www.kaggle.com/blastchar/telco-customer-churn) dan [halaman notebook dataset](https://www.kaggle.com/blastchar/telco-customer-churn/notebooks). Lisensi kode IBM dapat diperiksa pada [README](https://github.com/IBM/telco-customer-churn-on-icp4d) dan [LICENSE](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/LICENSE). Apache 2.0 untuk kode tidak dengan sendirinya membuktikan bahwa CSV yang digunakan memiliki lisensi yang sama.

Dokumentasi [Samples IBM Cognos Analytics](https://www.ibm.com/docs/en/cognos-analytics/12.0.x?topic=samples) menyatakan bahwa sampel dapat digunakan atau dimodifikasi dalam konteks yang dijelaskan IBM. Keterangan tersebut bukan bukti izin tanpa batas untuk mendistribusikan kembali CSV versi Kaggle.

Dataset digunakan dalam proyek ini untuk pembelajaran Machine Learning, evaluasi MLPClassifier, pembandingan baseline, dan penyusunan artikel UAS. Penggunaan tersebut merupakan tujuan proyek, bukan klaim adanya lisensi akademik khusus. Hak cipta tetap dihormati dan sumber dicantumkan. Ketersediaan publik tidak berarti data berada dalam domain publik.

Untuk artikel ilmiah, cantumkan atribusi dan tautan sumber serta sajikan hasil analisis seperlunya. Sebelum redistribusi publik CSV atau penggunaan yang memerlukan izin tambahan, periksa ketentuan yang berlaku dan konfirmasikan izin kepada pemegang hak apabila diperlukan. Tidak ada klaim bahwa publikasi atau redistribusi telah memperoleh izin khusus.

## 4. Privasi dan integritas data

- `customerID` dikeluarkan dari fitur model; pengenal individual tidak diperlukan dalam laporan hasil eksperimen.
- Dokumentasi IBM menyebut perusahaan contoh fiktif. Hal ini tidak dijadikan bukti independen bahwa seluruh berkas lokal telah dianonimkan secara formal atau bebas risiko privasi.
- Salinan CSV lokal dari paket terdahulu dipertahankan tanpa perubahan. Transformasi dan imputasi dilakukan dalam prosedur pemodelan sebagaimana dijelaskan pada notebook.
- Hindari penggabungan data dengan sumber lain yang dapat mengidentifikasi individu. Audit statistik tidak membuktikan status lisensi atau anonimitas.

## 5. Referensi (format APA sederhana)

BlastChar. (n.d.). *Telco Customer Churn* [Data set]. Kaggle. https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Macko, S. (2019, July 11). *Telco customer churn (11.1.3+)*. IBM Community. https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113

IBM. (n.d.). *Telco customer churn*. IBM Cognos Analytics documentation. https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn

IBM. (n.d.). *Samples*. IBM Cognos Analytics documentation. https://www.ibm.com/docs/en/cognos-analytics/12.0.x?topic=samples

IBM. (n.d.). *telco-customer-churn-on-icp4d* [Code repository]. GitHub. https://github.com/IBM/telco-customer-churn-on-icp4d

**Kesimpulan:** Keterangan hak cipta pada Kaggle telah ditemukan, tetapi cakupan izin khusus atas CSV proyek belum dapat dipastikan. Status ini dicatat secara transparan dan tidak mengubah dataset, pembagian data, maupun hasil eksperimen P13.


## 6. Identitas berkas dan reproduksi paket final

- SHA-256 CSV lokal: `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a`. Nilai ini cocok dengan salinan Drive pada audit terakhir dan dataset dalam arsip eksekusi lokal acuan. Tidak membuktikan kesamaan dengan unduhan daring.
- Acuan pelaporan: Run All notebook ringkas dari kernel bersih dengan CSV lokal. Tabel, grafik dan ringkasan MD dihasilkan ulang secara langsung oleh kode. Waktu komputasi bergantung pada runtime.
- Untuk menjalankan ulang, ekstrak folder, buka notebook dari direktori proyek dan pastikan CSV berada pada `001_dataset/Telco-Customer-Churn.csv`. Bila menggunakan Google Colab, unggah folder dan atur direktori kerja ke folder proyek terlebih dahulu. Gunakan versi pustaka yang tercetak pada Bagian 7.
- Paket ini memuat salinan CSV yang telah dimiliki mahasiswa untuk reproduksi pribadi; bukan paket berlisensi untuk distribusi publik. Jangan memublikasikan atau meneruskan CSV tanpa memastikan izin yang diperlukan. Jika pengumpulan mengharuskan tautan saja, gunakan sumber resmi yang tercantum di atas.
- Jika menjalankan ulang notebook, gunakan output dari run yang sama untuk narasi dan luaran. Dokumen Word dari run sebelumnya tidak otomatis tersinkronisasi.
