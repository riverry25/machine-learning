# Keterbatasan Penelitian dan Pelaporan Hasil Negatif (*Limitations*)

Dokumen ini merangkum seluruh keterbatasan metodologis, keterbatasan data, serta hasil negatif yang tidak mendukung dugaan awal secara transparan:

1. **Sifat Data *Snapshot* (Tanpa Validitas Prediksi Prospektif):**  
   Dataset IBM *Telco Customer Churn* berupa potret satu waktu (*snapshot*) tanpa tanggal pencatatan fitur maupun tanggal kejadian *churn*. Oleh karena itu, model hanya sah untuk **klasifikasi status *churn* berdasarkan karakteristik saat ini**, bukan klaim prediksi prospektif masa depan.

2. **Selisih Tipis Model Kompleks terhadap Baseline Linear (*Negative Result*):**  
   Dengan anggaran pencarian *hyperparameter* yang adil dan setara (`12` kandidat per model aktif) di dalam skema Nested CV, model berbasis *ensemble* (`GradientBoostingClassifier`) maupun jaringan saraf (`MLPClassifier`) tidak selalu memberikan lonjakan besar atas `LogisticRegression`. Hal ini menegaskan bahwa pada data tabular terstruktur berukuran menengah (`N = 7.043`), model linear yang sederhana dan jauh lebih mudah diinterpretasikan tetap sangat kompetitif.

3. **Kegagalan Deteksi pada Segmen Kontrak Jangka Panjang & Disparitas Subgrup:**  
   Pada segmen kontrak tahunan (`One year` dan `Two year`), *Recall* sangat rendah karena mayoritas sinyal *churn* pada model didominasi oleh profil kontrak bulanan (`Month-to-month`). Khusus segmen `Contract = Two year`, jumlah kasus positif sangat kecil (`39` dari `1.100+` akun pada `X_dev`), sehingga ketidakpastian interval estimasi lebar. Sebaliknya, segmen `SeniorCitizen = 1` mengalami *False Positive Rate* lebih tinggi dibandingkan non-senior; perbedaan ini dicatat sebagai **disparitas performa** yang memerlukan investigasi fitur lebih lanjut, bukan bukti kausal diskriminasi.

4. **Asumsi Simulasi Biaya Operasional:**  
   Biaya salah klasifikasi (`FP = $20`, `FN = $120`) serta batas kapasitas intervensi CRM (`40%`) merupakan **asumsi simulasi akademik**, bukan angka akuntansi terverifikasi dari perusahaan telekomunikasi nyata. Nilai pengurangan biaya tidak boleh diklaim sebagai penghematan finansial aktual.

5. **Status Holdout Historis dan Belum Adanya Validasi Eksternal:**  
   Partisi `X_test_final` (`1.409` baris) sudah pernah diperiksa pada Pertemuan 11–13 dan dilabeli sebagai **Historical Holdout Evaluation**. Meskipun Nested CV menekan *selection bias* pemilihan *hyperparameter*, evaluasi eksternal pada dataset telekomunikasi nyata atau periode waktu berbeda belum tersedia.

6. **Kualitas Data & Profil Fitur Ganda:**  
   Terdapat `40` baris dengan profil fitur identik (mengabaikan `customerID` dan target), yang di dalamnya mencakup **`18` profil fitur identik tetapi berlabel `Churn` bertolak belakang** (`Yes` dan `No`). Hal ini membuktikan adanya faktor di luar 19 fitur *snapshot* (misalnya kualitas jaringan lokal atau interaksi layanan pelanggan) yang membatasi akurasi maksimal model apapun.

7. **Status Lisensi Redistribusi Dataset Belum Terverifikasi:**  
   Repositori kode GitHub IBM tempat berkas berasal memakai lisensi Apache License 2.0, tetapi izin redistribusi tersendiri atas berkas data `Telco-Customer-Churn.csv` belum dapat diverifikasi secara independen.

8. **Belum Adanya Sistem Monitoring Operasional:**  
   Rencana pemantauan *data drift*, *concept drift*, dan audit subgrup di `MODEL_CARD.md` merupakan **rencana tata kelola** yang disiapkan jika prototipe diuji lebih lanjut, bukan sistem produksi yang sudah berjalan aktif.
