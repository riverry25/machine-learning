# Keterbatasan Penelitian dan Pelaporan Hasil Negatif (*Limitations*)

Dokumen ini merangkum seluruh keterbatasan metodologis, keterbatasan data, serta hasil negatif yang tidak mendukung dugaan awal secara transparan:

1. **Sifat Data *Snapshot* Historis (Bukan Prediksi Prospektif maupun Alat Retensi/Win-Back):**  
   Dokumentasi resmi IBM menjelaskan bahwa kolom `Churn` menunjukkan apakah pelanggan telah meninggalkan perusahaan dalam bulan terakhir. Dataset *snapshot* tidak memiliki *timestamp* yang membuktikan bahwa seluruh fitur direkam sebelum pelanggan pergi, maupun status kelayakan kontak akun aktif. Oleh karena itu, model **hanya sah untuk klasifikasi status *churn* historis pada studi akademik**, bukan untuk memilih daftar pelanggan aktif yang perlu dihubungi sebelum mereka pergi.

2. **Selisih Tipis Model Kompleks terhadap Baseline Linear (*Negative Result*):**  
   Dengan anggaran pencarian *hyperparameter* setara (`12` kandidat per model aktif) di dalam Nested CV, model *ensemble* (`GradientBoostingClassifier`) maupun jaringan saraf (`MLPClassifier`) tidak memberikan peningkatan mencolok atas `LogisticRegression`. Model linear sederhana tetap sangat kompetitif dengan beban waktu seleksi+pelatihan jauh lebih hemat serta keterjelasan koefisien langsung.

3. **Variansi Realisasi Proporsi Flag pada Outer-Validation:**  
   Batas simulasi proporsi *flag* `<= 40%` diterapkan pada *internal calibration split* (`20%` dari *outer-training*). Saat *threshold* terkunci diterapkan pada *outer-validation*, realisasi *Flag Rate* dapat sedikit melewati batas `40%` akibat variansi sampel antar-lipatan.

4. **Kegagalan Deteksi pada Segmen Kontrak Jangka Panjang & Disparitas Subgrup:**  
   Pada segmen kontrak tahunan (`One year` dan `Two year`), *Recall* sangat rendah. Khusus `Contract = Two year`, jumlah sampel positif kecil (`39` akun pada `X_dev`), sehingga 95% Wilson interval lebar. Segmen `SeniorCitizen = 1` mencatat *False Positive Rate* lebih tinggi dibandingkan non-senior; perbedaan ini dicatat sebagai **disparitas performa statistik** yang perlu investigasi lanjutan, bukan bukti diskriminasi kausal.

5. **Asumsi Simulasi Biaya & Ketidakadaan Atribusi SHAP:**  
   Bobot `FP = $20`, `FN = $120`, dan batas simulasi `40%` semata asumsi akademik untuk menguji sensitivitas *threshold*, bukan data akuntansi perusahaan nyata. Penjelasan pada tiga kasus konkret anonim (`07_concrete_error_cases.csv`) bersifat profil teramati dan **hipotesis kualitatif**, bukan hasil metode interpretabilitas formal seperti SHAP.

6. **Status Holdout Historis dan Belum Adanya Validasi Eksternal:**  
   Partisi `X_test_final` (`1.409` baris) sudah pernah diperiksa pada Pertemuan 11–13 dan dilabeli sebagai **Historical Holdout Evaluation**. Evaluasi eksternal pada data operator telekomunikasi nyata ber-timestamp belum tersedia.

7. **Kualitas Data & Profil Fitur Ganda:**  
   Terdapat `40` duplikasi profil fitur (mengabaikan `customerID` dan target) yang mencakup **`18` profil fitur identik tetapi berlabel `Churn` berbeda (`42` baris)**, membuktikan keterbatasan informasi fitur *snapshot*.

8. **Status Lisensi Redistribusi Dataset & Status Monitoring:**  
   Izin redistribusi tersendiri atas `Telco-Customer-Churn.csv` belum dapat diverifikasi secara independen (sehingga CSV mentah tidak disertakan dalam arsip ZIP distribusi). Rencana *monitoring* di `MODEL_CARD.md` merupakan rancangan akademik, bukan sistem produksi yang sedang berjalan.
