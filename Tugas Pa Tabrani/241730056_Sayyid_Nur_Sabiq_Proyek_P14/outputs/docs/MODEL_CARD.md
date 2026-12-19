### Model Card
1. Tujuan: klasifikasi status historis churn, bukan prediksi prospektif.
2. Data: IBM Telco Customer Churn (7043 baris, 19 fitur), https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv; checksum 16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91; izin redistribusi belum terverifikasi; snapshot tanpa timestamp, label konflik, profil identik.
3. Pengguna: mahasiswa, dosen, peneliti; konteks akademik saja.
4. Model: Gradient Boosting; pipeline imputasi, scaling, OHE; nested group CV 5×3; threshold 0.2600; mean ROC-AUC 0.8481, AP 0.6673. Holdout historis bukan blind test.
5. Risiko kelompok: recall kontrak dua tahun 2.56%; gap FPR senior +20.50 poin persentase. Sampel kecil dan proxy membatasi interpretasi.
6. Larangan: tidak untuk retensi, win-back, penolakan layanan atau keputusan otomatis merugikan; tidak untuk perusahaan/periode berbeda tanpa validasi baru.
7. Etika, bias, privasi: ID tidak digunakan atau diekspor; risiko penyalahgunaan skor, fitur proxy, label ambigu. Biaya hanya simulasi.
8. Monitoring (rancangan, belum produksi): periksa drift, ROC-AUC, AP, Brier, recall/FPR segmen dan cap batch pada data baru berizin bertimestamp; penurunan AUC >0,03 memicu tinjauan. Bekukan test baru sebelum pembaruan.
