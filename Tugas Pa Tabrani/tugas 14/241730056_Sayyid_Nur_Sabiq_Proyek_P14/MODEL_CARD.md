# Model Card — Klasifikasi Status *Telco Customer Churn*

**Versi Dokumen:** 2.0 (Pasca-Audit Metodologi & Refactoring Nested CV P14)  
**Mahasiswa / Pengembang:** Sayyid Nur Sabiq (`NIM: 241730056`, Kelas `5 INF B`)  
**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*) — Dosen: Ahmad Tabrani  
**Kandidat Model Utama:** `GradientBoostingClassifier` (`ROC-AUC Nested CV = 0,8479 ± 0,0138`)  
**Kandidat Pendamping Sederhana:** `LogisticRegression` (`ROC-AUC Nested CV = 0,8463 ± 0,0144`, waktu latih ~6× lebih cepat & langsung dapat diinterpretasikan)  

---

## A. Tujuan dan Ruang Lingkup Model
- **Tujuan Model:** Mengklasifikasikan **status *churn* pelanggan berdasarkan karakteristik pada dataset *snapshot*** (bukan prediksi prospektif masa depan) guna membantu penyusunan daftar prioritas penjangkauan retensi di bawah asumsi simulasi kuota panggilan tim CRM maksimal `40%`.
- **Jenis Permasalahan:** Klasifikasi biner (`Churn = Yes` bernilai `1`, `Churn = No` bernilai `0`).
- **Target yang Diprediksi:** Kolom `Churn` pada *snapshot* dataset *Telco Customer Churn*.
- **Batas Penggunaan:** Prototipe riset akademik. Tidak memiliki validasi eksternal dan belum layak dipakai langsung secara operasional tanpa pelatihan ulang pada data historis perusahaan target yang memiliki pencatatan waktu (*timestamp*).

## B. Sumber dan Karakteristik Data
- **Nama Dataset:** *Telco Customer Churn Dataset* (`data/raw/Telco-Customer-Churn.csv`).
- **Sumber Resmi:** Repositori GitHub IBM ICP4D (`IBM/telco-customer-churn-on-icp4d`), IBM Cognos Analytics, serta Kaggle (`blastchar/telco-customer-churn`).
- **Checksum SHA-256:** `88BE4B93FBE0CC83421AF1C503794C97C342ECA914C1576DB7C276E61D61358A`.
- **Status Lisensi:** Repositori kode sumber IBM berlisensi Apache License 2.0, namun **lisensi atau izin redistribusi dataset belum dapat diverifikasi secara independen**.
- **Jumlah Sampel & Distribusi Kelas:** `7.043` baris × `21` kolom (`1.869` `Churn = Yes` / `26,54%`, `5.174` `Churn = No` / `73,46%`).
- **Fitur & Target:** `19` fitur masukan (`4` numerik: `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`; `15` kategorikal layanan & demografi); `customerID` dibuang sebelum pemodelan.
- **Missing Values & Keterbatasan Data:** Terdapat `11` nilai hilang pada `TotalCharges` (seluruhnya pada `tenure = 0`), `0` duplikasi `customerID`, `22` duplikasi fitur+label, `40` duplikasi fitur tanpa label yang mencakup `18` profil fitur identik berlabel berbeda (`42` baris), serta `13` profil fitur di `X_test_final` yang juga muncul di `X_dev`. Dataset berupa potret satu waktu (*snapshot*) dari skenario fiktif tanpa tanggal observasi.

## C. Pengguna dan Konteks Penggunaan
- **Pengguna yang Dituju:** Tim riset/akademik, analis retensi pelanggan (CRM), dan peninjau metodologi UAS.
- **Konteks Penggunaan:** Simulasi pendukung keputusan (*decision support*) berbasis peninjauan manusia (*human-in-the-loop*) untuk membandingkan kelayakan algoritma tabular serta skema *thresholding* biaya asimetris (`FP = $20`, `FN = $120`).
- **Keputusan yang Dibantu:** Penetapan prioritas kontak retensi atau penawaran penyesuaian paket layanan yang tetap diverifikasi oleh staf CRM.

## D. Metode dan Pipeline
- **Pipeline Preprocessing Anti-Leakage (`ColumnTransformer` + `Pipeline`):**
  - Numerik: `SimpleImputer(strategy="median")` + `StandardScaler()` (uji sensitivitas imputasi `0.0` di `outputs/tables/03_imputation_sensitivity.csv` menghasilkan selisih < `0,0002` ROC-AUC).
  - Kategorikal: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(drop="first", handle_unknown="ignore")`.
- **Pembagian Data:** `train_test_split` `80:20` *stratified* (`SEED = 42`) menghasilkan `X_dev` (`5.634` baris) dan `X_test_final` (`1.409` baris, berstatus **Historical Holdout Evaluation** karena pernah diperiksa pada P11–P13).
- **Evaluasi Utama (Nested CV):** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` di outer loop dan `3-fold StratifiedKFold` di inner loop. Keempat model aktif (`LogisticRegression`, `DecisionTreeClassifier`, `MLPClassifier`, `GradientBoostingClassifier`) menerima anggaran pencarian setara yaitu `12` kandidat `GridSearchCV` (skor `roc_auc`). `DummyClassifier` tetap tanpa tuning.
- **Seleksi Threshold & Metrik:** Threshold dipilih pada prediksi OOF *outer-training* (kendala simulasi `Flag Rate <= 40%`, meminimalkan biaya simulasi `FP=$20, FN=$120`), lalu dievaluasi pada *outer-validation*. Tidak dilakukan prosedur kalibrasi probabilitas eksplisit (`CalibratedClassifierCV`), sehingga Brier, Log-Loss, dan ECE merefleksikan probabilitas mentah.

## E. Performa Model (Output Aktual `outputs/tables/`)
1. **Nested CV (`X_dev`, `N = 5.634`, threshold evaluasi dasar `t = 0,50`):**
   - `GradientBoostingClassifier`: `ROC-AUC = 0,8479 ± 0,0138`, `PR-AUC = 0,6635`, `F1 = 0,5826`, `Recall = 0,5077`, `Precision = 0,6848`, `Balanced Acc = 0,7113`, `Brier = 0,1345`, `ECE = 0,0313`, `Fit Time = 12,184 dtk/fold`.
   - `LogisticRegression`: `ROC-AUC = 0,8463 ± 0,0144`, `PR-AUC = 0,6607`, `F1 = 0,5974`, `Recall = 0,5498`, `Precision = 0,6552`, `Balanced Acc = 0,7226`, `Brier = 0,1349`, `ECE = 0,0298`, `Fit Time = 2,000 dtk/fold`.
   - `MLPClassifier (Early Stopping)`: `ROC-AUC = 0,8452 ± 0,0130`, `PR-AUC = 0,6574`, `F1 = 0,5906`, `Recall = 0,5351`, `Fit Time = 12,388 dtk/fold` (`0` *ConvergenceWarning*).
   - `DecisionTreeClassifier`: `ROC-AUC = 0,8283 ± 0,0116`, `PR-AUC = 0,6118`, `F1 = 0,5442`, `Fit Time = 1,706 dtk/fold`.
   - `DummyClassifier`: `ROC-AUC = 0,5000 ± 0,0000`, `PR-AUC = 0,2654`, `F1 = 0,0000`.
2. **Evaluasi Threshold Operasional OOF Outer-Train (`outputs/tables/05b_threshold_operations_summary.csv`):**
   - `GradientBoostingClassifier` (rata-rata `t = 0,27`): total biaya simulasi 5 fold turun dari `$95.360` (`t=0,50`) menjadi `$58.060` (`Recall = 0,7966`, `Flag Rate = 40,29%`, sedikit melewati `40%` karena variansi *out-of-fold*).
   - `LogisticRegression` (rata-rata `t = 0,28`): total biaya simulasi 5 fold turun dari `$89.420` (`t=0,50`) menjadi `$59.260` (`Recall = 0,7860`, `F1 = 0,6329`, `Flag Rate = 39,37%`, tetap patuh `<= 40%`).
3. **Hasil Negatif & Holdout Historis (`outputs/tables/04b_historical_holdout_bootstrap.csv`):**
   - Selisih `GradientBoosting - LogisticRegression` pada Nested CV sangat kecil (`+0,0016` ROC-AUC), dan *paired bootstrap* `3.000` ulangan di holdout historis menunjukkan selisih ROC-AUC (`+0,0046`, 95% CI `[-0,0024; 0,0118]`) maupun selisih biaya di `t = 0,30` (`-$560`, CI `[-$1.940; +$820]`) tidak signifikan pada taraf 95%.

## F. Risiko, Subgrup, dan Keadilan (`outputs/tables/06_subgroup_performance.csv`)
Pada prediksi OOF Nested CV model `GradientBoostingClassifier` dengan *threshold* seleksi outer-train:
- **Kontrak `Two year` (`n = 1.359`, `n_churn = 39`):** `Recall = 0,00%` (`95% CI [0,000; 0,090]`), seluruh `39` *churn* terlewat. Sampel positif kecil (`< 50`) sehingga estimasi memiliki ketidakpastian lebar.
- **Kontrak `One year` (`n = 1.173`, `n_churn = 130`):** `Recall = 16,15%` (`95% CI [0,108; 0,234]`), `Miss Rate = 83,85%`.
- **Tenure > 24 bulan (`n = 3.079`, `n_churn = 439`):** `Recall = 56,95%`, `Miss Rate = 43,05%` vs `tenure <= 24` (`Recall = 89,11%`, `Miss Rate = 10,89%`).
- **SeniorCitizen = 1 (`n = 920`, `n_churn = 378`) vs `0` (`n = 4.714`, `n_churn = 1.117`):** `FPR = 46,31%` pada senior vs `23,02%` pada non-senior. Disparitas performa ini memerlukan audit fitur lanjutan dan **tidak disimpulkan sebagai diskriminasi kausal**.

## G. Privasi dan Keamanan
- Dataset tidak memuat nama, alamat, email, atau nomor identitas warga.
- Pengenal anonim `customerID` dibuang sebelum transformasi fitur maupun pelaporan kasus error.
- Tidak ada kredensial atau data pribadi di dalam repositori maupun arsip keluaran.

## H. Batas Penggunaan dan Kondisi Larangan
- **TIDAK BOLEH** dipakai sebagai sistem otomatis pemutus layanan, penolakan pelanggan, atau penetapan harga sepihak tanpa tinjauan manusia.
- **TIDAK BOLEH** dipakai untuk mengklaim prediksi *churn* masa depan karena data tidak memiliki bukti urutan temporal.
- **TIDAK LAYAK** diterapkan pada operator telekomunikasi nyata tanpa pelatihan ulang pada data lokal yang dilengkapi validasi temporal serta penyesuaian struktur biaya aktual.

## I. Rencana Pemantauan (*Monitoring Plan* — Belum Diimplementasikan)
> **Penegasan Status:** Poin di bawah ini merupakan **rencana tata kelola** untuk prototipe akademik dan **belum dijalankan di sistem produksi mana pun**.

1. **Pemantauan Distribusi Fitur (*Data Drift*):** Pantau pergeseran distribusi `MonthlyCharges`, `tenure`, dan komposisi `Contract`/`InternetService` secara periodik.
2. **Concept Drift & Distribusi Target:** Pantau pergeseran rasio dasar *churn* serta kesesuaian probabilitas mentah (*Brier Score* dan *ECE 10-bin*).
3. **Audit Subgrup & Kapasitas CRM:** Periksa apakah *Flag Rate* aktual tetap `<= 40%` dan pantau `Recall` subgrup kontrak tahunan serta `FPR` segmen `SeniorCitizen = 1`.
4. **Jadwal Evaluasi Ulang & Pemicu Pembaruan:** Disarankan tinjauan berkala setiap kuartal (jika diujicobakan di lingkungan nyata) dengan pemicu *retraining* apabila `ROC-AUC` turun `> 0,03` dari baseline `0,8479` atau terjadi perubahan struktur tarif paket layanan.
