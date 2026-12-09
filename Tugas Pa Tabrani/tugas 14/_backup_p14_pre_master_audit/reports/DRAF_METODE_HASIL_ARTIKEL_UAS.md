# Draf Bagian Metode dan Hasil Artikel UAS
**Rancangan Target Publikasi (SINTA 4):** *Jurnal SNATI UII* (`E-ISSN 2807-5935`)  
**Penulis:** Sayyid Nur Sabiq (`NIM: 241730056`, Program Studi Informatika, Kelas `5 INF B`)  
**Rancangan Judul:** *Evaluasi Model Klasifikasi Customer Churn Telekomunikasi Berbasis Biaya Asimetris, Kendala Kapasitas CRM, dan Audit Stabilitas Multi-Seed*

---

## Metode Penelitian

### 1. Sumber Data dan Rumusan Masalah
Penelitian ini menggunakan dataset publik *Telco Customer Churn* (`Telco-Customer-Churn.csv`, IBM Cognos Analytics / repositori GitHub IBM ICP4D berlisensi Apache 2.0) yang terdiri atas `7.043` akun pelanggan dan `21` atribut. Kolom pengenal unik `customerID` dibuang sebelum pemodelan sehingga tersisa `19` fitur masukan (`4` fitur numerik: `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`; serta `15` fitur kategorikal profil demografis dan layanan) untuk memprediksi target biner `Churn` (`Yes = 1` sebanyak `1.869` akun atau `26,54%`; `No = 0` sebanyak `5.174` akun atau `73,46%`). Sebanyak `11` baris pada `TotalCharges` yang berisi karakter spasi (`tenure = 0`) dikonversi secara deterministik menjadi nilai hilang (`NaN`) untuk ditangani pada tahap prapemrosesan.

### 2. Pembagian Data dan Pipeline Anti-Leakage
Untuk mencegah kebocoran data (*data leakage*), pembagian data `train_test_split` rasio `80:20` secara berstrata (`random_state = 42`) dilakukan terlebih dahulu menjadi himpunan pengembangan `X_dev` (`5.634` baris) dan himpunan uji historis `X_test_final` (`1.409` baris). Seluruh transformasi data dibungkus di dalam `ColumnTransformer` dan `Pipeline`: fitur numerik diimputasi menggunakan median dan diskalakan dengan `StandardScaler`, sedangkan fitur kategorikal diimputasi menggunakan modus (*most frequent*) lalu dikodekan memakai `OneHotEncoder(drop="first", handle_unknown="ignore")`, menghasilkan `30` fitur bersih. Seluruh parameter transformasi hanya dipelajari dari data latih pada masing-masing lipatan (*fold*).

### 3. Model Pembanding, Validasi Silang, dan Parameter Operasional
Lima konfigurasi dievaluasi secara adil menggunakan skema validasi `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` dan `Pipeline` yang sama pada `X_dev`:
1. `DummyClassifier(strategy="most_frequent")` sebagai baseline naif.
2. `LogisticRegression(max_iter=1000)` sebagai baseline linear terkalibrasi (P11).
3. `DecisionTreeClassifier(max_depth=5, min_samples_leaf=20)` sebagai pembanding non-linear berbasis aturan.
4. `MLPClassifier(hidden_layer_sizes=(32,), activation="relu", solver="adam", alpha=0.001, learning_rate_init=0.001, batch_size=64, max_iter=300, early_stopping=True, validation_fraction=0.15, n_iter_no_change=15)` sebagai pembanding jaringan saraf dasar (P13).
5. `GradientBoostingClassifier(n_estimators=80, learning_rate=0.10, max_depth=2, subsample=1.0)` hasil *hyperparameter tuning* terkendali 24 kandidat (`121` fit) pada `X_dev` (P12).

Metrik evaluasi utama mencakup `ROC-AUC`, `PR-AUC`, `Brier Score`, `Log-Loss`, serta `Expected Calibration Error` (`ECE 10-bin`). Untuk kesesuaian operasional CRM, diterapkan matriks biaya asimetris `C_FP = $20` (insentif terbuang pada pelanggan loyal) dan `C_FN = $120` (kehilangan pelanggan *churn*) di bawah batas kapasitas maksimal `40%` akun terintervensi, menggunakan ambang `t = 0,30` yang telah dikunci pada validasi P11 (dilaporkan terpisah dari ambang default `t = 0,50`). Uji signifikansi selisih performa dilakukan dengan *paired bootstrap* `3.000` ulangan (`SEED = 42`), disertai analisis kesalahan per segmen pada prediksi *out-of-fold* (OOF) `X_dev`.

---

## Hasil dan Pembahasan

### 1. Perbandingan 5-Fold Cross-Validation dan Biaya Komputasi (`X_dev`, $N = 5.634$)
Berdasarkan evaluasi **5-Fold Stratified CV** pada `X_dev` (Tabel 2 proyek), `GradientBoostingClassifier` P12 meraih skor validasi tertinggi (**ROC-AUC = `0,8495 ± 0,0132`**, **PR-AUC = `0,6672`**, **Brier Score = `0,1339`**, `Gap = 0,0129`), disusul tipis oleh `LogisticRegression` (**ROC-AUC = `0,8461 ± 0,0125`**, **PR-AUC = `0,6614`**, `Gap = 0,0034`). Kedua model tersebut mengungguli `MLPClassifier (32,)` (**ROC-AUC = `0,8398 ± 0,0077`** pada `SEED = 42`, rata-rata 5 *seed* `0,8431 ± 0,00205`), `DecisionTree (max_depth=5)` (**ROC-AUC = `0,8293 ± 0,0103`**, `PR-AUC = 0,6111`), dan `DummyClassifier` (`0,5000`). Dari benchmark waktu komputasi terkontrol (*warm-up* + 3 ulangan, `n_jobs = 1`), `DecisionTree` (`0,37 dtk`) dan `LogisticRegression` (`0,48 dtk`) merupakan yang tercepat, sedangkan `GradientBoosting` (`2,03 dtk`) tetap lebih cepat dibandingkan `MLPClassifier` (`3,34 dtk`) yang bersifat *black-box*.

### 2. Evaluasi pada Holdout Historis P11–P13 ($N = 1.409$) dan Uji Bootstrap
Pada evaluasi `X_test_final` (Tabel 3 proyek), `GradientBoosting` meraih **ROC-AUC = `0,8455`**, **PR-AUC = `0,6578`**, dan kalibrasi terbaik (**ECE = `0,0140`** dibanding `0,0251` pada `LogisticRegression` dan `0,0256` pada `MLP`). Pergeseran ambang dari bawaan `t = 0,50` ke ambang operasional `t = 0,30` menurunkan total biaya kesalahan seluruh model secara drastis karena penalti `FN` enam kali lebih mahal daripada `FP`: biaya `GradientBoosting` turun dari `$25.000` (`Recall = 0,4866`) menjadi **`$15.480`** (`Recall = 0,7727`, `Specificity = 0,7449`, `F1 = 0,6235`, *flag rate* `39,25%`), dibandingkan `$16.260` pada `LogisticRegression` (`t = 0,30`, *flag rate* `38,54%`), `$16.660` pada `MLP` (`35,98%`), dan `$16.200` pada `DecisionTree` (`40,81%`, melampaui kuota CRM `40%`).

Namun demikian, sebagai laporan jujur atas **hasil negatif**, uji *paired bootstrap* `3.000` ulangan (Tabel 4 proyek) menunjukkan selisih `GradientBoosting` terhadap `LogisticRegression` maupun `MLP` pada `ROC-AUC` (`+0,0034`, 95% CI `[-0,0029; 0,0099]`) dan penghematan biaya `t = 0,30` (`-$780`, CI `[-$1.960; +$420]`) masih menyeberangi nol; keunggulan signifikan secara statistik hanya terlihat pada `PR-AUC` terhadap `LogisticRegression` (`+0,0230`, CI `[0,0019; 0,0426]`) serta `ROC-AUC`/`PR-AUC` terhadap `DecisionTree`. Hal ini membuktikan bahwa pada dataset tabular $N = 7.043$, **penyelarasan ambang berbasis biaya asimetris (`t = 0,30`) jauh lebih berdampak terhadap penghematan bisnis (`~$5.720–$9.520`) dibandingkan pergantian algoritma dari model linear ke model non-linear kompleks**.

### 3. Analisis Kesalahan Segmen dan Keterbatasan
Audit segmen OOF `X_dev` untuk model final `GradientBoosting` pada `t = 0,30` (Tabel 5 proyek) mengungkap tiga celah kritis: (1) segmen kontrak tahunan mengalami tingkat luput tinggi (`Two year Recall = 0,00%`, `39/39` terlewat; `One year Recall = 7,69%`, `120/130` terlewat); (2) pelanggan lama (`tenure > 24`) memiliki *miss rate* `51,03%` vs `12,69%` pada `tenure <= 24`, sementara kontrak `Month-to-month` terkena `FPR = 50,51%`; dan (3) kelompok `SeniorCitizen = 1` mengalami `FPR = 40,04%`, dua kali lipat non-senior (`20,04%`). Keterbatasan lain mencakup sifat *snapshot* data tanpa tanggal kalender, `13` baris holdout yang profil fiturnya identik dengan `X_dev`, serta fakta bahwa `X_test_final` sudah pernah dievaluasi pada iterasi tugas sebelumnya (P11–P13) sebelum penyatuan akhir ini.
