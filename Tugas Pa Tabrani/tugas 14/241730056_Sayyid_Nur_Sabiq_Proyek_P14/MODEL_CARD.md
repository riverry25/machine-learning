# Model Card — Klasifikasi Status Historis *Telco Customer Churn*

**Versi Dokumen:** 3.0 (Pasca-Audit Eksternal & Revisi Siklus 2 P14)  
**Mahasiswa / Pengembang:** Sayyid Nur Sabiq (`NIM: 241730056`, Kelas `5 INF B`)  
**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*) — Dosen: Ahmad Tabrani  
**Kandidat Peringkat Tertinggi (ROC-AUC Nested CV):** `GradientBoostingClassifier` (`0,8481 ± 0,0158`)  
**Kandidat Pendamping Sederhana & Konsisten Batas Simulasi:** `LogisticRegression` (`ROC-AUC = 0,8463 ± 0,0142`, biaya simulasi 5-fold lebih rendah `$58.020` vs `$58.480`, `Flag Rate = 39,88% <= 40%`, waktu seleksi+latih ~5,6× lebih cepat)  

---

## A. Tujuan dan Ruang Lingkup Model
- **Tujuan yang Dituju:** Melakukan **analisis klasifikasi status *churn* historis pada dataset *snapshot*** serta **eksperimen akademik metodologi pembelajaran mesin** (membandingkan diskriminasi algoritma tabular, kualitas probabilitas mentah, dan simulasi sensitivitas kebijakan *threshold* biaya asimetris).
- **Bukan Tujuan Model:** Dokumentasi resmi IBM menjelaskan bahwa kolom `Churn` menandai apakah pelanggan telah meninggalkan perusahaan dalam bulan terakhir, tanpa *timestamp* pencatatan fitur versus kejadian *churn* maupun status kelayakan kontak akun aktif. Oleh karena itu, model **tidak dibenarkan** dipakai sebagai alat penentuan daftar kontak retensi prospektif atau kampanye *win-back*.
- **Jenis Permasalahan & Target:** Klasifikasi biner atas status `Churn` pada *snapshot* (`Yes = 1`, `No = 0`).

## B. Sumber dan Karakteristik Data
- **Nama Dataset:** *Telco Customer Churn Dataset* (`data/raw/Telco-Customer-Churn.csv`).
- **Sumber Resmi:** Repositori GitHub IBM ICP4D (`IBM/telco-customer-churn-on-icp4d`), dokumentasi IBM Cognos Analytics (`https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn`), serta Kaggle (`blastchar/telco-customer-churn`).
- **Validasi Checksum (`SHA-256`):** `load_raw_dataset()` memvalidasi secara aktif *checksum* kanonis (normalisasi LF) terhadap `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91` (berkas rusak/terubah ditolak dengan `ValueError`). *Raw hash* lokal CRLF (`88BE4B...`) dicatat terpisah pada `split_manifest.json`.
- **Status Lisensi:** Repositori kode sumber IBM berlisensi Apache License 2.0, namun **lisensi atau izin redistribusi dataset belum dapat diverifikasi secara independen**. Berkas CSV mentah **tidak disertakan** di dalam arsip `.zip` distribusi.
- **Jumlah Sampel & Karakteristik:** `7.043` baris × `21` kolom (`1.869` `Churn = Yes` / `26,54%`, `5.174` `Churn = No` / `73,46%`); `19` fitur (`4` numerik + `15` kategorikal); `customerID` dibuang; `11` nilai kosong pada `TotalCharges` (seluruhnya `tenure = 0`); `0` duplikasi `customerID`; `22` duplikasi fitur+label; `40` duplikasi fitur tanpa label dengan `18` profil berlabel konflik (`42` baris); serta `13` profil fitur di `X_test_final` yang muncul juga di `X_dev`.

## C. Pengguna dan Konteks Penggunaan
- **Pengguna yang Dituju:** Dosen peninjau, peneliti/mahasiswa pembelajaran mesin, dan auditor metodologi eksperimen tabular.
- **Konteks Penggunaan:** Pembelajaran akademik, reproduksi studi klasifikasi status historis, serta simulasi teoretis pengaruh matriks biaya asimetris (`FP = $20`, `FN = $120`, batas proporsi *flag* `40%`) terhadap pemilihan *threshold*.

## D. Metode dan Pipeline
- **Pipeline Preprocessing Anti-Leakage (`ColumnTransformer` + `Pipeline`):**
  - Numerik (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`): `SimpleImputer(strategy="median")` + `StandardScaler()` (uji sensitivitas imputasi `0.0` di `outputs/tables/03_imputation_sensitivity.csv` menghasilkan selisih `< 0,0002` ROC-AUC).
  - Kategorikal (15 fitur): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(drop="first", handle_unknown="ignore")`.
- **Pembagian Data:** `train_test_split` `80:20` *stratified* (`SEED = 42`) menghasilkan `X_dev` (`5.634` baris) dan `X_test_final` (`1.409` baris, berstatus **Historical Holdout Evaluation** karena pernah diperiksa pada P11–P13).
- **Nested CV & Seleksi Threshold Terpisah:** `5-fold StratifiedKFold` luar × `3-fold StratifiedKFold` dalam dengan anggaran *tuning* setara (`12` kandidat `GridSearchCV` per model aktif; `DummyClassifier` tanpa tuning). Di setiap *outer fold*, `outer-training` dipisahkan menjadi `80%` (`X_tune_tr`) untuk `GridSearchCV` dan `20%` (`X_thr_cal`) yang tidak disentuh *tuning* khusus untuk memilih *threshold* `t_k` pada rentang `[0.00, 1.00]`, lalu model terbaik di-*refit* pada penuh `outer-training` dan diuji pada `outer-validation`.
- **Probabilitas Mentah:** Tidak dijalankan prosedur kalibrasi eksplisit (`CalibratedClassifierCV`); Brier, Log-Loss, dan ECE merefleksikan kualitas probabilitas mentah.

## E. Performa Model (Output Aktual v3 `outputs/tables/`)
1. **Nested CV (`X_dev`, `N = 5.634`, threshold dasar `t = 0,50`):**
   - `GradientBoostingClassifier`: `ROC-AUC = 0,8481 ± 0,0158`, `PR-AUC = 0,6654`, `F1 = 0,5702`, `Recall = 0,4896`, `Precision = 0,6847`, `Balanced Acc = 0,7039`, `Brier = 0,1345`, `ECE = 0,0357`, `Total Selection/Training Time = 10,359 dtk/fold`, `Final Refit Time = 0,387 dtk/fold`.
   - `LogisticRegression`: `ROC-AUC = 0,8463 ± 0,0142`, `PR-AUC = 0,6603`, `F1 = 0,5974`, `Recall = 0,5505`, `Precision = 0,6545`, `Balanced Acc = 0,7227`, `Brier = 0,1350`, `ECE = 0,0301`, `Total Selection/Training Time = 1,838 dtk/fold`, `Final Refit Time = 0,054 dtk/fold`.
   - `MLPClassifier (Early Stopping)`: `ROC-AUC = 0,8451 ± 0,0123`, `PR-AUC = 0,6598`, `F1 = 0,6014`, `Recall = 0,5525`, `Balanced Acc = 0,7254`, `Total Selection/Training Time = 11,671 dtk/fold`, `Final Refit Time = 0,604 dtk/fold` (`0` *ConvergenceWarning*).
   - `DecisionTreeClassifier`: `ROC-AUC = 0,8293 ± 0,0105`, `PR-AUC = 0,6084`, `F1 = 0,5386`, `Total Selection/Training Time = 1,454 dtk/fold`, `Final Refit Time = 0,037 dtk/fold`.
   - `DummyClassifier`: `ROC-AUC = 0,5000 ± 0,0000`, `PR-AUC = 0,2654`, `F1 = 0,0000`.
2. **Realisasi Simulasi Kebijakan Threshold Per-Fold (`outputs/tables/05b_threshold_operations_summary.csv`):**
   - `LogisticRegression` (rata-rata `t = 0,278`): biaya simulasi 5 fold turun dari `$89.340` (`t=0,50`) menjadi **`$58.020`** (`Recall = 0,7946`, `F1 = 0,6351`, **`Flag Rate = 39,88%`** — memenuhi batas simulasi `<= 40%`).
   - `GradientBoostingClassifier` (rata-rata `t = 0,272`): biaya simulasi 5 fold turun dari `$98.340` (`t=0,50`) menjadi **`$58.480`** (`Recall = 0,7940`, `F1 = 0,6319`, **`Flag Rate = 40,17%`** — sedikit melampaui `40%` sebesar `+0,17` poin persentase karena variansi antar-fold).
3. **Hasil Negatif & Holdout Historis (`outputs/tables/04b_historical_holdout_bootstrap.csv`):**
   - Selisih `GradientBoosting - LogisticRegression` pada Nested CV `ROC-AUC` hanya `+0,0018`, dan `LogisticRegression` justru lebih hemat biaya simulasi serta lebih patuh batas `40%` pada *outer-validation*. Uji *paired bootstrap* `3.000` ulangan di holdout historis (`N = 1.409`) menunjukkan selisih ROC-AUC (`+0,0047`, 95% CI `[-0,0018; 0,0114]`) maupun biaya simulasi di `t = 0,30` (`-$1.040`, 95% CI `[-$2.380; +$300]`) tidak signifikan 95%.

## F. Risiko, Subgrup, dan Keadilan (`outputs/tables/06_subgroup_performance.csv`)
Pada prediksi OOF Nested CV `GradientBoostingClassifier` dengan kebijakan threshold per-fold:
- **Kontrak `Two year` (`n = 1.359`, `n_churn = 39`):** `Recall = 0,00%` (`95% CI [0,000; 0,090]`), `Miss Rate = 100,00%`. Sampel positif kecil (`< 50`) sehingga interval ketidakpastian lebar.
- **Kontrak `One year` (`n = 1.173`, `n_churn = 130`):** `Recall = 11,54%` (`95% CI [0,071; 0,182]`), `Miss Rate = 88,46%`.
- **Tenure > 24 bulan (`n = 3.079`, `n_churn = 439`):** `Recall = 53,99%`, `Miss Rate = 46,01%` vs `tenure <= 24` (`Recall = 89,96%`, `Miss Rate = 10,04%`).
- **SeniorCitizen = 1 (`n = 920`, `n_churn = 378`) vs `0` (`n = 4.714`, `n_churn = 1.117`):** `FPR = 45,94%` vs `22,99%`. Disparitas statistik ini bukan bukti kausal diskriminasi dan memerlukan penyelidikan fitur lebih lanjut.

## G. Privasi dan Keamanan
- Dataset tidak memuat nama, alamat, email, atau nomor identitas pribadi; `customerID` dibuang sebelum pemodelan dan tidak muncul pada laporan kasus kesalahan.
- Tidak ada kredensial, token API, maupun *absolute path* komputer lokal pada laporan pengujian yang disanitasi.

## H. Batas Penggunaan dan Kondisi Larangan
- **DILARANG** digunakan untuk menghasilkan daftar target retensi/kontak prospektif atau *win-back* operasional karena dataset *snapshot* tidak membuktikan fitur direkam sebelum pelanggan berhenti maupun kelayakan kontak akun aktif.
- **DILARANG** digunakan untuk keputusan otomatis merugikan pelanggan (pemutusan layanan, perubahan tarif sepihak, penolakan layanan).
- **TIDAK LAYAK** diterapkan lintas perusahaan/periode tanpa dataset ber-*timestamp* tervalidasi dan kalibrasi ulang lokal.

## I. Rencana Pemantauan (*Monitoring Plan* — Rancangan Akademik, Belum Berjalan)
> **Penegasan Status:** Daftar di bawah merupakan **rancangan tata kelola** jika di kemudian hari sebuah model baru dikembangkan pada data operasional ber-*timestamp*; tidak ada sistem pemantauan aktif yang berjalan pada proyek akademik ini.

1. **Data Drift & Concept Drift:** Pantau pergeseran distribusi fitur utama, proporsi target `Churn`, serta metrik probabilitas (*Brier Score*, *ECE*).
2. **Audit Subgrup & Kepatuhan Batas Flag:** Evaluasi berkala `Recall` kontrak tahunan, `FPR` segmen `SeniorCitizen = 1`, dan kestabilan *Flag Rate* terhadap kuota operasional nyata.
3. **Pemicu Evaluasi & Pelatihan Ulang:** Tinjauan kuartalan dengan pemicu *retraining* jika `ROC-AUC` turun `> 0,03` dari baseline atau skema produk/tarif berubah.
