# Model Card — Prediksi Risiko *Telco Customer Churn*

**Versi Dokumen:** 1.0 (Proyek End-to-End Pertemuan 14)  
**Pengembang:** Sayyid Nur Sabiq (NIM: `241730056`, Kelas `5 INF B`)  
**Model Utama:** `GradientBoostingClassifier` (`n_estimators=80, learning_rate=0.10, max_depth=2, subsample=1.0`, `random_state=42`) di dalam `ColumnTransformer` + `Pipeline`  
**Model Pendamping (Baseline Terkalibrasi):** `LogisticRegression(max_iter=1000, random_state=42)`  

---

## 1. Tujuan dan Ruang Lingkup Model
- **Tujuan yang Diizinkan:** Menghasilkan skor probabilitas risiko *churn* per akun pelanggan (`0,0–1,0`) dan menandai akun prioritas intervensi retensi pada ambang operasional terkunci **`t = 0,30`** (meminimalkan biaya kesalahan asimetris `FP = $20`, `FN = $120` di bawah batas kuota panggilan tim CRM maksimal **`40%`** pelanggan per siklus).
- **Ruang Lingkup:** Prototipe riset akademik dan simulasi *decision support* berbasis tinjauan manusia (*human-in-the-loop*) pada pelanggan layanan telekomunikasi.

## 2. Sumber, Lisensi, Karakteristik, dan Keterbatasan Data
- **Sumber Data:** *Telco Customer Churn Dataset* (`data/raw/Telco-Customer-Churn.csv`), diambil dari repositori GitHub IBM ICP4D (`https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`) / IBM Cognos Analytics / Kaggle (`blastchar/telco-customer-churn`).
- **Lisensi:** Repositori GitHub IBM berlisensi **Apache License 2.0** (berkas lisensi data terpisah tidak ditemukan di repositori tersebut; digunakan untuk tujuan edukasi/riset).
- **Karakteristik:** `7.043` baris × `21` kolom asli (`19` fitur masukan: `4` numerik + `15` kategorikal; `11` nilai kosong pada `TotalCharges` saat `tenure = 0`; target biner `Churn`: `26,54%` positif).
- **Keterbatasan Data:** Data merupakan *snapshot* satu waktu tanpa tanggal kalender dan berasal dari perusahaan fiktif; fitur perubahan tagihan dari bulan ke bulan (*time-series*) tidak tersedia; terdapat `22` baris profil kembar identik (tanpa `customerID`) dan `13` baris di `X_test_final` yang profil fiturnya kembar dengan `X_dev`.

## 3. Pengguna serta Konteks Penggunaan yang Dituju
- **Pengguna Utama:** Tim retensi pelanggan (CRM) dan analis bisnis telekomunikasi.
- **Konteks Penggunaan:** Penyusunan daftar prioritas bulanan (*batch scoring*) untuk penawaran promo retensi (diskon, peninjauan paket, atau kontak layanan pelanggan) yang diverifikasi oleh staf CRM sebelum dikirim.

## 4. Model, Preprocessing, Validasi, dan Metrik yang Digunakan
- **Preprocessing (`Pipeline` Anti-Leakage):**
  - Fitur numerik (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`): `SimpleImputer(strategy="median")` + `StandardScaler()`.
  - Fitur kategorikal (15 kolom layanan/kontrak/demografi): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(drop="first", handle_unknown="ignore")` (`30` fitur bersih).
- **Validasi & Pembagian Data:** `train_test_split` `80/20` *stratified* (`SEED = 42`) menjadi `X_dev` (`5.634`) dan `X_test_final` (`1.409`), dengan seleksi berbasis `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` pada `X_dev`.
- **Metrik & Hasil Kunci:**
  - **5-Fold CV (`X_dev`):** `GradientBoosting` P12 meraih `CV ROC-AUC = 0,8495 ± 0,0132`, `PR-AUC = 0,6672`, `Brier = 0,1339` (dibanding `LogisticRegression` `0,8461`, `MLP (32,)` `0,8398`, `DecisionTree` `0,8293`, dan `Dummy` `0,5000`).
  - **Holdout Historis P11–P13 (`X_test_final`, `N = 1.409`, tidak dipakai untuk *tuning*):** `GradientBoosting` mencatat `ROC-AUC = 0,8455`, `PR-AUC = 0,6578`, `ECE = 0,0140`; pada `t = 0,30` meraih `Recall = 0,7727`, `Specificity = 0,7449`, `F1 = 0,6235`, *flag rate* `39,25%`, biaya `$15.480` (vs `$25.000` di `t = 0,50`, dan vs `$16.260` `LogisticRegression` `t = 0,30`).

## 5. Kelompok atau Kondisi yang Berisiko Dirugikan
- **Pelanggan Kontrak Tahunan (`One year` & `Two year`):** Pada OOF `X_dev` (`t = 0,30`), `Recall` kontrak `Two year` adalah **`0,00%`** (`39` dari `39` *churn* terlewat) dan `One year` **`7,69%`** (`120` dari `130` terlewat), sehingga pelanggan kontrak tahunan yang berniat berhenti berisiko besar luput dari dukungan retensi.
- **Pelanggan Lama (`tenure > 24` bulan):** *Miss rate* (`FN`) mencapai **`51,03%`** dibanding **`12,69%`** pada pelanggan baru (`tenure <= 24`).
- **Pelanggan `SeniorCitizen = 1`:** Mengalami *False Positive Rate* (**`40,04%`**) dua kali lipat kelompok non-senior (**`20,04%`**), berisiko terlalu sering ditandai sebagai calon *churn* meski loyal.

## 6. Batas Penggunaan dan Kondisi Larangan Penggunaan
- **DILARANG** dipakai untuk keputusan otomatis yang merugikan pelanggan (pemutusan layanan, kenaikan tarif sepihak, penolakan kredit/layanan) tanpa tinjauan manusia.
- **DILARANG** dipakai lintas perusahaan/negara tanpa kalibrasi ulang dan pelatihan ulang pada data lokal.
- **TIDAK LAYAK** dipakai bila kapasitas intervensi CRM jauh di bawah `39%` tanpa menurunkan ambang/menyesuaikan kuota, atau bila fitur masukan saat inferensi berbeda definisi dari skema *snapshot* ini.

## 7. Potensi Bias, Risiko Etika, Privasi, dan Penyalahgunaan
- **Bias Subgrup:** Korelasi fitur `SeniorCitizen`, `Fiber optic`, dan `MonthlyCharges` berpotensi memicu ketimpangan tingkat *false alarm* (`40,04%` vs `20,04%`).
- **Privasi:** Data benchmark publik tidak memuat nama, alamat, atau nomor telepon; pada implementasi nyata, `customerID` dan data PII wajib dienkripsi/dipisahkan sesuai regulasi perlindungan data (UU PDP).
- **Risiko Penyalahgunaan:** Menginterpretasikan bobot fitur atau *feature importance* sebagai hubungan sebab-akibat (*kausalitas*), atau memakai `t = 0,50` secara membuta sehingga biaya salah klasifikasi melonjak (`$25.000` vs `$15.480`).

## 8. Rencana Pemantauan serta Pembaruan Model
1. **Pemantauan Berkala:** Lacak distribusi skor prediksi bulanan (*Population Stability Index* / *data drift*), *flag rate* aktual (`<= 40%`), serta *ECE* / kalibrasi probabilitas dan *FPR* per subgrup (`SeniorCitizen`, `Contract`, `tenure`).
2. **Audit Kinerja Lapangan:** Evaluasi *Recall*, *Precision*, dan penghematan biaya aktual setelah hasil penawaran retensi nyata tercatat setiap kuartal.
3. **Pemicu Pelatihan Ulang (*Retraining*):** Lakukan *retraining* pada *window* data terbaru apabila *flag rate* menembus `40%`, `ROC-AUC` turun `> 0,03` dari baseline `0,8495`, atau struktur tarif/kontrak perusahaan berubah signifikan; sekaligus uji rasio fitur tagihan historis dan kalibrasi terpisah segmen kontrak.
