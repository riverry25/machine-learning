# BERKAS PENDUKUNG PRODUK AKHIR TUGAS 02 (P02)
## Paradigma Pembelajaran, Representasi Data, dan Baseline
**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Nama Mahasiswa:** Sayyid Nur Sabiq  
**NIM:** 241730056 | **Kelas:** 5 INF B  
**Topik Pembelajaran:** Representasi Matriks Fitur, Pemilihan Paradigma Supervised, Kamus Data, dan Diagnosis Bias-Variance  

---

## 1. Kamus Data Lengkap (21 Variabel)

Dataset `Telco-Customer-Churn.csv` terdiri dari 21 variabel dengan pembagian peran, tipe data, dan kardinalitas nilai sebagai berikut:

| No | Nama Variabel | Tipe Data Asli | Tipe Representasi | Peran Fitur | Rentang Nilai / Kategori | Keterangan Operasional |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `customerID` | Object / String | Teks Kategorikal | **ID Unik (Didrop)** | 7.043 string acak | Nomor akun unik (tidak memiliki bobot prediktif). |
| 2 | `gender` | Object / String | Kategorikal Nominal | Fitur Demografi | `Male`, `Female` | Jenis kelamin pelanggan. |
| 3 | `SeniorCitizen` | Integer | Biner Numerik | Fitur Demografi | `0`, `1` | Indikator pelanggan lansia (1=Ya, 0=Tidak). |
| 4 | `Partner` | Object / String | Kategorikal Biner | Fitur Demografi | `Yes`, `No` | Status apakah memiliki pasangan. |
| 5 | `Dependents` | Object / String | Kategorikal Biner | Fitur Demografi | `Yes`, `No` | Status apakah memiliki tanggungan anak/keluarga. |
| 6 | `tenure` | Integer | Numerik Rasio | Fitur Perilaku Akun | $0 \text{ s.d. } 72\text{ bulan}$ | Durasi masa langganan aktif. |
| 7 | `PhoneService` | Object / String | Kategorikal Biner | Fitur Layanan | `Yes`, `No` | Berlangganan telepon kabel rumah. |
| 8 | `MultipleLines` | Object / String | Kategorikal Nominal | Fitur Layanan | `No`, `Yes`, `No phone service` | Fasilitas banyak sambungan saluran telepon. |
| 9 | `InternetService` | Object / String | Kategorikal Nominal | Fitur Layanan | `DSL`, `Fiber optic`, `No` | Jenis infrastruktur koneksi internet. |
| 10 | `OnlineSecurity` | Object / String | Kategorikal Nominal | Fitur Layanan | `No`, `Yes`, `No internet service` | Layanan tambahan keamanan siber/antivirus. |
| 11 | `OnlineBackup` | Object / String | Kategorikal Nominal | Fitur Layanan | `No`, `Yes`, `No internet service` | Layanan komputasi awan pencadangan data. |
| 12 | `DeviceProtection`| Object / String | Kategorikal Nominal | Fitur Layanan | `No`, `Yes`, `No internet service` | Asuransi perlindungan perangkat keras. |
| 13 | `TechSupport` | Object / String | Kategorikal Nominal | Fitur Layanan | `No`, `Yes`, `No internet service` | Layanan bantuan teknis prioritas 24/7. |
| 14 | `StreamingTV` | Object / String | Kategorikal Nominal | Fitur Layanan | `No`, `Yes`, `No internet service` | Langganan siaran televisi kabel digital. |
| 15 | `StreamingMovies`| Object / String | Kategorikal Nominal | Fitur Layanan | `No`, `Yes`, `No internet service` | Langganan akses film *video-on-demand*. |
| 16 | `Contract` | Object / String | Kategorikal Ordinal | Fitur Kontrak | `Month-to-month`, `One year`, `Two year` | Bentuk ikatan perjanjian langganan. |
| 17 | `PaperlessBilling`| Object / String | Kategorikal Biner | Fitur Akun | `Yes`, `No` | Pengiriman tagihan via elektronik (digital). |
| 18 | `PaymentMethod` | Object / String | Kategorikal Nominal | Fitur Pembayaran | 4 metode pembayaran | `Electronic check`, `Mailed check`, `Bank transfer`, `Credit card`. |
| 19 | `MonthlyCharges` | Float | Numerik Kontinu | Fitur Finansial | $\$18.25 \text{ s.d. } \$118.75$ | Biaya tagihan per bulan dalam dollar AS. |
| 20 | `TotalCharges` | Object $\rightarrow$ Float | Numerik Kontinu | Fitur Finansial | $\$18.80 \text{ s.d. } \$8684.80$ | Akumulasi total tagihan yang telah dibayar. |
| 21 | `Churn` | Object / String | Biner $\{0, 1\}$ | **TARGET KELUARAN (CHURN)** | `No` (0), `Yes` (1) | **Klasifikasi biner target status Churn pelanggan, di mana:**<br>• Status Berhenti / Churn Positif (`Churn = 'Yes'`): Pelanggan memutuskan berhenti menggunakan layanan pada bulan berjalan.<br>• Status Bertahan / Churn Negatif (`Churn = 'No'`): Pelanggan memperpanjang masa langganan atau tagihan bulanan berlanjut. |

---

## 2. Pemisahan Matriks Fitur Prediktor dan Vektor Target (Status Churn) yang Benar

### A. Formulasi Representasi Matematika
Sebelum model dapat dilatih, struktur tabel mentah ditransformasikan ke dalam representasi ruang data:
* **Pembuangan Kolom Non-Informatif:** Kolom pengenal akun `customerID` dihilangkan karena nilai ID acak dapat menyebabkan model menghafal identitas alih-alih mempelajari pola umum (*overfitting pada noise*).
* **Vektor Target (Status Churn):** Target `Churn` didefinisikan secara operasional:
  Klasifikasi biner status Churn, di mana:
  * Kategori 1 (`Churn = 'Yes'`): Pelanggan memutuskan berhenti menggunakan layanan pada bulan berjalan (1.869 akun / **26,54%**).
  * Kategori 0 (`Churn = 'No'`): Pelanggan memperpanjang masa langganan atau tagihan bulanan berlanjut (5.174 akun / **73,46%**).

  Secara matematis diformulasikan sebagai:
  **Vektor Target Keluaran (Status Churn):** Bernilai 1 jika pelanggan berhenti berlangganan (Yes) dan bernilai 0 jika pelanggan tetap berlangganan (No) untuk seluruh 7.043 akun.
* **Matriks Fitur (Variabel Prediktor):** Seluruh 19 variabel layanan pelanggan disusun ke dalam matriks fitur berukuran 7.043 baris dan 19 kolom:
  **Matriks Fitur Masukan:** Terdiri dari 7.043 baris pelanggan dan 19 kolom fitur profil layanan.

### B. Prosedur Pembagian Partisi (*Stratified Split*)
Pemisahan data dilakukan sebelum tahapan rekayasa fitur apa pun untuk mencegah kebocoran data (*data leakage*):
* **Rasio Partisi:** 80% Data Latih (*Train Set*) dan 20% Data Validasi (*Validation Set*).
* **Parameter Pengacakan:** `random_state = 42` untuk menjamin replikasi eksperimen 100%.
* **Stratifikasi Target (stratifikasi berdasarkan proporsi target Churn):** Karena kelas target tidak seimbang (73,46% vs 26,54%), stratifikasi wajib diterapkan agar rasio kelas positif pada kedua partisi terjaga sempurna:
  * **Data Latih ($N_{\text{train}} = 5.634$ akun):** Status Churn Positif (Yes) sebanyak 1.495 akun (**26,54%**), Status Churn Negatif (No) sebanyak 4.139 akun (**73,46%**).
  * **Data Validasi ($N_{\text{val}} = 1.409$ akun):** Status Churn Positif (Yes) sebanyak 374 akun (**26,54%**), Status Churn Negatif (No) sebanyak 1.035 akun (**73,46%**).

---

## 3. Alasan Pemilihan Paradigma Pembelajaran Mesin

### A. Mengapa Memilih *Supervised Learning (Klasifikasi Biner)*?
Masalah *Customer Churn* ini wajib diselesaikan menggunakan paradigma **Supervised Learning (Pembelajaran Terarah)** karena:
1. **Ketersediaan Ground Truth:** Perusahaan telekomunikasi memiliki rekaman historis faktual mengenai akun mana yang benar-benar berhenti berlangganan (`Churn = 'Yes'`) dan mana yang tetap setia (`Churn = 'No'`).
2. **Keluaran Berupa Keputusan Biner:** Sasaran tugas adalah membedakan dua kondisi tegas (Berhenti vs Bertahan), bukan mengelompokkan tanpa arah (*Unsupervised*) dan bukan mempelajari kebijakan aksi berbasis hadiah lingkungan (*Reinforcement Learning*).

### B. Perbedaan Konseptual Mendasar dalam Supervised Learning:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PARAMETER vs HYPERPARAMETER                              │
│                                                                             │
│ • Parameter: Nilai internal yang dipelajari dan diperbarui secara otomatis  │
│   oleh algoritma dari data latih saat proses optimasi berlangsung.          │
│   Contoh: Bobot koefisien regresi (w) dan bias/intercept (b).               │
│                                                                             │
│ • Hyperparameter: Konfigurasi eksternal yang ditentukan oleh perancang     │
│   sistem SEBELUM pelatihan dimulai untuk mengontrol arsitektur model.       │
│   Contoh: Nilai kedalaman pohon (max_depth), jumlah tetangga (k pada KNN),  │
│   dan parameter regularisasi (C atau alpha).                                │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                    FUNGSI LOSS vs METRIK EVALUASI                           │
│                                                                             │
│ • Fungsi Loss (Loss Function): Fungsi matematis kontinu dan dapat           │
│   diturunkan (differentiable) yang dihitung per iterasi untuk memandu       │
│   algoritma mengoreksi kesalahan bobot melalui gradien.                     │
│   Contoh: Binary Cross-Entropy (Log Loss) dan Mean Squared Error (MSE).     │
│                                                                             │
│ • Metrik Evaluasi: Ukuran kinerja akhir yang dapat diinterpretasikan secara │
│   intuitif oleh manusia dan bisnis untuk menilai keberhasilan model.        │
│   Contoh: Accuracy, Precision, Recall, F1-Score, dan ROC-AUC.              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Evaluasi Baseline Sederhana

Sebelum menguji model parametrik maupun non-parametrik, kinerja diukur terhadap dua baseline:
1. **Baseline 1: Dummy Majority (`strategy='most_frequent'`):**
   * Menebak seluruh pelanggan tidak churn (Status Churn Negatif (No)).
   * *Skor Train & Validasi:* Akurasi = **73,46%**, Recall Churn = **0,00%**, F1-Score = **0,0000**.
   * *Kelemahan:* Model tampak memiliki akurasi semu 73,46%, tetapi sama sekali tidak berguna secara operasional karena gagal mendeteksi satu pun pelanggan yang akan churn.
2. **Baseline 2: Heuristik Bisnis CRM (Aturan Praktis Lapangan):**
   * Aturan Bisnis: Memprediksi pelanggan akan berhenti (Status Churn Positif (Yes)) jika pelanggan memiliki jenis kontrak bulanan (*Month-to-month*) dan masa berlangganan singkat selama 12 bulan atau kurang ($\text{tenure} \le 12\text{ bulan}$); selain itu diprediksi tetap bertahan (Status Churn Negatif (No)).
   * *Skor Validasi ($N=1.409$):* Akurasi = **74,88%**, Recall Churn = **56,15%**, F1-Score = **0,5426**.
   * *Kelebihan:* Jauh lebih unggul dibanding baseline naif karena mampu menangkap 210 pelanggan churn pada data validasi.

---

## 5. Diagnosis Awal: Underfitting vs Good Fit vs Overfitting

Berdasarkan eksperimen perbandingan skor pelatihan (*Train Set*) melawan skor validasi (*Validation Set*) pada data hasil split 80:20:

### Tabel Diagnosis Kinerja Empiris:
| Model / Konfigurasi | Train Accuracy | Validation Accuracy | Validation Recall | Validation F1 | Gap Akurasi (Train - Val) | Diagnosis Status Generalisasi |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline Dummy (Majority)** | 73,46% | 73,46% | 0,00% | 0,0000 | 0,00% | **Underfitting Ekstrem** (Bias sangat tinggi, mengabaikan seluruh fitur prediktor). |
| **Baseline Heuristik CRM** | 74,07% | 74,88% | 56,15% | 0,5426 | -0,81% | **Underfitting Moderat** (Aturan terlalu kaku, tidak mampu menangkap pola non-linier). |
| **Decision Tree Dangkal (`depth=3`)** | 79,11% | 78,71% | 44,39% | 0,4949 | +0,40% | **Underfitting Ringan** (Pohon terlalu sederhana untuk variasi data telekomunikasi). |
| **Logistic Regression** | **80,51%** | **80,70%** | **56,15%** | **0,6069** | **-0,19%** | **Good Fit** (Kinerja seimbang dan stabil, skor validasi konsisten dengan skor latih). |
| **Decision Tree Bebas (`depth=None`)**| **99,80%** | **72,53%** | **47,86%** | **0,4805** | **+27,27%** | **Overfitting Parah** (Varians sangat tinggi; menghafal noise data latih sehingga runtuh di validasi). |

### Analisis Kritis Diagnosis:
1. **Gejala Underfitting (High Bias):**
   Terlihat pada *Baseline Dummy* dan *Decision Tree depth=3*. Model memiliki asumsi yang terlalu menyederhanakan masalah sehingga tidak sanggup mempelajari interaksi kompleks antara jenis layanan internet dengan tagihan bulanan.
2. **Gejala Overfitting (High Variance):**
   Terlihat sangat mencolok pada *Decision Tree Bebas tanpa batasan kedalaman*. Akurasi pada data latih mendekati sempurna (**99,80%**), namun saat diuji pada data validasi yang belum pernah dilihat, akurasinya anjlok ke **72,53%** (gap sebesar 27,27%). Pohon bebas ini menghafal setiap baris data latih sampai ke daun terkecil (*leaf sample = 1*).
3. **Kondisi Good Fit:**
   Dicapai oleh model linier (*Logistic Regression*) dengan akurasi latih 80,51% dan akurasi validasi 80,70% dengan F1-Score mencapai 0,6069. Ketiadaan gap antara train dan validasi membuktikan model memiliki kemampuan generalisasi yang baik.

---

## 6. Rekomendasi untuk Eksperimen Berikutnya (P03 s.d. P06)
1. **Wajib Preprocessing Aman (P03):** Fitur numerik (`tenure`, `MonthlyCharges`, `TotalCharges`) memiliki rentang nilai yang sangat timpang ($0$ s.d. $8.000$), sehingga perlu distandarisasi menggunakan `StandardScaler` di dalam pipeline.
2. **Regulasi Kedalaman Model Non-Parametrik (P06):** Untuk mencegah overfitting parah seperti pada Decision Tree Bebas, algoritma pohon wajib dibatasi kedalamannya menggunakan hyperparameter `max_depth = 4` atau `max_depth = 5` serta penyesuaian bobot kelas `class_weight='balanced'`.

---
**Pernyataan:** Berkas pendukung ini disusun secara cermat dan memuat bukti empiris yang bersesuaian 100% dengan hasil eksekusi notebook `241730056_Sayyid_Nur_Sabiq_Tugas_P02.ipynb`.
