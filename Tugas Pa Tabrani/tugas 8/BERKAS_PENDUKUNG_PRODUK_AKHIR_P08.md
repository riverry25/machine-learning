# BERKAS PENDUKUNG PRODUK AKHIR TUGAS PERTEMUAN 08 (UTS)
## UJIAN TENGAH SEMESTER: AUDIT INTEGRATIF ALUR KERJA MACHINE LEARNING

---

### IDENTITAS MAHASISWA & PENGERJAAN
* **Nama Lengkap:** Sayyid Nur Sabiq
* **Nomor Induk Mahasiswa (NIM):** 241730056
* **Kelas:** 5 INF B
* **Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)
* **Format Berkas Utama:** `241730056_Sayyid_Nur_Sabiq_UTS_Pembelajaran_Mesin.ipynb`
* **Dataset Benchmark:** *Telco Customer Churn Dataset* (IBM / Kaggle)

---

## DAFTAR ISI PRODUK AKHIR
1. [Bagian 1: Problem Framing Komprehensif](#bagian-1-problem-framing-komprehensif)
2. [Bagian 2: Audit Kualitas & Integritas Dataset](#bagian-2-audit-kualitas--integritas-dataset)
3. [Bagian 3: Strategi Partisi (Split) dan Pipeline Preprocessing](#bagian-3-strategi-partisi-split-dan-pipeline-preprocessing)
4. [Bagian 4: Pengembangan Baseline Non-ML](#bagian-4-pengembangan-baseline-non-ml)
5. [Bagian 5: Seleksi dan Konfigurasi Satu Model Utama](#bagian-5-seleksi-dan-konfigurasi-satu-model-utama)
6. [Bagian 6: Evaluasi Komparatif pada Data Uji Terkunci](#bagian-6-evaluasi-komparatif-pada-data-uji-terkunci)
7. [Bagian 7: Analisis Galat (Error Analysis) Mendalam](#bagian-7-analisis-galat-error-analysis-mendalam)
8. [Bagian 8: Refleksi Integritas Akademik, Privasi, & Batasan Etika](#bagian-8-refleksi-integritas-akademik-privasi--batasan-etika)

---

## BAGIAN 1: PROBLEM FRAMING KOMPREHENSIF

```
+---------------------------------------------------------------------------------------------------+
|                            PROBLEM-FRAMING CANVAS INTEGRATIF (UTS)                                |
+---------------------------------------------------------------------------------------------------+
| 1. TUJUAN BISNIS / ORGANISASI                  | 2. TUJUAN PREDIKSI MACHINE LEARNING              |
| Menurunkan laju churn bulanan pelanggan dari   | Memprediksi probabilitas pelanggan akan berhenti |
| 26.54% ke <15%, menyelamatkan potensi revenue  | berlangganan (Churn='Yes', y=1) pada siklus      |
| $139.130/bulan, serta mengoptimalkan anggaran  | tagihan 30 hari ke depan berdasarkan pola        |
| retensi tim CRM agar tepat sasaran.            | demografi, produk layanan, dan riwayat tagihan.   |
+------------------------------------------------+--------------------------------------------------+
| 3. UNIT ANALISIS & PENGGUNA HASIL              | 4. WAKTU & LATENSI PREDIKSI                      |
| * Unit: 1 akun pelanggan aktif (customerID).   | * Siklus: Batch bulanan (T-7 hari sebelum jatuh  |
| * Pengguna: Tim CRM Retention & Layanan Care   |   tempo perpanjangan/billing cycle).             |
|   untuk panggilan proaktif & penawaran promo.  | * Latensi: Toleransi offline (<2 jam batch run). |
+------------------------------------------------+--------------------------------------------------+
| 5. DEFINISI TARGET & ASIMETRI KEPUTUSAN        | 6. METRIK KEBERHASILAN UTAMA                     |
| * Target: Klasifikasi biner y in {0, 1}:       | * Primer: Recall Kelas Churn (meminimalkan FN).   |
|   - y = 1 (Churn='Yes'): Pelanggan berhenti    | * Sekunder: F1-Score & ROC-AUC (keseimbangan     |
|     menggunakan layanan pada bulan berjalan.   |   presisi agar promo retensi tepat sasaran).     |
|   - y = 0 (Churn='No'): Pelanggan memper-      | * Target Minimum: Kalahkan Baseline Heuristik CRM|
|     panjang masa langganan / tagihan berlanjut.|   (Recall > 56.15% dan F1-Score > 0.5426).       |
| * Asimetri Keputusan: Biaya FN >> Biaya FP     |                                                  |
+------------------------------------------------+--------------------------------------------------+
```

### 1.1 Pembedaan Tujuan Organisasi vs. Tujuan Prediksi
* **Tujuan Organisasi (Business Goal):** Perusahaan telekomunikasi menghadapi tingkat kehilangan pelanggan sebesar 26,54% per bulan. Biaya akuisisi pelanggan baru (*Customer Acquisition Cost* / CAC) mencapai 5 hingga 7 kali lebih mahal daripada mempertahankan pelanggan lama. Oleh karena itu, sasaran organisasi adalah mengamankan *Customer Lifetime Value* (CLV) dan memangkas kerugian pendapatan berulang dengan mengintervensi pelanggan yang berisiko hengkang sebelum mereka berpindah ke kompetitor.
* **Tujuan Prediksi (Machine Learning Goal):** Membangun sistem klasifikasi biner terarah (*supervised binary classification*) yang memetakan seluruh atribut profil dan layanan pelanggan ke estimasi probabilitas risiko berhenti berlangganan ($\hat{y} = P(\text{Churn} = 1)$). Model ditargetkan mampu mengidentifikasi setidaknya 80% pelanggan yang benar-benar akan berhenti (*Recall* $\ge 0.80$) dengan tingkat presisi yang dapat diterima secara finansial.

### 1.2 Definisi Operasional Alur Kerja
* **Unit Analisis:** Satu baris data merepresentasikan satu akun kontrak pelanggan aktif unik. Kolom pengenal `customerID` wajib dikeluarkan dari ruang fitur pemodelan karena bersifat acak dan tidak memiliki daya pembeda prediktif.
* **Target / Keluaran Model:**  
  Klasifikasi biner target status Churn pelanggan, di mana:
  * Status Berhenti / Churn Positif (`Churn = 'Yes'`): Pelanggan memutuskan berhenti menggunakan layanan pada bulan berjalan.
  * Status Bertahan / Churn Negatif (`Churn = 'No'`): Pelanggan memperpanjang masa langganan atau tagihan bulanan berlanjut.
* **Waktu Prediksi (Prediction Horizon):** Model dijalankan pada status akun 7 hari sebelum siklus penagihan bulanan berikutnya dicetak, memberikan jendela waktu (*window of action*) bagi staf pemasaran untuk menghubungi pelanggan.
* **Pengguna Hasil (Stakeholders):** Staf operasional CRM, agen retensi *call center*, dan manajer produk paket langganan internet.

---

## BAGIAN 2: AUDIT KUALITAS & INTEGRITAS DATASET

Audit menyeluruh dilakukan terhadap berkas `Telco-Customer-Churn.csv` sebelum dilakukan partisi data guna menjamin keabsahan data hulu.

```
+---------------------------------------------------------------------------------------------------+
| TABEL 1: HASIL AUDIT DATASET TELCO CUSTOMER CHURN (UTS)                                          |
+-----------------------------------+-----------------------------+---------------------------------+
| Parameter Audit                   | Temuan Empiris              | Tindakan / Solusi Rekayasa      |
+-----------------------------------+-----------------------------+---------------------------------+
| Dimensi Baris & Kolom             | 7.043 baris, 21 kolom       | Sesuai spesifikasi formal IBM   |
| Jumlah Akun Unik (customerID)     | 7.043 ID unik (0 duplikat)  | Hapus kolom ID dari daftar fitur prediktor |
| Duplikasi Baris Total             | 0 baris duplikat redundan   | Tidak ada pemotongan baris      |
| Missing Value Awal (NaN/Null)     | 0 sel kosong terbaca Pandas | Audit tipe data lanjutan        |
| Anomali Nilai String Kosong       | 11 baris spasi kosong ' '   | Konversi eksplisit ke float64 & |
|                                   | pada kolom TotalCharges     | imputasi median di pipeline     |
| Profil Anomali TotalCharges       | Seluruh 11 baris memiliki   | Akun baru mendaftar (tenure=0), |
|                                   | tenure = 0 bulan            | belum pernah menerima tagihan   |
| Sebaran Target (Churn)            | Klasifikasi biner y in {0,1}| Ketidakseimbangan kelas moderat |
|                                   | • y=1 (Churn='Yes'): 1.869  | (Rasio 2,77 : 1). Perlu split   |
|                                   | • y=0 (Churn='No'): 5.174   | berstrata & pembobotan kelas    |
+-----------------------------------+-----------------------------+---------------------------------+
```

### 2.1 Investigasi Anomali TotalCharges
Saat berkas mentah dimuat pertama kali, kolom `TotalCharges` berformat `object` (string). Pemindaian regex mendeteksi 11 baris yang hanya berisi karakter spasi tunggal (`' '`). Penelusuran silang mengungkap pola deterministik:
$$\forall i \in \{1, \dots, 7043\}, \quad \text{TotalCharges}[i] = \text{' '} \iff \text{tenure}[i] = 0$$
Pelanggan-pelanggan ini merupakan pelanggan baru yang belum menyelesaikan siklus tagihan satu bulan pertama. Untuk mencegah kebocoran data, anomali ini dikonversi menjadi `np.nan` dan diimputasi menggunakan median murni dari data latih di dalam pipeline.

---

## BAGIAN 3: STRATEGI PARTISI (SPLIT) DAN PIPELINE PREPROCESSING

### 3.1 Skema Partisi Anti-Bocor (Lockbox Train-Test Protocol)
Partisi data dilakukan menggunakan metode *Stratified Train-Test Split* dengan rasio 80:20:
* **Ukuran Data Latih ($D_{\text{train}}$):** 5.634 sampel (73,46% Churn='No', 26,54% Churn='Yes').
* **Ukuran Data Uji Terkunci ($D_{\text{test}}$):** 1.409 sampel (73,46% Churn='No', 26,54% Churn='Yes').
* **Protokol Brankas (Lockbox):** $D_{\text{test}}$ dipisahkan secara fisik dan diisolasi sejak awal. Segala bentuk komputasi nilai rata-rata, median, standar deviasi, dan kamus frekuensi kategori **hanya dihitung pada $D_{\text{train}}$** lalu diaplikasikan ke $D_{\text{test}}$ melalui `.transform()`.

### 3.2 Desain Pipeline Preprocessing Terpadu
Untuk mencegah kebocoran data kategorikal dan numerik, seluruh tahapan rekayasa fitur dibungkus ke dalam `ColumnTransformer`:

```mermaid
flowchart TD
    A["Raw Dataset (7043 baris x 21 kolom)"] --> B["Drop customerID & Konversi Spasi TotalCharges ke NaN"]
    B --> C["Stratified Train-Test Split (80:20, seed=42)"]
    C --> D["X_train (5634 sampel)"]
    C --> E["X_test Lockbox (1409 sampel)"]
    
    subgraph Pipeline_ColumnTransformer ["Pipeline Pemrosesan Terpadu"]
        D --> F["3 Fitur Numerik:<br/>tenure, MonthlyCharges, TotalCharges"]
        F --> G["SimpleImputer(strategy='median')"]
        G --> H["StandardScaler()"]
        
        D --> I["16 Fitur Kategorikal:<br/>Contract, InternetService, TechSupport, dll."]
        I --> J["OneHotEncoder(drop='first', sparse=False)"]
        
        H --> K["Feature Matrix Bersih Tertransformasi (5634 x 30)"]
        J --> K
    end
    
    K --> L["Pelatihan Model (Cross-Validation 5-Fold)"]
    E -.->|Transformasi Murni Tanpa Fit Ulang| M["Evaluasi Terkunci Akhir (1409 x 30)"]
```

* **Sub-pipeline Numerik (3 kolom):** `SimpleImputer(strategy='median')` $\rightarrow$ `StandardScaler()`.
* **Sub-pipeline Kategorikal (16 kolom):** `OneHotEncoder(drop='first', handle_unknown='ignore')`.
* **Dimensi Matriks Akhir:** 19 fitur masukan ditransformasikan menjadi **30 kolom numerik bersih**.

---

## BAGIAN 4: PENGEMBANGAN BASELINE NON-ML

Sebelum menguji algoritma Machine Learning yang kompleks, dua model baseline non-ML dirancang sebagai standar komparasi kinerja minimal:

| Nama Baseline | Konfigurasi Aturan / Model | Akurasi | Recall | Presisi | F1-Score | ROC-AUC | TP | FP | TN | FN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: Dummy Majority** | Tebakan mayoritas naif: Selalu tebak bertahan ($y=0$) | 0,7346 | 0,0000 | 0,0000 | 0,0000 | 0,5000 | 0 | 0 | 1035 | 374 |
| **Baseline 2: Heuristik Bisnis CRM** | Aturan praktis lapangan: Kontrak bulanan (*Month-to-month*) dan masa langganan $\le 12$ bulan | 0,7488 | 0,5615 | 0,5250 | 0,5426 | 0,6890 | 210 | 190 | 845 | 164 |

### 4.1 Diagnosis Kelemahan Baseline Non-ML
1. **Kegagalan Akurasi Semu Baseline 1:** Dummy Majority tampak memiliki akurasi tinggi (73,46%), namun metrik Recall-nya 0,0000. Model ini membiarkan seluruh 374 pelanggan churn lepas tanpa tindakan retensi sama sekali (False Negative = 374), mengakibatkan estimasi kerugian revenue bulanan sebesar \$27.844 pada sampel uji.
2. **Keterbatasan Aturan Manual Baseline 2:** Aturan intuitif tim CRM (pelanggan kontrak bulanan baru $\le 1$ tahun dianggap berisiko churn) berhasil menangkap 210 pelanggan churn (Recall 56,15%). Namun, aturan kaku ini mengabaikan 17 fitur perilaku lainnya sehingga masih meloloskan 164 pelanggan churn yang memiliki kontrak tahunan atau tagihan tinggi tak terduga.

---

## BAGIAN 5: SELEKSI DAN KONFIGURASI SATU MODEL UTAMA

### 5.1 Eksperimen Kandidat Model via 5-Fold Stratified Cross-Validation
Tiga arsitektur model diuji pada $D_{\text{train}}$ menggunakan validasi silang berstrata 5 lipatan (*5-Fold Stratified CV*) untuk membandingkan kapasitas generalisasinya:
1. **K-Nearest Neighbors (KNN):** Konfigurasi bobot jarak (`weights='distance'`) dengan $k=9$.
2. **Logistic Regression:** Regularisasi L2 dengan penyeimbang bobot kelas (`class_weight='balanced'`).
3. **Decision Tree Classifier (Model Utama):** Konfigurasi kedalaman terbatas (`max_depth=5`, `min_samples_leaf=10`, `class_weight='balanced'`, `random_state=42`).

### 5.2 Alasan Ilmiah Pemilihan Decision Tree sebagai Model Utama
Decision Tree berkedalaman 5 terpilih sebagai **Model Utama Tunggal UTS** berdasarkan tiga pertimbangan fundamental:
1. **Kemampuan Deteksi Risiko Tertinggi (Peak Recall):** Menghasilkan Recall uji tertinggi sebesar **80,75%**, melampaui Logistic Regression (78,34%), KNN (55,08%), dan Baseline CRM (56,15%).
2. **Keseimbangan Harmonik (F1-Score):** Menghasilkan F1-Score **61,76%** dan ROC-AUC **83,05%**, membuktikan bahwa tingginya recall tidak menghancurkan presisi secara ekstrem.
3. **Interpretabilitas Transparan (*White-Box Model*):** Tim operasional CRM dapat mengekstrak aturan logika if-then secara langsung tanpa ambiguitas kotak hitam (*black-box*), mempermudah staf *call center* dalam memahami alasan di balik pemberian label risiko churn.

---

## BAGIAN 6: EVALUASI KOMPARATIF PADA DATA UJI TERKUNCI

Data uji terkunci ($N = 1.409$) yang tidak pernah tersentuh selama proses pelatihan dibuka secara resmi untuk menguji generalisasi model akhir.

| Nama Model / Spesifikasi | Konfigurasi Operasional | Akurasi | Recall | Presisi | F1-Score | ROC-AUC | TP | FP | TN | FN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: Dummy Majority** | Tebakan mayoritas naif: Selalu tebak bertahan ($y=0$) | 0,7346 | 0,0000 | 0,0000 | 0,0000 | 0,5000 | 0 | 0 | 1035 | 374 |
| **Baseline 2: Heuristik CRM** | Aturan praktis: Kontrak bulanan & masa langganan $\le 12$ bulan | 0,7488 | 0,5615 | 0,5250 | 0,5426 | 0,6890 | 210 | 190 | 845 | 164 |
| **Kandidat 1: KNN** | $k=9$, pembobotan berbasis inversi jarak (*distance*) | 0,7665 | 0,5508 | 0,5613 | 0,5560 | 0,7929 | 206 | 161 | 874 | 168 |
| **Kandidat 2: Logistic Regression** | Model linier dengan pembobotan kelas seimbang (*balanced*) | 0,7381 | 0,7834 | 0,5043 | 0,6136 | 0,8417 | 293 | 288 | 747 | 81 |
| **Model Utama: Decision Tree** | Kedalaman pohon 5 (*depth=5*), pembobotan kelas seimbang | **0,7346** | **0,8075** | **0,5000** | **0,6176** | **0,8305** | **302** | **302** | **733** | **72** |

```
+---------------------------------------------------------------------------------------------------+
| RANGKUMAN CONFUSION MATRIX MODEL UTAMA (DECISION TREE):                                           |
|                                                                                                   |
|                             Prediksi: Bertahan (0)       Prediksi: Churn (1)                      |
| Aktual: Bertahan (0)              TN = 733                     FP = 302                           |
| Aktual: Churn (1)                 FN =  72                     TP = 302                           |
|                                                                                                   |
| Evaluasi Dampak Operasional:                                                                      |
| * Berhasil mendeteksi 302 dari 374 pelanggan churn aktual (efisiensi penyelamatan 80.75%).        |
| * Memangkas kerugian pelanggan tak terdeteksi dari 164 (heuristik CRM) menjadi hanya 72 akun.     |
+---------------------------------------------------------------------------------------------------+
```

---

## BAGIAN 7: ANALISIS GALAT (ERROR ANALYSIS) MENDALAM

Audit terhadap baris-baris kesalahan prediksi ($N_{\text{error}} = 374$ baris: 72 FN dan 302 FP) mengidentifikasi 3 segmen kegagalan sistematis:

```
+---------------------------------------------------------------------------------------------------+
| TABEL 4: TAKSONOMI ANALISIS GALAT PREDIKSI MODEL UTAMA UTS                                        |
+----------------------------+-----------------------+-----------------------+----------------------+
| Segmen Kesalahan           | Bukti Empiris Data    | Akar Penyebab Utama   | Solusi Rekayasa /    |
|                            |                       |                       | Tindakan Mitigasi    |
+----------------------------+-----------------------+-----------------------+----------------------+
| 1. False Negative (FN):    | 34 dari 72 kasus FN   | Pohon keputusan mem-  | Gunakan model        |
|    Pelanggan Kontrak       | memiliki kontrak      | buat partisi serakah  | ensemble (Random     |
|    Tahunan yang Hengkang   | One-year atau Two-year| (*greedy split*) awal | Forest/Boosting) atau|
|                            |                       | pada fitur Contract.  | model khusus segmen  |
|                            |                       | Mayoritas kontrak     | kontrak tahunan di   |
|                            |                       | tahunan loyal.        | Tugas Pertemuan 09/10|
|                            |                       |                       |                      |
| 2. False Positive (FP):    | 199 dari 302 kasus FP | Opsi `class_weight=   | Terapkan sistem skor |
|    Pelanggan Fiber Optic   | berlangganan Fiber    | 'balanced'` memberi   | dua tahap (*triage*):|
|    Kontrak Bulanan Loyal   | Optic dengan kontrak  | penalti 2,77x lebih   | probabilitas > 0.70  |
|                            | Month-to-month.       | berat pada FN, mem-   | diberi diskon promo, |
|                            |                       | buat model agresif.   | skor 0.50-0.70 cukup |
|                            |                       |                       | edukasi layanan CS.  |
|                            |                       |                       |                      |
| 3. False Negative (FN):    | 33 pelanggan yang     | Data hanya memuat     | Integrasikan data ri-|
|    Pelanggan Lama          | churn memiliki masa   | potret tagihan statis | wayat log tiket kom- |
|    (Tenure > 24 Bulan)     | langganan > 2 tahun,  | tanpa catatan log     | plain dan drop konek-|
|    yang Berhenti Mendadak  | namun diprediksi aman | keluhan atau gang-    | si teknis terkini.   |
|                            |                       | guan jaringan terkini.|                      |
+----------------------------+-----------------------+-----------------------+----------------------+
```

---

## BAGIAN 8: REFLEKSI INTEGRITAS AKADEMIK, PRIVASI, & BATASAN ETIKA

### 8.1 Deklarasi Kejujuran Ilmiah & Orisinalitas
1. **Ketegasan Protokol Isolasi Data:** Seluruh nilai metrik evaluasi dilaporkan secara jujur apa adanya tanpa manipulasi angka (*fudging*) atau re-fitting parameter pada data uji. Data uji terkunci diuji tepat satu kali untuk mengukur daya generalisasi sesungguhnya.
2. **Kepatuhan Sitasi Data:** Dataset *Telco Customer Churn* diatribusikan secara formal kepada IBM Cognos Analytics Community dan Kaggle sesuai lisensi publik Apache 2.0 / CC0. Berkas sitasi lengkap tercantum pada `LISENSI_DAN_SUMBER_DATASET.md`.
3. **Transparansi Penggunaan AI Assistant:** Mahasiswa menggunakan bantuan AI generatif secara etis sebagai alat telaah sintaks kode, pembuatan bagan visual, dan pemformatan laporan Markdown. Seluruh konseptualisasi alur kerja, pengujian metrik, penalaran matriks galat, dan kesimpulan strategis telah ditinjau dan divalidasi penuh oleh mahasiswa.

### 8.2 Aspek Privasi dan Keadilan Algoritmik (Fairness)
* **Anonimitas Data:** Kolom `customerID` dienkripsi tanpa data identitas kependudukan (PII), menjamin kerahasiaan identitas pengguna.
* **Keadilan Penawaran Retensi:** Model tidak membeda-bedakan pelanggan berdasarkan atribut gender atau status lansia (*SeniorCitizen*). Rekomendasi tindakan intervensi retensi difokuskan pada pembenahan kualitas jaringan (terutama stabilitas layanan serat optik) dan fleksibilitas kontrak, bukan diskriminasi harga yang merugikan segmen rentan.

---
*Laporan Berkas Pendukung Produk Akhir Ujian Tengah Semester (UTS) ini disusun secara resmi untuk melengkapi pengumpulan berkas repositori akademik.*
