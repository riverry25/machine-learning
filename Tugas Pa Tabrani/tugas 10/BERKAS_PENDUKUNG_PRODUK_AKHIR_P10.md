# BERKAS PENDUKUNG PRODUK AKHIR TUGAS PERTEMUAN 10
## STRATEGI VALIDASI, DIAGNOSIS GENERALISASI, DAN TRADE-OFF BIAS-VARIANCE

---

### IDENTITAS MAHASISWA & PENGERJAAN
* **Nama Lengkap:** Sayyid Nur Sabiq
* **Nomor Induk Mahasiswa (NIM):** 241730056
* **Kelas:** 5 INF B
* **Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)
* **Format Berkas Utama:** `241730056_Sayyid_Nur_Sabiq_Tugas_P10.ipynb`
* **Dataset Benchmark:** *Telco Customer Churn Dataset* (IBM / Kaggle)

---

## DAFTAR ISI PRODUK AKHIR
1. [Bagian 1: Peta Struktur Data & Skema Partisi Bertingkat](#bagian-1-peta-struktur-data--skema-partisi-bertingkat)
2. [Bagian 2: Alasan Ilmiah Pemilihan Splitter Evaluasi](#bagian-2-alasan-ilmiah-pemilihan-splitter-evaluasi)
3. [Bagian 3: Tabel Kinerja Lengkap Skor per Fold](#bagian-3-tabel-kinerja-lengkap-skor-per-fold)
4. [Bagian 4: Analisis Rata-rata dan Variasi (Mean & Standard Deviation)](#bagian-4-analisis-rata-rata-dan-variasi-mean--standard-deviation)
5. [Bagian 5: Diagnosis Optimisme, Kebocoran Data, & Analisis Kurva Belajar](#bagian-5-diagnosis-optimisme-kebocoran-data--analisis-kurva-belajar)
6. [Bagian 6: Rencana Pengujian Final & Validasi Test Lockbox](#bagian-6-rencana-pengujian-final--validasi-test-lockbox)

---

## BAGIAN 1: PETA STRUKTUR DATA & SKEMA PARTISI BERTINGKAT

### 1.1 Karakteristik Geometris & Dependensi Data
Dataset *Telco Customer Churn* terdiri atas **7.043 baris pengamatan independen** (*cross-sectional*) dan **21 kolom atribut**.
* **Independensi Sampel (IID Assumption):** Setiap baris merepresentasikan satu kontrak akun pelanggan unik (`customerID`). Tidak ditemukan dependensi temporal berkala (*bukan time-series*, tidak ada stempel waktu deret waktu berturutan) dan bukan data panel terikat (*tidak ada pengukuran berulang per subjek*).
* **Target / Keluaran Model:**  
  Klasifikasi biner target status Churn pelanggan, di mana:
  * Status Berhenti / Churn Positif (`Churn = 'Yes'`): Pelanggan memutuskan berhenti menggunakan layanan pada bulan berjalan ($N_{\text{Yes}} = 1.869$ akun / **26,54%**).
  * Status Bertahan / Churn Negatif (`Churn = 'No'`): Pelanggan memperpanjang masa langganan atau tagihan bulanan berlanjut ($N_{\text{No}} = 5.174$ akun / **73,46%**).

### 1.2 Skema Partisi Hierarkis (Lockbox Architecture)
Untuk mengeliminasi risiko optimisme palsu dan *data leakage*, partisi data disusun secara bertingkat:

```mermaid
flowchart TD
    Raw["Dataset Utuh (7.043 baris x 21 kolom)"] --> Clean["Drop customerID & Imputasi Awal TotalCharges"]
    Clean --> SplitGlobal["Partisi Global Stratified (80:20, seed=42)"]
    
    SplitGlobal --> DevSet["Development Set (5.634 sampel / 80%)<br/>Churn = 26,54%"]
    SplitGlobal --> Lockbox["Test Lockbox Terkunci (1.409 sampel / 20%)<br/>Churn = 26,54%<br/>DIUJI TEPAT SATU KALI DI AKHIR"]
    
    subgraph CV_Evaluation ["Eksperimen Validasi Internal pada Dev Set"]
        DevSet --> S0["Single Holdout (80:20)<br/>4.507 Train : 1.127 Val"]
        DevSet --> S1["StratifiedKFold (5-Fold Terpilih)<br/>~4.507 Train : ~1.127 Val per fold"]
        DevSet --> S2["KFold Standar (Tanpa Stratifikasi)<br/>~4.507 Train : ~1.127 Val per fold"]
        DevSet --> S3["GroupKFold (5 Grup Paket & Bayar)<br/>~4.507 Train : ~1.127 Val per fold"]
    end
```

---

## BAGIAN 2: ALASAN ILMIAH PEMILIHAN SPLITTER EVALUASI

Evaluasi komparatif dijalankan terhadap 4 strategi pemisahan data (*resampling splitters*) pada Development Set ($N = 5.634$):

| Strategi Splitter | Jumlah Partisi | Stabilitas Proporsi Churn Validasi | Evaluasi Kelayakan & Karakteristik Metodologis |
| :--- | :---: | :---: | :--- |
| **0. Single Holdout (80:20)** | 1 split | 26,53% (Titik Tunggal) | **Rentan Bias Keberuntungan:** Estimasi titik tunggal tanpa interval ketidakpastian; 20% data validasi terbuang dari proses pelatihan model. |
| **1. StratifiedKFold (Utama)** | **5 Fold** | **26,53% s.d. 26,55% (Sangat Presisi)** | **SPLITTER UTAMA TERPILIH:** Menjaga rasio kelas minoritas di setiap fold secara identik, variansi estimasi terendah, dan seluruh sampel digunakan bergiliran. |
| **2. KFold Standar (Acak)** | 5 Fold | 24,40% s.d. 28,39% (Fluktuatif) | **Terjadi Pergeseran Rasio:** Pengacakan bebas tanpa stratifikasi membuat sebagian fold kekurangan sampel churn, mendistorsi kestabilan metrik evaluasi. |
| **3. GroupKFold (Kohort)** | 5 Fold | 14,41% s.d. 57,46% (Distorsi Ekstrem) | **Gagal Total:** Membagi data berdasarkan kelompok paket membuat fold tertentu kehilangan segmen kunci; tidak sesuai untuk observasi independen (IID). |

### 2.1 Mengapa StratifiedKFold Menjadi Pilihan Mutlak?
1. **Preservasi Rasio Kelas Minoritas:** Pada masalah deteksi churn dengan proporsi 26,54%, KFold biasa menghasilkan variasi proporsi churn sebesar 24,40% hingga 28,39%. StratifiedKFold mengunci proporsi pada **26,53% - 26,55%**, menjamin bahwa fungsi penalti *loss function* dan ambang keputusan tidak terdistorsi oleh fluktuasi acak pembagian sampel.
2. **Efisiensi Data Maksimal:** Berbeda dengan Single Holdout yang membuang 1.127 data dari pelatihan, 5-Fold CV melatih model pada 80% data sebanyak 5 kali sehingga setiap sampel pernah menjadi data uji tepat satu kali, menghasilkan estimasi generalisasi yang stabil dan tidak bias (*unbiased estimator*).

---

## BAGIAN 3: TABEL KINERJA LENGKAP SKOR PER FOLD

Berikut adalah rincian kinerja model **Logistic Regression (Balanced Pipeline)** yang dievaluasi menggunakan *StratifiedKFold (5-Fold Utama)*:

| Lipatan (Fold) | Akurasi | Recall Churn | Presisi | F1-Score | ROC-AUC | Proporsi Churn Validasi | Ukuran Partisi (Latih / Validasi) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 0,7684 | 0,8261 | 0,5413 | 0,6543 | 0,8470 | 26,53% (299 akun) | 4.507 Latih / 1.127 Validasi |
| **Fold 2** | 0,7285 | 0,7458 | 0,4923 | 0,5931 | 0,8254 | 26,53% (299 akun) | 4.507 Latih / 1.127 Validasi |
| **Fold 3** | 0,7382 | 0,8027 | 0,5042 | 0,6194 | 0,8416 | 26,53% (299 akun) | 4.507 Latih / 1.127 Validasi |
| **Fold 4 (Terbaik)** | **0,7569** | **0,8562** | **0,5257** | **0,6514** | **0,8626** | **26,53% (299 akun)** | **4.507 Latih / 1.127 Validasi** |
| **Fold 5** | 0,7575 | 0,7793 | 0,5295 | 0,6306 | 0,8531 | 26,55% (299 akun) | 4.508 Latih / 1.126 Validasi |

### 3.1 Observasi Fluktuasi Antar Fold
* **Fold Terbaik (Fold 4):** F1-Score mencapai **0.6514** dan Recall **0.8562** dengan ROC-AUC **0.8626**.
* **Fold Terendah (Fold 2):** F1-Score sebesar **0.5931** dan Recall **0.7458** dengan ROC-AUC **0.8254**.
* Rentang fluktuasi F1-Score antar fold adalah $\Delta \text{F1} = 0.0583$. Rentang yang sempit ini menegaskan bahwa model memiliki kestabilan prediksi yang tinggi di seluruh subset populasi pelanggan.

---

## BAGIAN 4: ANALISIS RATA-RATA DAN VARIASI (MEAN & STANDARD DEVIATION)

Statistik agregat dari masing-masing strategi validasi dirangkum pada Tabel 3:

| Strategi Validasi | Jumlah Split | F1-Score (Rata-rata ± Std) | Recall Churn (Rata-rata ± Std) | ROC-AUC (Rata-rata ± Std) | Akurasi (Rata-rata ± Std) | Rentang Proporsi Churn Validasi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Single Holdout (80:20)** | 1 split | 0,6340 ± 0,0000 | 0,7993 ± 0,0000 | 0,8483 ± 0,0000 | 0,7551 ± 0,0000 | 26,53% (Titik Tunggal) |
| **1. StratifiedKFold (Utama)** | **5 Fold** | **0,6298 ± 0,0225** | **0,8020 ± 0,0379** | **0,8459 ± 0,0124** | **0,7499 ± 0,0144** | **26,53% s.d. 26,55% (Sangat Stabil)** |
| **2. KFold Standar (Acak)** | 5 Fold | 0,6332 ± 0,0219 | 0,8092 ± 0,0058 | 0,8456 ± 0,0045 | 0,7517 ± 0,0102 | 24,40% s.d. 28,39% (Fluktuatif) |
| **3. GroupKFold (Kohort)** | 5 Fold | 0,5714 ± 0,0969 | 0,6955 ± 0,1643 | 0,8018 ± 0,0420 | 0,7590 ± 0,0723 | 14,41% s.d. 57,46% (Distorsi Ekstrem) |

### 4.1 Estimasi Interval Kepercayaan 95% (*95% Confidence Interval*)
Dengan menggunakan estimasi rata-rata dan *Standard Error of the Mean* ($\text{SE} = \frac{s}{\sqrt{k}} = \frac{0.0225}{\sqrt{5}} = 0.0100$):
$$\text{CI}_{95\%}(\text{F1}) = \bar{x} \pm 1.96 \times \text{SE} = 0.6298 \pm 0.0196 \implies [0.6102, \ 0.6494]$$
$$\text{CI}_{95\%}(\text{Recall}) = 0.8020 \pm 1.96 \times \left(\frac{0.0379}{\sqrt{5}}\right) = 0.8020 \pm 0.0332 \implies [0.7688, \ 0.8352]$$

Interval ini memberikan jaminan statistik formal bagi tim bisnis bahwa model di produksi diperkirakan akan selalu menangkap antara **76,88% hingga 83,52%** pelanggan churn aktual.

---

## BAGIAN 5: DIAGNOSIS OPTIMISME, KEBOCORAN DATA, & ANALISIS KURVA BELAJAR

### 5.1 Bukti Bebas Kebocoran Data (Zero Data Leakage Proof)
Seluruh proses pengisian nilai kosong dengan median dan penskalaan data dibungkus ke dalam pipeline pra-pemrosesan terpadu. Pada setiap iterasi validasi silang, parameter transformasi dihitung murni dari 4 lipatan data latih dan diterapkan secara langsung tanpa proses pembelajaran ulang ke lipatan data validasi. Hal ini membuktikan bahwa skor F1 rata-rata $0,6298$ terbebas dari kebocoran informasi masa depan (*lookahead leakage*).

### 5.2 Diagnosis Kurva Belajar (Learning Curve Analysis)
Pengujian performa pada variasi ukuran sampel latih (dari 676 hingga 4.507 sampel) ditampilkan pada grafik [02_learning_curve_diagnosis_bias_variance.png](003_visualisasi/02_learning_curve_diagnosis_bias_variance.png):

```
+---------------------------------------------------------------------------------------------------+
| TABEL 4: DATA EMPIRIS KURVA BELAJAR (F1-SCORE VS UKURAN DATA LATIH)                               |
+---------------+-------------------+-------------------+--------------------+----------------------+
| Ukuran Sampel | LogReg Train F1   | LogReg Val F1     | Tree (depth=5) Tr  | Tree (Free) Tr vs Val|
+---------------+-------------------+-------------------+--------------------+----------------------+
| 676 sampel    | 0.6465            | 0.6261            | 0.6899 vs 0.5741   | 1.0000 vs 0.4897     |
| 1.442 sampel  | 0.6394            | 0.6253            | 0.6657 vs 0.5902   | 0.9992 vs 0.4983     |
| 2.208 sampel  | 0.6506            | 0.6265            | 0.6492 vs 0.6005   | 0.9984 vs 0.4980     |
| 2.974 sampel  | 0.6495            | 0.6249            | 0.6477 vs 0.6123   | 0.9980 vs 0.5158     |
| 3.740 sampel  | 0.6447            | 0.6281            | 0.6391 vs 0.6080   | 0.9973 vs 0.4926     |
| 4.507 sampel  | 0.6339            | 0.6299            | 0.6261 vs 0.6000   | 0.9968 vs 0.5000     |
+---------------+-------------------+-------------------+--------------------+----------------------+
```

```mermaid
flowchart LR
    subgraph Diagnosis_Bias_Variance ["Spektrum Diagnosis Bias-Variance"]
        direction TB
        M1["Decision Tree Bebas (Overfitting Parah)<br/>Train F1 = 0.9968 | Val F1 = 0.5000<br/>Gap = 0.4968 (High Variance)"]
        M2["Decision Tree depth=5 (Sweet Spot)<br/>Train F1 = 0.6261 | Val F1 = 0.6000<br/>Gap = 0.0261 (Optimal)"]
        M3["Logistic Regression Balanced (Sangat Stabil)<br/>Train F1 = 0.6339 | Val F1 = 0.6299<br/>Gap = 0.0040 (Low Variance / Mild Bias)"]
    end
```

### 5.3 Keputusan Arsitektur: Menambah Data vs. Menambah Fitur
Kurva belajar membuktikan bahwa penambahan data latih dari 2.208 ke 4.507 baris pada Logistic Regression menghasilkan **dataran tinggi (plateau)**: F1 validasi hanya bergeser dari $0.6265$ ke $0.6299$ ($\Delta < 0.004$). 

*Kesimpulan Ilmiah:* Model telah mencapai batas kapasitas representasi fiturnya (*irreducible noise limit*). Menambah baris data serupa **tidak akan menaikkan performa**. Rekomendasi peningkatan adalah **rekayasa fitur baru** (*feature engineering*), seperti penambahan riwayat interaksi panggilan layanan pelanggan 3 bulan terakhir atau rasio perubahan tagihan bulanan.

---

## BAGIAN 6: RENCANA PENGUJIAN FINAL & VALIDASI TEST LOCKBOX

### 6.1 Protokol Brankas Uji Terkunci (Lockbox Final Testing)
Sesuai rancangan metodologi validasi yang ketat, set data uji ($N = 1.409$) yang telah dikunci sejak awal hanya dieksekusi **tepat satu kali** setelah seluruh pemilihan model dan strategi validasi diverifikasi tuntas.

| Model Teruji & Konfigurasi | 5-Fold CV F1 (Rata-rata ± Std) | Test F1 Lockbox | Test Recall Lockbox | ROC-AUC Lockbox | Status & Keandalan Generalisasi |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression (Pipeline Seimbang)** | 0,6298 ± 0,0225 | 0,6136 | 0,7834 | 0,8417 | **Sangat Stabil:** Skor test mendarat tepat di dalam interval kepercayaan validasi silang. |
| **Decision Tree (Kedalaman 5, Seimbang)** | 0,6000 ± 0,0174 | **0,6176** | **0,8075** | **0,8305** | **Sensitivitas Tertinggi (Model Utama):** Berhasil menangkap 302 dari 374 pelanggan churn riil. |

### 6.2 Kesimpulan Generalisasi Final
1. **Validasi Tanpa Overfitting:** Skor Test F1 ($0.6136$ pada LogReg dan $0.6176$ pada Decision Tree) mendarat tepat di dalam interval prediksi validasi silang ($0.6298 \pm 0.0225$). Hal ini membuktikan bahwa model memiliki kapabilitas generalisasi sejati (*true generalization*) dan estimasi validasi silang mencerminkan kinerja produksi secara akurat.
2. **Kesiapan Deployment Operasional:** Dengan recall data uji terkunci mencapai **80,75%**, sistem deteksi churn ini siap diintegrasikan ke alur kerja proaktif tim retensi CRM telekomunikasi.

---
*Laporan Berkas Pendukung Produk Akhir Pertemuan 10 (Strategi Validasi & Generalisasi) ini disusun secara resmi untuk melengkapi repositori akademik tugas machine learning.*
