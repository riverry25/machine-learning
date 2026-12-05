# BERKAS PENDUKUNG PRODUK AKHIR TUGAS PERTEMUAN 09
## REDUKSI DIMENSI MENGGUNAKAN PRINCIPAL COMPONENT ANALYSIS (PCA)

---

### IDENTITAS MAHASISWA & PENGERJAAN
* **Nama Lengkap:** Sayyid Nur Sabiq
* **Nomor Induk Mahasiswa (NIM):** 241730056
* **Kelas:** 5 INF B
* **Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)
* **Format Berkas Utama:** `241730056_Sayyid_Nur_Sabiq_Tugas_P09.ipynb`
* **Dataset:** *Telco Customer Churn Dataset* (IBM / Kaggle)

---

## DAFTAR ISI PRODUK AKHIR
1. [Bagian 1: Landasan Matematika & Alasan Krusial Scaling Sebelum PCA](#bagian-1-landasan-matematika--alasan-krusial-scaling-sebelum-pca)
2. [Bagian 2: Analisis Scree Plot dan Variansi Terjelaskan](#bagian-2-analisis-scree-plot-dan-variansi-terjelaskan)
3. [Bagian 3: Penentuan Jumlah Komponen Utama Optimal ($k$)](#bagian-3-penentuan-jumlah-komponen-utama-optimal-k)
4. [Bagian 4: Interpretasi Matriks Loading Komponen Utama](#bagian-4-interpretasi-matriks-loading-komponen-utama)
5. [Bagian 5: Perbandingan Kinerja Model (Dengan vs. Tanpa PCA)](#bagian-5-perbandingan-kinerja-model-dengan-vs-tanpa-pca)
6. [Bagian 6: Analisis Trade-off Kompresi vs. Interpretabilitas](#bagian-6-analisis-trade-off-kompresi-vs-interpretabilitas)

---

## BAGIAN 1: LANDASAN MATEMATIKA & ALASAN KRUSIAL SCALING SEBELUM PCA

### 1.1 Formulasi Matematis PCA
*Principal Component Analysis* (PCA) merupakan teknik reduksi dimensi linier tanpa supervisi (*unsupervised linear dimensionality reduction*) yang memproyeksikan matriks data fitur masukan berdimensi n baris dan d kolom ke subruang ortogonal baru berdimensi $k$ ($k \le d$) sedemikian rupa sehingga variansi data yang dipertahankan bernilai maksimal.

Secara formal, vektor bobot transformasi komponen utama pertama $w_1$ diperoleh melalui optimasi kuadratik terikat:
$$\max_{w_1} \frac{1}{n} w_1^T X^T X w_1 \quad \text{dengan kendala} \quad \|w_1\|_2 = w_1^T w_1 = 1$$

Solusi persamaan di atas setara dengan mencari vektor eigen (*eigenvector*) $v_j$ dan nilai eigen (*eigenvalue*) $\lambda_j$ dari matriks kovarians sampel $\Sigma$:
$$\Sigma = \frac{1}{n-1} X^T X, \quad \Sigma v_j = \lambda_j v_j$$

### 1.2 Definisi Target Klasifikasi Evaluasi
Meskipun transformasi reduksi dimensi PCA dijalankan murni secara tanpa arahan (*unsupervised*), efektivitas komponen terkompresi diuji pada performa model prediksi retensi:
* **Target / Keluaran Model:**  
  Klasifikasi biner target status Churn pelanggan, di mana:
  * Status Berhenti / Churn Positif (`Churn = 'Yes'`): Pelanggan memutuskan berhenti menggunakan layanan pada bulan berjalan.
  * Status Bertahan / Churn Negatif (`Churn = 'No'`): Pelanggan memperpanjang masa langganan atau tagihan bulanan berlanjut.

### 1.3 Mengapa Standarisasi (Scaling) Bersifat Wajib (*Mandatory*)?
PCA sangat sensitif terhadap skala absolut pengukuran fitur karena matriks kovarians $\Sigma$ menghitung dispersi kuadratik $(x_{ij} - \bar{x}_j)^2$.

```
+---------------------------------------------------------------------------------------------------+
| SIMULASI DAMPAK TANPA STANDARISASI VS DENGAN STANDARISASI                                         |
+----------------------+--------------------+--------------------+----------------------------------+
| Fitur                | Skala Asli         | Variansi Asli      | Perilaku PCA Tanpa Scaling       |
+----------------------+--------------------+--------------------+----------------------------------+
| TotalCharges         | $18.80 - $8684.80  | ~ 5.140.000        | Mendominasi >99% PC1 sendirian   |
| MonthlyCharges       | $18.25 - $118.75   | ~ 905              | Diabaikan (< 1% variansi PC)     |
| tenure               | 0 - 72 bulan       | ~ 600              | Diabaikan (< 1% variansi PC)     |
| Fitur Dummy Biner    | 0 atau 1           | ~ 0.10 - 0.25      | Lumpuh total (bobot ~ 0.0000)    |
| (misal: SeniorCitizen|                    |                    |                                  |
+----------------------+--------------------+--------------------+----------------------------------+
```

1. **Bias Skala Dominan (Scale Dominance Bias):** Jika data mentah dimasukkan tanpa transformasi, variabel `TotalCharges` yang memiliki variansi kuadratik sebesar jutaan satuan dolar akan membajak seluruh komponen utama pertama (PC1), menenggelamkan variabel kategorikal biner (seperti `Contract_Two year` atau `OnlineSecurity`) yang sebenarnya memuat sinyal pembeda churn paling kuat.
2. **Transformasi Kovarians ke Korelasi:** Penerapan `StandardScaler()`:
   $$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$
   menyelaraskan rata-rata seluruh fitur ke $\mu = 0$ dan variansinya ke $\sigma^2 = 1$. Dengan demikian, dekomposisi nilai eigen dilakukan pada **matriks korelasi** Pearson, memberikan bobot geometris awal yang seimbang dan adil bagi seluruh 30 dimensi masukan.

---

## BAGIAN 2: ANALISIS SCREE PLOT DAN VARIANSI TERJELASKAN

Dekomposisi nilai eigen (*Eigen Decomposition*) terhadap matriks data latih yang telah distandarisasi ($5.634 \times 30$) menghasilkan spektrum variansi sebagai berikut:

```
+---------------------------------------------------------------------------------------------------+
| TABEL 1: PROFIL VARIANSI TERJELASKAN KOMPONEN UTAMA (PCA SPECTRUM)                                |
+-----------+--------------------+------------------------------+-----------------------------------+
| Komponen  | Eigenvalue         | Explained Variance Ratio (%) | Rasio Variansi Kumulatif (%)      |
+-----------+--------------------+------------------------------+-----------------------------------+
| PC1       | 9.9756             | 33.25%                       | 33.25%                            |
| PC2       | 3.5947             | 11.98%                       | 45.23%                            |
| PC3       | 2.7112             |  9.04%                       | 54.26% (Visual Ruang 3D)          |
| PC4       | 1.4261             |  4.75%                       | 59.01%                            |
| PC5       | 1.2546             |  4.18%                       | 63.20%                            |
| PC6       | 1.2299             |  4.10%                       | 67.30%                            |
| PC7       | 1.1456             |  3.82%                       | 71.11%                            |
| PC8       | 1.0039             |  3.35%                       | 74.46% (Batas Kriteria Kaiser)    |
| PC9       | 0.9382             |  3.13%                       | 77.59%                            |
| PC10      | 0.8798             |  2.93%                       | 80.52% (Ambang Batas 80%)         |
| PC11      | 0.7938             |  2.65%                       | 83.16%                            |
| PC12      | 0.7145             |  2.38%                       | 85.54%                            |
| PC13      | 0.6675             |  2.22%                       | 87.77%                            |
| PC14      | 0.6141             |  2.05%                       | 89.82%                            |
| PC15      | 0.6010             |  2.00%                       | 91.82% (Kandidat Kompresi Optimal)|
| PC16      | 0.5220             |  1.74%                       | 93.56%                            |
| PC17      | 0.4685             |  1.56%                       | 95.12% (Ambang Batas 95%)         |
| PC18-21   | 0.4557 - 0.2351    |  1.52% - 0.78%               | 96.64% - 99.81%                   |
| PC22      | 0.0574             |  0.19%                       | 100.00% (Variansi Penuh Bersih)   |
| PC23-30   | 0.0000             |  0.00%                       | 100.00% (Kolinearitas Sempurna)   |
+-----------+--------------------+------------------------------+-----------------------------------+
```

```mermaid
flowchart LR
    subgraph Scree_Plot_Analysis ["Karakteristik Spektrum Scree Plot"]
        direction TB
        P1["PC1 (33.25%)"] --> P2["PC2 (11.98%)"]
        P2 --> P3["PC3 (9.04%)"]
        P3 -.->|Titik Siku / Elbow Point| P4["PC4 (4.75%)"]
        P4 --> P8["PC8 (Eigenvalue = 1.0039)"]
        P8 -.->|Ambang Kaiser| P15["PC15 (91.82% Kumulatif)"]
        P15 -.->|Kompresi 50% Dimensi| P22["PC22 (100.00%)"]
        P22 -.->|8 Dimensi Redundan Nol| P30["PC23 - PC30 (0.00%)"]
    end
```

### 2.2 Penjelasan Grafik Scree Plot & Titik Siku (*Elbow Point*)
1. **Analisis Kurva Penurunan:** Pada visualisasi [01_scree_plot_dan_variansi_kumulatif_pca.png](003_visualisasi/01_scree_plot_dan_variansi_kumulatif_pca.png), kurva nilai eigen turun secara curam dari PC1 ($\lambda_1 = 9.9756$) ke PC2 ($\lambda_2 = 3.5947$) dan PC3 ($\lambda_3 = 2.7112$). Titik infleksi kelandaian (*elbow point*) terjadi tepat pada komponen ke-4 ($k=4$), di mana kontribusi penurunan variansi per komponen melambat drastis di bawah 5%.
2. **Kriteria Kaiser-Guttman:** Menurut aturan Kaiser, komponen yang layak dipertahankan secara teoretis adalah komponen dengan $\lambda_j \ge 1.0$. Pada dataset ini, tepat terdapat **8 komponen utama pertama** (PC1 s.d. PC8) yang memenuhi kriteria Kaiser dengan menyerap **74,46%** dari total variabilitas data.

---

## BAGIAN 3: PENENTUAN JUMLAH KOMPONEN UTAMA OPTIMAL ($k$)

Berdasarkan telaah empiris, penentuan jumlah komponen dibagi ke dalam 4 peruntukan objektif:

```
+---------------------------------------------------------------------------------------------------+
| TABEL 2: PERTIMBANGAN PENETAPAN JUMLAH KOMPONEN ($k$)                                            |
+--------------+-----------+------------+-----------------------------------------------------------+
| Skenario $k$ | Variansi  | Kompresi   | Justifikasi Penggunaan & Karakteristik                    |
+--------------+-----------+------------+-----------------------------------------------------------+
| $k = 2$      | 45.23%    | 93.3%      | Proyeksi bidang 2D untuk visualisasi sebaran dan densitas |
|              |           |            | pelanggan churn vs loyal.                                 |
| $k = 3$      | 54.26%    | 90.0%      | Visualisasi ruang interaktif 3D; retensi >50% informasi.   |
| $k = 8$      | 74.46%    | 73.3%      | Ambang batas alami kriteria Kaiser ($\text{Eigenvalue} > 1$).|
| $k = 15$     | 91.82%    | 50.0%      | **REKOMENDASI MODEL OPTIMAL:** Mengamankan >90% variansi  |
| (Terpilih)   |           |            | dengan memangkas separuh ruang fitur asli (30 -> 15).     |
| $k = 22$     | 100.00%   | 26.7%      | Batas maksimum informasi absolut; bebas multikolinearitas.|
+--------------+-----------+------------+-----------------------------------------------------------+
```

### 3.1 Penemuan Penting: 8 Komponen Nir-Variansi (PC23 s.d. PC30)
Nilai eigen dari PC23 hingga PC30 bernilai tepat $0,0000$ dengan kontribusi variansi $0,00\%$. Hal ini membuktikan keberadaan **multikolinearitas sempurna (rank deficiency)** dalam matriks masukan terenkode. 

Penyebab utamanya adalah kategori redundan `'No internet service'` yang muncul serentak di 6 kolom *add-on* internet (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`), serta kategori `'No phone service'` pada `MultipleLines`. PCA secara matematis berhasil mendeteksi dan mengeliminasi 8 dimensi redundan ini tanpa menghilangkan informasi sedikit pun.

---

## BAGIAN 4: INTERPRETASI MATRIKS LOADING KOMPONEN UTAMA

Matriks loading ($L = V \sqrt{\Lambda}$) menggambarkan korelasi antara masing-masing fitur asli dengan komponen utama. Berikut adalah koefisien loading fitur dominan pada 3 sumbu utama:

```
+---------------------------------------------------------------------------------------------------+
| TABEL 3: KOEFISIEN LOADING FITUR TERPILIH PADA PC1, PC2, DAN PC3                                  |
+---------------------------------------+---------------+---------------+---------------------------+
| Nama Fitur / Kolom Transformasi       | Loading PC1   | Loading PC2   | Loading PC3               |
+---------------------------------------+---------------+---------------+---------------------------+
| InternetService_No                    | +0.3018       | +0.1191       | +0.0647                   |
| OnlineSecurity_No internet service    | +0.3018       | +0.1191       | +0.0647                   |
| TechSupport_No internet service       | +0.3018       | +0.1191       | +0.0647                   |
| MonthlyCharges                        | -0.2819       | +0.0860       | +0.2224                   |
| TotalCharges                          | -0.1857       | +0.3760       | +0.0440                   |
| InternetService_Fiber optic           | -0.1791       | -0.0349       | +0.3553                   |
| StreamingMovies_Yes                   | -0.1805       | +0.1442       | +0.0350                   |
| tenure (Masa Langganan)               | -0.0751       | +0.4354       | -0.0644                   |
| Contract_Two year                     | +0.0363       | +0.3513       | -0.1182                   |
| Partner_Yes                           | -0.0254       | +0.2605       | -0.0413                   |
| PaymentMethod_Electronic check        | -0.0945       | -0.2162       | +0.1823                   |
| PhoneService_Yes                      | +0.0308       | +0.1191       | +0.5112                   |
| MultipleLines_No phone service        | -0.0308       | -0.1191       | -0.5112                   |
| OnlineSecurity_Yes                    | -0.1211       | +0.1694       | -0.1921                   |
| TechSupport_Yes                       | -0.1298       | +0.1912       | -0.1862                   |
+---------------------------------------+---------------+---------------+---------------------------+
```

### 4.1 Makna Semantik Sumbu Komponen Utama
1. **PC1 (33,25% Variansi) — "Sumbu Intensitas Layanan Internet & Beban Tagihan":**
   * *Arah Positif (+):* Pelanggan dasar telepon hemat yang tidak berlangganan internet (`InternetService_No` = +0.3018).
   * *Arah Negatif (-):* Pelanggan internet intensif serat optik dengan tagihan bulanan tinggi (`MonthlyCharges` = -0.2819, `TotalCharges` = -0.1857, `StreamingMovies` = -0.1805).
   * *Kesimpulan Bisnis:* PC1 memisahkan profil pelanggan berbiaya murah vs pelanggan layanan digital bernilai finansial besar.
2. **PC2 (11,98% Variansi) — "Sumbu Senioritas Tenurial & Komitmen Kontrak":**
   * *Arah Positif (+):* Pelanggan setia lama dengan durasi hubungan panjang (`tenure` = +0.4354), total akumulasi pembayaran besar (`TotalCharges` = +0.3760), kontrak 2 tahun (+0.3513), dan berkeluarga (`Partner_Yes` = +0.2605).
   * *Arah Negatif (-):* Pelanggan baru tanpa komitmen jangka panjang yang menggunakan pembayaran bulanan `Electronic check` (-0.2162).
   * *Kesimpulan Bisnis:* PC2 merefleksikan kontinum loyalitas pelanggan dari yang sangat rentan (kiri) hingga sangat stabil (kanan).
3. **PC3 (9,04% Variansi) — "Sumbu Ketergantungan Jalur Telepon":**
   * Didominasi sangat kuat oleh layanan telepon konvensional (`PhoneService_Yes` = +0.5112, `MultipleLines` = +0.2626) berkebalikan dengan pelanggan yang hanya memanfaatkan fitur keamanan data internet tanpa sambungan telepon utama.

---

## BAGIAN 5: PERBANDINGAN KINERJA MODEL (DENGAN VS. TANPA PCA)

Pengujian komparatif dilakukan secara sistematis pada set data uji terkunci ($N = 1.409$) menggunakan dua keluarga algoritma: **Logistic Regression (Linear)** dan **K-Nearest Neighbors (Geometric/Distance-based)**.

| Keluarga Model & Konfigurasi Dimensi | Jumlah Komponen (Variansi) | Akurasi | Recall | Presisi | F1-Score | ROC-AUC | Waktu Inferensi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LOGISTIC REGRESSION (BOBOT SEIMBANG):** | | | | | | | |
| • Tanpa PCA (Fitur Asli Penuh) | 30 Fitur (100,0% Variansi) | 0,7388 | 0,7807 | 0,5052 | 0,6134 | 0,8412 | 18,3 ms |
| • Proyeksi Visual Bidang 2D ($k = 2$) | 2 Komponen (45,2% Variansi) | 0,6913 | 0,7968 | 0,4536 | 0,5781 | 0,7996 | 23,2 ms |
| • Proyeksi Visual Ruang 3D ($k = 3$) | 3 Komponen (54,3% Variansi) | 0,7239 | 0,7861 | 0,4878 | 0,6018 | 0,8180 | 20,7 ms |
| • Ambang Batas 80% Variansi ($k = 10$) | 10 Komponen (80,5% Variansi) | 0,7310 | 0,7701 | 0,4957 | 0,6031 | 0,8278 | 25,0 ms |
| • **Kompresi Optimal 50% ($k = 15$)** | **15 Komponen (91,8% Variansi)** | **0,7331** | **0,7754** | **0,4983** | **0,6067** | **0,8301** | **25,7 ms** |
| • Variansi Penuh Tanpa Kolinearitas ($k = 22$) | 22 Komponen (100,0% Variansi) | 0,7374 | 0,7888 | 0,5034 | 0,6146 | 0,8417 | 20,7 ms |
| | | | | | | | |
| **K-NEAREST NEIGHBORS (k=9, INVERSI JARAK):** | | | | | | | |
| • Tanpa PCA (Fitur Asli Penuh) | 30 Fitur (100,0% Variansi) | 0,7608 | 0,5107 | 0,5536 | 0,5313 | 0,7794 | 50,4 ms |
| • Proyeksi Visual Bidang 2D ($k = 2$) | 2 Komponen (45,2% Variansi) | 0,7594 | 0,4572 | 0,5570 | 0,5022 | 0,7584 | 32,6 ms |
| • **Akselerasi Latensi Maksimal ($k = 3$)** | **3 Komponen (54,3% Variansi)** | **0,7665** | **0,4973** | **0,5688** | **0,5307** | **0,7788** | **27,9 ms (-44,6%)** |
| • Ambang Batas 80% Variansi ($k = 10$) | 10 Komponen (80,5% Variansi) | 0,7651 | 0,4679 | 0,5700 | 0,5140 | 0,7874 | 95,6 ms |
| • Kompresi 50% Fitur ($k = 15$) | 15 Komponen (91,8% Variansi) | 0,7551 | 0,4786 | 0,5441 | 0,5092 | 0,7680 | 158,4 ms |
| • Variansi Penuh Bebas Kolinearitas ($k = 22$) | 22 Komponen (100,0% Variansi) | 0,7622 | 0,5107 | 0,5569 | 0,5328 | 0,7804 | 45,1 ms |

### 5.1 Temuan Utama Hasil Komparasi
1. **Ketahanan Linearitas Logistic Regression:**
   Pada $k = 15$ (kompresi 50% fitur), Logistic Regression mempertahankan kinerja mendekati sempurna: F1-Score hanya bergeser tipis dari 0.6134 menjadi 0.6067 ($\Delta = -0.0067$) dan ROC-AUC dari 0.8412 menjadi 0.8301 ($\Delta = -0.0111$). Bahkan pada $k = 22$, F1-Score meningkat ke **0.6146** dan ROC-AUC ke **0.8417**, melampaui data mentah asli berkat pembersihan 8 dimensi kolinearitas parasit.
2. **Akselerasi Latensi Inferensi pada KNN ($k=3$):**
   Pada ruang 3 dimensi ($k=3$), waktu inferensi prediksi KNN terpangkas drastis dari **50,4 ms menjadi 27,9 ms** (penurunan beban komputasi sebesar **44,6%**), dengan metrik F1-score yang tetap stabil (0.5307 vs 0.5313). Hal ini membuktikan efektivitas PCA dalam menanggulangi jebakan dimensi tinggi (*curse of dimensionality*).

---

## BAGIAN 6: ANALISIS TRADE-OFF KOMPRESI VS. INTERPRETABILITAS

Penerapan PCA dalam sistem produksi riil menghadirkan kompromi teknis dan bisnis yang harus dipertimbangkan secara matang:

```
+---------------------------------------------------------------------------------------------------+
| TABEL 5: MATRIKS EVALUASI TRADE-OFF DIMENSI PCA VS REPRESENTASI ASLI                              |
+--------------------------+---------------------------------+--------------------------------------+
| Dimensi Evaluasi         | Keuntungan Reduksi PCA          | Konsekuensi / Kerugian Bisnis        |
+--------------------------+---------------------------------+--------------------------------------+
| 1. Efisiensi Komputasi & | Memangkas footprint memori      | Proses inferensi mewajibkan tahapan  |
|    Penyimpanan           | hingga 50% ($k=15$) atau 90%    | proyeksi matriks tambahan            |
|                          | ($k=3$).                        | ($X_{\text{scaled}} \cdot V$).       |
|                          |                                 |                                      |
| 2. Kualitas Fitur &      | Secara otomatis mendeteksi dan  | Transformasi bersifat linier murni;  |
|    Ortogonalitas         | melenyapkan multikolinearitas   | korelasi non-linier kompleks antar   |
|                          | sempurna (8 komponen nol).      | fitur tidak tertangkap oleh PCA biasa|
|                          |                                 |                                      |
| 3. Kemudahan Eksplanasi  | Memungkinkan visualisasi sebar- | **HILANGNYA ARTI FITUR LANGSUNG:**   |
|    Bisnis (Explainability| an sebaran data pada grafik     | Tim CRM tidak bisa lagi membaca ko-  |
|                          | 2D/3D untuk inspeksi visual.    | efisien per kolom asli; bobot model  |
|                          |                                 | merujuk pada campuran aljabar PC.    |
+--------------------------+---------------------------------+--------------------------------------+
```

### 6.1 Rekomendasi Penerapan Operasional
* **Gunakan Pipeline PCA ($k = 15$ atau $k = 22$):** Apabila model diintegrasikan ke dalam arsitektur berskala besar dengan beban inferensi tinggi, atau saat menggunakan algoritma yang sensitif terhadap kovarians dan jarak (seperti KNN, SVM, atau Jaringan Saraf Tiruan).
* **Pertahankan Fitur Asli (Tanpa PCA):** Apabila model utama yang digunakan adalah *Decision Tree* (seperti pada Tugas 08 / UTS) di mana manajer CRM membutuhkan aturan keputusan bisnis transparan dalam bentuk *if-then rules* eksplisit guna menetapkan alokasi voucher promosi.

---
*Laporan Berkas Pendukung Produk Akhir Pertemuan 09 (PCA) ini disusun secara resmi untuk melengkapi pengumpulan repositori akademik.*
