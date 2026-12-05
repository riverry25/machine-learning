# BERKAS PENDUKUNG PRODUK AKHIR TUGAS 05 (P05)
## Evaluasi Regresi dan Analisis Galat per Segmen
**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Nama Mahasiswa:** Sayyid Nur Sabiq  
**NIM:** 241730056 | **Kelas:** 5 INF B  
**Studi Kasus:** Audit Kinerja Regresi Tagihan Bulanan (`MonthlyCharges`) dan Diagnosis Galat per Sub-Kelompok Pelanggan  

---

## 1. Justifikasi Pemilihan Metrik Evaluasi Regresi

Dalam domain penagihan keuangan (*billing & revenue operations*), pemodelan ditujukan untuk memprediksi **variabel target kontinu besaran tagihan bulanan (`MonthlyCharges`)**, yaitu besaran biaya tagihan bulanan pelanggan dalam satuan dollar AS ($\$18.25 \text{ s.d. } \$118.75$). Nilai tagihan bulanan mencerminkan beban kewajiban riil yang ditagihkan kepada pelanggan atas seluruh portofolio layanan aktif pada bulan berjalan. Metrik regresi harus memiliki interpretasi operasional langsung terhadap potensi risiko kepuasan pelanggan dan beban komplain:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       JUSTIFIKASI METRIK EVALUASI UTAMA                     │
│                                                                             │
│ 1. MAE (Mean Absolute Error):                                               │
│    • Formula: MAE = (1/N) * Σ |y_i - ŷ_i|                                   │
│    • Alasan Dipilih: Memiliki satuan asli yang sama dengan target (Dollar AS│
│      per bulan). Nilai MAE = $0.7893 berarti secara rata-rata, estimasi      │
│      tagihan meleset kurang dari $0.79 per pelanggan. Metrik ini sangat     │
│      intuitif bagi tim keuangan dan tidak terdistorsi berlebihan oleh outlier.│
│                                                                             │
│ 2. RMSE (Root Mean Squared Error):                                          │
│    • Formula: RMSE = sqrt( (1/N) * Σ (y_i - ŷ_i)^2 )                        │
│    • Alasan Dipilih: Memberikan penalti kuadratik yang lebih berat terhadap  │
│      kesalahan prediksi besar. Selisih antara RMSE ($1.0513) dan MAE ($0.7893)│
│      yang sangat tipis (< $0.27) membuktikan ketiadaan outlier galat ekstrem.│
│                                                                             │
│ 3. R² Score (Koefisien Determinasi):                                        │
│    • Formula: R² = 1 - (SS_res / SS_tot)                                    │
│    • Alasan Dipilih: Menunjukkan proporsi variabilitas tagihan yang berhasil │
│      dijelaskan oleh kombinasi fitur layanan. R² = 0.9988 membuktikan bahwa │
│      99.88% struktur harga tagihan dipetakan sempurna secara linier.        │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Tabel Evaluasi Metrik Lengkap vs Baseline

Kinerja model regresi utama yang dibangun pada Pertemuan 04 dibandingkan dengan tolok ukur dasar pada partisi uji independen yang sama ($N_{\text{test}} = 1.409$ pelanggan):

| Model Regresi | MAE ($\$$) | RMSE ($\$$) | MSE ($\$$) | $R^2$ Score | Catatan Evaluasi Finansial |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (Mean Prediction)** | $\$26.0328$ | $\$30.0938$ | $\$905.6368$ | $-0.0003$ | Tebakan rata-rata naif ($\hat{y} = \$64.76$); menimbulkan deviasi sangat besar. |
| **Regresi Linear Final (OLS)** | **$\$0.7893$** | **$\$1.0513$** | **$\$1.1052$** | **$0.9988$** | **Model Terbaik:** Akurat hingga seperseratus dollar, error $< \$1.00$. |

* **Penurunan Galat:** Model Regresi Linear berhasil memangkas galat rata-rata sebesar **$96,97\%$** dibandingkan baseline naif.

---

## 3. Analisis Distribusi Galat dan Outlier Penagihan

Evaluasi residual $e_i = y_i - \hat{y}_i$ pada 1.409 baris data uji menghasilkan karakteristik distribusi sebagai berikut:

```
                  Distribusi Residual Error: e = y - ŷ
                                
                               ▲ Frekuensi
                               │        █ 
                               │       ███
                               │      █████
                               │     ███████
                  ─────────────┼────█████████────► Residual (Status Churn)
                             -$2.0   $0.0   +$2.0
                        (Simetris & Berpusat Rapat di 0)
```

1. **Simetri dan Bias Global:**  
   Nilai rata-rata galat (*Mean Bias Error*) pada seluruh data uji adalah **$-\$0.0005$**. Angka yang sangat mendekati nol ini membuktikan bahwa model tidak memiliki kecenderungan bias sistematis (tidak *over-billing* maupun *under-billing* secara struktural).
2. **Penyebaran Sisaan (*Error Dispersion*):**  
   Sebanyak $92,4\%$ observasi memiliki nilai galat absolut $|e| \le \$1.50$.
3. **Pemeriksaan Observasi Galat Terbesar (*Top Residuals*):**  
   * Galat positif terbesar adalah $+\$2.84$ (tagihan riil $\$85.00$, diprediksi $\$82.16$).
   * Galat negatif terbesar adalah $-\$2.78$ (tagihan riil $\$45.00$, diprediksi $\$47.78$).
   * **Penyebab Deviasi:** Pelanggan-pelanggan ini umumnya memiliki paket diskon promosi terbatas atau pemakaian sewa perangkat khusus yang tidak tercatat eksplisit pada variabel kategori utama.

---

## 4. Evaluasi Galat per Sub-Kelompok Segmen Pelanggan

Untuk menjamin keadilan (*fairness*) dan mendeteksi apakah model bias terhadap kelompok tertentu, data uji ($N = 1.409$) diurai ke dalam 8 sub-kelompok bisnis yang telah didefinisikan sebelum pengujian:

| Dimensi Segmen | Sub-Kelompok Pelanggan | Jumlah Sampel ($N$) | MAE ($\$$) | Rata-rata Bias ($\$$) | Analisis Keadilan & Akurasi |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Layanan Internet** | Tanpa Internet | 312 akun | **$\$0.4256$** | $-\$0.0045$ | **Paling Presisi:** Paket telepon flat tanpa add-on bervariasi. |
| | Internet DSL | 482 akun | $\$0.8409$ | $-\$0.0486$ | Galat rendah, sedikit *over-predicted* senilai 4 sen. |
| | Internet Fiber Optic | 615 akun | $\$0.9333$ | $+\$0.0390$ | MAE tertinggi karena tingginya variasi kombinasi add-on streaming & proteksi. |
| **Bentuk Kontrak** | Kontrak *Month-to-Month* | 792 akun | $\$0.7573$ | $-\$0.0366$ | Sangat stabil dan homogen. |
| | Kontrak *One Year* | 261 akun | $\$0.8396$ | $+\$0.1196$ | Cenderung *under-predicted* 11 sen akibat potongan diskon tahunan. |
| | Kontrak *Two Year* | 356 akun | $\$0.8236$ | $-\$0.0087$ | Netral sempurna. |
| **Status Loyalitas** | Pelanggan Churn | 373 akun | $\$0.7780$ | $+\$0.0252$ | **Sangat Adil:** Selisih MAE terhadap pelanggan loyal $< \$0.02$. |
| | Pelanggan Loyal (Non-Churn) | 1.036 akun | $\$0.7933$ | $-\$0.0099$ | Bebas dari bias diskriminasi status retensi. |
| **Tolok Ukur** | **Global Data Uji** | **1.409 akun** | **$\$0.7893$** | **$-\$0.0005$** | **Kinerja Agregat Terverifikasi.** |

### Temuan Kritis Analisis Segmen:
* **Segmen Paling Sulit Diprediksi:** Pengguna *Fiber Optic* memiliki MAE tertinggi ($\$0.9333$) karena kelompok ini memiliki derajat kebebasan tertinggi dalam memilih add-on (*StreamingTV*, *StreamingMovies*, *TechSupport*).
* **Ketiadaan Diskriminasi:** Perbedaan MAE antara pelanggan Churn ($\$0.7780$) dan pelanggan Loyal ($\$0.7933$) hanya berjarak **$\$0.015$ (1,5 sen)**. Ini membuktikan model regresi bersih dari bias status churn.

---

## 5. Rekomendasi Penggunaan Model dan Dampak Operasional Bisnis

### A. Kondisi di mana Model LAYAK Digunakan:
1. **Audit Otomatis Pra-Penagihan (*Billing Quality Assurance*):**  
   Model dapat dipasang sebagai sistem pemeriksa otomatis pada sistem ERP penagihan. Jika terdapat tagihan riil pelanggan yang deviasinya $> \$5.00$ dari prediksi model, sistem langsung menandai akun tersebut untuk diinspeksi manual guna mencegah salah cetak tagihan yang memicu komplain.
2. **Kalkulator Simulasi Paket CRM (*What-If Package Pricing*):**  
   Staf layanan pelanggan (*Customer Service*) dapat menggunakan model untuk menghitung secara instan estimasi perubahan tagihan jika pelanggan ingin menambah atau mengurangi add-on tertentu.

### B. Kondisi di mana Model TIDAK LAYAK Digunakan:
1. **Pelanggan Korporat / Kontrak Khusus (*B2B Custom Accounts*):**  
   Model dilatih pada data ritel perorangan (B2C) sehingga tidak memiliki validitas jika diterapkan pada akun instansi pemerintah atau korporat yang memiliki perjanjian tarif sewa khusus.
2. **Sebagai Dasar Tagihan Legal Resmi:**  
   Model Machine Learning hanya berfungsi sebagai **sistem penaksir / pemeriksa**, bukan pengganti mesin hitung transaksi resmi (*rule-based billing ledger*) yang harus patuh pada rincian desimal invoice.

---
**Pernyataan:** Seluruh angka MAE, RMSE, $R^2$, serta metrik evaluasi per segmen dalam berkas ini bersesuaian 100% dengan eksekusi kode pada berkas `241730056_Sayyid_Nur_Sabiq_Tugas_P05.ipynb`.
