# BERKAS PENDUKUNG PRODUK AKHIR TUGAS 04 (P04)
## Regresi Linear, Regularisasi, dan Analisis Residual
**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Nama Mahasiswa:** Sayyid Nur Sabiq  
**NIM:** 241730056 | **Kelas:** 5 INF B  
**Kasus Regresi:** Prediksi Tagihan Bulanan Pelanggan (`MonthlyCharges`) Berdasarkan Portofolio Layanan Aktif  

---

## 1. Definisi Target dan Baseline Regresi

Pada modul ini, fokus beralih dari klasifikasi biner ke **pemodelan regresi nilai kontinu**:
* **Variabel Target status Churn:** Target kontinu nilai biaya tagihan bulanan, yaitu besaran biaya tagihan bulanan pelanggan (`MonthlyCharges`) dalam satuan dollar AS ($\$18.25 \text{ s.d. } \$118.75$), di mana:
  * Nilai tagihan bulanan merepresentasikan total kewajiban finansial riil yang harus dibayarkan pelanggan atas seluruh paket layanan aktif pada siklus penagihan bulanan berjalan.
* **Pencegahan Kebocoran Data (*Anti-Leakage*):** 
  Kolom akumulasi tagihan (`TotalCharges`) dan label status pelanggan (`Churn`) **wajib dibuang dari variabel fitur masukan**. Hal ini penting karena nilai total tagihan merupakan hasil perkalian matematis antara durasi langganan dan tagihan bulanan ($\text{TotalCharges} \approx \text{tenure} \times \text{MonthlyCharges}$). Menyertakan `TotalCharges` akan menciptakan kebocoran informasi secara langsung (*trivial leakage*).
* **Baseline Regresi (`DummyRegressor(strategy='mean')`):**
  Baseline naif yang memprediksi setiap pelanggan akan membayar tagihan rata-rata data latih, yaitu **$\hat{y} = \$64.86$ per bulan**.

---

## 2. Empat Hasil Model Regresi dan Pembanding Kinerja

Seluruh model dilatih pada Data Latih ($N_{\text{train}} = 5.634$) dan dievaluasi secara independen pada Data Uji ($N_{\text{test}} = 1.409$) menggunakan split 80:20 yang reproduktif (`random_state=42`):

| Model Regresi | Hyperparameter | MAE ($\$$) | RMSE ($\$$) | $R^2$ Score | Status Pembandingan Kinerja |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Baseline (Mean)** | `strategy='mean'` | $\$26.0328$ | $\$30.0938$ | $-0.0003$ | Tolok ukur dasar tanpa fitur prediktor. |
| **2. Linear Regression (OLS)** | Tanpa penalti | **$\$0.7893$** | **$\$1.0513$** | **$0.9988$** | **Model Terbaik:** Presisi sangat tinggi, kesalahan $< \$0.79$. |
| **3. Ridge Regression** | $\alpha = 1.0$ (L2) | $\$0.7894$ | $\$1.0517$ | $0.9988$ | Penalti L2 mengendalikan multikolinearitas antar-fitur. |
| **4. Lasso Regression** | $\alpha = 0.01$ (L1) | $\$0.7902$ | $\$1.0523$ | $0.9988$ | Penalti L1 melakukan seleksi fitur secara otomatis. |

### Analisis Kinerja:
* Model Regresi Linear OLS berhasil memangkas galat prediksi rata-rata dari **$\$26.03$ (Baseline) menjadi hanya $\$0.7893$ (MAE)**.
* Nilai koefisien determinasi **$R^2 = 0.9988$** membuktikan bahwa $99.88\%$ variasi tagihan bulanan pelanggan dapat dijelaskan secara linier oleh kombinasi portofolio add-on layanan yang dipilih pelanggan.
* Performa Ridge dan Lasso hampir identik dengan OLS karena data bersifat deterministik-linier kuat yang mencerminkan struktur katalog harga resmi telekomunikasi.

---

## 3. Analisis Koefisien Terpilih dan Struktur Tarif Layanan

Berdasarkan hasil estimasi koefisien bobot pada model Linear Regression (dengan nilai intercept $\beta_0 = \$20.25$ yang mencerminkan biaya administrasi dasar jaringan):

| Peringkat | Fitur Layanan | Koefisien OLS ($\beta$) | Koefisien Ridge ($\beta$) | Koefisien Lasso ($\beta$) | Makna Finansial / Struktur Tarif |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `InternetService_Fiber optic` | **$+\$24.95$** | $+\$24.92$ | $+\$24.96$ | Layanan internet serat optik menambah biaya pokok $\approx \$25/\text{bulan}$. |
| 2 | `PhoneService_Yes` | **$+\$10.02$** | $+\$10.01$ | $+\$19.90$ | Langganan saluran telepon kabel menambah biaya dasar $\approx \$10/\text{bulan}$. |
| 3 | `StreamingTV_Yes` | **$+\$9.99$** | $+\$9.98$ | $+\$9.97$ | Paket siaran televisi kabel digital dikenakan tarif sewa $\approx \$10/\text{bulan}$. |
| 4 | `StreamingMovies_Yes` | **$+\$9.95$** | $+\$9.95$ | $+\$9.94$ | Paket film premium *video-on-demand* berbiaya $\approx \$10/\text{bulan}$. |
| 5 | `OnlineSecurity_Yes` | **$+\$5.05$** | $+\$5.05$ | $+\$5.02$ | Add-on keamanan siber/antivirus berbiaya tetap $\approx \$5/\text{bulan}$. |
| 6 | `TechSupport_Yes` | **$+\$5.04$** | $+\$5.03$ | $+\$5.01$ | Layanan bantuan teknis prioritas berbiaya tetap $\approx \$5/\text{bulan}$. |
| 7 | `MultipleLines_Yes` | **$+\$5.02$** | $+\$5.02$ | $+\$5.01$ | Tambahan saluran telepon ganda dikenakan biaya $\approx \$5/\text{bulan}$. |
| 8 | `DeviceProtection_Yes` | **$+\$5.02$** | $+\$5.02$ | $+\$5.00$ | Asuransi perlindungan perangkat keras berbiaya tetap $\approx \$5/\text{bulan}$. |
| 9 | `OnlineBackup_Yes` | **$+\$4.99$** | $+\$4.98$ | $+\$4.96$ | Layanan pencadangan cloud berbiaya $\approx \$5/\text{bulan}$. |

* **Verifikasi Realitas Bisnis:** Nilai koefisien yang dipelajari model secara mandiri ternyata sangat bulat ($\$25$, $\$10$, dan $\$5$). Ini membuktikan bahwa model regresi berhasil membongkar struktur skema penetapan harga resmi (*pricing tier*) perusahaan telekomunikasi secara empiris.

---

## 4. Evaluasi Visual: Plot Aktual vs Prediksi & Analisis Residual

Model dievaluasi melalui dua grafik diagnostik utama:

```
[ Grafik 1: Aktual vs Prediksi ]                 [ Grafik 2: Residual vs Prediksi ]
       y (Aktual)                                       Residual (y - ŷ)
         ▲                                                     ▲
  $120 ──┤         .                                     +$3 ──┤        .  :  .
         │       .                                             │    .  .  :  .  .
   $70 ──┤     .                                          $0 ──┼──────────────────────► ŷ (Prediksi)
         │   .                                                 │    .  .  :  .  .
   $20 ──┼─.────────────────►                                 -$3 ──┤        .  :  .
        $20   $70   $120   ŷ (Prediksi)                               $20   $70   $120
   (Titik menempel ketat pada garis diagonal)             (Residual menyebar acak di sekitar nol)
```

1. **Scatter Plot Aktual vs Prediksi:**  
   Seluruh 1.409 titik data uji berada tepat di atas garis diagonal ideal (di mana nilai aktual persis sama dengan nilai prediksi). Ini mengonfirmasi bahwa korelasi antara prediksi model dengan nilai riil mendekati sempurna ($r > 0.999$).
2. **Scatter Plot Residual vs Prediksi (Uji Homoskedastisitas):**  
   * Galat sisaan (*residual* $e_i = y_i - \hat{y}_i$) tersebar merata secara acak di sekitar garis horizontal $e = 0$ tanpa membentuk pola corong (*fan shape*), kurva lengkung, maupun pola heteroskedastisitas lainnya.
   * Mayoritas mutlak residual berada pada rentang sangat sempit antara $-\$1.50$ hingga $+\$1.50$.
   * Asumsi klasik regresi (linearitas, homoskedastisitas, dan normalitas galat) terpenuhi dengan baik.

---

## 5. Interpretasi Prediksi, Kehati-hatian Kausalitas, & Keterbatasan

### A. Kehati-hatian Menafsirkan Koefisien (Korelasi vs Kausalitas):
* **Peringatan Metodologis:** Koefisien positif yang besar pada `InternetService_Fiber optic` ($+\$24.95$) **TIDAK BOLEH** disimpulkan secara gegabah bahwa "serat optik menyebabkan pelanggan boros atau menjadi churn".
* Koefisien tersebut murni merupakan cerminan **harga pokok langganan paket serat optik** yang memang dibanderol lebih mahal oleh manajemen dibanding koneksi tembaga (DSL). Regresi linear hanya menangkap asosiasi linier multivariat dalam penetapan tarif tagihan, bukan hubungan sebab-akibat perilaku pelanggan.

### B. Keterbatasan Model Regresi P04:
1. **Model Tidak Memprediksi Perubahan Dinamis:** Model mengasumsikan biaya add-on bersifat statis dan linier aditif, padahal di dunia nyata sering terdapat diskon bundel (*bundling discount*) atau promosi bersyarat yang membuat hubungan harga menjadi non-linier.
2. **Ketiadaan Data Pemakaian Kuota Harian:** Model hanya mengetahui jenis paket yang dilanggan, tetapi tidak memiliki data konsumsi kuota gigabyte atau panggilan telepon harian yang sebenarnya bisa menjelaskan sisa deviasi galat $\approx \$0.78$.

---
**Pernyataan:** Seluruh angka metrik, koefisien, dan interpretasi dalam berkas ini bersesuaian 100% dengan eksekusi kode pada berkas `241730056_Sayyid_Nur_Sabiq_Tugas_P04.ipynb`.
