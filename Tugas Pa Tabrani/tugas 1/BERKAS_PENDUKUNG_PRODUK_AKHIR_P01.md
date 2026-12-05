# BERKAS PENDUKUNG PRODUK AKHIR TUGAS 01 (P01)
## Problem Framing dan Rancangan Proyek Pembelajaran Mesin
**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Nama Mahasiswa:** Sayyid Nur Sabiq  
**NIM:** 241730056 | **Kelas:** 5 INF B  
**Studi Kasus:** Prediksi Risiko *Customer Churn* untuk Optimalisasi Program Retensi Pelanggan Telekomunikasi  

---

## 1. Problem-Framing Canvas Lengkap

Tabel berikut merangkum 9 komponen utama *Problem Framing Canvas* untuk kasus retensi pelanggan telekomunikasi:

| Komponen Canvas | Deskripsi & Definisi Operasional |
| :--- | :--- |
| **1. Judul Kasus** | Prediksi Risiko *Customer Churn* untuk Retensi Pelanggan Layanan Telekomunikasi. |
| **2. Masalah Bisnis** | Tingginya angka kehilangan pelanggan (*churn rate* sebesar 26,54% per bulan) yang menurunkan pendapatan berulang (*recurring revenue*) dan tingginya biaya akuisisi pelanggan baru yang mencapai 5–7 kali lipat lebih mahal dibanding mempertahankan pelanggan lama. |
| **3. Pengguna Hasil** | Tim *Customer Retention*, CRM Specialist, dan *Marketing Campaign Manager*. |
| **4. Keputusan yang Dibantu** | Menentukan akun pelanggan aktif mana yang harus dihubungi pada H-7 sebelum siklus penagihan bulanan untuk diberikan penawaran retensi yang dipersonalisasi (seperti diskon kontrak tahunan, upgrade router/kecepatan, atau gratis paket *add-on* proteksi). |
| **5. Unit Analisis** | Satu baris mewakili **satu akun pelanggan aktif** yang diidentifikasi secara unik melalui kolom `customerID`. |
| **6. Target / Keluaran** | Status biner `Churn` ('Yes' jika pelanggan berhenti berlangganan, 'No' jika tetap aktif) beserta nilai estimasi probabilitas risiko churn $\hat{p} \in [0, 1]$. |
| **7. Prediktor Tersedia** | Portofolio 19 variabel operasional meliputi demografi (`gender`, `SeniorCitizen`, `Partner`, `Dependents`), durasi langganan (`tenure`), portofolio layanan (`PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`), serta aspek finansial & kontrak (`Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`). |
| **8. Baseline Non-ML** | 1. *Majority Class Dummy:* Menebak seluruh pelanggan tidak akan churn (`Churn = 'No'`).<br>2. *Heuristik Bisnis CRM:* Aturan manual berbasis intuisi tim lapangan, yaitu memprediksi `Churn = 'Yes'` jika `Contract == 'Month-to-month'` dan masa langganan $\text{tenure} \le 12\text{ bulan}$. |
| **9. Indikator Manfaat** | Penurunan *churn rate* bulanan sebesar 15–20% pada kelompok berisiko tinggi dan penghematan anggaran retensi sebesar \$10.000–\$25.000 per kuartal melalui penargetan promo yang tepat sasaran. |

---

## 2. Pembedaan Tujuan Organisasi vs Tujuan Prediksi

Salah satu penyebab utama kegagalan proyek Machine Learning di industri adalah ketidakmampuan membedakan antara kebutuhan bisnis dengan sasaran teknis model. Berikut pembedaan tegas keduanya:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       TUJUAN ORGANISASI (BUSINESS GOAL)                     │
│  - Menekan angka churn pelanggan dari 26,54% menjadi < 20%.                 │
│  - Melindungi pendapatan berulang (Monthly Recurring Revenue / MRR).         │
│  - Mengoptimalkan efisiensi alokasi anggaran promosi retensi tim CRM.       │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ Diterjemahkan menjadi
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        TUJUAN PREDIKSI (TECHNICAL ML GOAL)                  │
│  - Memperkirakan probabilitas empiris P(Churn = 'Yes' | X) untuk tiap akun. │
│  - Memaksimalkan Recall kelas Churn (target > 75%) untuk menekan FN.        │
│  - Menjaga F1-Score dan ROC-AUC agar tidak memicu pemborosan FP berlebihan. │
└─────────────────────────────────────────────────────────────────────────────┘
```

* **Dampak Mismatch:** Model yang memiliki akurasi 73,46% belum tentu bermanfaat bagi organisasi jika ia hanya menebak seluruh pelanggan "Tidak Churn" (Recall = 0%). Bagi organisasi, tidak mendeteksi pelanggan yang kabur (*False Negative*) berakibat hilangnya omzet selamanya.

---

## 3. Definisi Operasional: Unit Analisis, Target, Waktu Prediksi, & Pengguna

* **Unit Analisis:**  
  Setiap baris data mewakili **satu kontrak/akun layanan pelanggan aktif**. Data bersifat *cross-sectional snapshot* pada tanggal penutupan buku operasional.
* **Target / Keluaran Model:**  
  Klasifikasi biner target status Churn pelanggan, di mana:
  * Status Berhenti / Churn Positif (`Churn = 'Yes'`): Pelanggan memutuskan berhenti menggunakan layanan pada bulan berjalan.
  * Status Bertahan / Churn Negatif (`Churn = 'No'`): Pelanggan memperpanjang masa langganan atau tagihan bulanan berlanjut.
* **Waktu Prediksi (*Decision Point*):**  
  Inferensi model dijalankan secara *batch* bulanan pada **H-7 sebelum siklus cetak tagihan (*billing cycle*) atau tanggal perpanjangan kontrak otomatis**. Jeda waktu 7 hari ini memberikan ruang operasional yang cukup bagi tim CRM untuk meluncurkan program penawaran sebelum keputusan churn terjadi.
* **Pengguna Hasil (*Stakeholders*):**  
  1. *Customer Retention Specialist:* Menelepon atau mengirimkan email personalisasi penawaran.
  2. *Automated CRM Engine:* Mengirimkan notifikasi voucher diskon atau penawaran add-on gratis via aplikasi seluler.
  3. *Head of Customer Experience:* Memonitor tren kepuasan dan kualitas jaringan per segmen.

---

## 4. Baseline Non-ML dan Dua Metrik Keberhasilan Utama

Sebelum membangun model Machine Learning kompleks, performa dasar harus diukur menggunakan aturan sederhana (*non-ML baselines*) pada keseluruhan dataset ($N = 7.043$ akun, dengan proporsi 1.869 Churn / 26,54% dan 5.174 Non-Churn / 73,46%):

### Tabel Evaluasi Empiris Baseline:
| Strategi Baseline | Akurasi | Recall (Churn) | Precision | F1-Score | TP | FP | TN | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: Majority Class ('No')** | 73,46% | 0,00% | 0,00% | 0,00% | 0 | 0 | 5.174 | 1.869 |
| **Baseline 2: Heuristik CRM (M2M & tenure $\le$ 12)** | **74,23%** | **54,79%** | **51,35%** | **53,02%** | **1.024** | **970** | **4.204** | **845** |

### Dua Metrik Keberhasilan Utama:

1. **Metrik Teknis Model: *Recall (Sensitivity)* dan *F1-Score***
   * **Recall Target $\ge 75\%$:** Mengukur proporsi pelanggan yang benar-benar churn yang berhasil dideteksi model ($\frac{TP}{TP + FN}$). Prioritas utama adalah menekan angka **845 False Negative** pada baseline heuristik menjadi sekecil mungkin.
   * **F1-Score Target $\ge 60\%$:** Menjaga keseimbangan harmonik antara Recall dan Precision agar tim CRM tidak membuang-buang biaya promosi pada pelanggan yang sebenarnya setia (*False Positive*).

2. **Indikator Manfaat Operasional / Finansial:**
   * **Churn Reduction Rate:** Penurunan persentase churn tahunan sebesar minimal 4–6 poin persentase (misal dari 26,5% menjadi 21%).
   * **Net Retention Savings:** $\text{Penghematan Bersih} = (\text{Nilai CLV Pelanggan Terselamatkan}) - (\text{Biaya Insentif Promo Retensi})$.

---

## 5. Matriks Risiko Kegagalan dan Skenario Mitigasi

Model prediksi tidak pernah luput dari kesalahan. Berikut analisis 4 skenario risiko kegagalan beserta mitigasi operasionalnya:

| Skenario Risiko | Dampak Operasional & Finansial | Mitigasi / Tindakan Pencegahan |
| :--- | :--- | :--- |
| **1. False Negative (FN)**<br>*(Pelanggan churn diprediksi setia)* | **Sangat Fatal.** Perusahaan kehilangan pelanggan bernilai tinggi selamanya tanpa sempat memberikan penawaran penyelamatan. Biaya akuisisi pengganti sangat mahal. | Menggeser ambang batas probabilitas (*threshold tuning*) ke angka yang lebih sensitif (misal $\theta = 0,40$) dan menggunakan teknik *class weighting* pada model. |
| **2. False Positive (FP)**<br>*(Pelanggan setia diprediksi churn)* | **Pemborosan Anggaran.** Perusahaan memberikan diskon/voucher kepada pelanggan yang sebenarnya loyal dan bersedia membayar harga normal (*cannibalization of revenue*). | Menerapkan insentif retensi non-moneter terlebih dahulu (seperti ucapan terima kasih VIP, prioritas tiket CS) sebelum memberikan diskon tarif langsung. |
| **3. Pergeseran Data (*Data/Concept Drift*)** | Akurasi model merosot tajam seiring waktu karena adanya kompetitor baru yang meluncurkan paket perang harga atau perubahan inflasi makro. | Menjadwalkan evaluasi performa model setiap akhir bulan dan melakukan *retraining* periodik dengan data transaksi 3–6 bulan terakhir. |
| **4. Bias Algoritma terhadap Segmen Tertentu** | Model secara sistematis salah prediksi pada pelanggan lansia (*Senior Citizen*) atau pengguna metode pembayaran manual tertentu (*Cek Kertas*). | Melakukan audit galat terpisah per sub-kelompok demografi (sebagaimana dilakukan di P05) untuk menjamin keadilan (*fairness*) perlakuan layanan. |

---

## 6. Batasan Penggunaan Model (*Out-of-Scope & Ethical Boundaries*)

Model Machine Learning yang dibangun pada proyek ini memiliki batasan etis dan operasional yang tidak boleh dilanggar:
1. **Dilarang untuk Pemutusan Layanan Sepihak:** Model tidak boleh digunakan untuk memutus kontrak atau mengurangi kuota layanan pelanggan secara sepihak hanya karena pelanggan diprediksi akan churn.
2. **Tidak Cocok untuk Pelanggan Hari Pertama (*Day-0 Onboarding*):** Pelanggan yang baru mendaftar ($\text{tenure} = 0$) belum memiliki riwayat pembayaran dan telemetri penggunaan yang memadai (*cold-start problem*), sehingga intervensi untuk segmen ini harus menggunakan SOP orientasi pelanggan baru, bukan model churn ini.
3. **Penyelarasan Beban Kerja Petugas:** Hasil prediksi yang bernilai ribuan akun harus disaring berdasarkan kapasitas harian tim CRM (misal: hanya mengambil 200 pelanggan dengan risiko churn tertinggi dan estimasi nilai kerugian tagihan terbesar per hari).

---

## 7. Kebutuhan Data Lanjutan & Keterbatasan Data Mentah

Berdasarkan audit awal terhadap dataset `Telco-Customer-Churn.csv`:
* **Keterbatasan yang Ditemukan:**
  1. *Missing Values:* Terdapat 11 baris pada kolom `TotalCharges` yang berisi spasi kosong (`' '`) pada pelanggan dengan $\text{tenure} = 0$. Ini wajib ditangani dengan imputasi median sebelum pemodelan (P03).
  2. *Data Cross-Sectional:* Dataset hanya memotret satu waktu, tidak menyediakan data deret waktu harian (*time-series log*).
* **Kebutuhan Data Lanjutan di Masa Depan:**
  1. Data telemetri kualitas jaringan: Jumlah kejadian sinyal putus (*network downtime*) dan rata-rata kecepatan unduh riil per minggu.
  2. Data log interaksi *Customer Service*: Frekuensi komplain tiket gangguan dan skor kepuasan pelanggan (*CSAT / NPS*).
  3. Riwayat penyesuaian tarif: Tanggal kenaikan tagihan terakhir pelanggan.

---

## 8. Diagram Alur Proyek Data-ke-Keputusan Bisnis

```
[ Data Warehouse CRM: Telco-Customer-Churn.csv (7.043 Akun) ]
                               │
                               ▼
[ Prapemrosesan Higienis & Anti-Leakage Pipeline (P02 - P03) ]
  - Imputasi Nilai Kosong Median TotalCharges
  - One-Hot Encoding Fitur Kategorikal & StandardScaler
                               │
                               ▼
[ Pemodelan Prediksi Risiko Churn Teroptimasi (P06 / P08 / P10) ]
  - Input: Matriks Fitur Pelanggan (H-7 Sebelum Billing)
  - Output: Probabilitas Risiko Churn (p̂)
                               │
                               ▼
[ Saringan Ambang Batas Risiko & Nilai Akun (Threshold Filter) ]
  - Filter: p̂ >= 0.50 DAN MonthlyCharges > Median ($70)
                               │
                               ▼
[ Eksekusi Keputusan Tim Retensi CRM Lapangan ]
  ├── Akun Berisiko Sangat Tinggi ──► Program Penyelamatan Personal (Diskon / Upgrade)
  ├── Akun Berisiko Menengah      ──► Otomasi Email & Notifikasi Fitur Gratis
  └── Akun Risiko Rendah / Loyal  ──► Operasional Tagihan Normal (Tanpa Promo Biaya)
```

---
**Pernyataan:** Berkas pendukung produk akhir ini disusun secara lengkap dan objektif sebagai dokumentasi resmi pemenuhan luaran tugas praktikum Pertemuan 01.

