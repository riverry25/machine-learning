# BERKAS PENDUKUNG PRODUK AKHIR TUGAS 07 (P07)
## Segmentasi dengan K-Means dan Profil Cluster
**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Nama Mahasiswa:** Sayyid Nur Sabiq  
**NIM:** 241730056 | **Kelas:** 5 INF B  
**Topik Pembelajaran:** *Unsupervised Learning*, Segmentasi Pelanggan K-Means, Kurva Elbow & Silhouette Score, Profiling Skala Asli, dan Uji Stabilitas Partisi (ARI)  

---

## 1. Tujuan Bisnis dan Operasional Segmentasi Pelanggan

Dalam strategi CRM (*Customer Relationship Management*), perusahaan tidak dapat memperlakukan seluruh pelanggan secara seragam (*one-size-fits-all*). 

* **Tujuan Segmentasi:**  
  Menemukan pengelompokan alami (*natural behavioral clusters*) dari 7.043 basis pelanggan telekomunikasi berdasarkan **interaksi antara loyalitas waktu langganan dan kontribusi finansial**, **tanpa bergantung pada label target churn (*Unsupervised Learning*)**.
* **Manfaat Operasional:**  
  1. Mengalokasikan anggaran retensi secara efisien ke kelompok yang paling berisiko tinggi (*high-risk segment*).
  2. Merancang program loyalitas khusus untuk mempertahankan kelompok bernilai tinggi (*high-value loyalists*).
  3. Menghindari pemborosan promosi mahal pada kelompok beranggaran hemat (*budget-conscious*).

---

## 2. Pemilihan Fitur Operasional dan Justifikasi *StandardScaler*

Segmentasi difokuskan pada 3 variabel numerik murni yang mewakili pilar finansial dan loyalitas:
1. `tenure`: Durasi masa langganan pelanggan ($0 \text{ s.d. } 72\text{ bulan}$).
2. `MonthlyCharges`: Beban pengeluaran tagihan rutin bulanan ($\$18.25 \text{ s.d. } \$118.75$).
3. `TotalCharges`: Akumulasi nilai uang riil yang telah disetorkan pelanggan ($\$0.00 \text{ s.d. } \$8.684.80$).

### Mengapa Penskalaan (`StandardScaler`) Wajib pada K-Means?
```
┌─────────────────────────────────────────────────────────────────────────────┐
│                   KEWAJIBAN STANDARISASI PADA K-MEANS                       │
│                                                                             │
│ • Algoritma K-Means memetakan titik data ke centroid terdekat menggunakan    │
│   Jarak Euclidean: d(x, c) = sqrt( Σ (x_i - c_i)^2 )                        │
│                                                                             │
│ • Skala Asli:                                                               │
│   - Variabel 'tenure' memiliki rentang [0, 72]                              │
│   - Variabel 'TotalCharges' memiliki rentang [0, 8684]                      │
│                                                                             │
│ • Dampak Jika Tanpa StandardScaler:                                         │
│   Selisih pada 'TotalCharges' ($1000) bernilai 1.000.000 dalam perhitungan │
│   kuadrat jarak, menenggelamkan pengaruh 'tenure' sepenuhnya.               │
│   K-Means hanya akan membagi data berdasarkan TotalCharges saja!            │
│                                                                             │
│ • Solusi: Seluruh fitur ditransformasikan ke Z-score (μ = 0, σ = 1).        │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Evaluasi Penentuan Jumlah Klaster Optimal ($k$)

Pengujian empiris dilakukan pada rentang $k = 2 \text{ s.d. } 7$ menggunakan dua kriteria evaluasi komplementer:
1. **Inertia (Within-Cluster Sum of Squares / WCSS):** Mengukur seberapa rapat titik-titik data terhadap centroid klasternya (Metode Siku / *Elbow Method*).
2. **Silhouette Score:** Mengukur seberapa mirip suatu titik dengan klasternya sendiri dibandingkan dengan klaster tetangga terdekat (rentang $-1 \text{ s.d. } +1$).

### Tabel Evaluasi Nilai $k$:
| Nilai $k$ | Nilai Inertia (WCSS) | Silhouette Score | Interpretasi Geometris & Bisnis | Status Keputusan |
| :---: | :---: | :---: | :--- | :---: |
| **$k=2$** | $9.712,11$ | $0,4797$ | Partisi terlalu biner dan kasar (hanya memisahkan pelanggan lama vs baru). | Ditolak |
| **$k=3$** | **$6.186,19$** | **$0,4515$** | **TITIK SIKU OPTIMAL (ELBOW POINT):** Penurunan inertia melambat tajam setelah $k=3$. Klaster terbentuk sangat padat dan memiliki makna bisnis yang jelas. | **DIPILIH** |
| **$k=4$** | $4.148,48$ | $0,4722$ | Inertia melandai; mulai memecah segmen homogen menjadi sub-bagian kecil. | Ditolak |
| **$k=5$** | $3.111,40$ | $0,4437$ | Penurunan skor siluet; terjadi fragmentasi klaster berlebih. | Ditolak |
| **$k=6$** | $2.562,93$ | $0,4397$ | Kompleksitas tinggi tanpa penambahan wawasan baru. | Ditolak |
| **$k=7$** | $2.204,45$ | $0,4501$ | Tidak praktis untuk implementasi program pemasaran CRM di lapangan. | Ditolak |

---

## 4. Tabel Profil Klaster pada Skala Asli dan Interpretasi Bisnis

Pemberian nama dan strategi perlakuan klaster dirumuskan **SETELAH** mengamati pusat centroid pada satuan aslinya (bulan dan dollar AS):

| Identitas Klaster | Jumlah Anggota (Populasi) | Rata-rata Tenure | Rata-rata Tagihan/Bln | Rata-rata Total Tagihan | Churn Rate Aktual | Karakteristik Perilaku & Strategi CRM Lapangan |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Klaster 0: Pelanggan Hemat**<br>*(Budget-Conscious / Voice-Only)* | **2.154 akun**<br>($30,58\%$) | $29,50\text{ bln}$ | **$\$26,57$** | $\$809,42$ | **$12,30\%$** | **Profil:** Menggunakan layanan telepon kabel murni atau internet berkecepatan rendah.<br>**Strategi CRM:** Fokus pada stabilitas sinyal; jangan ditawari paket bundling mahal yang dapat memicu churn. |
| **Klaster 1: Pelanggan Premium Loyal**<br>*(High-Value Loyalists)* | **2.200 akun**<br>($31,24\%$) | **$58,56\text{ bln}$**<br>($\approx 5\text{ tahun}$) | **$\$89,70$** | **$\$5.246,13$** | **$15,36\%$** | **Profil:** Tulang punggung omzet perusahaan; pelanggan setia dengan langganan paket internet fiber optic komplit.<br>**Strategi CRM:** Program reward VIP, apresiasi ulang tahun langganan, dan jalur bebas antrean CS. |
| **Klaster 2: Pelanggan Baru Berisiko Tinggi**<br>*(High-Risk Onboarders)* | **2.689 akun**<br>($38,18\%$) | **$13,25\text{ bln}$**<br>($\approx 1\text{ tahun}$) | **$\$74,95$** | $\$1.030,57$ | **$47,08\%$** | **Profil: ZONA MERAH KRISIS!** Pelanggan baru dengan tagihan tinggi yang belum terikat kontrak panjang.<br>**Strategi CRM: FOKUS UTAMA RETENSI.** Asistensi proaktif, edukasi manfaat paket, dan insentif diskon kontrak tahunan. |

---

## 5. Uji Kestabilan Sederhana (*Stability Test*)

Algoritma K-Means menggunakan inisialisasi pusat centroid acak (`k-means++`) yang berpotensi menghasilkan partisi berbeda jika datanya tidak memiliki struktur klaster yang tegas.

### Prosedur Uji Stabilitas:
Model K-Means dijalankan dua kali dengan nilai benih acak (*seed*) yang berbeda secara independen:
* **Model A:** `random_state = 42`
* **Model B:** `random_state = 123`
* **Metrik Evaluasi Stabilitas:** *Adjusted Rand Index* (ARI), mengukur tingkat kesesuaian penugasan keanggotaan klaster antar-iterasi (skor $1.0$ berarti identik sempurna).

### Hasil Uji:
$$\mathbf{\text{Adjusted Rand Index (ARI)} = 0.9991}$$

* **Interpretasi Bukti:**  
  Skor ARI sebesar **$0,9991$** (mendekati $1,000$) membuktikan bahwa struktur klaster pada dataset ini **sangat stabil, konvergen, dan tidak sensitif terhadap perubahan inisialisasi titik awal centroid**. Partisi 3 klaster ini merupakan pola alami yang nyata dalam populasi, bukan artefak kebetulan algoritma.

---

## 6. Batasan Penggunaan Model dan Prinsip Etika

Dalam menerapkan hasil klastering K-Means, batasan metodologis berikut wajib dipatuhi:

1. **Sensitivitas Outlier:** K-Means meminimalkan jarak kuadrat rata-rata sehingga observasi ekstrem (pelanggan dengan tagihan sangat masif) dapat menarik posisi centroid.
2. **Asumsi Klaster Berbentuk Bola (*Spherical Assumption*):** K-Means mengasumsikan klaster berdimensi bola dan berukuran seimbang. Data dengan bentuk melengkung (*manifold non-linier*) memerlukan metode alternatif seperti DBSCAN.
3. **Larangan Diskriminasi Layanan (*Ethical Constraint*):** Label klaster **hanya boleh digunakan untuk personalisasi promosi dan perbaikan kualitas**, serta **dilarang keras** dijadikan alasan untuk menurunkan kualitas jaringan (*throttling*) pada Klaster 0 hanya karena tagihannya kecil.

---
**Pernyataan:** Seluruh angka inertia, silhouette score, profil centroid pada skala asli, dan skor kestabilan ARI bersesuaian 100% dengan eksekusi kode pada berkas `241730056_Sayyid_Nur_Sabiq_Tugas_P07.ipynb`.
