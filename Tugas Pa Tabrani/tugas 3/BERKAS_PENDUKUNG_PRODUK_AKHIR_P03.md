# BERKAS PENDUKUNG PRODUK AKHIR TUGAS 03 (P03)
## Audit Dataset dan Preprocessing yang Aman
**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Nama Mahasiswa:** Sayyid Nur Sabiq  
**NIM:** 241730056 | **Kelas:** 5 INF B  
**Topik Pembelajaran:** Audit Kualitas Data Mentah, Rencana Split, Pipeline Preprocessing Higienis, dan Pembuktian Bebas Kebocoran Data (*Anti-Leakage*)  

---

## 1. Profil Struktur dan Ukuran Dataset

Pemeriksaan awal terhadap berkas data mentah `Telco-Customer-Churn.csv` menghasilkan ringkasan profil struktural sebagai berikut:

* **Dimensi Matriks Mentah:** 7.043 baris (observasi pelanggan) dan 21 kolom (variabel).
* **Komposisi Tipe Fitur:**
  * **1 Kolom Pengidentifikasi (ID Unik):** `customerID` (tipe string, kardinalitas 7.043 unik, wajib didrop dari fitur pelatihan).
  * **1 Kolom Target Biner (Status Churn):** Klasifikasi biner target status Churn pelanggan, di mana:
    * Status Berhenti / Churn Positif (`Churn = 'Yes'`): Pelanggan memutuskan berhenti menggunakan layanan pada bulan berjalan (1.869 akun / **26,54%**).
    * Status Bertahan / Churn Negatif (`Churn = 'No'`): Pelanggan memperpanjang masa langganan atau tagihan bulanan berlanjut (5.174 akun / **73,46%**).
  * **4 Fitur Numerik:** `SeniorCitizen` (biner 0/1), `tenure` (integer 0–72 bulan), `MonthlyCharges` (float \$18.25–\$118.75), dan `TotalCharges` (string mentah $\rightarrow$ float).
  * **15 Fitur Kategorikal:** `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, dan `PaymentMethod`.

---

## 2. Laporan Audit Kualitas Data Mentah

Audit data dilakukan untuk mendeteksi anomali integritas data sebelum pemodelan:

| No | Aspek Pemeriksaan | Temuan Hasil Audit | Tingkat Risiko | Tindakan / Solusi pada Alur Kerja |
| :---: | :--- | :--- | :---: | :--- |
| 1 | **Missing Value Tersembunyi** | Ditemukan **11 baris** bernilai spasi kosong (`' '`) pada kolom `TotalCharges`. | **Tinggi** | Dikonversi menjadi nilai `NaN` secara eksplisit, lalu diimputasi menggunakan median data latih di dalam `Pipeline` (`SimpleImputer(strategy='median')`). |
| 2 | **Akar Masalah Data Hilang** | Seluruh 11 baris spasi kosong memiliki `tenure == 0` (pelanggan baru mendaftar di hari pertama siklus tagihan). | **Informasional** | Masuk akal secara bisnis karena pelanggan baru belum pernah menerima tagihan penuh pertama. |
| 3 | **Pemeriksaan Duplikasi** | **0 baris duplikat** (seluruh 7.043 baris unik) dan 0 duplikasi ID. | **Aman** | Tidak diperlukan pembersihan baris ganda (*deduplication*). |
| 4 | **Ketimpangan Skala Numerik** | `tenure` berentang $0 \text{ s.d. } 72$, sedangkan `TotalCharges` mencapai $\$8.684,80$. | **Sedang** | Wajib dinormalisasi dengan `StandardScaler` agar algoritma berbasis gradien/jarak tidak terdistorsi. |
| 5 | **Deteksi Outlier (Metode IQR)** | Tidak ditemukan anomali nilai di luar batas fisik (tidak ada umur atau tagihan negatif). | **Aman** | Nilai tagihan tinggi (\$118/bulan) adalah sah mencerminkan pelanggan paket komplit fiber optic dan streaming. |

---

## 3. Rencana dan Eksekusi Partisi (*Train-Test Split*)

Untuk mencegah kebocoran informasi masa depan ke dalam proses pembersihan data, pemisahan partisi **wajib dijalankan sebelum** estimator preprocessing di-fit:

```
[ Dataset Mentah: 7.043 Baris Pelanggan ]
                    │
                    ▼  train_test_split(test_size=0.20, random_state=42, stratifikasi target Churn)
   ┌────────────────┴────────────────┐
   ▼                                 ▼
[ Data Latih (Train Set) ]        [ Data Uji (Test Set) ]
- N = 5.634 baris (80%)           - N = 1.409 baris (20%)
- Churn Positif = 1.495 (26,54%)   - Churn Positif = 374 (26,54%)
- Non-Churn     = 4.139 (73,46%)   - Non-Churn     = 1.035 (73,46%)
- Status: DIPAKAI UNTUK .fit()    - Status: DIKUNCI (HANYA .transform())
```

* **Alasan Stratifikasi (stratifikasi berdasarkan proporsi target Churn):** Mempertahankan proporsi kelas positif 26,54% secara identik pada kedua subset data sehingga distribusi data uji mencerminkan kondisi operasional populasi riil.

---

## 4. Arsitektur Preprocessing Pipeline Bebas Kebocoran

Seluruh tahapan prapemrosesan dibungkus menggunakan `ColumnTransformer` dan `Pipeline` Scikit-Learn:

```python
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, num_cols),
    ('cat', categorical_transformer, cat_cols)
])
```

* **Penanganan Fitur Kategorikal (`drop='first'`):** Menghindari perangkap multikolinearitas (*dummy variable trap*) pada model linier dengan membuang kategori referensi pertama.
* **Keamanan Kategori Baru (`handle_unknown='ignore'`):** Menjamin model tidak akan *crash* jika di kemudian hari muncul nilai kategori baru pada data produksi.

---

## 5. Pemeriksaan Kebocoran Data (Checklist Anti-Leakage 5 Dimensi)

Audit ketat dilakukan terhadap 5 potensi titik kebocoran data (*data leakage*):

| Dimensi Audit Kebocoran | Kriteria Pengujian | Status Kepatuhan | Bukti Teknis pada Kode |
| :--- | :--- | :---: | :--- |
| **1. Urutan Temporal Split** | `train_test_split` dieksekusi sebelum ada pemanggilan `.fit()` apa pun. | **PATUH (100%)** | Sel 13 menjalankan split sebelum objek `ColumnTransformer` dibentuk. |
| **2. Isolasi Nilai Imputasi** | Nilai median `TotalCharges` (\$1.397,40) hanya dihitung dari `X_train`. | **PATUH (100%)** | Median data uji tidak pernah dihitung dan tidak mempengaruhi data latih. |
| **3. Parameter Scaling (Z-Score)** | Rata-rata ($\mu$) dan standar deviasi ($\sigma$) hanya dipelajari dari `X_train`. | **PATUH (100%)** | `StandardScaler` hanya di-fit pada `X_train`; `X_test` hanya di-transform. |
| **4. Isolasi Kategori One-Hot** | Daftar unik kategori hanya dipelajari dari 5.634 baris data latih. | **PATUH (100%)** | Kategori dipelajari murni selama proses pembelajaran pada data latih. |
| **5. Isolasi Target Keluaran** | Kolom target status Churn tidak pernah dimasukkan ke dalam matriks fitur prediktor. | **PATUH (100%)** | Pemisahan kolom target dari fitur masukan dilakukan secara tegas di awal sebelum pemodelan. |

---

## 6. Bukti Kondisi Sebelum vs Sesudah Transformasi

### A. Perubahan Dimensi dan Representasi Matriks:
* **Dimensi Data Latih Sebelum:** $5.634 \text{ baris} \times 19 \text{ kolom}$ (campuran string dan angka).
* **Dimensi Data Latih Sesudah:** $5.634 \text{ baris} \times \mathbf{30 \text{ kolom}}$ (seluruhnya float numerik murni).
* **Dimensi Data Uji Sesudah:** $1.409 \text{ baris} \times \mathbf{30 \text{ kolom}}$ (seluruhnya float numerik murni).

### B. Bukti Normalisasi Skala Fitur Numerik:
| Fitur Numerik | Sebelum Transformasi (Data Mentah) | Sesudah Transformasi (`StandardScaler`) |
| :--- | :--- | :--- |
| `tenure` | Min: $0\text{ bln}$, Max: $72\text{ bln}$, Mean: $32.37$ | Min: $-1.32$, Max: $+1.61$, Mean: $0.00$, Std: $1.00$ |
| `MonthlyCharges` | Min: $\$18.25$, Max: $\$118.75$, Mean: $\$64.76$ | Min: $-1.55$, Max: $+1.79$, Mean: $0.00$, Std: $1.00$ |
| `TotalCharges` | Min: $\$18.80$, Max: $\$8.684.80$, Mean: $\$2.279.73$ | Min: $-1.00$, Max: $+2.83$, Mean: $0.00$, Std: $1.00$ |

### C. Bukti Kinerja Model Latih Sebelum vs Sesudah Balancing:
| Konfigurasi Pipeline | Akurasi | Recall (Churn) | Presisi | F1-Score | Keterangan Evaluasi |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pipeline Standar (Default Weight)** | 80,70% | 56,15% | 66,04% | 0,6069 | Akurasi tinggi tetapi mengabaikan 43,8% pelanggan churn. |
| **Pipeline Aman + `class_weight='balanced'`** | **73,88%** | **78,34%** | **50,52%** | **0,6143** | **Recall melonjak ke 78,34%** (berhasil menangkap mayoritas pelanggan yang akan kabur). |

---
**Pernyataan:** Seluruh bukti audit dan transformasi ini disusun berdasarkan pengujian empiris kode pada berkas `241730056_Sayyid_Nur_Sabiq_Tugas_P03.ipynb`.
