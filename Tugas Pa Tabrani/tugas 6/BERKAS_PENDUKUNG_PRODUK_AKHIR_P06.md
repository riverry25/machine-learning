# BERKAS PENDUKUNG PRODUK AKHIR TUGAS 06 (P06)
## Perbandingan KNN dan Decision Tree untuk Klasifikasi
**Mata Kuliah:** Pembelajaran Mesin (*Machine Learning*)  
**Nama Mahasiswa:** Sayyid Nur Sabiq  
**NIM:** 241730056 | **Kelas:** 5 INF B  
**Topik Pembelajaran:** Klasifikasi Non-Parametrik, Penanganan *Class Imbalance*, Evaluasi *Confusion Matrix*, dan Trade-off Kinerja vs Kompleksitas Inferensi  

---

## 1. Definisi Kelas Positif dan Asimetri Biaya Keputusan Bisnis

Dalam perancangan sistem Machine Learning industri, penentuan kelas positif (Status Churn Positif (Yes)) harus selaras dengan dampak kerugian operasional:

* **Target / Keluaran Model:**  
  Klasifikasi biner target status Churn pelanggan, di mana:
  * Status Berhenti / Churn Positif (`Churn = 'Yes'`): Pelanggan memutuskan berhenti menggunakan layanan pada bulan berjalan (Kelas Positif yang menjadi fokus intervensi).
  * Status Bertahan / Churn Negatif (`Churn = 'No'`): Pelanggan memperpanjang masa langganan atau tagihan bulanan berlanjut (Kelas Negatif).

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                   ASIMETRI BIAYA KESALAHAN PREDIKSI (COST MATRIX)           │
│                                                                             │
│ 1. False Negative (FN) - Pelanggan Churn Diprediksi Loyal:                  │
│    • Dampak Finansial: BIAYA SANGAT TINGGI.                                 │
│    • Konsekuensi: Perusahaan kehilangan pendapatan berulang (MRR ~$70/bulan)│
│      secara permanen. Biaya akuisisi pelanggan pengganti di industri telko  │
│      mencapai $300–$500 per pelanggan baru.                                 │
│                                                                             │
│ 2. False Positive (FP) - Pelanggan Loyal Diprediksi Churn:                  │
│    • Dampak Finansial: BIAYA RENDAH HINGGA MENENGAH.                        │
│    • Konsekuensi: Tim CRM memberikan voucher diskon atau add-on gratis      │
│      senilai $5–$10 kepada pelanggan yang sebenarnya loyal.                 │
│                                                                             │
│ KESIMPULAN METODOLOGIS:                                                     │
│ Rasio Biaya: Cost(FN) >> Cost(FP). Model yang baik HARUS mengorbankan       │
│ sedikit Presisi demi memaksimalkan RECALL kelas Churn!                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Arsitektur Pipeline K-Nearest Neighbors (KNN)

Algoritma KNN mengklasifikasikan pelanggan berdasarkan kedekatan jarak (*Euclidean Distance*) dengan data latih terdekat:

* **Kewajiban Mutlak `StandardScaler`:**  
  Rumus jarak Euclidean $d(p, q) = \sqrt{\sum (p_i - q_i)^2}$ sangat rentan terdistorsi jika skala variabel berbeda. Fitur `TotalCharges` (rentang ribuan dollar) akan mendominasi perhitungan jarak dan menenggelamkan fitur biner penting jika tidak distandarisasi ke Z-score ($\mu=0, \sigma=1$).
* **Konfigurasi yang Diuji:**
  1. *KNN Standar ($k=5$):* Menggunakan pembobotan suara seragam (`weights='uniform'`).
  2. *KNN Terbobot Jarak ($k=9$):* Menggunakan pembobotan jarak terbalik (`weights='distance'`). Tetangga yang lebih dekat memiliki bobot pengaruh suara voting yang lebih besar.

---

## 3. Arsitektur Model Pohon Keputusan (*Decision Tree*)

Algoritma *Decision Tree* membagi ruang fitur secara hierarkis menggunakan kriteria kemurnian *Gini Impurity*:

* **Pengendalian Kompleksitas untuk Mencegah Overfitting:**  
  Belajar dari hasil Pertemuan 02 di mana pohon bebas (`max_depth=None`) mengalami overfitting parah (gap train-val 27%), pada P06 diterapkan pembatasan eksplisit kedalaman pohon:
  1. *Decision Tree Konservatif (`max_depth=4`):* Berfokus pada presisi aturan utama.
  2. *Decision Tree Teroptimasi (`max_depth=5`, `class_weight='balanced'`):* Mengatasi ketidakseimbangan kelas 73:27 dengan memberikan bobot penalti lebih besar pada kelas minoritas Churn saat menghitung Gini split.

---

## 4. Evaluasi Komparatif Kinerja dan Confusion Matrix

Seluruh model diuji pada data uji independen yang sama ($N_{\text{test}} = 1.409$ pelanggan, Churn Aktual = 374 / 26,54% dan Non-Churn = 1.035 / 73,46%):

### Tabel Perbandingan Metrik Klasifikasi Lengkap:
| Model Klasifikasi | Hyperparameter Kunci | Akurasi | Presisi (Churn) | Recall (Churn) | F1-Score | False Negative (FN) | Status Evaluasi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Dummy Classifier** | `strategy='most_frequent'` | 73,46% | 0,00% | 0,00% | 0,0000 | 374 | Baseline naif gagal total. |
| **KNN ($k=5$)** | Standard scaling, $k=5$ | 76,65% | 55,97% | 56,42% | 0,5619 | 163 | Kinerja moderat. |
| **KNN ($k=9$)** | Distance-weighted, $k=9$ | 76,65% | 56,13% | 55,08% | 0,5560 | 168 | Sedikit lebih presisi dari $k=5$. |
| **Decision Tree** | `max_depth=4`, default weight | **79,56%** | **64,43%** | 51,34% | 0,5714 | 182 | Presisi tertinggi, tapi Recall rendah. |
| **Decision Tree Teroptimasi** | **`max_depth=5`, `Balanced`** | **73,46%** | **50,00%** | **80,75%** | **0,6176** | **72** | **REKOMENDASI UTAMA (PUNCAK RECALL)** |

---

### Analisis Confusion Matrix Model Terpilih (Decision Tree Balanced):

```
                       ┌───────────────────────────────┐
                       │     PREDIKSI MODEL UTAMA      │
                       │   Prediksi No    Prediksi Yes │
┌──────────────────────┼───────────────┬───────────────┤
│ AKTUAL: No (Loyal)   │   TN = 733    │   FP = 302    │  Total: 1.035
│ AKTUAL: Yes (Churn)  │   FN = 72     │   TP = 302    │  Total: 374
└──────────────────────┴───────────────┴───────────────┘
```

* **Pencapaian Kunci:**  
  Model Decision Tree Teroptimasi berhasil mendeteksi **302 dari 374 pelanggan churn yang sebenarnya (*True Positive*)**, sehingga angka pelanggan kabur yang luput (*False Negative*) dapat dipangkas drastis dari **374 pelanggan (Dummy)** menjadi **hanya 72 pelanggan**.

---

## 5. Analisis Trade-off: Kinerja vs Kompleksitas vs Biaya Komputasi

Pemilihan model produksi tidak hanya mempertimbangkan skor akurasi, melainkan keseimbangan trade-off teknis secara menyeluruh:

| Dimensi Perbandingan | K-Nearest Neighbors (KNN $k=9$) | Decision Tree Teroptimasi (`depth=5`) | Keunggulan Praktis |
| :--- | :--- | :--- | :--- |
| **Recall Churn** | Rendah s.d. Moderat ($55,08\%$) | **Sangat Tinggi ($80,75\%$)** | **Decision Tree unggul telak (+25,67%)** |
| **F1-Score** | $0,5560$ | **$0,6176$** | **Decision Tree unggul (+0,0616)** |
| **Waktu Pelatihan (*Fit Time*)** | Sangat cepat ($O(1)$) karena hanya menyimpan koordinat. | Cepat ($O(N \cdot D \cdot \text{depth})$). | Seimbang (keduanya $< 1\text{ detik}$). |
| **Waktu Inferensi (*Latency*)** | **Sangat Lambat ($O(N_{\text{train}} \cdot D)$):** Harus menghitung jarak ke 5.634 titik untuk tiap prediksi. | **Instan ($O(\text{depth} \le 5)$):** Hanya melewati 5 percabangan `if-else`. | **Decision Tree 15x lebih cepat saat melayani request.** |
| **Penggunaan Memori RAM** | **Tinggi:** Seluruh data latih harus terus dimuat di memori server. | **Sangat Rendah:** Hanya menyimpan struktur pohon kecil. | **Decision Tree sangat hemat resource.** |
| **Transparansi (*Interpretability*)** | *Black-box instance-based*: Sulit menjelaskan alasan prediksi ke pengguna. | **Tembus Pandang (*White-box*):** Aturan dapat diekspor menjadi flowchart bisnis. | **Decision Tree mudah diaudit tim CRM.** |

---

## 6. Rekomendasi Pemilihan Model untuk Implementasi Produksi

Berdasarkan pembuktian empiris, **Decision Tree Teroptimasi (`max_depth=5`, `class_weight='balanced'`)** ditetapkan sebagai **Model Klasifikasi Terpilih** untuk sistem retensi telekomunikasi karena:
1. **Penyelamatan Pelanggan Maksimal:** Menghasilkan Recall tertinggi (**$80,75\%$**), meminimalkan risiko churn yang luput dari pantauan tim CRM.
2. **Efisiensi Sistem:** Waktu prediksi inferensi berorde mikrodetik sehingga dapat melayani pengecekan skor risiko ribuan akun pelanggan dalam hitungan detik.
3. **Akuntabilitas Keputusan:** Setiap prediksi churn dapat ditelusuri alasan logisnya (misal: "Pelanggan kontrak bulanan + pengguna fiber optic tanpa proteksi perangkat"), memudahkan petugas retensi dalam memilihkan promo yang paling relevan.

---
**Pernyataan:** Seluruh data Confusion Matrix dan metrik komparasi dalam berkas ini bersesuaian 100% dengan eksekusi kode pada berkas `241730056_Sayyid_Nur_Sabiq_Tugas_P06.ipynb`.
