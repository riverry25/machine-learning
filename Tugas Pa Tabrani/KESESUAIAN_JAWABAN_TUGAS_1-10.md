# Kesesuaian Jawaban Tugas 1 - 10 terhadap Instruksi (04_TUGAS_P01 - 04_TUGAS_P10)
**Mahasiswa:** Sayyid Nur Sabiq  
**NIM:** 241730056  
**Kelas:** 5 INF B  
**Mata Kuliah:** Pembelajaran Mesin  

---

### 1. Tugas 01 (P01) — Problem Framing dan Rancangan Proyek ML
**Kesesuaian dengan Instruksi `04_TUGAS_P01`:**
- **Problem Framing Canvas**: Telah diisi lengkap pada dictionary `framing`, membedakan secara tegas antara tujuan bisnis organisasi (menekan angka churn dan menghemat biaya retensi) dengan tujuan prediksi teknis (probabilitas churn per pelanggan).
- **Definisi Unit Analisis & Target**: Dinyatakan secara eksplisit bahwa 1 baris mewakili 1 akun pelanggan aktif pada akhir siklus penagihan bulanan.
- **Baseline Non-ML Empiris**: Memenuhi syarat dengan membuat dan menguji dua baseline nyata: (1) Majority Class (Dummy selalu menebak "No") dan (2) Heuristik Bisnis CRM (Pelanggan dengan Kontrak Bulanan/Month-to-month serta masa berlangganan/tenure kurang dari atau sama dengan 12 bulan), lengkap dengan tabel evaluasi dan confusion matrix empiris.
- **Tabel Risiko & Diagram Alur**: Membahas dampak salah prediksi (False Positive: pemborosan biaya promo retensi; False Negative: kehilangan pelanggan bernilai tinggi tanpa sempat dicegah) serta menghasilkan diagram alur kerja data-ke-keputusan bisnis.

---

### 2. Tugas 02 (P02) — Paradigma Pembelajaran, Representasi Data, dan Baseline
**Kesesuaian dengan Instruksi `04_TUGAS_P02`:**
- **Sumber Data & Lisensi**: Disebutkan dengan transparan (IBM Cognos Analytics / Kaggle Open Dataset).
- **Kamus Data**: Menyajikan tabel kamus data lengkap untuk seluruh 21 variabel (tipe data, peran variabel sebagai fitur/target, dan rentang nilainya).
- **Pemisahan Variabel Fitur dan Target**: Memisahkan 19 variabel fitur layanan dari kolom target status berhenti (Churn) serta membuang nomor ID akun pelanggan (customerID), menghasilkan ukuran data yang tepat: matriks fitur berukuran 7.043 baris x 19 kolom, serta vektor target berukuran 7.043 baris.
- **Pencegahan Kebocoran Data via Stratified Split**: Membagi data 80:20 secara terstratifikasi (stratifikasi berdasarkan proporsi target Churn) agar proporsi pelanggan yang churn (26,54%) tetap seimbang di data latih maupun data validasi.
- **Diagnosis Bias-Variance**: Menghasilkan kurva visual perbandingan evaluasi data latih vs validasi serta diagnosis pola kesalahan di awal pemodelan.

---

### 3. Tugas 03 (P03) — Audit Dataset dan Preprocessing yang Aman
**Kesesuaian dengan Instruksi `04_TUGAS_P03`:**
- **Audit Kualitas Data Mentah**: Menemukan 11 baris data yang berisi spasi kosong pada kolom TotalCharges, mengubahnya menjadi format angka, dan mengisi nilai kosong tersebut dengan nilai tengah (median).
- **Pipeline Preprocessing Aman**: Menggunakan ColumnTransformer yang memisahkan imputasi median untuk 4 fitur numerik dan pengkodean OneHotEncoder untuk 15 fitur kategori di dalam satu kesatuan Scikit-Learn Pipeline.
- **Checklist Anti-Kebocoran Data (Leakage)**: Menyertakan tabel checklist 5 poin kepatuhan isolasi data (fitur hanya dipelajari dari data latih dan sama sekali tidak menyentuh data uji).
- **Bukti Transformasi**: Menampilkan perubahan dimensi data (dari 5.634 baris x 19 kolom bertransformasi menjadi 5.634 baris x 30 kolom fitur hasil encoding) serta visualisasi grafik sebaran data sebelum vs sesudah pembersihan.

---

### 4. Tugas 04 (P04) — Regresi Linear, Regularisasi, dan Analisis Residual
**Kesesuaian dengan Instruksi `04_TUGAS_P04`:**
- **Kasus Regresi**: Memprediksi nilai tagihan kontinu pada variabel MonthlyCharges (Tagihan Bulanan Pelanggan).
- **Baseline Regresi**: Dibuat menggunakan DummyRegressor (strategi rata-rata) sebagai patokan pembanding kinerja terendah.
- **Eksperimen Regularisasi**: Mengimplementasikan Linear Regression biasa, Ridge Regression (parameter alpha = 1.0), dan Lasso Regression (parameter alpha = 0.1) yang digabungkan dengan standarisasi data StandardScaler.
- **Analisis Residual & Visualisasi**: Menghasilkan grafik tebaran data aktual vs prediksi serta kurva sisaan (residual) untuk membuktikan bahwa galat menyebar secara acak di sekitar angka nol (memenuhi asumsi homoskedastisitas).
- **Interpretasi Koefisien yang Hati-hati**: Menganalisis 10 koefisien fitur yang paling berpengaruh (seperti layanan Fiber Optic dan Streaming TV) dengan penegasan metodologis bahwa koefisien linear menunjukkan korelasi statistik, bukan hubungan sebab-akibat langsung.

---

### 5. Tugas 05 (P05) — Evaluasi Regresi dan Analisis Galat per Segmen
**Kesesuaian dengan Instruksi `04_TUGAS_P05`:**
- **Tabel Evaluasi Multi-Metrik**: Melaporkan nilai metrik MAE (rata-rata kesalahan absolut), RMSE (akar kuadrat rata-rata kesalahan), dan R-squared (R²) secara empiris.
- **Analisis Galat per Sub-Kelompok**: Mengurai performa galat ke berbagai segmen pelanggan (kategori Warga Senior vs Non-Senior, jenis layanan internet, dan jenis kontrak), untuk melihat kelompok mana yang prediksinya paling melenceng.
- **Visualisasi Galat per Segmen**: Menyertakan grafik boxplot sebaran residual per kategori pelanggan.
- **Interpretasi Dampak Operasional**: Menjelaskan risiko bisnis jika model salah memprediksi tagihan, seperti potensi keluhan pelanggan dan lonjakan tiket bantuan di layanan pelanggan (customer care).

---

### 6. Tugas 06 (P06) — Perbandingan KNN dan Decision Tree untuk Klasifikasi
**Kesesuaian dengan Instruksi `04_TUGAS_P06`:**
- **Baseline Klasifikasi**: Menggunakan DummyClassifier (strategi kelas terbanyak dan proporsional).
- **Eksperimen Model Non-Parametrik**: Membandingkan model K-Nearest Neighbors (dengan variasi tetangga k = 5, 11, dan 21) melawan Decision Tree (dengan pembatasan kedalaman pohon max_depth = 3 dan 5 agar pohon tidak terlalu rumit dan tidak overfitting).
- **Metrik Lengkap Data Tidak Seimbang**: Menghitung Akurasi, Presisi, Recall, F1-Score, dan ROC-AUC pada data uji terkunci (sebanyak 1.409 pelanggan).
- **Visualisasi Struktur Model**: Menggambar bagan pohon keputusan (plot_tree) dan matriks konfusi, memperlihatkan aturan percabangan transparan yang diawali oleh jenis kontrak dan masa berlangganan pelanggan.

---

### 7. Tugas 07 (P07) — Segmentasi dengan K-Means dan Profil Cluster
**Kesesuaian dengan Instruksi `04_TUGAS_P07`:**
- **Pemilihan Fitur Operasional**: Memilih 3 fitur perilaku yang memiliki nilai bisnis nyata (lama berlangganan/tenure, tagihan bulanan/MonthlyCharges, dan total akumulasi tagihan/TotalCharges) yang distandardisasi dengan StandardScaler.
- **Pemilihan Nilai k Berbasis Bukti Objektif**: Menguji jumlah klaster dari k = 2 sampai k = 6 menggunakan grafik metode siku (Elbow Method) dan skor Silhouette, lalu memilih k = 3 berdasarkan titik optimal dan kemudahan eksekusi promosi.
- **Uji Stabilitas Klaster**: Menghitung skor Adjusted Rand Index (ARI) antara dua percobaan awal acak yang berbeda, memperoleh nilai 0,9991 (mendekati 1,0 yang membuktikan klaster sangat stabil dan bukan karena faktor kebetulan).
- **Profil Karakteristik Klaster pada Skala Asli**: Mengembalikan angka-angka hasil klaster ke satuan aslinya (Rupiah/Dolar dan Bulan) untuk membentuk profil pelanggan yang jelas: Klaster Pelanggan Baru Berisiko, Klaster Pelanggan Loyal Bernilai Tinggi, dan Klaster Pelanggan Hemat Layanan Dasar.

---

### 8. Tugas 08 (P08 / UTS) — Audit Alur Kerja Pembelajaran Mesin
**Kesesuaian dengan Instruksi `04_TUGAS_P08`:**
- **Integritas Alur Kerja Menyeluruh**: Mengintegrasikan materi dari Pertemuan 1 sampai 7 secara utuh. Data uji (20% atau sebanyak 1.409 data) benar-benar dikunci (lockbox) dan tidak pernah diikutsertakan selama proses pelatihan model.
- **Seleksi Model via 5-Fold Stratified Cross-Validation**: Menguji Logistic Regression, Decision Tree, dan baseline pada data pelatihan menggunakan metrik F1-score dan ROC-AUC.
- **Evaluasi Akhir Satu Kali**: Model terbaik (Logistic Regression dengan pembobotan kelas seimbang) diuji ke data uji terkunci hanya satu kali di tahap akhir.
- **Visualisasi Kurva ROC & Matriks Konfusi**: Menampilkan kurva ROC (skor AUC = 0,844) dan matriks konfusi data uji, dilengkapi perhitungan dampak finansial retensi dan analisis audit pencegahan bias terhadap kelompok rentan.

---

### 9. Tugas 09 (P09) — PCA, Variansi Terjelaskan, dan Dampaknya pada Model
**Kesesuaian dengan Instruksi `04_TUGAS_P09`:**
- **Standarisasi dan PCA di dalam Pipeline**: Penskalaan dan reduksi dimensi fitur diintegrasikan ke dalam Pipeline sehingga murni hanya dipelajari dari data latih.
- **Grafik Variansi dan Jumlah Komponen Terpilih**: Menampilkan grafik kontribusi variansi (Scree Plot) dan kurva variansi kumulatif. Memilih target variansi 90% yang sukses memadatkan 30 fitur menjadi 15 komponen utama saja (penghematan dimensi 50%) dengan mempertahankan 91,82% informasi asli data.
- **Analisis Bobot Loading Komponen**: Menghitung dan mengurutkan fitur-fitur yang paling mendominasi pembentukan komponen utama 1, 2, dan 3 (seperti Total Tagihan, Masa Berlangganan, dan Paket Internet).
- **Komparasi Model & Trade-Off**: Membandingkan model klasifikasi tanpa PCA (skor F1 = 0,6134) melawan model dengan PCA (skor F1 = 0,6067), disertai analisis pertimbangan bisnis antara kecepatan komputasi melawan hilangnya kemudahan membaca arti fitur secara langsung bagi manajemen.

---

### 10. Tugas 10 (P10) — Strategi Validasi dan Diagnosis Generalisasi
**Kesesuaian dengan Instruksi `04_TUGAS_P10`:**
- **Analisis Struktur Data & Pemilihan Splitter**: Menganalisis sifat data tabel independen dengan proporsi target yang tidak seimbang (26,54% churn). Memberikan alasan kuat mengapa memilih teknik StratifiedKFold (5 lipatan/folds) dan tidak memakai GroupKFold atau TimeSeriesSplit karena ketiadaan keterikatan kelompok atau urutan waktu.
- **Pelaporan Skor Lengkap Tiap Lipatan**: Menyajikan tabel skor lengkap per fold (Lipatan 1 sampai Lipatan 5) beserta nilai rata-rata dan deviasi standarnya (rata-rata skor F1 sebesar 0,6134 dengan simpangan baku sangat kecil ± 0,012), membuktikan model sangat stabil dan konsisten di berbagai potongan data.
- **Kurva Pembelajaran (Learning Curve) & Diagnosis Bias-Variance**: Menghasilkan grafik performa model dengan variasi ukuran data latih (dari 20% hingga 100%). Selisih yang rapat antara kurva latih dan kurva validasi membuktikan bahwa model terbebas dari masalah overfitting akut (varians rendah).
- **Aturan Pengujian Final**: Evaluasi akhir dilakukan satu kali secara independen pada data uji yang dikunci (sebanyak 1.409 baris data).
