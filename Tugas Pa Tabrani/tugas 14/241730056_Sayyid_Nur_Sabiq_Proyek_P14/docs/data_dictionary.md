# Kamus Data (*Data Dictionary*) — Telco Customer Churn

Dataset mentah (`data/raw/Telco-Customer-Churn.csv`) memiliki `7.043` baris dan `21` kolom (daftar otomatis lengkap tersimpan di [data_dictionary.csv](../data/processed/data_dictionary.csv)):

| Kolom | Tipe | Peran | Keterangan |
|---|---|---|---|
| `customerID` | Teks | Identifier | ID unik pelanggan; **dibuang sebelum pemodelan**. |
| `gender` | Kategorikal | Fitur | Jenis kelamin (`Female`, `Male`). |
| `SeniorCitizen` | Numerik (0/1) | Fitur | Status warga senior (`1 = Ya`, `0 = Tidak`). |
| `Partner` | Kategorikal | Fitur | Memiliki pasangan (`Yes`, `No`). |
| `Dependents` | Kategorikal | Fitur | Memiliki tanggungan (`Yes`, `No`). |
| `tenure` | Numerik | Fitur | Lama berlangganan dalam bulan (`0–72`). |
| `PhoneService` | Kategorikal | Fitur | Layanan telepon (`Yes`, `No`). |
| `MultipleLines` | Kategorikal | Fitur | Saluran ganda (`Yes`, `No`, `No phone service`). |
| `InternetService` | Kategorikal | Fitur | Jenis internet (`DSL`, `Fiber optic`, `No`). |
| `OnlineSecurity` | Kategorikal | Fitur | Keamanan daring. |
| `OnlineBackup` | Kategorikal | Fitur | Pencadangan daring. |
| `DeviceProtection` | Kategorikal | Fitur | Perlindungan perangkat. |
| `TechSupport` | Kategorikal | Fitur | Dukungan teknis. |
| `StreamingTV` | Kategorikal | Fitur | Layanan TV streaming. |
| `StreamingMovies` | Kategorikal | Fitur | Layanan film streaming. |
| `Contract` | Kategorikal | Fitur | Jenis kontrak (`Month-to-month`, `One year`, `Two year`). |
| `PaperlessBilling` | Kategorikal | Fitur | Tagihan tanpa kertas (`Yes`, `No`). |
| `PaymentMethod` | Kategorikal | Fitur | Metode pembayaran (`Electronic check`, dll.). |
| `MonthlyCharges` | Numerik | Fitur | Biaya tagihan bulanan (USD). |
| `TotalCharges` | Numerik | Fitur | Total akumulasi tagihan; terdapat **11 nilai kosong (`tenure=0`)** yang dikonversi menjadi `NaN` lalu diimputasi di dalam `Pipeline`. |
| `Churn` | Biner | Target | Status *churn* pada *snapshot* (`Yes = 1` sebanyak `1.869`, `No = 0` sebanyak `5.174`). |
