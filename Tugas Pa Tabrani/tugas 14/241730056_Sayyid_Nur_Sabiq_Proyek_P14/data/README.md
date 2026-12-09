# Panduan Data (`data/`)

Direktori ini memisahkan secara tegas antara **data mentah** dan **artefak metadata hasil pemrosesan**:

- `data/raw/Telco-Customer-Churn.csv`: Dataset mentah *read-only* (`7.043` baris × `21` kolom). Tidak boleh ditimpa atau dimodifikasi oleh proses prapemrosesan.
- `data/processed/data_dictionary.csv`: Kamus data otomatis untuk ke-21 kolom dataset beserta tipe data, peran, jumlah nilai unik, dan jumlah *missing value*.
- `data/processed/split_manifest.json`: Manifest partisi `80/20` *stratified* (`SEED = 42`), sumber data, serta *checksum* `SHA-256` berkas mentah.

## Cara Memperoleh Dataset
Lihat [DATA_PROVENANCE_DAN_LISENSI.md](../DATA_PROVENANCE_DAN_LISENSI.md) di root proyek untuk tautan resmi IBM ICP4D/Kaggle, verifikasi *checksum* `SHA-256`, serta status lisensi yang terverifikasi.
