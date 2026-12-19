### Ringkasan Hasil
- **Perbandingan model:** Gradient Boosting memperoleh mean ROC-AUC 0.8481 ± 0.0110 dan AP 0.6673; baseline ROC-AUC 0.5000. Selisih GB–LR +0.0017 tidak membuktikan keunggulan statistik (`01_nested_cv.csv`).
- **Kapasitas:** threshold terpilih memenuhi kuota pada 3/5 fold; Top-K memenuhi 5/5 fold (`05b_threshold.csv`). Biaya hanya simulasi.
- **Analisis kesalahan:** recall kontrak dua tahun 2.56%; selisih FPR senior +20.50 poin persentase (`06_subgroups.csv`, `07_errors.csv`).
- **Evaluasi historis:** ROC-AUC 0.8430, AP 0.6568 (`04_historical_selected.csv`). Holdout pernah diperiksa; bukan bukti independen.

Naskah Metode dan Hasil lengkap: `article/Draf_Metode_dan_Hasil_Artikel_UAS_P14.docx`, `article/metode.md`, `article/hasil.md`. Matriks klaim dan bukti: `article/klaim_dan_bukti.md`.
