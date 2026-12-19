# Audit sinkronisasi P14
- Data: 5620 development, 1409 historical holdout, 14 baris development dikeluarkan; audit outer group overlap 0.
- Pipeline final: Gradient Boosting, threshold 0.26; historical holdout tidak independen.
- Perbandingan 5 model, 5 outer fold, 3 inner fold; empat kebijakan.
- Warning konvergensi outer: 185 (tidak disembunyikan).
- Seluruh dokumen dan log dihasilkan dari CSV revisi; tabel lama, model lama, raw CSV dan materi dosen dikeluarkan dari ZIP.
- Pemeriksaan sinkronisasi menggunakan unit test dan verifikasi metrik agregat. Bukan bukti test independen atau audit lisensi.
