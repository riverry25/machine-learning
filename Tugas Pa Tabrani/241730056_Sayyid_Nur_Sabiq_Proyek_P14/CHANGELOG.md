## Penyelarasan tampilan terakhir — 17 Desember 2026
- Template terbaru `(4).ipynb`: 18 sel Markdown instruksi asli dipertahankan verbatim dan terurut. Pengantar, tujuan, skenario, langkah, bukti dan rubrik tidak diberi jawaban administratif berulang. Notebook kini 50 sel, 14 sel kode dengan urutan yang sama.
- Semua kode komputasi dan output numerik dari run sebelumnya dipertahankan; satu perubahan kode hanya judul tampilan kesimpulan (nomor yang keliru). Ringkasan model card ditempatkan pada bagian 11, peta visual pada bagian 12. Tampilan kode dapat dilipat pada klien Jupyter yang mendukung metadata ini.
- Tidak dilakukan training/Run All baru untuk revisi tata letak; execution count dan hasil tersimpan berasal dari pengujian sebelumnya. Perubahan judul juga diterapkan pada keluaran Markdown tersimpan.

# Changelog
## P14 revisi tersinkron
- Nested StratifiedGroupKFold dan audit profil disjoint; model final dikunci sebelum satu evaluasi historis.
- Output revisi menggantikan tabel, grafik, model, dan konfigurasi lama.
- Sumber kode sel diekspor; runner clean-kernel dan verifikasi artefak ditambahkan.
- Dokumentasi, artikel, kamus data, log, manifest, dan requirements disinkronkan.
- Data mentah, materi dosen, model lama, dan cache tidak dikemas.
- Tidak mengklaim test independen baru; tidak mengubah file asli Drive.

## Versi luaran mendalam
- Tambahan narasi metodologi, alasan model, formula metrik, perhitungan ilustratif dan peta bukti pada notebook (kode training tidak berubah).
- README mendalam, model card delapan aspek, laporan sembilan visualisasi dan analisis kesalahan, draf akademik Metode/Hasil dalam DOCX dan Markdown.
- Sinkronisasi otomatis DOCX dari output aktual; `python -m src.refresh_documentation` tanpa retraining.
- Matriks kepatuhan P14 dan verifikasi dokumen. Tidak ada klaim test independen baru.

## Revisi akhir — 12 Desember 2026
- Menambahkan evaluasi AUC tuning/calibration/validation dan F1 tuning/validation untuk semua 25 fold-model, serta grafik generalization gap.
- Tidak mengubah split, grid, estimator, aturan pemilihan, atau threshold.
- Dokumentasi akademik, model card, artikel, dan laporan visual disinkronkan dari tabel diagnosis. README tetap berorientasi pembaca dosen, panduan teknis di docs/reproducibility.md.
- Manifest mencatat durasi dan warning final fit pada run baru; status pengujian tercatat di docs/verification_report.md.

## 17 Desember 2026 — revisi penyelarasan instruksi P14
- Mengembalikan 18 sel Markdown instruksi asli tanpa mengubah satu kalimat atau rubrik, dengan jawaban di sela-selanya.
- Rekonsiliasi metodologi P01–P13, riwayat holdout dan bukti P13; tugas terdahulu tidak diubah.
- Memperluas evidence chain dari 6 menjadi 11 klaim dan mencatat sumber resmi untuk referensi/lisensi code pattern.
- Algoritma, ruang pencarian, seed, group split dan aturan threshold tidak diubah. Lihat laporan verifikasi untuk pengujian aktual.


## Penyempurnaan penyajian akademik P14
- Ringkasan pipeline dan kandidat tuning berbentuk tabel; panduan menjalankan proyek berbentuk langkah terurut.
- Naskah Metode dan Hasil diperkuat dengan analisis deskriptif berpasangan, justifikasi metodologis, caption tabel dan gambar, serta dua referensi metode terverifikasi.
- Tidak ada perubahan hasil eksperimen; dua sel tampilan dieksekusi terarah. Uji konsistensi dan keutuhan instruksi lulus.

## Penyelarasan dengan hasil Colab
- Menggunakan artefak asli Colab yang diserahkan mahasiswa; dokumentasi dan konfigurasi disinkronkan tanpa training ulang. Struktur folder dan teks instruksi tetap.
