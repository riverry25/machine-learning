# Matriks kepatuhan tugas Pertemuan 14

Matriks ini membedakan keberadaan bukti dari status pengujian. Mengacu pada instruksi Google Classroom dan notebook asesmen P14. Revisi akhir mempertahankan protokol P14-revisi-group-v1 dan menambahkan diagnosis generalisasi AUC/F1 pada setiap fold. Status eksekusi aktual tercatat di verification_report.md. Semua klaim numerik merujuk output yang sama.

| No. | Instruksi | Bukti yang dapat diperiksa | Status dan batas |
|---:|---|---|---|
| 1 | Tujuan, unit analisis, fitur, target, pengguna, keputusan | Notebook instruksi 2 dan 8; article/metode.md §2.1–2.3 | Tersedia; klasifikasi historis, bukan prediksi prospektif |
| 2 | Struktur folder konsisten | README.md; struktur data, notebooks, src, outputs, article, docs | Tersedia |
| 3 | Petunjuk data tanpa membagikan data pribadi/ilegal | DATA_PROVENANCE_DAN_LISENSI.md; data/raw/README.md | CSV tidak dikemas; izin redistribusi belum diverifikasi |
| 4 | Preprocessing dan pemodelan di pipeline | Notebook instruksi 10; src/experiment.py; tests/test_protocol.py | Statistik dipelajari pada training |
| 5 | Seed dan versi pustaka | experiment_config.json; outputs/environment.json; requirements.txt | Versi run tersimpan; python-docx untuk dokumen, bukan training |
| 6 | Baseline + minimal dua model secara adil | 01_nested_cv.csv, 02_outer_folds.csv, 00_split_audit.csv | Baseline + 4; 5 outer/3 inner; grup terpisah |
| 7 | Tabel perbandingan | 01_nested_cv.csv; artikel dan laporan visual | Mean, SD, AP, F1, recall, precision, Brier, log loss, durasi |
| 8 | Minimal tiga error atau segmen | 07_errors.csv; 06_subgroups.csv; laporan analisis | 3 kasus anonim, 8 segmen; hipotesis bukan sebab terbukti |
| 9 | Hasil negatif dan pelajaran | Notebook instruksi 11–13; article/hasil.md | MLP warning, LR lebih baik F1, cap terlampaui, segmen rendah |
| 10 | Klaim terhubung bukti | article/klaim_dan_bukti.md; evidence_chain.csv; laporan visual | Jejak klaim dengan sumber partisi; tiga rekomendasi berbukti; diagnosis pada 10_overfit_summary.csv |
| 11 | README reproduksi | README.md; docs/reproducibility.md | Petunjuk Windows/Linux/Colab; clean install dan unduhan dicoba tetapi terhalang jaringan/indeks paket; lihat laporan verifikasi |
| 12 | Requirements | requirements.txt; environment.yml | Versi training dan dokumen dicatat |
| 13 | Model card | MODEL_CARD.md; docs/Model_Card_P14.docx | 8 komponen; batas penggunaan dan monitoring usulan |
| 14 | Draf Metode dan Hasil UAS | article/Draf_Metode_dan_Hasil_Artikel_UAS_P14.docx; metode.md; hasil.md | Draf akademik, bukan artikel lengkap; format jurnal belum ditentukan |

## Instruksi internal tambahan
- Test final satu kali: satu model terkunci dievaluasi pada historical holdout per run. Namun partisi tersebut pernah diperiksa P11–P13. Syarat test independen baru tidak dapat diklaim terpenuhi.
- Kesimpulan 250–400 kata: sumber dinamis di notebook dan outputs/docs/kesimpulan.md; diperiksa oleh verify_artifacts.
- Judul, label, sumber, interpretasi, batasan: tersedia di notebook dan laporan visualisasi.
- Identitas, sumber, adaptasi kode, referensi, penggunaan AI: tercantum di notebook dan artikel. Identitas publikasi utama dan lisensi code pattern IBM telah diperiksa; lisensi khusus CSV belum dipastikan. Mahasiswa harus memeriksa atribusi.
- Nama notebook dan ZIP mengikuti pola dosen. Tidak memasukkan modul/PPT dosen, dataset mentah, cache, atau kredensial.

## Checklist verifikasi akhir mahasiswa
- [ ] Instal requirements pada environment baru; periksa pip check.
- [ ] Peroleh data resmi dan verifikasi checksum.
- [ ] Restart Kernel & Run All atau jalankan python -m src.run_end_to_end.
- [ ] Jalankan python -m src.verify_artifacts dan python -m pytest -q.
- [ ] Periksa dokumen Word terbaru dan konsistensi angka, atribusi dan lisensi.
- [ ] Pahami seluruh kode dan pembahasan, termasuk keterbatasan holdout.
- [ ] Kemas dengan python -m scripts.package_submission dan periksa ZIP.

## Integritas instruksi
18 sel Markdown instruksi asli (pembuka dan 17 bagian) dipertahankan verbatim, dengan urutan asli. Hash sumber tercatat pada instruksi_asli_manifest.json; unit test memeriksa seluruh hash. Kode starter diganti implementasi sesuai izin bagian 9.
