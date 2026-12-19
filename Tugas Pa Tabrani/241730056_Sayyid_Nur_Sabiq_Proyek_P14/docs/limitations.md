# Keterbatasan dan risiko
- Holdout pernah diperiksa P11–P13. Evaluasi historis bukan blind test; test baru berizin dan bertimestamp dibutuhkan sebelum klaim independen.
- Snapshot tanpa timestamp tidak mendukung prediksi churn prospektif. Profil identik bukan bukti individu sama; konflik label menunjukkan fitur terbatas.
- Group-aware split mengurangi risiko overlap, tidak menyingkirkan seluruh bias. Perubahan split membuat skor sebelum/sesudah tidak sebanding secara terkontrol.
- MLP mencapai batas iterasi pada sejumlah fit; warning dilaporkan. Tidak ada klaim konvergensi.
- Hasil subgroup kecil, estimasi Wilson deskriptif, fitur proxy mungkin berpengaruh.
- Biaya/kuota adalah asumsi simulasi, bukan ROI atau hasil perusahaan nyata; Top-K dapat menandai skor rendah.
- Redistribusi CSV belum terverifikasi. Jangan gunakan model untuk keputusan otomatis atau merugikan pelanggan.
- Lihat model card dan artikel untuk angka hasil run terkini.

Diagnosis generalisasi pada fold yang tersedia tidak menunjukkan penurunan ekstrem, tetapi tidak membuktikan model bebas overfitting. Skor training in-sample dapat optimistis; variasi antar-fold saling berkorelasi.

Audit 17 Desember: P02, P03, P06, P08, P09, P10 menggunakan skema split klasifikasi 80/20 stratified seed 42; kesamaan persis anggota split bergantung pada urutan/isi CSV yang identik dan belum diverifikasi setiap salinan. P11–P13 terkonfirmasi menggunakan historical holdout.
