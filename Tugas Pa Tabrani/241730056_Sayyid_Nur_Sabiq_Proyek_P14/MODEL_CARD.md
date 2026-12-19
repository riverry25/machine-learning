# Model Card — Gradient Boosting
## 1. Tujuan dan ruang lingkup
Model Gradient Boosting versi P14-revisi-group-v1 mengklasifikasikan status historis Churn=Yes pada snapshot IBM. Keluaran berupa skor kelas positif, diikuti aturan skor ≥ 0.26. Tujuan akademik adalah membandingkan metode dan trade-off kesalahan; bukan peramalan kapan pelanggan berhenti. Pemilik akademik: Sayyid Nur Sabiq (241730056). Status: eksperimen penelitian, bukan produksi.

## 2. Data, lisensi, karakteristik dan keterbatasan
Sumber IBM Telco Customer Churn (repositori https://github.com/IBM/telco-customer-churn-on-icp4d); URL CSV dan checksum lengkap terdapat pada DATA_PROVENANCE_DAN_LISENSI.md. Snapshot 7,043 observasi, 19 fitur, satu target biner, satu ID yang dikeluarkan. 1,869 positif (26.54%); 11 TotalCharges missing. 18 grup profil identik mempunyai label konflik. Izin redistribusi CSV belum terverifikasi independen, sehingga CSV tidak dikemas. Data snapshot tidak menyediakan waktu pencatatan relatif terhadap churn; tidak mengizinkan klaim prediksi masa depan.

## 3. Pengguna dan konteks penggunaan
Pengguna langsung adalah mahasiswa, dosen dan peneliti yang memeriksa pipeline, hasil validasi dan batasan. Keputusan yang dibantu hanya pemilihan metode penelitian serta eksplorasi konsekuensi FP/FN dalam simulasi. Masukan harus memiliki skema 19 fitur yang sama; customerID tidak disertakan pada X. Keluaran hanya dibaca bersama threshold, konteks dataset, dan catatan keterbatasan. Pelanggan bukan pengguna langsung, tetapi berpotensi dirugikan jika skor disalahgunakan.

## 4. Model, validasi dan metrik
| Model | ROC-AUC ± SD | AP | F1 | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| Gradient Boosting | 0.8481 ± 0.0110 | 0.6673 | 0.5747 | 49.76% | 68.30% |
| Logistic Regression | 0.8463 ± 0.0111 | 0.6613 | 0.6002 | 55.27% | 65.76% |
| MLP | 0.8423 ± 0.0114 | 0.6574 | 0.5897 | 54.43% | 64.56% |
| Decision Tree | 0.8223 ± 0.0146 | 0.6138 | 0.5595 | 50.54% | 64.05% |
| Dummy | 0.5000 ± 0.0000 | 0.2651 | 0.0000 | 0.00% | 0.00% |

Sumber: 01_nested_cv.csv, mean lima outer fold threshold 0,50. Model dipilih berdasarkan ROC-AUC, bukan holdout. Selisih kecil GB dan LR tidak membuktikan superioritas statistik.

Pipeline: imputasi median dan scaling numerik, imputasi modus dan OHE kategorikal, classifier. Semua fit statistik hanya pada training subset. Group-aware nested CV 5×3; calibration threshold terpisah. Development 5,620, historical holdout 1,409, overlap hash setelah filter nol. Final tuning 4,494, calibration 1,126; parameter learning_rate=0.1, max_depth=3, n_estimators=50.
<!-- pagebreak -->
Diagnosis development: mean gap ROC-AUC 0.0172, F1 0.0219 pada threshold 0,50. Gap kecil tidak membuktikan bebas overfitting; lihat 10_overfit_summary.csv.

## 5. Evaluasi final dan kelompok berisiko dirugikan
| Ukuran | Nilai |
| --- | --- |
| ROC-AUC | 0.8430 |
| Average Precision | 0.6568 |
| F1 | 0.6168 |
| Recall | 79.41% |
| Precision | 50.42% |
| Balanced accuracy | 0.7560 |
| Brier | 0.1368 |
| Log loss | 0.4188 |
| Flag rate | 41.80% |
| Biaya simulasi | USD 15,080 |

Sumber: 04_historical_selected.csv; historical holdout pernah diperiksa. Ini bukan validasi independen.

| Segmen | N | Positif | TP | FN | Recall | FPR |
| --- | --- | --- | --- | --- | --- | --- |
| Contract=Month-to-month | 3088 | 1321 | 1162 | 159 | 87.96% | 54.61% |
| Contract=One year | 1173 | 130 | 12 | 118 | 9.23% | 4.89% |
| Contract=Two year | 1359 | 39 | 1 | 38 | 2.56% | 0.08% |
| Tenure <=24 | 2541 | 1051 | 935 | 116 | 88.96% | 45.77% |
| Tenure >24 | 3079 | 439 | 240 | 199 | 54.67% | 12.69% |
| Senior=1 | 919 | 377 | 329 | 48 | 87.27% | 42.44% |
| Senior=0 | 4701 | 1113 | 846 | 267 | 76.01% | 21.93% |
| Fiber optic | 2480 | 1043 | 927 | 116 | 88.88% | 49.48% |

Sumber: 06_subgroups.csv; OOF development dengan threshold per fold, bukan evaluasi holdout. Kelompok kontrak panjang berisiko tidak terdeteksi; kontrak dua tahun memiliki 38 FN dari 39 positif. Senior berisiko ditandai berlebih, FPR 42.44% versus 21.93% non-senior. Kelompok tenure panjang memiliki recall 54.67%. Subgroup saling tumpang tindih; hasil deskriptif, bukan kausal.

Ablation SeniorCitizen menurunkan gap FPR dari 20.50 ke 18.19 pp namun tidak menghapus disparitas. Keberadaan proxy, prevalensi dan sampel kecil harus dipertimbangkan. Ablation mempertahankan grup 19 fitur awal; overlap profil setelah fitur dihapus belum diaudit. Jangan menyimpulkan fairness hanya dari rata-rata ROC-AUC.
<!-- pagebreak -->
## 6. Batas penggunaan dan kondisi larangan
- Tidak untuk menolak layanan, mengubah tarif, menargetkan perlakuan merugikan, atau keputusan otomatis individual.
- Tidak untuk retensi/win-back prospektif, klaim kausal, prediksi periode atau perusahaan lain tanpa data baru bertimestamp dan validasi independen.
- Jangan menganggap skor mentah sebagai probabilitas terkalibrasi; threshold hanya aturan eksperimen historis.
- Jangan memakai model bila checksum, skema, versi pipeline atau manifest tidak sesuai. Model joblib hanya boleh dimuat dari sumber tepercaya.
- Kuota 40% tidak dijamin fixed threshold pada batch baru; Top-K merupakan alternatif diagnostik, bukan kebijakan final yang diterapkan.

## 7. Risiko etika, bias, privasi dan penyalahgunaan
| Risiko | Bukti/kondisi | Mitigasi yang disarankan |
| --- | --- | --- |
| Bias penandaan senior | Gap FPR 20.50 pp OOF | Audit FPR/recall, review manusia; uji proxy |
| Kesalahan kontrak panjang | 1/39 positif terdeteksi | Uji representasi, weighting dan skor per segmen |
| Leakage waktu | Snapshot tanpa timestamp | Data prospektif bertimestamp dan split kronologis |
| Penggunaan ulang holdout | P11–P13 sudah memeriksa holdout | Bekukan test eksternal sebelum tuning |
| Privasi/redistribusi | Izin CSV belum terverifikasi | Raw data lokal; keluarkan ID, token, dan kredensial |
| Penyalahgunaan skor | Biaya dan kuota hanya asumsi | Batasi penggunaan akademik; dokumentasikan konteks |


Risiko model dan data tidak dapat dihilangkan hanya dengan assertion overlap nol. Tidak ada keputusan produksi atau manfaat finansial nyata yang telah diuji. Semua kasus konkret anonim; jangan mencoba mengidentifikasi pelanggan dari kombinasi atribut.
<!-- pagebreak -->
## 8. Rencana pemantauan dan pembaruan model
Rencana berikut adalah usulan apabila penelitian berlanjut; belum merupakan sistem monitoring aktif. Sebelum deployment apa pun, peroleh data baru berizin dan bertimestamp, definisikan waktu keputusan, dan bekukan test independen. Lakukan audit validitas fitur pada waktu keputusan dan periksa skema sebelum inferensi.

| Pemeriksaan | Frekuensi usulan | Tindakan |
| --- | --- | --- |
| Skema, missing, kategori baru | Setiap batch | Blokir proses jika kolom wajib hilang; investigasi perubahan |
| Distribusi fitur dan skor | Bulanan / setiap batch besar | Bandingkan dengan development; dokumentasikan drift |
| ROC-AUC, AP, Brier | Saat label baru tersedia | Tinjau jika AUC turun >0,03 dari referensi validasi; bukan ambang produksi tervalidasi |
| Recall/FPR per kelompok | Saat label cukup | Laporkan N dan ketidakpastian; review jika kesenjangan memburuk |
| Flag rate dan biaya | Setiap batch simulasi | Jika cap keras, uji kebijakan Top-K di development baru |
| Pembaruan dan audit | Setiap versi | Bekukan data/test baru, dokumentasikan seed, versi, log dan perubahan |


Pemilik penelitian melakukan review, menyimpan versi lama untuk rollback dan meminta verifikasi pembimbing sebelum perubahan ruang lingkup. Hentikan penggunaan bila skema tidak valid, label tidak tersedia untuk evaluasi, performa kelompok memburuk, atau tujuan bergeser menjadi keputusan pelanggan nyata tanpa studi baru.

## Jejak bukti dan provenance
Baca outputs/models/final_model_manifest.json, outputs/environment.json, 01_nested_cv.csv, 04_historical_selected.csv, 05b_threshold.csv, 06_subgroups.csv, 06b_ablation.csv dan 07_errors.csv. Lisensi dan referensi memerlukan verifikasi. Dokumen dihasilkan dari artefak run, bukan klaim validasi tambahan.
