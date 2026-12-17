# 003_visualisasi

**Tugas 13 — Perceptron dan Jaringan Saraf Dasar**  
Mahasiswa: Sayyid Nur Sabiq (241730056) — 5 INF B  
Dataset: Telco Customer Churn  
Acuan: `241730056_Sayyid_Nur_Sabiq_P13_TugasML.ipynb` (versi 55 cell), paket `P13_Ringkas_Run_All.zip`.

## Tujuan

Folder ini berisi lima grafik PNG asli dari eksekusi notebook final untuk mendukung interpretasi pelatihan MLP, diagnosis overfitting, perbandingan model, dan keputusan kelayakan untuk artikel UAS.

## Daftar grafik

| Grafik | Fungsi dan interpretasi | Tabel pendukung |
|---|---|---|
| [01_kurva_training_loss_dan_validation_score_mlp.png](01_kurva_training_loss_dan_validation_score_mlp.png) | Kurva training loss dan validation score untuk lima seed; baca penurunan loss, epoch terbaik, dan penghentian pelatihan. | [01_hasil_mlp_multi_seed.csv](../002_hasil_dan_tabel/01_hasil_mlp_multi_seed.csv) |
| [02_eksperimen_kapasitas_dan_early_stopping.png](02_eksperimen_kapasitas_dan_early_stopping.png) | Perbandingan kapasitas model dan early stopping untuk diagnosis generalisasi. | [02a_eksperimen_kapasitas_terkontrol.csv](../002_hasil_dan_tabel/02a_eksperimen_kapasitas_terkontrol.csv); [02b_eksperimen_early_stopping_terkontrol.csv](../002_hasil_dan_tabel/02b_eksperimen_early_stopping_terkontrol.csv) |
| [03_eksperimen_learning_rate_mlp.png](03_eksperimen_learning_rate_mlp.png) | Pengaruh learning rate terhadap proses pelatihan dan hasil evaluasi. | [02c_eksperimen_learning_rate_terkontrol.csv](../002_hasil_dan_tabel/02c_eksperimen_learning_rate_terkontrol.csv) |
| [04_perbandingan_model_holdout_historis_dan_roc.png](04_perbandingan_model_holdout_historis_dan_roc.png) | Perbandingan hasil pada holdout historis dan kurva ROC; bukti deskriptif pendukung. | [04_evaluasi_holdout_historis_p13.csv](../002_hasil_dan_tabel/04_evaluasi_holdout_historis_p13.csv) |
| [05_stabilitas_antar_seed_dan_waktu_komputasi.png](05_stabilitas_antar_seed_dan_waktu_komputasi.png) | Perbandingan stabilitas antar-seed dan waktu komputasi model. | [03_perbandingan_cv_dan_stabilitas_model.csv](../002_hasil_dan_tabel/03_perbandingan_cv_dan_stabilitas_model.csv); [05c_benchmark_waktu_komputasi_3run.csv](../002_hasil_dan_tabel/05c_benchmark_waktu_komputasi_3run.csv) |

## Catatan interpretasi

- Validation score internal dari MLPClassifier adalah accuracy, sedangkan ROC-AUC CV digunakan untuk evaluasi luar. Keduanya tidak boleh disamakan.
- Kurva dan generalization gap merupakan indikator overfitting, bukan jaminan mutlak bebas overfitting.
- Holdout historis bukan data uji independen baru.
- Benchmark waktu hanya berlaku pada lingkungan eksekusi acuan.

## Reproduksibilitas

Kelima PNG disalin tanpa modifikasi dari paket acuan. Tidak ada grafik baru atau pelatihan ulang. Grafik juga tersedia dalam output notebook dan folder `luaran/`. Pertahankan folder asli tersebut; jika notebook dijalankan kembali, perbarui salinan grafik sesuai hasil eksekusi yang dipilih.
