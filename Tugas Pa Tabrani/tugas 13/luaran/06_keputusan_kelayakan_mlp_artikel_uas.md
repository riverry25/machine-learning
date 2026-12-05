# Keputusan Kelayakan MLPClassifier untuk Artikel UAS
**Mahasiswa:** Sayyid Nur Sabiq (NIM: 241730056) | **Kelas:** 5 INF B  
**Dataset:** `Telco-Customer-Churn.csv` ($N = 7.043$: `X_dev` $= 5.634$, Holdout Historis `X_test_final` $= 1.409$)

## Ringkasan Bukti Empiris & Keputusan

Pada eksperimen Pertemuan 13, `MLPClassifier` satu *hidden layer* (`32` neuron, `relu`, `adam`, `alpha = 0,001`, `lr = 0,001`, `batch_size = 64`, `early_stopping = True`, `validation_fraction = 0,15`, `n_iter_no_change = 15`, total **`1025` parameter** dari `30` fitur pasca-preprocessing) dievaluasi di dalam `Pipeline` anti-leakage pada 5-fold Stratified CV `X_dev` lintas 5 *random seed* (`[42, 7, 123, 2024, 2026]`). MLP mencatat rata-rata **CV Validation ROC-AUC = 0,8431** (`Std` antar-seed `0,00204`, `Gap = 0,0112`), sedikit di bawah `LogisticRegression` (**0,8461**, `Std = 0,00000`, median benchmark CV `0,45 dtk`) dan `GradientBoosting` P12 (**0,8495**, median benchmark CV `1,86 dtk`), serta di atas `DecisionTree (depth=5)` (**0,8293**; MLP median benchmark CV `3,21 dtk`).

Pada Holdout Historis `X_test_final` (`SEED = 42`, pernah dilihat di P11–P12 dan dipakai untuk perbandingan performa serta analisis sensitivitas *seed*, bukan untuk *tuning* atau seleksi model), MLP meraih **ROC-AUC = 0,8442**, **PR-AUC = 0,6385**, dan biaya kesalahan **$16.660** pada `t = 0,30`, sementara uji *bootstrap* 3.000 ulangan menunjukkan seluruh selisihnya terhadap `LogisticRegression` dan `GradientBoosting` P12 menyeberangi nol, ditambah **`123` dari `1409` akun (`8,73%`)** berubah keputusan antar-5-*seed*.

**Keputusan untuk Artikel UAS:** **MLP TIDAK dijadikan model utama** artikel UAS dan cukup diposisikan sebagai **model pembanding/uji ablasi *neural network***. Model utama artikel UAS tetap **`GradientBoostingClassifier` (P12)** dan **`LogisticRegression` (P11)** karena keduanya lebih hemat biaya, lebih cepat, dan jauh lebih mudah dijelaskan kepada tim CRM.
