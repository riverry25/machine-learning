"""Generate expanded, traceable academic deliverables from current run's CSVs.
No training is performed here. The canonical notebook remains the experiment source.
"""
from pathlib import Path
import json, os, re
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

def generate(root, article_only=False):
    root=Path(root); t=root/'outputs/tables'; read=lambda n:pd.read_csv(t/(n+'.csv'))
    s=read('01_nested_cv'); best=s.iloc[0]; lr=s[s.Model=='Logistic Regression'].iloc[0]; mlp=s[s.Model=='MLP'].iloc[0]; h=read('04_historical_selected').iloc[0]; sub=read('06_subgroups'); sg=sub.set_index('Segment'); ab=read('06b_ablation'); errs=read('07_errors'); ops=read('05b_threshold'); ops=ops[ops.Model==best.Model].set_index('Policy'); q=read('00_quality').set_index('Pemeriksaan').Nilai; p=read('00_partitions'); pp=p.set_index('Partisi'); split=read('00_split_audit'); imp=read('03_imputation'); m=json.loads((root/'outputs/models/final_model_manifest.json').read_text()); env=json.loads((root/'outputs/environment.json').read_text()); dev=int(pp.loc['Development revisi','N']); hist=int(pp.loc['Historical holdout','N']); pos=int(pp.loc['Development revisi','Positif']); two=sg.loc['Contract=Two year']; month=sg.loc['Contract=Month-to-month']; senior=sg.loc['Senior=1']; non=sg.loc['Senior=0']; short=sg.loc['Tenure <=24']; long=sg.loc['Tenure >24']; gap=senior.FPR-non.FPR; a0,a1=ab.iloc[0],ab.iloc[1]; default=ops.loc['Default 0.50']; chosen=ops.loc['Selected']; top=ops.loc['Top-K 40%']; hist0=ops.loc['Historical 0.30']; pct=lambda x:f'{x*100:.2f}%'; num=lambda x:f'{int(x):,}'; dec=lambda x:f'{x:.4f}'
    def mdtable(headers, rows):
        return '| '+' | '.join(map(str,headers))+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in rows)+'\n'
    def tbl(df,cols): return mdtable(cols,[[f'{v:.4f}' if isinstance(v,float) else v for v in r] for r in df[cols].itertuples(index=False,name=None)])
    def write(path,text): (root/path).write_text(text.strip()+'\n',encoding='utf-8')
    def fig(file,caption,base='..'): return f'![{caption}]({base}/outputs/figures/{file})\n\n*{caption}*\n'
    main=mdtable(['Model','ROC-AUC ± SD','AP','F1','Recall','Precision'],[[r.Model,f'{r.ROC_AUC:.4f} ± {r.ROC_AUC_SD:.4f}',dec(r.AP),dec(r.F1),pct(r.Recall),pct(r.Precision)] for _,r in s.iterrows()])
    comp=mdtable(['Model','Balanced acc.','Brier','Log loss','Detik/fold','Warning'],[[r.Model,dec(r.Balanced_Acc),dec(r.Brier),dec(r.LogLoss),f'{r.Mean_seconds:.2f}',int(r['Convergence warnings'])] for _,r in s.iterrows()])
    costs=mdtable(['Kebijakan','Biaya USD*','Recall','Precision','Flag mean','Fold patuh'],[[i,num(r.Cost_USD),pct(r.Mean_Recall),pct(r.Mean_Precision),pct(r.Mean_Flag),f'{int(r.Folds_within_cap)}/5'] for i,r in ops.iterrows()])
    groups=mdtable(['Segmen','N','Positif','TP','FN','Recall','FPR'],[[r.Segment,int(r.N),int(r.Positive),int(r.TP),int(r.FN),pct(r.Recall),pct(r.FPR)] for _,r in sub.iterrows()])
    hist_table=mdtable(['Ukuran','Nilai'],[['ROC-AUC',dec(h.ROC_AUC)],['Average Precision',dec(h.AP)],['F1',dec(h.F1)],['Recall',pct(h.Recall)],['Precision',pct(h.Precision)],['Balanced accuracy',dec(h.Balanced_Acc)],['Brier',dec(h.Brier)],['Log loss',dec(h.LogLoss)],['Flag rate',pct(h.Flag_rate)],['Biaya simulasi',f'USD {num(h.Cost_USD)}']])
    cm=mdtable(['Aktual / Prediksi','No churn','Churn'],[['No churn',int(h.TN),int(h.FP)],['Churn',int(h.FN),int(h.TP)]])
    abl=mdtable(['Fitur','ROC-AUC','AP','FPR senior','FPR non-senior','Gap'],[[r.Kebijakan,dec(r.ROC_AUC),dec(r.AP),pct(r.FPR_senior),pct(r.FPR_non_senior),f'{r.FPR_gap*100:.2f} pp'] for _,r in ab.iterrows()])
    ecase='\n\n'.join(f'### {r.Kasus} — outer fold {r.Fold}\nAktual {r.Aktual}, prediksi {r.Prediksi}; skor {r.Skor:.5f}, threshold {r.Threshold:.2f}. Bukti: {r.Bukti}. Hipotesis: {r["Hipotesis penyebab"]}. Kategori masalah: {r.Kategori}. Rencana pengujian: {r["Usulan uji"]}. Hipotesis tersebut belum merupakan penyebab yang terbukti.' for _,r in errs.iterrows())
    source='Sumber seluruh angka: outputs/tables/ pada run P14-revisi-group-v1, kecuali bila disebutkan lain. Hasil tidak berasal dari test independen.'
    method=f'''# 2. Metode Penelitian
## 2.1 Desain, tujuan dan ruang lingkup
Penelitian ini menggunakan desain eksperimen komparatif terawasi untuk menguji apakah 19 atribut pelanggan pada snapshot IBM Telco Customer Churn dapat membedakan label historis Churn (Yes/No). Unit analisis adalah satu baris pelanggan pada snapshot. Keluaran berupa skor kelas positif dan keputusan biner berdasarkan aturan yang dibekukan. Pengguna yang dituju adalah mahasiswa, dosen dan peneliti untuk menilai pilihan algoritma dan konsekuensi kesalahan dalam simulasi akademik. Penelitian tidak mengestimasi waktu churn mendatang karena tanggal pencatatan fitur terhadap peristiwa churn tidak tersedia. Kesalahan false negative (FN) berarti status positif terlewat, sedangkan false positive (FP) berarti status negatif keliru ditandai.

Pertanyaan penelitian diarahkan pada tiga aspek: (1) daya diskriminasi model dibanding baseline mayoritas; (2) perubahan kinerja dan biaya simulasi ketika ambang keputusan serta kapasitas diperhitungkan; dan (3) kestabilan model serta pola kesalahan antarkelompok. Kriteria utama ditetapkan pada ROC-AUC, sedangkan metrik klasifikasi, efisiensi dan risiko segmen dipakai untuk menilai konsekuensi pemilihan. Penelitian ini tidak menguji efek kausal intervensi retensi.

## 2.2 Sumber, karakteristik dan audit data
Dataset berasal dari repositori contoh IBM [1]. Snapshot berisi {num(q['Baris'])} baris dan {int(q['Kolom'])} kolom, termasuk customerID dan Churn. Sebanyak {num(q['Positif'])} baris berlabel positif ({pct(q['Positif']/q['Baris'])}). Identifier tidak digunakan untuk prediksi maupun diekspor. Data diakses melalui petunjuk resmi pada DATA_PROVENANCE_DAN_LISENSI.md; SHA-256 kanonis diverifikasi setelah normalisasi CRLF ke LF. Izin redistribusi CSV belum diverifikasi secara independen, sehingga data mentah tidak disertakan dalam arsip.

{tbl(read('00_quality'),['Pemeriksaan','Nilai'])}
Sumber: 00_quality.csv, seluruh snapshot. Duplikasi fitur merupakan jumlah baris tambahan setelah pengelompokan profil, bukan bukti pelanggan yang sama. {int(q['Grup konflik'])} grup dengan {int(q['Baris grup konflik'])} baris berlabel bertentangan dipertahankan sebagai bukti keterbatasan representasi. TotalCharges dikonversi secara deterministik ke numerik; nilai tidak terbaca menjadi missing.

## 2.3 Representasi fitur dan pipeline
Empat fitur numerik adalah SeniorCitizen (indikator biner), tenure, MonthlyCharges dan TotalCharges. Lima belas fitur kategorikal mencakup atribut demografi, rumah tangga, layanan telepon/internet, keamanan, dukungan, streaming, kontrak, tagihan dan metode pembayaran. Daftar lengkap dan missing count tersedia pada data/processed/data_dictionary.csv. Tidak ada customerID atau Churn pada X. Kolom target dikodekan Yes=1 dan No=0.

ColumnTransformer menggabungkan dua jalur: median imputation dan StandardScaler untuk numerik; most_frequent imputation dan OneHotEncoder(drop='first', handle_unknown='ignore') untuk kategorikal. Transformer dan classifier disusun dalam Pipeline scikit-learn [2]. Statistik imputasi, mean, skala dan kategori dipelajari hanya ketika estimator di-fit pada bagian training. Transformasi deterministik sebelum split tidak mempelajari statistik seluruh dataset. Unknown category diabaikan, bukan dasar untuk menganggap model robust terhadap drift.
<!-- pagebreak -->
## 2.4 Protokol validasi dan pengendalian leakage
Stratified split historis 80:20 dengan seed 42 dipertahankan untuk kontinuitas eksperimen P11–P13. Skema sejenis juga ditemukan pada P02, P03, P06, P08, P09, P10; kesamaan anggota split belum diverifikasi tiap salinan. Riwayat dan alasan perubahan P01–P13: notebooks/00_Peta_Eksplorasi_P01_P13.md. Hash profil dibentuk dari 19 fitur yang telah dinormalisasi tipenya, tanpa ID dan label. {int(pp.loc['Development dikeluarkan','N'])} baris development dengan hash yang juga muncul di holdout dikeluarkan; raw data tidak diubah. Ini mengurangi ketergantungan profil identik, tetapi bukan jaminan tidak ada near-duplicate atau temporal leakage. Holdout sudah pernah diperiksa pada P11–P13 dan bukan blind test.

{tbl(p,['Partisi','N','Positif'])}
Sumber: 00_partitions.csv. Development awal = development revisi + baris dikeluarkan; holdout tidak diubah.

Pemisahan proses seleksi hyperparameter dan penilaian luar mengikuti prinsip nested cross-validation untuk mengurangi bias seleksi [6]. Nested StratifiedGroupKFold memiliki lima outer fold dan tiga inner fold. Outer-train dibagi memakai satu split dari group CV lima bagian, menjadi tuning dan calibration threshold. Inner CV dilakukan hanya pada tuning set, dengan estimator terbaik di-fit ulang pada tuning set. Calibration menentukan threshold tanpa refitting; outer-validation memberikan prediksi OOF untuk perbandingan. Assertion menguji disjoint indeks dan grup pada split, serta keberadaan kedua kelas. Ukuran partisi aktual:

{tbl(split,['Fold','Tuning','Calibration','Validation','Overlap grup'])}
Sumber: 00_split_audit.csv. Stratifikasi grup berupaya menjaga komposisi kelas, bukan menjamin proporsi persis. Outer-training antar-fold bertumpang tindih, sehingga SD hanya deskriptif.

## 2.5 Model pembanding dan ruang pencarian
Baseline mayoritas mengukur manfaat minimum menggunakan DummyClassifier(most_frequent). Logistic Regression menyediakan model linear relatif mudah ditafsirkan. Decision Tree menyediakan aturan non-linear, MLP membandingkan satu hidden layer, dan Gradient Boosting menguji ensemble pohon pada data tabular. Literatur tabular [3] menjadi konteks, bukan dasar memutuskan pemenang sebelum eksperimen.

{mdtable(['Model','Grid pencarian','Kandidat'],[['Dummy','most_frequent',1],['Logistic Regression','C: 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 50',12],['Decision Tree','max_depth: 3,4,5,6; min_samples_leaf: 10,20,40',12],['MLP','hidden: 16,32,64; alpha: 0.0005,0.005; learning_rate_init: 0.001,0.003',12],['Gradient Boosting','n_estimators: 50,80,120; learning_rate: 0.05,0.1; max_depth: 2,3',12]])}
Sumber: src/experiment.py, specs(). LR max_iter=1000; MLP max_iter=120, batch_size=128, early_stopping=False untuk menghindari split internal yang mengabaikan grup. GridSearchCV memakai ROC-AUC yang sama. Semua model memakai split dan preprocessing yang sama; waktu dan kompleksitas pencarian berbeda.
<!-- pagebreak -->
## 2.6 Metrik dan pemilihan model
ROC-AUC mengukur pemeringkatan skor positif terhadap negatif. AP merangkum precision-recall dan menjadi metrik pendamping pada kelas tidak seimbang; precision-recall membantu membaca kualitas prediksi positif ketika kelas negatif lebih dominan [7]. Recall = TP/(TP+FN), precision = TP/(TP+FP), F1 = 2 × precision × recall/(precision+recall), balanced accuracy = (recall positif + recall negatif)/2. FPR = FP/(FP+TN). Brier score mengukur rata-rata kuadrat selisih skor dan label; log loss mengukur penalti probabilistik. Pada perbandingan utama, metrik label dihitung dengan threshold 0,50; ROC-AUC dan AP tidak bergantung pada threshold tersebut. Mean lima outer fold dan SD ROC-AUC dilaporkan, bukan interval kepercayaan independen. Model dipilih berdasarkan mean ROC-AUC, lalu AP, lalu nama model jika seri.

## 2.7 Kebijakan keputusan dan analisis diagnostik
Biaya simulasi C = 20 × FP + 120 × FN (USD) merupakan asumsi akademik, bukan biaya perusahaan terukur. Calibration menguji threshold 0–1 dengan langkah 0,01 plus satu nilai di atas 1 untuk kebijakan tanpa flag. Kandidat harus memenuhi flag rate ≤40% pada calibration; biaya minimum dipilih, lalu threshold terbesar bila seri. Kebijakan default 0,50 dan historical 0,30 menjadi pembanding. Top-K menandai maksimum floor(0,40 × N) skor tertinggi per batch; posisi sumber memecahkan skor seri. Cap calibration tidak menjamin cap validation. Threshold calibration tidak sama dengan kalibrasi probabilitas (tidak ada isotonic/Platt scaling).

Eksperimen diagnostik terpisah meliputi sensitivitas median versus nol pada estimator default LR dan GB, ablation SeniorCitizen dengan hyperparameter terpilih per fold tanpa tuning ulang, serta analisis subgroup berdasarkan prediksi OOF. Kasus FP ekstrem, FN ekstrem dan borderline dipilih untuk diagnosis, bukan sampel representatif. Analisis tidak digunakan untuk memilih ulang model memakai holdout. Grup ablation tetap didefinisikan dari 19 fitur awal; setelah SeniorCitizen dihapus, profil yang sebelumnya berbeda dapat menjadi identik. Karena itu ablation merupakan diagnostik pada partisi yang sama, bukan uji independensi profil representasi tereduksi.

## 2.8 Pipeline final dan reproduksibilitas
Setelah seleksi development, split final group-aware menggunakan seed 142. Model dipilih ulang parameternya lewat inner CV pada {num(m['n_tuning'])} baris tuning, lalu threshold dipilih pada {num(m['n_calibration'])} baris calibration. Estimator tidak di-fit ulang setelah threshold ditentukan. Pipeline joblib dan manifest menyimpan konfigurasi, checksum dan versi sebelum evaluasi historis satu model. Historical holdout {num(hist)} baris hanya mendukung evaluasi deskriptif.

Lingkungan eksperimen: Python {env['python']}; seed {env['seed']}; {', '.join(k+' '+str(v) for k,v in env.items() if k not in ['python','seed'])}. Notebook merupakan sumber kode utama. CSV, grafik, log, konfigurasi, dan dokumentasi dibuat dari run yang sama. Prosedur ini mengikuti prinsip jejak bukti P14 [4]. Instalasi bersih dan unduhan otomatis belum diverifikasi; lihat README dan docs/verification_report.md.
'''
    result=f'''# 3. Hasil dan Pembahasan
## 3.1 Perbandingan model pada development set
{main}
Tabel 1. Rata-rata lima outer fold, threshold 0,50. Sumber: 01_nested_cv.csv. AP baseline mendekati proporsi positif; F1/recall/precision dummy nol karena baseline mayoritas tidak menandai kelas positif.

Model {best.Model} mencapai ROC-AUC {dec(best.ROC_AUC)} dan AP {dec(best.AP)}, di atas dummy (0,5000 ROC-AUC). Dengan demikian fitur mempunyai daya diskriminasi terhadap label historis. Perbedaannya terhadap LR hanya {best.ROC_AUC-lr.ROC_AUC:+.4f} ROC-AUC, sementara LR mencapai F1 {dec(lr.F1)} dibanding {dec(best.F1)} pada threshold 0,50. Keunggulan statistik model kompleks tidak terbukti. Pemilihan tetap mengikuti aturan ROC-AUC yang telah ditetapkan, bukan mengganti kriteria setelah melihat hasil.

{fig('03_cv.png','Gambar 1. Rata-rata ROC-AUC ± SD pada lima outer fold development.')}

## 3.2 Efisiensi dan kualitas skor
{comp}
Tabel 2. Metrik tambahan, durasi seleksi+fit rata-rata per fold dan jumlah warning outer fit. Sumber: 01_nested_cv.csv.

LR memerlukan {lr.Mean_seconds:.2f} detik/fold dibanding {best.Mean_seconds:.2f} untuk model terpilih. MLP memerlukan {mlp.Mean_seconds:.2f} detik/fold dan mencatat {int(mlp['Convergence warnings'])} ConvergenceWarning; ini bukan bukti bahwa semua konfigurasi gagal, tetapi menunjukkan keterbatasan iterasi. Brier dan log loss perlu dibaca bersama kurva reliabilitas; probabilitas belum dikalibrasi eksplisit. Durasi bukan benchmark universal.
<!-- pagebreak -->
## 3.3 Trade-off threshold dan kapasitas
{costs}
Tabel 3. Model {best.Model}; biaya dijumlahkan dari lima outer-validation, metrik lain mean per fold. Sumber: 05b_threshold.csv. *USD simulasi.

Threshold terpilih menghasilkan biaya USD {num(chosen.Cost_USD)}, dibanding USD {num(default.Cost_USD)} untuk default. Recall naik dari {pct(default.Mean_Recall)} menjadi {pct(chosen.Mean_Recall)}, tetapi precision turun dari {pct(default.Mean_Precision)} menjadi {pct(chosen.Mean_Precision)}. Threshold terpilih memenuhi cap hanya {int(chosen.Folds_within_cap)}/5 fold; flag maksimum {pct(chosen.Max_Flag)}. Ini tidak mendukung dugaan bahwa cap calibration otomatis terpenuhi pada validation.

{fig('08_cost.png','Gambar 2. Biaya simulasi agregat lima outer fold development.')}

Top-K memenuhi cap {int(top.Folds_within_cap)}/5 fold, dengan biaya USD {num(top.Cost_USD)} atau {(1-top.Cost_USD/default.Cost_USD)*100:.2f}% lebih rendah daripada default. Hasil bersyarat pada FP=20, FN=120 serta kuota 40%, bukan keuntungan aktual atau jaminan optimal pada data lain. Top-K tetap diagnostik; pipeline final menggunakan threshold tetap dari calibration, bukan Top-K.
<!-- pagebreak -->
## 3.4 Analisis segmen dan kesalahan
{groups}
Tabel 4. Prediksi OOF development, threshold terpilih per-fold; N={num(dev)}. Sumber: 06_subgroups.csv. Segmen berbeda dapat tumpang tindih sehingga N tidak boleh dijumlahkan lintas seluruh tabel.

Kontrak dua tahun mendeteksi {int(two.TP)} dari {int(two.Positive)} positif (recall {pct(two.Recall)}), dibanding kontrak bulanan {pct(month.Recall)}. Rentang Wilson deskriptif {pct(two.Wilson_low)}–{pct(two.Wilson_high)} menunjukkan ketidakpastian akibat sedikit positif. Tenure >24 bulan memiliki recall {pct(long.Recall)} dibanding {pct(short.Recall)} pada tenure pendek. Kemungkinan representasi kurang memadai dan threshold global perlu diuji, bukan diasumsikan sebagai sebab.

FPR senior {pct(senior.FPR)} ({int(senior.FP)} dari {int(senior.FP+senior.TN)} negatif) dan non-senior {pct(non.FPR)} ({int(non.FP)} dari {int(non.FP+non.TN)} negatif), selisih {gap*100:.2f} poin persentase. Disparitas deskriptif perlu dievaluasi sebelum penggunaan yang berdampak terhadap pelanggan; tidak membuktikan sebab akibat.

{ecase}
Sumber kasus: 07_errors.csv. Kasus borderline dapat benar pada threshold saat ini namun sensitif terhadap perubahan kecil; identitas dan profil lengkap tidak dipublikasikan.
<!-- pagebreak -->
## 3.5 Eksperimen tambahan dan hasil negatif
{abl}
Tabel 5. Ablation SeniorCitizen, outer OOF; sumber: 06b_ablation.csv. Tanpa tuning ulang; grup tetap berdasarkan 19 fitur awal sehingga overlap profil pada representasi yang direduksi belum dijamin nol.

Gap FPR berubah dari {a0.FPR_gap*100:.2f} menjadi {a1.FPR_gap*100:.2f} poin persentase. ROC-AUC berubah dari {dec(a0.ROC_AUC)} ke {dec(a1.ROC_AUC)}. Menghapus fitur langsung tidak menghilangkan disparitas karena fitur lain dapat menjadi proxy. Penelitian lanjutan perlu membandingkan distribusi skor, interval subgroup, dan dampak kebijakan, bukan sekadar menghilangkan atribut.

{tbl(imp,['Model','Imputation','ROC_AUC','AP'])}
Tabel 6. Sensitivitas imputasi estimator default; sumber: 03_imputation.csv. Tidak identik dengan hasil utama tuned. Selisih kecil tidak mendukung klaim bahwa imputasi nol meningkatkan performa secara material.

## 3.6 Evaluasi model terkunci pada historical holdout
Model {m['model']}; parameter {', '.join(k.replace('clf__','')+'='+str(v) for k,v in m['params'].items())}; threshold {m['threshold']:.2f}. Pipeline dan aturan telah disimpan sebelum pengukuran historis.

{cm}
Tabel 7. Confusion matrix historical holdout, N={num(hist)}; sumber: 04_historical_selected.csv.

{hist_table}
Tabel 8. Evaluasi deskriptif historical holdout (bukan test independen), sumber sama. Dari {int(h.TP+h.FN)} positif, {int(h.TP)} terdeteksi dan {int(h.FN)} terlewat. Dari {int(h.TN+h.FP)} negatif, {int(h.FP)} keliru ditandai. Skor ini tidak dapat mengkonfirmasi generalisasi secara independen karena holdout sudah digunakan pada P11–P13.
<!-- pagebreak -->
## 3.7 Keterbatasan dan implikasi
Validitas klaim terbatas pada status snapshot: tidak ada urutan waktu pencatatan atribut, ada grup berlabel konflik, dan exact-profile grouping tidak menjamin near-duplicate terpisah. Holdout historis bukan blind test dan belum tersedia data eksternal. Performa berbeda antarkelompok serta jumlah positif kecil membatasi kesimpulan fairness. Biaya adalah asumsi, dan estimasi durasi dipengaruhi perangkat. MLP belum mencapai konvergensi untuk sejumlah fit. Pemanfaatan nyata memerlukan data baru berizin, bertimestamp, evaluasi independen dan pemantauan risiko [5].

Rekomendasi akademik pertama adalah mempertahankan {best.Model} berdasarkan aturan seleksi, sekaligus melaporkan LR sebagai alternatif efisien (Tabel 1–2). Kedua, uji kebijakan kapasitas secara terpisah karena kegagalan cap fixed threshold (Tabel 3). Ketiga, prioritaskan kontrak panjang dan risiko penandaan senior dalam diagnosis (Tabel 4–5 dan kasus konkret). Ketiga rekomendasi tidak merupakan otorisasi deployment.

## Referensi sementara
[1] IBM. Telco Customer Churn Sample Dataset. https://github.com/IBM/telco-customer-churn-on-icp4d.

[2] Pedregosa, F., dkk. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.

[3] Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? NeurIPS Datasets and Benchmarks.

[4] Tabrani, A. Modul Pembelajaran Mandiri Pertemuan 14: Implementasi Proyek Pembelajaran Mesin. Materi internal perkuliahan.

[5] Sculley, D., dkk. (2015). Hidden Technical Debt in Machine Learning Systems. NeurIPS, 28.

Catatan integritas: identitas referensi Pedregosa, Grinsztajn dan Sculley diperiksa pada laman penerbit; lisensi khusus CSV belum dipastikan. Kode diadaptasi dari P14 sebelumnya; ChatGPT membantu audit, group split, Top-K, ablation, visualisasi dan penyusunan dokumentasi; Antigravity membantu versi terdahulu. Mahasiswa wajib memeriksa angka, sumber dan menjelaskan prosedur. Format jurnal tujuan belum ditentukan.
'''
    card=f'''# Model Card — {m['model']}
## 1. Tujuan dan ruang lingkup
Model {m['model']} versi P14-revisi-group-v1 mengklasifikasikan status historis Churn=Yes pada snapshot IBM. Keluaran berupa skor kelas positif, diikuti aturan skor ≥ {m['threshold']:.2f}. Tujuan akademik adalah membandingkan metode dan trade-off kesalahan; bukan peramalan kapan pelanggan berhenti. Pemilik akademik: Sayyid Nur Sabiq (241730056). Status: eksperimen penelitian, bukan produksi.

## 2. Data, lisensi, karakteristik dan keterbatasan
Sumber IBM Telco Customer Churn (repositori https://github.com/IBM/telco-customer-churn-on-icp4d); URL CSV dan checksum lengkap terdapat pada DATA_PROVENANCE_DAN_LISENSI.md. Snapshot {num(q['Baris'])} observasi, 19 fitur, satu target biner, satu ID yang dikeluarkan. {num(q['Positif'])} positif ({pct(q['Positif']/q['Baris'])}); {int(q['Missing TotalCharges'])} TotalCharges missing. {int(q['Grup konflik'])} grup profil identik mempunyai label konflik. Izin redistribusi CSV belum terverifikasi independen, sehingga CSV tidak dikemas. Data snapshot tidak menyediakan waktu pencatatan relatif terhadap churn; tidak mengizinkan klaim prediksi masa depan.

## 3. Pengguna dan konteks penggunaan
Pengguna langsung adalah mahasiswa, dosen dan peneliti yang memeriksa pipeline, hasil validasi dan batasan. Keputusan yang dibantu hanya pemilihan metode penelitian serta eksplorasi konsekuensi FP/FN dalam simulasi. Masukan harus memiliki skema 19 fitur yang sama; customerID tidak disertakan pada X. Keluaran hanya dibaca bersama threshold, konteks dataset, dan catatan keterbatasan. Pelanggan bukan pengguna langsung, tetapi berpotensi dirugikan jika skor disalahgunakan.

## 4. Model, validasi dan metrik
{main}
Sumber: 01_nested_cv.csv, mean lima outer fold threshold 0,50. Model dipilih berdasarkan ROC-AUC, bukan holdout. Selisih kecil GB dan LR tidak membuktikan superioritas statistik.

Pipeline: imputasi median dan scaling numerik, imputasi modus dan OHE kategorikal, classifier. Semua fit statistik hanya pada training subset. Group-aware nested CV 5×3; calibration threshold terpisah. Development {num(dev)}, historical holdout {num(hist)}, overlap hash setelah filter nol. Final tuning {num(m['n_tuning'])}, calibration {num(m['n_calibration'])}; parameter {', '.join(k.replace('clf__','')+'='+str(v) for k,v in m['params'].items())}.
<!-- pagebreak -->
## 5. Evaluasi final dan kelompok berisiko dirugikan
{hist_table}
Sumber: 04_historical_selected.csv; historical holdout pernah diperiksa. Ini bukan validasi independen.

{groups}
Sumber: 06_subgroups.csv; OOF development dengan threshold per fold, bukan evaluasi holdout. Kelompok kontrak panjang berisiko tidak terdeteksi; kontrak dua tahun memiliki {int(two.FN)} FN dari {int(two.Positive)} positif. Senior berisiko ditandai berlebih, FPR {pct(senior.FPR)} versus {pct(non.FPR)} non-senior. Kelompok tenure panjang memiliki recall {pct(long.Recall)}. Subgroup saling tumpang tindih; hasil deskriptif, bukan kausal.

Ablation SeniorCitizen menurunkan gap FPR dari {a0.FPR_gap*100:.2f} ke {a1.FPR_gap*100:.2f} pp namun tidak menghapus disparitas. Keberadaan proxy, prevalensi dan sampel kecil harus dipertimbangkan. Ablation mempertahankan grup 19 fitur awal; overlap profil setelah fitur dihapus belum diaudit. Jangan menyimpulkan fairness hanya dari rata-rata ROC-AUC.
<!-- pagebreak -->
## 6. Batas penggunaan dan kondisi larangan
- Tidak untuk menolak layanan, mengubah tarif, menargetkan perlakuan merugikan, atau keputusan otomatis individual.
- Tidak untuk retensi/win-back prospektif, klaim kausal, prediksi periode atau perusahaan lain tanpa data baru bertimestamp dan validasi independen.
- Jangan menganggap skor mentah sebagai probabilitas terkalibrasi; threshold hanya aturan eksperimen historis.
- Jangan memakai model bila checksum, skema, versi pipeline atau manifest tidak sesuai. Model joblib hanya boleh dimuat dari sumber tepercaya.
- Kuota 40% tidak dijamin fixed threshold pada batch baru; Top-K merupakan alternatif diagnostik, bukan kebijakan final yang diterapkan.

## 7. Risiko etika, bias, privasi dan penyalahgunaan
{mdtable(['Risiko','Bukti/kondisi','Mitigasi yang disarankan'],[['Bias penandaan senior',f'Gap FPR {gap*100:.2f} pp OOF','Audit FPR/recall, review manusia; uji proxy'],['Kesalahan kontrak panjang',f'{int(two.TP)}/{int(two.Positive)} positif terdeteksi','Uji representasi, weighting dan skor per segmen'],['Leakage waktu','Snapshot tanpa timestamp','Data prospektif bertimestamp dan split kronologis'],['Penggunaan ulang holdout','P11–P13 sudah memeriksa holdout','Bekukan test eksternal sebelum tuning'],['Privasi/redistribusi','Izin CSV belum terverifikasi','Raw data lokal; keluarkan ID, token, dan kredensial'],['Penyalahgunaan skor','Biaya dan kuota hanya asumsi','Batasi penggunaan akademik; dokumentasikan konteks']])}

Risiko model dan data tidak dapat dihilangkan hanya dengan assertion overlap nol. Tidak ada keputusan produksi atau manfaat finansial nyata yang telah diuji. Semua kasus konkret anonim; jangan mencoba mengidentifikasi pelanggan dari kombinasi atribut.
<!-- pagebreak -->
## 8. Rencana pemantauan dan pembaruan model
Rencana berikut adalah usulan apabila penelitian berlanjut; belum merupakan sistem monitoring aktif. Sebelum deployment apa pun, peroleh data baru berizin dan bertimestamp, definisikan waktu keputusan, dan bekukan test independen. Lakukan audit validitas fitur pada waktu keputusan dan periksa skema sebelum inferensi.

{mdtable(['Pemeriksaan','Frekuensi usulan','Tindakan'],[['Skema, missing, kategori baru','Setiap batch','Blokir proses jika kolom wajib hilang; investigasi perubahan'],['Distribusi fitur dan skor','Bulanan / setiap batch besar','Bandingkan dengan development; dokumentasikan drift'],['ROC-AUC, AP, Brier','Saat label baru tersedia','Tinjau jika AUC turun >0,03 dari referensi validasi; bukan ambang produksi tervalidasi'],['Recall/FPR per kelompok','Saat label cukup','Laporkan N dan ketidakpastian; review jika kesenjangan memburuk'],['Flag rate dan biaya','Setiap batch simulasi','Jika cap keras, uji kebijakan Top-K di development baru'],['Pembaruan dan audit','Setiap versi','Bekukan data/test baru, dokumentasikan seed, versi, log dan perubahan']])}

Pemilik penelitian melakukan review, menyimpan versi lama untuk rollback dan meminta verifikasi pembimbing sebelum perubahan ruang lingkup. Hentikan penggunaan bila skema tidak valid, label tidak tersedia untuk evaluasi, performa kelompok memburuk, atau tujuan bergeser menjadi keputusan pelanggan nyata tanpa studi baru.

## Jejak bukti dan provenance
Baca outputs/models/final_model_manifest.json, outputs/environment.json, 01_nested_cv.csv, 04_historical_selected.csv, 05b_threshold.csv, 06_subgroups.csv, 06b_ablation.csv dan 07_errors.csv. Lisensi dan referensi memerlukan verifikasi. Dokumen dihasilkan dari artefak run, bukan klaim validasi tambahan.
'''
    # Nine figures, each with distinct interpretation; numeric evidence is also tabulated.
    figinfo=[('01_target.png','Distribusi target development',f'{num(pos)} positif dan {num(dev-pos)} negatif dari {num(dev)} baris ({pct(pos/dev)} positif). Accuracy saja dapat menyesatkan; AP dan recall membantu membaca kelas minoritas.','00_partitions.csv','Snapshot tidak mewakili prevalensi masa depan.'),('02_missing.png','Missing values development','TotalCharges adalah fitur yang mengalami missing; median dipelajari pada fit subset setiap fold. Pilihan imputasi dibandingkan terpisah menggunakan estimator default.','00_dictionary.csv (audit seluruh snapshot); 03_imputation.csv','Grafik development dan tabel audit seluruh snapshot berbeda partisi; penyebab missing belum diketahui.'),('03_cv.png','Perbandingan ROC-AUC',f'{best.Model} {dec(best.ROC_AUC)} ± {dec(best.ROC_AUC_SD)}, LR {dec(lr.ROC_AUC)}. Selisih {best.ROC_AUC-lr.ROC_AUC:+.4f} kecil; baca bersama F1, AP dan biaya komputasi.','01_nested_cv.csv; 02_outer_folds.csv','Error bar SD antar-fold, bukan CI independen.'),('ROC.png','Kurva ROC pooled OOF','Sumbu X false positive rate, sumbu Y true positive rate. Kurva menilai kemampuan ranking; garis diagonal pembanding acak.','01_nested_cv.csv (mean per fold, bukan AUC pooled)','Skor pooled tidak identik dengan mean CV; bukan test independen.'),('PR.png','Kurva precision-recall pooled OOF',f'Precision–recall memperlihatkan trade-off pada kelas positif minoritas. Referensi prevalensi development {pct(pos/dev)}.','01_nested_cv.csv; 00_partitions.csv','Kurva pooled OOF bukan mean AP per-fold; tidak menentukan threshold final.'),('Reliability.png','Reliabilitas skor mentah','Bandingkan rata-rata probabilitas dengan proporsi positif teramati per bin. Garis diagonal menggambarkan kecocokan ideal. Brier dan log loss tersedia sebagai pelengkap.','01_nested_cv.csv','Tidak dilakukan kalibrasi Platt/isotonic; ukuran bin dan distribusi sampel memengaruhi kurva.'),('08_cost.png','Simulasi biaya keputusan',f'Default USD {num(default.Cost_USD)}, selected USD {num(chosen.Cost_USD)}, Top-K USD {num(top.Cost_USD)}. Top-K patuh {int(top.Folds_within_cap)}/5 fold; selected {int(chosen.Folds_within_cap)}/5.','05b_threshold.csv; 05_per_fold.csv','Biaya asumsi FP=20 dan FN=120; bukan penghematan riil.'),('07_confusion.png','Confusion matrix OOF model terpilih',f'Dari OOF threshold per fold, TP={int(senior.TP+non.TP)}, FN={int(senior.FN+non.FN)}, FP={int(senior.FP+non.FP)}, TN={int(senior.TN+non.TN)}. Kesalahan perlu dibaca bersama biaya dan segmentasi.','06_subgroups.csv (senior dan non-senior merupakan partisi lengkap); 05_per_fold.csv','Ini OOF development, berbeda dari confusion matrix historical holdout.'),('09_subgroups.png','Recall antarsegmen',f'Kontrak dua tahun hanya {pct(two.Recall)} recall; tenure panjang {pct(long.Recall)}; kontrak bulanan {pct(month.Recall)}. Periksa jumlah positif, FPR dan interval deskriptif sebelum menarik kesimpulan.','06_subgroups.csv','Segmen tumpang tindih; tidak membuktikan sebab akibat.')]
    analysis=f'''# Laporan visualisasi dan analisis kesalahan
## Cara membaca bukti
Laporan ini memisahkan perbandingan model (mean 5 outer folds pada threshold 0,50), diagnosis OOF (threshold per-fold) dan evaluasi historical holdout (threshold tetap {m['threshold']:.2f}). Ketiganya tidak boleh disamakan. Data development N={num(dev)}; historical holdout N={num(hist)}. {source}

{main}
{comp}

Tabel menunjukkan trade-off: ROC-AUC dipakai untuk pemilihan, sedangkan F1, recall, Brier, log loss dan durasi membantu menilai konsekuensi. MLP mencatat {int(mlp['Convergence warnings'])} warning; LR lebih efisien. Skor tidak membuktikan model terbaik secara statistik.
'''
    for i,(f,title,interp,src,lim) in enumerate(figinfo,1):
        analysis+=f'\n{"<!-- pagebreak -->" if i not in (2,9) else ""}\n## Gambar {i}. {title}\n{fig(f,title)}\n**Interpretasi.** {interp}\n\n**Sumber bukti.** {src}; outputs/figures/{f}.\n\n**Batasan.** {lim}\n'
    analysis+=f'''\n<!-- pagebreak -->
## Diagnosis tiga kasus konkret
{ecase}

Kasus dipilih berdasarkan skor ekstrem dan margin terkecil, bukan acak. Usulan uji belum dilakukan kecuali Top-K, ablation dan sensitivitas yang tercatat. Jangan mengekspor profil pelanggan lengkap.

## Segmen penting dan keterbatasan
{groups}
Sumber: 06_subgroups.csv. Recall kontrak dua tahun {pct(two.Recall)} dengan interval Wilson deskriptif {pct(two.Wilson_low)}–{pct(two.Wilson_high)}. FPR senior lebih tinggi {gap*100:.2f} pp. Segmen tidak selalu independen.
<!-- pagebreak -->
## Diagnostik dan rekomendasi yang ditopang bukti
{costs}
Sumber: 05b_threshold.csv; biaya simulasi.

{abl}
Sumber: 06b_ablation.csv; penghilangan fitur tidak membuktikan kausalitas.

{tbl(imp,['Model','Imputation','ROC_AUC','AP'])}
Sumber: 03_imputation.csv; estimator default, bukan tuned.

1. Pertahankan model terpilih sesuai ROC-AUC, tetapi laporkan LR sebagai alternatif (01_nested_cv.csv, 02_fit_log.csv, 03_cv.png).
2. Evaluasi kuota dengan Top-K bila hard cap diperlukan (05_per_fold.csv, 05b_threshold.csv, 08_cost.png); jangan mengklaim manfaat riil.
3. Prioritaskan kontrak panjang dan disparitas senior (06_subgroups.csv, 06b_ablation.csv, 07_errors.csv); uji pada data baru berizin.

## Evaluasi historis terpisah
{cm}
{hist_table}
Sumber: 04_historical_selected.csv. Historical holdout bukan test independen baru. Jangan mengubah model berdasarkan angka ini.
'''
    diag=read('10_overfit_summary'); dg=diag.set_index('Model'); gbest=dg.loc[best.Model]; glr=dg.loc['Logistic Regression']; gdt=dg.loc['Decision Tree']; gmlp=dg.loc['MLP']
    gap_table=tbl(diag,['Model','Train_AUC','Validation_AUC','AUC_gap','Train_F1','Validation_F1','F1_gap'])
    diagnosis=f"""## Diagnosis generalisasi (indikasi overfitting)
{gap_table}
Sumber: 10_overfit_per_fold.csv dan 10_overfit_summary.csv, lima outer folds development. Skor training adalah skor in-sample pada tuning subset dari estimator terbaik inner CV yang sama; F1 memakai threshold 0,50.

Model {best.Model} memiliki mean gap ROC-AUC {gbest.AUC_gap:.4f} dan F1 {gbest.F1_gap:.4f}; LR {glr.AUC_gap:.4f}, DT {gdt.AUC_gap:.4f}, dan MLP {gmlp.AUC_gap:.4f} untuk ROC-AUC. Gap DT relatif lebih besar pada run ini. Warning optimisasi MLP berbeda dari overfitting. Tidak ditemukan penurunan ekstrem pada fold yang diuji, tetapi tidak ada ambang universal bebas overfitting. Baseline konstan memiliki gap nol namun diskriminasi acak. Diagnosis tidak digunakan mengubah model final atau menggantikan test independen.
"""
    method+='\n## 2.9 Diagnosis generalisasi\nEstimator terbaik inner CV pada masing-masing outer fold digunakan untuk menghitung skor tuning in-sample, calibration dan outer validation. Gap ROC-AUC dan F1 (threshold 0,50) tuning minus validation dihitung per fold. Diagnosis tidak mengubah aturan seleksi atau menggunakan historical holdout. Fold berkorelasi; gap bukan uji statistik.\n'
    # Descriptive paired comparison from saved per-fold results, not an independent significance test.
    pair=read('02_outer_folds').pivot(index='Fold',columns='Model',values='ROC_AUC')
    dif=pair[best.Model]-pair['Logistic Regression']
    paired=f"Pada perbandingan berpasangan, Gradient Boosting memiliki AUC lebih tinggi pada {int((dif>0).sum())} dari {len(dif)} outer fold; selisih per-fold berkisar {dif.min():+.4f} hingga {dif.max():+.4f}. Selisih rata-rata {dif.mean():+.4f} perlu dibaca bersama variasi antarfold dan keterkaitan data latih. Ini merupakan analisis deskriptif dari 02_outer_folds.csv, bukan uji signifikansi. Temuan model pohon yang kompetitif selaras secara umum dengan konteks studi data tabular [3], tetapi satu dataset ini tidak cukup untuk menyimpulkan dominasi model pohon secara universal."
    result=result.replace('Pemilihan tetap mengikuti aturan ROC-AUC yang telah ditetapkan, bukan mengganti kriteria setelah melihat hasil.', 'Pemilihan tetap mengikuti aturan ROC-AUC yang telah ditetapkan, bukan mengganti kriteria setelah melihat hasil.\n\n'+paired)
    result=result.replace('Durasi bukan benchmark universal.',f'Durasi bukan benchmark universal. Pada lingkungan pengujian, waktu seleksi dan fit GB sekitar {best.Mean_seconds/lr.Mean_seconds:.2f} kali LR; oleh karena itu pertimbangan efisiensi dapat menghasilkan preferensi berbeda dari aturan seleksi berbasis AUC. Brier dan log loss adalah ukuran kualitas skor, bukan bukti bahwa probabilitas telah terkalibrasi.')
    result=result.replace('Ini tidak mendukung dugaan bahwa cap calibration otomatis terpenuhi pada validation.',f'Ini tidak mendukung dugaan bahwa cap calibration otomatis terpenuhi pada validation. Dibanding default, pengurangan biaya simulasi threshold terpilih sebesar {(1-chosen.Cost_USD/default.Cost_USD)*100:.2f}% disertai kenaikan recall {100*(chosen.Mean_Recall-default.Mean_Recall):.2f} poin persentase dan penurunan precision {100*(default.Mean_Precision-chosen.Mean_Precision):.2f} poin persentase. Ketiga ukuran harus dibaca bersama; meminimalkan biaya asumsi tidak identik dengan memaksimalkan F1 atau menjamin kuota.')
    result=result.replace('Performa berbeda antarkelompok serta jumlah positif kecil membatasi kesimpulan fairness.', 'Performa berbeda antarkelompok serta jumlah positif kecil membatasi kesimpulan fairness. Selain itu, pemilihan keluarga model menggunakan mean outer CV dapat menghasilkan optimisme seleksi model terbaik. Seluruh hasil CV digunakan sebagai bukti komparatif internal, bukan estimasi independen untuk prosedur pemilihan model akhir. Holdout yang sudah pernah diperiksa tidak mengatasi keterbatasan tersebut.')
    result=result.replace('Menghapus fitur langsung tidak menghilangkan disparitas karena fitur lain dapat menjadi proxy.', 'Menghapus fitur langsung tidak menghilangkan disparitas. Fitur lain mungkin berkorelasi dengan usia atau karakteristik layanan, tetapi mekanisme proxy belum diuji sehingga tidak boleh dianggap penyebab yang terbukti.')
    result=result.replace('## 3.7 Keterbatasan dan implikasi','## 3.8 Keterbatasan dan implikasi')
    result=result.replace('<!-- pagebreak -->\n## 3.8 Keterbatasan dan implikasi','<!-- pagebreak -->\n'+diagnosis.replace('## Diagnosis generalisasi (indikasi overfitting)','## 3.7 Diagnosis generalisasi (indikasi overfitting)').replace('Sumber: 10_overfit_per_fold.csv','Tabel 9. Diagnosis generalisasi lima outer fold. Sumber: 10_overfit_per_fold.csv')+'\n'+fig('10_generalization_gap.png','Gambar 3. Gap ROC-AUC dan F1 antara tuning dan outer validation.')+'\n## 3.8 Keterbatasan dan implikasi')
    result=result.replace('## Referensi sementara','## Daftar Pustaka')
    result=result.replace('Catatan integritas: identitas referensi Pedregosa, Grinsztajn dan Sculley diperiksa pada laman penerbit;', '[6] Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics, 7, 91. https://doi.org/10.1186/1471-2105-7-91\n\n[7] Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLOS ONE, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432\n\nCatatan integritas: identitas referensi Pedregosa, Grinsztajn, Sculley, Varma dan Saito diperiksa pada laman penerbit atau indeks bibliografis resmi;')
    # Number methods tables separately; use article table captions above the table and source notes below.
    method=method.replace('Development revisi + baris dikeluarkan','development setelah penyaringan + baris dikeluarkan')
    method=re.sub(r'(?m)^\| Development revisi \|','| Development setelah penyaringan |',method)
    mtitles=iter(['Tabel M1. Audit kualitas dataset snapshot','Tabel M2. Pembagian partisi data','Tabel M3. Ukuran partisi pada lima outer fold','Tabel M4. Ruang pencarian hyperparameter'])
    method=re.sub(r'(?m)(^\| [^\n]+\n(?:^\|[^\n]*\n?)+)', lambda v:'**'+next(mtitles)+'**\n\n'+v.group(0),method)
    rtitles=iter(['Perbandingan model pada development set','Metrik tambahan dan efisiensi komputasi','Kebijakan threshold dan kapasitas','Evaluasi berdasarkan segmen pelanggan','Ablation atribut SeniorCitizen','Sensitivitas strategi imputasi','Confusion matrix pada historical holdout','Metrik model final pada historical holdout','Diagnosis generalisasi pada development set'])
    def result_caption(v):
        table,number=v.group(1),v.group(2)
        return '**Tabel '+number+'. '+next(rtitles)+'**\n\n'+table+'\nCatatan. '
    result=re.sub(r'(?m)(^\| [^\n]+\n(?:^\|[^\n]*\n?)+)\nTabel (\d+)\. ',result_caption,result)
    result=result.replace('| Model | Train_AUC | Validation_AUC | AUC_gap | Train_F1 | Validation_F1 | F1_gap |','| Model | AUC latih | AUC validasi | Gap AUC | F1 latih | F1 validasi | Gap F1 |').replace('| Model | Imputation | ROC_AUC | AP |','| Model | Imputasi | ROC-AUC | AP |')

    card=card.replace('## 5.',f'Diagnosis development: mean gap ROC-AUC {gbest.AUC_gap:.4f}, F1 {gbest.F1_gap:.4f} pada threshold 0,50. Gap kecil tidak membuktikan bebas overfitting; lihat 10_overfit_summary.csv.\n\n## 5.',1)
    analysis+='\n<!-- pagebreak -->\n'+diagnosis+'\n'+fig('10_generalization_gap.png','Gambar 10. Mean gap tuning vs outer validation.')+'\nInterpretasi: gap membandingkan penurunan skor estimator yang sama. Batasan: gap deskriptif bukan jaminan generalisasi eksternal.\n'
    write('article/metode.md',method); write('article/hasil.md',result)
    if not article_only:
        write('MODEL_CARD.md',card); write('docs/analisis_visualisasi_dan_kesalahan.md',analysis)
    # More informative README: preserve generated quick-start and extend it with practical run/diagnosis and evidence map.
    intro=(root/'README.md').read_text()
    if '\n## Panduan reproduksi mendalam' in intro: intro=intro.split('\n## Panduan reproduksi mendalam')[0]
    readme=intro+f'''
## Panduan reproduksi mendalam
### Tujuan, pertanyaan dan keputusan
Apakah 19 fitur snapshot dapat membedakan label Churn historis lebih baik daripada baseline mayoritas? Apakah model kompleks memberi keuntungan yang cukup dibanding LR? Bagaimana threshold dan karakteristik segmen memengaruhi kesalahan? Unit analisis satu pelanggan snapshot; model tidak digunakan untuk prediksi masa depan. Jawaban dibuktikan dengan CV, analisis threshold dan subgroup; keputusan hanya pemilihan metode akademik.

### Langkah 1 — Persiapan lingkungan
Ekstrak paket ke direktori baru agar hasil lama tidak tercampur. Gunakan Python {env['python']}; jangan menaruh `.venv` dalam arsip. Windows PowerShell:
```powershell
python -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
.\\.venv\\Scripts\\python.exe -m pip check
```
Linux/macOS:
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```
Runner memakai kernel bernama python3. Jika interpreter kernel berbeda, daftarkan kernel dari environment aktif (`python -m ipykernel install --user --name python3 --display-name "Python P14"`); periksa versi yang dicetak notebook. Untuk Windows gunakan interpreter `.venv` atau aktifkan environment sebelum menjalankan perintah berikut.

### Langkah 2 — Data dan provenance
Unduh CSV dari URL resmi yang tercantum pada DATA_PROVENANCE_DAN_LISENSI.md. Simpan sebagai `data/raw/Telco-Customer-Churn.csv`. Notebook bisa mencoba unduhan otomatis; apabila jaringan dibatasi, unduh manual. Jangan mengganti dataset dengan versi Kaggle lain tanpa memeriksa checksum. SHA-256 kanonis: `{m['checksum']}`. Jika checksum berbeda, hentikan proses; periksa nama, sumber, dan perubahan file. Jangan mematikan assertion. Data asli tidak dimodifikasi dan tidak disertakan pada ZIP.

### Langkah 3 — Eksekusi dari awal
```bash
python -m src.run_end_to_end
```
Jalankan dari root, bukan folder `src/`. Runner memakai kernel baru, menghasilkan tabel, grafik, model, dokumen, dan menyimpan notebook dengan output. Alternatif buka notebook root di VS Code/Jupyter, pilih interpreter environment aktif, Restart Kernel & Run All. Di Colab, ekstrak ZIP dan atur working directory ke root proyek, instal requirements serta sediakan data; versi runtime dapat berbeda sehingga kesamaan skor perlu diverifikasi. Jangan hanya menjalankan sel tengah. Pelatihan nested CV dapat memerlukan beberapa menit atau lebih bergantung perangkat. Warning MLP dicatat, bukan disembunyikan.

### Langkah 4 — Verifikasi tanpa training
```bash
python -m src.verify_artifacts
python -m pytest -q
```
Periksa tabel fold, biaya, cap Top-K, model final, manifest, dan keberadaan dokumen. Untuk membuat kembali dokumen mendalam tanpa training: `python -m src.refresh_documentation` (dari output yang sama). Jangan mengedit tabel hasil secara manual. Run ulang dapat menghasilkan durasi berbeda. Periksa log dan versi untuk mendeteksi perbedaan. Jika package `docx` tidak tersedia, instal `python-docx` sesuai requirements (bukan paket bernama docx).

### Langkah 5 — Pengemasan
`python -m scripts.package_submission`. Arsip diletakkan di direktori induk; raw CSV, cache, `.venv` dan kredensial dikecualikan. Sebelum pengumpulan cek nama file, isi ZIP, hasil verifikasi, dan baca batasan historical holdout. Jangan membagikan model ke produksi atau mengklaim test independen.

## Peta luaran dosen
{mdtable(['Luaran','Berkas utama','Cara memeriksa'],[['Folder terstruktur','root, data/, src/, notebooks/, outputs/, docs/, article/','Peta folder dan README'],['Notebook final','241730056_Sayyid_Nur_Sabiq_Proyek_P14.ipynb','Run All, output dan kesimpulan'],['README dan requirements','README.md, requirements.txt, environment.yml','Instalasi dan versi aktual'],['Tabel baseline + model','outputs/tables/01_nested_cv.csv; docs/analisis_visualisasi_dan_kesalahan.md','Mean outer fold, SD, metrik, durasi'],['Visualisasi dan error analysis','outputs/figures/; docs/Analisis_Visualisasi_dan_Kesalahan.docx','10 gambar, 3 kasus, 8 segmen, batasan'],['Model card','MODEL_CARD.md; docs/Model_Card_P14.docx','8 aspek risiko dan monitoring'],['Draf artikel','article/Draf_Metode_dan_Hasil_Artikel_UAS_P14.docx; metode.md, hasil.md','Metode, hasil, tabel/gambar dan referensi']])}

## Troubleshooting
- `FileNotFoundError`: pastikan root dan path CSV benar; unduh manual dari sumber yang sama.
- `Checksum tidak sesuai`: jangan lanjutkan; data berbeda atau format sumber berubah. Periksa sumber.
- `ModuleNotFoundError`: aktifkan interpreter yang benar dan instal requirements; jalankan pip check.
- `NoSuchKernel`: daftarkan kernel dari environment aktif.
- `ConvergenceWarning`: tercatat pada eksperimen; bukan alasan menghapus hasil. Uji tambahan hanya pada development.
- Metrik berbeda: bandingkan checksum, seed, versi, fold log dan manifest; jangan mencampur run. Jalankan kembali sinkronisasi dan verifikasi.
- Dokumen Word tidak terbaru: jalankan refresh_documentation dari root setelah training. Jangan mengubah CSV untuk menyesuaikan teks.

## Status dan integritas
Paket mendalam memperluas dokumentasi dan tidak melakukan tuning ulang. Historical holdout pernah diperiksa pada P11–P13, sehingga tidak memenuhi definisi test independen baru. Unduhan otomatis dan clean install belum dibuktikan. Mahasiswa harus menilai dan memahami kode/hasil serta verifikasi sumber sebelum pengumpulan. AI membantu penulisan, analisis dan implementasi; mahasiswa tetap bertanggung jawab terhadap karya yang diserahkan.
'''
    from src.readme_academic import generate_readme
    if not article_only: generate_readme(root)
    # Word editions, produced from the same Markdown and regenerated after training.
    def make_doc(title,md,path,article=False):
        d=Document(); sec=d.sections[0]; sec.page_width=Inches(8.27); sec.page_height=Inches(11.69); sec.top_margin=Inches(.72); sec.bottom_margin=Inches(.7); sec.left_margin=sec.right_margin=Inches(.8)
        normal=d.styles['Normal']; normal.font.name='Times New Roman' if article else 'Calibri'; normal.font.size=Pt(10.5 if article else 11); normal.paragraph_format.space_after=Pt(5); normal.paragraph_format.line_spacing=1.08
        for sty,size in [('Title',20),('Heading 1',15),('Heading 2',12),('Heading 3',11)]:
            st=d.styles[sty]; st.font.name=normal.font.name; st.font.size=Pt(size); st.font.color.rgb=RGBColor.from_string('182C41' if article else '17365D'); st.paragraph_format.space_before=Pt(7); st.paragraph_format.space_after=Pt(4)
        header=sec.header.paragraphs[0]; header.text='PEMBELAJARAN MESIN  |  PERTEMUAN 14'; header.runs[0].font.size=Pt(9); header.runs[0].font.color.rgb=RGBColor.from_string('65758A')
        footer=sec.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT; r=footer.add_run('P14 • Sayyid Nur Sabiq | '); r.font.size=Pt(9); field=OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'PAGE'); footer._p.append(field)
        d.add_paragraph(title,'Heading 1' if article else 'Title'); d.add_paragraph('Sayyid Nur Sabiq • 241730056 • 5 INF B\nKlasifikasi Status Historis Telco Customer Churn' + (' pada Dataset Snapshot' if article else ''))
        lines=md.splitlines(); i=0; pagebreak=False
        while i<len(lines):
            line=lines[i].strip(); i+=1
            if not line: continue
            if line=='<!-- pagebreak -->':
                pagebreak=not article
                continue
            if line.startswith('| '):
                rows=[line];
                while i<len(lines) and lines[i].startswith('| '): rows.append(lines[i]); i+=1
                data=[[v.strip() for v in row.strip('|').split('|')] for row in rows if not re.fullmatch(r'[| :\-]+',row)]
                table=d.add_table(rows=0,cols=len(data[0])); table.style='Table Grid'; table.autofit=not article
                if article:
                    width=sec.page_width-sec.left_margin-sec.right_margin
                    n=len(data[0]); first=data[0][0]
                    if data[0]==['Model','Grid pencarian','Kandidat']: fractions=[.25,.61,.14]
                    elif n==2: fractions=[.57,.43]
                    elif first in ('Model','Segmen','Fitur','Kebijakan','Partisi'): fractions=[.25]+[.75/(n-1)]*(n-1)
                    else: fractions=[1/n]*n
                    for col,frac in zip(table.columns,fractions): col.width=int(width*frac)
                for j,row in enumerate(data):
                    cells=table.add_row().cells
                    trpr=table.rows[-1]._tr.get_or_add_trPr(); trpr.append(OxmlElement('w:cantSplit'))
                    if j==0: trpr.append(OxmlElement('w:tblHeader'))
                    for ci,(cell,v) in enumerate(zip(cells,row)):
                        if article: cell.width=int(width*fractions[ci])
                        cell.text=v; para=cell.paragraphs[0]; para.paragraph_format.space_after=Pt(2); para.paragraph_format.space_before=Pt(2); para.paragraph_format.line_spacing=1.0
                        if article:
                            para.paragraph_format.keep_with_next=j<len(data)-1
                            if j and ci>0 and re.fullmatch(r'[0-9.,%±/ +\-]+',v): para.alignment=WD_ALIGN_PARAGRAPH.RIGHT
                        for rr in para.runs:
                            rr.font.size=Pt(9); rr.bold=(j==0); rr.font.name=normal.font.name
                        if j==0:
                            sh=OxmlElement('w:shd'); sh.set(qn('w:fill'),'E2EAF3'); cell._tc.get_or_add_tcPr().append(sh)
                continue
            if line.startswith('!['):
                f=re.search(r'\(([^)]+)\)',line).group(1); pic=root/'outputs/figures'/Path(f).name; d.add_picture(str(pic),width=Inches(4.6 if Path(f).name=='07_confusion.png' else 5.0)); d.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER; d.paragraphs[-1].paragraph_format.keep_with_next=True; continue
            if line.startswith('#'):
                if line.startswith('# Model Card —') or line=='# Laporan visualisasi dan analisis kesalahan': continue
                level=min(len(line)-len(line.lstrip('#')),3); heading=d.add_heading(line.lstrip('# ').strip(),level=level); heading.paragraph_format.page_break_before=pagebreak; pagebreak=False; continue
            text=line.replace('**','').replace('`','').strip('*'); para=d.add_paragraph(text);
            if article and line.startswith('**Tabel '):
                para.paragraph_format.keep_with_next=True; para.paragraph_format.space_before=Pt(6); para.runs[0].bold=True; para.runs[0].font.size=Pt(10)
            if article and (line.startswith('Sumber:') or line.startswith('Catatan.')):
                para.runs[0].font.size=Pt(9); para.paragraph_format.space_after=Pt(6)
            if article and not (line.startswith('**Tabel ') or line.startswith('Sumber:') or line.startswith('Catatan.') or line.startswith('*') or line.startswith('[')):
                para.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY 
            if line.startswith('*') and not line.startswith('**'): para.alignment=WD_ALIGN_PARAGRAPH.CENTER; para.runs[0].italic=True; para.runs[0].font.size=Pt(9)
        d.save(root/path)
    make_doc('Draf Metode dan Hasil Artikel UAS',method+'\n<!-- pagebreak -->\n'+result,'article/Draf_Metode_dan_Hasil_Artikel_UAS_P14.docx',True)
    if not article_only:
        make_doc('Model Card P14',card,'docs/Model_Card_P14.docx')
        make_doc('Laporan Visualisasi dan Analisis Kesalahan',analysis,'docs/Analisis_Visualisasi_dan_Kesalahan.docx')
    print('Luaran mendalam dibuat dari CSV dan manifest aktual.')
