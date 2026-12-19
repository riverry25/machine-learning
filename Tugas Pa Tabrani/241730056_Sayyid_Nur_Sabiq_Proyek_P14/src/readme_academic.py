from pathlib import Path
import pandas as pd

def generate_readme(root):
    root=Path(root); t=root/'outputs/tables'; r=(root/'docs/readme_template.md').read_text(); s=pd.read_csv(t/'01_nested_cv.csv'); h=pd.read_csv(t/'04_historical_selected.csv').iloc[0]; d=pd.read_csv(t/'10_overfit_summary.csv'); best=d.set_index('Model').loc[h.Model]
    def f(x): return f'{x:.4f}'.replace('.',',')
    rows=['| Model | ROC-AUC (mean ± SD) | AP | F1-score |','|---|---:|---:|---:|']+[f'| {a.Model} | {f(a.ROC_AUC)} ± {f(a.ROC_AUC_SD)} | {f(a.AP)} | {f(a.F1)} |' for a in s.itertuples()]
    start=r.index('| Model | ROC-AUC (mean ± SD)'); end=r.index('\n\nSumber:',start); r=r[:start]+'\n'.join(rows)+r[end:]
    start=r.index('| Metrik historical holdout'); end=r.index('\n\nSumber:',start)
    data=[('Model terpilih',h.Model),('Threshold',f'{h.Threshold:.2f}'),('ROC-AUC',f(h.ROC_AUC)),('Average Precision',f(h.AP)),('F1-score',f(h.F1)),('Recall',f'{h.Recall:.2%}'),('Precision',f'{h.Precision:.2%}'),('Proporsi ditandai churn',f'{h.Flag_rate:.2%}')]
    r=r[:start]+'| Metrik historical holdout | Nilai |\n|---|---:|\n'+'\n'.join(f'| {k} | {v} |' for k,v in data)+r[end:]
    detail='| Model | AUC tuning | AUC validation | Gap AUC | Gap F1 |\n|---|---:|---:|---:|---:|\n'+'\n'.join(f'| {a.Model} | {f(a.Train_AUC)} | {f(a.Validation_AUC)} | {f(a.AUC_gap)} | {f(a.F1_gap)} |' for a in d.itertuples())
    r=r.replace('## 6. Struktur folder proyek',f'### 5.4 Diagnosis overfitting\n\n{detail}\n\nSumber: `outputs/tables/10_overfit_summary.csv`; lima outer fold development. Gap {h.Model} = {f(best.AUC_gap)}. Gap kecil bukan jaminan bebas overfitting; F1 memakai threshold 0,50. Lihat `outputs/figures/10_generalization_gap.png`.\n\n## 6. Struktur folder proyek')
    r=r.replace('sembilan visualisasi','sepuluh visualisasi').replace('9 gambar','10 gambar').replace('9 grafik','10 grafik').replace('Gunakan versi panduan Google Drive yang diperbarui. Skrip regenerasi dapat menulis ulang README; gunakan salinan kerja dan periksa kembali dokumen serta angka sesudah regenerasi.','Gunakan salinan kerja; README dan dokumen hasil dibangun ulang oleh skrip sinkronisasi.')
    r=r.replace('eksperimen revisi sebelumnya telah menghasilkan output yang tersimpan. Instalasi lingkungan bersih, unduhan otomatis, prosedur Colab, dan Run All penuh setelah pengembangan dokumentasi belum diuji ulang secara menyeluruh.','lihat `docs/verification_report.md` untuk status eksekusi aktual. Instalasi lingkungan bersih, unduhan otomatis, dan prosedur Colab belum diuji secara independen.')
    r+='\n## 8. Pengumpulan\nKetentuan Google Classroom: `241730056_Sayyid_Nur_Sabiq_Proyek_P14.zip`. Kumpulkan paket utuh; jangan sertakan CSV mentah, `.venv`, atau kredensial.\n'
    (root/'README.md').write_text(r,encoding='utf-8')
