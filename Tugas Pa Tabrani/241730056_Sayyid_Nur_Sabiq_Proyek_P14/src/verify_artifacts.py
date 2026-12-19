"""Check numerical and structural consistency without rerunning training."""
from pathlib import Path
import json, numpy as np, pandas as pd, nbformat
ROOT=Path(__file__).resolve().parents[1]
def verify(root=ROOT):
    root=Path(root); t=root/'outputs/tables'; read=lambda n:pd.read_csv(t/f'{n}.csv')
    s=read('01_nested_cv'); f=read('05_per_fold'); base=f[f.Policy=='Default 0.50']; ops=read('05b_threshold'); log=read('02_fit_log'); split=read('00_split_audit'); part=read('00_partitions').set_index('Partisi'); h=read('04_historical_selected'); m=json.loads((root/'outputs/models/final_model_manifest.json').read_text()); c=json.loads((root/'experiment_config.json').read_text()); p=json.loads((root/'data/processed/split_manifest.json').read_text())
    assert len(s)==5 and len(f)==100 and len(log)==25 and len(base)==25 and len(split)==5
    assert not f.duplicated(['Model','Fold','Policy']).any(); assert (split['Overlap grup']==0).all()
    assert int(split.Validation.sum())==int(part.loc['Development revisi','N'])==p['development']
    assert (split.Tuning+split.Calibration+split.Validation==p['development']).all()
    for _,r in s.iterrows():
        b=base[base.Model==r.Model]; l=log[log.Model==r.Model]; assert len(b)==5 and len(l)==5
        for col in ['ROC_AUC','AP','F1','Recall','Precision','Balanced_Acc','Brier','LogLoss']: assert np.isclose(r[col],b[col].mean())
        assert np.isclose(r.ROC_AUC_SD,b.ROC_AUC.std()) and np.isclose(r.Mean_seconds,l.Seconds.mean())
        assert r['Convergence warnings']==l['Convergence warnings'].sum()
    for _,r in ops.iterrows():
        b=f[(f.Model==r.Model)&(f.Policy==r.Policy)]; assert len(b)==5
        assert r.Cost_USD==b.Cost_USD.sum(); assert r.Folds_within_cap==(b.Flag_rate<=.4).sum(); assert np.isclose(r.Mean_Flag,b.Flag_rate.mean())
    assert (f.loc[f.Policy=='Top-K 40%','Flag_rate']<=.4).all()
    for _,r in f.iterrows(): assert r.Cost_USD==20*r.FP+120*r.FN
    assert len(h)==1 and h.iloc[0].Model==s.iloc[0].Model==m['model']==c['final_model'] and np.isclose(h.iloc[0].Threshold,m['threshold'])
    assert int(h[['TN','FP','FN','TP']].sum(axis=1).iloc[0])==p['historical_holdout']
    assert 'not independent' in m['holdout_status']; assert len(read('07_errors'))>=3
    for n in read('evidence_chain').Bukti: assert (t/n).is_file()
    assert 250<=len((root/'outputs/docs/kesimpulan.md').read_text().split())<=400
    for d in ['README.md','MODEL_CARD.md','requirements.txt','article/metode.md','article/hasil.md','article/klaim_dan_bukti.md','outputs/models/final_pipeline.joblib']: assert (root/d).is_file()
    dg=read('10_overfit_per_fold'); ds=read('10_overfit_summary'); assert len(dg)==25 and len(ds)==5 and not dg.duplicated(['Model','Fold']).any()
    joined=dg.merge(base,on=['Model','Fold'],validate='one_to_one'); assert len(joined)==25
    assert np.allclose(joined.Validation_AUC,joined.ROC_AUC) and np.allclose(joined.Validation_F1,joined.F1)
    assert np.allclose(dg.AUC_gap,dg.Train_AUC-dg.Validation_AUC) and np.allclose(dg.F1_gap,dg.Train_F1-dg.Validation_F1)
    for _,r in ds.iterrows():
        b=dg[dg.Model==r.Model]; assert len(b)==5
        for col in ['Train_AUC','Calibration_AUC','Validation_AUC','AUC_gap','Train_F1','Validation_F1','F1_gap']: assert np.isclose(r[col],b[col].mean())
        assert np.isclose(r.Max_AUC_gap,b.AUC_gap.max())
    assert (root/'outputs/figures/10_generalization_gap.png').is_file()
    nb=nbformat.read(root/'241730056_Sayyid_Nur_Sabiq_Proyek_P14.ipynb',as_version=4); nbformat.validate(nb)
    export='# Generated from the final notebook; do not edit separately.\n# Run from project root: python -m src.experiment\n\n'+'\n\n'.join(f'# %% Notebook cell {i}\n{c.source}' for i,c in enumerate(nb.cells) if c.cell_type=='code')+'\n'
    assert (root/'src/experiment.py').read_text()==export
    print('Verified: model selection, fold aggregates, costs, cap, group audit, manifest, evidence, source parity.')
if __name__=='__main__': verify()
