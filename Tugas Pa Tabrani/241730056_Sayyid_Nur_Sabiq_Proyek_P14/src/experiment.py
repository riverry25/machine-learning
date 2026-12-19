# Generated from the final notebook; do not edit separately.
# Run from project root: python -m src.experiment

# %% Notebook cell 10
import os, platform, random, hashlib, json, time, warnings, urllib.request, importlib.metadata as im
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np, pandas as pd, sklearn, scipy, matplotlib, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedGroupKFold, GridSearchCV, ParameterGrid
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, balanced_accuracy_score, brier_score_loss, log_loss, confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.calibration import calibration_curve
from sklearn.exceptions import ConvergenceWarning
from joblib import dump, parallel_backend
from threadpoolctl import threadpool_limits
SEED=42; CAP=.4; FP=20; FN=120; random.seed(SEED); np.random.seed(SEED)
ROOT=Path.cwd(); RAW=ROOT/'data/raw/Telco-Customer-Churn.csv'
if ROOT.name=='notebooks': ROOT=ROOT.parent; RAW=ROOT/'data/raw/Telco-Customer-Churn.csv'
OUT=ROOT/'outputs'
for d in ['tables','figures','models','docs']: (OUT/d).mkdir(parents=True,exist_ok=True)
packages=['numpy','pandas','scipy','scikit-learn','matplotlib','joblib','threadpoolctl','ipykernel']
versions={'python':platform.python_version(),'seed':SEED,**{x:im.version(x) for x in packages}}
print(json.dumps(versions,indent=2)); (OUT/'environment.json').write_text(json.dumps(versions,indent=2)); (OUT/'requirements.txt').write_text(''.join(f'{x}=={versions[x]}\n' for x in packages))
def table(df,name,title,interp,limit):
    df.to_csv(OUT/'tables'/f'{name}.csv',index=False); display(Markdown('**'+title+'**')); display(df.round(4)); display(Markdown('**Interpretasi:** '+interp+'  \n**Batasan:** '+limit))
def figure(name,interp,limit):
    plt.tight_layout(); plt.savefig(OUT/'figures'/f'{name}.png',dpi=130,bbox_inches='tight'); plt.show(); plt.close(); display(Markdown('**Interpretasi:** '+interp+'  \n**Batasan:** '+limit))

# %% Notebook cell 17
URL='https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'
EXPECTED='16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91'
def sha(raw): return hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest().upper()
if not RAW.exists():
    RAW.parent.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(URL,timeout=60) as r: raw=r.read()
    assert sha(raw)==EXPECTED, 'Checksum unduhan tidak sesuai'; tmp=RAW.with_suffix('.part'); tmp.write_bytes(raw); tmp.replace(RAW)
assert sha(RAW.read_bytes())==EXPECTED, 'Checksum tidak sesuai'
df=pd.read_csv(RAW); assert df.customerID.is_unique and df.Churn.notna().all() and set(df.Churn)=={'Yes','No'}
NUM=['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']; CAT=[x for x in df.columns if x not in NUM+['customerID','Churn']]
assert len(CAT)==15
df['TotalCharges']=pd.to_numeric(df.TotalCharges.astype(str).str.strip(),errors='coerce'); X=df[NUM+CAT]; y=df.Churn.eq('Yes').astype(int).to_numpy()
g=pd.util.hash_pandas_object(X,index=False).to_numpy(); profile=pd.DataFrame({'g':g,'y':y}); conflict=profile.groupby('g').y.nunique().gt(1)
quality=pd.DataFrame({'Pemeriksaan':['Baris','Kolom','Positif','Missing TotalCharges','Duplikat ID','Duplikat fitur+label tambahan','Duplikat fitur tambahan','Grup konflik','Baris grup konflik'],'Nilai':[len(df),len(df.columns),y.sum(),X.TotalCharges.isna().sum(),df.customerID.duplicated().sum(),profile.duplicated().sum(),profile.g.duplicated().sum(),conflict.sum(),profile.g.isin(conflict[conflict].index).sum()]})
print('Checksum LF valid:',EXPECTED); table(quality,'00_quality','Tabel 1. Audit seluruh snapshot','Profil berlabel konflik dipertahankan sebagai bukti ambiguitas.','Profil identik tidak membuktikan pelanggan sama.')
table(pd.DataFrame({'Fitur':NUM+CAT,'Tipe':['Numerik']*4+['Kategori']*15,'Missing':X.isna().sum().values}),'00_dictionary','Tabel 2. Kamus fitur','Fitur dipisahkan menurut jenis transformasi.','SeniorCitizen indikator biner, bukan efek kausal.')

# %% Notebook cell 19
dev0,hist=train_test_split(np.arange(len(X)),test_size=.2,random_state=SEED,stratify=y)
shared=set(g[dev0])&set(g[hist]); dev=dev0[~np.isin(g[dev0],list(shared))]; assert not set(g[dev])&set(g[hist])
xd=X.iloc[dev].reset_index(drop=True); yd=y[dev]; gd=g[dev]; xh=X.iloc[hist].reset_index(drop=True); yh=y[hist]
table(pd.DataFrame({'Partisi':['Development awal','Development revisi','Historical holdout','Development dikeluarkan'],'N':[len(dev0),len(dev),len(hist),len(dev0)-len(dev)],'Positif':[y[dev0].sum(),yd.sum(),yh.sum(),y[np.setdiff1d(dev0,dev)].sum()]}),'00_partitions','Tabel 3. Partisi historis dan revisi',f'Overlap awal {len(shared)} grup; overlap revisi nol.','Komposisi development berubah; holdout lama bukan blind test.')
plt.figure(figsize=(6,3)); plt.bar(['No','Yes'],[(yd==0).sum(),(yd==1).sum()]); plt.title('Distribusi target development'); plt.ylabel('Jumlah'); figure('01_target','Kelas tidak seimbang, AP dan recall penting.','Snapshot bukan populasi masa depan.')
plt.figure(figsize=(6,3)); xd.isna().sum().loc[lambda s:s>0].plot.bar(); plt.title('Missing value development'); plt.ylabel('Jumlah'); figure('02_missing','Imputasi dipelajari dalam setiap fold.','Missing tidak membuktikan penyebab tertentu.')
def gs(x,y,g,n,seed):
    s=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(x,y,g))
    for a,b in s:
        assert not(set(a)&set(b) or set(g[a])&set(g[b])); assert len(set(y[a]))==len(set(y[b]))==2
    return s
plan=[]; audit=[]
for f,(tr,va) in enumerate(gs(xd,yd,gd,5,SEED),1):
    a,b=gs(xd.iloc[tr],yd[tr],gd[tr],5,SEED+f)[0]; tu,ca=tr[a],tr[b]; inner=gs(xd.iloc[tu],yd[tu],gd[tu],3,SEED+f)
    assert not(set(gd[tu])&set(gd[ca]) or set(gd[tu])&set(gd[va]) or set(gd[ca])&set(gd[va])); plan.append((f,tu,ca,va,inner)); audit.append([f,len(tu),len(ca),len(va),0])
table(pd.DataFrame(audit,columns=['Fold','Tuning','Calibration','Validation','Overlap grup']),'00_split_audit','Tabel 4. Audit outer, inner dan calibration','Assertion seluruh pemisahan grup lulus.','Stratifikasi grup mendekati proporsi kelas, tidak menjamin persis sama.')

# %% Notebook cell 21
def specs():
    return {'Dummy':(DummyClassifier(strategy='most_frequent'),{}),'Logistic Regression':(LogisticRegression(max_iter=1000,random_state=SEED),{'clf__C':[.005,.01,.02,.05,.1,.2,.5,1,2,5,10,50]}),'Decision Tree':(DecisionTreeClassifier(random_state=SEED),{'clf__max_depth':[3,4,5,6],'clf__min_samples_leaf':[10,20,40]}),'MLP':(MLPClassifier(random_state=SEED,hidden_layer_sizes=(32,),max_iter=120,batch_size=128,early_stopping=False),{'clf__hidden_layer_sizes':[(16,),(32,),(64,)],'clf__alpha':[.0005,.005],'clf__learning_rate_init':[.001,.003]}),'Gradient Boosting':(GradientBoostingClassifier(random_state=SEED),{'clf__n_estimators':[50,80,120],'clf__learning_rate':[.05,.1],'clf__max_depth':[2,3]})}
def pipeline(name,senior=True,strategy='median'):
    nums=NUM if senior else [x for x in NUM if x!='SeniorCitizen']; imp=SimpleImputer(strategy='median') if strategy=='median' else SimpleImputer(strategy='constant',fill_value=0.)
    prep=ColumnTransformer([('num',Pipeline([('imp',imp),('scale',StandardScaler())]),nums),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False))]),CAT)])
    return Pipeline([('prep',prep),('clf',specs()[name][0])])
def fit(name,x,y,inner):
    est=pipeline(name); grid=specs()[name][1]; start=time.perf_counter()
    with warnings.catch_warnings(record=True) as w, threadpool_limits(limits=1):
        warnings.simplefilter('always',ConvergenceWarning)
        if grid:
            with parallel_backend('threading',n_jobs=3):
                s=GridSearchCV(est,grid,cv=inner,scoring='roc_auc',n_jobs=3,error_score='raise').fit(x,y)
            model=s.best_estimator_; params=s.best_params_
        else: model=est.fit(x,y); params={}
    return model,params,time.perf_counter()-start,sum(issubclass(a.category,ConvergenceWarning) for a in w)
def metrics(y,p,z):
    tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel(); return {'ROC_AUC':roc_auc_score(y,p),'AP':average_precision_score(y,p),'F1':f1_score(y,z,zero_division=0),'Recall':recall_score(y,z,zero_division=0),'Precision':precision_score(y,z,zero_division=0),'Balanced_Acc':balanced_accuracy_score(y,z),'Brier':brier_score_loss(y,p),'LogLoss':log_loss(y,p,labels=[0,1]),'FPR':fp/(fp+tn),'Flag_rate':np.mean(z),'Cost_USD':int(FP*fp+FN*fn),'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)}
def threshold(y,p):
    vals=[]
    for t in np.r_[np.linspace(0,1,101),np.nextafter(1.,2.)]:
        z=p>=t
        if z.mean()<=CAP: vals.append((FP*sum(z&(y==0))+FN*sum(~z&(y==1)),-t,t))
    return float(min(vals)[2])
def topk(p,order):
    z=np.zeros(len(p),int); z[np.lexsort((order,-p))[:int(CAP*len(p))]]=1; assert z.mean()<=CAP; return z
# Ringkasan konfigurasi dari objek pipeline, tanpa repr teks yang panjang.
example = pipeline('Logistic Regression')
steps = example.named_steps['prep'].transformers
lines = ['**Tabel. Konfigurasi preprocessing dan pipeline**', '', '| Jalur | Jumlah fitur | Transformasi |', '|---|---:|---|']
for name, transformer, columns in steps:
    labels = 'Numerik' if name == 'num' else 'Kategorikal'
    transforms = ' → '.join(type(obj).__name__ + (f' ({obj.strategy})' if isinstance(obj, SimpleImputer) else '') for _,obj in transformer.steps)
    lines.append(f'| {labels} | {len(columns)} | {transforms} |')
lines += ['| Estimator | — | Classifier sesuai model |', '', '**Tabel. Anggaran pencarian hyperparameter**', '', '| Model | Kandidat |', '|---|---:|']
lines += [f'| {name} | {len(list(ParameterGrid(grid)))} |' for name, (_,grid) in specs().items()]
lines += ['', 'Seluruh model memakai transformer dan fold yang sama. Statistik preprocessing dipelajari hanya dari subset fit; kategori baru diabaikan oleh OneHotEncoder. Jumlah kandidat sama untuk model aktif, tetapi tidak menjamin kompleksitas atau waktu komputasi sama.']
display(Markdown('\n'.join(lines)))

# %% Notebook cell 24
rows=[]; logs=[]; oof={}; paramlog={}; diag_rows=[]
for name in specs():
    p0=np.full(len(yd),np.nan); t0=p0.copy(); f0=np.zeros(len(yd),int); z0=np.full(len(yd),-1)
    for f,tu,ca,va,inner in plan:
        model,params,elapsed,conv=fit(name,xd.iloc[tu],yd[tu],inner); paramlog[name,f]=params
        t=threshold(yd[ca],model.predict_proba(xd.iloc[ca])[:,1]); p=model.predict_proba(xd.iloc[va])[:,1]; p0[va]=p; t0[va]=t; f0[va]=f; z0[va]=topk(p,dev[va])
        pt=model.predict_proba(xd.iloc[tu])[:,1]; pc=model.predict_proba(xd.iloc[ca])[:,1]
        ta=roc_auc_score(yd[tu],pt); vaa=roc_auc_score(yd[va],p); tf=f1_score(yd[tu],pt>=.5,zero_division=0); vf=f1_score(yd[va],p>=.5,zero_division=0)
        diag_rows.append({'Model':name,'Fold':f,'Train_AUC':ta,'Calibration_AUC':roc_auc_score(yd[ca],pc),'Validation_AUC':vaa,'AUC_gap':ta-vaa,'Train_F1':tf,'Validation_F1':vf,'F1_gap':tf-vf})
        for pol,z in [('Default 0.50',p>=.5),('Selected',p>=t),('Historical 0.30',p>=.3),('Top-K 40%',z0[va])]: rows.append({'Model':name,'Fold':f,'Policy':pol,'Threshold':t if pol=='Selected' else .5 if pol=='Default 0.50' else .3 if pol=='Historical 0.30' else np.nan,**metrics(yd[va],p,z)})
        logs.append({'Model':name,'Fold':f,'Seconds':elapsed,'Convergence warnings':conv,'Params':json.dumps(params)})
    assert np.isfinite(p0).all() and np.isfinite(t0).all() and (z0>=0).all(); oof[name]=(p0,t0,f0,z0); print('Selesai:',name,flush=True)
folds=pd.DataFrame(rows); logs=pd.DataFrame(logs); base=folds[folds.Policy=='Default 0.50']; cols=['ROC_AUC','AP','F1','Recall','Precision','Balanced_Acc','Brier','LogLoss']; summary=base.groupby('Model')[cols].mean().join(base.groupby('Model').ROC_AUC.std().rename('ROC_AUC_SD')).join(logs.groupby('Model').Seconds.mean().rename('Mean_seconds')).join(logs.groupby('Model')['Convergence warnings'].sum()).reset_index().sort_values(['ROC_AUC','AP','Model'],ascending=[False,False,True]).reset_index(drop=True); winner=summary.iloc[0].Model
folds.to_csv(OUT/'tables'/'05_per_fold.csv',index=False); logs.to_csv(OUT/'tables'/'02_fit_log.csv',index=False)
table(summary,'01_nested_cv','Tabel 5. Mean 5 outer folds, threshold 0,50','Pemilihan model hanya berdasarkan ROC-AUC, lalu AP, lalu nama.','SD deskriptif bukan CI independen; waktu bergantung lingkungan.')
table(base[['Model','Fold']+cols],'02_outer_folds','Tabel 6. Metrik tiap outer fold','Split dan pipeline sama untuk setiap model.','Fold memiliki training set yang saling tumpang tindih.'); print('Model terpilih:',winner)
diagnostic=pd.DataFrame(diag_rows)
diagnostic_summary=diagnostic.groupby('Model',as_index=False).agg(Train_AUC=('Train_AUC','mean'),Calibration_AUC=('Calibration_AUC','mean'),Validation_AUC=('Validation_AUC','mean'),AUC_gap=('AUC_gap','mean'),Max_AUC_gap=('AUC_gap','max'),Train_F1=('Train_F1','mean'),Validation_F1=('Validation_F1','mean'),F1_gap=('F1_gap','mean')).sort_values('Validation_AUC',ascending=False)
assert len(diagnostic)==25 and np.allclose(diagnostic_summary.set_index('Model').Validation_AUC.sort_index(),summary.set_index('Model').ROC_AUC.sort_index())
table(diagnostic,'10_overfit_per_fold','Tabel 6a. Diagnosis generalisasi tiap outer fold','Skor tuning in-sample dibandingkan dengan calibration dan validation estimator yang sama.','Tuning sudah dipakai untuk fit/seleksi; gap bukan bukti bebas overfitting.')
table(diagnostic_summary,'10_overfit_summary','Tabel 6b. Rata-rata diagnosis generalisasi',f"Gap AUC {winner} {diagnostic_summary.set_index('Model').loc[winner,'AUC_gap']:.4f}; bandingkan LR, DT dan MLP. Baseline konstan bukan indikasi model baik.",'Fold berkorelasi; F1 threshold 0,50; bukan generalisasi eksternal.')


# %% Notebook cell 25
plt.figure(figsize=(8,4)); plt.barh(summary.Model,summary.ROC_AUC,xerr=summary.ROC_AUC_SD); plt.gca().invert_yaxis(); plt.xlim(0,1); plt.xlabel('Mean ROC-AUC ± SD'); plt.title('Nested CV development'); figure('03_cv','Perbandingan diskriminasi terhadap baseline.','Selisih kecil bukan bukti superioritas statistik.')
for kind in ['ROC','PR','Reliability']:
    plt.figure(figsize=(6,5))
    for name,(p,t,f,z) in oof.items():
        if kind=='ROC': a,b,_=roc_curve(yd,p); plt.plot(a,b,label=name)
        elif kind=='PR': b,a,_=precision_recall_curve(yd,p); plt.plot(a,b,label=name)
        else: b,a=calibration_curve(yd,p,n_bins=10); plt.plot(a,b,marker='o',label=name)
    if kind=='ROC' or kind=='Reliability': plt.plot([0,1],[0,1],'--')
    else: plt.axhline(yd.mean(),ls='--')
    plt.xlabel({'ROC':'FPR','PR':'Recall','Reliability':'Mean probability'}[kind]); plt.ylabel({'ROC':'TPR','PR':'Precision','Reliability':'Observed fraction'}[kind]); plt.title(kind+' — pooled OOF development'); plt.legend(fontsize=8); figure(kind,'Kurva membandingkan ranking atau kesesuaian probabilitas mentah.','Pooled OOF bukan mean fold; tidak ada kalibrasi probabilitas eksplisit.')
plt.figure(figsize=(8,4)); diagnostic_summary.set_index('Model')[['AUC_gap','F1_gap']].plot.barh(ax=plt.gca()); plt.gca().invert_yaxis(); plt.axvline(0,color='black',lw=.8); plt.xlabel('Mean tuning score − outer validation score'); plt.ylabel('Model'); plt.title('Generalization gap — 5 outer folds development'); figure('10_generalization_gap','Gap positif menunjukkan penurunan dari tuning ke validation.','Tidak ada cutoff universal; gap kecil bukan jaminan bebas overfitting atau leakage.')


# %% Notebook cell 27
ops=folds.groupby(['Model','Policy'],as_index=False).agg(Cost_USD=('Cost_USD','sum'),Mean_Recall=('Recall','mean'),Mean_Precision=('Precision','mean'),Mean_Flag=('Flag_rate','mean'),Max_Flag=('Flag_rate','max'),Folds_within_cap=('Flag_rate',lambda s:int((s<=CAP).sum())))
table(ops,'05b_threshold','Tabel 7. Kebijakan outer-validation','Bandingkan biaya, recall, dan kepatuhan per fold; Top-K selalu memenuhi cap.','Asumsi biaya dan kuota bukan data operasional.')
p,t,f,z=oof[winner]; pred=(p>=t).astype(int); wops=ops[ops.Model==winner].set_index('Policy'); plt.figure(figsize=(8,4)); plt.bar(wops.index,wops.Cost_USD); plt.xticks(rotation=15); plt.ylabel('USD simulasi'); plt.title('Biaya 5 outer folds — '+winner); figure('08_cost','Biaya menggabungkan FP dan FN dengan bobot asumsi.','Tidak mengukur keuntungan bisnis nyata.')
cm=confusion_matrix(yd,pred,labels=[0,1]); plt.figure(figsize=(4,4)); plt.imshow(cm,cmap='Blues');
for i in range(2):
    for j in range(2): plt.text(j,i,str(cm[i,j]),ha='center',va='center')
plt.xticks([0,1],['No','Yes']); plt.yticks([0,1],['No','Yes']); plt.xlabel('Prediksi'); plt.ylabel('Aktual'); plt.title('OOF threshold terpilih — '+winner); figure('07_confusion','FN adalah churn yang terlewat dan FP non-churn yang ditandai.','Bukan hasil test independen.')

# %% Notebook cell 29
ft,fc=gs(xd,yd,gd,5,SEED+100)[0]; fi=gs(xd.iloc[ft],yd[ft],gd[ft],3,SEED+100); assert not(set(gd[ft])&set(gd[fc]) or set(gd[ft])&set(g[hist]) or set(gd[fc])&set(g[hist]))
final,params,seconds,conv=fit(winner,xd.iloc[ft],yd[ft],fi); thr=threshold(yd[fc],final.predict_proba(xd.iloc[fc])[:,1]); manifest={'model':winner,'params':params,'threshold':thr,'rule':'probability >= threshold','selection':'mean outer ROC_AUC then AP then model name','seed':SEED,'checksum':EXPECTED,'n_tuning':len(ft),'n_calibration':len(fc),'holdout_status':'Historical P11-P13; not independent','versions':versions,'final_fit_seconds':seconds,'final_fit_convergence_warnings':conv}
(OUT/'models'/'final_model_manifest.json').write_text(json.dumps(manifest,indent=2)); dump(final,OUT/'models'/'final_pipeline.joblib'); print(json.dumps(manifest,indent=2))
ph=final.predict_proba(xh)[:,1]; historical=pd.DataFrame([{'Model':winner,'Scope':'Historical holdout (not blind)','Threshold':thr,**metrics(yh,ph,ph>=thr)}]); table(historical,'04_historical_selected','Tabel 8. Historical holdout model terkunci','Evaluasi deskriptif setelah pemilihan berdasarkan development.','Tidak independen; jangan pakai hasil ini untuk tuning.')

# %% Notebook cell 35
def subgroup(z):
    masks={**{f'Contract={v}':xd.Contract.eq(v).to_numpy() for v in ['Month-to-month','One year','Two year']},'Tenure <=24':xd.tenure.le(24).to_numpy(),'Tenure >24':xd.tenure.gt(24).to_numpy(),'Senior=1':xd.SeniorCitizen.eq(1).to_numpy(),'Senior=0':xd.SeniorCitizen.eq(0).to_numpy(),'Fiber optic':xd.InternetService.eq('Fiber optic').to_numpy()}; rows=[]
    for s,mask in masks.items():
        tn,fp,fn,tp=confusion_matrix(yd[mask],z[mask],labels=[0,1]).ravel(); n=tp+fn; q=tp/n; den=1+1.96**2/n; mid=(q+1.96**2/(2*n))/den; half=1.96*np.sqrt(q*(1-q)/n+1.96**2/(4*n*n))/den; rows.append({'Segment':s,'N':mask.sum(),'Positive':n,'TP':tp,'FN':fn,'FP':fp,'TN':tn,'Recall':q,'Wilson_low':max(0,mid-half),'Wilson_high':min(1,mid+half),'FPR':fp/(fp+tn)})
    return pd.DataFrame(rows)
sub=subgroup(pred); table(sub,'06_subgroups','Tabel 9. Subgrup OOF, threshold per-fold','Perhatikan recall kontrak panjang dan FPR senior/non-senior.','Wilson CI deskriptif; grup/fold mungkin tidak independen, segmen tumpang tindih.')
plt.figure(figsize=(8,4)); plt.barh(sub.Segment,sub.Recall); plt.xlim(0,1); plt.xlabel('Recall'); plt.title('Recall subgrup OOF — '+winner); figure('09_subgroups','Segmen recall rendah perlu ditinjau.','Jumlah positif kecil memperbesar ketidakpastian.')
errs=[]
for label,mask,sort,cause,category,test in [('FP',(yd==0)&(pred==1),-p,'Profil non-churn mirip churn','Representasi/model','Bandingkan distribusi skor dan model sederhana'),('FN',(yd==1)&(pred==0),p,'Informasi fitur tidak cukup membedakan label','Data/model','Uji class weighting dan kontrak panjang'),('Borderline',np.ones(len(yd),bool),abs(p-t),'Margin skor terhadap threshold kecil','Threshold','Uji Top-K dan perubahan threshold pada development')]:
    ix=np.flatnonzero(mask)
    if len(ix):
        i=ix[np.argmin(sort[ix])]; errs.append({'Kasus':label,'Fold':f[i],'Aktual':yd[i],'Prediksi':pred[i],'Skor':p[i],'Threshold':t[i],'Bukti':f'Kontrak={xd.iloc[i].Contract}; margin={abs(p[i]-t[i]):.5f}','Hipotesis penyebab':cause,'Kategori':category,'Usulan uji':test})
err=pd.DataFrame(errs); table(err,'07_errors','Tabel 10. Kasus OOF anonim','Kasus ekstrem dan borderline mengilustrasikan jenis kesalahan.','Pemilihan diagnostik bukan sampel representatif; hipotesis belum kausal.'); assert len(err)>=3

# %% Notebook cell 37
sens=[]; abp=np.full(len(yd),np.nan); abz=np.zeros(len(yd),int); abauc=[]; abap=[]
with threadpool_limits(limits=1):
    for name in ['Logistic Regression','Gradient Boosting']:
        for strategy in ['median','zero']:
            for fold,tu,ca,va,inner in plan:
                model=pipeline(name,strategy=strategy).fit(xd.iloc[tu],yd[tu]); pr=model.predict_proba(xd.iloc[va])[:,1]; sens.append([name,strategy,roc_auc_score(yd[va],pr),average_precision_score(yd[va],pr)])
    for fold,tu,ca,va,inner in plan:
        model=pipeline(winner,senior=False).set_params(**paramlog[winner,fold]).fit(xd.iloc[tu],yd[tu]); at=threshold(yd[ca],model.predict_proba(xd.iloc[ca])[:,1]); pr=model.predict_proba(xd.iloc[va])[:,1]; abp[va]=pr; abz[va]=pr>=at; abauc.append(roc_auc_score(yd[va],pr)); abap.append(average_precision_score(yd[va],pr))
sens=pd.DataFrame(sens,columns=['Model','Imputation','ROC_AUC','AP']).groupby(['Model','Imputation'],as_index=False).mean(); table(sens,'03_imputation','Tabel 11. Sensitivitas imputasi development','Perbandingan estimator default median dan nol.','Bukan perbandingan tuned utama.')
s=sub.set_index('Segment'); a=subgroup(abz).set_index('Segment'); best=summary.iloc[0]; ab=pd.DataFrame([['Dengan SeniorCitizen',best.ROC_AUC,best.AP,s.loc['Senior=1','FPR'],s.loc['Senior=0','FPR']],['Tanpa SeniorCitizen',np.mean(abauc),np.mean(abap),a.loc['Senior=1','FPR'],a.loc['Senior=0','FPR']]],columns=['Kebijakan','ROC_AUC','AP','FPR_senior','FPR_non_senior']); ab['FPR_gap']=ab.FPR_senior-ab.FPR_non_senior; table(ab,'06b_ablation','Tabel 12. Ablation SeniorCitizen OOF','Bandingkan gap FPR dan diskriminasi.','Tanpa tuning ulang; fitur lain dapat menjadi proxy, tidak membuktikan kausalitas.')

# %% Notebook cell 38
r=summary.set_index('Model'); delta=r.loc['Gradient Boosting','ROC_AUC']-r.loc['Logistic Regression','ROC_AUC']; gap=s.loc['Senior=1','FPR']-s.loc['Senior=0','FPR']; capfold=int(wops.loc['Selected','Folds_within_cap']); two=s.loc['Contract=Two year','Recall']; dummy=r.loc['Dummy','ROC_AUC']
display(Markdown(f"""### Hasil negatif dan pelajaran
- Selisih GB−LR ROC-AUC {delta:+.4f}; model kompleks tidak otomatis unggul. Tidak ada uji inferensial independen.
- Threshold terpilih patuh cap {capfold}/5 fold; Top-K {int(wops.loc['Top-K 40%','Folds_within_cap'])}/5. Biaya masing-masing {wops.loc['Selected','Cost_USD']:,.0f} dan {wops.loc['Top-K 40%','Cost_USD']:,.0f} USD simulasi. Kuota keras tidak menjamin biaya lebih rendah.
- Recall kontrak dua tahun {two:.2%}; gap FPR senior {gap*100:+.2f} poin persentase. Evaluasi fairness tidak boleh hanya mengandalkan performa agregat.
- Holdout historis tidak memberikan bukti independen. Bootstrap versi lama tidak digunakan untuk mendukung hasil revisi."""))
evidence=pd.DataFrame([['C01','Model vs baseline','01_nested_cv.csv','Development CV'],['C02','GB vs LR dan waktu','01_nested_cv.csv','Development CV'],['C03','Biaya/kapasitas','05b_threshold.csv','Outer validation'],['C04','Kontrak/senior','06_subgroups.csv','OOF'],['C05','Ablation','06b_ablation.csv','OOF'],['C06','Evaluasi historis','04_historical_selected.csv','Historical holdout'],['C07','Diagnosis generalisasi AUC/F1','10_overfit_summary.csv','Development tuning vs outer validation'],['C08','Sensitivitas imputasi','03_imputation.csv','Development CV'],['C09','Warning konvergensi MLP','02_fit_log.csv','Outer tuning/refit'],['C10','Kasus FP, FN dan borderline','07_errors.csv','OOF development'],['C11','Audit overlap profil','00_split_audit.csv','Development folds']],columns=['ID','Klaim','Bukti','Partisi']); table(evidence,'evidence_chain','Tabel 13. Jejak bukti artikel','Klaim ditautkan ke bukti yang dihitung pada run ini.','Partisi menentukan ruang lingkup klaim.')

# %% Notebook cell 40
card=f"""### Model Card
1. Tujuan: klasifikasi status historis churn, bukan prediksi prospektif.
2. Data: IBM Telco Customer Churn ({len(df)} baris, 19 fitur), {URL}; checksum {EXPECTED}; izin redistribusi belum terverifikasi; snapshot tanpa timestamp, label konflik, profil identik.
3. Pengguna: mahasiswa, dosen, peneliti; konteks akademik saja.
4. Model: {winner}; pipeline imputasi, scaling, OHE; nested group CV 5×3; threshold {thr:.4f}; mean ROC-AUC {best.ROC_AUC:.4f}, AP {best.AP:.4f}. Holdout historis bukan blind test.
5. Risiko kelompok: recall kontrak dua tahun {two:.2%}; gap FPR senior {gap*100:+.2f} poin persentase. Sampel kecil dan proxy membatasi interpretasi.
6. Larangan: tidak untuk retensi, win-back, penolakan layanan atau keputusan otomatis merugikan; tidak untuk perusahaan/periode berbeda tanpa validasi baru.
7. Etika, bias, privasi: ID tidak digunakan atau diekspor; risiko penyalahgunaan skor, fitur proxy, label ambigu. Biaya hanya simulasi.
8. Monitoring (rancangan, belum produksi): periksa drift, ROC-AUC, AP, Brier, recall/FPR segmen dan cap batch pada data baru berizin bertimestamp; penurunan AUC >0,03 memicu tinjauan. Bekukan test baru sebelum pembaruan.
"""
method=f"""### Ringkasan Metode
Dataset IBM snapshot ({len(df)} baris) diverifikasi checksum; ID dan target dipisahkan. Partisi development historis 80% dipertahankan kecuali {len(dev0)-len(dev)} baris yang profilnya juga ada di holdout. Nested StratifiedGroupKFold 5×3 pada {len(yd)} baris development menggunakan calibration split terpisah. Imputasi median dan modus, StandardScaler dan OHE berada dalam pipeline. Dummy mayoritas dibandingkan dengan LR, DT, MLP dan GB; 12 kandidat per model aktif. Model dipilih berdasarkan mean ROC-AUC, AP sebagai tie-break; threshold minimum biaya FP20/FN120 dengan cap calibration 40%. Pipeline dan threshold dibekukan sebelum evaluasi historis satu model. Top-K, sensitivitas imputasi dan ablation merupakan eksperimen diagnostik development; tidak digunakan memilih ulang model. Holdout lama bukan test independen.
"""
result=f"""### Ringkasan Hasil
- **Perbandingan model:** {winner} memperoleh mean ROC-AUC {best.ROC_AUC:.4f} ± {best.ROC_AUC_SD:.4f} dan AP {best.AP:.4f}; baseline ROC-AUC {dummy:.4f}. Selisih GB–LR {delta:+.4f} tidak membuktikan keunggulan statistik (`01_nested_cv.csv`).
- **Kapasitas:** threshold terpilih memenuhi kuota pada {capfold}/5 fold; Top-K memenuhi 5/5 fold (`05b_threshold.csv`). Biaya hanya simulasi.
- **Analisis kesalahan:** recall kontrak dua tahun {two:.2%}; selisih FPR senior {gap*100:+.2f} poin persentase (`06_subgroups.csv`, `07_errors.csv`).
- **Evaluasi historis:** ROC-AUC {historical.iloc[0].ROC_AUC:.4f}, AP {historical.iloc[0].AP:.4f} (`04_historical_selected.csv`). Holdout pernah diperiksa; bukan bukti independen.

Naskah Metode dan Hasil lengkap: `article/Draf_Metode_dan_Hasil_Artikel_UAS_P14.docx`, `article/metode.md`, `article/hasil.md`. Matriks klaim dan bukti: `article/klaim_dan_bukti.md`.
"""
readme=f"""### Panduan Menjalankan Proyek
Menjalankan notebook menggunakan Google Colab
1. Buka folder proyek Tugas 14 setelah mengekstrak file ZIP.
2. Buka Google Colab.
3. Unggah file 241730056_Sayyid_Nur_Sabiq_Proyek_P14.ipynb.
4. Pilih menu Runtime → Run all dan tunggu hingga seluruh sel selesai dijalankan.
5. Periksa tabel, grafik, hasil evaluasi, analisis kesalahan, dan kesimpulan yang dihasilkan notebook.

**Catatan:** Notebook akan mengunduh dataset secara otomatis dari sumber IBM dan memeriksa integritas data sebelum menjalankan eksperimen.

Tidak diperlukan pengunggahan file tambahan selama koneksi internet dan pustaka yang dibutuhkan tersedia.

Untuk menjalankan proyek di komputer lokal atau mereproduksi lingkungan eksperimen referensi, gunakan petunjuk pada README.md dan docs/reproducibility.md.

Untuk memperoleh hasil eksperimen yang konsisten, gunakan versi pustaka sesuai requirements.txt. Durasi komputasi dapat berbeda bergantung pada perangkat dan lingkungan eksekusi yang digunakan.
"""
for name,txt in [('MODEL_CARD.md',card),('metode.md',method),('hasil.md',result),('README.md',readme)]: (OUT/'docs'/name).write_text(txt,encoding='utf-8')
for txt in [card,method,result,readme]: display(Markdown(txt))

# %% Notebook cell 42
conclusion=f"""### Jawaban: Kesimpulan
Eksperimen ini mengintegrasikan perumusan masalah, audit sumber data, preprocessing, pemodelan, validasi, analisis kesalahan dan komunikasi hasil untuk klasifikasi status historis Telco Customer Churn. Berdasarkan lima outer fold development yang dipisahkan menurut grup profil, model terpilih adalah {winner} dengan rata-rata ROC-AUC {best.ROC_AUC:.4f} dan Average Precision {best.AP:.4f}, sedangkan baseline mayoritas mencapai ROC-AUC {dummy:.4f}. Hasil ini menunjukkan bahwa fitur yang tersedia mengandung informasi untuk membedakan label historis. Selisih ROC-AUC Gradient Boosting terhadap Logistic Regression sebesar {delta:+.4f} tidak cukup untuk menyimpulkan keunggulan statistik tanpa pengujian independen. Simpangan baku outer fold merupakan gambaran variasi, bukan interval kepercayaan independen.

Pada simulasi biaya asimetris, threshold terpilih memenuhi batas flag empat puluh persen pada {capfold} dari lima fold, sedangkan Top-K memenuhi batas pada lima fold. Hasil tersebut mendukung perlunya membedakan ambang probabilitas dari kuota keras per batch. Biaya yang dihitung tidak mewakili penghematan perusahaan nyata. Audit kesalahan menunjukkan recall kontrak dua tahun sebesar {two:.2%} dan selisih FPR senior terhadap non-senior sebesar {gap*100:+.2f} poin persentase. Temuan ini perlu dibaca bersama jumlah sampel, kemungkinan proxy, dan hasil ablation; tidak dapat digunakan untuk menyimpulkan sebab akibat atau membenarkan perlakuan berbeda terhadap pelanggan.

Revisi memisahkan profil identik antarpartisi, menempatkan semua transformasi terpelajar dalam pipeline, mencatat seed dan versi, serta mengunci model sebelum evaluasi holdout historis. Namun, holdout pernah diperiksa pada P11–P13 sehingga tidak dapat disebut test independen. Snapshot tanpa timestamp, label konflik, keterbatasan lisensi redistribusi, dan tidak adanya validasi lintas perusahaan membatasi ruang lingkup penelitian. Karena itu, model hanya layak sebagai eksperimen akademik klasifikasi historis, bukan alat retensi prospektif atau pengambilan keputusan otomatis. Penelitian lanjutan perlu mendapatkan data baru yang berizin dan bertimestamp, membekukan test eksternal, mengevaluasi stabilitas serta fairness, dan menilai biaya serta batas kapasitas dengan asumsi yang dapat dipertanggungjawabkan. Seluruh klaim utama dirujukkan ke tabel yang dihasilkan dari run ini agar dapat diperiksa ulang."""
assert 250<=len(conclusion.split())<=400; display(Markdown(conclusion)); print('Jumlah kata termasuk judul:',len(conclusion.split())); (OUT/'docs'/'kesimpulan.md').write_text(conclusion,encoding='utf-8');

# %% Notebook cell 49
assert len(summary)==5 and len(folds)==100 and len(err)>=3
assert (folds.loc[folds.Policy=='Top-K 40%','Flag_rate']<=CAP).all()
assert len(historical)==1 and historical.iloc[0].Model==winner
assert (OUT/'models'/'final_pipeline.joblib').exists()
print('Pemeriksaan internal lulus; test independen belum tersedia.')
# Sinkronkan berkas proyek dari hasil run yang sama (tanpa training tambahan).
if (ROOT/'src'/'sync_artifacts.py').is_file():
    from src.sync_artifacts import synchronize
    synchronize(ROOT)
    print('Dokumentasi proyek, konfigurasi, log dan metadata tersinkron.')
else:
    print('Notebook mandiri: artefak tersedia di outputs; gunakan paket proyek untuk sinkronisasi root.')

