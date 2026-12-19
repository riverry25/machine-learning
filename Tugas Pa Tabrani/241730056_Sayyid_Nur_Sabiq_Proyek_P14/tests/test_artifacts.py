from pathlib import Path
import json, numpy as np, pandas as pd
from src.verify_artifacts import verify, ROOT

def test_full_artifact_consistency(): verify(ROOT)
def test_no_raw_data_in_submission_tree():
    # A local CSV is allowed for reproduction; packaging excludes it.
    assert 'data/raw/*' in (ROOT/'.gitignore').read_text()
    assert 'data\',\'raw' in (ROOT/'scripts/package_submission.py').read_text()
def test_final_manifest_split():
    m=json.loads((ROOT/'outputs/models/final_model_manifest.json').read_text()); p=json.loads((ROOT/'data/processed/split_manifest.json').read_text()); assert m['n_tuning']+m['n_calibration']==p['development']; assert p['overlap_after_filter']==0

def test_subgroup_confusion_totals():
    s=pd.read_csv(ROOT/'outputs/tables/06_subgroups.csv'); assert (s.N==s.TP+s.FN+s.FP+s.TN).all(); assert np.allclose(s.Recall,s.TP/(s.TP+s.FN)); assert np.allclose(s.FPR,s.FP/(s.FP+s.TN))
def test_historical_confusion_and_cost():
    r=pd.read_csv(ROOT/'outputs/tables/04_historical_selected.csv').iloc[0]; assert r.Cost_USD==20*r.FP+120*r.FN; assert np.isclose(r.Recall,r.TP/(r.TP+r.FN)); assert np.isclose(r.Precision,r.TP/(r.TP+r.FP))
