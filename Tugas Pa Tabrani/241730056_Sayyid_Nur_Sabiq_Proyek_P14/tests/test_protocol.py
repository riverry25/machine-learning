"""Test actual helper definitions without executing the expensive experiment."""
import ast
import warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedGroupKFold, ParameterGrid
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import GradientBoostingClassifier
from src.verify_artifacts import ROOT

def functions():
    # Only load function definitions from the same generated experiment source.
    tree=ast.parse((ROOT/'src/experiment.py').read_text()); wanted={'gs','specs','pipeline','threshold','topk'}
    module=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted],type_ignores=[])
    ns=dict(globals(),SEED=42,CAP=.4,FP=20,FN=120,NUM=['SeniorCitizen','tenure','MonthlyCharges','TotalCharges'],CAT=['Contract']);exec(compile(module,'<experiment helpers>','exec'),ns);return ns

def test_group_disjoint():
    g=np.repeat(np.arange(50),2);y=np.repeat(np.arange(50)%2,2);x=pd.DataFrame({'x':g}); splits=functions()['gs'](x,y,g,5,42)
    assert len(splits)==5 and all(not(set(g[a])&set(g[b])) for a,b in splits)
def test_fair_grid():
    s=functions()['specs'](); assert len(s)==5 and all(len(list(ParameterGrid(v[1])))==12 for k,v in s.items() if k!='Dummy')
def test_threshold_and_topk():
    n=functions(); y=np.array([1,0,0,1,0,1,0,0,0,1]);p=np.array([.9,.8,.7,.6,.5,.4,.3,.2,.1,.05]);t=n['threshold'](y,p); assert (p>=t).mean()<=.4; z=n['topk'](p,np.arange(len(p)));assert z.sum()==4
    assert np.array_equal(n['topk'](np.ones(10),np.arange(10)),[1,1,1,1,0,0,0,0,0,0])
def test_pipeline_fit_train_only_and_unknown():
    n=functions(); x=pd.DataFrame({'SeniorCitizen':[0,1,0,1],'tenure':[1,2,3,4],'MonthlyCharges':[10.,20.,30.,40.],'TotalCharges':[10.,40.,90.,np.nan],'Contract':['A','B','A','B']});y=[0,1,0,1]
    p=n['pipeline']('Logistic Regression').fit(x,y); pre=p.named_steps['prep']; imputer=pre.named_transformers_['num'].named_steps['imp']; assert imputer.statistics_[3]==40
    v=x.iloc[[0]].copy();v['TotalCharges']=100000.;v['Contract']='NEW'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning);assert p.predict_proba(v).shape==(1,2)
    assert imputer.statistics_[3]==40
