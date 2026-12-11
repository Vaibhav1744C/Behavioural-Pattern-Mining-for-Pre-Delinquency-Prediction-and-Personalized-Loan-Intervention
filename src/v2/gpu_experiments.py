"""GPU tree comparison and chronological evaluation."""
import pickle,time
import numpy as np,pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from src.v2.common import ROOT,FEATURES,load_cohort,config,metrics,choose_threshold,write_json
from src.models.xgboost_behavioural import preprocess_features,build_preprocessor
def main():
    cfg=config()
    f=load_cohort().sort_values('loan_id').reset_index(drop=True)
    ctx=pd.read_parquet(ROOT/'data/processed/v2/context_a0.6_g0.23.parquet')
    f=f.merge(ctx,on='loan_id',validate='one_to_one')
    split=pd.read_parquet(ROOT/'reports/v2/split_manifest.parquet').set_index('loan_id').split
    membership=f.loan_id.map(split)
    X=preprocess_features(f.drop(columns=['loan_id','split','early_default']))
    y=f.early_default.astype(int)
    rows=[]
    def train(name,features,fit,val,test):
        started=time.monotonic()
        params=dict(cfg['xgboost']);params['device']='cuda'
        model=Pipeline([('prep',build_preprocessor(features.iloc[fit])),('clf',XGBClassifier(**params,random_state=42,n_jobs=6))])
        model.fit(features.iloc[fit],y.iloc[fit])
        threshold=choose_threshold(y.iloc[val],model.predict_proba(features.iloc[val])[:,1])
        result=dict(name=name,**metrics(y.iloc[test],model.predict_proba(features.iloc[test])[:,1],threshold),
                    training_seconds=time.monotonic()-started,fit_rows=len(fit),validation_rows=len(val),test_rows=len(test),device='cuda')
        with (ROOT/'models/v2'/f'{name}.pkl').open('wb') as stream:pickle.dump(model,stream)
        write_json(ROOT/'reports/v2'/f'{name}.json',result)
        rows.append(result);print(result,flush=True)
    fit,val,test=[np.flatnonzero(membership.eq(s)) for s in ['train','validation','test']]
    train('gpu_static',X.drop(columns=FEATURES),fit,val,test)
    train('gpu_behavioural',X,fit,val,test)
    dates=pd.to_datetime(f.issue_d,format='%b-%Y',errors='coerce')
    eligible=f.term.astype(str).str.contains('36')
    older=np.flatnonzero(eligible & dates.le('2015-12-31'))
    future=np.flatnonzero(eligible & dates.dt.year.eq(2016))
    fit,val=train_test_split(older,test_size=.2,random_state=42,stratify=y.iloc[older])
    # Chronological generator uses historical fitting-only stress scaling.
    from src.v2.experiments import stress_values,make_context
    mask=np.zeros(len(f),bool);mask[fit]=True
    stress=stress_values(f,mask)
    context=make_context(f,stress,.6,.23,ROOT/'data/processed/v2/context_chronological.parquet')
    temporal=X.drop(columns=FEATURES).join(context.set_index('loan_id').loc[f.loan_id,FEATURES].reset_index(drop=True))
    train('oot_static',temporal.drop(columns=FEATURES),fit,val,future)
    train('oot_behavioural',temporal,fit,val,future)
    write_json(ROOT/'reports/v2/out_of_time.json',{'results':rows[-2:],'protocol':'36-month resolved loans, fitting and validation through 2015, test issued in 2016','caveat':'Resolved-loan filtering can introduce selection and censoring bias. Behaviour is synthetic.'})
    pd.DataFrame(rows).to_csv(ROOT/'reports/v2/gpu_model_comparison.csv',index=False)
if __name__=='__main__':main()
