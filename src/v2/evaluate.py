"""Calibration, SHAP perturbation checks, surrogate fidelity and descriptive drift."""
import json
import pickle

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.tree import DecisionTreeRegressor
import xgboost as xgb

from src.models.xgboost_behavioural import preprocess_features
from .common import ROOT, FEATURES, load_cohort, metrics, choose_threshold, write_json


def psi(reference, current, bins=10):
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    reference, current = reference[np.isfinite(reference)], current[np.isfinite(current)]
    if len(reference) == 0 or len(current) == 0:
        return None
    if np.ptp(reference) == 0:
        epsilon = max(abs(reference[0])*1e-6,1e-9)
        interior = np.array([reference[0]-epsilon,reference[0]+epsilon])
    else:
        interior = np.unique(np.quantile(reference, np.linspace(0,1,bins+1)[1:-1]))
    edges = np.r_[-np.inf, interior, np.inf]
    p = np.histogram(reference, bins=edges)[0].astype(float)+0.5
    q = np.histogram(current, bins=edges)[0].astype(float)+0.5
    p, q = p/p.sum(), q/q.sum()
    return float(np.sum((q-p)*np.log(q/p)))


def main():
    out = ROOT/'reports/v2'
    frame = load_cohort().sort_values('loan_id').reset_index(drop=True)
    ctx = pd.read_parquet(ROOT/'data/processed/v2/context_a0.6_g0.23.parquet')
    frame = frame.merge(ctx, on='loan_id', validate='one_to_one')
    split = pd.read_parquet(out/'split_manifest.parquet').set_index('loan_id').split
    membership = frame.loan_id.map(split)
    fit, val, test = [np.flatnonzero(membership.eq(label)) for label in ['train','validation','test']]
    X = preprocess_features(frame.drop(columns=['loan_id','split','early_default']))
    y = frame.early_default.to_numpy()
    with (ROOT/'models/v2/behavioural.pkl').open('rb') as stream:
        model = pickle.load(stream)
    pv = model.predict_proba(X.iloc[val])[:,1]
    pt = model.predict_proba(X.iloc[test])[:,1]
    calibrator = IsotonicRegression(out_of_bounds='clip').fit(pv, y[val])
    calibrated = calibrator.predict(pt)
    curve = lambda p: dict(zip(['observed','predicted'], [v.tolist() for v in calibration_curve(y[test],p,n_bins=10,strategy='quantile')]))
    result = {'fit': 'isotonic on validation only; held-out test evaluation',
        'before': metrics(y[test],pt,choose_threshold(y[val],pv)),
        'after': metrics(y[test],calibrated,choose_threshold(y[val],calibrator.predict(pv))),
        'reliability_before': curve(pt), 'reliability_after': curve(calibrated),
        'serving': 'Demo continues to display uncalibrated scores explicitly; calibration is an evaluation artifact.'}
    write_json(out/'calibration.json', result)
    with (ROOT/'models/v2/calibrator.pkl').open('wb') as stream:
        pickle.dump(calibrator,stream)

    # Train-derived neutral values; fixed held-out sample, identical rows for all perturbations.
    rng = np.random.default_rng(42)
    sample = np.sort(rng.choice(test, min(5000,len(test)),replace=False))
    prep, clf = model.named_steps['prep'], model.named_steps['clf']
    zfit = prep.transform(X.iloc[fit])
    ztest = prep.transform(X.iloc[sample])
    neutral = np.median(zfit,axis=0)
    shap = clf.get_booster().predict(xgb.DMatrix(ztest),pred_contribs=True)[:,:-1]
    rank = np.argsort(-np.abs(shap),axis=1)
    base_p = clf.predict_proba(ztest)[:,1]
    base_auc = roc_auc_score(y[sample],base_p)
    rows = []
    for k in [1,3,5]:
        perturbed = ztest.copy()
        ix = rank[:,:k]
        perturbed[np.arange(len(ztest))[:,None],ix] = neutral[ix]
        top_p = clf.predict_proba(perturbed)[:,1]
        random_auc, random_delta = [], []
        for _ in range(20):
            ix = np.argsort(rng.random(ztest.shape),axis=1)[:,:k]
            random = ztest.copy()
            random[np.arange(len(ztest))[:,None],ix] = neutral[ix]
            rp = clf.predict_proba(random)[:,1]
            random_auc.append(base_auc-roc_auc_score(y[sample],rp))
            random_delta.append(float(np.abs(base_p-rp).mean()))
        rows.append({'k':k,'top_shap_auc_drop':float(base_auc-roc_auc_score(y[sample],top_p)),
            'random_auc_drop_mean':float(np.mean(random_auc)), 'random_auc_drop_sd':float(np.std(random_auc)),
            'top_shap_mean_absolute_score_change':float(np.abs(base_p-top_p).mean()),
            'random_mean_absolute_score_change':float(np.mean(random_delta))})
    surrogate = DecisionTreeRegressor(max_depth=4,min_samples_leaf=200,random_state=42)
    surrogate.fit(zfit,clf.predict_proba(zfit)[:,1])
    importance = np.abs(shap).mean(axis=0)
    agreement = spearmanr(importance,surrogate.feature_importances_)
    write_json(out/'faithfulness.json', {'test_sample_rows':len(sample),'random_repeats':20,
        'method':'Replace transformed features by fitting-cohort medians; no refitting; one-hot validity not guaranteed.',
        'rows':rows, 'surrogate':'V2 depth-4 regression tree trained on fitting-cohort model scores, separate from V1 fuzzy surrogate',
        'surrogate_test_r2':float(r2_score(base_p,surrogate.predict(ztest))),
        'shap_surrogate_spearman':float(agreement.statistic) if np.isfinite(agreement.statistic) else None,
        'caveat':'Perturbation is a model sensitivity test; correlated features and off-manifold replacements limit interpretation.'})
    pd.DataFrame(rows).to_csv(out/'faithfulness.csv',index=False)

    issued = pd.to_datetime(frame.issue_d,format='%b-%Y',errors='coerce')
    older = membership.eq('train') & issued.le('2015-12-31')
    later = issued.dt.year.eq(2016)
    drift = []
    # Includes all numeric preprocessed inputs; missingness is reported separately.
    for col in X.select_dtypes(include='number').columns:
        value = psi(X.loc[older,col],X.loc[later,col])
        drift.append({'feature':col,'psi':value,'flag':value is not None and value > .2,
            'reference_missing':float(X.loc[older,col].isna().mean()),
            'current_missing':float(X.loc[later,col].isna().mean())})
    score_psi = psi(model.predict_proba(X.loc[older])[:,1],model.predict_proba(X.loc[later])[:,1])
    drift.append({'feature':'model_score','psi':score_psi,'flag':score_psi is not None and score_psi > .2})
    drift_report = {'comparison':'Descriptive distribution check: fitting borrowers issued through 2015 versus 2016 borrowers in the subsample. The model was fitted across years; this is NOT an out-of-time performance test.',
        'reference_rows':int(older.sum()),'current_rows':int(later.sum()),'threshold':.2,'features':drift}
    write_json(out/'drift.json',drift_report)
    (out/'drift.html').write_text('<!doctype html><meta charset="utf-8"><title>Distribution drift</title><h1>Descriptive drift</h1><p>'+drift_report['comparison']+'</p>'+pd.DataFrame(drift).to_html(index=False),encoding='utf-8')
    print(json.dumps({'calibration_brier_before':result['before']['brier'],
        'calibration_brier_after':result['after']['brier'],'faithfulness':rows,'drift_features':len(drift)},indent=2))


if __name__ == '__main__':
    main()
