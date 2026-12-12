"""Shared local/API inference with a self-contained trusted demo bundle."""
from __future__ import annotations

import itertools
import json
import os
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.models.xgboost_behavioural import preprocess_features
from src.agents.agent4_intervene import run as intervention
from src.agents.common import clean_display_drivers
from .common import ROOT, NOTICE, sha256

TIERS = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
MUTABLE = ['emi_stress_count', 'salary_delay_trend', 'savings_slope', 'cashflow_compression']
BUNDLE = Path(os.environ.get('BPM_BUNDLE_DIR', str(ROOT/'dashboard/data_v2')))


def tier(score, reference):
    percentile = float(np.searchsorted(reference, score, side='right') / len(reference))
    return TIERS[int(np.searchsorted([0.125, 0.375, 0.625, 0.875], percentile, side='left'))], percentile


@lru_cache(maxsize=1)
def _patch_imputers(model):
    """Fix sklearn 1.7→1.8 rename: _fill_dtype → _fit_dtype on SimpleImputer."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    objects = []
    if hasattr(model, 'named_steps'):
        objects = list(model.named_steps.values())
    for obj in objects:
        if isinstance(obj, ColumnTransformer):
            for _, transformer, _ in obj.transformers_:
                if isinstance(transformer, Pipeline):
                    for step in transformer.named_steps.values():
                        if isinstance(step, SimpleImputer):
                            if hasattr(step, '_fill_dtype') and not hasattr(step, '_fit_dtype'):
                                step._fit_dtype = step._fill_dtype
                            elif hasattr(step, '_fit_dtype') and not hasattr(step, '_fill_dtype'):
                                step._fill_dtype = step._fit_dtype


def bundle():
    metadata = json.loads((BUNDLE/'schema.json').read_text())
    if sha256(BUNDLE/'model.pkl') != metadata['model_id']:
        raise ValueError('Demo model checksum differs from its schema/reference bundle')
    with (BUNDLE/'model.pkl').open('rb') as stream:
        model = pickle.load(stream)  # Only the locally built, trusted model artifact.
    _patch_imputers(model)
    if os.environ.get('BPM_USE_REGISTRY') == '1':
        from .tracking import setup
        from mlflow import MlflowClient
        import mlflow.sklearn
        setup()
        # Explicit opt-in: the registry model must match the bundled schema/reference.
        version = MlflowClient().get_model_version_by_alias(metadata['registry_name'], 'champion')
        if version.tags.get('bundle_model_sha256') != metadata['model_id']:
            raise ValueError('Registry version has no matching demo reference bundle; rebuild the bundle')
        model = mlflow.sklearn.load_model(f"models:/{metadata['registry_name']}@champion")
        if list(model.feature_names_in_) != metadata['input_columns']:
            raise ValueError('Registry model schema differs from demo bundle; rebuild the bundle')
    borrowers = pd.read_parquet(BUNDLE/'borrowers.parquet').set_index('loan_id')
    reference = np.asarray(metadata['reference_scores'])
    return model, metadata, borrowers, reference


def raw_frame(features, schema):
    expected = set(schema['raw_columns'])
    missing, extra = expected - set(features), set(features) - expected
    if missing or extra:
        raise ValueError(f'Feature schema mismatch. Missing: {sorted(missing)}; unexpected: {sorted(extra)}')
    frame = pd.DataFrame([features], columns=schema['raw_columns'])
    for name, info in schema['numeric'].items():
        value = features[name]
        if value is None and info['nullable']:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f'{name} must be a finite number' + (' or null' if info['nullable'] else ''))
    for name, choices in schema['categorical'].items():
        if features[name] is not None and features[name] not in choices:
            raise ValueError(f'Unsupported value for {name}')
    for name in ['seq_len', 'emi_stress_count']:
        if features[name] != int(features[name]):
            raise ValueError(f'{name} must be an integer')
    if not 2 <= features['seq_len'] <= 24 or not 0 <= features['emi_stress_count'] <= features['seq_len']:
        raise ValueError('Invalid sequence length or EMI stress count')
    if features['cashflow_compression'] <= 0:
        raise ValueError('cashflow_compression must be positive')
    return frame.where(frame.notna(), np.nan)


def drivers(model, X, count=5):
    values = model.named_steps['prep'].transform(X)
    names = model.named_steps['prep'].get_feature_names_out()
    contributions = model.named_steps['clf'].get_booster().predict(xgb.DMatrix(values), pred_contribs=True)[:, :-1]
    results = []
    for row in contributions:
        ordered = [{'feature': str(names[i]), 'shap_value': float(row[i])} for i in np.argsort(-np.abs(row))]
        results.append({'raw': ordered[:count], 'display': clean_display_drivers(ordered)[:count]})
    return results


def counterfactual(model, X, reference, bounds):
    original_score = float(model.predict_proba(X)[0, 1])
    original_tier, _ = tier(original_score, reference)
    result = {'original_score': original_score, 'original_tier': original_tier,
              'found': False, 'changes': {}, 'new_score': original_score, 'new_tier': original_tier,
              'interpretation': 'Model what-if within training-derived bounds; not a causal intervention or financial recommendation.'}
    if original_tier not in ['High', 'Very High']:
        result['reason'] = 'Search applies to High and Very High tiers only'
        return result
    original = X.iloc[0]
    options = []
    for col in MUTABLE:
        current = float(original[col])
        target = bounds[col][1] if col == 'savings_slope' else bounds[col][0]
        # No movement in an adverse direction, including outside the training quantiles.
        target = max(current, target) if col == 'savings_slope' else min(current, target)
        levels = [current, current + (target-current)*0.5, target]
        if col == 'emi_stress_count':
            levels = [float(round(v)) for v in levels]
        options.append(sorted(set(levels)))
    candidates = list(itertools.product(*options))
    altered = pd.concat([X]*len(candidates), ignore_index=True)
    altered.loc[:, MUTABLE] = np.asarray(candidates)
    probabilities = model.predict_proba(altered)[:, 1]
    target_tier = TIERS.index(original_tier)-1
    possible = []
    for i, score in enumerate(probabilities):
        new_tier, _ = tier(float(score), reference)
        if TIERS.index(new_tier) <= target_tier and score < original_score:
            cost = sum(abs(altered.iloc[i][c]-original[c])/max(bounds[c][1]-bounds[c][0], 1e-9) for c in MUTABLE)
            possible.append((cost, float(score), i, new_tier))
    if possible:
        cost, score, i, new_tier = min(possible)
        changes = {c: {'from': float(original[c]), 'to': float(altered.iloc[i][c])}
                   for c in MUTABLE if original[c] != altered.iloc[i][c]}
        result.update(found=True, changes=changes, new_score=score, new_tier=new_tier, normalized_cost=float(cost))
    else:
        result['reason'] = 'No lower-tier candidate in the bounded deterministic grid'
    return result


def score(loan_id=None, features=None, include_counterfactual=False):
    if (loan_id is None) == (features is None):
        raise ValueError('Provide exactly one of loan_id or features')
    model, schema, borrowers, reference = bundle()
    if loan_id is not None:
        if loan_id not in borrowers.index:
            raise KeyError(f'Unknown demo loan_id: {loan_id}')
        raw = borrowers.loc[[loan_id], schema['raw_columns']].reset_index(drop=True)
    else:
        raw = raw_frame(features, schema)
    X = preprocess_features(raw)
    probability = float(model.predict_proba(X)[0, 1])
    risk_tier, percentile = tier(probability, reference)
    evidence = drivers(model, X)[0]
    action = intervention({'output': {'tier': risk_tier}}, {'output': {'display_drivers': evidence['display']}})['output']
    result = {'loan_id': loan_id, 'risk': probability, 'tier': risk_tier, 'percentile': percentile,
              'drivers': evidence['display'], 'raw_drivers': evidence['raw'], **action,
              'model_id': schema['model_id'], 'notice': NOTICE,
              'tier_basis': 'Fixed fit-cohort score percentiles; scores are uncalibrated'}
    if include_counterfactual:
        result['what_would_help'] = counterfactual(model, X, reference, schema['bounds'])
    return result
