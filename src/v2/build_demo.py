"""Package 5,000 held-out borrowers, raw inputs, SHAP, narratives and what-if searches."""
import json
import pickle
import shutil

import numpy as np
import pandas as pd

from src.models.xgboost_behavioural import preprocess_features
from src.agents.agent4_intervene import run as intervention
from .common import ROOT, FEATURES, load_cohort, sha256, write_json
from .scoring import MUTABLE, drivers, tier, counterfactual


def main():
    target = ROOT/'dashboard/data_v2'
    target.mkdir(parents=True, exist_ok=True)
    cohort = load_cohort().sort_values('loan_id').reset_index(drop=True)
    ctx = pd.read_parquet(ROOT/'data/processed/v2/context_a0.6_g0.23.parquet')
    cohort = cohort.merge(ctx, on='loan_id', validate='one_to_one')
    split = pd.read_parquet(ROOT/'reports/v2/split_manifest.parquet').set_index('loan_id').split
    fit = cohort.loan_id.map(split).eq('train')
    test = cohort.loc[cohort.split.eq('test')].sample(n=5000, random_state=42).sort_values('loan_id')
    raw_cols = [c for c in cohort if c not in ['loan_id', 'split', 'early_default', 'Unnamed: 0']]
    model_path = ROOT/'models/v2/behavioural.pkl'
    with model_path.open('rb') as stream:
        model = pickle.load(stream)
    Xfit = preprocess_features(cohort.loc[fit, raw_cols])
    # Compact empirical reference preserves fixed percentile semantics across individual requests.
    reference = np.sort(model.predict_proba(Xfit)[:, 1])
    reference = np.quantile(reference, np.linspace(0, 1, 10001))
    numeric = {c: {'nullable': bool(cohort.loc[fit, c].isna().any())}
               for c in raw_cols if pd.api.types.is_numeric_dtype(cohort[c])}
    categories = {c: sorted(cohort.loc[fit, c].dropna().astype(str).unique().tolist())
                  for c in raw_cols if c not in numeric}
    bounds = {c: [float(v) for v in cohort.loc[fit, c].quantile([0.05, 0.95]).tolist()] for c in MUTABLE}
    bounds['emi_stress_count'] = [float(np.floor(bounds['emi_stress_count'][0])), float(np.ceil(bounds['emi_stress_count'][1]))]
    schema = {'model_id': sha256(model_path), 'raw_columns': raw_cols,
              'input_columns': list(model.feature_names_in_), 'numeric': numeric, 'categorical': categories,
              'bounds': bounds, 'reference_scores': reference.tolist(), 'registry_name': 'behavioural_xgb_v2',
              'tier_reference': '10001 fit-cohort score quantiles', 'cohort': 'uniform random 5000 of frozen 60000 test IDs'}
    write_json(target/'schema.json', schema)
    shutil.copyfile(model_path, target/'model.pkl')
    model_run = json.loads((ROOT/'reports/v2/behavioural.json').read_text())['mlflow_run_id']
    if model_run:
        from .tracking import setup, registry
        from mlflow import MlflowClient
        setup()
        client = MlflowClient()
        for version in client.search_model_versions("name='behavioural_xgb_v2'"):
            if version.run_id == model_run:
                client.set_model_version_tag(version.name, version.version, 'bundle_model_sha256', schema['model_id'])
        write_json(ROOT/'reports/v2/registry.json', registry())
    test[['loan_id']+raw_cols].to_parquet(target/'borrowers.parquet', index=False)
    from .experiments import stress_values
    from src.data_generation.generate_behavioural_sequences import generate_sequences_for_chunk, make_loan_rngs
    stress = pd.Series(stress_values(cohort, fit), index=cohort.loan_id)
    sequence_parts = []
    for start in range(0, len(test), 1000):
        chunk = test.iloc[start:start+1000].copy()
        chunk['term'] = pd.to_numeric(chunk.term.astype(str).str.replace('months','',regex=False).str.strip())
        sequence_parts.append(generate_sequences_for_chunk(chunk, .6, .35, .12, 24, 10,
            make_loan_rngs(42,chunk.loan_id.to_numpy()), static_stress_override=stress.loc[chunk.loan_id].to_numpy()))
    pd.concat(sequence_parts,ignore_index=True).to_parquet(target/'sequences.parquet',index=False)
    X = preprocess_features(test[raw_cols])
    probabilities = model.predict_proba(X)[:, 1]
    shap_rows = drivers(model, X)
    records = []
    for i, (loan_id, probability, evidence) in enumerate(zip(test.loan_id, probabilities, shap_rows)):
        risk_tier, percentile = tier(float(probability), reference)
        action = intervention({'output': {'tier': risk_tier}}, {'output': {'display_drivers': evidence['display']}})['output']
        cf = counterfactual(model, X.iloc[[i]], reference, bounds)
        names = ', '.join(d['feature'] for d in evidence['display'][:3])
        records.append({'loan_id': int(loan_id), 'risk': float(probability), 'tier': risk_tier,
            'percentile': percentile, 'y_true': int(test.iloc[i].early_default), **action,
            'drivers': json.dumps(evidence['display']), 'raw_drivers': json.dumps(evidence['raw']),
            'narrative': f'{risk_tier} relative risk. Main displayed model drivers: {names}. Rule {action["rule_id"]}: {action["recommended_action"]}.',
            'counterfactual': json.dumps(cf)})
        if i % 500 == 0:
            print(f'Demo explanations {i}/5000', flush=True)
    pd.DataFrame(records).to_parquet(target/'explorer_5k.parquet', index=False)
    # Bundle compact report files so the UI needs no private/raw dataset.
    for path in (ROOT/'reports/v2').glob('*'):
        if path.suffix in ('.json', '.csv') and path.is_file():
            shutil.copyfile(path, target/path.name)
    examples = [json.loads(r['counterfactual']) | {'loan_id': r['loan_id']} for r in records if r['tier'] in ('High', 'Very High')][:5]
    write_json(ROOT/'reports/v2/counterfactual_examples.json', examples)
    print('Packaged 5000 borrowers with SHAP, narratives and bounded counterfactual searches', flush=True)


if __name__ == '__main__':
    main()
