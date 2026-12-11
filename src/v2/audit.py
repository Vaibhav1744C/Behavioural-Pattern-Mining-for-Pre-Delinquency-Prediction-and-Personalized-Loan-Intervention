"""Read-only V1 audit; all generated evidence goes under reports/v2."""
import json
import platform
import subprocess

import pandas as pd
import pyarrow.parquet as pq

from .common import ROOT, FEATURES, sha256, validate_context, write_json


def main():
    out = ROOT / 'reports/v2'
    out.mkdir(parents=True, exist_ok=True)
    names = ['baseline_results.json', 'baseline_subsample_results.json',
             'full_metrics_comparison.json', 'xgboost_behavioural_results.json',
             'xgboost_behavioural_results_subsample.json', 'lstm_results.json',
             'surrogate_fidelity_subsample.json', 'sensitivity_sweep.json']
    sources = {name: {'sha256': sha256(ROOT/'reports'/name),
                     'reported': json.loads((ROOT/'reports'/name).read_text())} for name in names}
    audit = pd.read_csv(ROOT/'reports/cleaning_audit.csv')
    metadata = pq.ParquetFile(ROOT/'data/processed/lending_club_clean.parquet')
    ids = pd.read_parquet(ROOT/'data/processed/subsample_loan_ids.parquet')
    ctx = pd.read_parquet(ROOT/'data/processed/sequence_context_features_subsample.parquet')
    validate_context(ctx, ids)
    ctx[FEATURES].describe().to_csv(out/'context_validation.csv')
    mismatches = [
        {'item': 'Static full AUC', 'values': 'baseline_results=0.7346; full_metrics=0.7345; README=0.7345',
         'resolution': 'Distinct saved outputs; baseline_results is locally modified. No canonical full-run score asserted.'},
        {'item': 'Behavioural full AUC', 'values': 'training report=0.7686; full_metrics=0.7698',
         'resolution': 'Retain source-qualified historical values; no local full behavioural model to adjudicate.'},
        {'item': 'LSTM AUC', 'values': 'lstm_results=0.6371; full_metrics=0.6379',
         'resolution': 'Retain both. Training report has empty history and best_val_auc=0; GPU rerun deferred.'},
        {'item': 'Subsample feature report rows', 'values': f'report=50000; actual context={len(ctx)}',
         'resolution': 'Existing report describes one chunk; validate actual parquet.'},
        {'item': 'Null control protocol', 'values': 'existing=0.20/0.20; proposed=0.12/0.12',
         'resolution': 'Keep historical null; execute controlled V2 null separately.'},
        {'item': 'Sensitivity seed', 'values': 'historical sweep mixes 42/43 and nondefault probabilities',
         'resolution': 'V2 fixes seed=42 and nondefault=0.12.'},
        {'item': 'Cleaned columns', 'values': f'actual parquet={len(metadata.schema_arrow.names)}; README=71; plan mentions 85',
         'resolution': 'Actual schema is authoritative for the current data; input and encoded feature counts are separate.'},
    ]
    pd.DataFrame(mismatches).to_csv(out/'metric_mismatches.csv', index=False)
    result = {'python': platform.python_version(), 'git_head': subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'working_changes_before_v2': ['.gitignore', 'reports/baseline_results.json'],
        'sources': sources, 'cleaning': {'rows': metadata.metadata.num_rows,
        'columns': len(metadata.schema_arrow.names), 'drops_by_reason': audit.reason.value_counts().to_dict(),
        'leaky_drops': int(audit.reason.str.startswith('leaky:').sum()),
        'sparse_drops': int(audit.reason.str.contains('missing', case=False).sum())},
        'context_validation': {'rows': len(ctx), 'ids_match': True, 'finite': True},
        'metric_policy': 'Historical values retain source and cohort; V2 metrics are separate. No historical best-F1 threshold is assumed validation-selected.'}
    write_json(out/'RESULTS_SOURCE_OF_TRUTH.json', result)
    inventory = []
    for directory in ['data', 'src/models', 'dashboard/data']:
        for path in (ROOT/directory).rglob('*'):
            if path.is_file() and path.stat().st_size > 1_000_000:
                inventory.append({'path': path.relative_to(ROOT).as_posix(), 'bytes': path.stat().st_size})
    pd.DataFrame(inventory).to_csv(out/'artifact_inventory.csv', index=False)
    print(json.dumps({'cleaning': result['cleaning'], 'context_validation': result['context_validation']}, indent=2))
    print(pd.DataFrame(mismatches).to_string(index=False))


if __name__ == '__main__':
    main()
