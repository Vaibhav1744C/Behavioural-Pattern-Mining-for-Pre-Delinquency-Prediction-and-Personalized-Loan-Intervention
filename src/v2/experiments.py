"""Controlled CPU experiments. Resume completed runs; never replace V1 artifacts."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import pickle
import shutil
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data_generation.generate_behavioural_sequences import generate_sequences_for_chunk, make_loan_rngs
from src.models.xgboost_behavioural import preprocess_features, build_preprocessor
from .common import ROOT, FEATURES, config, load_cohort, validate_context, metrics, choose_threshold, write_json, sha256
from . import tracking


def fast_context(seq):
    """Equivalent to V1's summary formulas for complete 24-month sequences."""
    seq = seq.sort_values(['loan_id', 'month'])
    if not seq.groupby('loan_id').size().eq(24).all():
        from src.features.build_features import build_context_features
        return build_context_features(seq)
    a = lambda col: seq[col].to_numpy().reshape(-1, 24)
    t = np.arange(24) - 11.5
    slope = lambda values: ((values - values.mean(axis=1)[:, None]) * t).sum(axis=1) / (t*t).sum()
    sal, savings, spend = a('salary_credit'), a('savings_balance'), a('discretionary_spend')
    mean = sal.mean(axis=1)
    tail = spend[:, 12:].mean(axis=1)
    return pd.DataFrame({'loan_id': seq.loan_id.to_numpy()[::24],
        'salary_stability_idx': np.round(np.divide(sal.std(axis=1), mean, out=np.zeros_like(mean), where=mean > 0), 6),
        'salary_delay_trend': np.round(slope(a('salary_delay_days')), 6),
        'savings_slope': np.round(slope(savings), 6),
        'savings_volatility': np.round(savings.std(axis=1), 2),
        'cashflow_compression': np.round(np.divide(spend[:, :12].mean(axis=1), tail, out=np.ones_like(tail), where=tail != 0), 6),
        'emi_stress_count': np.isin(a('emi_status'), ['delayed', 'missed']).sum(axis=1), 'seq_len': 24})


def stress_values(frame, fit_mask):
    """Use training-only scaling, avoiding V1's chunk-dependent min/max values."""
    values = pd.DataFrame({
        'dti': pd.to_numeric(frame.dti, errors='coerce'),
        'revol_util': pd.to_numeric(frame.revol_util.astype(str).str.replace('%', '', regex=False), errors='coerce'),
        'grade': frame.grade.map({g: i for i, g in enumerate('ABCDEFG', 1)})}).fillna(0)
    train = values.loc[fit_mask]
    scaled = ((values - train.min()) / (train.max() - train.min() + 1e-9)).clip(0, 1)
    return scaled.to_numpy() @ np.array([0.4, 0.35, 0.25])


def make_context(frame, stress, alpha, gap, out, chunk_size=2000):
    if out.exists():
        ctx = pd.read_parquet(out)
        validate_context(ctx, frame)
        return ctx
    if shutil.disk_usage(ROOT).free < 3 * 1024**3:
        raise RuntimeError('Less than 3 GB free disk')
    parts = []
    for start in range(0, len(frame), chunk_size):
        chunk = frame.iloc[start:start+chunk_size].copy()
        chunk['term'] = pd.to_numeric(chunk.term.astype(str).str.replace('months', '', regex=False).str.strip())
        seq = generate_sequences_for_chunk(chunk, alpha, 0.12 + gap, 0.12, 24, 10,
            make_loan_rngs(42, chunk.loan_id.to_numpy()), static_stress_override=stress[start:start+len(chunk)])
        parts.append(fast_context(seq))
        if start % 20000 == 0:
            print(f'context alpha={alpha} gap={gap}: {start+len(chunk):,}/{len(frame):,}', flush=True)
    ctx = pd.concat(parts, ignore_index=True)
    validate_context(ctx, frame)
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx.to_parquet(out, index=False)
    return ctx


def fit_run(name, X, y, fit, val, test, cfg, out, model_dir, protocol, offline):
    target = out / f'{name}.json'
    if target.exists():
        saved = json.loads(target.read_text())
        if saved['protocol_sha256'] != protocol:
            raise ValueError('Existing experiment has different configuration; choose a new --output directory')
        return saved
    model = Pipeline([('prep', build_preprocessor(X.iloc[fit])),
        ('clf', XGBClassifier(**cfg['xgboost'], random_state=cfg['seed'], n_jobs=cfg['threads']))])
    started = time.monotonic()
    with (nullcontext(None) if offline else tracking.start_run('v2_cpu', {'name': name, 'seed': cfg['seed'], 'protocol': protocol,
        'fit_rows': len(fit), 'validation_rows': len(val), 'test_rows': len(test)}, name)) as run:
        model.fit(X.iloc[fit], y.iloc[fit])
        pv = model.predict_proba(X.iloc[val])[:, 1]
        threshold = choose_threshold(y.iloc[val], pv)
        pt = model.predict_proba(X.iloc[test])[:, 1]
        result = dict(name=name, **metrics(y.iloc[test], pt, threshold),
            validation_auc=metrics(y.iloc[val], pv)['roc_auc'],
            train_seconds=time.monotonic()-started, fit_rows=len(fit), validation_rows=len(val), test_rows=len(test),
            input_features=len(X.columns), protocol_sha256=protocol, mlflow_run_id=run.info.run_id if run else None)
        if run:
            tracking.log_metrics(result)
        model_dir.mkdir(parents=True, exist_ok=True)
        with (model_dir/f'{name}.pkl').open('wb') as stream:
            pickle.dump(model, stream)
        pd.DataFrame({'row': test, 'y_true': y.iloc[test].to_numpy(), 'probability': pt}).to_parquet(out/f'{name}_predictions.parquet', index=False)
        if run:
            tracking.setup().log_artifact(str(model_dir/f'{name}.pkl'), 'pipeline')
        if run and name in ('static', 'behavioural'):
            tracking.log_model(model, name+'_xgb_v2')
        write_json(target, result)
        if run:
            tracking.setup().log_artifact(str(target))
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='reports/v2')
    parser.add_argument('--limit', type=int, help='Smoke run only; never use this as full-cohort evidence')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--offline', action='store_true', help='Save local evidence without MLflow')
    args = parser.parse_args()
    cfg = config()
    out = ROOT / args.output
    if args.limit and args.output == 'reports/v2':
        raise ValueError('--limit requires a separate --output directory')
    out.mkdir(parents=True, exist_ok=True)
    frame = load_cohort().sort_values('loan_id').reset_index(drop=True)
    if args.limit:
        frame = frame.groupby('split', group_keys=False).sample(n=args.limit//2, random_state=42).sort_values('loan_id').reset_index(drop=True)
    train = np.flatnonzero(frame.split.eq('train'))
    test = np.flatnonzero(frame.split.eq('test'))
    fit, val = train_test_split(train, test_size=cfg['validation_fraction'], random_state=42, stratify=frame.early_default.iloc[train])
    split = frame[['loan_id', 'split']].copy()
    split.loc[val, 'split'] = 'validation'
    split.to_parquet(out/'split_manifest.parquet', index=False)
    import hashlib
    protocol = hashlib.sha256((json.dumps(cfg, sort_keys=True) + sha256(out/'split_manifest.parquet') + sha256(__file__)).encode()).hexdigest()
    write_json(out/'protocol.json', {'sha256': protocol, 'config': cfg, 'rows': len(frame),
        'generator': 'V2 training-only static-stress scaling; grade and percentage inputs parsed; seed keyed by borrower ID',
        'comparison': 'All V2 models use identical fit/validation/test IDs; not directly comparable with V1 training size',
        'threshold': 'best F1 on validation only', 'sequences': 'Generated in memory in chunks; only context summaries retained'})
    X = preprocess_features(frame.drop(columns=['loan_id', 'split', 'early_default']))
    y = frame.early_default.astype(int)
    model_dir = ROOT/'models/v2' if not args.limit else out/'models'
    ctx_dir = ROOT/'data/processed/v2' if not args.limit else out/'context'
    stress = stress_values(frame, frame.index.isin(fit))
    if args.prepare_only:
        for alpha, gap in [(0.6, g) for g in cfg['gaps']] + [(a, 0.23) for a in (0.3, 0.9)]:
            make_context(frame, stress, alpha, gap, ctx_dir/f'context_a{alpha}_g{gap:.2f}.parquet')
        return
    static = fit_run('static', X, y, fit, val, test, cfg, out, model_dir, protocol, args.offline)
    sensitivity, ablation = [], [dict(variant='static', **static)]
    for gap in cfg['gaps']:
        name = 'behavioural' if gap == 0.23 else f'gap_{gap:.2f}'
        ctx = make_context(frame, stress, cfg['alpha'], gap, ctx_dir/f'context_a0.6_g{gap:.2f}.parquet')
        xb = X.join(ctx.set_index('loan_id').loc[frame.loan_id, FEATURES].reset_index(drop=True))
        result = fit_run(name, xb, y, fit, val, test, cfg, out, model_dir, protocol, args.offline)
        sensitivity.append(dict(gap=gap, alpha=0.6, seed=42, p_shock_nondefault=0.12,
            lift=result['roc_auc']-static['roc_auc'], **result))
        pd.DataFrame(sensitivity).to_csv(out/'sensitivity.csv', index=False)
        if gap == 0:
            # Paired bootstrap uses the exact same held-out borrowers for both predictions.
            from sklearn.metrics import roc_auc_score
            p0 = pd.read_parquet(out/'static_predictions.parquet').probability.to_numpy()
            p1 = pd.read_parquet(out/f'{name}_predictions.parquet').probability.to_numpy()
            yt = y.iloc[test].to_numpy()
            rng = np.random.default_rng(42)
            lifts = []
            for _ in range(200):
                ix = rng.integers(0, len(yt), len(yt))
                lifts.append(roc_auc_score(yt[ix], p1[ix])-roc_auc_score(yt[ix], p0[ix]))
            write_json(out/'null_control.json', {'lift': sensitivity[-1]['lift'],
                'paired_bootstrap_95_ci': np.quantile(lifts, [0.025, 0.975]).tolist(),
                'resamples': 200, 'p_shock_default': 0.12, 'p_shock_nondefault': 0.12,
                'interpretation': 'Equal probabilities remove the explicit label-conditioned shock gap; finite-sample lift is not constrained to zero.'})
        if gap == 0.23:
            ablation.append(dict(variant='static_plus_7', **result))
            ablation.append(dict(variant='behavioural_without_issue_d', **fit_run(
                'behavioural_no_issue_d', xb.drop(columns=['issue_d']), y, fit, val, test, cfg, out, model_dir, protocol, args.offline)))
    ablation.append(dict(variant='static_without_issue_d', **fit_run('static_no_issue_d',
        X.drop(columns=['issue_d']), y, fit, val, test, cfg, out, model_dir, protocol, args.offline)))
    for alpha in (0.3, 0.9):
        ctx = make_context(frame, stress, alpha, 0.23, ctx_dir/f'context_a{alpha}_g0.23.parquet')
        xb = X.join(ctx.set_index('loan_id').loc[frame.loan_id, FEATURES].reset_index(drop=True))
        result = fit_run(f'alpha_{alpha}', xb, y, fit, val, test, cfg, out, model_dir, protocol, args.offline)
        ablation.append(dict(variant=f'alpha_{alpha}', **result))
    pd.DataFrame(ablation).to_csv(out/'ablation.csv', index=False)
    import plotly.express as px
    fig = px.line(pd.DataFrame(sensitivity), x='gap', y='lift', markers=True,
                  title='Controlled synthetic shock-gap sensitivity (fixed seed and cohort)')
    fig.write_html(out/'sensitivity.html', include_plotlyjs=True)
    if not args.offline:
        write_json(out/'registry.json', tracking.registry())
    print('CPU sweep and ablations complete', flush=True)


if __name__ == '__main__':
    main()
