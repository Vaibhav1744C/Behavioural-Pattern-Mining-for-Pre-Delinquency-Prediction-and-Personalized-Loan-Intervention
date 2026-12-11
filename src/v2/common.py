from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ['salary_stability_idx', 'salary_delay_trend', 'savings_slope',
            'savings_volatility', 'cashflow_compression', 'emi_stress_count', 'seq_len']
NOTICE = 'Research demo — synthetic behavioural data — not for real lending decisions.'


def config():
    return yaml.safe_load((ROOT / 'configs/lending_club.yaml').read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=lambda v:
                               v.item() if isinstance(v, np.generic) else str(v)), encoding='utf-8')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_cohort():
    cfg = config()
    ids = pd.read_parquet(ROOT / cfg['ids'])
    if ids.loan_id.duplicated().any() or set(ids.split) != {'train', 'test'}:
        raise ValueError('Invalid fixed split')
    clean = pd.read_parquet(ROOT / cfg['data_root'] / 'processed/lending_club_clean.parquet')
    if 'loan_id' not in clean:
        clean = clean.reset_index().rename(columns={'index': 'loan_id'})
    result = ids[['loan_id', 'split']].merge(clean, on='loan_id', validate='one_to_one', how='left')
    if result.early_default.isna().any():
        raise ValueError('Fixed IDs missing from clean data')
    return result


def validate_context(ctx, ids):
    if ctx.loan_id.duplicated().any() or set(ctx.loan_id) != set(ids.loan_id):
        raise ValueError('Context IDs do not match the fixed cohort')
    if not np.isfinite(ctx[FEATURES].to_numpy()).all():
        raise ValueError('Non-finite context values')
    if not ctx.seq_len.between(2, 24).all() or not (ctx.cashflow_compression > 0).all():
        raise ValueError('Invalid sequence length or cashflow compression')
    if not ((ctx.emi_stress_count >= 0) & (ctx.emi_stress_count <= ctx.seq_len)).all():
        raise ValueError('Invalid EMI count')


def metrics(y, probability, threshold=0.5):
    from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                                 precision_score, recall_score, f1_score, confusion_matrix)
    pred = np.asarray(probability) >= threshold
    return dict(roc_auc=float(roc_auc_score(y, probability)),
                pr_auc=float(average_precision_score(y, probability)),
                brier=float(brier_score_loss(y, probability)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)), threshold=float(threshold),
                confusion_matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist())


def choose_threshold(y, probability):
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])
