import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.v2.common import FEATURES, validate_context, choose_threshold
from src.v2.experiments import fast_context, stress_values
from src.data_generation.generate_behavioural_sequences import generate_sequences_for_chunk, make_loan_rngs
from src.features.build_features import build_context_features
from src.agents.agent4_intervene import run
from src.v2.scoring import tier, counterfactual


def fixture(n=12):
    return pd.DataFrame({'loan_id': np.arange(n), 'annual_inc': np.linspace(30000, 90000, n),
        'term': 36, 'early_default': np.arange(n) % 2, 'grade': ['A','C','F']*(n//3),
        'dti': np.linspace(1, 35, n), 'revol_util': ['20%','40%','70%']*(n//3)})


def generate(frame, p1=0.35, p0=0.12, stress=None):
    return generate_sequences_for_chunk(frame, .6, p1, p0, 24, 10,
        make_loan_rngs(42, frame.loan_id.to_numpy()), static_stress_override=stress)


class ResearchTests(unittest.TestCase):
    def test_context_matches_original(self):
        seq = generate(fixture())
        actual = fast_context(seq)
        pd.testing.assert_frame_equal(actual, build_context_features(seq), check_dtype=False)
        validate_context(actual, fixture())
        self.assertEqual(set(actual.columns), {'loan_id', *FEATURES})

    def test_null_label_independence_and_no_flat_sequences(self):
        frame = fixture()
        a = generate(frame, .12, .12)
        frame.early_default = 1-frame.early_default
        b = generate(frame, .12, .12)
        pd.testing.assert_frame_equal(a, b)
        self.assertTrue(a.groupby('loan_id').salary_credit.std().gt(0).all())
        self.assertTrue(a.groupby('loan_id').size().eq(24).all())

    def test_chunk_independence(self):
        frame = fixture()
        stress = stress_values(frame, frame.index < 8)
        full = generate(frame, stress=stress)
        chunked = pd.concat([generate(frame.iloc[:6], stress=stress[:6]), generate(frame.iloc[6:], stress=stress[6:])], ignore_index=True)
        pd.testing.assert_frame_equal(full, chunked)

    def test_scaling_never_fits_test_rows(self):
        frame = fixture()
        a = stress_values(frame, frame.index < 8)
        frame.loc[8:, 'dti'] = 1e9
        b = stress_values(frame, frame.index < 8)
        np.testing.assert_array_equal(a[:8], b[:8])

    def test_shock_rates(self):
        from src.data_generation.generate_behavioural_sequences import build_shock_stress
        n = 10000
        _, flags = build_shock_stress(n, np.full(n, 24), np.full(n, .35), np.random.default_rng(42), 24)
        self.assertLess(abs(flags.mean()-.35), .02)

    def test_context_rejects_bad_ids(self):
        ctx = fast_context(generate(fixture()))
        ctx.loc[0, 'loan_id'] = ctx.loc[1, 'loan_id']
        with self.assertRaises(ValueError):
            validate_context(ctx, fixture())

    def test_all_agent_rules_and_determinism(self):
        cases = [('Very High', [], 'VH_EMI_RM_01'), ('High', ['emi_stress_count'], 'H_EMI_02'),
            ('High', ['salary_delay_trend'], 'H_SALARY_CALL_03'), ('High', [], 'H_DEFAULT_CALL_04'),
            ('Medium', [], 'M_COUNSELLING_05'), ('Low', [], 'L_STANDARD_06')]
        for risk, names, expected in cases:
            args = ({'output': {'tier': risk}}, {'output': {'display_drivers': [{'feature': n} for n in names]}})
            self.assertEqual(run(*args)['rule_applied'], expected)
            self.assertEqual(run(*args), run(*args))

    def test_threshold_uses_supplied_validation_labels(self):
        self.assertEqual(choose_threshold([0,0,1,1], [.1,.2,.3,.4]), .3)

    def test_tiers_use_fixed_reference(self):
        self.assertEqual(tier(.9, np.linspace(0,1,10001))[0], 'Very High')
        self.assertEqual(tier(.2, np.linspace(0,1,10001))[0], 'Low')

    def test_drift_detects_constant_feature_shift(self):
        from src.v2.evaluate import psi
        self.assertEqual(psi(np.ones(100),np.ones(100)),0)
        self.assertGreater(psi(np.ones(100),np.full(100,2)),.2)
        self.assertIsNone(psi([],[]))

    def test_counterfactual_changes_only_allowed_features(self):
        class Model:
            def predict_proba(self, X):
                p = X.emi_stress_count.to_numpy()/24
                return np.column_stack([1-p, p])
        X = pd.DataFrame({'emi_stress_count':[23.], 'salary_delay_trend':[.2],
                          'savings_slope':[-10.], 'cashflow_compression':[1.4], 'annual_inc':[50000.]})
        bounds = {'emi_stress_count':[0,24], 'salary_delay_trend':[0,.2],
                  'savings_slope':[-20,20], 'cashflow_compression':[1,1.5]}
        original = X.copy()
        result = counterfactual(Model(), X, np.linspace(0,1,1001), bounds)
        self.assertTrue(result['found'])
        self.assertNotIn('annual_inc', result['changes'])
        pd.testing.assert_frame_equal(X, original)


class LocalArtifactTests(unittest.TestCase):
    def test_saved_full_baseline_regression(self):
        from src.v2.common import ROOT
        from sklearn.metrics import roc_auc_score
        import pickle
        path = ROOT/'src/models/xgb_baseline_pipeline.pkl'
        if not path.exists() or not (ROOT/'data/processed/X_test.parquet').exists():
            self.skipTest('Saved V1 model/data intentionally absent in CI')
        with path.open('rb') as stream:
            model = pickle.load(stream)
        X = pd.read_parquet(ROOT/'data/processed/X_test.parquet')
        y = pd.read_parquet(ROOT/'data/processed/y_test.parquet').iloc[:,0]
        # Batch inference keeps peak memory low on review laptops.
        p = np.concatenate([model.predict_proba(X.iloc[i:i+10000])[:,1] for i in range(0,len(X),10000)])
        self.assertLess(abs(roc_auc_score(y,p)-.7345), .002)

    def test_cleaned_data_has_no_leakage(self):
        from src.v2.common import ROOT
        import pyarrow.parquet as pq
        path = ROOT/'data/processed/lending_club_clean.parquet'
        if not path.exists():
            self.skipTest('Large data intentionally absent in CI')
        audit = pd.read_csv(ROOT/'reports/cleaning_audit.csv')
        dropped = set(audit.loc[audit.reason.str.startswith('leaky:'), 'column'])
        self.assertFalse(dropped & set(pq.ParquetFile(path).schema_arrow.names))
        features = set(pq.ParquetFile(ROOT/'data/processed/X_test.parquet').schema_arrow.names)
        self.assertFalse(dropped & features)
        self.assertNotIn('early_default', features)

    def test_lstm_masking(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch intentionally excluded from CPU demo CI')
        from src.models.lstm_model import LSTMPredictor
        torch.manual_seed(42)
        model = LSTMPredictor().eval()
        with torch.no_grad():
            logits, attention = model(torch.randn(3,24,7), torch.randn(3,6), torch.tensor([24,10,2]))
        self.assertEqual(tuple(logits.shape), (3,))  # Actual V1 contract, not the plan's (B,1).
        self.assertTrue(torch.all(attention[1,10:] == 0))
        self.assertTrue(torch.all(attention[2,2:] == 0))


if __name__ == '__main__':
    unittest.main()
