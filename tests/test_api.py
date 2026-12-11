"""API contract tests use injected fixtures; integration tests use the small committed demo."""
import json
import unittest
from unittest.mock import patch

try:
    from fastapi.testclient import TestClient
    from src.api.main import app
except ImportError:
    TestClient = None


@unittest.skipIf(TestClient is None, 'Install requirements-v2.txt for API tests')
class ApiContractTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_exclusive_input(self):
        for payload in [{}, {'loan_id':1,'features':{}}, {'loan_id':'1'}, {'loan_id':True}, {'loan_id':1,'extra':3}]:
            self.assertEqual(self.client.post('/score',json=payload).status_code,422)

    def test_missing_bundle_is_not_healthy(self):
        with patch('src.api.main.bundle',side_effect=FileNotFoundError()):
            self.assertEqual(self.client.get('/health').status_code,503)

    def test_unknown_loan(self):
        with patch('src.api.main.score',side_effect=KeyError('unknown')):
            self.assertEqual(self.client.post('/score',json={'loan_id':-1}).status_code,404)


@unittest.skipIf(TestClient is None, 'Install requirements-v2.txt for API tests')
class DemoIntegrationTests(unittest.TestCase):
    def setUp(self):
        from src.v2.scoring import BUNDLE
        if not (BUNDLE/'explorer_5k.parquet').exists():
            self.skipTest('Demo bundle not built')
        self.client = TestClient(app)

    def test_id_and_feature_scoring_match_packaged_predictions(self):
        import pandas as pd
        from src.v2.scoring import bundle, BUNDLE
        _, schema, borrowers, _ = bundle()
        expected = pd.read_parquet(BUNDLE/'explorer_5k.parquet').set_index('loan_id')
        self.assertEqual(len(expected),5000)
        health = self.client.get('/health')
        self.assertEqual(health.status_code,200)
        self.assertEqual(health.json()['borrowers'],5000)
        for loan_id in borrowers.index[:3]:
            raw = json.loads(borrowers.loc[[loan_id],schema['raw_columns']].to_json(orient='records'))[0]
            by_id = self.client.post('/score',json={'loan_id':int(loan_id),'counterfactual':True})
            by_features = self.client.post('/score',json={'features':raw})
            self.assertEqual(by_id.status_code,200,by_id.text)
            self.assertEqual(by_features.status_code,200,by_features.text)
            self.assertAlmostEqual(by_id.json()['risk'],by_features.json()['risk'],places=6)
            self.assertAlmostEqual(by_id.json()['risk'],expected.loc[loan_id,'risk'],places=6)
            self.assertEqual(by_id.json()['rule_id'],expected.loc[loan_id,'rule_id'])
            self.assertIn('what_would_help',by_id.json())

    def test_reject_unknown_and_incomplete_features(self):
        self.assertEqual(self.client.post('/score',json={'loan_id':-1}).status_code,404)
        self.assertEqual(self.client.post('/score',json={'features':{'annual_inc':50000}}).status_code,422)


if __name__ == '__main__':
    unittest.main()
