import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

try:
    import mlflow
except ImportError:
    mlflow = None


@unittest.skipIf(mlflow is None, 'Install MLflow to check registry promotion')
class RegistryTests(unittest.TestCase):
    def test_refuses_test_only_model(self):
        from src.v2.registry import promote
        with patch('src.v2.tracking.setup'), patch('mlflow.MlflowClient') as factory:
            client = factory.return_value
            client.get_model_version.return_value = NS(run_id='candidate')
            client.get_run.return_value = NS(data=NS(metrics={'roc_auc':.9},params={}))
            with self.assertRaisesRegex(ValueError,'validation_auc'):
                promote('test','1')
            client.set_registered_model_alias.assert_not_called()

    def test_refuses_different_protocol(self):
        from src.v2.registry import promote
        with patch('src.v2.tracking.setup'), patch('mlflow.MlflowClient') as factory:
            client = factory.return_value
            client.get_model_version.return_value = NS(run_id='run')
            client.get_registered_model.return_value = NS(aliases={'champion':'1'})
            client.get_run.side_effect = [NS(data=NS(metrics={'validation_auc':.8},params={'protocol':'a'})),
                                         NS(data=NS(metrics={'validation_auc':.7},params={'protocol':'b'}))]
            with self.assertRaisesRegex(ValueError,'protocols differ'):
                promote('test','2')
            client.set_registered_model_alias.assert_not_called()

    def test_margin_is_enforced(self):
        from src.v2.registry import promote
        with patch('src.v2.tracking.setup'), patch('mlflow.MlflowClient') as factory:
            client = factory.return_value
            client.get_model_version.return_value = NS(run_id='run')
            client.get_registered_model.return_value = NS(aliases={'champion':'1'})
            client.get_run.side_effect = [NS(data=NS(metrics={'validation_auc':.801},params={'protocol':'a'})),
                                         NS(data=NS(metrics={'validation_auc':.8},params={'protocol':'a'}))]
            with self.assertRaisesRegex(ValueError,'does not exceed'):
                promote('test','2',.002)
            client.set_registered_model_alias.assert_not_called()


if __name__ == '__main__':
    unittest.main()
