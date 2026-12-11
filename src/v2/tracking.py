"""SQLite-backed local tracking, with artifact paths independent of the shell cwd."""
import os
from contextlib import contextmanager

from .common import ROOT


def setup():
    import mlflow
    root = ROOT / 'mlruns'
    root.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get('MLFLOW_TRACKING_URI', 'sqlite:///' + (root/'mlflow.db').as_posix()))
    return mlflow


@contextmanager
def start_run(experiment, params, name=None):
    mlflow = setup()
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(ROOT/'mlruns/artifacts'/experiment).as_uri())
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        mlflow.set_tags({'behaviour': 'synthetic', 'agents': 'rule-based', 'scope': 'research-demo'})
        yield run


def log_metrics(values):
    setup().log_metrics({k: float(v) for k, v in values.items() if isinstance(v, (float, int))})


def log_model(model, name):
    import mlflow.sklearn
    return mlflow.sklearn.log_model(model, name='model', registered_model_name=name,
        pip_requirements=['scikit-learn==1.7.2', 'xgboost==3.2.0', 'numpy==2.2.6', 'pandas==2.3.3'])


def registry():
    from mlflow import MlflowClient
    setup()
    return [{'name': m.name, 'aliases': dict(m.aliases), 'versions': [
        {'version': v.version, 'run_id': v.run_id} for v in MlflowClient().search_model_versions(f"name='{m.name}'")
    ]} for m in MlflowClient().search_registered_models()]
