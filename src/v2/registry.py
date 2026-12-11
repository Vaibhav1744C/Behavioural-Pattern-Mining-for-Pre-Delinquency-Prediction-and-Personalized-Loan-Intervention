"""Backfill historical evidence; promote only comparable validation results."""
import argparse
import json
import pickle

from .common import ROOT, sha256, write_json
from . import tracking


def promote(name, version, margin=0.0):
    if margin < 0:
        raise ValueError('Promotion margin must be nonnegative')
    from mlflow import MlflowClient
    tracking.setup()
    client = MlflowClient()
    candidate = client.get_model_version(name, str(version))
    run = client.get_run(candidate.run_id)
    metric = run.data.metrics.get('validation_auc')
    protocol = run.data.params.get('protocol')
    if metric is None or protocol is None:
        raise ValueError('Candidate requires validation_auc and protocol; historical test-only runs cannot be promoted')
    aliases = client.get_registered_model(name).aliases
    if 'champion' in aliases:
        current = client.get_model_version(name, aliases['champion'])
        baseline = client.get_run(current.run_id)
        if baseline.data.params.get('protocol') != protocol:
            raise ValueError('Promotion refused: validation protocols differ')
        if metric <= baseline.data.metrics['validation_auc'] + margin:
            raise ValueError('Candidate does not exceed current validation AUC by the required margin')
    client.set_registered_model_alias(name, 'champion', str(version))
    return {'name':name,'version':str(version),'validation_auc':metric,'alias':'champion'}


def backfill():
    mlflow = tracking.setup()
    for name, report, model in [
        ('static_xgb_v1','baseline_subsample_results.json','xgb_baseline_subsample_pipeline.pkl'),
        ('behavioural_xgb_v1','xgboost_behavioural_results_subsample.json','xgb_behavioural_pipeline_subsample.pkl'),
        ('lstm_v1','lstm_results.json','lstm_best.pt')]:
        source = ROOT/'reports'/report
        digest = sha256(source)
        experiment = mlflow.get_experiment_by_name('v1_history')
        if experiment and not mlflow.search_runs([experiment.experiment_id],filter_string=f"tags.source_sha256 = '{digest}'").empty:
            continue
        with tracking.start_run('v1_history',{'report':report},name):
            mlflow.set_tags({'source_sha256':digest,'snapshot':'v1-midsem','model_artifact_present':str((ROOT/'src/models'/model).exists())})
            data = json.loads(source.read_text())
            tracking.log_metrics(data['results'][0])
            mlflow.log_artifact(str(source),'historical_report')
            if model.endswith('.pkl') and (ROOT/'src/models'/model).exists():
                with (ROOT/'src/models'/model).open('rb') as stream:
                    tracking.log_model(pickle.load(stream),name)
    write_json(ROOT/'reports/v2/registry.json', tracking.registry())
    print(json.dumps(tracking.registry(),indent=2))


def import_cpu_runs():
    """Import locally recorded CPU runs after installing MLflow."""
    out = ROOT / 'reports/v2'
    mlflow = tracking.setup()
    for path in sorted(out.glob('*.json')):
        result = json.loads(path.read_text())
        if not isinstance(result, dict) or not result.get('protocol_sha256') or result.get('mlflow_run_id'):
            continue
        name = result['name']
        model_path = ROOT / 'models/v2' / f'{name}.pkl'
        with tracking.start_run('v2_cpu', {'name': name, 'protocol': result['protocol_sha256']}, name) as run:
            tracking.log_metrics(result)
            mlflow.log_artifact(str(model_path), 'pipeline')
            if name in ('static', 'behavioural'):
                with model_path.open('rb') as stream:
                    tracking.log_model(pickle.load(stream), name+'_xgb_v2')
            result['mlflow_run_id'] = run.info.run_id
            write_json(path, result)
            mlflow.log_artifact(str(path))
    write_json(out/'registry.json', tracking.registry())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['backfill','promote','import-cpu'])
    parser.add_argument('--name')
    parser.add_argument('--version')
    parser.add_argument('--margin',type=float,default=0.0)
    args = parser.parse_args()
    if args.command == 'import-cpu':
        import_cpu_runs()
    elif args.command == 'backfill':
        backfill()
    else:
        if not args.name or not args.version:
            parser.error('promote requires --name and --version')
        print(json.dumps(promote(args.name,args.version,args.margin)))
