import mlflow
from mlflow.tracking import MlflowClient
import os

MLFLOW_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
MODEL_NAME = os.getenv('MODEL_NAME', 'retraining_model')

def register_staging(run_id=None):
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient()

    if run_id is None:
        experiment = client.get_experiment_by_name('retraining_experiments')
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=['start_time DESC'],
            max_results=1,
        )
        run_id = runs[0].info.run_id

    model_uri = f'runs:/{run_id}/best_model'
    result = mlflow.register_model(model_uri, MODEL_NAME)

    # перевод в Staging только после проверки метрик
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=result.version,
        stage='Staging',
        archive_existing_versions=False,
    )
    return result.version

def promote_to_production(version):
    # вызывается только после успешного A/B теста
    client = MlflowClient()
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=version,
        stage='Production',
    )
