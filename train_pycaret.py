from pycaret.classification import setup, compare_models, save_model, pull
import pandas as pd
import os
import mlflow

PROJECT_DIR = '/home/user/ml-retraining-ab-pipeline'

def run_training():
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000'))
    df = pd.read_csv(os.getenv('DATA_PATH', os.path.join(PROJECT_DIR, 'data', 'current.csv')))
    target = os.getenv('TARGET_COLUMN', 'target')

    # автоматическое логирование всех экспериментов в MLflow
    setup(
        data=df,
        target=target,
        session_id=42,
        log_experiment=True,
        experiment_name='retraining_experiments',
        log_plots=False,
        verbose=False,
        html=False,
    )

    # автоматический перебор алгоритмов и выбор лучшей модели
    best_model = compare_models(sort='AUC', n_select=1, verbose=False)

    model_path = os.getenv('MODEL_PATH', os.path.join(PROJECT_DIR, 'models', 'best_model'))
    save_model(best_model, model_path)

    mlflow.sklearn.log_model(best_model, "best_model")

    metrics = pull()
    metrics.to_csv(os.path.join(PROJECT_DIR, 'logs', 'best_model_metrics.csv'), index=False)
    return best_model
