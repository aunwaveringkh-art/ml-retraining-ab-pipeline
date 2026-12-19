from airflow import DAG
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.operators.dummy import DummyOperator
from datetime import datetime
import pandas as pd
import numpy as np
import os

PROJECT_DIR = '/home/user/ml-retraining-ab-pipeline'
THRESHOLD = float(os.getenv('DRIFT_THRESHOLD', '0.2'))

def calculate_psi(expected, actual, buckets=10):
    breakpoints = np.arange(0, buckets + 1) / buckets * 100
    breakpoints = np.percentile(expected, breakpoints)

    expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)

    # защита от деления на ноль
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)

    psi = np.sum((actual_percents - expected_percents) *
                 np.log(actual_percents / expected_percents))
    return psi

def check_drift(**context):
    ref = pd.read_csv(os.path.join(PROJECT_DIR, 'data', 'reference.csv'))
    cur = pd.read_csv(os.path.join(PROJECT_DIR, 'data', 'current.csv'))

    psi_values = {}
    for col in ref.select_dtypes(include=[np.number]).columns:
        if col == 'target':
            continue
        psi_values[col] = calculate_psi(ref[col].values, cur[col].values)

    max_psi = max(psi_values.values())
    context['ti'].xcom_push(key='max_psi', value=max_psi)
    # условный переход: retrain только при drift > threshold
    return 'retrain' if max_psi > THRESHOLD else 'skip_retraining'

def run_retrain():
    import sys
    sys.path.append(PROJECT_DIR)
    import train_pycaret
    train_pycaret.run_training()

def run_register():
    import sys
    sys.path.append(PROJECT_DIR)
    import mlflow_register
    mlflow_register.register_staging()

with DAG(
    'ml_retraining_pipeline',
    schedule_interval='@daily',
    start_date=datetime(2024, 1, 1),
    catchup=False,
) as dag:

    drift_check = BranchPythonOperator(
        task_id='check_drift',
        python_callable=check_drift,
    )

    retrain = PythonOperator(
        task_id='retrain',
        python_callable=run_retrain,
    )

    skip = DummyOperator(task_id='skip_retraining')

    register = PythonOperator(
        task_id='register_model',
        python_callable=run_register,
    )

    drift_check >> [retrain, skip]
    retrain >> register
