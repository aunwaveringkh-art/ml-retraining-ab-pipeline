# ml-retraining-ab-pipeline

Пайплайн автоматического переобучения ML-модели: мониторинг data drift, AutoML (PyCaret), регистрация в MLflow, A/B тест через Flask.

## Структура

- `dags/retraining_dag.py` — Airflow DAG: проверка drift, запуск retraining, регистрация модели
- `train_pycaret.py` — AutoML: setup, compare_models, save_model, логирование в MLflow
- `mlflow_register.py` — регистрация модели в MLflow Registry (Staging / Production)
- `app.py` — Flask-роутер для A/B теста с логированием
- `analyze_ab.py` — анализ метрик A/B теста, t-тест и chi-square
- `.env` — конфигурация
- `logs/` — логи запросов и метрик
- `models/` — сохранённая модель
