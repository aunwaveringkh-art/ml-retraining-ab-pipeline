# ml-retraining-ab-pipeline

Пайплайн автоматического переобучения ML-модели при обнаружении data drift: Airflow → PyCaret AutoML → MLflow Registry → Flask A/B роутер → статистический анализ.

## Структура

- `dags/retraining_dag.py` — Airflow DAG: проверка drift, запуск retraining, регистрация модели
- `train_pycaret.py` — AutoML: setup, compare_models, save_model, логирование в MLflow
- `mlflow_register.py` — регистрация модели в MLflow Registry (Staging / Production)
- `app.py` — Flask-роутер для A/B теста с логированием
- `analyze_ab.py` — анализ метрик A/B теста, t-тест и chi-square
- `.env` — конфигурация
- `logs/` — логи запросов и метрик
- `models/` — сохранённые модели
- `data/` — reference и current датасеты

## Этапы работы

1. **Мониторинг drift и retraining (`dags/retraining_dag.py`)**
   - Airflow DAG `ml_retraining_pipeline` запускается по расписанию (`@daily`).
   - `check_drift` считает PSI между `data/reference.csv` и `data/current.csv` по числовым признакам.
   - При `PSI > 0.2` (`DRIFT_THRESHOLD` в `.env`) через `BranchPythonOperator` запускается ветка `retrain`, иначе `skip_retraining`.

2. **AutoML с PyCaret (`train_pycaret.py`)**
   - `setup(log_experiment=True)` логирует эксперименты и гиперпараметры в MLflow.
   - `compare_models(sort='AUC')` автоматически перебирает алгоритмы и выбирает лучшую модель.
   - `save_model` сохраняет `models/best_model.pkl`, метрики пишутся в `logs/best_model_metrics.csv`.

3. **Регистрация в MLflow (`mlflow_register.py`)**
   - Модель регистрируется в MLflow Model Registry под именем `retraining_model`.
   - После обучения версия переводится в стадию `Staging`.
   - После успешного A/B теста версия переводится в `Production`, старые версии архивируются.

4. **A/B тест через Flask (`app.py`)**
   - Эндпоинт `POST /predict` принимает `user_id`, `features`, `true_label`.
   - Роутинг по `user_id` с долей трафика B из `TRAFFIC_B_SHARE` (`.env`, 50/50).
   - Логируются timestamp, `user_id`, версия модели, признаки, предсказание и истинная метка в `logs/ab_requests.csv`.

5. **Анализ результатов (`analyze_ab.py`)**
   - Считаются Accuracy, Precision, Recall, F1-score, Confusion Matrix для A и B.
   - Проверяется статистическая значимость: t-тест для средних предсказаний и chi-square для распределения классов.

## Результаты A/B теста

Тест: 30 запросов, по 15 на модель A (Production) и B (Staging), 3 класса Iris.

| Метрика | Модель A (Production) | Модель B (Staging) |
|---|---|---|
| Accuracy | 1.0000 | 1.0000 |
| Precision (macro) | 1.0000 | 1.0000 |
| Recall (macro) | 1.0000 | 1.0000 |
| F1-score (macro) | 1.0000 | 1.0000 |
| Confusion matrix | [[5,0,0],[0,4,0],[0,0,6]] | [[5,0,0],[0,6,0],[0,0,4]] |

Статистическая проверка:
- t-тест (средние предсказания): `t = 0.4335`, `p-value = 0.6680`
- Chi-square (распределение классов): `chi2 = 0.8000`, `p-value = 0.6703`
- Порог значимости `p < 0.05` не достигнут — статистически значимой разницы между A и B нет.

## Вывод

Модель B не уступает текущей Production-модели A по ML-метрикам и статистически значимых различий не выявлено. Модель B (версия 2) переведена в стадию `Production` в MLflow Registry, версия 1 переведена в `Archived`.

## Запуск

```bash
source venv/bin/activate
export AIRFLOW_HOME=~/airflow
export AIRFLOW__CORE__DAGS_FOLDER=~/ml-retraining-ab-pipeline/dags
mlflow server --host 0.0.0.0 --port 5000 &
airflow standalone &
airflow dags trigger ml_retraining_pipeline
python app.py &
python analyze_ab.py
```
