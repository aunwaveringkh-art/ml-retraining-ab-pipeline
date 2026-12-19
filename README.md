# ml-retraining-ab-pipeline

Пайплайн автоматического переобучения ML-модели при обнаружении data drift: Airflow -> PyCaret AutoML -> MLflow Registry -> Flask A/B роутер -> статистический анализ.

## Структура

- `dags/retraining_dag.py` — Airflow DAG: проверка drift (PSI), запуск retraining, регистрация модели
- `train_pycaret.py` — AutoML: setup, compare_models, save_model, логирование в MLflow
- `mlflow_register.py` — регистрация модели в MLflow Registry (Staging -> Production)
- `app.py` — Flask-роутер для A/B теста с логированием запросов
- `analyze_ab.py` — расчёт ML-метрик, t-тест и chi-square
- `data/` — reference и current датасеты
- `models/` — сохранённые модели (`best_model.pkl`, `model_A.pkl`, `model_B.pkl`)
- `logs/` — логи запросов и метрик
- `.env` — конфигурация параметров

## Конфигурация (.env)

```env
DRIFT_THRESHOLD=0.2
DATA_PATH=/home/user/ml-retraining-ab-pipeline/data/current.csv
REFERENCE_PATH=/home/user/ml-retraining-ab-pipeline/data/reference.csv
TARGET_COLUMN=target
MODEL_PATH=/home/user/ml-retraining-ab-pipeline/models/best_model
MLFLOW_TRACKING_URI=http://localhost:5000
MODEL_NAME=retraining_model
TRAFFIC_B_SHARE=0.5
AB_LOG_PATH=/home/user/ml-retraining-ab-pipeline/logs/ab_requests.csv
```
## Этапы работы

### 1. Мониторинг drift и retraining (`dags/retraining_dag.py`)

- DAG `ml_retraining_pipeline` запускается по расписанию (`@daily`) или вручную.
- `check_drift` считает PSI между `data/reference.csv` и `data/current.csv` по числовым признакам.
- При `PSI > 0.2` (`DRIFT_THRESHOLD`) через `BranchPythonOperator` запускается ветка `retrain`, иначе `skip_retraining`.

### 2. AutoML с PyCaret (`train_pycaret.py`)

- `setup(log_experiment=True)` логирует эксперименты и гиперпараметры в MLflow.
- `compare_models(sort='AUC')` автоматически перебирает алгоритмы и выбирает лучшую модель.
- `save_model` сохраняет `models/best_model.pkl`, метрики пишутся в `logs/best_model_metrics.csv`.

### 3. Регистрация в MLflow (`mlflow_register.py`)

- Модель регистрируется в MLflow Model Registry под именем `retraining_model`.
- После обучения версия переводится в `Staging`.
- После успешного A/B теста версия переводится в `Production`, старые версии архивируются.

### 4. A/B тест через Flask (`app.py`)

- Эндпоинт `POST /predict` принимает `user_id`, `features`, `true_label`.
- Роутинг по `user_id` с долей трафика B из `TRAFFIC_B_SHARE` (50/50).
- Логируются timestamp, `user_id`, версия модели, признаки, предсказание и истинная метка в `logs/ab_requests.csv`.

### 5. Анализ результатов (`analyze_ab.py`)

- Считаются Accuracy, Precision, Recall, F1-score, Confusion Matrix для A и B.
- Проверяется статистическая значимость: t-тест для средних предсказаний и chi-square для распределения классов.

## Запуск (WSL Ubuntu)
### 1. Активация окружения и переменных
```bash
cd ~/ml-retraining-ab-pipeline
source venv/bin/activate
export AIRFLOW_HOME=~/airflow
export AIRFLOW__CORE__DAGS_FOLDER=~/ml-retraining-ab-pipeline/dags
```

### 2. Запуск сервисов в фоне
```bash
nohup mlflow server --host 0.0.0.0 --port 5000 > logs/mlflow.log 2>&1 &
nohup airflow standalone > logs/airflow.log 2>&1 &
nohup python app.py > logs/app.log 2>&1 &
```

### 3. Проверка доступности сервисов
```bash
sleep 20
curl -s http://localhost:5000/health && echo ""
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8080
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:5001/
```

### Проверка доступности сервисов

Ожидаемый результат:

- MLflow (`5000`): `OK`
- Airflow (`8080`): `302`
- Flask (`5001`): `404` на `/` (рабочий маршрут — `POST /predict`)

Веб-интерфейсы из Windows:

- Airflow UI: `http://localhost:8080` (логин `admin`, пароль `admin`)
- MLflow UI: `http://localhost:5000`

### 4. Запуск DAG
```bash
airflow dags unpause ml_retraining_pipeline
airflow dags trigger ml_retraining_pipeline
sleep 20
airflow dags list-runs -d ml_retraining_pipeline
```
Статусы задач: check_drift — success, retrain — success, skip_retraining — skipped, register_model — success.

### 5. Отправка тестовых запросов в A/B роутер
```bash
python -c "
import urllib.request, json
samples = [
    ({'sepal_length': 5.1, 'sepal_width': 3.5, 'petal_length': 1.4, 'petal_width': 0.2}, 0),
    ({'sepal_length': 6.0, 'sepal_width': 2.9, 'petal_length': 4.5, 'petal_width': 1.5}, 1),
    ({'sepal_length': 6.5, 'sepal_width': 3.0, 'petal_length': 5.5, 'petal_width': 2.0}, 2),
]
for i in range(1, 31):
    feat, true_label = samples[i % 3]
    payload = {'user_id': i, 'features': feat, 'true_label': true_label}
    req = urllib.request.Request(
        'http://localhost:5001/predict',
        data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'}
    )
    with urllib.request.urlopen(req) as resp:
        print(i, resp.read().decode())
"
```

### 6. Анализ A/B теста
```bash
python analyze_ab.py
```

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

Модель B не уступает текущей Production-модели A по ML-метрикам и статистически значимых различий не выявлено. Версия 2 переведена в `Production` в MLflow Registry, версия 1 переведена в `Archived`.
