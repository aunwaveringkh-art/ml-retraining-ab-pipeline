import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

LOG_PATH = '/home/user/ml-retraining-ab-pipeline/logs/ab_requests.csv'

df = pd.read_csv(
    LOG_PATH,
    names=['ts', 'user_id', 'version', 'features', 'prediction', 'true_label'],
    skiprows=1,
)
df['prediction'] = pd.to_numeric(df['prediction'], errors='coerce')
df['true_label'] = pd.to_numeric(df['true_label'], errors='coerce')
df = df.dropna(subset=['prediction'])

a = df[df.version == 'A']
b = df[df.version == 'B']

def eval_model(group, name):
    y_true = group['true_label']
    y_pred = group['prediction']
    valid = y_true.notna()
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    if len(y_true) == 0:
        print(f'{name}: нет true_label для расчёта метрик')
        return

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    print(f'=== Модель {name} (n={len(y_true)}) ===')
    print(f'Accuracy:  {acc:.4f}')
    print(f'Precision: {prec:.4f}')
    print(f'Recall:    {rec:.4f}')
    print(f'F1-score:  {f1:.4f}')
    print('Confusion matrix:\n', cm)

    if len(set(y_true)) == 2:
        try:
            auc = roc_auc_score(y_true, y_pred)
            print(f'ROC-AUC:   {auc:.4f}')
        except Exception:
            pass

eval_model(a, 'A (Production)')
eval_model(b, 'B (Staging)')

if len(a) > 1 and len(b) > 1:
    t_stat, p_value = stats.ttest_ind(a.prediction, b.prediction, equal_var=False)
    print(f'\nt-тест (средние предсказания): t={t_stat:.4f}, p-value={p_value:.4f}')
    print('Статистическая значимость:', 'есть (p < 0.05)' if p_value < 0.05 else 'нет (p >= 0.05)')

    contingency = pd.crosstab(df.version, df.prediction)
    chi2, p_chi, _, _ = stats.chi2_contingency(contingency)
    print(f'Chi-square (распределение классов): chi2={chi2:.4f}, p-value={p_chi:.4f}')
    print('Вывод:', 'Можно переводить B в Production' if p_chi >= 0.05 else 'Оставить A в Production')
