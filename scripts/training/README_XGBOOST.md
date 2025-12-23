# Извлечение результатов XGBoost из MLflow

Если результаты XGBoost были сохранены только в MLflow, но не попали в `training_results.csv` и `training_results.json`, выполните следующие шаги:

## Шаг 1: Извлечение результатов из MLflow

Запустите скрипт для извлечения результатов:

```bash
# Активируйте виртуальное окружение (если нужно)
# source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate     # Windows

# Запустите скрипт извлечения
python scripts/training/extract_mlflow_results.py
```

Этот скрипт:
- Подключится к MLflow
- Извлечет все результаты экспериментов
- Обновит `training_results.csv` и `training_results.json`
- Добавит результаты XGBoost, если они есть в MLflow

## Шаг 2: Создание визуализаций

После извлечения результатов запустите скрипт визуализации:

```bash
python scripts/evaluation/create_model_visualizations.py
```

Этот скрипт создаст:
- Learning curves для всех моделей (включая XGBoost)
- Сравнительные графики
- Сводную таблицу топ-5 моделей

## Альтернативный способ: Переобучение

Если результаты XGBoost не были сохранены в MLflow, можно переобучить модели:

```bash
python scripts/training/retrain_failed_models.py
```

Этот скрипт:
- Переобучит XGBoost для всех эмбеддингов
- Сохранит результаты в MLflow
- Автоматически обновит `training_results.csv` и `training_results.json`

## Проверка результатов

После выполнения скриптов проверьте:

```bash
# Проверка CSV
python -c "import pandas as pd; df = pd.read_csv('experiments/reports/training_results.csv'); print('Всего моделей:', len(df)); print('Уникальные модели:', df['model'].unique())"

# Проверка JSON
python -c "import json; data = json.load(open('experiments/reports/training_results.json')); models = set([r['model'] for r in data['results']]); print('Модели в JSON:', sorted(models))"
```

## Ожидаемое количество графиков

После добавления XGBoost должно быть:
- **28 learning curves** (7 эмбеддингов × 4 модели: Logistic Regression, LightGBM, CatBoost, XGBoost)
- **6 сравнительных графиков**
- **1 сводная таблица** (top5_models.csv)

