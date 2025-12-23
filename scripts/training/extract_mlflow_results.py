"""
Скрипт для извлечения результатов из MLflow и добавления их в training_results.csv и training_results.json.
Полезно, если результаты были сохранены только в MLflow, но не в CSV/JSON.
"""

import os
import sys
from pathlib import Path
import pandas as pd
import json
from datetime import datetime
import mlflow
from dotenv import load_dotenv

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

load_dotenv()

print("=" * 70)
print("ИЗВЛЕЧЕНИЕ РЕЗУЛЬТАТОВ ИЗ MLFLOW")
print("=" * 70)
print(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# Настройка MLflow
mlflow.set_tracking_uri(os.getenv(
    'MLFLOW_TRACKING_URI',
    'postgresql://postgres:postgres@localhost:5499/mlflow_db'
))

experiment_name = "NewsRank_Classification"
print(f"Tracking URI: {mlflow.get_tracking_uri()}")
print(f"Experiment: {experiment_name}\n")

# Получаем эксперимент
try:
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        print(f"❌ Эксперимент '{experiment_name}' не найден!")
        sys.exit(1)
    
    experiment_id = experiment.experiment_id
    print(f"✅ Найден эксперимент: {experiment_name} (ID: {experiment_id})\n")
except Exception as e:
    print(f"❌ Ошибка при получении эксперимента: {e}")
    sys.exit(1)

# Получаем все запуски
print("📊 Получение запусков из MLflow...")
runs = mlflow.search_runs(experiment_id, order_by=["start_time DESC"])

if len(runs) == 0:
    print("❌ Запуски не найдены!")
    sys.exit(1)

print(f"✅ Найдено запусков: {len(runs)}\n")

# Извлекаем результаты
extracted_results = []

for idx, run in runs.iterrows():
    run_id = run['run_id']
    run_name = run.get('tags.mlflow.runName', 'N/A')
    
    # Получаем параметры
    model_type = run.get('params.model_type', '')
    embedding_type = run.get('params.embedding_type', '')
    
    # Пропускаем, если нет нужных параметров
    if not model_type or not embedding_type:
        continue
    
    # Получаем метрики
    test_accuracy = run.get('metrics.test_accuracy', None)
    test_f1_macro = run.get('metrics.test_f1_macro', None)
    test_f1_weighted = run.get('metrics.test_f1_weighted', None)
    test_precision_macro = run.get('metrics.test_precision_macro', None)
    test_recall_macro = run.get('metrics.test_recall_macro', None)
    train_accuracy = run.get('metrics.train_accuracy', None)
    val_accuracy = run.get('metrics.val_accuracy', None)
    
    # Пропускаем, если нет основных метрик
    if test_accuracy is None or test_f1_macro is None:
        continue
    
    result = {
        'model': model_type,
        'embedding': embedding_type,
        'metrics': {
            'train_accuracy': train_accuracy if train_accuracy is not None else 1.0,
            'val_accuracy': val_accuracy if val_accuracy is not None else 0.0,
            'test_accuracy': test_accuracy,
            'test_f1_macro': test_f1_macro,
            'test_f1_weighted': test_f1_weighted if test_f1_weighted is not None else test_f1_macro,
            'test_precision_macro': test_precision_macro if test_precision_macro is not None else 0.0,
            'test_recall_macro': test_recall_macro if test_recall_macro is not None else 0.0,
        }
    }
    
    extracted_results.append(result)
    print(f"   ✅ {run_name}: Accuracy={test_accuracy:.4f}, F1={test_f1_macro:.4f}")

print(f"\n✅ Извлечено результатов: {len(extracted_results)}\n")

# Загружаем существующие результаты
reports_dir = project_root / "experiments" / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

existing_json_path = reports_dir / "training_results.json"
existing_csv_path = reports_dir / "training_results.csv"

existing_results = []
if existing_json_path.exists():
    with open(existing_json_path, 'r', encoding='utf-8') as f:
        existing_data = json.load(f)
        existing_results = existing_data.get('results', [])
    print(f"📂 Загружено существующих результатов: {len(existing_results)}")
else:
    print("📂 Существующие результаты не найдены, создаем новые файлы")

# Объединяем результаты
# Удаляем дубликаты (если модель+эмбеддинг уже есть, заменяем на новый результат из MLflow)
existing_keys = {(r['model'], r['embedding']) for r in existing_results}

# Добавляем новые результаты (приоритет у MLflow)
for result in extracted_results:
    key = (result['model'], result['embedding'])
    if key in existing_keys:
        # Удаляем старый результат
        existing_results = [r for r in existing_results if (r['model'], r['embedding']) != key]
        print(f"   🔄 Обновлен: {result['model']} + {result['embedding']}")
    else:
        print(f"   ➕ Добавлен: {result['model']} + {result['embedding']}")
    existing_results.append(result)

print(f"\n✅ Всего результатов после объединения: {len(existing_results)}\n")

# Сохраняем обновленный JSON
json_data = {
    'timestamp': datetime.now().isoformat(),
    'total_experiments': len(existing_results),
    'results': existing_results
}

with open(existing_json_path, 'w', encoding='utf-8') as f:
    json.dump(json_data, f, indent=2, ensure_ascii=False)

print(f"✅ JSON сохранен: {existing_json_path}")

# Создаем/обновляем CSV
results_df = pd.DataFrame([
    {
        'model': r['model'],
        'embedding': r['embedding'],
        'test_accuracy': r['metrics']['test_accuracy'],
        'test_f1_macro': r['metrics']['test_f1_macro'],
        'test_f1_weighted': r['metrics']['test_f1_weighted'],
        'test_precision_macro': r['metrics']['test_precision_macro'],
        'test_recall_macro': r['metrics']['test_recall_macro'],
    }
    for r in existing_results
])

results_df.to_csv(existing_csv_path, index=False)
print(f"✅ CSV сохранен: {existing_csv_path}")

# Статистика
print("\n" + "=" * 70)
print("📊 СТАТИСТИКА ПО МОДЕЛЯМ:")
print("=" * 70)
model_counts = {}
for r in existing_results:
    model = r['model']
    model_counts[model] = model_counts.get(model, 0) + 1

for model, count in sorted(model_counts.items()):
    print(f"   {model}: {count} экспериментов")

print("\n" + "=" * 70)
print("✅ ИЗВЛЕЧЕНИЕ ЗАВЕРШЕНО!")
print("=" * 70)

