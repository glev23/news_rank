"""
Скрипт для проверки запусков в MLflow.
"""

import mlflow
from dotenv import load_dotenv
import os

load_dotenv()

# Устанавливаем tracking URI
tracking_uri = os.getenv(
    'MLFLOW_TRACKING_URI',
    'postgresql://postgres:postgres@localhost:5499/mlflow_db'
)
mlflow.set_tracking_uri(tracking_uri)

print("=" * 70)
print("📊 ПРОВЕРКА MLFLOW ЗАПУСКОВ")
print("=" * 70)
print(f"\nTracking URI: {tracking_uri}\n")

# Получаем все эксперименты
experiments = mlflow.search_experiments()
print(f"Найдено экспериментов: {len(experiments)}\n")

# Проверяем каждый эксперимент
for exp in experiments:
    print(f"📁 {exp.name} (ID: {exp.experiment_id})")
    
    # Получаем все запуски в эксперименте
    runs = mlflow.search_runs(exp.experiment_id)
    
    if len(runs) > 0:
        print(f"   ✅ Найдено запусков: {len(runs)}")
        print("\n   Запуски:")
        for idx, run in runs.iterrows():
            run_name = run.get('tags.mlflow.runName', 'N/A')
            embedding_type = run.get('params.embedding_type', 'N/A')
            print(f"      • {run_name} ({embedding_type})")
    else:
        print(f"   ⚠️  Нет запусков")
    
    print()

print("=" * 70)

