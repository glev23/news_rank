"""
Скрипт для запуска MLflow UI.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Загружаем переменные окружения
load_dotenv()

# Устанавливаем переменные окружения для MLflow
os.environ['MLFLOW_TRACKING_URI'] = os.getenv(
    'MLFLOW_TRACKING_URI',
    'postgresql://postgres:postgres@localhost:5499/mlflow_db'
)
os.environ['MLFLOW_BACKEND_STORE_URI'] = os.getenv(
    'MLFLOW_BACKEND_STORE_URI',
    'postgresql://postgres:postgres@localhost:5499/mlflow_db'
)
os.environ['MLFLOW_ARTIFACT_ROOT'] = os.getenv(
    'MLFLOW_ARTIFACT_ROOT',
    './mlruns'
)

print("=" * 70)
print("🚀 ЗАПУСК MLFLOW UI")
print("=" * 70)
print(f"\n📊 Backend: {os.environ['MLFLOW_BACKEND_STORE_URI']}")
print(f"📁 Artifact Store: {os.environ['MLFLOW_ARTIFACT_ROOT']}")
print(f"\n🌐 MLflow UI будет доступен по адресу:")
print(f"   http://127.0.0.1:5000")
print(f"\n⚠️  Для остановки нажмите Ctrl+C")
print("=" * 70)
print()

# Запускаем MLflow UI через subprocess
import subprocess
import sys

try:
    subprocess.run([
        sys.executable, "-m", "mlflow", "ui",
        "--host", "127.0.0.1",
        "--port", "5000"
    ])
except KeyboardInterrupt:
    print("\n\n✅ MLflow UI остановлен")
except Exception as e:
    print(f"\n❌ Ошибка при запуске MLflow UI: {e}")
    print("\nПопробуйте запустить вручную:")
    print("   mlflow ui --host 127.0.0.1 --port 5000")

