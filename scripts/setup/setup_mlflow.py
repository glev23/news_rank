"""
Скрипт для настройки MLflow с PostgreSQL backend.

Использование:
    python scripts/setup/setup_mlflow.py
"""

import os
import sys
import subprocess
from pathlib import Path

import psycopg2
from dotenv import load_dotenv

load_dotenv()

# Параметры подключения к PostgreSQL
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5499")
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
POSTGRES_DB_MLFLOW = "mlflow_db"
POSTGRES_DB_NEWSRANK = "newsrank_db"


def run_command(cmd, description):
    """Выполнить команду shell."""
    print(f"\n{'='*60}")
    print(f"📌 {description}")
    print(f"{'='*60}")
    print(f"Команда: {cmd}")
    
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"✅ Успешно: {description}")
        if result.stdout:
            print(result.stdout)
    else:
        print(f"❌ Ошибка при выполнении: {description}")
        if result.stderr:
            print(f"Ошибка: {result.stderr}")
        return False
    
    return True


def create_database(db_name):
    """Создать базу данных PostgreSQL."""
    try:
        # Подключаемся к postgres БД для создания новой
        conn = psycopg2.connect(
            host=POSTGRES_HOST,
            port=POSTGRES_PORT,
            user=POSTGRES_USER,
            password=POSTGRES_PASSWORD,
            database="postgres"
        )
        conn.autocommit = True
        cursor = conn.cursor()
        
        # Проверяем существование БД
        cursor.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s",
            (db_name,)
        )
        
        if cursor.fetchone():
            print(f"✅ База данных '{db_name}' уже существует")
        else:
            # Создаем БД
            cursor.execute(f'CREATE DATABASE "{db_name}"')
            print(f"✅ База данных '{db_name}' создана")
        
        cursor.close()
        conn.close()
        return True
        
    except Exception as e:
        print(f"❌ Ошибка при создании БД '{db_name}': {e}")
        return False


def test_connection(db_name):
    """Проверить подключение к БД."""
    try:
        conn = psycopg2.connect(
            host=POSTGRES_HOST,
            port=POSTGRES_PORT,
            user=POSTGRES_USER,
            password=POSTGRES_PASSWORD,
            database=db_name
        )
        print(f"✅ Подключение к '{db_name}' успешно")
        conn.close()
        return True
    except Exception as e:
        print(f"❌ Ошибка подключения к '{db_name}': {e}")
        return False


def setup_mlflow():
    """Настроить MLflow."""
    
    print("\n" + "="*60)
    print("🚀 НАСТРОЙКА MLFLOW ДЛЯ NEWSRANK")
    print("="*60)
    
    # 1. Проверка PostgreSQL
    print("\n1️⃣ Проверка PostgreSQL...")
    print(f"Host: {POSTGRES_HOST}:{POSTGRES_PORT}")
    print(f"User: {POSTGRES_USER}")
    
    # 2. Создание баз данных
    print("\n2️⃣ Создание баз данных...")
    
    databases = [POSTGRES_DB_MLFLOW, POSTGRES_DB_NEWSRANK]
    for db in databases:
        if not create_database(db):
            print(f"⚠️  Предупреждение: проблемы с БД '{db}'")
        if not test_connection(db):
            print(f"⚠️  Предупреждение: не удается подключиться к '{db}'")
    
    # 3. Создание директорий для MLflow
    print("\n3️⃣ Создание директорий...")
    directories = [
        "mlruns",
        "mlartifacts",
        "experiments/reports",
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"  📁 Создана: {directory}")
    
    # 4. Настройка переменных окружения
    print("\n4️⃣ Настройка переменных окружения...")
    
    mlflow_tracking_uri = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB_MLFLOW}"
    
    env_vars = {
        "MLFLOW_TRACKING_URI": mlflow_tracking_uri,
        "MLFLOW_BACKEND_STORE_URI": mlflow_tracking_uri,
        "MLFLOW_ARTIFACT_ROOT": "./mlruns",
    }
    
    for key, value in env_vars.items():
        os.environ[key] = value
        print(f"  ✅ {key} установлен")
    
    # 5. Инициализация MLflow tracking
    print("\n5️⃣ Инициализация MLflow tracking...")
    
    try:
        import mlflow
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        
        # Создание эксперимента по умолчанию
        experiment_name = "NewsRank_Classification"
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(
                    experiment_name,
                    artifact_location="./mlruns",
                    tags={
                        "project": "NewsRank",
                        "stage": "1",
                        "task": "classification"
                    }
                )
                print(f"✅ Создан эксперимент: {experiment_name} (ID: {experiment_id})")
            else:
                print(f"✅ Эксперимент '{experiment_name}' уже существует")
        except Exception as e:
            print(f"⚠️  Предупреждение при создании эксперимента: {e}")
        
    except Exception as e:
        print(f"❌ Ошибка при инициализации MLflow: {e}")
        return False
    
    # 6. Создание скрипта запуска MLflow UI
    print("\n6️⃣ Создание скрипта запуска MLflow UI...")
    
    mlflow_ui_script = f"""#!/bin/bash
# Скрипт для запуска MLflow UI

export MLFLOW_TRACKING_URI="{mlflow_tracking_uri}"
export MLFLOW_BACKEND_STORE_URI="{mlflow_tracking_uri}"
export MLFLOW_ARTIFACT_ROOT="./mlruns"

echo "Запуск MLflow UI..."
echo "Backend: PostgreSQL ({POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB_MLFLOW})"
echo "Artifact Store: ./mlruns"
echo ""
echo "MLflow UI будет доступен по адресу: http://127.0.0.1:5000"
echo ""

mlflow ui --host 127.0.0.1 --port 5000
"""
    
    with open("start_mlflow_ui.sh", "w", encoding="utf-8") as f:
        f.write(mlflow_ui_script)
    
    # Для Windows
    mlflow_ui_bat = f"""@echo off
REM Скрипт для запуска MLflow UI (Windows)

set MLFLOW_TRACKING_URI={mlflow_tracking_uri}
set MLFLOW_BACKEND_STORE_URI={mlflow_tracking_uri}
set MLFLOW_ARTIFACT_ROOT=./mlruns

echo Запуск MLflow UI...
echo Backend: PostgreSQL ({POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB_MLFLOW})
echo Artifact Store: ./mlruns
echo.
echo MLflow UI будет доступен по адресу: http://127.0.0.1:5000
echo.

mlflow ui --host 127.0.0.1 --port 5000
"""
    
    with open("start_mlflow_ui.bat", "w", encoding="utf-8") as f:
        f.write(mlflow_ui_bat)
    
    print("  ✅ Создан: start_mlflow_ui.sh")
    print("  ✅ Создан: start_mlflow_ui.bat")
    
    print("\n" + "="*60)
    print("✅ MLFLOW НАСТРОЙКА ЗАВЕРШЕНА!")
    print("="*60)
    
    print("\n📝 СЛЕДУЮЩИЕ ШАГИ:")
    print("1. Запустите MLflow UI:")
    print("   • Linux/Mac: ./start_mlflow_ui.sh")
    print("   • Windows:   start_mlflow_ui.bat")
    print("   • Или:       mlflow ui --host 127.0.0.1 --port 5000")
    print("")
    print("2. Откройте браузер: http://127.0.0.1:5000")
    print("")
    print("🔧 ПОЛЕЗНАЯ ИНФОРМАЦИЯ:")
    print(f"   Tracking URI: {mlflow_tracking_uri}")
    print(f"   Artifact Root: ./mlruns")
    print(f"   Default Experiment: NewsRank_Classification")
    
    return True


if __name__ == "__main__":
    try:
        success = setup_mlflow()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

