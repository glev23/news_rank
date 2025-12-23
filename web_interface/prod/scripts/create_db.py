"""Скрипт для создания БД newsrank_web в PostgreSQL."""

import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
import os
import sys
from pathlib import Path

# Добавляем путь для загрузки .env
sys.path.insert(0, str(Path(__file__).parent.parent))
from dotenv import load_dotenv

load_dotenv()

# Параметры подключения
db_name = os.getenv('POSTGRES_DB', 'newsrank_web')
db_user = os.getenv('POSTGRES_USER', 'postgres')
db_password = os.getenv('POSTGRES_PASSWORD', 'postgres')
db_host = os.getenv('POSTGRES_HOST', 'localhost')
db_port = os.getenv('POSTGRES_PORT', '5499')

print(f"🔌 Подключение к PostgreSQL: {db_host}:{db_port}")
print(f"👤 Пользователь: {db_user}")
print(f"📊 Создание БД: {db_name}")

try:
    # Подключаемся к postgres БД для создания новой БД
    conn = psycopg2.connect(
        host=db_host,
        port=db_port,
        user=db_user,
        password=db_password,
        database='postgres'  # Подключаемся к системной БД
    )

    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cursor = conn.cursor()

    # Проверяем, существует ли БД
    cursor.execute(f"SELECT 1 FROM pg_database WHERE datname = '{db_name}'")
    exists = cursor.fetchone()

    if exists:
        print(f"✅ База данных '{db_name}' уже существует")
    else:
        # Создаём БД
        cursor.execute(f'CREATE DATABASE {db_name}')
        print(f"✅ База данных '{db_name}' успешно создана")

    cursor.close()
    conn.close()
    
except psycopg2.OperationalError as e:
    print(f"❌ Ошибка подключения к PostgreSQL: {e}")
    print(f"\n💡 Убедитесь, что PostgreSQL запущен:")
    print(f"   - Docker: docker-compose up -d db")
    print(f"   - Или локальный PostgreSQL на порту {db_port}")
    sys.exit(1)
except Exception as e:
    print(f"❌ Ошибка: {e}")
    sys.exit(1)
