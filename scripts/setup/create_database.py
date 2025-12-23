"""
Быстрый скрипт для создания базы данных newsrank_db.

Использование:
    python scripts/setup/create_database.py
"""

import os
import sys
from pathlib import Path

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv

load_dotenv()

try:
    import psycopg2
    
    # Параметры подключения
    postgres_host = os.getenv("POSTGRES_HOST", "localhost")
    postgres_port = os.getenv("POSTGRES_PORT", "5499")
    postgres_user = os.getenv("POSTGRES_USER", "postgres")
    postgres_password = os.getenv("POSTGRES_PASSWORD", "postgres")
    db_name = "newsrank_db"
    
    print("\n" + "="*60)
    print("🗄️  СОЗДАНИЕ БАЗЫ ДАННЫХ NEWSRANK")
    print("="*60)
    print(f"Host: {postgres_host}:{postgres_port}")
    print(f"User: {postgres_user}")
    print(f"Database: {db_name}")
    
    # Подключаемся к postgres БД для создания новой
    conn = psycopg2.connect(
        host=postgres_host,
        port=postgres_port,
        user=postgres_user,
        password=postgres_password,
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
        print(f"\n✅ База данных '{db_name}' уже существует")
    else:
        # Создаем БД
        cursor.execute(f'CREATE DATABASE "{db_name}"')
        print(f"✅ База данных '{db_name}' успешно создана!")
    
    cursor.close()
    conn.close()
    
    print("\n" + "="*60)
    print("✅ ГОТОВО!")
    print("="*60)
    print(f"\nТеперь можно запустить:")
    print(f"  python scripts/setup/setup_db.py")
    print(f"  или")
    print(f"  alembic upgrade head")
    
except ImportError:
    print("\n❌ Ошибка: psycopg2 не установлен")
    print("Установите: pip install psycopg2-binary")
    print("\n💡 Альтернатива - создайте БД вручную через psql:")
    print(f"  psql -h {os.getenv('POSTGRES_HOST', 'localhost')} -p {os.getenv('POSTGRES_PORT', '5499')} -U {os.getenv('POSTGRES_USER', 'postgres')} -d postgres")
    print(f"  CREATE DATABASE {db_name};")
    sys.exit(1)
    
except Exception as e:
    print(f"\n❌ Ошибка: {e}")
    print("\n💡 Создайте БД вручную:")
    print(f"  CREATE DATABASE {db_name};")
    sys.exit(1)

