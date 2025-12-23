"""
Скрипт для инициализации базы данных NewsRank.

Использование:
    python scripts/setup/setup_db.py
"""

import asyncio
import os
import sys
from pathlib import Path

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy import text

load_dotenv()


async def create_database_if_not_exists():
    """Создать базу данных, если она не существует."""
    # Параметры подключения
    postgres_host = os.getenv("POSTGRES_HOST", "localhost")
    postgres_port = os.getenv("POSTGRES_PORT", "5499")
    postgres_user = os.getenv("POSTGRES_USER", "postgres")
    postgres_password = os.getenv("POSTGRES_PASSWORD", "postgres")
    db_name = "newsrank_db"
    
    # URL для подключения к postgres БД (для создания новой БД)
    postgres_url = f"postgresql+asyncpg://{postgres_user}:{postgres_password}@{postgres_host}:{postgres_port}/postgres"
    
    print("\n" + "="*60)
    print("🗄️  СОЗДАНИЕ БАЗЫ ДАННЫХ")
    print("="*60)
    
    try:
        import psycopg2
        
        # Используем синхронный psycopg2 для создания БД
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
            print(f"✅ База данных '{db_name}' уже существует")
        else:
            # Создаем БД
            cursor.execute(f'CREATE DATABASE "{db_name}"')
            print(f"✅ База данных '{db_name}' успешно создана")
        
        cursor.close()
        conn.close()
        return True
        
    except ImportError:
        print("⚠️  psycopg2 не установлен, пытаемся создать через asyncpg...")
        try:
            engine = create_async_engine(postgres_url, echo=False)
            async with engine.begin() as conn:
                # Проверяем существование БД
                result = await conn.execute(text("""
                    SELECT 1 FROM pg_database WHERE datname = 'newsrank_db'
                """))
                if result.fetchone():
                    print(f"✅ База данных 'newsrank_db' уже существует")
                else:
                    # Создаем БД (нельзя через asyncpg напрямую, нужен psycopg2)
                    print("❌ Не удалось создать БД через asyncpg")
                    print("💡 Установите psycopg2: pip install psycopg2-binary")
                    print(f"💡 Или создайте вручную: CREATE DATABASE {db_name};")
                    return False
            await engine.dispose()
            return True
        except Exception as e:
            print(f"❌ Ошибка: {e}")
            print(f"💡 Создайте БД вручную: CREATE DATABASE {db_name};")
            return False
    except Exception as e:
        print(f"❌ Ошибка при создании БД: {e}")
        print(f"💡 Создайте БД вручную: CREATE DATABASE {db_name};")
        return False


async def check_connection():
    """Проверить подключение к PostgreSQL."""
    database_url = os.getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://postgres:postgres@localhost:5499/newsrank_db"
    )
    
    print("\n" + "="*60)
    print("🔌 ПРОВЕРКА ПОДКЛЮЧЕНИЯ К POSTGRESQL")
    print("="*60)
    print(f"URL: {database_url.replace(os.getenv('POSTGRES_PASSWORD', 'postgres'), '***')}")
    
    try:
        engine = create_async_engine(database_url, echo=False)
        
        async with engine.begin() as conn:
            # Проверяем версию PostgreSQL
            result = await conn.execute(text("SELECT version()"))
            version = result.scalar()
            print(f"\n✅ Подключение успешно!")
            print(f"📊 PostgreSQL версия:\n{version}")
            
            # Проверяем существующие таблицы
            result = await conn.execute(text("""
                SELECT table_name 
                FROM information_schema.tables 
                WHERE table_schema = 'public'
                ORDER BY table_name
            """))
            tables = result.fetchall()
            
            if tables:
                print(f"\n📋 Существующие таблицы ({len(tables)}):")
                for table in tables:
                    print(f"  • {table[0]}")
            else:
                print("\n📋 Таблицы не найдены (база данных пустая)")
        
        await engine.dispose()
        return True
        
    except Exception as e:
        error_msg = str(e)
        if "does not exist" in error_msg:
            print(f"\n⚠️  База данных не существует")
            print("🔄 Попытка создать базу данных...")
            if await create_database_if_not_exists():
                # Повторная попытка подключения
                return await check_connection()
        else:
            print(f"\n❌ Ошибка подключения: {e}")
            print("\n💡 Возможные решения:")
            print("  1. Убедитесь, что PostgreSQL запущен")
            print("  2. Проверьте параметры подключения в .env файле")
            print("  3. Создайте базу данных: CREATE DATABASE newsrank_db;")
        return False


async def create_tables():
    """Создать таблицы в базе данных."""
    database_url = os.getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://postgres:postgres@localhost:5499/newsrank_db"
    )
    
    print("\n" + "="*60)
    print("🏗️  СОЗДАНИЕ ТАБЛИЦ")
    print("="*60)
    
    try:
        from db.database import init_db
        
        print("\n📝 Создание таблиц согласно моделям SQLAlchemy...")
        await init_db()
        
        print("✅ Таблицы успешно созданы!")
        
        # Проверяем созданные таблицы
        engine = create_async_engine(database_url, echo=False)
        async with engine.begin() as conn:
            result = await conn.execute(text("""
                SELECT table_name 
                FROM information_schema.tables 
                WHERE table_schema = 'public'
                ORDER BY table_name
            """))
            tables = result.fetchall()
            
            print(f"\n📋 Созданные таблицы ({len(tables)}):")
            for table in tables:
                print(f"  • {table[0]}")
        
        await engine.dispose()
        return True
        
    except Exception as e:
        print(f"\n❌ Ошибка при создании таблиц: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_crud_operations():
    """Тестирование CRUD операций."""
    print("\n" + "="*60)
    print("🧪 ТЕСТИРОВАНИЕ CRUD ОПЕРАЦИЙ")
    print("="*60)
    
    try:
        from db.database import get_db_session
        from db import crud
        from db.models import NewsArticle
        
        async with get_db_session() as session:
            # Тест: создание статьи
            print("\n1️⃣ Тест создания статьи...")
            article = await crud.create_article(
                session=session,
                class_index=1,
                class_name="World",
                title="Test News Article",
                description="This is a test description for testing purposes.",
                is_train=True,
                combined_text="Test News Article This is a test description for testing purposes.",
                text_length=68,
                word_count=12
            )
            print(f"✅ Статья создана: ID={article.id}, title='{article.title[:30]}...'")
            
            # Тест: получение статьи
            print("\n2️⃣ Тест получения статьи...")
            fetched = await crud.get_article(session, article.id)
            print(f"✅ Статья получена: ID={fetched.id}, class={fetched.class_name}")
            
            # Тест: подсчет статей
            print("\n3️⃣ Тест подсчета статей...")
            count = await crud.get_articles_count(session)
            print(f"✅ Всего статей в БД: {count}")
            
            # Тест: создание статистики предобработки
            print("\n4️⃣ Тест создания статистики...")
            stats = await crud.create_preprocessing_stats(
                session=session,
                dataset_version="test_v1",
                total_articles=1,
                train_count=1,
                test_count=0,
                class_distribution={"World": 1},
                avg_title_length=18.0,
                avg_word_count=12.0
            )
            print(f"✅ Статистика создана: version={stats.dataset_version}")
            
            print("\n✅ Все CRUD операции работают корректно!")
            return True
            
    except Exception as e:
        print(f"\n❌ Ошибка при тестировании CRUD: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Основная функция."""
    print("\n" + "="*60)
    print("🚀 ИНИЦИАЛИЗАЦИЯ БАЗЫ ДАННЫХ NEWSRANK")
    print("="*60)
    
    # 0. Создание БД если не существует
    await create_database_if_not_exists()
    
    # 1. Проверка подключения
    if not await check_connection():
        print("\n❌ Не удалось подключиться к базе данных")
        return False
    
    # 2. Создание таблиц
    if not await create_tables():
        print("\n❌ Не удалось создать таблицы")
        return False
    
    # 3. Тестирование CRUD
    if not await test_crud_operations():
        print("\n⚠️  Предупреждение: проблемы с CRUD операциями")
    
    # Итоговая информация
    print("\n" + "="*60)
    print("✅ ИНИЦИАЛИЗАЦИЯ ЗАВЕРШЕНА!")
    print("="*60)
    
    print("\n📊 СТРУКТУРА БАЗЫ ДАННЫХ:")
    print("  1. news_articles         - Новостные статьи")
    print("  2. embeddings            - Векторные представления")
    print("  3. ml_experiments        - ML эксперименты")
    print("  4. classification_results - Результаты классификации")
    print("  5. user_queries          - Запросы пользователей")
    print("  6. model_registry        - Регистр моделей")
    print("  7. preprocessing_stats   - Статистика предобработки")
    print("  8. system_metrics        - Системные метрики")
    print("  9. data_versions         - Версии данных")
    
    print("\n📝 СЛЕДУЮЩИЕ ШАГИ:")
    print("  1. Загрузите данные AG News")
    print("  2. Запустите предобработку: python scripts/data_processing/preprocess_data.py")
    print("  3. Создайте EDA notebook: experiments/notebooks/01_data_exploration.ipynb")
    
    return True


if __name__ == "__main__":
    try:
        success = asyncio.run(main())
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Прервано пользователем")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

