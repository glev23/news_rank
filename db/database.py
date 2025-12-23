"""
Модуль для подключения к базе данных PostgreSQL.
"""

import os
from typing import AsyncGenerator
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

load_dotenv()

# Настройки базы данных
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+asyncpg://postgres:postgres@localhost:5499/NewsRank_bot"
)

# Создание асинхронного движка
engine = create_async_engine(
    DATABASE_URL,
    echo=False,  # Установить в True для отладки SQL запросов
    pool_size=10,  # Уменьшено для предотвращения конфликтов
    max_overflow=5,  # Добавлен overflow для пиковых нагрузок
    pool_pre_ping=True,
    pool_recycle=3600,  # Пересоздание соединений каждый час
    pool_timeout=30,  # Таймаут получения соединения
)

# Создание фабрики сессий
async_session_maker = async_sessionmaker(
    engine, 
    expire_on_commit=False,
    autoflush=False,  # Отключаем автофлаш для предотвращения конфликтов
    autocommit=False  # Явно отключаем автокоммит
)


class Base(DeclarativeBase):
    """Базовый класс для всех моделей."""

    pass


@asynccontextmanager
async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Получение сессии базы данных.

    Yields:
        AsyncSession: Сессия базы данных
    """
    session = async_session_maker()
    try:
        yield session
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


async def init_db():
    """Инициализация базы данных."""
    from .models import Base

    async with engine.begin() as conn:
        # Создание всех таблиц
        await conn.run_sync(Base.metadata.create_all)


async def close_db():
    """Закрытие подключения к базе данных."""
    await engine.dispose()
