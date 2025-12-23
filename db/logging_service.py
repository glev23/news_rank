"""
Сервис для логирования запросов пользователей в базу данных.
"""

import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from .database import get_db_session
from .models import SystemMetrics, UserQuery


class DatabaseLogger:
    """Сервис для логирования запросов в базу данных."""

    def __init__(self):
        self.session = None

    @asynccontextmanager
    async def get_session(self):
        """Получение сессии базы данных."""
        async with get_db_session() as session:
            yield session

    async def log_user_query(
        self,
        user_id: str,
        query: str,
        response: Optional[str] = None,
        username: Optional[str] = None,
        language: str = "ru",
        documents_found: Optional[int] = None,
        confidence_score: Optional[float] = None,
        search_results: Optional[List[Dict[str, Any]]] = None,
        response_time: Optional[float] = None,
        error_occurred: bool = False,
        error_message: Optional[str] = None,
    ) -> Optional[UserQuery]:
        """
        Логирование запроса пользователя.

        Args:
            user_id: ID пользователя Telegram
            query: Запрос пользователя
            response: Ответ системы
            username: Имя пользователя Telegram
            language: Язык запроса
            documents_found: Количество найденных документов
            confidence_score: Оценка уверенности
            search_results: Результаты поиска
            response_time: Время ответа в секундах
            error_occurred: Произошла ли ошибка
            error_message: Сообщение об ошибке

        Returns:
            UserQuery: Созданная запись или None при ошибке
        """
        try:
            async with self.get_session() as session:
                user_query = UserQuery(
                    user_id=user_id,
                    username=username,
                    query=query,
                    response=response,
                    language=language,
                    documents_found=documents_found,
                    confidence_score=confidence_score,
                    search_results=search_results,
                    response_time=response_time,
                    error_occurred=error_occurred,
                    error_message=error_message,
                )

                session.add(user_query)
                await session.commit()
                await session.refresh(user_query)

                return user_query

        except Exception as e:
            print(f"Ошибка логирования запроса: {e}")
            return None

    async def log_system_metric(
        self,
        metric_name: str,
        metric_value: float,
        metric_data: Optional[Dict[str, Any]] = None,
    ) -> Optional[SystemMetrics]:
        """
        Логирование системной метрики.

        Args:
            metric_name: Название метрики
            metric_value: Значение метрики
            metric_data: Дополнительные данные

        Returns:
            SystemMetrics: Созданная запись или None при ошибке
        """
        try:
            async with self.get_session() as session:
                system_metric = SystemMetrics(
                    metric_name=metric_name,
                    metric_value=metric_value,
                    metric_data=metric_data,
                )

                session.add(system_metric)
                await session.commit()
                await session.refresh(system_metric)

                return system_metric

        except Exception as e:
            print(f"Ошибка логирования метрики: {e}")
            return None

    async def get_user_queries(
        self, user_id: Optional[str] = None, limit: int = 100, offset: int = 0
    ) -> List[UserQuery]:
        """
        Получение запросов пользователя.

        Args:
            user_id: ID пользователя (если None, то все пользователи)
            limit: Лимит записей
            offset: Смещение

        Returns:
            List[UserQuery]: Список запросов
        """
        try:
            async with self.get_session() as session:
                query = select(UserQuery).order_by(UserQuery.created_at.desc())

                if user_id:
                    query = query.where(UserQuery.user_id == user_id)

                query = query.limit(limit).offset(offset)
                result = await session.execute(query)
                return result.scalars().all()

        except Exception as e:
            print(f"Ошибка получения запросов: {e}")
            return []

    async def get_user_stats(self, user_id: str) -> Dict[str, Any]:
        """
        Получение статистики пользователя.

        Args:
            user_id: ID пользователя

        Returns:
            Dict[str, Any]: Статистика пользователя
        """
        try:
            async with self.get_session() as session:
                # Общее количество запросов
                total_queries = await session.execute(
                    select(func.count(UserQuery.id)).where(UserQuery.user_id == user_id)
                )
                total_count = total_queries.scalar()

                # Количество успешных запросов
                successful_queries = await session.execute(
                    select(func.count(UserQuery.id)).where(
                        UserQuery.user_id == user_id, UserQuery.error_occurred == False
                    )
                )
                successful_count = successful_queries.scalar()

                # Средняя оценка уверенности
                avg_confidence = await session.execute(
                    select(func.avg(UserQuery.confidence_score)).where(
                        UserQuery.user_id == user_id, UserQuery.confidence_score != None
                    )
                )
                avg_confidence_score = avg_confidence.scalar()

                # Среднее время ответа
                avg_response_time = await session.execute(
                    select(func.avg(UserQuery.response_time)).where(
                        UserQuery.user_id == user_id, UserQuery.response_time != None
                    )
                )
                avg_time = avg_response_time.scalar()

                return {
                    "total_queries": total_count or 0,
                    "successful_queries": successful_count or 0,
                    "error_queries": (total_count or 0) - (successful_count or 0),
                    "success_rate": (
                        (successful_count / total_count * 100) if total_count > 0 else 0
                    ),
                    "avg_confidence_score": (
                        float(avg_confidence_score) if avg_confidence_score else 0
                    ),
                    "avg_response_time": float(avg_time) if avg_time else 0,
                }

        except Exception as e:
            print(f"Ошибка получения статистики: {e}")
            return {}


# Глобальный экземпляр логгера
db_logger = DatabaseLogger()


class QueryLogger:
    """Контекстный менеджер для логирования запросов."""

    def __init__(
        self,
        user_id: str,
        query: str,
        username: Optional[str] = None,
        language: str = "ru",
    ):
        self.user_id = user_id
        self.query = query
        self.username = username
        self.language = language
        self.start_time = None
        self.response = None
        self.documents_found = None
        self.confidence_score = None
        self.search_results = None
        self.error_occurred = False
        self.error_message = None

    async def __aenter__(self):
        """Начало контекста."""
        self.start_time = time.time()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Завершение контекста и логирование."""
        response_time = time.time() - self.start_time if self.start_time else None

        if exc_type is not None:
            self.error_occurred = True
            self.error_message = str(exc_val)

        await db_logger.log_user_query(
            user_id=self.user_id,
            query=self.query,
            response=self.response,
            username=self.username,
            language=self.language,
            documents_found=self.documents_found,
            confidence_score=self.confidence_score,
            search_results=self.search_results,
            response_time=response_time,
            error_occurred=self.error_occurred,
            error_message=self.error_message,
        )

        return False  # Не подавляем исключения

    def set_response(self, response: str):
        """Установка ответа."""
        self.response = response

    def set_search_results(
        self,
        documents_found: int,
        confidence_score: float,
        search_results: List[Dict[str, Any]],
    ):
        """Установка результатов поиска."""
        self.documents_found = documents_found
        self.confidence_score = confidence_score
        self.search_results = search_results
