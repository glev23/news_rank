"""
Пакет для работы с базой данных.
"""

from .database import get_db_session, init_db
from .models import (
    Base,
    NewsArticle,
    Embedding,
    MLExperiment,
    ClassificationResult,
    UserQuery,
    ModelRegistry,
    PreprocessingStats,
    SystemMetric,
    DataVersion
)

# Временно отключен импорт logging_service из-за конфликтов со старыми моделями
# TODO: Обновить logging_service.py для работы с новыми моделями
# from .logging_service import DatabaseLogger, QueryLogger, db_logger

__all__ = [
    "get_db_session",
    "init_db",
    "Base",
    "NewsArticle",
    "Embedding",
    "MLExperiment",
    "ClassificationResult",
    "UserQuery",
    "ModelRegistry",
    "PreprocessingStats",
    "SystemMetric",
    "DataVersion",
]
