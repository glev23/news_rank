"""
CRUD операции для базы данных NewsRank.
"""
from datetime import datetime
from typing import List, Optional, Dict, Any
import pickle
import numpy as np

from sqlalchemy import select, update, delete, and_, or_, desc, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from db.models import (
    NewsArticle, Embedding, MLExperiment, ClassificationResult,
    UserQuery, ModelRegistry, PreprocessingStats, SystemMetric, DataVersion
)


# ============================================================
# NEWS_ARTICLES CRUD
# ============================================================

async def create_article(
    session: AsyncSession,
    class_index: int,
    class_name: str,
    title: str,
    description: str,
    is_train: bool,
    combined_text: Optional[str] = None,
    cleaned_text: Optional[str] = None,
    text_length: Optional[int] = None,
    word_count: Optional[int] = None
) -> NewsArticle:
    """Создать новую статью."""
    article = NewsArticle(
        class_index=class_index,
        class_name=class_name,
        title=title,
        description=description,
        is_train=is_train,
        combined_text=combined_text,
        cleaned_text=cleaned_text,
        text_length=text_length,
        word_count=word_count
    )
    session.add(article)
    await session.commit()
    await session.refresh(article)
    return article


async def get_article(session: AsyncSession, article_id: int) -> Optional[NewsArticle]:
    """Получить статью по ID."""
    result = await session.execute(
        select(NewsArticle).where(NewsArticle.id == article_id)
    )
    return result.scalar_one_or_none()


async def get_articles_by_class(
    session: AsyncSession, 
    class_index: int,
    limit: Optional[int] = None
) -> List[NewsArticle]:
    """Получить статьи по классу."""
    query = select(NewsArticle).where(NewsArticle.class_index == class_index)
    if limit:
        query = query.limit(limit)
    result = await session.execute(query)
    return list(result.scalars().all())


async def get_train_articles(
    session: AsyncSession,
    limit: Optional[int] = None
) -> List[NewsArticle]:
    """Получить тренировочные статьи."""
    query = select(NewsArticle).where(NewsArticle.is_train == True)
    if limit:
        query = query.limit(limit)
    result = await session.execute(query)
    return list(result.scalars().all())


async def get_test_articles(
    session: AsyncSession,
    limit: Optional[int] = None
) -> List[NewsArticle]:
    """Получить тестовые статьи."""
    query = select(NewsArticle).where(NewsArticle.is_train == False)
    if limit:
        query = query.limit(limit)
    result = await session.execute(query)
    return list(result.scalars().all())


async def update_article(
    session: AsyncSession,
    article_id: int,
    **kwargs
) -> Optional[NewsArticle]:
    """Обновить статью."""
    article = await get_article(session, article_id)
    if not article:
        return None
    
    for key, value in kwargs.items():
        if hasattr(article, key):
            setattr(article, key, value)
    
    await session.commit()
    await session.refresh(article)
    return article


async def get_articles_count(session: AsyncSession) -> int:
    """Получить общее количество статей."""
    result = await session.execute(select(func.count(NewsArticle.id)))
    return result.scalar_one()


# ============================================================
# EMBEDDINGS CRUD
# ============================================================

async def create_embedding(
    session: AsyncSession,
    article_id: int,
    embedding_type: str,
    vector: np.ndarray
) -> Embedding:
    """Создать эмбеддинг для статьи."""
    vector_bytes = pickle.dumps(vector)
    embedding = Embedding(
        article_id=article_id,
        embedding_type=embedding_type,
        vector=vector_bytes,
        vector_dimension=vector.shape[0]
    )
    session.add(embedding)
    await session.commit()
    await session.refresh(embedding)
    return embedding


async def get_embedding(
    session: AsyncSession,
    article_id: int,
    embedding_type: str
) -> Optional[Embedding]:
    """Получить эмбеддинг статьи по типу."""
    result = await session.execute(
        select(Embedding).where(
            and_(
                Embedding.article_id == article_id,
                Embedding.embedding_type == embedding_type
            )
        )
    )
    return result.scalar_one_or_none()


async def get_embeddings_by_type(
    session: AsyncSession,
    embedding_type: str,
    limit: Optional[int] = None
) -> List[Embedding]:
    """Получить все эмбеддинги определенного типа."""
    query = select(Embedding).where(Embedding.embedding_type == embedding_type)
    if limit:
        query = query.limit(limit)
    result = await session.execute(query)
    return list(result.scalars().all())


async def delete_embeddings_by_type(
    session: AsyncSession,
    embedding_type: str
) -> int:
    """Удалить все эмбеддинги определенного типа."""
    result = await session.execute(
        delete(Embedding).where(Embedding.embedding_type == embedding_type)
    )
    await session.commit()
    return result.rowcount


def deserialize_embedding(embedding: Embedding) -> np.ndarray:
    """Десериализовать вектор из базы данных."""
    return pickle.loads(embedding.vector)


# ============================================================
# ML_EXPERIMENTS CRUD
# ============================================================

async def create_experiment(
    session: AsyncSession,
    experiment_name: str,
    model_type: str,
    embedding_type: str,
    run_id: Optional[str] = None,
    hyperparameters: Optional[Dict] = None,
    status: str = "running"
) -> MLExperiment:
    """Создать новый эксперимент."""
    experiment = MLExperiment(
        experiment_name=experiment_name,
        model_type=model_type,
        embedding_type=embedding_type,
        run_id=run_id,
        hyperparameters=hyperparameters,
        status=status
    )
    session.add(experiment)
    await session.commit()
    await session.refresh(experiment)
    return experiment


async def get_experiment(session: AsyncSession, experiment_id: int) -> Optional[MLExperiment]:
    """Получить эксперимент по ID."""
    result = await session.execute(
        select(MLExperiment).where(MLExperiment.id == experiment_id)
    )
    return result.scalar_one_or_none()


async def get_experiments_by_model(
    session: AsyncSession,
    model_type: str,
    limit: Optional[int] = None
) -> List[MLExperiment]:
    """Получить эксперименты по типу модели."""
    query = select(MLExperiment).where(MLExperiment.model_type == model_type)
    if limit:
        query = query.limit(limit)
    result = await session.execute(query)
    return list(result.scalars().all())


async def update_experiment_status(
    session: AsyncSession,
    experiment_id: int,
    status: str,
    completed_at: Optional[datetime] = None
) -> Optional[MLExperiment]:
    """Обновить статус эксперимента."""
    experiment = await get_experiment(session, experiment_id)
    if not experiment:
        return None
    
    experiment.status = status
    if completed_at:
        experiment.completed_at = completed_at
    
    await session.commit()
    await session.refresh(experiment)
    return experiment


async def log_experiment_metrics(
    session: AsyncSession,
    experiment_id: int,
    metrics: Dict,
    training_time: Optional[float] = None,
    inference_time: Optional[float] = None,
    memory_usage: Optional[float] = None,
    model_size: Optional[float] = None
) -> Optional[MLExperiment]:
    """Залогировать метрики эксперимента."""
    experiment = await get_experiment(session, experiment_id)
    if not experiment:
        return None
    
    experiment.metrics = metrics
    if training_time:
        experiment.training_time = training_time
    if inference_time:
        experiment.inference_time = inference_time
    if memory_usage:
        experiment.memory_usage = memory_usage
    if model_size:
        experiment.model_size = model_size
    
    await session.commit()
    await session.refresh(experiment)
    return experiment


async def get_best_experiments(
    session: AsyncSession,
    metric_name: str = "accuracy",
    limit: int = 5
) -> List[MLExperiment]:
    """Получить лучшие эксперименты по метрике."""
    query = (
        select(MLExperiment)
        .where(MLExperiment.status == "completed")
        .order_by(desc(MLExperiment.metrics[metric_name].cast(float)))
        .limit(limit)
    )
    result = await session.execute(query)
    return list(result.scalars().all())


# ============================================================
# CLASSIFICATION_RESULTS CRUD
# ============================================================

async def create_result(
    session: AsyncSession,
    experiment_id: int,
    article_id: int,
    true_class: int,
    predicted_class: int,
    prediction_proba: Optional[Dict] = None,
    confidence: Optional[float] = None
) -> ClassificationResult:
    """Создать результат классификации."""
    is_correct = true_class == predicted_class
    result = ClassificationResult(
        experiment_id=experiment_id,
        article_id=article_id,
        true_class=true_class,
        predicted_class=predicted_class,
        prediction_proba=prediction_proba,
        is_correct=is_correct,
        confidence=confidence
    )
    session.add(result)
    await session.commit()
    await session.refresh(result)
    return result


async def get_results_by_experiment(
    session: AsyncSession,
    experiment_id: int,
    limit: Optional[int] = None
) -> List[ClassificationResult]:
    """Получить результаты по эксперименту."""
    query = select(ClassificationResult).where(
        ClassificationResult.experiment_id == experiment_id
    )
    if limit:
        query = query.limit(limit)
    result = await session.execute(query)
    return list(result.scalars().all())


async def get_incorrect_predictions(
    session: AsyncSession,
    experiment_id: int,
    limit: Optional[int] = None
) -> List[ClassificationResult]:
    """Получить неправильные предсказания."""
    query = select(ClassificationResult).where(
        and_(
            ClassificationResult.experiment_id == experiment_id,
            ClassificationResult.is_correct == False
        )
    )
    if limit:
        query = query.limit(limit)
    result = await session.execute(query)
    return list(result.scalars().all())


async def get_results_by_confidence(
    session: AsyncSession,
    experiment_id: int,
    min_confidence: float,
    max_confidence: float
) -> List[ClassificationResult]:
    """Получить результаты по уровню уверенности."""
    result = await session.execute(
        select(ClassificationResult).where(
            and_(
                ClassificationResult.experiment_id == experiment_id,
                ClassificationResult.confidence >= min_confidence,
                ClassificationResult.confidence <= max_confidence
            )
        )
    )
    return list(result.scalars().all())


async def get_accuracy_by_experiment(
    session: AsyncSession,
    experiment_id: int
) -> float:
    """Вычислить accuracy для эксперимента."""
    total = await session.execute(
        select(func.count(ClassificationResult.id)).where(
            ClassificationResult.experiment_id == experiment_id
        )
    )
    correct = await session.execute(
        select(func.count(ClassificationResult.id)).where(
            and_(
                ClassificationResult.experiment_id == experiment_id,
                ClassificationResult.is_correct == True
            )
        )
    )
    
    total_count = total.scalar_one()
    correct_count = correct.scalar_one()
    
    if total_count == 0:
        return 0.0
    
    return correct_count / total_count


# ============================================================
# USER_QUERIES CRUD
# ============================================================

async def create_user_query(
    session: AsyncSession,
    query_text: str,
    user_id: Optional[str] = None,
    query_type: Optional[str] = None,
    model_used: Optional[str] = None,
    embedding_used: Optional[str] = None,
    results_count: Optional[int] = None,
    response_time: Optional[float] = None,
    top_predictions: Optional[Dict] = None
) -> UserQuery:
    """Создать запись о запросе пользователя."""
    query = UserQuery(
        user_id=user_id,
        query_text=query_text,
        query_type=query_type,
        model_used=model_used,
        embedding_used=embedding_used,
        results_count=results_count,
        response_time=response_time,
        top_predictions=top_predictions
    )
    session.add(query)
    await session.commit()
    await session.refresh(query)
    return query


async def update_query_feedback(
    session: AsyncSession,
    query_id: int,
    feedback: int
) -> Optional[UserQuery]:
    """Обновить обратную связь для запроса."""
    query = await session.execute(
        select(UserQuery).where(UserQuery.id == query_id)
    )
    query_obj = query.scalar_one_or_none()
    if not query_obj:
        return None
    
    query_obj.user_feedback = feedback
    await session.commit()
    await session.refresh(query_obj)
    return query_obj


# ============================================================
# MODEL_REGISTRY CRUD
# ============================================================

async def register_model(
    session: AsyncSession,
    model_name: str,
    model_version: str,
    model_type: str,
    embedding_type: str,
    file_path: Optional[str] = None,
    mlflow_run_id: Optional[str] = None,
    performance_metrics: Optional[Dict] = None,
    status: str = "staging"
) -> ModelRegistry:
    """Зарегистрировать модель."""
    model = ModelRegistry(
        model_name=model_name,
        model_version=model_version,
        model_type=model_type,
        embedding_type=embedding_type,
        file_path=file_path,
        mlflow_run_id=mlflow_run_id,
        performance_metrics=performance_metrics,
        status=status,
        is_active=False
    )
    session.add(model)
    await session.commit()
    await session.refresh(model)
    return model


async def get_active_model(
    session: AsyncSession,
    model_type: str
) -> Optional[ModelRegistry]:
    """Получить активную модель по типу."""
    result = await session.execute(
        select(ModelRegistry).where(
            and_(
                ModelRegistry.model_type == model_type,
                ModelRegistry.is_active == True
            )
        )
    )
    return result.scalar_one_or_none()


async def promote_model_to_production(
    session: AsyncSession,
    model_id: int
) -> Optional[ModelRegistry]:
    """Перевести модель в production."""
    model = await session.execute(
        select(ModelRegistry).where(ModelRegistry.id == model_id)
    )
    model_obj = model.scalar_one_or_none()
    if not model_obj:
        return None
    
    # Деактивировать другие модели того же типа
    await session.execute(
        update(ModelRegistry)
        .where(ModelRegistry.model_type == model_obj.model_type)
        .values(is_active=False)
    )
    
    # Активировать выбранную модель
    model_obj.status = "production"
    model_obj.is_active = True
    model_obj.deployed_at = datetime.utcnow()
    
    await session.commit()
    await session.refresh(model_obj)
    return model_obj


async def archive_model(
    session: AsyncSession,
    model_id: int
) -> Optional[ModelRegistry]:
    """Архивировать модель."""
    model = await session.execute(
        select(ModelRegistry).where(ModelRegistry.id == model_id)
    )
    model_obj = model.scalar_one_or_none()
    if not model_obj:
        return None
    
    model_obj.status = "archived"
    model_obj.is_active = False
    
    await session.commit()
    await session.refresh(model_obj)
    return model_obj


# ============================================================
# PREPROCESSING_STATS CRUD
# ============================================================

async def create_preprocessing_stats(
    session: AsyncSession,
    dataset_version: str,
    total_articles: Optional[int] = None,
    train_count: Optional[int] = None,
    test_count: Optional[int] = None,
    class_distribution: Optional[Dict] = None,
    avg_title_length: Optional[float] = None,
    avg_description_length: Optional[float] = None,
    avg_word_count: Optional[float] = None,
    vocabulary_size: Optional[int] = None,
    preprocessing_steps: Optional[Dict] = None
) -> PreprocessingStats:
    """Создать статистику предобработки."""
    stats = PreprocessingStats(
        dataset_version=dataset_version,
        total_articles=total_articles,
        train_count=train_count,
        test_count=test_count,
        class_distribution=class_distribution,
        avg_title_length=avg_title_length,
        avg_description_length=avg_description_length,
        avg_word_count=avg_word_count,
        vocabulary_size=vocabulary_size,
        preprocessing_steps=preprocessing_steps
    )
    session.add(stats)
    await session.commit()
    await session.refresh(stats)
    return stats


# ============================================================
# SYSTEM_METRICS CRUD
# ============================================================

async def log_system_metric(
    session: AsyncSession,
    metric_name: str,
    metric_value: float,
    metric_type: Optional[str] = None,
    component: Optional[str] = None,
    extra_metadata: Optional[Dict] = None
) -> SystemMetric:
    """Залогировать системную метрику."""
    metric = SystemMetric(
        metric_name=metric_name,
        metric_value=metric_value,
        metric_type=metric_type,
        component=component,
        extra_metadata=extra_metadata
    )
    session.add(metric)
    await session.commit()
    await session.refresh(metric)
    return metric


async def get_system_metrics(
    session: AsyncSession,
    metric_name: Optional[str] = None,
    component: Optional[str] = None,
    limit: Optional[int] = None
) -> List[SystemMetric]:
    """Получить системные метрики."""
    query = select(SystemMetric)
    
    conditions = []
    if metric_name:
        conditions.append(SystemMetric.metric_name == metric_name)
    if component:
        conditions.append(SystemMetric.component == component)
    
    if conditions:
        query = query.where(and_(*conditions))
    
    query = query.order_by(desc(SystemMetric.created_at))
    
    if limit:
        query = query.limit(limit)
    
    result = await session.execute(query)
    return list(result.scalars().all())


# ============================================================
# DATA_VERSIONS CRUD
# ============================================================

async def create_data_version(
    session: AsyncSession,
    version_tag: str,
    data_type: Optional[str] = None,
    dvc_commit_hash: Optional[str] = None,
    file_path: Optional[str] = None,
    file_size: Optional[int] = None,
    checksum: Optional[str] = None,
    description: Optional[str] = None,
    is_current: bool = False
) -> DataVersion:
    """Создать версию данных."""
    version = DataVersion(
        version_tag=version_tag,
        data_type=data_type,
        dvc_commit_hash=dvc_commit_hash,
        file_path=file_path,
        file_size=file_size,
        checksum=checksum,
        description=description,
        is_current=is_current
    )
    
    # Если новая версия текущая, снять флаг с остальных
    if is_current:
        await session.execute(
            update(DataVersion)
            .where(and_(
                DataVersion.data_type == data_type,
                DataVersion.is_current == True
            ))
            .values(is_current=False)
        )
    
    session.add(version)
    await session.commit()
    await session.refresh(version)
    return version


async def get_current_data_version(
    session: AsyncSession,
    data_type: str
) -> Optional[DataVersion]:
    """Получить текущую версию данных."""
    result = await session.execute(
        select(DataVersion).where(
            and_(
                DataVersion.data_type == data_type,
                DataVersion.is_current == True
            )
        )
    )
    return result.scalar_one_or_none()


async def get_all_data_versions(
    session: AsyncSession,
    data_type: Optional[str] = None
) -> List[DataVersion]:
    """Получить все версии данных."""
    query = select(DataVersion).order_by(desc(DataVersion.created_at))
    
    if data_type:
        query = query.where(DataVersion.data_type == data_type)
    
    result = await session.execute(query)
    return list(result.scalars().all())
