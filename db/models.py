"""
Модели SQLAlchemy для базы данных NewsRank.
"""
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    JSON, Boolean, Column, DateTime, Float, Integer, 
    String, Text, BigInteger, ForeignKey, LargeBinary, 
    CheckConstraint, Index, UniqueConstraint
)
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship, Mapped, mapped_column

from .database import Base


# ============================================================
# ТАБЛИЦА 1: NEWS_ARTICLES
# ============================================================

class NewsArticle(Base):
    """Хранение новостных статей из AG News датасета."""
    
    __tablename__ = "news_articles"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    class_index: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    class_name: Mapped[str] = mapped_column(String(50), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    combined_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    cleaned_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    text_length: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    word_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    is_train: Mapped[bool] = mapped_column(Boolean, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        server_default=func.now(),
        onupdate=func.now()
    )
    
    # Relationships
    embeddings: Mapped[list["Embedding"]] = relationship(
        "Embedding", 
        back_populates="article",
        cascade="all, delete-orphan"
    )
    classification_results: Mapped[list["ClassificationResult"]] = relationship(
        "ClassificationResult",
        back_populates="article",
        cascade="all, delete-orphan"
    )
    
    __table_args__ = (
        CheckConstraint('class_index >= 1 AND class_index <= 4', name='check_class_index'),
        Index('idx_news_created_at', 'created_at'),
    )
    
    def __repr__(self):
        return f"<NewsArticle(id={self.id}, class={self.class_name}, title='{self.title[:50]}...')>"


# ============================================================
# ТАБЛИЦА 2: EMBEDDINGS
# ============================================================

class Embedding(Base):
    """Хранение векторных представлений новостей."""
    
    __tablename__ = "embeddings"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    article_id: Mapped[int] = mapped_column(
        Integer, 
        ForeignKey("news_articles.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    embedding_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    vector: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    vector_dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        server_default=func.now()
    )
    
    # Relationships
    article: Mapped["NewsArticle"] = relationship("NewsArticle", back_populates="embeddings")
    
    __table_args__ = (
        UniqueConstraint('article_id', 'embedding_type', name='unique_article_embedding'),
    )
    
    def __repr__(self):
        return f"<Embedding(id={self.id}, type={self.embedding_type}, dim={self.vector_dimension})>"


# ============================================================
# ТАБЛИЦА 3: ML_EXPERIMENTS
# ============================================================

class MLExperiment(Base):
    """Трекинг ML экспериментов (дополнение к MLflow)."""
    
    __tablename__ = "ml_experiments"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_name: Mapped[str] = mapped_column(String(255), nullable=False)
    run_id: Mapped[Optional[str]] = mapped_column(String(255), unique=True, nullable=True, index=True)
    model_type: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    embedding_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    hyperparameters: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    metrics: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    training_time: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    inference_time: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    memory_usage: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    model_size: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="running", index=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        server_default=func.now()
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), 
        nullable=True
    )
    
    # Relationships
    classification_results: Mapped[list["ClassificationResult"]] = relationship(
        "ClassificationResult",
        back_populates="experiment",
        cascade="all, delete-orphan"
    )
    
    def __repr__(self):
        return f"<MLExperiment(id={self.id}, model={self.model_type}, embedding={self.embedding_type}, status={self.status})>"


# ============================================================
# ТАБЛИЦА 4: CLASSIFICATION_RESULTS
# ============================================================

class ClassificationResult(Base):
    """Результаты классификации для анализа."""
    
    __tablename__ = "classification_results"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("ml_experiments.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    article_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("news_articles.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    true_class: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_class: Mapped[int] = mapped_column(Integer, nullable=False)
    prediction_proba: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    is_correct: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True, index=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        server_default=func.now()
    )
    
    # Relationships
    experiment: Mapped["MLExperiment"] = relationship("MLExperiment", back_populates="classification_results")
    article: Mapped["NewsArticle"] = relationship("NewsArticle", back_populates="classification_results")
    
    def __repr__(self):
        return f"<ClassificationResult(id={self.id}, true={self.true_class}, pred={self.predicted_class}, correct={self.is_correct})>"


# ============================================================
# ТАБЛИЦА 5: USER_QUERIES
# ============================================================

class UserQuery(Base):
    """Логирование запросов пользователей (для будущего)."""
    
    __tablename__ = "user_queries"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True, index=True)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    query_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True, index=True)
    model_used: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, index=True)
    embedding_used: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    results_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    response_time: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    top_predictions: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    user_feedback: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        server_default=func.now(),
        index=True
    )
    
    __table_args__ = (
        CheckConstraint('user_feedback IS NULL OR (user_feedback >= 1 AND user_feedback <= 5)', name='check_feedback_range'),
    )
    
    def __repr__(self):
        return f"<UserQuery(id={self.id}, type={self.query_type}, model={self.model_used})>"


# ============================================================
# ТАБЛИЦА 6: MODEL_REGISTRY
# ============================================================

class ModelRegistry(Base):
    """Регистр обученных моделей."""
    
    __tablename__ = "model_registry"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_version: Mapped[str] = mapped_column(String(50), nullable=False)
    model_type: Mapped[str] = mapped_column(String(100), nullable=False)
    embedding_type: Mapped[str] = mapped_column(String(50), nullable=False)
    file_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    mlflow_run_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    performance_metrics: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="staging", index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    deployed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        server_default=func.now(),
        onupdate=func.now()
    )
    
    __table_args__ = (
        UniqueConstraint('model_name', 'model_version', name='unique_model_version'),
        Index('idx_registry_name_version', 'model_name', 'model_version'),
    )
    
    def __repr__(self):
        return f"<ModelRegistry(id={self.id}, name={self.model_name}, version={self.model_version}, status={self.status})>"


# ============================================================
# ТАБЛИЦА 7: PREPROCESSING_STATS
# ============================================================

class PreprocessingStats(Base):
    """Статистика предобработки данных."""
    
    __tablename__ = "preprocessing_stats"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_version: Mapped[str] = mapped_column(String(50), nullable=False)
    total_articles: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    train_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    test_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    class_distribution: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    avg_title_length: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_description_length: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_word_count: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    vocabulary_size: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    preprocessing_steps: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        server_default=func.now()
    )
    
    def __repr__(self):
        return f"<PreprocessingStats(id={self.id}, version={self.dataset_version}, articles={self.total_articles})>"


# ============================================================
# ТАБЛИЦА 8: SYSTEM_METRICS
# ============================================================

class SystemMetric(Base):
    """Системные метрики и мониторинг."""
    
    __tablename__ = "system_metrics"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    metric_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    metric_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True, index=True)
    component: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, index=True)
    extra_metadata: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)  # Переименовано из metadata (зарезервированное имя)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        server_default=func.now(),
        index=True
    )
    
    def __repr__(self):
        return f"<SystemMetric(id={self.id}, name={self.metric_name}, value={self.metric_value})>"


# ============================================================
# ТАБЛИЦА 9: DATA_VERSIONS
# ============================================================

class DataVersion(Base):
    """Версионирование данных (интеграция с DVC)."""
    
    __tablename__ = "data_versions"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version_tag: Mapped[str] = mapped_column(String(50), nullable=False, unique=True, index=True)
    dvc_commit_hash: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    data_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True, index=True)
    file_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    file_size: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    checksum: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_current: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        server_default=func.now()
    )
    
    def __repr__(self):
        return f"<DataVersion(id={self.id}, tag={self.version_tag}, type={self.data_type}, current={self.is_current})>"
