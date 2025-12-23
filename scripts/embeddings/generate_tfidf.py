"""
Скрипт для генерации TF-IDF эмбеддингов.
Использует данные с полной предобработкой (classical).
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pickle
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
import mlflow

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv()

print("=" * 70)
print("🔤 ГЕНЕРАЦИЯ TF-IDF ЭМБЕДДИНГОВ")
print("=" * 70)
print(f"📅 Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


# ============================================================================
# 1. ЗАГРУЗКА ДАННЫХ
# ============================================================================
print("1️⃣ Загрузка обработанных данных (classical)...")

data_dir = project_root / "data" / "processed" / "cleaned"
train_df = pd.read_csv(data_dir / "train_cleaned_classical.csv")
test_df = pd.read_csv(data_dir / "test_cleaned_classical.csv")

print(f"   ✅ Train: {len(train_df):,} образцов")
print(f"   ✅ Test:  {len(test_df):,} образцов")

# Используем combined_text_cleaned (полностью обработанный текст)
train_texts = train_df['combined_text_cleaned'].fillna('').tolist()
test_texts = test_df['combined_text_cleaned'].fillna('').tolist()


# ============================================================================
# 2. СОЗДАНИЕ TF-IDF ВЕКТОРИЗАТОРА
# ============================================================================
print("\n2️⃣ Создание TF-IDF векторизатора...")

# Параметры из плана
tfidf_params = {
    'max_features': 10000,
    'ngram_range': (1, 2),  # unigrams и bigrams
    'min_df': 2,            # минимум 2 документа
    'max_df': 0.95,         # максимум 95% документов
    'sublinear_tf': True,   # использовать логарифмическое масштабирование
    'use_idf': True
}

print("   Параметры:")
for key, value in tfidf_params.items():
    print(f"      • {key}: {value}")

vectorizer = TfidfVectorizer(**tfidf_params)

# Обучаем на train данных
print("\n   📝 Обучение векторизатора на train данных...")
train_embeddings = vectorizer.fit_transform(train_texts)

print(f"   ✅ Размер словаря: {len(vectorizer.vocabulary_):,} слов")
print(f"   ✅ Форма train эмбеддингов: {train_embeddings.shape}")


# ============================================================================
# 3. ГЕНЕРАЦИЯ ЭМБЕДДИНГОВ ДЛЯ TEST
# ============================================================================
print("\n3️⃣ Генерация эмбеддингов для test...")

test_embeddings = vectorizer.transform(test_texts)
print(f"   ✅ Форма test эмбеддингов: {test_embeddings.shape}")


# ============================================================================
# 4. СОХРАНЕНИЕ ЭМБЕДДИНГОВ
# ============================================================================
print("\n4️⃣ Сохранение эмбеддингов...")

# Создаем директорию
embeddings_dir = project_root / "data" / "processed" / "embeddings" / "tfidf"
embeddings_dir.mkdir(parents=True, exist_ok=True)

# Сохраняем эмбеддинги (sparse matrix)
from scipy import sparse

sparse.save_npz(embeddings_dir / "train_tfidf.npz", train_embeddings)
sparse.save_npz(embeddings_dir / "test_tfidf.npz", test_embeddings)

print(f"   ✅ Сохранены train эмбеддинги: train_tfidf.npz")
print(f"   ✅ Сохранены test эмбеддинги: test_tfidf.npz")

# Сохраняем векторизатор
vectorizer_path = embeddings_dir / "tfidf_vectorizer.pkl"
with open(vectorizer_path, 'wb') as f:
    pickle.dump(vectorizer, f)

print(f"   ✅ Сохранен векторизатор: tfidf_vectorizer.pkl")

# Сохраняем метаданные
metadata = {
    'timestamp': datetime.now().isoformat(),
    'embedding_type': 'tfidf',
    'train_samples': len(train_df),
    'test_samples': len(test_df),
    'vocabulary_size': len(vectorizer.vocabulary_),
    'embedding_dim': train_embeddings.shape[1],
    'parameters': tfidf_params,
    'data_source': 'train_cleaned_classical.csv'
}

import json
with open(embeddings_dir / "metadata.json", 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2)

print(f"   ✅ Сохранены метаданные: metadata.json")


# ============================================================================
# 5. ЛОГИРОВАНИЕ В MLFLOW
# ============================================================================
print("\n5️⃣ Логирование в MLflow...")

try:
    mlflow.set_experiment("NewsRank_Embeddings")
    
    with mlflow.start_run(run_name="TF-IDF_Embeddings"):
        # Логируем параметры
        mlflow.log_params(tfidf_params)
        mlflow.log_param("embedding_type", "tfidf")
        mlflow.log_param("data_source", "classical")
        
        # Логируем метрики
        mlflow.log_metric("vocabulary_size", len(vectorizer.vocabulary_))
        mlflow.log_metric("embedding_dim", train_embeddings.shape[1])
        mlflow.log_metric("train_samples", len(train_df))
        mlflow.log_metric("test_samples", len(test_df))
        mlflow.log_metric("sparsity", 1.0 - (train_embeddings.nnz / (train_embeddings.shape[0] * train_embeddings.shape[1])))
        
        # Логируем артефакты
        mlflow.log_artifact(str(vectorizer_path))
        mlflow.log_artifact(str(embeddings_dir / "metadata.json"))
        
        print("   ✅ Данные залогированы в MLflow")
        
except Exception as e:
    print(f"   ⚠️  Ошибка при логировании в MLflow: {e}")


# ============================================================================
# 6. СТАТИСТИКА
# ============================================================================
print("\n" + "=" * 70)
print("📊 СТАТИСТИКА TF-IDF ЭМБЕДДИНГОВ")
print("=" * 70)

print(f"\n✅ Размер словаря: {len(vectorizer.vocabulary_):,} слов")
print(f"✅ Размерность эмбеддингов: {train_embeddings.shape[1]:,}")
print(f"✅ Train образцов: {train_embeddings.shape[0]:,}")
print(f"✅ Test образцов: {test_embeddings.shape[0]:,}")

# Расчет sparsity
train_sparsity = 1.0 - (train_embeddings.nnz / (train_embeddings.shape[0] * train_embeddings.shape[1]))
print(f"✅ Разреженность (sparsity): {train_sparsity:.2%}")

# Топ-10 слов по IDF
feature_names = vectorizer.get_feature_names_out()
idf_scores = vectorizer.idf_
top_idf_indices = np.argsort(idf_scores)[-10:][::-1]

print("\n📈 Топ-10 слов с наибольшим IDF:")
for idx in top_idf_indices:
    print(f"   • {feature_names[idx]:20s}: {idf_scores[idx]:.4f}")

# Топ-10 слов с наименьшим IDF (самые частые)
bottom_idf_indices = np.argsort(idf_scores)[:10]
print("\n📉 Топ-10 наиболее частых слов (низкий IDF):")
for idx in bottom_idf_indices:
    print(f"   • {feature_names[idx]:20s}: {idf_scores[idx]:.4f}")

print("\n" + "=" * 70)
print("✅ TF-IDF ЭМБЕДДИНГИ СОЗДАНЫ!")
print("=" * 70)

print("\n📝 СЛЕДУЮЩИЙ ШАГ:")
print("   python scripts/embeddings/generate_word2vec.py")

