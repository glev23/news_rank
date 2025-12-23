"""
Скрипт для генерации FastText эмбеддингов.
Использует данные с полной предобработкой (classical).
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pickle
from datetime import datetime
from gensim.models import FastText
from gensim.models.callbacks import CallbackAny2Vec
import mlflow

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv()

print("=" * 70)
print("🔤 ГЕНЕРАЦИЯ FASTTEXT ЭМБЕДДИНГОВ")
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

# Подготавливаем тексты для FastText (нужны списки слов)
print("\n   📝 Токенизация текстов...")
train_texts = train_df['combined_text_cleaned'].fillna('').apply(lambda x: str(x).split()).tolist()
test_texts = test_df['combined_text_cleaned'].fillna('').apply(lambda x: str(x).split()).tolist()

# Объединяем train и test для обучения модели
all_texts = train_texts + test_texts
print(f"   ✅ Всего текстов для обучения: {len(all_texts):,}")


# ============================================================================
# 2. ОБУЧЕНИЕ FASTTEXT МОДЕЛИ
# ============================================================================
print("\n2️⃣ Обучение FastText модели...")

# Параметры из плана
fasttext_params = {
    'vector_size': 300,
    'window': 5,
    'min_count': 5,
    'workers': 4,
    'sg': 0,  # 0 = CBOW, 1 = Skip-gram
    'epochs': 10
}

print("   Параметры:")
for key, value in fasttext_params.items():
    print(f"      • {key}: {value}")

# Callback для отслеживания прогресса
class EpochLogger(CallbackAny2Vec):
    def __init__(self):
        self.epoch = 0
    
    def on_epoch_end(self, model):
        print(f"      Эпоха {self.epoch + 1}/{fasttext_params['epochs']} завершена")
        self.epoch += 1

epoch_logger = EpochLogger()

print("\n   🚀 Начало обучения...")
model = FastText(
    sentences=all_texts,
    callbacks=[epoch_logger],
    **fasttext_params
)

print(f"   ✅ Модель обучена!")
print(f"   ✅ Размер словаря: {len(model.wv):,} слов")


# ============================================================================
# 3. ГЕНЕРАЦИЯ ЭМБЕДДИНГОВ ДЛЯ ДОКУМЕНТОВ
# ============================================================================
print("\n3️⃣ Генерация эмбеддингов для документов...")

def get_document_embedding(text_tokens, model):
    """Усреднение векторов слов для получения вектора документа."""
    word_vectors = []
    for word in text_tokens:
        # FastText может обработать даже неизвестные слова через subword
        word_vectors.append(model.wv[word])
    
    if len(word_vectors) == 0:
        # Если нет слов, возвращаем нулевой вектор
        return np.zeros(model.vector_size)
    
    return np.mean(word_vectors, axis=0)

print("   📝 Генерация для train...")
train_embeddings = np.array([get_document_embedding(text, model) for text in train_texts])

print("   📝 Генерация для test...")
test_embeddings = np.array([get_document_embedding(text, model) for text in test_texts])

print(f"   ✅ Форма train эмбеддингов: {train_embeddings.shape}")
print(f"   ✅ Форма test эмбеддингов: {test_embeddings.shape}")


# ============================================================================
# 4. СОХРАНЕНИЕ ЭМБЕДДИНГОВ И МОДЕЛИ
# ============================================================================
print("\n4️⃣ Сохранение эмбеддингов и модели...")

# Создаем директорию
embeddings_dir = project_root / "data" / "processed" / "embeddings" / "fasttext"
embeddings_dir.mkdir(parents=True, exist_ok=True)

# Сохраняем эмбеддинги
np.save(embeddings_dir / "train_fasttext.npy", train_embeddings)
np.save(embeddings_dir / "test_fasttext.npy", test_embeddings)

print(f"   ✅ Сохранены train эмбеддинги: train_fasttext.npy")
print(f"   ✅ Сохранены test эмбеддинги: test_fasttext.npy")

# Сохраняем модель
model_path = embeddings_dir / "fasttext_model.model"
model.save(str(model_path))
print(f"   ✅ Сохранена модель: fasttext_model.model")

# Сохраняем метаданные
metadata = {
    'timestamp': datetime.now().isoformat(),
    'embedding_type': 'fasttext',
    'train_samples': len(train_df),
    'test_samples': len(test_df),
    'vocabulary_size': len(model.wv),
    'embedding_dim': model.vector_size,
    'parameters': fasttext_params,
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
    
    with mlflow.start_run(run_name="FastText_Embeddings"):
        # Логируем параметры
        mlflow.log_params(fasttext_params)
        mlflow.log_param("embedding_type", "fasttext")
        mlflow.log_param("data_source", "classical")
        
        # Логируем метрики
        mlflow.log_metric("vocabulary_size", len(model.wv))
        mlflow.log_metric("embedding_dim", model.vector_size)
        mlflow.log_metric("train_samples", len(train_df))
        mlflow.log_metric("test_samples", len(test_df))
        
        # Логируем артефакты
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(embeddings_dir / "metadata.json"))
        
        print("   ✅ Данные залогированы в MLflow")
        
except Exception as e:
    print(f"   ⚠️  Ошибка при логировании в MLflow: {e}")


# ============================================================================
# 6. СТАТИСТИКА
# ============================================================================
print("\n" + "=" * 70)
print("📊 СТАТИСТИКА FASTTEXT ЭМБЕДДИНГОВ")
print("=" * 70)

print(f"\n✅ Размер словаря: {len(model.wv):,} слов")
print(f"✅ Размерность эмбеддингов: {model.vector_size}")
print(f"✅ Train образцов: {train_embeddings.shape[0]:,}")
print(f"✅ Test образцов: {test_embeddings.shape[0]:,}")

# Тест на неизвестном слове (FastText может обработать)
print("\n📈 Тест на неизвестном слове (FastText преимущество):")
test_unknown = "xyz123unknown"
if test_unknown not in model.wv:
    print(f"   Слово '{test_unknown}' не в словаре, но FastText может создать вектор")
    vector = model.wv[test_unknown]
    print(f"   ✅ Вектор создан: форма {vector.shape}")

print("\n" + "=" * 70)
print("✅ FASTTEXT ЭМБЕДДИНГИ СОЗДАНЫ!")
print("=" * 70)

print("\n📝 СЛЕДУЮЩИЙ ШАГ:")
print("   python scripts/embeddings/generate_bert.py")

