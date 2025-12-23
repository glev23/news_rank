"""
Скрипт для генерации Multilingual-E5 эмбеддингов.
Использует данные с минимальной предобработкой (transformer).
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import mlflow

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv()

print("=" * 70)
print("🔤 ГЕНЕРАЦИЯ MULTILINGUAL-E5 ЭМБЕДДИНГОВ")
print("=" * 70)
print(f"📅 Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


# ============================================================================
# 1. ЗАГРУЗКА ДАННЫХ
# ============================================================================
print("1️⃣ Загрузка данных с минимальной обработкой (transformer)...")

data_dir = project_root / "data" / "processed" / "cleaned"
train_df = pd.read_csv(data_dir / "train_cleaned_transformer.csv")
test_df = pd.read_csv(data_dir / "test_cleaned_transformer.csv")

print(f"   ✅ Train: {len(train_df):,} образцов")
print(f"   ✅ Test:  {len(test_df):,} образцов")

# Используем combined_text и добавляем префикс "query: " как требуется для E5
train_texts = train_df['combined_text'].fillna('').apply(lambda x: f"query: {x}").tolist()
test_texts = test_df['combined_text'].fillna('').apply(lambda x: f"query: {x}").tolist()

print("   ✅ Добавлен префикс 'query: ' для всех текстов")


# ============================================================================
# 2. ЗАГРУЗКА E5 МОДЕЛИ
# ============================================================================
print("\n2️⃣ Загрузка Multilingual-E5 модели...")

model_name = "intfloat/multilingual-e5-base"
print(f"   Модель: {model_name}")

# Проверяем наличие HF токена
hf_token = os.getenv("HF_TOKEN")
if hf_token:
    print("   ✅ HF_TOKEN найден")
else:
    print("   ⚠️  HF_TOKEN не найден, используем публичный доступ")

print("\n   📥 Загрузка модели...")
model = SentenceTransformer(
    model_name,
    token=hf_token if hf_token else None
)

print(f"   ✅ Модель загружена")
print(f"   ✅ Размерность эмбеддингов: {model.get_sentence_embedding_dimension()}")


# ============================================================================
# 3. ГЕНЕРАЦИЯ ЭМБЕДДИНГОВ
# ============================================================================
print("\n3️⃣ Генерация эмбеддингов...")

def get_e5_embeddings(texts, model, batch_size=32, normalize=True):
    """Генерация E5 эмбеддингов для списка текстов."""
    embeddings = []
    
    for i in tqdm(range(0, len(texts), batch_size), desc="   Обработка батчей"):
        batch_texts = texts[i:i+batch_size]
        batch_embeddings = model.encode(
            batch_texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False
        )
        embeddings.append(batch_embeddings)
    
    return np.vstack(embeddings)

print("   📝 Генерация для train...")
train_embeddings = get_e5_embeddings(train_texts, model)

print("   📝 Генерация для test...")
test_embeddings = get_e5_embeddings(test_texts, model)

print(f"   ✅ Форма train эмбеддингов: {train_embeddings.shape}")
print(f"   ✅ Форма test эмбеддингов: {test_embeddings.shape}")


# ============================================================================
# 4. СОХРАНЕНИЕ ЭМБЕДДИНГОВ
# ============================================================================
print("\n4️⃣ Сохранение эмбеддингов...")

# Создаем директорию
embeddings_dir = project_root / "data" / "processed" / "embeddings" / "multilingual_e5"
embeddings_dir.mkdir(parents=True, exist_ok=True)

# Сохраняем эмбеддинги
np.save(embeddings_dir / "train_e5.npy", train_embeddings)
np.save(embeddings_dir / "test_e5.npy", test_embeddings)

print(f"   ✅ Сохранены train эмбеддинги: train_e5.npy")
print(f"   ✅ Сохранены test эмбеддинги: test_e5.npy")

# Сохраняем метаданные
metadata = {
    'timestamp': datetime.now().isoformat(),
    'embedding_type': 'multilingual_e5',
    'model_name': model_name,
    'train_samples': len(train_df),
    'test_samples': len(test_df),
    'embedding_dim': train_embeddings.shape[1],
    'normalized': True,
    'prefix': 'query: ',
    'data_source': 'train_cleaned_transformer.csv'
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
    
    with mlflow.start_run(run_name="Multilingual-E5_Embeddings"):
        # Логируем параметры
        mlflow.log_param("embedding_type", "multilingual_e5")
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("data_source", "transformer")
        mlflow.log_param("normalized", True)
        mlflow.log_param("prefix", "query: ")
        
        # Логируем метрики
        mlflow.log_metric("embedding_dim", train_embeddings.shape[1])
        mlflow.log_metric("train_samples", len(train_df))
        mlflow.log_metric("test_samples", len(test_df))
        
        # Логируем артефакты
        mlflow.log_artifact(str(embeddings_dir / "metadata.json"))
        
        print("   ✅ Данные залогированы в MLflow")
        
except Exception as e:
    print(f"   ⚠️  Ошибка при логировании в MLflow: {e}")


# ============================================================================
# 6. СТАТИСТИКА
# ============================================================================
print("\n" + "=" * 70)
print("📊 СТАТИСТИКА MULTILINGUAL-E5 ЭМБЕДДИНГОВ")
print("=" * 70)

print(f"\n✅ Модель: {model_name}")
print(f"✅ Размерность эмбеддингов: {train_embeddings.shape[1]}")
print(f"✅ Train образцов: {train_embeddings.shape[0]:,}")
print(f"✅ Test образцов: {test_embeddings.shape[0]:,}")
print(f"✅ Нормализованы: Да")
print(f"✅ Префикс: 'query: '")

print("\n" + "=" * 70)
print("✅ MULTILINGUAL-E5 ЭМБЕДДИНГИ СОЗДАНЫ!")
print("=" * 70)

print("\n📝 СЛЕДУЮЩИЙ ШАГ:")
print("   python scripts/embeddings/generate_bge.py")

