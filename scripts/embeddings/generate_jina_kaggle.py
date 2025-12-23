"""
Скрипт для генерации Jina эмбеддингов на Kaggle GPU.
Использует данные с минимальной предобработкой (transformer).
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import torch

print("=" * 70)
print("ГЕНЕРАЦИЯ JINA ЭМБЕДДИНГОВ")
print("=" * 70)
print(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# НАСТРОЙКА ПУТЕЙ (для Kaggle)
# ============================================================================
# На Kaggle данные обычно в /kaggle/input/, результаты в /kaggle/working/
DATA_DIR = Path("/kaggle/input") / "newsrank-data" / "processed" / "cleaned"
OUTPUT_DIR = Path("/kaggle/working") / "embeddings" / "jina"

# Если данные в другом месте, можно изменить:
# DATA_DIR = Path("/kaggle/working") / "data" / "processed" / "cleaned"
# OUTPUT_DIR = Path("/kaggle/working") / "embeddings" / "jina"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# 1. ЗАГРУЗКА ДАННЫХ
# ============================================================================
print("1. Загрузка данных с минимальной обработкой (transformer)...")

train_df = pd.read_csv(DATA_DIR / "train_cleaned_transformer.csv")
test_df = pd.read_csv(DATA_DIR / "test_cleaned_transformer.csv")

print(f"   Train: {len(train_df):,} образцов")
print(f"   Test:  {len(test_df):,} образцов")

# Используем combined_text (минимально обработанный текст)
train_texts = train_df['combined_text'].fillna('').tolist()
test_texts = test_df['combined_text'].fillna('').tolist()

# ============================================================================
# 2. ЗАГРУЗКА JINA МОДЕЛИ
# ============================================================================
print("\n2. Загрузка Jina модели...")

model_name = "jinaai/jina-embeddings-v3"
print(f"   Модель: {model_name}")

# Проверяем наличие HF токена (можно задать через Secrets в Kaggle)
hf_token = os.getenv("HF_TOKEN", os.getenv("HUGGINGFACE_TOKEN"))
if hf_token:
    print("   HF_TOKEN найден")
else:
    print("   HF_TOKEN не найден, используем публичный доступ")

# Проверяем GPU
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Память GPU: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

print("\n   Загрузка модели...")
model = SentenceTransformer(
    model_name,
    token=hf_token if hf_token else None,
    device='cuda' if torch.cuda.is_available() else 'cpu',
    trust_remote_code=True
)

print(f"   Модель загружена")
print(f"   Размерность эмбеддингов: {model.get_sentence_embedding_dimension()}")

# ============================================================================
# 3. ГЕНЕРАЦИЯ ЭМБЕДДИНГОВ
# ============================================================================
print("\n3. Генерация эмбеддингов...")

def get_jina_embeddings(texts, model, batch_size=32, task='classification'):
    """Генерация Jina эмбеддингов для списка текстов.
    
    Args:
        texts: Список текстов
        model: SentenceTransformer модель
        batch_size: Размер батча
        task: Тип задачи ('classification', 'retrieval.query', 'retrieval.passage', 
              'separation', 'text-matching')
    """
    embeddings = []
    
    for i in tqdm(range(0, len(texts), batch_size), desc="   Обработка батчей"):
        batch_texts = texts[i:i+batch_size]
        batch_embeddings = model.encode(
            batch_texts,
            batch_size=batch_size,
            task=task,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        embeddings.append(batch_embeddings)
    
    return np.vstack(embeddings)

print("   Генерация для train...")
train_embeddings = get_jina_embeddings(train_texts, model)

print("   Генерация для test...")
test_embeddings = get_jina_embeddings(test_texts, model)

print(f"   Форма train эмбеддингов: {train_embeddings.shape}")
print(f"   Форма test эмбеддингов: {test_embeddings.shape}")

# ============================================================================
# 4. СОХРАНЕНИЕ ЭМБЕДДИНГОВ
# ============================================================================
print("\n4. Сохранение эмбеддингов...")

# Сохраняем эмбеддинги
np.save(OUTPUT_DIR / "train_jina.npy", train_embeddings)
np.save(OUTPUT_DIR / "test_jina.npy", test_embeddings)

print(f"   Сохранены train эмбеддинги: train_jina.npy")
print(f"   Сохранены test эмбеддинги: test_jina.npy")

# Сохраняем метаданные
metadata = {
    'timestamp': datetime.now().isoformat(),
    'embedding_type': 'jina',
    'model_name': model_name,
    'train_samples': len(train_df),
    'test_samples': len(test_df),
    'embedding_dim': train_embeddings.shape[1],
    'normalized': True,
    'task': 'classification',
    'data_source': 'train_cleaned_transformer.csv'
}

import json
with open(OUTPUT_DIR / "metadata.json", 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2)

print(f"   Сохранены метаданные: metadata.json")

# ============================================================================
# 5. СТАТИСТИКА
# ============================================================================
print("\n" + "=" * 70)
print("СТАТИСТИКА JINA ЭМБЕДДИНГОВ")
print("=" * 70)

print(f"\nМодель: {model_name}")
print(f"Размерность эмбеддингов: {train_embeddings.shape[1]}")
print(f"Train образцов: {train_embeddings.shape[0]:,}")
print(f"Test образцов: {test_embeddings.shape[0]:,}")
print(f"Нормализованы: Да")
print(f"Task: classification")

print("\n" + "=" * 70)
print("JINA ЭМБЕДДИНГИ СОЗДАНЫ!")
print("=" * 70)
print(f"\nРезультаты сохранены в: {OUTPUT_DIR}")

