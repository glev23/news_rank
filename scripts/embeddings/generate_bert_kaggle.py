"""
Скрипт для генерации BERT эмбеддингов на Kaggle GPU.
Использует данные с минимальной предобработкой (transformer).
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
from transformers import AutoTokenizer, AutoModel
import torch
from tqdm import tqdm

print("=" * 70)
print("ГЕНЕРАЦИЯ BERT ЭМБЕДДИНГОВ")
print("=" * 70)
print(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# НАСТРОЙКА ПУТЕЙ (для Kaggle)
# ============================================================================
# На Kaggle данные обычно в /kaggle/input/, результаты в /kaggle/working/
DATA_DIR = Path("/kaggle/input") / "newsrank-data" / "processed" / "cleaned"
OUTPUT_DIR = Path("/kaggle/working") / "embeddings" / "bert"

# Если данные в другом месте, можно изменить:
# DATA_DIR = Path("/kaggle/working") / "data" / "processed" / "cleaned"
# OUTPUT_DIR = Path("/kaggle/working") / "embeddings" / "bert"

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
# 2. ЗАГРУЗКА BERT МОДЕЛИ
# ============================================================================
print("\n2. Загрузка BERT модели...")

model_name = "bert-base-uncased"
print(f"   Модель: {model_name}")

# Проверяем наличие HF токена (можно задать через Secrets в Kaggle)
hf_token = os.getenv("HF_TOKEN", os.getenv("HUGGINGFACE_TOKEN"))
if hf_token:
    print("   HF_TOKEN найден")
else:
    print("   HF_TOKEN не найден, используем публичный доступ")

# Проверяем GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"   Устройство: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Память GPU: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

print("\n   Загрузка токенизатора и модели...")
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    token=hf_token if hf_token else None
)
model = AutoModel.from_pretrained(
    model_name,
    token=hf_token if hf_token else None
).to(device)
model.eval()

print(f"   Модель загружена на {device}")

# ============================================================================
# 3. ГЕНЕРАЦИЯ ЭМБЕДДИНГОВ
# ============================================================================
print("\n3. Генерация эмбеддингов...")

def get_bert_embeddings(texts, tokenizer, model, device, batch_size=32, max_length=512):
    """Генерация BERT эмбеддингов для списка текстов."""
    embeddings = []
    
    for i in tqdm(range(0, len(texts), batch_size), desc="   Обработка батчей"):
        batch_texts = texts[i:i+batch_size]
        
        # Токенизация
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        ).to(device)
        
        # Получение эмбеддингов
        with torch.no_grad():
            outputs = model(**encoded)
            # Используем [CLS] токен (первый токен)
            batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        embeddings.append(batch_embeddings)
    
    return np.vstack(embeddings)

print("   Генерация для train...")
train_embeddings = get_bert_embeddings(train_texts, tokenizer, model, device)

print("   Генерация для test...")
test_embeddings = get_bert_embeddings(test_texts, tokenizer, model, device)

print(f"   Форма train эмбеддингов: {train_embeddings.shape}")
print(f"   Форма test эмбеддингов: {test_embeddings.shape}")

# ============================================================================
# 4. СОХРАНЕНИЕ ЭМБЕДДИНГОВ
# ============================================================================
print("\n4. Сохранение эмбеддингов...")

# Сохраняем эмбеддинги
np.save(OUTPUT_DIR / "train_bert.npy", train_embeddings)
np.save(OUTPUT_DIR / "test_bert.npy", test_embeddings)

print(f"   Сохранены train эмбеддинги: train_bert.npy")
print(f"   Сохранены test эмбеддинги: test_bert.npy")

# Сохраняем метаданные
metadata = {
    'timestamp': datetime.now().isoformat(),
    'embedding_type': 'bert',
    'model_name': model_name,
    'train_samples': len(train_df),
    'test_samples': len(test_df),
    'embedding_dim': train_embeddings.shape[1],
    'max_length': 512,
    'data_source': 'train_cleaned_transformer.csv',
    'device': str(device)
}

import json
with open(OUTPUT_DIR / "metadata.json", 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2)

print(f"   Сохранены метаданные: metadata.json")

# ============================================================================
# 5. СТАТИСТИКА
# ============================================================================
print("\n" + "=" * 70)
print("СТАТИСТИКА BERT ЭМБЕДДИНГОВ")
print("=" * 70)

print(f"\nМодель: {model_name}")
print(f"Размерность эмбеддингов: {train_embeddings.shape[1]}")
print(f"Train образцов: {train_embeddings.shape[0]:,}")
print(f"Test образцов: {test_embeddings.shape[0]:,}")
print(f"Устройство: {device}")

print("\n" + "=" * 70)
print("BERT ЭМБЕДДИНГИ СОЗДАНЫ!")
print("=" * 70)
print(f"\nРезультаты сохранены в: {OUTPUT_DIR}")

