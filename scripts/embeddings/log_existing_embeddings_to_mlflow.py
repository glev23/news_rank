"""
Скрипт для повторного логирования существующих эмбеддингов в MLflow.
Используется, если эмбеддинги были созданы, но не залогированы.
"""

import os
import sys
from pathlib import Path
import json
import numpy as np
from scipy import sparse
import mlflow
from datetime import datetime

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv()

print("=" * 70)
print("📊 ЛОГИРОВАНИЕ СУЩЕСТВУЮЩИХ ЭМБЕДДИНГОВ В MLFLOW")
print("=" * 70)
print(f"📅 Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# Устанавливаем tracking URI
tracking_uri = os.getenv(
    'MLFLOW_TRACKING_URI',
    'postgresql://postgres:postgres@localhost:5499/mlflow_db'
)
mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("NewsRank_Embeddings")

embeddings_dir = project_root / "data" / "processed" / "embeddings"

# Список эмбеддингов для логирования
embeddings_to_log = [
    {
        'name': 'TF-IDF',
        'dir': embeddings_dir / 'tfidf',
        'type': 'tfidf',
        'data_source': 'classical'
    },
    {
        'name': 'Word2Vec',
        'dir': embeddings_dir / 'word2vec',
        'type': 'word2vec',
        'data_source': 'classical'
    },
    {
        'name': 'FastText',
        'dir': embeddings_dir / 'fasttext',
        'type': 'fasttext',
        'data_source': 'classical'
    }
]

for emb_info in embeddings_to_log:
    emb_dir = emb_info['dir']
    metadata_path = emb_dir / 'metadata.json'
    
    if not metadata_path.exists():
        print(f"⚠️  {emb_info['name']}: metadata.json не найден, пропускаем")
        continue
    
    print(f"\n📝 Логирование {emb_info['name']}...")
    
    # Загружаем метаданные
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    # Загружаем эмбеддинги для получения размеров
    try:
        if emb_info['type'] == 'tfidf':
            train_emb = sparse.load_npz(emb_dir / 'train_tfidf.npz')
            test_emb = sparse.load_npz(emb_dir / 'test_tfidf.npz')
        else:
            train_emb = np.load(emb_dir / f"train_{emb_info['type']}.npy")
            test_emb = np.load(emb_dir / f"test_{emb_info['type']}.npy")
        
        print(f"   ✅ Эмбеддинги загружены")
        print(f"      Train: {train_emb.shape}")
        print(f"      Test: {test_emb.shape}")
        
        # Логируем в MLflow
        with mlflow.start_run(run_name=f"{emb_info['name']}_Embeddings"):
            # Параметры из метаданных
            if 'parameters' in metadata:
                mlflow.log_params(metadata['parameters'])
            
            mlflow.log_param("embedding_type", emb_info['type'])
            mlflow.log_param("data_source", emb_info['data_source'])
            
            # Метрики
            mlflow.log_metric("embedding_dim", metadata.get('embedding_dim', train_emb.shape[1]))
            mlflow.log_metric("train_samples", metadata.get('train_samples', train_emb.shape[0]))
            mlflow.log_metric("test_samples", metadata.get('test_samples', test_emb.shape[0]))
            
            if 'vocabulary_size' in metadata:
                mlflow.log_metric("vocabulary_size", metadata['vocabulary_size'])
            
            if emb_info['type'] == 'tfidf':
                sparsity = 1.0 - (train_emb.nnz / (train_emb.shape[0] * train_emb.shape[1]))
                mlflow.log_metric("sparsity", sparsity)
            
            # Артефакты
            mlflow.log_artifact(str(metadata_path))
            
            print(f"   ✅ {emb_info['name']} залогирован в MLflow")
            
    except Exception as e:
        print(f"   ❌ Ошибка при логировании {emb_info['name']}: {e}")

print("\n" + "=" * 70)
print("✅ ЛОГИРОВАНИЕ ЗАВЕРШЕНО!")
print("=" * 70)
print("\n📝 Теперь откройте MLflow UI:")
print("   http://127.0.0.1:5000")

