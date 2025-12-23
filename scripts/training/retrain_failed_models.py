"""
Скрипт для переобучения неудачных экспериментов.
Переобучает только XGBoost (все эмбеддинги) и CatBoost + TF-IDF.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime
import yaml
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
import json
import pickle

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv()

# Импорты моделей
import xgboost as xgb
from catboost import CatBoostClassifier

print("=" * 70)
print("ПЕРЕОБУЧЕНИЕ НЕУДАЧНЫХ ЭКСПЕРИМЕНТОВ")
print("=" * 70)
print(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# НАСТРОЙКА
# ============================================================================
# Загружаем параметры
with open(project_root / "params.yaml", 'r', encoding='utf-8') as f:
    params = yaml.safe_load(f)

training_params = params['training']

# Настройка MLflow
mlflow.set_tracking_uri(os.getenv(
    'MLFLOW_TRACKING_URI',
    'postgresql://postgres:postgres@localhost:5499/mlflow_db'
))
mlflow.set_experiment("NewsRank_Classification")

# Пути
embeddings_dir = project_root / "data" / "processed" / "embeddings"
cleaned_dir = project_root / "data" / "processed" / "cleaned"
models_dir = project_root / "models" / "saved"

# Список эмбеддингов
EMBEDDING_TYPES = {
    'tfidf': {
        'file_train': 'train_tfidf.npz',
        'file_test': 'test_tfidf.npz',
        'sparse': True,
        'data_source': 'classical'
    },
    'word2vec': {
        'file_train': 'train_word2vec.npy',
        'file_test': 'test_word2vec.npy',
        'sparse': False,
        'data_source': 'classical'
    },
    'fasttext': {
        'file_train': 'train_fasttext.npy',
        'file_test': 'test_fasttext.npy',
        'sparse': False,
        'data_source': 'classical'
    },
    'bert': {
        'file_train': 'train_bert.npy',
        'file_test': 'test_bert.npy',
        'sparse': False,
        'data_source': 'transformer'
    },
    'jina': {
        'file_train': 'train_jina.npy',
        'file_test': 'test_jina.npy',
        'sparse': False,
        'data_source': 'transformer'
    },
    'multilingual_e5': {
        'file_train': 'train_e5.npy',
        'file_test': 'test_e5.npy',
        'sparse': False,
        'data_source': 'transformer'
    },
    'bge': {
        'file_train': 'train_bge.npy',
        'file_test': 'test_bge.npy',
        'sparse': False,
        'data_source': 'transformer'
    }
}

# Загружаем метки
print("1. Загрузка меток...")
train_labels_df = pd.read_csv(cleaned_dir / "train_cleaned_transformer.csv")
test_labels_df = pd.read_csv(cleaned_dir / "test_cleaned_transformer.csv")

y_train = train_labels_df['Class Index'].values - 1
y_test = test_labels_df['Class Index'].values - 1

print(f"   Train меток: {len(y_train):,}")
print(f"   Test меток: {len(y_test):,}")

# ============================================================================
# ФУНКЦИИ
# ============================================================================
def load_embeddings(emb_type: str, split: str = 'train'):
    """Загрузка эмбеддингов."""
    emb_info = EMBEDDING_TYPES[emb_type]
    emb_path = embeddings_dir / emb_type
    
    if split == 'train':
        file_path = emb_path / emb_info['file_train']
    else:
        file_path = emb_path / emb_info['file_test']
    
    if emb_info['sparse']:
        from scipy import sparse
        return sparse.load_npz(file_path)
    else:
        return np.load(file_path)

def train_xgboost(X_train, y_train, X_val, y_val, X_test, y_test, params):
    """Обучение XGBoost."""
    from scipy import sparse
    if sparse.issparse(X_train):
        print("      Конвертация sparse в dense для XGBoost...")
        X_train = X_train.toarray()
        X_val = X_val.toarray()
        X_test = X_test.toarray()
    
    model = xgb.XGBClassifier(
        n_estimators=params['n_estimators'],
        max_depth=params['max_depth'],
        learning_rate=params['learning_rate'],
        subsample=params['subsample'],
        colsample_bytree=params['colsample_bytree'],
        objective=params['objective'],
        num_class=params['num_class'],
        random_state=params['random_state'],
        n_jobs=params['n_jobs'],
        early_stopping_rounds=params['early_stopping_rounds']
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)
    y_pred_test = model.predict(X_test)
    
    metrics = {
        'train_accuracy': accuracy_score(y_train, y_pred_train),
        'val_accuracy': accuracy_score(y_val, y_pred_val),
        'test_accuracy': accuracy_score(y_test, y_pred_test),
        'test_f1_macro': f1_score(y_test, y_pred_test, average='macro'),
        'test_f1_weighted': f1_score(y_test, y_pred_test, average='weighted'),
        'test_precision_macro': precision_score(y_test, y_pred_test, average='macro'),
        'test_precision_weighted': precision_score(y_test, y_pred_test, average='weighted'),
        'test_recall_macro': recall_score(y_test, y_pred_test, average='macro'),
        'test_recall_weighted': recall_score(y_test, y_pred_test, average='weighted'),
    }
    
    return model, metrics, y_pred_test

def train_catboost_tfidf(X_train, y_train, X_val, y_val, X_test, y_test, params):
    """Обучение CatBoost для TF-IDF с агрессивной оптимизацией памяти."""
    from scipy import sparse
    print("      Агрессивная оптимизация для TF-IDF...")
    
    # Используем подвыборку признаков для TF-IDF
    # Берем топ-2000 признаков по дисперсии (меньше для экономии памяти)
    print("      Выбор топ-2000 признаков...")
    
    # Используем только часть данных для вычисления дисперсии
    sample_size = min(20000, X_train.shape[0])
    sample_indices = np.random.choice(X_train.shape[0], sample_size, replace=False)
    X_train_sample = X_train[sample_indices].toarray()
    
    # Вычисляем дисперсию по каждому признаку
    variances = np.var(X_train_sample, axis=0)
    top_features = np.argsort(variances)[-2000:]  # Топ-2000 признаков
    
    # Конвертируем только нужные признаки
    print("      Конвертация sparse в dense (только выбранные признаки)...")
    X_train = X_train[:, top_features].toarray()
    X_val = X_val[:, top_features].toarray()
    X_test = X_test[:, top_features].toarray()
    
    # Дополнительно уменьшаем количество образцов для обучения
    if X_train.shape[0] > 50000:
        print("      Уменьшение количества образцов до 50000...")
        indices = np.random.choice(X_train.shape[0], 50000, replace=False)
        X_train = X_train[indices]
        y_train = y_train[indices]
    
    if X_val.shape[0] > 10000:
        print("      Уменьшение валидационной выборки до 10000...")
        indices = np.random.choice(X_val.shape[0], 10000, replace=False)
        X_val = X_val[indices]
        y_val = y_val[indices]
    
    print(f"      Финальные размеры: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")
    
    # Уменьшаем параметры для экономии памяти
    model = CatBoostClassifier(
        iterations=min(params['iterations'], 50),  # Меньше итераций
        depth=min(params['depth'], 4),  # Меньшая глубина
        learning_rate=params['learning_rate'],
        loss_function=params['loss_function'],
        classes_count=params['classes_count'],
        random_state=params['random_state'],
        thread_count=1,  # Один поток для экономии памяти
        verbose=params['verbose'],
        max_bin=128  # Уменьшаем количество бинов
    )
    
    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=params['early_stopping_rounds']
    )
    
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)
    y_pred_test = model.predict(X_test)
    
    metrics = {
        'train_accuracy': accuracy_score(y_train, y_pred_train),
        'val_accuracy': accuracy_score(y_val, y_pred_val),
        'test_accuracy': accuracy_score(y_test, y_pred_test),
        'test_f1_macro': f1_score(y_test, y_pred_test, average='macro'),
        'test_f1_weighted': f1_score(y_test, y_pred_test, average='weighted'),
        'test_precision_macro': precision_score(y_test, y_pred_test, average='macro'),
        'test_precision_weighted': precision_score(y_test, y_pred_test, average='weighted'),
        'test_recall_macro': recall_score(y_test, y_pred_test, average='macro'),
        'test_recall_weighted': recall_score(y_test, y_pred_test, average='weighted'),
    }
    
    # Сохраняем информацию о выбранных признаках
    model.top_features = top_features
    
    return model, metrics, y_pred_test

# ============================================================================
# ПЕРЕОБУЧЕНИЕ
# ============================================================================
print("\n2. Переобучение неудачных экспериментов...\n")

results = []

# XGBoost для всех эмбеддингов
print("=" * 70)
print("МОДЕЛЬ: XGBOOST")
print("=" * 70)

for emb_type in EMBEDDING_TYPES.keys():
    print(f"\n  Эмбеддинг: {emb_type}")
    
    try:
        X_train = load_embeddings(emb_type, 'train')
        X_test = load_embeddings(emb_type, 'test')
        
        print(f"    Train форма: {X_train.shape}")
        print(f"    Test форма: {X_test.shape}")
        
        # Разделение train на train/val
        from scipy import sparse
        if sparse.issparse(X_train):
            indices = np.arange(len(y_train))
            train_indices, val_indices = train_test_split(
                indices,
                test_size=training_params['validation_size'],
                random_state=training_params['random_state'],
                stratify=y_train
            )
            X_train_split = X_train[train_indices]
            X_val_split = X_train[val_indices]
            y_train_split = y_train[train_indices]
            y_val_split = y_train[val_indices]
        else:
            X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
                X_train, y_train,
                test_size=training_params['validation_size'],
                random_state=training_params['random_state'],
                stratify=y_train
            )
        
        model_params = training_params['xgboost']
        model, metrics, y_pred = train_xgboost(
            X_train_split, y_train_split, X_val_split, y_val_split, X_test, y_test, model_params
        )
        
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Сохранение модели
        model_path = models_dir / f"xgboost_{emb_type}.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        # Логирование в MLflow
        run_name = f"xgboost_{emb_type}"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_param("model_type", "xgboost")
            mlflow.log_param("embedding_type", emb_type)
            mlflow.log_param("data_source", EMBEDDING_TYPES[emb_type]['data_source'])
            mlflow.log_params(model_params)
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(model_path))
            
            import matplotlib.pyplot as plt
            import seaborn as sns
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title(f'Confusion Matrix: {run_name}')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            cm_path = models_dir / f"{run_name}_cm.png"
            plt.savefig(cm_path)
            plt.close()
            mlflow.log_artifact(str(cm_path))
        
        result = {
            'model': 'xgboost',
            'embedding': emb_type,
            'metrics': metrics,
            'confusion_matrix': cm.tolist(),
            'classification_report': report
        }
        results.append(result)
        
        print(f"    ✅ Test Accuracy: {metrics['test_accuracy']:.4f}")
        print(f"    ✅ Test F1 (macro): {metrics['test_f1_macro']:.4f}")
        
    except Exception as e:
        print(f"    ❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        continue

# CatBoost для TF-IDF
print("\n" + "=" * 70)
print("МОДЕЛЬ: CATBOOST + TF-IDF")
print("=" * 70)

emb_type = 'tfidf'
print(f"\n  Эмбеддинг: {emb_type}")

try:
    X_train = load_embeddings(emb_type, 'train')
    X_test = load_embeddings(emb_type, 'test')
    
    print(f"    Train форма: {X_train.shape}")
    print(f"    Test форма: {X_test.shape}")
    
    # Разделение train на train/val
    from scipy import sparse
    indices = np.arange(len(y_train))
    train_indices, val_indices = train_test_split(
        indices,
        test_size=training_params['validation_size'],
        random_state=training_params['random_state'],
        stratify=y_train
    )
    X_train_split = X_train[train_indices]
    X_val_split = X_train[val_indices]
    y_train_split = y_train[train_indices]
    y_val_split = y_train[val_indices]
    
    model_params = training_params['catboost']
    model, metrics, y_pred = train_catboost_tfidf(
        X_train_split, y_train_split, X_val_split, y_val_split, X_test, y_test, model_params
    )
    
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    # Сохранение модели
    model_path = models_dir / f"catboost_{emb_type}.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Логирование в MLflow
    run_name = f"catboost_{emb_type}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("model_type", "catboost")
        mlflow.log_param("embedding_type", emb_type)
        mlflow.log_param("data_source", EMBEDDING_TYPES[emb_type]['data_source'])
        mlflow.log_param("feature_selection", "top_5000_by_variance")
        mlflow.log_params(model_params)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(model_path))
        
        import matplotlib.pyplot as plt
        import seaborn as sns
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix: {run_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        cm_path = models_dir / f"{run_name}_cm.png"
        plt.savefig(cm_path)
        plt.close()
        mlflow.log_artifact(str(cm_path))
    
    result = {
        'model': 'catboost',
        'embedding': emb_type,
        'metrics': metrics,
        'confusion_matrix': cm.tolist(),
        'classification_report': report
    }
    results.append(result)
    
    print(f"    ✅ Test Accuracy: {metrics['test_accuracy']:.4f}")
    print(f"    ✅ Test F1 (macro): {metrics['test_f1_macro']:.4f}")
    
except Exception as e:
    print(f"    ❌ Ошибка: {e}")
    import traceback
    traceback.print_exc()

# ============================================================================
# СОХРАНЕНИЕ РЕЗУЛЬТАТОВ В CSV И JSON
# ============================================================================
print("\n3. Сохранение результатов в CSV и JSON...")

reports_dir = project_root / "experiments" / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

# Загружаем существующие результаты, если они есть
existing_json_path = reports_dir / "training_results.json"
existing_csv_path = reports_dir / "training_results.csv"

existing_results = []
if existing_json_path.exists():
    with open(existing_json_path, 'r', encoding='utf-8') as f:
        existing_data = json.load(f)
        existing_results = existing_data.get('results', [])

# Объединяем существующие результаты с новыми
# Удаляем дубликаты (если модель+эмбеддинг уже есть, заменяем на новый результат)
existing_keys = {(r['model'], r['embedding']) for r in existing_results}
for result in results:
    key = (result['model'], result['embedding'])
    if key in existing_keys:
        # Удаляем старый результат
        existing_results = [r for r in existing_results if (r['model'], r['embedding']) != key]
    existing_results.append(result)

# Сохраняем обновленный JSON
json_data = {
    'timestamp': datetime.now().isoformat(),
    'total_experiments': len(existing_results),
    'results': existing_results
}

with open(existing_json_path, 'w', encoding='utf-8') as f:
    json.dump(json_data, f, indent=2, ensure_ascii=False)

print(f"   ✅ JSON обновлен: {existing_json_path}")

# Создаем/обновляем CSV
results_df = pd.DataFrame([
    {
        'model': r['model'],
        'embedding': r['embedding'],
        'test_accuracy': r['metrics']['test_accuracy'],
        'test_f1_macro': r['metrics']['test_f1_macro'],
        'test_f1_weighted': r['metrics']['test_f1_weighted'],
        'test_precision_macro': r['metrics']['test_precision_macro'],
        'test_recall_macro': r['metrics']['test_recall_macro'],
    }
    for r in existing_results
])

csv_path = reports_dir / "training_results.csv"
results_df.to_csv(csv_path, index=False)
print(f"   ✅ CSV обновлен: {csv_path}")

# ============================================================================
# ИТОГИ
# ============================================================================
print("\n" + "=" * 70)
print("✅ ПЕРЕОБУЧЕНИЕ ЗАВЕРШЕНО!")
print("=" * 70)
print(f"\nПереобучено экспериментов: {len(results)}")
print(f"Всего экспериментов в отчете: {len(existing_results)}")
print(f"Результаты в MLflow: {mlflow.get_tracking_uri()}")
print(f"Результаты сохранены в: {reports_dir}")

