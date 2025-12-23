"""
Скрипт для обучения всех моделей классификации на всех типах эмбеддингов.
Создает 28 экспериментов (4 модели × 7 эмбеддингов).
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

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv()

# Импорты моделей
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

print("=" * 70)
print("ОБУЧЕНИЕ ВСЕХ МОДЕЛЕЙ КЛАССИФИКАЦИИ")
print("=" * 70)
print(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# НАСТРОЙКА
# ============================================================================
# Загружаем параметры
with open(project_root / "params.yaml", 'r', encoding='utf-8') as f:
    params = yaml.safe_load(f)

training_params = params['training']
evaluation_params = params['evaluation']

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
models_dir.mkdir(parents=True, exist_ok=True)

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

# Список моделей
MODELS = training_params['models']

# Загружаем метки
print("1. Загрузка меток...")
train_labels_df = pd.read_csv(cleaned_dir / "train_cleaned_transformer.csv")
test_labels_df = pd.read_csv(cleaned_dir / "test_cleaned_transformer.csv")

y_train = train_labels_df['Class Index'].values - 1  # Конвертируем 1-4 в 0-3
y_test = test_labels_df['Class Index'].values - 1

print(f"   Train меток: {len(y_train):,}")
print(f"   Test меток: {len(y_test):,}")
print(f"   Классы: {np.unique(y_train)}")

# ============================================================================
# ФУНКЦИИ ДЛЯ ЗАГРУЗКИ ЭМБЕДДИНГОВ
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
        embeddings = sparse.load_npz(file_path)
        # Возвращаем sparse матрицу - модели sklearn поддерживают sparse
        return embeddings
    else:
        return np.load(file_path)

# ============================================================================
# ФУНКЦИИ ДЛЯ ОБУЧЕНИЯ МОДЕЛЕЙ
# ============================================================================
def train_logistic_regression(X_train, y_train, X_val, y_val, X_test, y_test, params):
    """Обучение Logistic Regression."""
    # Для sparse матриц используем solver='liblinear' или 'saga'
    # Для больших данных используем меньше потоков
    solver = params['solver']
    n_jobs = params['n_jobs']
    
    # Если sparse матрица, используем более подходящий solver
    from scipy import sparse
    if sparse.issparse(X_train):
        if solver == 'lbfgs':
            solver = 'liblinear'  # liblinear лучше работает со sparse
        n_jobs = 1  # liblinear не поддерживает параллелизм
    
    model = LogisticRegression(
        max_iter=params['max_iter'],
        solver=solver,
        class_weight=params.get('class_weight', None),
        n_jobs=n_jobs,
        random_state=training_params['random_state']
    )
    
    model.fit(X_train, y_train)
    
    # Предсказания
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)
    y_pred_test = model.predict(X_test)
    
    # Метрики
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

def train_xgboost(X_train, y_train, X_val, y_val, X_test, y_test, params):
    """Обучение XGBoost."""
    # Для sparse матриц конвертируем в dense (XGBoost не поддерживает sparse напрямую)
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
        early_stopping_rounds=params['early_stopping_rounds']  # Параметр в конструкторе
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    # Предсказания
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)
    y_pred_test = model.predict(X_test)
    
    # Метрики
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

def train_lightgbm(X_train, y_train, X_val, y_val, X_test, y_test, params):
    """Обучение LightGBM."""
    model = lgb.LGBMClassifier(
        n_estimators=params['n_estimators'],
        max_depth=params['max_depth'],
        learning_rate=params['learning_rate'],
        num_leaves=params['num_leaves'],
        subsample=params['subsample'],
        colsample_bytree=params['colsample_bytree'],
        objective=params['objective'],
        num_class=params['num_class'],
        random_state=params['random_state'],
        n_jobs=params['n_jobs'],
        verbose=-1
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(params['early_stopping_rounds']), lgb.log_evaluation(0)]
    )
    
    # Предсказания
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)
    y_pred_test = model.predict(X_test)
    
    # Метрики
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

def train_catboost(X_train, y_train, X_val, y_val, X_test, y_test, params):
    """Обучение CatBoost."""
    # Для sparse матриц конвертируем в dense (CatBoost не поддерживает sparse напрямую)
    from scipy import sparse
    if sparse.issparse(X_train):
        print("      Конвертация sparse в dense для CatBoost...")
        # Для больших sparse матриц используем меньший размер выборки или батчи
        # Но для TF-IDF это может быть проблемой с памятью
        # Попробуем использовать только часть данных для TF-IDF
        if X_train.shape[1] > 5000:  # TF-IDF имеет 10000 признаков
            print("      ⚠️  TF-IDF слишком большой, используем подвыборку...")
            # Используем только первые 5000 признаков или случайную выборку
            # Или уменьшаем количество образцов
            sample_size = min(50000, X_train.shape[0])  # Максимум 50k образцов
            indices = np.random.choice(X_train.shape[0], sample_size, replace=False)
            X_train = X_train[indices].toarray()
            y_train = y_train[indices]
            val_sample_size = min(10000, X_val.shape[0])
            val_indices = np.random.choice(X_val.shape[0], val_sample_size, replace=False)
            X_val = X_val[val_indices].toarray()
            y_val = y_val[val_indices]
            X_test = X_test.toarray()
        else:
            X_train = X_train.toarray()
            X_val = X_val.toarray()
            X_test = X_test.toarray()
    
    model = CatBoostClassifier(
        iterations=params['iterations'],
        depth=params['depth'],
        learning_rate=params['learning_rate'],
        loss_function=params['loss_function'],
        classes_count=params['classes_count'],
        random_state=params['random_state'],
        thread_count=params['thread_count'],
        verbose=params['verbose']
    )
    
    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=params['early_stopping_rounds']
    )
    
    # Предсказания
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)
    y_pred_test = model.predict(X_test)
    
    # Метрики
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

# ============================================================================
# ОБУЧЕНИЕ ВСЕХ КОМБИНАЦИЙ
# ============================================================================
print("\n2. Обучение моделей...")
print(f"   Всего комбинаций: {len(MODELS)} × {len(EMBEDDING_TYPES)} = {len(MODELS) * len(EMBEDDING_TYPES)}\n")

results = []

for model_name in MODELS:
    print(f"\n{'='*70}")
    print(f"МОДЕЛЬ: {model_name.upper()}")
    print(f"{'='*70}")
    
    for emb_type in EMBEDDING_TYPES.keys():
        print(f"\n  Эмбеддинг: {emb_type}")
        
        try:
            # Загрузка эмбеддингов
            X_train = load_embeddings(emb_type, 'train')
            X_test = load_embeddings(emb_type, 'test')
            
            print(f"    Train форма: {X_train.shape}")
            print(f"    Test форма: {X_test.shape}")
            
            # Разделение train на train/val
            # Для sparse матриц используем специальную функцию
            from scipy import sparse
            if sparse.issparse(X_train):
                # Для sparse матриц используем индексы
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
            
            print(f"    Train split: {X_train_split.shape}")
            print(f"    Val split: {X_val_split.shape}")
            
            # Обучение модели
            model_params = training_params[model_name]
            
            if model_name == 'logistic_regression':
                model, metrics, y_pred = train_logistic_regression(
                    X_train_split, y_train_split, X_val_split, y_val_split, X_test, y_test, model_params
                )
            elif model_name == 'xgboost':
                model, metrics, y_pred = train_xgboost(
                    X_train_split, y_train_split, X_val_split, y_val_split, X_test, y_test, model_params
                )
            elif model_name == 'lightgbm':
                model, metrics, y_pred = train_lightgbm(
                    X_train_split, y_train_split, X_val_split, y_val_split, X_test, y_test, model_params
                )
            elif model_name == 'catboost':
                model, metrics, y_pred = train_catboost(
                    X_train_split, y_train_split, X_val_split, y_val_split, X_test, y_test, model_params
                )
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # Classification report
            report = classification_report(y_test, y_pred, output_dict=True)
            
            # Сохранение модели
            model_path = models_dir / f"{model_name}_{emb_type}.pkl"
            import pickle
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            
            # Логирование в MLflow
            run_name = f"{model_name}_{emb_type}"
            with mlflow.start_run(run_name=run_name):
                # Параметры
                mlflow.log_param("model_type", model_name)
                mlflow.log_param("embedding_type", emb_type)
                mlflow.log_param("data_source", EMBEDDING_TYPES[emb_type]['data_source'])
                mlflow.log_params(model_params)
                
                # Метрики
                mlflow.log_metrics(metrics)
                
                # Артефакты
                mlflow.log_artifact(str(model_path))
                
                # Confusion matrix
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
            
            # Сохранение результатов
            result = {
                'model': model_name,
                'embedding': emb_type,
                'metrics': metrics,
                'confusion_matrix': cm.tolist(),
                'classification_report': report
            }
            results.append(result)
            
            print(f"    ✅ Test Accuracy: {metrics['test_accuracy']:.4f}")
            print(f"    ✅ Test F1 (macro): {metrics['test_f1_macro']:.4f}")
            print(f"    ✅ Модель сохранена: {model_path.name}")
            
        except Exception as e:
            print(f"    ❌ Ошибка: {e}")
            import traceback
            traceback.print_exc()
            continue

# ============================================================================
# СОХРАНЕНИЕ СВОДНОГО ОТЧЕТА
# ============================================================================
print("\n3. Сохранение сводного отчета...")

report_path = project_root / "experiments" / "reports" / "training_results.json"
report_path.parent.mkdir(parents=True, exist_ok=True)

with open(report_path, 'w', encoding='utf-8') as f:
    json.dump({
        'timestamp': datetime.now().isoformat(),
        'total_experiments': len(results),
        'results': results
    }, f, indent=2, ensure_ascii=False)

print(f"   ✅ Отчет сохранен: {report_path}")

# Создаем CSV таблицу результатов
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
    for r in results
])

csv_path = project_root / "experiments" / "reports" / "training_results.csv"
results_df.to_csv(csv_path, index=False)
print(f"   ✅ CSV таблица сохранена: {csv_path}")

# Топ-3 модели
print("\n4. Топ-3 лучшие модели:")
top3 = results_df.nlargest(3, 'test_accuracy')
for idx, row in top3.iterrows():
    print(f"   {idx+1}. {row['model']} + {row['embedding']}: Accuracy={row['test_accuracy']:.4f}, F1={row['test_f1_macro']:.4f}")

print("\n" + "=" * 70)
print("✅ ОБУЧЕНИЕ ЗАВЕРШЕНО!")
print("=" * 70)
print(f"\nВсего экспериментов: {len(results)}")
print(f"Результаты в MLflow: {mlflow.get_tracking_uri()}")
print(f"Модели сохранены в: {models_dir}")

