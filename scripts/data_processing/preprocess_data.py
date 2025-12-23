"""
Скрипт для предобработки данных AG News Dataset.
Применяет очистку, токенизацию и нормализацию текста.
"""

import os
import sys
from pathlib import Path
import pandas as pd
import json
from datetime import datetime

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessors import AGNewsPreprocessor, create_default_preprocessor


def preprocess_ag_news_data():
    """
    Основная функция предобработки данных AG News.
    """
    print("=" * 70)
    print("🚀 ПРЕДОБРАБОТКА ДАННЫХ AG NEWS")
    print("=" * 70)
    
    # Пути
    raw_data_dir = project_root / "data" / "raw" / "ag_news"
    processed_dir = project_root / "data" / "processed" / "cleaned"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    train_path = raw_data_dir / "train.csv"
    test_path = raw_data_dir / "test.csv"
    
    # Проверка наличия файлов
    if not train_path.exists() or not test_path.exists():
        print("❌ Ошибка: Файлы train.csv или test.csv не найдены!")
        return False
    
    print(f"\n📂 Исходные данные:")
    print(f"   Train: {train_path}")
    print(f"   Test:  {test_path}")
    
    # Загрузка данных
    print("\n1️⃣ Загрузка данных...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    print(f"   ✅ Train: {len(train_df):,} образцов")
    print(f"   ✅ Test:  {len(test_df):,} образцов")
    
    # Создаем разные препроцессоры для разных типов эмбеддингов
    preprocessors = {
        'classical': create_default_preprocessor('tfidf'),  # Для TF-IDF, Word2Vec, FastText
        'transformer': create_default_preprocessor('bert')  # Для BERT, Jina, E5, BGE (минимальная обработка)
    }
    
    results = {}
    
    for name, preprocessor in preprocessors.items():
        if name == 'classical':
            print(f"\n2️⃣ Предобработка для классических эмбеддингов (TF-IDF, Word2Vec, FastText)...")
        else:
            print(f"\n2️⃣ Минимальная предобработка для трансформеров (BERT, Jina, E5, BGE)...")
        print(f"   Тип: {name}")
        print(f"   Настройки:")
        print(f"   • Remove stopwords: {preprocessor.remove_stopwords}")
        print(f"   • Lemmatize: {preprocessor.lemmatize}")
        print(f"   • Stem: {preprocessor.stem}")
        print(f"   • Lowercase: {preprocessor.lowercase}")
        
        # Создаем AG News препроцессор с этими настройками
        ag_preprocessor = AGNewsPreprocessor(
            remove_stopwords=preprocessor.remove_stopwords,
            lemmatize=preprocessor.lemmatize,
            stem=preprocessor.stem,
            lowercase=preprocessor.lowercase,
            remove_punctuation=preprocessor.remove_punctuation,
            remove_numbers=preprocessor.remove_numbers
        )
        
        # Обрабатываем train
        print(f"\n   📝 Обработка train...")
        train_processed = ag_preprocessor.preprocess_ag_news(train_df)
        
        # Обрабатываем test
        print(f"\n   📝 Обработка test...")
        test_processed = ag_preprocessor.preprocess_ag_news(test_df)
        
        # Сохраняем
        train_output = processed_dir / f"train_cleaned_{name}.csv"
        test_output = processed_dir / f"test_cleaned_{name}.csv"
        
        print(f"\n   💾 Сохранение...")
        train_processed.to_csv(train_output, index=False)
        test_processed.to_csv(test_output, index=False)
        
        print(f"   ✅ Сохранено:")
        print(f"      • {train_output}")
        print(f"      • {test_output}")
        
        # Собираем статистику
        results[name] = {
            'train': {
                'total_samples': len(train_processed),
                'avg_word_count': float(train_processed['cleaned_word_count'].mean()),
                'avg_char_count': float(train_processed['cleaned_char_count'].mean()),
                'min_word_count': int(train_processed['cleaned_word_count'].min()),
                'max_word_count': int(train_processed['cleaned_word_count'].max())
            },
            'test': {
                'total_samples': len(test_processed),
                'avg_word_count': float(test_processed['cleaned_word_count'].mean()),
                'avg_char_count': float(test_processed['cleaned_char_count'].mean()),
                'min_word_count': int(test_processed['cleaned_word_count'].min()),
                'max_word_count': int(test_processed['cleaned_word_count'].max())
            }
        }
    
    # Создаем combined datasets для обоих типов
    print(f"\n3️⃣ Создание combined datasets...")
    
    # Classical (для TF-IDF, Word2Vec, FastText)
    train_classical = pd.read_csv(processed_dir / "train_cleaned_classical.csv")
    test_classical = pd.read_csv(processed_dir / "test_cleaned_classical.csv")
    combined_classical = pd.concat([train_classical, test_classical], ignore_index=True)
    combined_classical.to_csv(processed_dir / "combined_cleaned_classical.csv", index=False)
    print(f"   ✅ Combined (classical): {len(combined_classical):,} образцов")
    
    # Transformer (для BERT, Jina, E5, BGE)
    train_transformer = pd.read_csv(processed_dir / "train_cleaned_transformer.csv")
    test_transformer = pd.read_csv(processed_dir / "test_cleaned_transformer.csv")
    combined_transformer = pd.concat([train_transformer, test_transformer], ignore_index=True)
    combined_transformer.to_csv(processed_dir / "combined_cleaned_transformer.csv", index=False)
    print(f"   ✅ Combined (transformer): {len(combined_transformer):,} образцов")
    
    # Сохраняем статистику предобработки
    print(f"\n4️⃣ Сохранение статистики...")
    stats = {
        'timestamp': datetime.now().isoformat(),
        'preprocessing_results': results,
        'combined_datasets': {
            'classical': {
                'total_samples': len(combined_classical),
                'train_samples': len(train_classical),
                'test_samples': len(test_classical)
            },
            'transformer': {
                'total_samples': len(combined_transformer),
                'train_samples': len(train_transformer),
                'test_samples': len(test_transformer)
            }
        }
    }
    
    stats_path = processed_dir / "preprocessing_stats.json"
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    print(f"   ✅ Статистика сохранена: {stats_path}")
    
    # Выводим итоговую статистику
    print("\n" + "=" * 70)
    print("📊 СТАТИСТИКА ПРЕДОБРАБОТКИ")
    print("=" * 70)
    
    for name, data in results.items():
        print(f"\n{name.upper()}:")
        print(f"  Train:")
        print(f"    • Образцов: {data['train']['total_samples']:,}")
        print(f"    • Средняя длина: {data['train']['avg_word_count']:.1f} слов")
        print(f"    • Min/Max слов: {data['train']['min_word_count']}/{data['train']['max_word_count']}")
        print(f"  Test:")
        print(f"    • Образцов: {data['test']['total_samples']:,}")
        print(f"    • Средняя длина: {data['test']['avg_word_count']:.1f} слов")
        print(f"    • Min/Max слов: {data['test']['min_word_count']}/{data['test']['max_word_count']}")
    
    print("\n" + "=" * 70)
    print("✅ ПРЕДОБРАБОТКА ЗАВЕРШЕНА!")
    print("=" * 70)
    
    print("\n📝 СЛЕДУЮЩИЕ ШАГИ:")
    print("1. Добавить обработанные данные в DVC:")
    print("   dvc add data/processed/cleaned/*.csv")
    print("\n2. Запустить генерацию эмбеддингов:")
    print("   • Классические (TF-IDF, Word2Vec, FastText):")
    print("     python scripts/embeddings/generate_tfidf.py")
    print("     python scripts/embeddings/generate_word2vec.py")
    print("     python scripts/embeddings/generate_fasttext.py")
    print("\n   • Трансформеры (BERT, Jina, E5, BGE):")
    print("     python scripts/embeddings/generate_bert.py")
    print("     python scripts/embeddings/generate_jina.py")
    print("     python scripts/embeddings/generate_e5.py")
    print("     python scripts/embeddings/generate_bge.py")
    
    return True


if __name__ == "__main__":
    try:
        success = preprocess_ag_news_data()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

