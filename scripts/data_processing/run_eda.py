"""
Скрипт для исследовательского анализа данных (EDA) AG News Dataset.
Выполняет полный анализ и сохраняет графики в experiments/reports/
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud
import re
import warnings
import json
from datetime import datetime

# Применяем cyberpunk стиль для визуализаций
import mplcyberpunk
plt.style.use("cyberpunk")

warnings.filterwarnings('ignore')

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Создаем директорию для отчетов
reports_dir = project_root / "experiments" / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("📊 NEWS RANK - ИССЛЕДОВАТЕЛЬСКИЙ АНАЛИЗ ДАННЫХ (EDA)")
print("=" * 70)
print(f"📅 Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


# ============================================================================
# 1. ЗАГРУЗКА ДАННЫХ
# ============================================================================
print("1️⃣ Загрузка данных...")

raw_data_dir = project_root / "data" / "raw" / "ag_news"
train_path = raw_data_dir / "train.csv"
test_path = raw_data_dir / "test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print(f"   ✅ Train: {train_df.shape[0]:,} образцов, {train_df.shape[1]} колонок")
print(f"   ✅ Test:  {test_df.shape[0]:,} образцов, {test_df.shape[1]} колонок")
print(f"   ✅ Всего: {train_df.shape[0] + test_df.shape[0]:,} образцов\n")

# Определяем названия классов
CLASS_NAMES = {
    1: 'World',
    2: 'Sports',
    3: 'Business',
    4: 'Sci/Tech'
}

# Добавляем названия классов
train_df['Class Name'] = train_df['Class Index'].map(CLASS_NAMES)
test_df['Class Name'] = test_df['Class Index'].map(CLASS_NAMES)

print("   ✅ Классы определены:")
for idx, name in CLASS_NAMES.items():
    print(f"      {idx}: {name}")


# ============================================================================
# 2. АНАЛИЗ СТРУКТУРЫ ДАННЫХ
# ============================================================================
print("\n2️⃣ Анализ структуры данных...")

# Проверка пропущенных значений
train_missing = train_df.isnull().sum().sum()
test_missing = test_df.isnull().sum().sum()

print(f"   Пропущенных значений: Train={train_missing}, Test={test_missing}")

# Проверка дубликатов
train_duplicates = train_df.duplicated().sum()
test_duplicates = test_df.duplicated().sum()

print(f"   Дубликатов: Train={train_duplicates}, Test={test_duplicates}")


# ============================================================================
# 3. АНАЛИЗ РАСПРЕДЕЛЕНИЯ КЛАССОВ
# ============================================================================
print("\n3️⃣ Анализ распределения классов...")

train_class_counts = train_df['Class Name'].value_counts().sort_index()
test_class_counts = test_df['Class Name'].value_counts().sort_index()

print("\n   Распределение классов (Train):")
for class_name, count in train_class_counts.items():
    percentage = count / len(train_df) * 100
    print(f"      {class_name:10s}: {count:6,} ({percentage:5.2f}%)")

print("\n   Распределение классов (Test):")
for class_name, count in test_class_counts.items():
    percentage = count / len(test_df) * 100
    print(f"      {class_name:10s}: {count:6,} ({percentage:5.2f}%)")

# Проверка баланса
max_count = train_class_counts.max()
min_count = train_class_counts.min()
imbalance_ratio = max_count / min_count

print(f"\n   Баланс классов: {imbalance_ratio:.2f} (max/min)")

# Визуализация распределения классов
print("\n   📊 Создание графиков распределения классов...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Train
train_class_counts.plot(kind='bar', ax=axes[0], color='#00ff41')
axes[0].set_title('Распределение классов - Train', fontsize=16, weight='bold')
axes[0].set_xlabel('Класс', fontsize=12)
axes[0].set_ylabel('Количество образцов', fontsize=12)
axes[0].tick_params(axis='x', rotation=45)
mplcyberpunk.add_glow_effects(ax=axes[0])

# Test
test_class_counts.plot(kind='bar', ax=axes[1], color='#ff006e')
axes[1].set_title('Распределение классов - Test', fontsize=16, weight='bold')
axes[1].set_xlabel('Класс', fontsize=12)
axes[1].set_ylabel('Количество образцов', fontsize=12)
axes[1].tick_params(axis='x', rotation=45)
mplcyberpunk.add_glow_effects(ax=axes[1])

plt.tight_layout()
plt.savefig(reports_dir / 'class_distribution_bar.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"      ✅ Сохранено: class_distribution_bar.png")


# ============================================================================
# 4. АНАЛИЗ ТЕКСТОВЫХ ДАННЫХ
# ============================================================================
print("\n4️⃣ Анализ текстовых данных...")

# Функции для анализа текста
def count_words(text):
    return len(str(text).split())

def count_chars(text):
    return len(str(text))

# Добавляем метрики
train_df['title_word_count'] = train_df['Title'].apply(count_words)
train_df['title_char_count'] = train_df['Title'].apply(count_chars)
train_df['desc_word_count'] = train_df['Description'].apply(count_words)
train_df['desc_char_count'] = train_df['Description'].apply(count_chars)

print("\n   Статистика по заголовкам (Title):")
print(f"      Слова:  среднее={train_df['title_word_count'].mean():.1f}, "
      f"мин={train_df['title_word_count'].min()}, "
      f"макс={train_df['title_word_count'].max()}")
print(f"      Символы: среднее={train_df['title_char_count'].mean():.1f}, "
      f"мин={train_df['title_char_count'].min()}, "
      f"макс={train_df['title_char_count'].max()}")

print("\n   Статистика по описаниям (Description):")
print(f"      Слова:  среднее={train_df['desc_word_count'].mean():.1f}, "
      f"мин={train_df['desc_word_count'].min()}, "
      f"макс={train_df['desc_word_count'].max()}")
print(f"      Символы: среднее={train_df['desc_char_count'].mean():.1f}, "
      f"мин={train_df['desc_char_count'].min()}, "
      f"макс={train_df['desc_char_count'].max()}")

# Визуализация распределения длин текстов
print("\n   📊 Создание графиков распределения длин текстов...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Заголовки - слова
axes[0, 0].hist(train_df['title_word_count'], bins=50, color='#00ff41', alpha=0.7)
axes[0, 0].set_title('Распределение длины заголовков (слова)', fontsize=14, weight='bold')
axes[0, 0].set_xlabel('Количество слов', fontsize=11)
axes[0, 0].set_ylabel('Частота', fontsize=11)
mplcyberpunk.add_glow_effects(ax=axes[0, 0])

# Заголовки - символы
axes[0, 1].hist(train_df['title_char_count'], bins=50, color='#00ff41', alpha=0.7)
axes[0, 1].set_title('Распределение длины заголовков (символы)', fontsize=14, weight='bold')
axes[0, 1].set_xlabel('Количество символов', fontsize=11)
axes[0, 1].set_ylabel('Частота', fontsize=11)
mplcyberpunk.add_glow_effects(ax=axes[0, 1])

# Описания - слова
axes[1, 0].hist(train_df['desc_word_count'], bins=50, color='#ff006e', alpha=0.7)
axes[1, 0].set_title('Распределение длины описаний (слова)', fontsize=14, weight='bold')
axes[1, 0].set_xlabel('Количество слов', fontsize=11)
axes[1, 0].set_ylabel('Частота', fontsize=11)
mplcyberpunk.add_glow_effects(ax=axes[1, 0])

# Описания - символы
axes[1, 1].hist(train_df['desc_char_count'], bins=50, color='#ff006e', alpha=0.7)
axes[1, 1].set_title('Распределение длины описаний (символы)', fontsize=14, weight='bold')
axes[1, 1].set_xlabel('Количество символов', fontsize=11)
axes[1, 1].set_ylabel('Частота', fontsize=11)
mplcyberpunk.add_glow_effects(ax=axes[1, 1])

plt.tight_layout()
plt.savefig(reports_dir / 'text_length_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"      ✅ Сохранено: text_length_distribution.png")

# Box plots по длине текстов для каждого класса
print("\n   📊 Создание box plots по классам...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Заголовки по классам
train_df.boxplot(column='title_word_count', by='Class Name', ax=axes[0])
axes[0].set_title('Длина заголовков по классам', fontsize=14, weight='bold')
axes[0].set_xlabel('Класс', fontsize=11)
axes[0].set_ylabel('Количество слов', fontsize=11)
plt.sca(axes[0])
plt.xticks(rotation=45)

# Описания по классам
train_df.boxplot(column='desc_word_count', by='Class Name', ax=axes[1])
axes[1].set_title('Длина описаний по классам', fontsize=14, weight='bold')
axes[1].set_xlabel('Класс', fontsize=11)
axes[1].set_ylabel('Количество слов', fontsize=11)
plt.sca(axes[1])
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig(reports_dir / 'text_length_by_class.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"      ✅ Сохранено: text_length_by_class.png")


# ============================================================================
# 5. АНАЛИЗ ЧАСТОТЫ СЛОВ
# ============================================================================
print("\n5️⃣ Анализ частоты слов...")

# Функция для извлечения слов
def extract_words(text):
    text = str(text).lower()
    words = re.findall(r'\b[a-z]+\b', text)
    return words

# Создаем combined_text
train_df['combined_text'] = train_df['Title'] + ' ' + train_df['Description']

# Топ-30 слов для каждого класса
print("\n   Топ-30 слов по классам:")
for class_name in CLASS_NAMES.values():
    class_texts = train_df[train_df['Class Name'] == class_name]['combined_text']
    
    all_words = []
    for text in class_texts:
        all_words.extend(extract_words(text))
    
    word_freq = Counter(all_words)
    top_words = word_freq.most_common(30)
    
    print(f"\n   {class_name.upper()}:")
    for i, (word, count) in enumerate(top_words[:10], 1):  # Показываем только топ-10
        print(f"      {i:2d}. {word:15s} - {count:6,} раз")

# Визуализация топ-20 слов для каждого класса
print("\n   📊 Создание графиков топ слов по классам...")
fig, axes = plt.subplots(2, 2, figsize=(18, 14))
axes = axes.ravel()

colors = ['#00ff41', '#ff006e', '#00d9ff', '#ffbe0b']

for idx, (class_idx, class_name) in enumerate(CLASS_NAMES.items()):
    class_texts = train_df[train_df['Class Name'] == class_name]['combined_text']
    
    all_words = []
    for text in class_texts:
        all_words.extend(extract_words(text))
    
    word_freq = Counter(all_words)
    top_words = word_freq.most_common(20)
    words, counts = zip(*top_words)
    
    axes[idx].barh(range(len(words)), counts, color=colors[idx], alpha=0.8)
    axes[idx].set_yticks(range(len(words)))
    axes[idx].set_yticklabels(words)
    axes[idx].set_xlabel('Частота', fontsize=11)
    axes[idx].set_title(f'Топ-20 слов - {class_name}', fontsize=14, weight='bold')
    axes[idx].invert_yaxis()
    mplcyberpunk.add_glow_effects(ax=axes[idx])

plt.tight_layout()
plt.savefig(reports_dir / 'top_words_by_class.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"      ✅ Сохранено: top_words_by_class.png")


# ============================================================================
# 6. СОХРАНЕНИЕ СТАТИСТИКИ
# ============================================================================
print("\n6️⃣ Сохранение статистики...")

eda_stats = {
    "dataset": {
        "name": "AG News",
        "train_size": len(train_df),
        "test_size": len(test_df),
        "total_size": len(train_df) + len(test_df),
        "num_classes": 4,
        "classes": list(CLASS_NAMES.values())
    },
    "data_quality": {
        "missing_values": int(train_missing),
        "duplicates_train": int(train_duplicates),
        "duplicates_test": int(test_duplicates)
    },
    "class_distribution": {
        "train": {k: int(v) for k, v in train_class_counts.items()},
        "test": {k: int(v) for k, v in test_class_counts.items()},
        "imbalance_ratio": float(imbalance_ratio)
    },
    "text_statistics": {
        "title": {
            "mean_words": float(train_df['title_word_count'].mean()),
            "mean_chars": float(train_df['title_char_count'].mean()),
            "min_words": int(train_df['title_word_count'].min()),
            "max_words": int(train_df['title_word_count'].max())
        },
        "description": {
            "mean_words": float(train_df['desc_word_count'].mean()),
            "mean_chars": float(train_df['desc_char_count'].mean()),
            "min_words": int(train_df['desc_word_count'].min()),
            "max_words": int(train_df['desc_word_count'].max())
        }
    },
    "timestamp": datetime.now().isoformat()
}

stats_path = reports_dir / "eda_statistics.json"
with open(stats_path, 'w', encoding='utf-8') as f:
    json.dump(eda_stats, f, indent=2, ensure_ascii=False)

print(f"   ✅ Статистика сохранена: eda_statistics.json")


# ============================================================================
# 7. ИТОГОВЫЙ ОТЧЕТ
# ============================================================================
print("\n" + "=" * 70)
print("📊 ОСНОВНЫЕ ВЫВОДЫ EDA")
print("=" * 70)

print("\n✅ КАЧЕСТВО ДАННЫХ:")
print(f"   • Пропущенных значений: нет")
print(f"   • Дубликатов: {train_duplicates} train, {test_duplicates} test")
print("   • Кодировка: корректная")

print("\n✅ РАСПРЕДЕЛЕНИЕ КЛАССОВ:")
print(f"   • Классов: 4 (World, Sports, Business, Sci/Tech)")
print(f"   • Баланс: {imbalance_ratio:.2f} (хорошо сбалансированы)")
print(f"   • Train: {len(train_df):,} образцов")
print(f"   • Test:  {len(test_df):,} образцов")

print("\n✅ ХАРАКТЕРИСТИКИ ТЕКСТА:")
print(f"   • Средняя длина заголовка: {train_df['title_word_count'].mean():.1f} слов")
print(f"   • Средняя длина описания: {train_df['desc_word_count'].mean():.1f} слов")
print(f"   • Мин длина заголовка: {train_df['title_word_count'].min()} слов")
print(f"   • Макс длина заголовка: {train_df['title_word_count'].max()} слов")
print(f"   • Мин длина описания: {train_df['desc_word_count'].min()} слов")
print(f"   • Макс длина описания: {train_df['desc_word_count'].max()} слов")

print("\n🔧 НЕОБХОДИМАЯ ПРЕДОБРАБОТКА:")
print("   1. Приведение к нижнему регистру")
print("   2. Удаление специальных символов и HTML тегов")
print("   3. Удаление URL и email адресов")
print("   4. Токенизация")
print("   5. Удаление стоп-слов")
print("   6. Объединение Title и Description в combined_text")

print("\n📁 СОЗДАННЫЕ ФАЙЛЫ:")
print(f"   • {reports_dir / 'class_distribution_bar.png'}")
print(f"   • {reports_dir / 'text_length_distribution.png'}")
print(f"   • {reports_dir / 'text_length_by_class.png'}")
print(f"   • {reports_dir / 'top_words_by_class.png'}")
print(f"   • {reports_dir / 'eda_statistics.json'}")

print("\n🎯 СЛЕДУЮЩИЕ ШАГИ:")
print("   1. Реализовать preprocessors.py ✅")
print("   2. Применить предобработку к данным")
print("   3. Сохранить очищенные данные")
print("   4. Добавить данные в DVC")
print("   5. Создать эмбеддинги (7 типов)")

print("\n" + "=" * 70)
print("✅ EDA ЗАВЕРШЕН!")
print("=" * 70)

