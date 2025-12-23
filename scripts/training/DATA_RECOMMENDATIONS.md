# 📊 Рекомендации по выбору данных для Fine-tuning E5

## 🎯 Для Fine-tuning E5 используйте:

### ✅ **Рекомендуется: Сырые данные**
```
data/raw/ag_news/train.csv
data/raw/ag_news/test.csv
```

**Почему:**
- E5 сам делает токенизацию и понимает контекст
- Fine-tuning должен быть на оригинальном тексте
- Модель учится на реальных данных без предобработки
- Лучшая производительность

**Формат:** `Class Index,Title,Description`
- Скрипт автоматически объединяет: `Title + '. ' + Description`

---

### ⚠️ Альтернатива: Обработанные данные (если нужно)

Если хотите использовать обработанные файлы, используйте:

```
data/processed/cleaned/train_cleaned_transformer.csv
data/processed/cleaned/test_cleaned_transformer.csv
```

**Важно:** Используйте колонку `combined_text` (сырой текст), НЕ `combined_text_cleaned`!

**Настройка в скрипте:**
```python
# В Config раскомментируйте:
TRAIN_PATH = "../data/processed/cleaned/train_cleaned_transformer.csv"
TEST_PATH = "../data/processed/cleaned/test_cleaned_transformer.csv"
USE_PROCESSED_DATA = True  # Добавьте эту строку
```

---

## ❌ НЕ используйте для E5:

- ❌ `train_cleaned_classical.csv` - слишком агрессивная обработка
- ❌ Колонку `combined_text_cleaned` - потеря информации
- ❌ Лемматизированные/стеммированные тексты - E5 работает лучше с оригиналом

---

## 📝 Сравнение файлов:

| Файл | Обработка | Для E5? | Примечание |
|------|-----------|---------|------------|
| `train.csv` (raw) | Нет | ✅ **ДА** | **Лучший вариант** |
| `train_cleaned_transformer.csv` | Минимальная | ✅ Да (используйте `combined_text`) | Альтернатива |
| `train_cleaned_minimal.csv` | Минимальная | ✅ Да (используйте `combined_text`) | Альтернатива |
| `train_cleaned_classical.csv` | Полная | ❌ Нет | Для TF-IDF/Word2Vec |

---

## 🔧 Быстрая настройка:

### Вариант 1: Сырые данные (рекомендуется)
```python
TRAIN_PATH = "../data/raw/ag_news/train.csv"
TEST_PATH = "../data/raw/ag_news/test.csv"
# USE_PROCESSED_DATA не нужен
```

### Вариант 2: Обработанные данные
```python
TRAIN_PATH = "../data/processed/cleaned/train_cleaned_transformer.csv"
TEST_PATH = "../data/processed/cleaned/test_cleaned_transformer.csv"
USE_PROCESSED_DATA = True  # Добавьте в Config
```

---

## 💡 Вывод:

**Для Kaggle:** Используйте сырые данные (`train.csv`, `test.csv`) - это стандартный формат AG News.

**Для локального запуска:** Также используйте сырые данные из `data/raw/ag_news/`.

Обработанные файлы нужны только для классических моделей (TF-IDF, Word2Vec, FastText).

