# 🚀 Настройка Kaggle Notebook для Fine-tuning E5

## Шаг 1: Создание Kaggle Dataset

1. Загрузите AG News датасет на Kaggle:
   - Создайте новый Dataset
   - Загрузите файлы `train.csv` и `test.csv`
   - Назовите dataset: `ag-news`

## Шаг 2: Создание Notebook

1. Создайте новый Notebook на Kaggle
2. Включите GPU (T4 или P100)
3. Добавьте dataset `ag-news` в Input

## Шаг 3: Установка зависимостей

В первой ячейке:

```python
!pip install transformers accelerate torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
!pip install sentencepiece
```

## Шаг 4: Загрузка скрипта

Скопируйте содержимое `finetune_e5_kaggle.py` в ячейку notebook или загрузите файл.

## Шаг 5: Настройка путей

Убедитесь, что пути в Config правильные:
- `TRAIN_PATH = "/kaggle/input/ag-news/train.csv"`
- `TEST_PATH = "/kaggle/input/ag-news/test.csv"`
- `OUTPUT_DIR = "/kaggle/working/models"`

## Шаг 6: Запуск

Запустите скрипт. Обучение займет:
- **E5-base**: ~3-6 часов на T4
- **E5-large**: ~6-12 часов на T4/P100

## Шаг 7: Сохранение модели

После обучения модель будет сохранена в `/kaggle/working/models/`:
- `best_e5_classifier.pt` - PyTorch checkpoint
- `e5_classifier_hf/` - HuggingFace формат

## Оптимизация для разных GPU

### Для T4 (16GB):
```python
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 4
MODEL_NAME = "intfloat/multilingual-e5-base"  # Для экономии памяти
```

### Для P100 (16GB):
```python
BATCH_SIZE = 12
GRADIENT_ACCUMULATION_STEPS = 3
MODEL_NAME = "intfloat/multilingual-e5-large"
```

### Для A100 (40GB):
```python
BATCH_SIZE = 32
GRADIENT_ACCUMULATION_STEPS = 1
MODEL_NAME = "intfloat/multilingual-e5-large"
```

## Мониторинг

Следите за:
- GPU utilization (должно быть >80%)
- Memory usage (не должно превышать 15GB на T4)
- Loss и метрики

## Советы

1. **Если не хватает памяти:**
   - Уменьшите `BATCH_SIZE` до 4
   - Используйте `e5-base` вместо `e5-large`
   - Увеличьте `GRADIENT_ACCUMULATION_STEPS`

2. **Для ускорения:**
   - Используйте `FP16 = True` (включено по умолчанию)
   - Увеличьте `BATCH_SIZE` если память позволяет
   - Используйте `num_workers=4` для DataLoader

3. **Для лучшего качества:**
   - Увеличьте `NUM_EPOCHS` до 7-10
   - Используйте `e5-large`
   - Добавьте learning rate scheduling

