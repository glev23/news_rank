# 🚀 Fine-tuning E5 для классификации новостей

## 📋 Описание

Скрипт для fine-tuning модели `intfloat/multilingual-e5-large` (или `e5-base`) на датасете AG News для задачи классификации новостей.

## 📁 Файлы

- `finetune_e5_kaggle.py` - Основной скрипт для обучения на Kaggle
- `load_finetuned_e5.py` - Скрипт для загрузки обученной модели
- `kaggle_notebook_setup.md` - Инструкции по настройке Kaggle

## 🎯 Быстрый старт на Kaggle

### 1. Подготовка данных

1. Создайте Dataset на Kaggle с названием `ag-news`
2. Загрузите файлы:
   - `train.csv` (120,000 строк)
   - `test.csv` (7,600 строк)

### 2. Создание Notebook

1. Создайте новый Notebook
2. Включите GPU (T4 или P100)
3. Добавьте dataset `ag-news` в Input

### 3. Установка зависимостей

```python
!pip install transformers accelerate torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
!pip install sentencepiece scikit-learn tqdm pandas numpy
```

### 4. Запуск обучения

Скопируйте содержимое `finetune_e5_kaggle.py` в ячейку и запустите.

## ⚙️ Настройки для разных GPU

### T4 (16GB) - Рекомендуется
```python
MODEL_NAME = "intfloat/multilingual-e5-base"  # Экономия памяти
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 4
NUM_EPOCHS = 5
```
**Время:** ~3-6 часов

### P100 (16GB)
```python
MODEL_NAME = "intfloat/multilingual-e5-large"
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 4
NUM_EPOCHS = 5
```
**Время:** ~6-12 часов

### A100 (40GB) - Если доступно
```python
MODEL_NAME = "intfloat/multilingual-e5-large"
BATCH_SIZE = 32
GRADIENT_ACCUMULATION_STEPS = 1
NUM_EPOCHS = 7
```
**Время:** ~2-4 часа

## 📊 Ожидаемые результаты

- **E5-base**: Accuracy ~92-93%, F1 ~92-93%
- **E5-large**: Accuracy ~93-94%, F1 ~93-94%

## 💾 Сохранение модели

После обучения модель сохраняется в:
- `/kaggle/working/models/best_e5_classifier.pt` - PyTorch checkpoint
- `/kaggle/working/models/e5_classifier_hf/` - HuggingFace формат

## 📥 Загрузка модели на локальную машину

1. Скачайте папку `models` с Kaggle
2. Используйте `load_finetuned_e5.py` для загрузки:

```python
from scripts.training.load_finetuned_e5 import load_finetuned_model, classify_text

model, tokenizer, config = load_finetuned_model("./models/finetuned_e5", device='cuda')
pred_class, pred_label, conf, probs = classify_text(model, tokenizer, "Your text here")
```

## 🔧 Интеграция в web_interface

После загрузки модели, обновите `app/services/ml_service.py`:

```python
# Вместо SentenceTransformer используйте fine-tuned модель
from scripts.training.load_finetuned_e5 import load_finetuned_model

class MLService:
    def __init__(self):
        self.model, self.tokenizer, self.config = load_finetuned_model(
            'models/finetuned_e5',
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
    
    def classify(self, text):
        # Используйте fine-tuned модель
        ...
```

## ⚠️ Важные замечания

1. **Память**: Следите за использованием GPU памяти. Если OOM:
   - Уменьшите `BATCH_SIZE` до 4
   - Используйте `e5-base` вместо `e5-large`
   - Увеличьте `GRADIENT_ACCUMULATION_STEPS`

2. **Время**: Kaggle дает 30 часов GPU в неделю. Планируйте обучение заранее.

3. **Сохранение**: Не забудьте скачать модель с Kaggle до истечения сессии!

## 📈 Мониторинг

Следите за:
- GPU utilization (должно быть >80%)
- Memory usage (не должно превышать 15GB на T4)
- Loss и метрики (должны улучшаться)

## 🎓 Советы

1. Начните с `e5-base` для быстрого тестирования
2. Используйте `FP16=True` для экономии памяти
3. Сохраняйте checkpoint каждую эпоху (можно добавить в код)
4. Используйте early stopping если метрики не улучшаются

