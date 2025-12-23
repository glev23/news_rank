"""
Fine-tuning Multilingual-E5 для классификации новостей AG News
Оптимизировано для Kaggle GPU (T4/P100) с поддержкой Multi-GPU

ВАЖНО: Если получаете OutOfMemoryError:
1. Перезапустите ядро (Kernel -> Restart)
2. Запустите ячейку заново
3. Скрипт автоматически очистит память перед загрузкой модели

Оптимизации памяти:
- Batch size: 2 на GPU
- Max length: 128 токенов
- Gradient checkpointing: включен
- Mixed precision (FP16): включен
- Gradient accumulation: 8 шагов
"""

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModel,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm
import warnings
import gc
warnings.filterwarnings('ignore')

# ============================================
# ОЧИСТКА ПАМЯТИ
# ============================================
def clear_memory():
    """Агрессивная очистка памяти CUDA."""
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        # Синхронизация для полной очистки
        torch.cuda.synchronize()
        print("✅ Память CUDA очищена")

# ============================================
# КОНФИГУРАЦИЯ
# ============================================
class Config:
    # Модель
    MODEL_NAME = "intfloat/multilingual-e5-large"  # или "intfloat/multilingual-e5-base" для экономии памяти
    NUM_CLASSES = 4
    
    # Training
    BATCH_SIZE = 2  # Еще больше уменьшено для экономии памяти (на каждый GPU)
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 5
    WARMUP_STEPS = 500
    WEIGHT_DECAY = 0.01
    
    # Оптимизация
    GRADIENT_ACCUMULATION_STEPS = 8  # Увеличено для компенсации меньшего batch size
    # Эффективный batch size = 2 * 2 GPU * 8 = 32
    FP16 = True  # Mixed precision для экономии памяти
    MAX_GRAD_NORM = 1.0
    
    # Multi-GPU
    USE_MULTI_GPU = True  # Использовать все доступные GPU
    MAX_LENGTH = 128  # Еще больше уменьшено для экономии памяти (было 256)
    
    # Пути (для Kaggle - раскомментировать)
    # TRAIN_PATH = "/kaggle/input/ag-news/train.csv"
    # TEST_PATH = "/kaggle/input/ag-news/test.csv"
    # OUTPUT_DIR = "/kaggle/working/models"
    # USE_PROCESSED_DATA = False
    
    # Для локального запуска с обработанными данными
    TRAIN_PATH = "/kaggle/input/train-cleaned-transformer/train_cleaned_transformer.csv"
    TEST_PATH = "/kaggle/input/testdd/test_cleaned_transformer.csv"
    USE_PROCESSED_DATA = True  # Использовать колонку combined_text (сырой текст)
    OUTPUT_DIR = "./models/finetuned_e5"


# ============================================
# ДАТАСЕТ
# ============================================
class AGNewsDataset(Dataset):
    """Dataset для AG News с E5 форматированием."""
    
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx]).strip()
        if not text or text == 'nan' or text == 'nan. nan':
            text = "Empty text"  # Fallback для пустых значений
        
        # Безопасное преобразование label
        try:
            label_val = self.labels[idx]
            if isinstance(label_val, str):
                # Если это строка, пытаемся извлечь число
                label_val = int(float(label_val))
            else:
                label_val = int(label_val)
            label = label_val - 1  # AG News: 1-4 -> 0-3
        except (ValueError, TypeError):
            # Fallback: используем 0 (World)
            label = 0
        
        # E5 требует префикс "query: " для текстов
        text_with_prefix = f"query: {text}"
        
        # Токенизация
        encoding = self.tokenizer(
            text_with_prefix,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


# ============================================
# МОДЕЛЬ
# ============================================
class E5Classifier(nn.Module):
    """E5 модель с классификационной головой."""
    
    def __init__(self, model_name, num_classes=4, low_cpu_mem_usage=True):
        super(E5Classifier, self).__init__()
        
        # Backbone: E5 (загружаем с низким использованием памяти)
        self.backbone = AutoModel.from_pretrained(
            model_name,
            low_cpu_mem_usage=low_cpu_mem_usage,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        hidden_size = self.backbone.config.hidden_size
        
        # Classification head
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, num_classes)
        
    def forward(self, input_ids, attention_mask):
        # Получаем эмбеддинги от E5
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Mean pooling (как в E5)
        embeddings = outputs.last_hidden_state
        attention_mask_expanded = attention_mask.unsqueeze(-1).expand(embeddings.size()).float()
        sum_embeddings = torch.sum(embeddings * attention_mask_expanded, 1)
        sum_mask = torch.clamp(attention_mask_expanded.sum(1), min=1e-9)
        pooled = sum_embeddings / sum_mask
        
        # Классификация
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        
        return logits


# ============================================
# ЗАГРУЗКА ДАННЫХ
# ============================================
def load_ag_news(train_path, test_path, use_processed=False):
    """
    Загрузка AG News датасета.
    
    Args:
        train_path: Путь к train файлу
        test_path: Путь к test файлу
        use_processed: Если True, использует обработанные данные (колонка combined_text)
    """
    print("📂 Загрузка датасета...")
    
    if use_processed:
        # Загрузка обработанных данных (используем combined_text - сырой текст)
        print("   Используются обработанные данные (колонка combined_text)")
        print(f"   Чтение файла: {train_path}")
        
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        
        print(f"   Прочитано строк: train={len(train_df)}, test={len(test_df)}")
        print(f"   Колонки: {train_df.columns.tolist()}")
        
        # Проверяем наличие колонки combined_text
        if 'combined_text' in train_df.columns:
            print("   ✅ Найдена колонка combined_text")
            train_df['text'] = train_df['combined_text'].astype(str).str.strip()
            test_df['text'] = test_df['combined_text'].astype(str).str.strip()
        elif 'Title' in train_df.columns and 'Description' in train_df.columns:
            print("   ⚠️ Используется объединение Title + Description")
            train_df['text'] = train_df['Title'].astype(str).str.strip() + '. ' + train_df['Description'].astype(str).str.strip()
            test_df['text'] = test_df['Title'].astype(str).str.strip() + '. ' + test_df['Description'].astype(str).str.strip()
        else:
            raise ValueError(f"Не найдена колонка combined_text, Title или Description. Доступные колонки: {train_df.columns.tolist()}")
        
        # Получаем label из Class Index
        if 'Class Index' in train_df.columns:
            train_df['label'] = pd.to_numeric(train_df['Class Index'], errors='coerce')
            test_df['label'] = pd.to_numeric(test_df['Class Index'], errors='coerce')
        else:
            raise ValueError(f"Не найдена колонка Class Index. Доступные колонки: {train_df.columns.tolist()}")
        
        # Валидация
        train_df = train_df.dropna(subset=['label', 'text'])
        test_df = test_df.dropna(subset=['label', 'text'])
        train_df['label'] = train_df['label'].astype(int)
        test_df['label'] = test_df['label'].astype(int)
        train_df = train_df[train_df['label'].between(1, 4)]
        test_df = test_df[test_df['label'].between(1, 4)]
        train_df = train_df[train_df['text'].str.len() > 10]
        test_df = test_df[test_df['text'].str.len() > 10]
        train_df = train_df[train_df['text'] != 'nan']
        test_df = test_df[test_df['text'] != 'nan']
        
        print(f"   После валидации: train={len(train_df)}, test={len(test_df)}")
    else:
        # Загрузка сырых данных (формат: Class Index,Title,Description)
        # Важно: Description может содержать запятые и кавычки
        print("   Используются сырые данные")
        
        # Используем правильный парсинг CSV
        # AG News формат: Class Index,Title,Description (с заголовком)
        print(f"   Чтение файла: {train_path}")
        
        # Сначала пробуем стандартный парсер
        train_df = pd.read_csv(
            train_path,
            header=0,  # Первая строка - заголовок
            quotechar='"',
            escapechar='\\',
            on_bad_lines='skip'
        )
        
        print(f"   Прочитано строк: {len(train_df)}")
        print(f"   Колонки: {train_df.columns.tolist()}")
        print(f"   Первые 3 строки:")
        print(train_df.head(3))
        
        # Проверяем формат колонок
        if 'Class Index' in train_df.columns:
            train_df['label'] = train_df['Class Index']
        elif 'label' not in train_df.columns and len(train_df.columns) >= 3:
            # Если нет нужных колонок, переименовываем
            train_df.columns = ['label', 'title', 'description'] + list(train_df.columns[3:])
        
        # Очистка и валидация данных
        print(f"   До очистки: {len(train_df)} строк")
        train_df = train_df.dropna(subset=['label'])
        
        # Преобразуем label в числовой формат
        train_df['label'] = pd.to_numeric(train_df['label'], errors='coerce')
        train_df = train_df.dropna(subset=['label'])
        train_df['label'] = train_df['label'].astype(int)
        
        # Проверяем, что label в правильном диапазоне (1-4)
        train_df = train_df[train_df['label'].between(1, 4)]
        print(f"   После валидации label: {len(train_df)} строк")
        
        # Получаем title и description
        if 'Title' in train_df.columns:
            train_df['title'] = train_df['Title']
        if 'Description' in train_df.columns:
            train_df['description'] = train_df['Description']
        
        # Преобразуем в строки и объединяем
        train_df['title'] = train_df['title'].astype(str).str.strip()
        train_df['description'] = train_df['description'].astype(str).str.strip()
        train_df['text'] = train_df['title'] + '. ' + train_df['description']
        
        # Убираем пустые и некорректные тексты
        train_df = train_df[train_df['text'].str.len() > 10]  # Минимум 10 символов
        train_df = train_df[train_df['text'] != 'nan. nan']  # Убираем NaN
        print(f"   После очистки текста: {len(train_df)} строк")
        
        # Аналогично для test
        try:
            test_df = pd.read_csv(
                test_path,
                header=0,
                names=['label', 'title', 'description'],
                quotechar='"',
                escapechar='\\',
                on_bad_lines='skip',
                engine='python'
            )
        except Exception as e:
            print(f"   ⚠️ Ошибка при чтении test с Python парсером: {e}")
            test_df = pd.read_csv(
                test_path,
                header=0,
                names=['label', 'title', 'description'],
                on_bad_lines='skip'
            )
        
        test_df = test_df.dropna(subset=['label', 'title', 'description'])
        test_df['label'] = pd.to_numeric(test_df['label'], errors='coerce')
        test_df = test_df.dropna(subset=['label'])
        test_df['label'] = test_df['label'].astype(int)
        test_df = test_df[test_df['label'].between(1, 4)]
        test_df['title'] = test_df['title'].astype(str).str.strip()
        test_df['description'] = test_df['description'].astype(str).str.strip()
        test_df['text'] = test_df['title'] + '. ' + test_df['description']
        test_df = test_df[test_df['text'].str.len() > 10]
    
    print(f"✅ Train: {len(train_df)} примеров (после очистки)")
    print(f"✅ Test: {len(test_df)} примеров (после очистки)")
    print(f"   Распределение классов в train:")
    print(train_df['label'].value_counts().sort_index())
    
    # Проверка на пустые тексты
    empty_train = train_df[train_df['text'].str.len() <= 10]
    if len(empty_train) > 0:
        print(f"   ⚠️ Найдено {len(empty_train)} пустых текстов в train, они будут пропущены")
    
    return train_df, test_df


# ============================================
# TRAINING
# ============================================
def train_epoch(model, dataloader, optimizer, scheduler, device, scaler=None):
    """Одна эпоха обучения."""
    model.train()
    total_loss = 0
    predictions = []
    true_labels = []
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for step, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        # Forward pass
        if scaler:  # Mixed precision
            with torch.cuda.amp.autocast():
                logits = model(input_ids, attention_mask)
                # DataParallel возвращает тензор на всех GPU, берем первый
                if isinstance(logits, tuple):
                    logits = logits[0]
                loss = nn.CrossEntropyLoss()(logits, labels)
                loss = loss / Config.GRADIENT_ACCUMULATION_STEPS
        else:
            logits = model(input_ids, attention_mask)
            if isinstance(logits, tuple):
                logits = logits[0]
            loss = nn.CrossEntropyLoss()(logits, labels)
            loss = loss / Config.GRADIENT_ACCUMULATION_STEPS
        
        # Backward pass
        if scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Gradient accumulation
        if (step + 1) % Config.GRADIENT_ACCUMULATION_STEPS == 0:
            if scaler:
                scaler.unscale_(optimizer)
                # Для DataParallel нужно получить параметры из module
                model_params = model.module.parameters() if isinstance(model, nn.DataParallel) else model.parameters()
                torch.nn.utils.clip_grad_norm_(model_params, Config.MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                model_params = model.module.parameters() if isinstance(model, nn.DataParallel) else model.parameters()
                torch.nn.utils.clip_grad_norm_(model_params, Config.MAX_GRAD_NORM)
                optimizer.step()
            
            scheduler.step()
            optimizer.zero_grad()
            
            # Периодическая очистка кэша для экономии памяти
            if (step + 1) % (Config.GRADIENT_ACCUMULATION_STEPS * 10) == 0:
                torch.cuda.empty_cache()
        
        total_loss += loss.item() * Config.GRADIENT_ACCUMULATION_STEPS
        
        # Предсказания
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        predictions.extend(preds)
        true_labels.extend(labels.cpu().numpy())
        
        # Обновление прогресс-бара
        progress_bar.set_postfix({
            'loss': f'{loss.item() * Config.GRADIENT_ACCUMULATION_STEPS:.4f}',
            'lr': f'{scheduler.get_last_lr()[0]:.2e}'
        })
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions, average='macro')
    
    return avg_loss, accuracy, f1


def evaluate(model, dataloader, device):
    """Оценка модели."""
    model.eval()
    predictions = []
    true_labels = []
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(input_ids, attention_mask)
            # DataParallel возвращает тензор на всех GPU, берем первый
            if isinstance(logits, tuple):
                logits = logits[0]
            loss = nn.CrossEntropyLoss()(logits, labels)
            total_loss += loss.item()
            
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            predictions.extend(preds)
            true_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions, average='macro')
    
    return avg_loss, accuracy, f1, predictions, true_labels


# ============================================
# MAIN
# ============================================
def main():
    print("=" * 60)
    print("🚀 Fine-tuning E5 для классификации AG News")
    print("=" * 60)
    
    # ВАЖНО: Очистка памяти перед началом
    print("\n🧹 Очистка памяти перед началом...")
    clear_memory()
    
    # Устройство
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"📱 Устройство: {device}")
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"   GPU: {num_gpus} устройств")
        for i in range(num_gpus):
            props = torch.cuda.get_device_properties(i)
            total_mem = props.total_memory / 1e9
            allocated = torch.cuda.memory_allocated(i) / 1e9
            cached = torch.cuda.memory_reserved(i) / 1e9
            free = total_mem - cached
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"      Всего: {total_mem:.1f} GB | Занято: {cached:.1f} GB | Свободно: {free:.1f} GB")
        
        # Агрессивная очистка кэша перед началом
        print(f"   🧹 Очистка памяти CUDA...")
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        import gc
        gc.collect()
        
        # Проверка после очистки
        for i in range(num_gpus):
            cached_after = torch.cuda.memory_reserved(i) / 1e9
            print(f"      GPU {i} после очистки: {cached_after:.1f} GB занято")
        print(f"   ✅ Кэш CUDA очищен")
    
    # Создание выходной директории
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    
    # Загрузка данных
    # Определяем, используем ли обработанные данные
    use_processed = hasattr(Config, 'USE_PROCESSED_DATA') and Config.USE_PROCESSED_DATA
    train_df, test_df = load_ag_news(Config.TRAIN_PATH, Config.TEST_PATH, use_processed=use_processed)
    
    # Токенизатор
    print(f"\n📝 Загрузка токенизатора: {Config.MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME)
    
    # Датасеты
    print(f"\n📦 Создание датасетов (max_length={Config.MAX_LENGTH})...")
    train_dataset = AGNewsDataset(
        train_df['text'].values,
        train_df['label'].values,
        tokenizer,
        max_length=Config.MAX_LENGTH
    )
    
    test_dataset = AGNewsDataset(
        test_df['text'].values,
        test_df['label'].values,
        tokenizer,
        max_length=Config.MAX_LENGTH
    )
    print(f"   ✅ Датасеты созданы")
    
    # DataLoaders
    num_gpus = torch.cuda.device_count()
    num_workers = min(4, num_gpus * 2) if num_gpus > 1 else 2
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE * (2 if num_gpus == 1 else 1),  # Для multi-GPU не увеличиваем
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )
    
    # Модель
    print(f"\n🤖 Загрузка модели: {Config.MODEL_NAME}")
    
    # Агрессивная очистка памяти перед загрузкой модели
    if torch.cuda.is_available():
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        print(f"   🧹 Память очищена перед загрузкой модели")
    
    # Загружаем модель с gradient checkpointing для экономии памяти
    # Используем low_cpu_mem_usage для экономии памяти при загрузке
    model = E5Classifier(Config.MODEL_NAME, num_classes=Config.NUM_CLASSES, low_cpu_mem_usage=True)
    
    # Включаем gradient checkpointing для экономии памяти
    if hasattr(model.backbone, 'gradient_checkpointing_enable'):
        model.backbone.gradient_checkpointing_enable()
        print(f"   ✅ Gradient checkpointing включен")
    
    # Загружаем на устройство по частям для экономии памяти
    if torch.cuda.is_available():
        print(f"   📤 Загрузка модели на GPU...")
        model = model.to(device)
        torch.cuda.empty_cache()  # Очистка после загрузки
        print(f"   ✅ Модель загружена")
    
    # Multi-GPU поддержка
    num_gpus = torch.cuda.device_count()
    if Config.USE_MULTI_GPU and num_gpus > 1:
        print(f"   🚀 Используется {num_gpus} GPU (DataParallel)")
        model = nn.DataParallel(model)
        # Увеличиваем эффективный batch size
        effective_batch = Config.BATCH_SIZE * num_gpus * Config.GRADIENT_ACCUMULATION_STEPS
        print(f"   Эффективный batch size: {effective_batch} (batch={Config.BATCH_SIZE} * {num_gpus} GPU * {Config.GRADIENT_ACCUMULATION_STEPS} accumulation)")
    else:
        effective_batch = Config.BATCH_SIZE * Config.GRADIENT_ACCUMULATION_STEPS
    
    # Подсчет параметров
    model_for_count = model.module if isinstance(model, nn.DataParallel) else model
    total_params = sum(p.numel() for p in model_for_count.parameters())
    trainable_params = sum(p.numel() for p in model_for_count.parameters() if p.requires_grad)
    print(f"   Всего параметров: {total_params:,}")
    print(f"   Обучаемых: {trainable_params:,}")
    
    # Оптимизатор и scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY
    )
    
    total_steps = len(train_loader) * Config.NUM_EPOCHS // Config.GRADIENT_ACCUMULATION_STEPS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=Config.WARMUP_STEPS,
        num_training_steps=total_steps
    )
    
    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if Config.FP16 and device.type == 'cuda' else None
    
    # Обучение
    print(f"\n🎓 Начало обучения ({Config.NUM_EPOCHS} эпох)")
    print(f"   Batch size (на GPU): {Config.BATCH_SIZE}")
    print(f"   GPU: {num_gpus if Config.USE_MULTI_GPU and num_gpus > 1 else 1}")
    print(f"   Gradient accumulation: {Config.GRADIENT_ACCUMULATION_STEPS}")
    print(f"   Effective batch size: {effective_batch}")
    print(f"   Learning rate: {Config.LEARNING_RATE}")
    print(f"   Mixed precision: {Config.FP16}")
    print(f"   Max length: {Config.MAX_LENGTH}")
    print("=" * 60)
    
    best_f1 = 0
    best_epoch = 0
    
    for epoch in range(Config.NUM_EPOCHS):
        print(f"\n📅 Эпоха {epoch + 1}/{Config.NUM_EPOCHS}")
        
        # Train
        train_loss, train_acc, train_f1 = train_epoch(
            model, train_loader, optimizer, scheduler, device, scaler
        )
        
        # Evaluate
        test_loss, test_acc, test_f1, test_preds, test_labels = evaluate(
            model, test_loader, device
        )
        
        print(f"\n📊 Результаты эпохи {epoch + 1}:")
        print(f"   Train Loss: {train_loss:.4f} | Acc: {train_acc*100:.2f}% | F1: {train_f1*100:.2f}%")
        print(f"   Test  Loss: {test_loss:.4f} | Acc: {test_acc*100:.2f}% | F1: {test_f1*100:.2f}%")
        
        # Сохранение лучшей модели
        if test_f1 > best_f1:
            best_f1 = test_f1
            best_epoch = epoch + 1
            
            model_path = os.path.join(Config.OUTPUT_DIR, "best_e5_classifier.pt")
            
            # Сохраняем модель без DataParallel wrapper
            model_to_save = model.module if isinstance(model, nn.DataParallel) else model
            backbone_to_save = model_to_save.backbone
            
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_f1': test_f1,
                'test_acc': test_acc,
                'config': {
                    'model_name': Config.MODEL_NAME,
                    'num_classes': Config.NUM_CLASSES,
                    'max_length': Config.MAX_LENGTH
                }
            }, model_path)
            
            # Сохранение модели и токенизатора для HuggingFace
            hf_path = os.path.join(Config.OUTPUT_DIR, "e5_classifier_hf")
            backbone_to_save.save_pretrained(hf_path)
            tokenizer.save_pretrained(hf_path)
            
            print(f"   ✅ Сохранена лучшая модель (F1: {test_f1*100:.2f}%)")
    
    print("\n" + "=" * 60)
    print(f"🎉 Обучение завершено!")
    print(f"   Лучшая модель: эпоха {best_epoch}, F1: {best_f1*100:.2f}%")
    print(f"   Модель сохранена в: {Config.OUTPUT_DIR}")
    print("=" * 60)
    
    # Финальная оценка
    print("\n📈 Финальная оценка на тестовом наборе:")
    checkpoint = torch.load(os.path.join(Config.OUTPUT_DIR, "best_e5_classifier.pt"), map_location=device)
    model_to_load = model.module if isinstance(model, nn.DataParallel) else model
    model_to_load.load_state_dict(checkpoint['model_state_dict'])
    _, final_acc, final_f1, final_preds, final_labels = evaluate(model, test_loader, device)
    
    print(f"\n   Accuracy: {final_acc*100:.2f}%")
    print(f"   F1 (macro): {final_f1*100:.2f}%")
    print("\n   Classification Report:")
    print(classification_report(final_labels, final_preds, 
                                target_names=['World', 'Sports', 'Business', 'Sci/Tech']))


if __name__ == "__main__":
    main()

