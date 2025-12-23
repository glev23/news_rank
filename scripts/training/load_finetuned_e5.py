"""
Загрузка fine-tuned E5 модели для использования в production
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import os


class E5Classifier(nn.Module):
    """E5 модель с классификационной головой."""
    
    def __init__(self, model_path, num_classes=4):
        super(E5Classifier, self).__init__()
        
        # Загрузка backbone из HuggingFace формата
        hf_path = os.path.join(model_path, "e5_classifier_hf")
        if os.path.exists(hf_path):
            self.backbone = AutoModel.from_pretrained(hf_path)
        else:
            # Fallback: загрузка из checkpoint
            raise ValueError(f"Модель не найдена в {hf_path}")
        
        hidden_size = self.backbone.config.hidden_size
        
        # Classification head
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Mean pooling
        embeddings = outputs.last_hidden_state
        attention_mask_expanded = attention_mask.unsqueeze(-1).expand(embeddings.size()).float()
        sum_embeddings = torch.sum(embeddings * attention_mask_expanded, 1)
        sum_mask = torch.clamp(attention_mask_expanded.sum(1), min=1e-9)
        pooled = sum_embeddings / sum_mask
        
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        
        return logits


def load_finetuned_model(model_path, device='cpu'):
    """
    Загрузка fine-tuned модели.
    
    Args:
        model_path: Путь к директории с моделью (содержит best_e5_classifier.pt и e5_classifier_hf/)
        device: Устройство для загрузки ('cpu' или 'cuda')
    
    Returns:
        model: Загруженная модель
        tokenizer: Токенизатор
        config: Конфигурация модели
    """
    # Загрузка checkpoint
    checkpoint_path = os.path.join(model_path, "best_e5_classifier.pt")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Создание модели
    model = E5Classifier(model_path, num_classes=checkpoint['config']['num_classes'])
    
    # Загрузка весов
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Загрузка токенизатора
    hf_path = os.path.join(model_path, "e5_classifier_hf")
    tokenizer = AutoTokenizer.from_pretrained(hf_path)
    
    print(f"✅ Модель загружена из {model_path}")
    print(f"   Эпоха: {checkpoint['epoch']}")
    print(f"   Test F1: {checkpoint['test_f1']*100:.2f}%")
    print(f"   Test Acc: {checkpoint['test_acc']*100:.2f}%")
    
    return model, tokenizer, checkpoint['config']


def classify_text(model, tokenizer, text, device='cpu', max_length=512):
    """
    Классификация текста.
    
    Args:
        model: Загруженная модель
        tokenizer: Токенизатор
        text: Текст для классификации
        device: Устройство
        max_length: Максимальная длина
    
    Returns:
        predicted_class: Предсказанный класс (0-3)
        predicted_label: Название класса
        confidence: Уверенность
        probabilities: Вероятности для всех классов
    """
    class_labels = {0: 'World', 1: 'Sports', 2: 'Business', 3: 'Sci/Tech'}
    
    # Подготовка текста
    text_with_prefix = f"query: {text}"
    
    # Токенизация
    encoding = tokenizer(
        text_with_prefix,
        truncation=True,
        padding='max_length',
        max_length=max_length,
        return_tensors='pt'
    )
    
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    # Предсказание
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probabilities = torch.softmax(logits, dim=1)[0]
        predicted_class = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class].item()
    
    predicted_label = class_labels[predicted_class]
    probabilities_dict = {
        i: probabilities[i].item() for i in range(4)
    }
    
    return predicted_class, predicted_label, confidence, probabilities_dict


# Пример использования
if __name__ == "__main__":
    # Загрузка модели
    model_path = "./models/finetuned_e5"  # Путь к модели после загрузки с Kaggle
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model, tokenizer, config = load_finetuned_model(model_path, device)
    
    # Пример классификации
    test_text = "Tesla reports record quarterly profits amid chip shortage"
    pred_class, pred_label, conf, probs = classify_text(model, tokenizer, test_text, device)
    
    print(f"\n📰 Текст: {test_text}")
    print(f"🏷️  Категория: {pred_label}")
    print(f"📊 Уверенность: {conf*100:.2f}%")
    print(f"📈 Вероятности:")
    for i, prob in probs.items():
        print(f"   {['World', 'Sports', 'Business', 'Sci/Tech'][i]}: {prob*100:.2f}%")

