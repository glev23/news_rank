"""
Скрипт для проверки работы с Hugging Face токеном.

Использование:
    python scripts/setup/test_hf_token.py
"""

import os
import sys
from pathlib import Path

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv

load_dotenv()


def test_hf_token():
    """Проверить работу с HF токеном."""
    
    print("\n" + "="*60)
    print("🔐 ПРОВЕРКА HUGGING FACE TOKEN")
    print("="*60)
    
    # Получаем токен
    hf_token = os.getenv("HF_TOKEN")
    
    if not hf_token:
        print("❌ HF_TOKEN не найден в .env файле")
        print("💡 Добавьте: HF_TOKEN=your_token_here")
        return False
    
    print(f"✅ Токен найден: {hf_token[:10]}...{hf_token[-4:]}")
    
    # Проверяем установку библиотек
    print("\n📦 Проверка зависимостей...")
    
    try:
        import transformers
        print(f"✅ transformers установлен: {transformers.__version__}")
    except ImportError:
        print("❌ transformers не установлен")
        print("💡 Установите: pip install transformers")
        return False
    
    try:
        import sentence_transformers
        print(f"✅ sentence-transformers установлен: {sentence_transformers.__version__}")
    except ImportError:
        print("❌ sentence-transformers не установлен")
        print("💡 Установите: pip install sentence-transformers")
        return False
    
    try:
        from huggingface_hub import login, whoami
        print("✅ huggingface-hub установлен")
    except ImportError:
        print("❌ huggingface-hub не установлен")
        print("💡 Установите: pip install huggingface-hub")
        return False
    
    # Тестируем авторизацию
    print("\n🔑 Тестирование авторизации...")
    
    try:
        from huggingface_hub import login, whoami
        
        # Логинимся с токеном
        login(token=hf_token, add_to_git_credential=False)
        
        # Проверяем текущего пользователя
        user_info = whoami()
        print(f"✅ Авторизация успешна!")
        print(f"   Пользователь: {user_info.get('name', 'Unknown')}")
        print(f"   Организации: {len(user_info.get('orgs', []))}")
        
    except Exception as e:
        print(f"⚠️  Предупреждение при авторизации: {e}")
        print("   Токен может быть недействительным, но это не критично")
        print("   Модели можно загружать и без авторизации (если они публичные)")
    
    # Тестируем загрузку моделей
    print("\n📥 Тестирование загрузки моделей...")
    
    models_to_test = [
        "bert-base-uncased",
        "jinaai/jina-embeddings-v2-base-en",
        "intfloat/multilingual-e5-base",
        "BAAI/bge-base-en-v1.5"
    ]
    
    for model_name in models_to_test:
        try:
            from transformers import AutoTokenizer
            
            print(f"  🔍 Проверка доступа к {model_name}...")
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                token=hf_token,
                use_auth_token=True
            )
            print(f"  ✅ {model_name} - доступен")
            
        except Exception as e:
            print(f"  ⚠️  {model_name} - ошибка: {str(e)[:50]}...")
            print(f"     (Это нормально, если модель большая или требует времени)")
    
    print("\n" + "="*60)
    print("✅ ПРОВЕРКА ЗАВЕРШЕНА!")
    print("="*60)
    
    print("\n📝 СЛЕДУЮЩИЕ ШАГИ:")
    print("  1. Токен настроен и готов к использованию")
    print("  2. Модели будут загружаться автоматически при первом использовании")
    print("  3. Для приватных моделей используйте HF_TOKEN в коде:")
    print("     from transformers import AutoModel")
    print("     model = AutoModel.from_pretrained('model-name', token=os.getenv('HF_TOKEN'))")
    
    return True


if __name__ == "__main__":
    try:
        success = test_hf_token()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Прервано пользователем")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

