"""
Скрипт для настройки DVC с Google Drive.

Использование:
    python scripts/setup/setup_dvc.py
"""

import os
import subprocess
import sys


GOOGLE_DRIVE_FOLDER_ID = "1Lm1xBmaBZ6URC-LaAmz8hvJtFpH7p4j7"


def run_command(cmd, description):
    """Выполнить команду shell."""
    print(f"\n{'='*60}")
    print(f"📌 {description}")
    print(f"{'='*60}")
    print(f"Команда: {cmd}")
    
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"✅ Успешно: {description}")
        if result.stdout:
            print(result.stdout)
    else:
        print(f"❌ Ошибка при выполнении: {description}")
        if result.stderr:
            print(f"Ошибка: {result.stderr}")
        return False
    
    return True


def setup_dvc():
    """Настроить DVC с Google Drive."""
    
    print("\n" + "="*60)
    print("🚀 НАСТРОЙКА DVC ДЛЯ NEWSRANK")
    print("="*60)
    
    # 1. Проверка установки DVC
    print("\n1️⃣ Проверка установки DVC...")
    
    # Проверяем через Python импорт (более надежно)
    try:
        import dvc
        print(f"✅ DVC установлен (версия: {dvc.__version__})")
    except ImportError:
        # Если импорт не работает, пробуем через команду
        result = subprocess.run(
            ["python", "-m", "dvc", "version"],
            shell=False,
            capture_output=True,
            text=True
        )
        if result.returncode != 0:
            print("❌ DVC не установлен!")
            print("Установите DVC: pip install 'dvc[gdrive]'")
            return False
        print("✅ DVC установлен (через команду)")
    
    # 2. Инициализация DVC (если еще не инициализирован)
    if not os.path.exists(".dvc"):
        if not run_command("python -m dvc init", "Инициализация DVC"):
            return False
    else:
        print("✅ DVC уже инициализирован")
    
    # 3. Настройка Google Drive как remote storage
    print("\n2️⃣ Настройка Google Drive remote...")
    
    # Удалить существующий remote если есть
    subprocess.run("python -m dvc remote remove gdrive", shell=True, capture_output=True)
    
    # Добавить новый remote
    gdrive_url = f"gdrive://{GOOGLE_DRIVE_FOLDER_ID}"
    if not run_command(
        f'python -m dvc remote add -d gdrive "{gdrive_url}"',
        "Добавление Google Drive remote"
    ):
        return False
    
    # 4. Настройка параметров remote
    commands = [
        ("python -m dvc remote modify gdrive gdrive_acknowledge_abuse true", 
         "Разрешение скачивания помеченных файлов"),
        
        ("python -m dvc config core.autostage true", 
         "Автоматическое добавление .dvc файлов в git"),
    ]
    
    for cmd, desc in commands:
        if not run_command(cmd, desc):
            print(f"⚠️  Предупреждение: не удалось выполнить {desc}")
    
    # 5. Вывод конфигурации
    print("\n3️⃣ Текущая конфигурация DVC:")
    run_command("python -m dvc remote list", "Список remotes")
    run_command("python -m dvc config --list", "Конфигурация DVC")
    
    # 6. Создание структуры папок для данных
    print("\n4️⃣ Создание структуры папок...")
    folders = [
        "data/raw",
        "data/processed/cleaned",
        "data/processed/embeddings/tfidf",
        "data/processed/embeddings/word2vec",
        "data/processed/embeddings/fasttext",
        "data/processed/embeddings/bert",
        "data/processed/embeddings/jina",
        "data/processed/embeddings/multilingual_e5",
        "data/processed/embeddings/bge",
        "models/saved",
    ]
    
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"  📁 Создана папка: {folder}")
    
    print("\n" + "="*60)
    print("✅ DVC НАСТРОЙКА ЗАВЕРШЕНА!")
    print("="*60)
    
    print("\n📝 СЛЕДУЮЩИЕ ШАГИ:")
    print("1. При первом использовании DVC запросит авторизацию в Google")
    print("2. Откроется браузер для входа в Google аккаунт")
    print("3. Разрешите доступ к Google Drive")
    print("\n🔧 ПОЛЕЗНЫЕ КОМАНДЫ:")
    print("  • python -m dvc add <file>           - Добавить файл под контроль DVC")
    print("  • python -m dvc push                 - Загрузить данные в Google Drive")
    print("  • python -m dvc pull                 - Скачать данные из Google Drive")
    print("  • python -m dvc status               - Проверить статус данных")
    print("  • python -m dvc repro                 - Воспроизвести pipeline")
    print("  • dvc version                         - Проверить версию (если в PATH)")
    
    return True


if __name__ == "__main__":
    try:
        success = setup_dvc()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        sys.exit(1)

