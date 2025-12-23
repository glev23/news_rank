"""
Локальный запуск NewsRank Web Interface без Docker
"""

import os
import sys
from pathlib import Path

# Определяем корневую директорию веб-интерфейса
web_root = Path(__file__).parent

# Меняем рабочую директорию на корень веб-интерфейса
os.chdir(str(web_root))

# Добавляем путь к приложению
sys.path.insert(0, str(web_root))

# Устанавливаем переменную окружения для Flask-Migrate
os.environ['FLASK_APP'] = 'app.main:app'

from app import create_app

# Создаём приложение
app = create_app('development')

if __name__ == '__main__':
    # Параметры из переменных окружения или значения по умолчанию
    host = os.getenv('HOST', '127.0.0.1')
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_ENV') == 'development'
    
    print("=" * 70)
    print("🚀 NewsRank Web Interface - Локальный запуск")
    print("=" * 70)
    print(f"📍 URL: http://{host}:{port}")
    print(f"🔧 Debug: {debug}")
    print(f"📊 Environment: {os.getenv('FLASK_ENV', 'development')}")
    print(f"📁 Working directory: {os.getcwd()}")
    print("=" * 70)
    print()
    
    app.run(host=host, port=port, debug=debug)

