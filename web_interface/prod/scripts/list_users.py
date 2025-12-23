"""
Скрипт для просмотра всех пользователей в базе данных.
"""

import os
import sys
from pathlib import Path

# Добавляем корень веб-интерфейса в путь
web_root = Path(__file__).parent.parent
sys.path.insert(0, str(web_root))

# Устанавливаем рабочую директорию
os.chdir(str(web_root))

from flask import Flask
from models import db
from models.user import User
from config.config import config

# Создаем Flask приложение
app = Flask(__name__)
app.config.from_object(config['production'])

# Инициализируем расширения
db.init_app(app)

print("=" * 70)
print("СПИСОК ПОЛЬЗОВАТЕЛЕЙ")
print("=" * 70)

with app.app_context():
    try:
        users = User.query.all()
        
        if not users:
            print("\n❌ Пользователи не найдены в базе данных!")
        else:
            print(f"\n✅ Найдено пользователей: {len(users)}\n")
            
            for user in users:
                print(f"ID: {user.id}")
                print(f"  Username: {user.username}")
                print(f"  Email: {user.email}")
                print(f"  Full Name: {user.full_name or '(не указано)'}")
                print(f"  Is Admin: {'Да' if user.is_admin else 'Нет'}")
                print(f"  Is Active: {'Да' if user.is_active else 'Нет'}")
                print(f"  Created: {user.created_at}")
                print("-" * 70)
        
    except Exception as e:
        print(f"\n❌ Ошибка при получении пользователей: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

