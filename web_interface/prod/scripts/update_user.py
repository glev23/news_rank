"""
Скрипт для обновления данных пользователя в базе данных.
Может обновить существующего пользователя или создать нового администратора.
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
from flask_bcrypt import Bcrypt
from models import db
from models.user import User
from config.config import config

# Создаем Flask приложение
app = Flask(__name__)
app.config.from_object(config['production'])

# Инициализируем расширения
db.init_app(app)
bcrypt = Bcrypt(app)

# Параметры для обновления (можно изменить)
OLD_EMAIL = 'gladko.ro@gmail.com'  # Email для поиска (если None, будет создан новый)
OLD_PASSWORD = 'qwerty'  # Старый пароль для проверки (если None, пропускается проверка)

# Новые данные
NEW_EMAIL = 'admin@admin.com'
NEW_PASSWORD = 'admin'
NEW_USERNAME = 'admin'
NEW_FULL_NAME = 'Администратор'  # Полное имя

print("=" * 70)
print("ОБНОВЛЕНИЕ ДАННЫХ ПОЛЬЗОВАТЕЛЯ")
print("=" * 70)

with app.app_context():
    try:
        user = None
        
        # Вариант 1: Ищем по старому email
        if OLD_EMAIL:
            print(f"\nПоиск пользователя по email: {OLD_EMAIL}")
            user = User.query.filter_by(email=OLD_EMAIL).first()
        
        # Вариант 2: Ищем по новому email (если пользователь уже обновлен)
        if not user:
            print(f"\nПоиск пользователя по новому email: {NEW_EMAIL}")
            user = User.query.filter_by(email=NEW_EMAIL).first()
            if user:
                print(f"✅ Найден пользователь с новым email: {user.username} (ID: {user.id})")
                print("   Обновляем данные...")
        
        # Вариант 3: Ищем по username
        if not user:
            print(f"\nПоиск пользователя по username: {NEW_USERNAME}")
            user = User.query.filter_by(username=NEW_USERNAME).first()
            if user:
                print(f"✅ Найден пользователь по username: {user.email} (ID: {user.id})")
                print("   Обновляем данные...")
        
        # Если пользователь найден
        if user:
            print(f"\n✅ Найден пользователь: {user.username} (ID: {user.id})")
            
            # Проверяем пароль, если указан старый пароль
            if OLD_PASSWORD and user.email != NEW_EMAIL:
                if not user.check_password(OLD_PASSWORD):
                    print(f"❌ Неверный пароль для пользователя {user.email}!")
                    print("   Убедитесь, что старый пароль правильный.")
                    sys.exit(1)
                print(f"✅ Пароль подтвержден")
            
            # Проверяем, не занят ли новый email другим пользователем
            existing_user = User.query.filter_by(email=NEW_EMAIL).first()
            if existing_user and existing_user.id != user.id:
                print(f"❌ Email {NEW_EMAIL} уже занят другим пользователем (ID: {existing_user.id})!")
                sys.exit(1)
            
            # Проверяем, не занят ли новый username другим пользователем
            existing_username = User.query.filter_by(username=NEW_USERNAME).first()
            if existing_username and existing_username.id != user.id:
                print(f"❌ Username {NEW_USERNAME} уже занят другим пользователем (ID: {existing_username.id})!")
                sys.exit(1)
            
            # Обновляем данные
            old_email = user.email
            old_username = user.username
            
            user.email = NEW_EMAIL
            user.username = NEW_USERNAME
            user.set_password(NEW_PASSWORD)
            user.is_admin = True
            if NEW_FULL_NAME:
                user.full_name = NEW_FULL_NAME
            
            # Сохраняем изменения
            db.session.commit()
            
            print(f"\n✅ Данные пользователя успешно обновлены!")
            print(f"   Старый email: {old_email} → Новый email: {user.email}")
            print(f"   Старый username: {old_username} → Новый username: {user.username}")
            print(f"   Полное имя: {user.full_name}")
            print(f"   Пароль: обновлен")
            print(f"   Статус администратора: {'Да' if user.is_admin else 'Нет'}")
        
        # Если пользователь не найден - создаем нового
        else:
            print(f"\n⚠️  Пользователь не найден. Создаем нового администратора...")
            
            # Проверяем, не занят ли новый email
            existing_user = User.query.filter_by(email=NEW_EMAIL).first()
            if existing_user:
                print(f"❌ Email {NEW_EMAIL} уже занят пользователем (ID: {existing_user.id})!")
                sys.exit(1)
            
            # Проверяем, не занят ли новый username
            existing_username = User.query.filter_by(username=NEW_USERNAME).first()
            if existing_username:
                print(f"❌ Username {NEW_USERNAME} уже занят пользователем (ID: {existing_username.id})!")
                sys.exit(1)
            
            # Создаем нового пользователя
            user = User(
                username=NEW_USERNAME,
                email=NEW_EMAIL,
                full_name=NEW_FULL_NAME,
                is_admin=True,
                is_active=True
            )
            user.set_password(NEW_PASSWORD)
            
            db.session.add(user)
            db.session.commit()
            
            print(f"\n✅ Новый администратор успешно создан!")
            print(f"   Email: {user.email}")
            print(f"   Username: {user.username}")
            print(f"   Полное имя: {user.full_name}")
            print(f"   Статус администратора: {'Да' if user.is_admin else 'Нет'}")
        
        print("\n" + "=" * 70)
        print("✅ ОБНОВЛЕНИЕ ЗАВЕРШЕНО!")
        print("=" * 70)
        print(f"\nТеперь можно войти с:")
        print(f"   Email: {NEW_EMAIL}")
        print(f"   Пароль: {NEW_PASSWORD}")
        
    except Exception as e:
        print(f"\n❌ Ошибка при обновлении пользователя: {e}")
        import traceback
        traceback.print_exc()
        db.session.rollback()
        sys.exit(1)

