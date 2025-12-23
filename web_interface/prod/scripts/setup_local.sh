#!/bin/bash

# NewsRank Web - Локальная установка (без Docker)
# Для Windows используйте setup_local.bat

set -e

echo "🚀 NewsRank Web Interface - Локальная установка"
echo "=================================================="

# Проверка Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 не установлен. Установите Python 3.11+"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "✅ Python $PYTHON_VERSION найден"

# Проверка PostgreSQL (опционально)
if command -v psql &> /dev/null; then
    echo "✅ PostgreSQL клиент найден"
else
    echo "⚠️  PostgreSQL клиент не найден. Убедитесь, что PostgreSQL установлен и доступен."
fi

# Создать виртуальное окружение
if [ ! -d "venv" ]; then
    echo "📦 Создание виртуального окружения..."
    python3 -m venv venv
    echo "✅ Виртуальное окружение создано"
else
    echo "✅ Виртуальное окружение уже существует"
fi

# Активировать виртуальное окружение
echo "🔄 Активация виртуального окружения..."
source venv/bin/activate

# Обновить pip
echo "📦 Обновление pip..."
pip install --upgrade pip

# Установить зависимости
echo "📦 Установка зависимостей..."
pip install -r requirements.txt

# Создать .env если не существует
if [ ! -f .env ]; then
    echo "📝 Создание .env файла..."
    cp .env.template .env
    
    # Генерация случайных ключей
    if command -v openssl &> /dev/null; then
        SECRET_KEY=$(openssl rand -hex 32)
        JWT_KEY=$(openssl rand -hex 32)
        
        sed -i "s/your_very_secret_key_change_this_in_production/$SECRET_KEY/" .env
        sed -i "s/your_jwt_secret_key_change_this_too/$JWT_KEY/" .env
    fi
    
    echo "✅ .env файл создан"
    echo "⚠️  Не забудьте обновить DATABASE_URL и другие настройки в .env!"
else
    echo "✅ .env файл уже существует"
fi

# Создать необходимые папки
echo "📁 Создание папок..."
mkdir -p models/saved
mkdir -p static/visualizations
mkdir -p migrations/versions

echo "✅ Папки созданы"

# Инициализация Alembic (если нужно)
if [ ! -d "migrations/versions" ] || [ -z "$(ls -A migrations/versions 2>/dev/null)" ]; then
    echo "🔄 Инициализация Alembic..."
    flask db init 2>/dev/null || echo "⚠️  Alembic уже инициализирован"
fi

# Создать миграцию (если нужно)
echo "🔄 Создание миграций..."
flask db migrate -m "Initial migration" 2>/dev/null || echo "⚠️  Миграции уже существуют"

# Применить миграции
echo "🔄 Применение миграций..."
flask db upgrade || echo "⚠️  Миграции не применены (возможно, БД не настроена)"

echo ""
echo "=================================================="
echo "✅ Установка завершена!"
echo "=================================================="
echo ""
echo "📋 Следующие шаги:"
echo "1. Отредактируйте .env и настройте DATABASE_URL"
echo "2. Убедитесь, что PostgreSQL запущен (или используйте SQLite для тестов)"
echo "3. Скопируйте ML модель в models/saved/"
echo "4. Скопируйте графики в static/visualizations/"
echo ""
echo "🚀 Запуск приложения:"
echo "   source venv/bin/activate"
echo "   python run_local.py"
echo ""
echo "🌐 Приложение будет доступно на: http://127.0.0.1:5000"
echo ""

