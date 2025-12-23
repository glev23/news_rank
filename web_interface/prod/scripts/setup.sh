#!/bin/bash

# NewsRank Web - Setup Script
# Скрипт для первоначальной настройки проекта

set -e

echo "🚀 NewsRank Web Interface - Setup"
echo "=================================="

# Проверка Docker
if ! command -v docker &> /dev/null; then
    echo "❌ Docker не установлен. Установите Docker и Docker Compose."
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    echo "❌ Docker Compose не установлен."
    exit 1
fi

echo "✅ Docker и Docker Compose установлены"

# Создать .env если не существует
if [ ! -f .env ]; then
    echo "📝 Создание .env файла..."
    cp .env.template .env
    
    # Генерация случайных ключей
    SECRET_KEY=$(openssl rand -hex 32)
    JWT_KEY=$(openssl rand -hex 32)
    
    # Замена в .env
    sed -i "s/your_very_secret_key_change_this_in_production/$SECRET_KEY/" .env
    sed -i "s/your_jwt_secret_key_change_this_too/$JWT_KEY/" .env
    
    echo "✅ .env файл создан с автогенерированными ключами"
    echo "⚠️  Не забудьте обновить пароли БД и GigaChat ключи в .env!"
else
    echo "✅ .env файл уже существует"
fi

# Создание необходимых папок
echo "📁 Создание папок..."
mkdir -p models/saved
mkdir -p static/visualizations
mkdir -p migrations/versions

echo "✅ Папки созданы"

# Запуск Docker Compose
echo "🐳 Запуск Docker Compose..."
docker-compose up -d --build

echo "⏳ Ожидание готовности базы данных..."
sleep 10

# Применение миграций
echo "🔄 Применение миграций БД..."
docker-compose exec -T web flask db upgrade || echo "⚠️  Миграции не применены (возможно, первый запуск)"

echo ""
echo "=================================="
echo "✅ Установка завершена!"
echo "=================================="
echo ""
echo "📋 Следующие шаги:"
echo "1. Отредактируйте .env и установите пароли БД"
echo "2. Добавьте GigaChat API ключи в .env (опционально)"
echo "3. Скопируйте ML модель в models/saved/"
echo "4. Скопируйте графики в static/visualizations/"
echo "5. Перезапустите: docker-compose restart"
echo ""
echo "🌐 Приложение доступно на: http://localhost:5000"
echo "📊 Проверить логи: docker-compose logs -f web"
echo ""

