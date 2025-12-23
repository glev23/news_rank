#!/bin/bash
# Скрипт для настройки БД: запуск Docker, создание БД, миграции

set -e

echo "🚀 Настройка базы данных для NewsRank Web"
echo "=========================================="

# Запустить PostgreSQL в Docker
echo "📦 Запуск PostgreSQL в Docker..."
docker-compose up -d db

# Ждём готовности БД
echo "⏳ Ожидание готовности PostgreSQL..."
sleep 5

# Создать БД
echo "📊 Создание базы данных..."
python scripts/create_db.py

# Применить миграции
echo "🔄 Применение миграций..."
flask db upgrade

echo ""
echo "✅ База данных настроена!"
echo "🌐 Теперь можно запустить: python run_local.py"

