# NewsRank Web Interface - Локальный запуск (без Docker)

Инструкция для запуска приложения локально на вашей машине без использования Docker.

## 📋 Требования

- **Python 3.11+**
- **PostgreSQL 12+** (или SQLite для тестирования)
- **pip** (менеджер пакетов Python)

## 🚀 Быстрый старт

### Windows

```cmd
# 1. Запустить скрипт установки
scripts\setup_local.bat

# 2. Активировать виртуальное окружение
venv\Scripts\activate

# 3. Запустить приложение
python run_local.py
```

### Linux/Mac

```bash
# 1. Сделать скрипт исполняемым
chmod +x scripts/setup_local.sh

# 2. Запустить скрипт установки
./scripts/setup_local.sh

# 3. Активировать виртуальное окружение
source venv/bin/activate

# 4. Запустить приложение
python run_local.py
```

## 📝 Ручная установка

Если скрипты не работают, выполните шаги вручную:

### 1. Создать виртуальное окружение

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 2. Установить зависимости

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Настроить .env

Скопируйте `.env.template` в `.env` и заполните:

```env
# Для локального запуска можно использовать SQLite
DATABASE_URL=sqlite:///newsrank_web.db

# Или подключиться к существующему PostgreSQL
# DATABASE_URL=postgresql://user:password@localhost:5432/newsrank_web

FLASK_ENV=development
SECRET_KEY=your-secret-key-here
JWT_SECRET_KEY=your-jwt-secret-key-here

# GigaChat (опционально)
GIGACHAT_API_KEY=your_key
GIGACHAT_AUTH_DATA=your_auth_data

# Модель
MODEL_PATH=models/saved/logistic_regression_multilingual_e5.pkl
EMBEDDINGS_MODEL=intfloat/multilingual-e5-large
```

### 4. Инициализировать базу данных

```bash
# Инициализировать Alembic (только первый раз)
flask db init

# Создать миграцию
flask db migrate -m "Initial migration"

# Применить миграции
flask db upgrade
```

### 5. Скопировать необходимые файлы

```bash
# ML модель
cp ../../models/saved/logistic_regression_multilingual_e5.pkl models/saved/

# Графики
cp ../../experiments/reports/visualizations/*.png static/visualizations/
cp ../../experiments/reports/visualizations/*.csv static/visualizations/
```

### 6. Запустить приложение

```bash
python run_local.py
```

Приложение будет доступно на: **http://127.0.0.1:5000**

## 🔧 Использование SQLite (для тестирования)

Если не хотите настраивать PostgreSQL, можно использовать SQLite:

1. В `.env` установите:
   ```env
   DATABASE_URL=sqlite:///newsrank_web.db
   ```

2. SQLite не требует отдельного сервера - всё работает из коробки!

3. **Внимание**: SQLite не поддерживает некоторые функции PostgreSQL, но для разработки подойдёт.

## 🐘 Использование PostgreSQL

### Установка PostgreSQL

**Windows:**
- Скачайте с https://www.postgresql.org/download/windows/
- Установите и запомните пароль для пользователя `postgres`

**Linux (Ubuntu/Debian):**
```bash
sudo apt update
sudo apt install postgresql postgresql-contrib
sudo systemctl start postgresql
```

**Mac:**
```bash
brew install postgresql
brew services start postgresql
```

### Создать базу данных

```bash
# Войти в PostgreSQL
psql -U postgres

# Создать базу данных
CREATE DATABASE newsrank_web;

# Создать пользователя (опционально)
CREATE USER newsrank_user WITH PASSWORD 'your_password';
GRANT ALL PRIVILEGES ON DATABASE newsrank_web TO newsrank_user;

# Выйти
\q
```

### Обновить .env

```env
DATABASE_URL=postgresql://newsrank_user:your_password@localhost:5432/newsrank_web
```

## 🛠️ Полезные команды

### Работа с миграциями

```bash
# Создать новую миграцию
flask db migrate -m "Описание изменений"

# Применить миграции
flask db upgrade

# Откатить последнюю миграцию
flask db downgrade

# Просмотреть историю миграций
flask db history
```

### Работа с виртуальным окружением

```bash
# Активировать
# Windows: venv\Scripts\activate
# Linux/Mac: source venv/bin/activate

# Деактивировать
deactivate

# Установить новую зависимость
pip install package_name

# Обновить requirements.txt
pip freeze > requirements.txt
```

### Отладка

```bash
# Запуск с отладкой (автоперезагрузка при изменениях)
FLASK_ENV=development python run_local.py

# Просмотр логов
# Логи выводятся в консоль
```

## 🐛 Решение проблем

### Проблема: "Module not found"

```bash
# Убедитесь, что виртуальное окружение активировано
# Переустановите зависимости
pip install -r requirements.txt
```

### Проблема: "Database connection failed"

- Проверьте, что PostgreSQL запущен
- Проверьте правильность DATABASE_URL в .env
- Для SQLite убедитесь, что есть права на запись в папку

### Проблема: "Model not found"

```bash
# Убедитесь, что модель скопирована
ls models/saved/logistic_regression_multilingual_e5.pkl

# Если нет, скопируйте из основного проекта
cp ../../models/saved/logistic_regression_multilingual_e5.pkl models/saved/
```

### Проблема: "Port 5000 already in use"

```bash
# Используйте другой порт
PORT=5001 python run_local.py

# Или найдите и остановите процесс на порту 5000
# Windows: netstat -ano | findstr :5000
# Linux/Mac: lsof -i :5000
```

## 📊 Структура проекта

```
web_interface/prod/
├── venv/                  # Виртуальное окружение (создаётся автоматически)
├── app/                   # Flask приложение
├── models/                # Модели БД и ML
├── static/                # Статические файлы
├── templates/             # HTML шаблоны
├── migrations/            # Alembic миграции
├── .env                   # Конфигурация (создаётся из .env.template)
├── run_local.py           # Скрипт запуска
└── requirements.txt       # Python зависимости
```

## 🎯 Следующие шаги

1. ✅ Установить зависимости
2. ✅ Настроить .env
3. ✅ Применить миграции
4. ✅ Скопировать модель и графики
5. ✅ Запустить приложение
6. ✅ Открыть http://127.0.0.1:5000

## 💡 Советы

- Используйте **SQLite** для быстрого старта и тестирования
- Используйте **PostgreSQL** для production-подобной среды
- Включите `FLASK_ENV=development` для автоперезагрузки при изменениях
- Проверяйте логи в консоли для отладки

---

**Готово!** Теперь вы можете запускать приложение локально без Docker! 🚀

