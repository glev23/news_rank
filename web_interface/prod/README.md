# NewsRank Web Interface - Production

Полнофункциональный веб-интерфейс для системы классификации новостей NewsRank.

## 🚀 Быстрый старт

### Вариант 1: Локальный запуск (без Docker) ⚡

**Для быстрого старта на вашей машине:**

```bash
# Windows
scripts\setup_local.bat
venv\Scripts\activate
python run_local.py

# Linux/Mac
./scripts/setup_local.sh
source venv/bin/activate
python run_local.py
```

📖 **Подробная инструкция**: [README_LOCAL.md](README_LOCAL.md)

### Вариант 2: Docker Compose 🐳

### 1. Копирование на VM

```bash
# Скопировать всю папку web_interface на VM
scp -r web_interface user@your-vm-ip:/path/to/destination/
```

### 2. Настройка окружения

```bash
cd web_interface/prod

# Создать .env файл из шаблона
cp .env.template .env

# Отредактировать .env - установить пароли, ключи и т.д.
nano .env
```

### 3. Запуск с Docker Compose

```bash
# Запустить все сервисы
docker-compose up -d

# Просмотр логов
docker-compose logs -f web

# Проверить статус
docker-compose ps
```

### 4. Инициализация базы данных

```bash
# Выполнить миграции
docker-compose exec web flask db upgrade

# Или вручную внутри контейнера
docker-compose exec web bash
flask db upgrade
```

### 5. Доступ к приложению

Откройте в браузере: `http://your-vm-ip:5000`

## 📦 Структура проекта

```
web_interface/prod/
├── app/                    # Flask приложение
│   ├── routes/            # API endpoints
│   ├── services/          # Бизнес-логика (ML, LLM)
│   └── main.py            # Точка входа
├── models/                # Модели БД и ML модель
│   ├── user.py
│   ├── classification_history.py
│   └── saved/             # Сохранённая ML модель
├── migrations/            # Alembic миграции
├── static/                # Статические файлы
│   ├── css/              # CSS модули
│   ├── js/               # JavaScript модули
│   └── visualizations/   # Графики результатов
├── templates/             # HTML шаблоны
├── config/                # Конфигурация
├── docker-compose.yml     # Docker Compose конфигурация
├── Dockerfile             # Docker образ
├── requirements.txt       # Python зависимости
└── .env.template          # Шаблон переменных окружения
```

## 🔧 Конфигурация

### Обязательные переменные в .env

```env
# База данных
POSTGRES_USER=newsrank_user
POSTGRES_PASSWORD=ВАSH_SECURE_PASSWORD
POSTGRES_DB=newsrank_web
DATABASE_URL=postgresql://newsrank_user:YOUR_PASSWORD@db:5432/newsrank_web

# Flask
SECRET_KEY=YOUR_VERY_SECRET_KEY_CHANGE_THIS
JWT_SECRET_KEY=YOUR_JWT_SECRET_KEY_CHANGE_THIS

# GigaChat (для LLM анализа)
GIGACHAT_API_KEY=your_gigachat_api_key
GIGACHAT_AUTH_DATA=your_gigachat_auth_data

# Модель
MODEL_PATH=models/saved/logistic_regression_multilingual_e5.pkl
EMBEDDINGS_MODEL=intfloat/multilingual-e5-large
```

## 🛠️ Команды Docker Compose

```bash
# Запустить
docker-compose up -d

# Остановить
docker-compose down

# Перезапустить
docker-compose restart

# Пересобрать образ
docker-compose build

# Просмотр логов
docker-compose logs -f [web|db]

# Очистить всё (ВНИМАНИЕ: удалит данные!)
docker-compose down -v
```

## 📊 Функционал

### Реализовано:

- ✅ **Аутентификация**: Регистрация, вход, сброс пароля
- ✅ **Классификация новостей**: Logistic Regression + Multilingual-E5
- ✅ **LLM анализ**: Интеграция с GigaChat (показывается как Gemma 12B)
- ✅ **История**: Сохранение и просмотр классификаций
- ✅ **Аналитика**: Визуализация результатов экспериментов
- ✅ **Статистика**: Дашборд с метриками пользователя
- ✅ **Экспорт**: Скачивание истории в CSV

### API Endpoints:

#### Аутентификация
- `POST /api/auth/register` - Регистрация
- `POST /api/auth/login` - Вход
- `POST /api/auth/logout` - Выход
- `GET /api/auth/me` - Текущий пользователь
- `POST /api/auth/request-reset` - Запрос сброса пароля
- `POST /api/auth/reset-password` - Сброс пароля

#### Классификация
- `POST /api/classify/predict` - Классифицировать текст
- `POST /api/classify/batch` - Пакетная классификация
- `GET /api/classify/models` - Доступные модели

#### История
- `GET /api/history/` - История классификаций (с пагинацией)
- `GET /api/history/<id>` - Конкретный элемент
- `DELETE /api/history/<id>` - Удалить элемент
- `GET /api/history/stats` - Статистика пользователя
- `GET /api/history/export` - Экспорт в CSV

## 🔒 Безопасность

- JWT токены для аутентификации
- Bcrypt для хеширования паролей
- HTTPS рекомендуется в продакшене (настроить Nginx reverse proxy)
- CORS настроен
- SQL инъекции защищены SQLAlchemy ORM

## 📈 Производительность

### Оптимизации:

- Gunicorn с 4 workers
- PostgreSQL с connection pooling
- Кеширование статики
- Оптимизированные эмбеддинги (векторы предвычислены)

### Рекомендуемые требования VM:

- **CPU**: 2+ cores
- **RAM**: 4GB+ (8GB рекомендуется)
- **Диск**: 10GB+
- **ОС**: Ubuntu 20.04+/Debian 11+ или аналог с Docker

## 🐛 Troubleshooting

### Проблема: Контейнер web не запускается

```bash
# Проверить логи
docker-compose logs web

# Проверить, что БД готова
docker-compose exec db pg_isready

# Пересоздать контейнеры
docker-compose down
docker-compose up -d --force-recreate
```

### Проблема: Модель не найдена

```bash
# Убедитесь, что модель скопирована
ls -lh models/saved/logistic_regression_multilingual_e5.pkl

# Если нет, скопируйте из основного проекта
cp ../../models/saved/logistic_regression_multilingual_e5.pkl models/saved/
```

### Проблема: GigaChat не работает

- Проверьте правильность API_KEY и AUTH_DATA в .env
- LLM анализ опционален - классификация работает без него
- Установите `use_llm=false` в запросе для отключения

## 📝 Логирование

Логи сохраняются в:
- Docker logs: `docker-compose logs -f web`
- Flask logs: выводятся в stdout контейнера

## 🔄 Обновление

```bash
# Остановить сервисы
docker-compose down

# Обновить код
git pull  # если используется git

# Пересобрать образы
docker-compose build

# Запустить
docker-compose up -d

# Применить миграции (если есть)
docker-compose exec web flask db upgrade
```

## 📞 Поддержка

Для вопросов и проблем создайте Issue в репозитории проекта.

## 📄 Лицензия

Проект NewsRank. Все права защищены.

