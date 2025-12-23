# 📰 NewsRank

**ML-Powered News Classification & Ranking System**

Интеллектуальная система автоматической классификации и ранжирования новостей с использованием современных методов машинного обучения и обработки естественного языка.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/flask-2.3+-green.svg)](https://flask.palletsprojects.com/)
[![Docker](https://img.shields.io/badge/docker-20.10+-blue.svg)](https://www.docker.com/)
[![PostgreSQL](https://img.shields.io/badge/postgresql-15+-blue.svg)](https://www.postgresql.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 🎯 О проекте

NewsRank — это комплексная ML-система для автоматической обработки новостных текстов, которая:

- **Классифицирует** новости по 4 категориям (World, Sports, Business, Science/Tech)
- **Ранжирует** новости по релевантности пользовательскому запросу
- **Анализирует** текст с использованием 7 различных методов эмбеддингов
- **Предоставляет** удобный веб-интерфейс с современным неоновым дизайном
- **Обеспечивает** полный MLOps цикл с версионированием и трекингом экспериментов

### ✨ Ключевые особенности

- **🎯 Высокая точность**: 92.14% accuracy на тестовой выборке
- **🚀 Множество моделей**: 28 обученных комбинаций модель+эмбеддинг
- **🔬 Современные эмбеддинги**: BERT, JINA, Multilingual-E5, BGE + классические методы
- **💻 Удобный веб-интерфейс**: адаптивный дизайн, real-time классификация
- **📊 MLOps инфраструктура**: MLflow, DVC, версионирование данных
- **🐳 Готов к production**: Docker Compose, PostgreSQL, Gunicorn

---

## 📊 Результаты

### Топ-5 лучших моделей

| № | Модель | Эмбеддинг | Accuracy | F1-score | Precision | Recall |
|---|--------|-----------|----------|----------|-----------|--------|
| 1 | Logistic Regression | Multilingual-E5 | **92.14%** | 92.13% | 92.15% | 92.14% |
| 2 | Logistic Regression | TF-IDF | 91.36% | 91.35% | 91.34% | 91.36% |
| 3 | XGBoost | Multilingual-E5 | 91.24% | 91.22% | 91.23% | 91.24% |
| 4 | XGBoost | JINA | 90.26% | 90.25% | 90.26% | 90.26% |
| 5 | XGBoost | BGE | 90.04% | 90.02% | 90.03% | 90.04% |

### Датасет

- **Источник**: AG News Classification Dataset
- **Объем обучения**: 120,000 статей
- **Объем тестирования**: 7,600 статей
- **Категории**: 4 (сбалансированные)
- **Язык**: Английский

---

## 🛠️ Технологический стек

### Machine Learning
- **Библиотеки**: scikit-learn, XGBoost, LightGBM, CatBoost
- **Transformers**: Hugging Face Transformers, Sentence-Transformers
- **Эмбеддинги**: BERT, JINA AI, Multilingual-E5, BGE, Word2Vec, FastText, TF-IDF

### MLOps
- **Трекинг экспериментов**: MLflow
- **Версионирование данных**: DVC
- **Хранение метаданных**: PostgreSQL
- **Удаленное хранилище**: Google Drive

### Backend
- **Framework**: Flask 2.3+
- **WSGI Server**: Gunicorn
- **Database**: PostgreSQL 15+
- **ORM**: SQLAlchemy 2.0+
- **Migrations**: Alembic

### Frontend
- **HTML5, CSS3, JavaScript (ES6+)**
- **Адаптивный дизайн**: Mobile-first подход
- **UI стиль**: Neon Cyberpunk Theme
- **Icons**: Font Awesome

### DevOps
- **Контейнеризация**: Docker 20.10+, Docker Compose 2.0+
- **CI/CD**: GitHub Actions (планируется)
- **Monitoring**: Health checks, логирование

---

## 🚀 Быстрый старт

### Предварительные требования

- Docker 20.10+
- Docker Compose 2.0+
- Git
- Минимум 8 GB RAM
- 50 GB свободного места на диске

### Установка и запуск

1. **Клонируйте репозиторий**
```bash
git clone https://github.com/yourusername/newsrank.git
cd newsrank
```

2. **Перейдите в директорию production**
```bash
cd web_interface/prod
```

3. **Создайте файл .env**
```bash
cp .env.example .env
# Отредактируйте .env и установите необходимые переменные
```

4. **Запустите систему**
```bash
docker-compose up -d
```

5. **Дождитесь инициализации**
```bash
# Проверьте логи
docker-compose logs -f web
```

6. **Откройте веб-интерфейс**
```
http://localhost:3000
```

### Переменные окружения (.env)

```env
# Database
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_secure_password
POSTGRES_DB=newsrank_web
POSTGRES_PORT=5433

# Application
SECRET_KEY=your_secret_key_here
FLASK_ENV=production
DEBUG=False

# Model
MODEL_PATH=models/saved/best_model.pkl
EMBEDDING_TYPE=multilingual_e5

# MLflow (опционально)
MLFLOW_TRACKING_URI=http://localhost:5000
```

---

## 📖 Использование

### Веб-интерфейс

1. **Главная страница**: Обзор проекта и навигация
2. **Классификация**: Введите текст новости для классификации
3. **История**: Просмотр истории ваших запросов
4. **Аналитика**: Сравнение моделей и визуализация результатов
5. **О проекте**: Информация о команде и технологиях

### API Endpoints

#### Классификация текста
```bash
POST /api/classify
Content-Type: application/json
Authorization: Bearer <token>

{
  "text": "Apple announces new iPhone with advanced AI features",
  "title": "Apple New Product Launch"
}
```

**Ответ:**
```json
{
  "success": true,
  "prediction": {
    "category": "Science/Tech",
    "confidence": 0.95,
    "probabilities": {
      "World": 0.02,
      "Sports": 0.01,
      "Business": 0.02,
      "Science/Tech": 0.95
    }
  }
}
```

#### История запросов
```bash
GET /api/history
Authorization: Bearer <token>
```

#### Регистрация пользователя
```bash
POST /api/register
Content-Type: application/json

{
  "username": "user",
  "email": "user@example.com",
  "password": "secure_password"
}
```

#### Вход
```bash
POST /api/login
Content-Type: application/json

{
  "username": "user",
  "password": "secure_password"
}
```

---

## 📁 Структура проекта

```
NewsRank/
├── db/                          # База данных
│   ├── models.py                # Модели SQLAlchemy
│   ├── crud.py                  # CRUD операции
│   └── database.py              # Подключение к БД
├── configs/                     # Конфигурации
│   ├── mlflow_config.yaml       # Настройки MLflow
│   └── database_config.yaml     # Настройки БД
├── scripts/                     # Скрипты
│   ├── setup/                   # Скрипты настройки
│   ├── data_processing/         # Обработка данных
│   ├── embeddings/              # Генерация эмбеддингов
│   ├── training/                # Обучение моделей
│   └── evaluation/              # Оценка моделей
├── src/                         # Исходный код
│   ├── data/                    # Модули обработки данных
│   └── models/                  # Модули моделей
├── web_interface/               # Веб-интерфейс
│   └── prod/                    # Production версия
│       ├── app/                 # Flask приложение
│       │   ├── __init__.py      # Инициализация app
│       │   ├── main.py          # Основной модуль
│       │   ├── routes/          # API роуты
│       │   └── utils/           # Утилиты
│       ├── static/              # Статические файлы
│       │   ├── css/             # Стили
│       │   ├── js/              # JavaScript
│       │   └── visualizations/  # Визуализации
│       ├── templates/           # HTML шаблоны
│       ├── models/              # ML модели
│       ├── config/              # Конфигурация
│       ├── migrations/          # Миграции БД
│       ├── Dockerfile           # Docker образ
│       └── docker-compose.yml   # Docker Compose
├── experiments/                 # Эксперименты
│   ├── notebooks/               # Jupyter notebooks
│   └── reports/                 # Отчеты
├── data/                        # Данные
│   ├── raw/                     # Исходные данные
│   └── processed/               # Обработанные данные
├── models/                      # Обученные модели
│   └── saved/                   # Сохраненные модели
├── changelog/                   # История изменений
│   ├── PROGRESS1.md             # Прогресс проекта
│   ├── PLAN_1.txt               # План проекта
│   ├── GAMMA_PROMPT.txt         # Промпт презентации
│   └── ИТОГОВЫЙ_ОТЧЕТ.txt       # Итоговый отчет
├── .dvc/                        # DVC конфигурация
├── .env.example                 # Пример .env файла
├── requirements.txt             # Python зависимости
├── pyproject.toml               # Poetry конфигурация
└── README.md                    # Этот файл
```

---

## 🔬 Обучение моделей

### Генерация эмбеддингов

```bash
# TF-IDF
python scripts/embeddings/generate_tfidf.py

# Word2Vec
python scripts/embeddings/generate_word2vec.py

# BERT
python scripts/embeddings/generate_bert.py

# Multilingual-E5
python scripts/embeddings/generate_multilingual_e5.py
```

### Обучение классификаторов

```bash
# Logistic Regression
python scripts/training/train_logistic_regression.py --embedding multilingual_e5

# XGBoost
python scripts/training/train_xgboost.py --embedding multilingual_e5

# Все комбинации
python scripts/training/train_all_models.py
```

### MLflow трекинг

```bash
# Запуск MLflow UI
mlflow ui --port 5000

# Открыть в браузере
http://localhost:5000
```

---

## 📊 Мониторинг и логирование

### Проверка состояния контейнеров

```bash
docker-compose ps
```

### Просмотр логов

```bash
# Все логи
docker-compose logs -f

# Только веб-приложение
docker-compose logs -f web

# Только база данных
docker-compose logs -f db
```

### Health check

```bash
curl http://localhost:3000/health
```

---

## 🧪 Тестирование

```bash
# Установка зависимостей для разработки
pip install -r requirements-dev.txt

# Запуск тестов
pytest tests/

# С покрытием
pytest --cov=app tests/

# Конкретный тест
pytest tests/test_classification.py
```

---

## 🔧 Разработка

### Локальная разработка

```bash
# Создать виртуальное окружение
python -m venv venv
source venv/bin/activate  # Linux/Mac
# или
venv\Scripts\activate  # Windows

# Установить зависимости
pip install -r requirements.txt

# Запустить в режиме разработки
cd web_interface/prod
flask run --debug
```

### Миграции базы данных

```bash
# Создать новую миграцию
docker-compose exec web flask db migrate -m "Description"

# Применить миграции
docker-compose exec web flask db upgrade

# Откатить миграцию
docker-compose exec web flask db downgrade
```

### Добавление новой модели

1. Обучите модель с помощью скриптов в `scripts/training/`
2. Сохраните модель в `models/saved/`
3. Обновите `MODEL_PATH` в `.env`
4. Перезапустите контейнер: `docker-compose restart web`

---

## 👥 Команда

Проект разработан командой студентов группы **КТсо3-5**:

- **Гладков Роман Евгеньевич** — Капитан команды, Full-stack разработчик
- **Козлов Дмитрий Олегович** — Ответственный за документацию, тестировщик
- **Мрясов Илья Сергеевич** — Full-stack разработчик
- **Лунев Роман Олегович** — Дизайнер интерфейса

---

## 📝 Документация

- [Техническое задание](changelog/PLAN_1.txt)
- [Прогресс разработки](changelog/PROGRESS1.md)
- [Итоговый отчет](changelog/ИТОГОВЫЙ_ОТЧЕТ.txt)
- [Презентация проекта](changelog/GAMMA_PROMPT.txt)
- [API документация](docs/API.md) _(в разработке)_

---

## 🗺️ Roadmap

### Версия 1.0 (Текущая) ✅
- [x] Классификация новостей по 4 категориям
- [x] Обучение 28 комбинаций модель+эмбеддинг
- [x] Веб-интерфейс с неоновым дизайном
- [x] API для классификации
- [x] MLflow интеграция
- [x] Docker развертывание

### Версия 1.1 (Планируется)
- [ ] Поддержка русского языка
- [ ] Расширенное ранжирование новостей
- [ ] Интеграция с LLM для оценки
- [ ] Улучшенная система рекомендаций
- [ ] Мобильная версия интерфейса

### Версия 2.0 (Будущее)
- [ ] Мультиязычная поддержка (10+ языков)
- [ ] Real-time классификация новостных потоков
- [ ] Интеграция с внешними новостными API
- [ ] Кластеризация новостей по темам
- [ ] Детекция fake news
- [ ] Мобильное приложение (iOS/Android)

---

## 🐛 Известные проблемы

- Время загрузки трансформерных моделей при первом запуске (~30 сек)
- Требуется минимум 8GB RAM для работы с BERT эмбеддингами
- Поддержка только английского языка в текущей версии

---

## 🤝 Contributing

Мы приветствуем вклад в проект! Пожалуйста:

1. Форкните репозиторий
2. Создайте ветку для вашей фичи (`git checkout -b feature/AmazingFeature`)
3. Закоммитьте изменения (`git commit -m 'Add some AmazingFeature'`)
4. Запушьте в ветку (`git push origin feature/AmazingFeature`)
5. Откройте Pull Request

---

## 📄 Лицензия

Этот проект лицензирован под MIT License - см. файл [LICENSE](LICENSE) для деталей.

---

## 🙏 Благодарности

- **AG News Dataset** — за предоставление качественного датасета
- **Hugging Face** — за библиотеку Transformers и предобученные модели
- **MLflow** — за инструменты трекинга экспериментов
- **DVC** — за систему версионирования данных
- Всем разработчикам open-source библиотек, использованных в проекте

---

## 📞 Контакты

Если у вас есть вопросы или предложения, свяжитесь с нами:

- **Email**: newsrank.project@example.com
- **GitHub Issues**: [Create an issue](https://github.com/yourusername/newsrank/issues)

---

## 📈 Статистика проекта

- **Строк кода**: ~15,000
- **Коммитов**: 150+
- **Обученных моделей**: 28
- **Типов эмбеддингов**: 7
- **Точность лучшей модели**: 92.14%
- **Размер датасета**: 127,600 статей
- **Время разработки**: Октябрь - Декабрь 2025

---

<div align="center">
  <strong>Made with ❤️ by Team КТсо3-5</strong>
  <br>
  <sub>NewsRank © 2025</sub>
</div>

