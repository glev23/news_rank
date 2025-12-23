# Используем официальный Python образ
FROM python:3.11-slim

# Устанавливаем системные зависимости
RUN apt-get update && apt-get install -y \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Создаем рабочую директорию
WORKDIR /app

# Копируем файлы конфигурации проекта первыми для лучшего кэширования
COPY pyproject.toml uv.lock README.md ./

# Устанавливаем uv
RUN pip install uv

# Устанавливаем зависимости через uv
RUN uv sync --frozen --no-dev

# Копируем исходный код и данные
COPY src/ ./src/
COPY data/ ./data/
COPY db/ ./db/
COPY alembic/ ./alembic/
COPY alembic.ini ./

# Копируем конфигурационные файлы
COPY .env ./
COPY *.py ./

# Создаем необходимые директории
RUN mkdir -p /app/logs /app/temp_uploads

# Создаем скрипт инициализации
RUN echo '#!/bin/bash' > /app/entrypoint.sh && \
    echo 'set -e' >> /app/entrypoint.sh && \
    echo 'echo "=== Flexity Bot Startup ==="' >> /app/entrypoint.sh && \
    echo 'echo "Current directory: $(pwd)"' >> /app/entrypoint.sh && \
    echo 'echo "Python path: $PYTHONPATH"' >> /app/entrypoint.sh && \
    echo 'echo "Files in /app:"' >> /app/entrypoint.sh && \
    echo 'ls -la /app/' >> /app/entrypoint.sh && \
    echo 'echo "Files in /app/src:"' >> /app/entrypoint.sh && \
    echo 'ls -la /app/src/ | head -10' >> /app/entrypoint.sh && \
    echo 'echo "Waiting for Qdrant to be ready..."' >> /app/entrypoint.sh && \
    echo 'sleep 15' >> /app/entrypoint.sh && \
    echo 'echo "Loading data into Qdrant..."' >> /app/entrypoint.sh && \
    echo 'if uv run python -m src.upload_dumps_to_qdrant -f data/qdrant_chunks/flexity_collection.json; then' >> /app/entrypoint.sh && \
    echo '  echo "✅ Data loaded successfully!"' >> /app/entrypoint.sh && \
    echo 'else' >> /app/entrypoint.sh && \
    echo '  echo "⚠️ Warning: Data loading failed, continuing anyway..."' >> /app/entrypoint.sh && \
    echo 'fi' >> /app/entrypoint.sh && \
    echo 'echo "Starting bot..."' >> /app/entrypoint.sh && \
    echo 'exec uv run python src/main.py' >> /app/entrypoint.sh && \
    chmod +x /app/entrypoint.sh

# Устанавливаем переменные окружения
ENV PYTHONPATH="/app"
ENV PYTHONUNBUFFERED=1

# Экспонируем порт
EXPOSE 8000

# Команда по умолчанию
CMD ["/app/entrypoint.sh"]
