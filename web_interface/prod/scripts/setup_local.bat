@echo off
REM NewsRank Web - Локальная установка для Windows (без Docker)

echo ==================================================
echo NewsRank Web Interface - Локальная установка
echo ==================================================
echo.

REM Проверка Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python не установлен. Установите Python 3.11+
    pause
    exit /b 1
)

echo [OK] Python найден
echo.

REM Создать виртуальное окружение
if not exist "venv" (
    echo [INFO] Создание виртуального окружения...
    python -m venv venv
    echo [OK] Виртуальное окружение создано
) else (
    echo [OK] Виртуальное окружение уже существует
)
echo.

REM Активировать виртуальное окружение
echo [INFO] Активация виртуального окружения...
call venv\Scripts\activate.bat

REM Обновить pip
echo [INFO] Обновление pip...
python -m pip install --upgrade pip

REM Установить зависимости
echo [INFO] Установка зависимостей...
pip install -r requirements.txt

REM Создать .env если не существует
if not exist ".env" (
    echo [INFO] Создание .env файла...
    copy .env.template .env
    echo [OK] .env файл создан
    echo [WARNING] Не забудьте обновить DATABASE_URL и другие настройки в .env!
) else (
    echo [OK] .env файл уже существует
)
echo.

REM Создать необходимые папки
echo [INFO] Создание папок...
if not exist "models\saved" mkdir models\saved
if not exist "static\visualizations" mkdir static\visualizations
if not exist "migrations\versions" mkdir migrations\versions

echo [OK] Папки созданы
echo.

REM Инициализация Alembic
if not exist "migrations\versions" (
    echo [INFO] Инициализация Alembic...
    flask db init
) else (
    echo [OK] Alembic уже инициализирован
)
echo.

REM Создать миграцию
echo [INFO] Создание миграций...
flask db migrate -m "Initial migration" 2>nul || echo [WARNING] Миграции уже существуют
echo.

REM Применить миграции
echo [INFO] Применение миграций...
flask db upgrade || echo [WARNING] Миграции не применены (возможно, БД не настроена)
echo.

echo ==================================================
echo [OK] Установка завершена!
echo ==================================================
echo.
echo Следующие шаги:
echo 1. Отредактируйте .env и настройте DATABASE_URL
echo 2. Убедитесь, что PostgreSQL запущен
echo 3. Скопируйте ML модель в models\saved\
echo 4. Скопируйте графики в static\visualizations\
echo.
echo Запуск приложения:
echo   venv\Scripts\activate
echo   python run_local.py
echo.
echo Приложение будет доступно на: http://127.0.0.1:5000
echo.
pause

