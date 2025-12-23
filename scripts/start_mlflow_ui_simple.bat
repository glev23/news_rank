@echo off
REM Простой скрипт для запуска MLflow UI (обход конфликта pydantic)

echo ======================================================================
echo Запуск MLflow UI
echo ======================================================================
echo.

REM Активируем виртуальное окружение
call .venv\Scripts\activate.bat

REM Устанавливаем переменные окружения
set MLFLOW_TRACKING_URI=postgresql://postgres:postgres@localhost:5499/mlflow_db
set MLFLOW_BACKEND_STORE_URI=postgresql://postgres:postgres@localhost:5499/mlflow_db
set MLFLOW_ARTIFACT_ROOT=./mlruns

echo Backend: PostgreSQL (localhost:5499/mlflow_db)
echo Artifact Store: ./mlruns
echo.
echo MLflow UI будет доступен по адресу: http://127.0.0.1:5000
echo.
echo Для остановки нажмите Ctrl+C
echo ======================================================================
echo.

REM Запускаем MLflow UI напрямую
python -m mlflow ui --host 127.0.0.1 --port 5000

pause

