#!/usr/bin/env python3
"""
Скрипт для мониторинга логов в реальном времени
"""
import asyncio
import os
import sys
import time
from datetime import datetime, timezone

# Добавляем папку src в путь
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from db.logging_service import DatabaseLogger


class LogMonitor:
    def __init__(self):
        self.logger = DatabaseLogger()
        self.last_check_time = None

    async def get_new_queries(self):
        """Получить новые запросы с последней проверки"""
        try:
            # Получаем все запросы
            queries = await self.logger.get_user_queries(limit=50)

            if not queries:
                return []

            # Фильтруем только новые запросы
            if self.last_check_time:
                new_queries = [
                    q for q in queries if q.created_at > self.last_check_time
                ]
            else:
                new_queries = queries[
                    :3
                ]  # Показываем только последние 3 при первом запуске

            # Обновляем время последней проверки
            if queries:
                self.last_check_time = queries[0].created_at

            return new_queries

        except Exception as e:
            print(f"❌ Ошибка получения новых запросов: {e}")
            return []

    def format_query_info(self, query):
        """Форматировать информацию о запросе"""
        # Время в локальном часовом поясе
        local_time = query.created_at.replace(tzinfo=timezone.utc).astimezone()
        time_str = local_time.strftime("%H:%M:%S")

        # Цвет для статуса
        status_emoji = "✅" if not query.error_occurred else "❌"

        # Обрезаем длинные тексты
        short_query = query.query[:60] + "..." if len(query.query) > 60 else query.query
        short_response = ""
        if query.response:
            short_response = (
                query.response[:80] + "..."
                if len(query.response) > 80
                else query.response
            )

        lines = [
            f"🕐 {time_str} | {status_emoji} User {query.user_id} (@{query.username or 'unknown'})",
            f"   📝 Запрос: {short_query}",
        ]

        if short_response:
            lines.append(f"   🤖 Ответ: {short_response}")

        if query.documents_found:
            lines.append(
                f"   📊 Документов: {query.documents_found} | 🎯 Confidence: {query.confidence_score:.2f}"
            )

        if query.response_time:
            lines.append(f"   ⏱️ Время: {query.response_time:.2f}s")

        if query.error_occurred:
            lines.append(f"   ❌ Ошибка: {query.error_message}")

        return "\n".join(lines)

    async def show_stats(self):
        """Показать текущую статистику"""
        try:
            queries = await self.logger.get_user_queries(limit=1000)

            if not queries:
                return "📊 Статистика: запросов нет"

            # Подсчет статистики
            total = len(queries)
            successful = len([q for q in queries if not q.error_occurred])
            errors = total - successful
            success_rate = (successful / total * 100) if total > 0 else 0

            # Среднее время ответа
            response_times = [q.response_time for q in queries if q.response_time]
            avg_response_time = sum(response_times) / len(response_times) if response_times else 0

            # Уникальные пользователи
            unique_users = len(set(q.user_id for q in queries))

            stats = [
                f"📊 Статистика (последние {len(queries)} запросов):",
                f"   📈 Всего запросов: {total}",
                f"   ✅ Успешных: {successful}",
                f"   ❌ Ошибок: {errors}",
                f"   📊 Успешность: {success_rate:.1f}%",
                f"   ⏱️ Среднее время ответа: {avg_response_time:.2f}s",
                f"   👥 Уникальных пользователей: {unique_users}",
            ]

            return "\n".join(stats)

        except Exception as e:
            return f"❌ Ошибка получения статистики: {e}"

    async def monitor(self):
        """Основной цикл мониторинга"""
        print("🔍 Запуск мониторинга логов в реальном времени")
        print("=" * 60)
        print("💡 Нажмите Ctrl+C для остановки")
        print()

        try:
            while True:
                # Показываем статистику каждые 30 секунд
                if not self.last_check_time or (time.time() % 30) < 2:
                    stats = await self.show_stats()
                    print(f"\n{stats}")
                    print("-" * 60)

                # Получаем новые запросы
                new_queries = await self.get_new_queries()

                if new_queries:
                    print(f"\n🆕 Новые запросы ({len(new_queries)}):")
                    print("=" * 60)

                    for query in reversed(new_queries):  # Показываем в хронологическом порядке
                        print(self.format_query_info(query))
                        print()

                # Ждем 2 секунды перед следующей проверкой
                await asyncio.sleep(2)

        except KeyboardInterrupt:
            print("\n\n🛑 Мониторинг остановлен")
        except Exception as e:
            print(f"\n❌ Ошибка мониторинга: {e}")


async def main():
    """Основная функция"""
    monitor = LogMonitor()
    await monitor.monitor()


if __name__ == "__main__":
    asyncio.run(main()) 