#!/usr/bin/env python3
"""Скрипт для адаптации HTML файлов из demo в Flask шаблоны."""

import os
import re
from pathlib import Path

DEMO_DIR = Path(__file__).parent.parent.parent / "demo"
TEMPLATES_DIR = Path(__file__).parent.parent / "templates"

# Маппинг маршрутов
ROUTE_MAP = {
    'index.html': "url_for('main.index')",
    'register.html': "url_for('main.register_page')",
    'reset.html': "url_for('main.reset_page')",
    'dashboard.html': "url_for('main.dashboard')",
    'results.html': "url_for('main.results')",
    'history.html': "url_for('main.history')",
    'analytics.html': "url_for('main.analytics')",
    'about.html': "url_for('main.about')",
}

def adapt_html(content, filename):
    """Адаптирует HTML контент для Flask."""
    # Извлекаем title
    title_match = re.search(r'<title>(.*?)</title>', content)
    title = title_match.group(1) if title_match else "NewsRank"
    
    # Заменяем ссылки на статику
    content = re.sub(r'href="styles\.css"', r'href="{{ url_for(\'static\', filename=\'css/styles.css\') }}"', content)
    
    # Заменяем ссылки на другие страницы
    for old_link, new_route in ROUTE_MAP.items():
        # href="index.html" -> href="{{ url_for('main.index') }}"
        content = re.sub(
            rf'href="{re.escape(old_link)}"',
            f'href="{{{{ {new_route} }}}}"',
            content
        )
        # window.location.href='index.html' -> window.location.href='{{ url_for('main.index') }}'
        content = re.sub(
            rf"window\.location\.href=['\"]{re.escape(old_link)}['\"]",
            f"window.location.href='{{{{ {new_route} }}}}'",
            content
        )
    
    # Удаляем DOCTYPE, html, head, body теги
    content = re.sub(r'<!DOCTYPE html>.*?<html lang="ru">', '', content, flags=re.DOTALL)
    content = re.sub(r'<head>.*?</head>', '', content, flags=re.DOTALL)
    content = re.sub(r'<body[^>]*>', '', content)
    content = re.sub(r'</body>', '', content)
    content = re.sub(r'</html>', '', content)
    
    # Добавляем extends и блоки
    result = f"""{{% extends "base.html" %}}

{{% block title %}}{title}{{% endblock %}}

{{% block extra_css %}}
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
{{% endblock %}}

{{% block content %}}
{content.strip()}
{{% endblock %}}
"""
    
    return result

def main():
    """Основная функция."""
    html_files = ['reset.html', 'dashboard.html', 'results.html', 'history.html', 'analytics.html', 'about.html']
    
    for html_file in html_files:
        demo_path = DEMO_DIR / html_file
        template_path = TEMPLATES_DIR / html_file
        
        if not demo_path.exists():
            print(f"⚠️ Файл {html_file} не найден в demo")
            continue
        
        print(f"📝 Адаптация {html_file}...")
        with open(demo_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        adapted = adapt_html(content, html_file)
        
        with open(template_path, 'w', encoding='utf-8') as f:
            f.write(adapted)
        
        print(f"✅ Создан {template_path}")

if __name__ == '__main__':
    main()

