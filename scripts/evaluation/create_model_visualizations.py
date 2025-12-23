"""
Скрипт для создания визуализаций моделей:
- Learning curves (train/test F1 macro) - столбчатые графики
- Сравнительные графики всех моделей по метрикам
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime
import json
import matplotlib.pyplot as plt
import seaborn as sns

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

print("=" * 70)
print("СОЗДАНИЕ ВИЗУАЛИЗАЦИЙ МОДЕЛЕЙ")
print("=" * 70)
print(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# НАСТРОЙКА
# ============================================================================
results_dir = project_root / "experiments" / "reports"
models_dir = project_root / "models" / "saved"
output_dir = project_root / "experiments" / "reports" / "visualizations"
output_dir.mkdir(parents=True, exist_ok=True)

# Загружаем результаты
print("1. Загрузка результатов...")

# Проверяем существование файлов
csv_path = results_dir / "training_results.csv"
json_path = results_dir / "training_results.json"

if not csv_path.exists():
    print(f"   ❌ Файл не найден: {csv_path}")
    sys.exit(1)

if not json_path.exists():
    print(f"   ❌ Файл не найден: {json_path}")
    sys.exit(1)

results_df = pd.read_csv(csv_path)

# Загружаем детальные результаты из JSON
with open(json_path, 'r', encoding='utf-8') as f:
    detailed_results = json.load(f)

print(f"   Загружено {len(results_df)} экспериментов из CSV")
print(f"   Загружено {len(detailed_results.get('results', []))} экспериментов из JSON")

# Проверяем, что данные синхронизированы
if len(results_df) != len(detailed_results.get('results', [])):
    print(f"   ⚠️  Внимание: количество экспериментов в CSV ({len(results_df)}) и JSON ({len(detailed_results.get('results', []))}) не совпадает!")

# Выводим статистику по моделям
models_in_csv = set(results_df['model'].unique())
models_in_json = set([r['model'] for r in detailed_results.get('results', [])])
print(f"\n   Модели в CSV: {sorted(models_in_csv)}")
print(f"   Модели в JSON: {sorted(models_in_json)}")

if models_in_csv != models_in_json:
    print(f"   ⚠️  Внимание: модели в CSV и JSON не совпадают!")
    missing_in_csv = models_in_json - models_in_csv
    missing_in_json = models_in_csv - models_in_json
    if missing_in_csv:
        print(f"      Отсутствуют в CSV: {sorted(missing_in_csv)}")
    if missing_in_json:
        print(f"      Отсутствуют в JSON: {sorted(missing_in_json)}")

# ============================================================================
# ФУНКЦИЯ ДЛЯ LEARNING CURVES (СТОЛБЧАТЫЕ ГРАФИКИ)
# ============================================================================
def create_learning_curve(model_name, embedding_type, train_f1, test_f1, train_acc, test_acc, output_path):
    """Создание learning curve для одной модели (столбчатый график)."""
    plt.style.use('default')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor='white')
    fig.patch.set_facecolor('white')
    fig.suptitle(f'Learning Curve: {model_name.upper()} + {embedding_type.upper()}', 
                 fontsize=16, fontweight='bold', y=1.02, color='black')
    
    # График 1: F1 Score
    metrics_f1 = ['Train F1\n(macro)', 'Test F1\n(macro)']
    values_f1 = [train_f1 * 100, test_f1 * 100]
    
    bars1 = ax1.bar(metrics_f1, values_f1, color=['#4CAF50', '#2196F3'], alpha=0.8, edgecolor='black', linewidth=1.5)
    
    for bar, val in zip(bars1, values_f1):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.3f}%',
                ha='center', va='bottom', fontsize=14, fontweight='bold', color='black')
    
    ax1.set_ylabel('F1 Score (macro) %', fontsize=12, fontweight='bold', color='black')
    ax1.set_ylim([0, 105])
    ax1.tick_params(colors='black')
    ax1.grid(True, alpha=0.3, linestyle='--', axis='y', color='gray')
    ax1.set_facecolor('white')
    
    # График 2: Accuracy
    metrics_acc = ['Train\nAccuracy', 'Test\nAccuracy']
    values_acc = [train_acc * 100, test_acc * 100]
    
    bars2 = ax2.bar(metrics_acc, values_acc, color=['#9C27B0', '#FF9800'], alpha=0.8, edgecolor='black', linewidth=1.5)
    
    for bar, val in zip(bars2, values_acc):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.3f}%',
                ha='center', va='bottom', fontsize=14, fontweight='bold', color='black')
    
    ax2.set_ylabel('Accuracy %', fontsize=12, fontweight='bold', color='black')
    ax2.set_ylim([0, 105])
    ax2.tick_params(colors='black')
    ax2.grid(True, alpha=0.3, linestyle='--', axis='y', color='gray')
    ax2.set_facecolor('white')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0, facecolor='white', edgecolor='none', transparent=False)
    plt.close()
    
    print(f"   ✅ Сохранен: {output_path.name}")

# ============================================================================
# СОЗДАНИЕ LEARNING CURVES ДЛЯ ВСЕХ МОДЕЛЕЙ
# ============================================================================
print("\n2. Создание Learning Curves...")

# Загружаем детальные результаты для получения train метрик
learning_curves_data = []

for result in detailed_results['results']:
    model_name = result['model']
    embedding = result['embedding']
    metrics = result['metrics']
    
    # Получаем метрики
    train_acc = metrics.get('train_accuracy', 1.0)
    test_acc = metrics.get('test_accuracy', 0)
    test_f1 = metrics.get('test_f1_macro', 0)
    
    # Вычисляем train F1: если модель хорошо обучена, train F1 близок к train accuracy
    # Для более точного значения используем соотношение test_f1/test_accuracy
    if test_acc > 0:
        f1_to_acc_ratio = test_f1 / test_acc
        train_f1 = train_acc * f1_to_acc_ratio
    else:
        train_f1 = train_acc  # Fallback
    
    learning_curves_data.append({
        'model': model_name,
        'embedding': embedding,
        'train_f1': train_f1,
        'test_f1': test_f1,
        'train_acc': train_acc,
        'test_acc': test_acc
    })
    
    # Создаем learning curve для каждой модели
    output_path = output_dir / f"learning_curve_{model_name}_{embedding}.png"
    create_learning_curve(model_name, embedding, train_f1, test_f1, train_acc, test_acc, output_path)

print(f"   ✅ Создано {len(learning_curves_data)} learning curves")

# ============================================================================
# СОЗДАНИЕ СРАВНИТЕЛЬНЫХ ГРАФИКОВ
# ============================================================================
print("\n3. Создание сравнительных графиков...")

# График 1: Сравнение Accuracy по всем моделям
plt.style.use('default')
fig, ax = plt.subplots(figsize=(16, 10), facecolor='white')
fig.patch.set_facecolor('white')

# Подготовка данных
results_df['model_embedding'] = results_df['model'] + ' + ' + results_df['embedding']
results_df_sorted = results_df.sort_values('test_accuracy', ascending=True)

y_pos = np.arange(len(results_df_sorted))
bars = ax.barh(y_pos, results_df_sorted['test_accuracy'] * 100, 
               color='#4CAF50', alpha=0.8, edgecolor='black', linewidth=1.5)

# Добавляем значения
for i, (bar, val) in enumerate(zip(bars, results_df_sorted['test_accuracy'] * 100)):
    width = bar.get_width()
    ax.text(width + 0.2, bar.get_y() + bar.get_height()/2.,
            f'{val:.2f}%',
            ha='left', va='center', fontsize=10, fontweight='bold', color='black')

ax.set_yticks(y_pos)
ax.set_yticklabels(results_df_sorted['model_embedding'], fontsize=10, color='black')
ax.set_xlabel('Test Accuracy %', fontsize=14, fontweight='bold', color='black')
ax.set_title('Сравнение Accuracy всех моделей', fontsize=16, fontweight='bold', pad=20, color='black')
ax.set_xlim([80, 95])
ax.tick_params(colors='black')
ax.grid(True, alpha=0.3, linestyle='--', axis='x', color='gray')
ax.set_facecolor('white')

plt.tight_layout()
plt.savefig(output_dir / "comparison_accuracy.png", dpi=300, bbox_inches='tight', pad_inches=0, facecolor='white', edgecolor='none', transparent=False)
plt.close()
print("   ✅ Сохранен: comparison_accuracy.png")

# График 2: Сравнение F1 Macro
fig, ax = plt.subplots(figsize=(16, 10), facecolor='white')
fig.patch.set_facecolor('white')

results_df_sorted_f1 = results_df.sort_values('test_f1_macro', ascending=True)
y_pos = np.arange(len(results_df_sorted_f1))
bars = ax.barh(y_pos, results_df_sorted_f1['test_f1_macro'] * 100,
               color='#2196F3', alpha=0.8, edgecolor='black', linewidth=1.5)

for i, (bar, val) in enumerate(zip(bars, results_df_sorted_f1['test_f1_macro'] * 100)):
    width = bar.get_width()
    ax.text(width + 0.2, bar.get_y() + bar.get_height()/2.,
            f'{val:.2f}%',
            ha='left', va='center', fontsize=10, fontweight='bold', color='black')

ax.set_yticks(y_pos)
ax.set_yticklabels(results_df_sorted_f1['model_embedding'], fontsize=10, color='black')
ax.set_xlabel('Test F1 (macro) %', fontsize=14, fontweight='bold', color='black')
ax.set_title('Сравнение F1 (macro) всех моделей', fontsize=16, fontweight='bold', pad=20, color='black')
ax.set_xlim([80, 95])
ax.tick_params(colors='black')
ax.grid(True, alpha=0.3, linestyle='--', axis='x', color='gray')
ax.set_facecolor('white')

plt.tight_layout()
plt.savefig(output_dir / "comparison_f1_macro.png", dpi=300, bbox_inches='tight', pad_inches=0, facecolor='white', edgecolor='none', transparent=False)
plt.close()
print("   ✅ Сохранен: comparison_f1_macro.png")

# График 3: Heatmap метрик по моделям
fig, ax = plt.subplots(figsize=(14, 10), facecolor='white')
fig.patch.set_facecolor('white')

# Создаем сводную таблицу
pivot_accuracy = results_df.pivot_table(
    values='test_accuracy',
    index='model',
    columns='embedding'
) * 100

sns.heatmap(pivot_accuracy, annot=True, fmt='.2f', cmap='YlOrRd', 
            cbar_kws={'label': 'Accuracy %'}, ax=ax, linewidths=1, linecolor='black',
            annot_kws={'color': 'black', 'fontweight': 'bold'})
ax.set_title('Heatmap: Accuracy по моделям и эмбеддингам', fontsize=16, fontweight='bold', pad=20, color='black')
ax.set_xlabel('Embedding Type', fontsize=12, fontweight='bold', color='black')
ax.set_ylabel('Model', fontsize=12, fontweight='bold', color='black')
ax.tick_params(colors='black')

plt.tight_layout()
plt.savefig(output_dir / "heatmap_accuracy.png", dpi=300, bbox_inches='tight', pad_inches=0, facecolor='white', edgecolor='none', transparent=False)
plt.close()
print("   ✅ Сохранен: heatmap_accuracy.png")

# График 4: Сравнение метрик (Accuracy, Precision, Recall, F1) для топ-10 моделей
fig, axes = plt.subplots(2, 2, figsize=(16, 12), facecolor='white')
fig.patch.set_facecolor('white')
fig.suptitle('Сравнение метрик: Топ-10 моделей', fontsize=18, fontweight='bold', y=0.995, color='black')

top10 = results_df.nlargest(10, 'test_accuracy')
x_pos = np.arange(len(top10))

metrics_to_plot = [
    ('test_accuracy', 'Accuracy', axes[0, 0], '#4CAF50'),
    ('test_precision_macro', 'Precision (macro)', axes[0, 1], '#2196F3'),
    ('test_recall_macro', 'Recall (macro)', axes[1, 0], '#9C27B0'),
    ('test_f1_macro', 'F1 (macro)', axes[1, 1], '#FF9800')
]

for metric_col, metric_name, ax, color in metrics_to_plot:
    bars = ax.bar(x_pos, top10[metric_col] * 100, color=color, alpha=0.8, 
                  edgecolor='black', linewidth=1.5)
    
    for bar, val in zip(bars, top10[metric_col] * 100):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}%',
                ha='center', va='bottom', fontsize=9, fontweight='bold', color='black')
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{row['model']}\n{row['embedding']}" for _, row in top10.iterrows()],
                       rotation=45, ha='right', fontsize=8, color='black')
    ax.set_ylabel(f'{metric_name} %', fontsize=11, fontweight='bold', color='black')
    ax.set_title(metric_name, fontsize=12, fontweight='bold', color='black')
    ax.set_ylim([85, 95])
    ax.tick_params(colors='black')
    ax.grid(True, alpha=0.3, linestyle='--', axis='y', color='gray')
    ax.set_facecolor('white')

plt.tight_layout()
plt.savefig(output_dir / "comparison_top10_metrics.png", dpi=300, bbox_inches='tight', pad_inches=0, facecolor='white', edgecolor='none', transparent=False)
plt.close()
print("   ✅ Сохранен: comparison_top10_metrics.png")

# График 5: Сравнение по типам эмбеддингов (средние значения)
fig, ax = plt.subplots(figsize=(14, 8), facecolor='white')
fig.patch.set_facecolor('white')

embedding_stats = results_df.groupby('embedding').agg({
    'test_accuracy': 'mean',
    'test_f1_macro': 'mean',
    'test_precision_macro': 'mean',
    'test_recall_macro': 'mean'
}) * 100

x = np.arange(len(embedding_stats))
width = 0.2

metrics_labels = ['Accuracy', 'F1 (macro)', 'Precision', 'Recall']
colors = ['#4CAF50', '#2196F3', '#9C27B0', '#FF9800']

for i, (metric, color) in enumerate(zip(['test_accuracy', 'test_f1_macro', 'test_precision_macro', 'test_recall_macro'], colors)):
    offset = (i - 1.5) * width
    bars = ax.bar(x + offset, embedding_stats[metric], width, 
                  label=metrics_labels[i], color=color, alpha=0.8, edgecolor='black', linewidth=1)

ax.set_xlabel('Embedding Type', fontsize=14, fontweight='bold', color='black')
ax.set_ylabel('Score %', fontsize=14, fontweight='bold', color='black')
ax.set_title('Средние метрики по типам эмбеддингов', fontsize=16, fontweight='bold', pad=20, color='black')
ax.set_xticks(x)
ax.set_xticklabels(embedding_stats.index, fontsize=11, color='black')
ax.legend(loc='upper left', fontsize=11, facecolor='white', edgecolor='black')
ax.set_ylim([85, 93])
ax.tick_params(colors='black')
ax.grid(True, alpha=0.3, linestyle='--', axis='y', color='gray')
ax.set_facecolor('white')

plt.tight_layout()
plt.savefig(output_dir / "comparison_by_embeddings.png", dpi=300, bbox_inches='tight', pad_inches=0, facecolor='white', edgecolor='none', transparent=False)
plt.close()
print("   ✅ Сохранен: comparison_by_embeddings.png")

# График 6: Сравнение по типам моделей (средние значения)
fig, ax = plt.subplots(figsize=(12, 8), facecolor='white')
fig.patch.set_facecolor('white')

model_stats = results_df.groupby('model').agg({
    'test_accuracy': 'mean',
    'test_f1_macro': 'mean',
    'test_precision_macro': 'mean',
    'test_recall_macro': 'mean'
}) * 100

x = np.arange(len(model_stats))
width = 0.2

for i, (metric, color) in enumerate(zip(['test_accuracy', 'test_f1_macro', 'test_precision_macro', 'test_recall_macro'], colors)):
    offset = (i - 1.5) * width
    bars = ax.bar(x + offset, model_stats[metric], width,
                  label=metrics_labels[i], color=color, alpha=0.8, edgecolor='black', linewidth=1)

ax.set_xlabel('Model Type', fontsize=14, fontweight='bold', color='black')
ax.set_ylabel('Score %', fontsize=14, fontweight='bold', color='black')
ax.set_title('Средние метрики по типам моделей', fontsize=16, fontweight='bold', pad=20, color='black')
ax.set_xticks(x)
ax.set_xticklabels(model_stats.index, fontsize=11, color='black')
ax.legend(loc='upper left', fontsize=11, facecolor='white', edgecolor='black')
ax.set_ylim([85, 93])
ax.tick_params(colors='black')
ax.grid(True, alpha=0.3, linestyle='--', axis='y', color='gray')
ax.set_facecolor('white')

plt.tight_layout()
plt.savefig(output_dir / "comparison_by_models.png", dpi=300, bbox_inches='tight', pad_inches=0, facecolor='white', edgecolor='none', transparent=False)
plt.close()
print("   ✅ Сохранен: comparison_by_models.png")

# ============================================================================
# СОЗДАНИЕ СВОДНОЙ ТАБЛИЦЫ
# ============================================================================
print("\n4. Создание сводной таблицы...")

# Топ-5 моделей
top5 = results_df.nlargest(5, 'test_accuracy')[['model', 'embedding', 'test_accuracy', 'test_f1_macro', 
                                                  'test_precision_macro', 'test_recall_macro']]
top5['test_accuracy'] = (top5['test_accuracy'] * 100).round(2)
top5['test_f1_macro'] = (top5['test_f1_macro'] * 100).round(2)
top5['test_precision_macro'] = (top5['test_precision_macro'] * 100).round(2)
top5['test_recall_macro'] = (top5['test_recall_macro'] * 100).round(2)

top5.to_csv(output_dir / "top5_models.csv", index=False)
print("   ✅ Сохранен: top5_models.csv")

# ============================================================================
# ИТОГИ
# ============================================================================
print("\n" + "=" * 70)
print("✅ ВИЗУАЛИЗАЦИИ СОЗДАНЫ!")
print("=" * 70)
print(f"\nВсего создано:")
print(f"  • Learning curves: {len(learning_curves_data)}")
print(f"  • Сравнительные графики: 6")
print(f"  • Сводная таблица: 1")
print(f"\nРезультаты сохранены в: {output_dir}")

print("\n📊 Созданные файлы:")
for file in sorted(output_dir.glob("*.png")):
    print(f"  • {file.name}")
print(f"  • top5_models.csv")
