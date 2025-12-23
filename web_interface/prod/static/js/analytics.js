/**
 * Analytics Module - NewsRank
 * Отображение аналитики и результатов экспериментов
 */

const Analytics = {
    /**
     * Загрузить данные визуализаций
     */
    visualizations: [
        {
            id: 'accuracy',
            title: 'Сравнение Accuracy всех моделей',
            file: 'comparison_accuracy.png',
            description: 'Точность классификации для всех комбинаций модель + эмбеддинг'
        },
        {
            id: 'f1',
            title: 'Сравнение F1 (macro) всех моделей',
            file: 'comparison_f1_macro.png',
            description: 'F1-мера (макро-усреднение) для всех моделей'
        },
        {
            id: 'top10',
            title: 'Топ-10 моделей: Детальные метрики',
            file: 'comparison_top10_metrics.png',
            description: 'Сравнение Accuracy, Precision, Recall и F1 для лучших моделей'
        },
        {
            id: 'embeddings',
            title: 'Средние метрики по типам эмбеддингов',
            file: 'comparison_by_embeddings.png',
            description: 'Сравнение эффективности различных эмбеддингов'
        },
        {
            id: 'models',
            title: 'Средние метрики по типам моделей',
            file: 'comparison_by_models.png',
            description: 'Сравнение эффективности различных алгоритмов классификации'
        },
        {
            id: 'heatmap',
            title: 'Heatmap: Accuracy по моделям и эмбеддингам',
            file: 'heatmap_accuracy.png',
            description: 'Тепловая карта точности для всех комбинаций'
        }
    ],

    /**
     * Загрузить топ модели
     */
    async loadTopModels() {
        try {
            const response = await fetch('/static/visualizations/top5_models.csv');
            const csv = await response.text();
            const lines = csv.split('\n');
            const headers = lines[0].split(',');
            
            const models = [];
            for (let i = 1; i < lines.length; i++) {
                if (!lines[i].trim()) continue;
                const values = lines[i].split(',');
                const model = {};
                headers.forEach((header, index) => {
                    model[header.trim()] = values[index]?.trim();
                });
                models.push(model);
            }
            
            return models;
        } catch (error) {
            console.error('Load top models error:', error);
            return [];
        }
    },

    /**
     * Отобразить визуализации
     */
    displayVisualizations() {
        const container = document.getElementById('visualizations-container');
        if (!container) return;
        
        container.innerHTML = '';
        
        this.visualizations.forEach(viz => {
            const card = document.createElement('div');
            card.className = 'chart-container animate-slide-up';
            card.innerHTML = `
                <h3 class="card-title mb-3">${viz.title}</h3>
                <p class="text-secondary mb-4">${viz.description}</p>
                <img src="/static/visualizations/${viz.file}" 
                     alt="${viz.title}" 
                     class="chart-img"
                     onerror="this.style.display='none'; this.nextElementSibling.style.display='block';">
                <div class="alert alert-warning" style="display: none;">
                    График не найден. Убедитесь, что все визуализации скопированы в папку static/visualizations/
                </div>
            `;
            container.appendChild(card);
        });
    },

    /**
     * Отобразить топ модели
     */
    displayTopModels(models) {
        const container = document.getElementById('top-models-container');
        if (!container || models.length === 0) return;
        
        container.innerHTML = '';
        
        models.forEach((model, index) => {
            const card = document.createElement('div');
            card.className = 'stat-card animate-slide-up';
            card.style.animationDelay = `${index * 0.1}s`;
            card.innerHTML = `
                <div class="badge badge-primary mb-2">#${index + 1}</div>
                <h4>${model.model} + ${model.embedding}</h4>
                <div class="metrics-summary mt-3">
                    <div>
                        <div class="stat-label">Accuracy</div>
                        <div class="stat-value" style="font-size: 1.5rem;">${model.test_accuracy}%</div>
                    </div>
                    <div>
                        <div class="stat-label">F1 Score</div>
                        <div class="stat-value" style="font-size: 1.5rem;">${model.test_f1_macro}%</div>
                    </div>
                </div>
                <div class="mt-3">
                    <small class="text-muted">
                        Precision: ${model.test_precision_macro}% | 
                        Recall: ${model.test_recall_macro}%
                    </small>
                </div>
            `;
            container.appendChild(card);
        });
    },

    /**
     * Отобразить общую статистику экспериментов
     */
    displayExperimentStats() {
        const stats = {
            total_experiments: 28,
            total_models: 4,
            total_embeddings: 7,
            best_accuracy: '92.14%',
            avg_accuracy: '90.12%',
            training_time: '~4 hours'
        };
        
        document.getElementById('exp-total').textContent = stats.total_experiments;
        document.getElementById('exp-models').textContent = stats.total_models;
        document.getElementById('exp-embeddings').textContent = stats.total_embeddings;
        document.getElementById('exp-best-acc').textContent = stats.best_accuracy;
        document.getElementById('exp-avg-acc').textContent = stats.avg_accuracy;
        document.getElementById('exp-time').textContent = stats.training_time;
    }
};

// Инициализация страницы аналитики
document.addEventListener('DOMContentLoaded', async () => {
    if (document.getElementById('analytics-page')) {
        // Отобразить визуализации
        Analytics.displayVisualizations();
        
        // Загрузить и отобразить топ модели
        const topModels = await Analytics.loadTopModels();
        Analytics.displayTopModels(topModels);
        
        // Отобразить статистику экспериментов
        Analytics.displayExperimentStats();
    }
});

