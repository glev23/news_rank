/**
 * History Module - NewsRank
 * Управление историей классификаций
 */

const History = {
    /**
     * Загрузить историю
     */
    async loadHistory(page = 1, perPage = 20, label = null) {
        try {
            let endpoint = `/history/?page=${page}&per_page=${perPage}`;
            if (label) {
                endpoint += `&label=${label}`;
            }
            
            const data = await api.get(endpoint);
            return data;
        } catch (error) {
            UI.showAlert(error.message || 'Ошибка при загрузке истории', 'error');
            throw error;
        }
    },

    /**
     * Удалить элемент истории
     */
    async deleteItem(id) {
        try {
            await api.delete(`/history/${id}`);
            UI.showAlert('Элемент удалён', 'success');
        } catch (error) {
            UI.showAlert(error.message || 'Ошибка при удалении', 'error');
            throw error;
        }
    },

    /**
     * Загрузить статистику
     */
    async loadStats() {
        try {
            const data = await api.get('/history/stats');
            return data;
        } catch (error) {
            console.error('Load stats error:', error);
            throw error;
        }
    },

    /**
     * Экспортировать историю
     */
    async exportHistory() {
        try {
            const response = await fetch('/api/history/export', {
                headers: api.getHeaders()
            });
            
            const blob = await response.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `newsrank_history_${new Date().toISOString().split('T')[0]}.csv`;
            a.click();
            
            UI.showAlert('История экспортирована', 'success');
        } catch (error) {
            UI.showAlert(error.message || 'Ошибка при экспорте', 'error');
        }
    },

    /**
     * Отобразить историю
     */
    displayHistory(historyData) {
        const container = document.getElementById('history-list');
        if (!container) return;
        
        container.innerHTML = '';
        
        if (!historyData.history || historyData.history.length === 0) {
            container.innerHTML = `
                <div class="empty-state">
                    <div class="empty-state-icon">📋</div>
                    <div class="empty-state-title">История пуста</div>
                    <div class="empty-state-text">Ваши классификации появятся здесь</div>
                </div>
            `;
            return;
        }
        
        historyData.history.forEach(item => {
            const element = document.createElement('div');
            element.className = 'history-item';
            element.innerHTML = `
                <div class="flex justify-between items-center">
                    <span class="badge category-badge category-${item.predicted_label.toLowerCase().replace('/', '-')}">
                        ${item.predicted_label}
                    </span>
                    <span class="badge badge-secondary">
                        ${UI.formatPercent(item.confidence)}
                    </span>
                </div>
                <p class="mt-2">${item.text.substring(0, 200)}${item.text.length > 200 ? '...' : ''}</p>
                <div class="history-meta">
                    <span>${UI.formatDate(item.timestamp)}</span>
                    <button onclick="History.deleteHistoryItem(${item.id})" class="btn-ghost btn-small">
                        Удалить
                    </button>
                </div>
            `;
            container.appendChild(element);
        });
        
        // Пагинация
        this.displayPagination(historyData);
    },

    /**
     * Отобразить пагинацию
     */
    displayPagination(historyData) {
        const container = document.getElementById('pagination-container');
        if (!container || historyData.pages <= 1) {
            if (container) container.innerHTML = '';
            return;
        }
        
        let html = '<div class="pagination">';
        
        // Предыдущая страница
        html += `<button class="pagination-btn" ${historyData.page === 1 ? 'disabled' : ''} 
                onclick="History.goToPage(${historyData.page - 1})">←</button>`;
        
        // Страницы
        for (let i = 1; i <= historyData.pages; i++) {
            if (i === 1 || i === historyData.pages || (i >= historyData.page - 2 && i <= historyData.page + 2)) {
                html += `<button class="pagination-btn ${i === historyData.page ? 'active' : ''}" 
                        onclick="History.goToPage(${i})">${i}</button>`;
            } else if (i === historyData.page - 3 || i === historyData.page + 3) {
                html += '<span class="pagination-btn" disabled>...</span>';
            }
        }
        
        // Следующая страница
        html += `<button class="pagination-btn" ${historyData.page === historyData.pages ? 'disabled' : ''} 
                onclick="History.goToPage(${historyData.page + 1})">→</button>`;
        
        html += '</div>';
        container.innerHTML = html;
    },

    /**
     * Перейти на страницу
     */
    async goToPage(page) {
        const data = await this.loadHistory(page);
        this.displayHistory(data);
    },

    /**
     * Удалить элемент (обёртка для вызова из HTML)
     */
    async deleteHistoryItem(id) {
        if (!confirm('Удалить этот элемент?')) return;
        
        await this.deleteItem(id);
        // Перезагрузить текущую страницу
        const data = await this.loadHistory();
        this.displayHistory(data);
    },

    /**
     * Отобразить статистику
     */
    displayStats(stats) {
        document.getElementById('total-classifications').textContent = stats.total_classifications;
        document.getElementById('recent-classifications').textContent = stats.recent_classifications;
        document.getElementById('avg-confidence').textContent = `${stats.average_confidence}%`;
        
        // Отобразить распределение по категориям
        const chartContainer = document.getElementById('category-chart');
        if (chartContainer && stats.by_category) {
            const total = Object.values(stats.by_category).reduce((a, b) => a + b, 0);
            chartContainer.innerHTML = '';
            
            Object.entries(stats.by_category).forEach(([label, count]) => {
                const percent = (count / total * 100).toFixed(1);
                const item = document.createElement('div');
                item.className = 'stat-item';
                item.innerHTML = `
                    <div class="flex justify-between mb-1">
                        <span>${label}</span>
                        <span>${count} (${percent}%)</span>
                    </div>
                    <div class="progress-bar">
                        <div class="progress-fill" style="width: ${percent}%"></div>
                    </div>
                `;
                chartContainer.appendChild(item);
            });
        }
    }
};

// Инициализация страницы истории
document.addEventListener('DOMContentLoaded', async () => {
    if (document.getElementById('history-page')) {
        if (!Auth.initProtectedPage()) return;
        
        try {
            const [historyData, stats] = await Promise.all([
                History.loadHistory(),
                History.loadStats()
            ]);
            
            History.displayHistory(historyData);
            History.displayStats(stats);
        } catch (error) {
            console.error('History init error:', error);
        }
    }
    
    // Кнопка экспорта
    const exportBtn = document.getElementById('export-history-btn');
    if (exportBtn) {
        exportBtn.addEventListener('click', () => History.exportHistory());
    }
});

