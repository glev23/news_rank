/**
 * API Client - NewsRank
 * Базовые функции для работы с API
 */

const API_BASE = '/api';

class APIClient {
    constructor() {
        this.token = localStorage.getItem('access_token');
    }

    /**
     * Получить заголовки для запроса
     */
    getHeaders(includeAuth = true) {
        const headers = {
            'Content-Type': 'application/json',
        };

        if (includeAuth && this.token) {
            headers['Authorization'] = `Bearer ${this.token}`;
        }

        return headers;
    }

    /**
     * Обработать ответ
     */
    async handleResponse(response) {
        const data = await response.json().catch(() => ({}));

        if (!response.ok) {
            throw new Error(data.error || `HTTP ${response.status}`);
        }

        return data;
    }

    /**
     * GET запрос
     */
    async get(endpoint, includeAuth = true) {
        try {
            const response = await fetch(`${API_BASE}${endpoint}`, {
                method: 'GET',
                headers: this.getHeaders(includeAuth),
            });

            return await this.handleResponse(response);
        } catch (error) {
            console.error('GET Error:', error);
            throw error;
        }
    }

    /**
     * POST запрос
     */
    async post(endpoint, data, includeAuth = true) {
        try {
            const response = await fetch(`${API_BASE}${endpoint}`, {
                method: 'POST',
                headers: this.getHeaders(includeAuth),
                body: JSON.stringify(data),
            });

            return await this.handleResponse(response);
        } catch (error) {
            console.error('POST Error:', error);
            throw error;
        }
    }

    /**
     * PUT запрос
     */
    async put(endpoint, data, includeAuth = true) {
        try {
            const response = await fetch(`${API_BASE}${endpoint}`, {
                method: 'PUT',
                headers: this.getHeaders(includeAuth),
                body: JSON.stringify(data),
            });

            return await this.handleResponse(response);
        } catch (error) {
            console.error('PUT Error:', error);
            throw error;
        }
    }

    /**
     * DELETE запрос
     */
    async delete(endpoint, includeAuth = true) {
        try {
            const response = await fetch(`${API_BASE}${endpoint}`, {
                method: 'DELETE',
                headers: this.getHeaders(includeAuth),
            });

            return await this.handleResponse(response);
        } catch (error) {
            console.error('DELETE Error:', error);
            throw error;
        }
    }

    /**
     * Установить токен
     */
    setToken(token) {
        this.token = token;
        localStorage.setItem('access_token', token);
    }

    /**
     * Удалить токен
     */
    removeToken() {
        this.token = null;
        localStorage.removeItem('access_token');
    }

    /**
     * Проверить наличие токена
     */
    hasToken() {
        return !!this.token;
    }
}

// Создаём глобальный экземпляр
const api = new APIClient();

// Утилиты для работы с UI
const UI = {
    /**
     * Показать алерт
     */
    showAlert(message, type = 'info') {
        const alertsContainer = document.getElementById('alerts-container') || this.createAlertsContainer();
        
        const alert = document.createElement('div');
        alert.className = `alert alert-${type} animate-slide-down`;
        alert.innerHTML = `
            <span>${message}</span>
            <button onclick="this.parentElement.remove()" style="background: none; border: none; color: inherit; cursor: pointer; font-size: 1.2rem; margin-left: auto;">&times;</button>
        `;
        
        alertsContainer.appendChild(alert);
        
        // Автоматически убрать через 5 секунд
        setTimeout(() => {
            alert.style.opacity = '0';
            setTimeout(() => alert.remove(), 300);
        }, 5000);
    },

    /**
     * Создать контейнер для алертов
     */
    createAlertsContainer() {
        const container = document.createElement('div');
        container.id = 'alerts-container';
        container.style.cssText = 'position: fixed; top: 20px; right: 20px; z-index: 10000; max-width: 400px;';
        document.body.appendChild(container);
        return container;
    },

    /**
     * Показать/скрыть загрузчик
     */
    toggleLoader(show, target = null) {
        if (target) {
            target.disabled = show;
            const originalText = target.getAttribute('data-original-text') || target.textContent;
            
            if (show) {
                target.setAttribute('data-original-text', originalText);
                target.innerHTML = '<span class="loader loader-small"></span> Загрузка...';
            } else {
                target.textContent = originalText;
            }
        }
    },

    /**
     * Форматировать дату
     */
    formatDate(dateString) {
        const date = new Date(dateString);
        return date.toLocaleString('ru-RU', {
            year: 'numeric',
            month: 'long',
            day: 'numeric',
            hour: '2-digit',
            minute: '2-digit'
        });
    },

    /**
     * Форматировать процент
     */
    formatPercent(value) {
        return `${(value * 100).toFixed(2)}%`;
    },

    /**
     * Очистить форму
     */
    clearForm(formId) {
        const form = document.getElementById(formId);
        if (form) {
            form.reset();
        }
    }
};

