/**
 * Classifier Module - NewsRank
 * Функции для классификации новостей
 */

const Classifier = {
    /**
     * Классифицировать текст
     */
    async classify(text, useLLM = true) {
        try {
            const data = await api.post('/classify/predict', {
                text,
                use_llm: useLLM
            });
            
            return data.result;
        } catch (error) {
            UI.showAlert(error.message || 'Ошибка при классификации', 'error');
            throw error;
        }
    },

    /**
     * Отобразить результат классификации
     */
    displayResult(result) {
        const resultContainer = document.getElementById('classification-result');
        if (!resultContainer) return;
        
        // Добавляем анимацию появления
        resultContainer.classList.add('animate-slide-up');
        resultContainer.style.display = 'block';
        
        // Заполняем данные
        document.getElementById('result-category').textContent = result.predicted_label;
        document.getElementById('result-category').className = `category-badge category-${result.predicted_label.toLowerCase().replace('/', '-')}`;
        
        document.getElementById('result-confidence').textContent = UI.formatPercent(result.confidence);
        
        // Устанавливаем ширину прогресс-бара
        const confidenceFill = document.querySelector('.confidence-fill');
        if (confidenceFill) {
            setTimeout(() => {
                confidenceFill.style.width = `${result.confidence * 100}%`;
            }, 100);
        }
        
        // Отображаем вероятности для всех классов
        const probsContainer = document.getElementById('probabilities-container');
        if (probsContainer && result.probabilities) {
            probsContainer.innerHTML = '';
            
            Object.entries(result.probabilities).forEach(([label, prob]) => {
                const item = document.createElement('div');
                item.className = 'probability-item';
                item.innerHTML = `
                    <div class="probability-label">${label}</div>
                    <div class="probability-value">${UI.formatPercent(prob)}</div>
                    <div class="progress-bar">
                        <div class="progress-fill" style="width: ${prob * 100}%"></div>
                    </div>
                `;
                probsContainer.appendChild(item);
            });
        }
        
        // Отображаем LLM анализ
        if (result.llm_analysis) {
            document.getElementById('llm-analysis').textContent = result.llm_analysis;
            document.getElementById('llm-section').style.display = 'block';
            
            if (result.llm_keywords && result.llm_keywords.length > 0) {
                const keywordsContainer = document.getElementById('llm-keywords');
                keywordsContainer.innerHTML = result.llm_keywords.map(keyword => 
                    `<span class="badge badge-secondary">${keyword}</span>`
                ).join(' ');
            }
        }
        
        // Отображаем информацию о модели
        document.getElementById('model-info').textContent = `${result.model_name} • ${result.llm_model}`;
        document.getElementById('processing-time').textContent = `${(result.processing_time * 1000).toFixed(0)} мс`;
    }
};

// Обработка формы классификации
document.addEventListener('DOMContentLoaded', () => {
    const classifierForm = document.getElementById('classifier-form');
    if (classifierForm) {
        classifierForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const text = document.getElementById('text-input').value.trim();
            const useLLM = document.getElementById('use-llm')?.checked !== false;
            
            if (!text) {
                UI.showAlert('Пожалуйста, введите текст новости', 'warning');
                return;
            }
            
            const submitBtn = classifierForm.querySelector('button[type="submit"]');
            UI.toggleLoader(true, submitBtn);
            
            try {
                const result = await Classifier.classify(text, useLLM);
                Classifier.displayResult(result);
                
                // Прокрутить к результатам
                document.getElementById('classification-result').scrollIntoView({ 
                    behavior: 'smooth',
                    block: 'start'
                });
            } catch (error) {
                console.error('Classification error:', error);
            } finally {
                UI.toggleLoader(false, submitBtn);
            }
        });
    }
    
    // Примеры текстов
    const exampleBtns = document.querySelectorAll('[data-example]');
    exampleBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const text = btn.getAttribute('data-example');
            document.getElementById('text-input').value = text;
        });
    });
});

