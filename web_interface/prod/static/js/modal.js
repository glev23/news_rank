/**
 * Кастомное модальное окно - упрощенная версия с inline-стилями
 */

class CustomModal {
    /**
     * Показать модальное окно с сообщением
     * @param {string} message - Текст сообщения
     * @param {string} type - Тип модального окна: 'warning', 'error', 'info', 'success'
     * @param {string} title - Заголовок (опционально)
     * @param {Function} onClose - Callback при закрытии (опционально)
     */
    static show(message, type = 'info', title = null, onClose = null) {
        // Удаляем существующее модальное окно, если есть
        const existing = document.getElementById('custom-modal-overlay');
        if (existing) {
            existing.remove();
        }

        // Конфигурация для разных типов
        const config = {
            warning: {
                icon: 'fa-exclamation-triangle',
                iconColor: '#ffc107',
                borderColor: 'rgba(255, 193, 7, 0.5)',
                title: title || '⚠️ Предупреждение'
            },
            error: {
                icon: 'fa-times-circle',
                iconColor: '#ff6b9d',
                borderColor: 'rgba(255, 107, 157, 0.5)',
                title: title || '❌ Ошибка'
            },
            info: {
                icon: 'fa-info-circle',
                iconColor: '#00f0ff',
                borderColor: 'rgba(0, 240, 255, 0.5)',
                title: title || 'ℹ️ Информация'
            },
            success: {
                icon: 'fa-check-circle',
                iconColor: '#00ff88',
                borderColor: 'rgba(0, 255, 136, 0.5)',
                title: title || '✅ Успешно'
            }
        };

        const modalConfig = config[type] || config.info;

        // Создаем overlay с inline-стилями
        const overlay = document.createElement('div');
        overlay.id = 'custom-modal-overlay';
        overlay.style.cssText = `
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.85);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            display: flex;
            align-items: center;
            justify-content: center;
            z-index: 99999;
            opacity: 0;
            transition: opacity 0.3s ease;
        `;

        // Создаем модальное окно с inline-стилями
        const modal = document.createElement('div');
        modal.style.cssText = `
            background: rgba(20, 20, 40, 0.98);
            border: 2px solid ${modalConfig.borderColor};
            border-radius: 16px;
            max-width: 500px;
            width: 90%;
            max-height: 90vh;
            overflow: hidden;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.6),
                        0 0 40px ${modalConfig.borderColor.replace('0.5', '0.2')};
            transform: scale(0.9) translateY(20px);
            transition: transform 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            display: flex;
            flex-direction: column;
        `;

        // Header
        const header = document.createElement('div');
        header.style.cssText = `
            padding: 24px 30px;
            display: flex;
            align-items: center;
            gap: 15px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
            background: rgba(255, 255, 255, 0.02);
        `;

        // Icon
        const icon = document.createElement('div');
        icon.style.cssText = `
            width: 48px;
            height: 48px;
            border-radius: 12px;
            background: ${modalConfig.iconColor}20;
            border: 1px solid ${modalConfig.iconColor}50;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.4rem;
            color: ${modalConfig.iconColor};
            flex-shrink: 0;
        `;
        icon.innerHTML = `<i class="fas ${modalConfig.icon}"></i>`;

        // Title
        const titleEl = document.createElement('h3');
        titleEl.style.cssText = `
            flex: 1;
            margin: 0;
            font-size: 1.3rem;
            font-weight: 700;
            color: #ffffff;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        `;
        titleEl.textContent = modalConfig.title;

        // Close button
        const closeBtn = document.createElement('button');
        closeBtn.style.cssText = `
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 8px;
            width: 36px;
            height: 36px;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            color: #b0b0d0;
            font-size: 1.1rem;
            transition: all 0.3s ease;
            flex-shrink: 0;
            padding: 0;
            margin: 0;
        `;
        closeBtn.innerHTML = '<i class="fas fa-times"></i>';
        closeBtn.onmouseover = () => {
            closeBtn.style.background = 'rgba(255, 255, 255, 0.1)';
            closeBtn.style.borderColor = 'rgba(255, 255, 255, 0.3)';
            closeBtn.style.color = '#ffffff';
            closeBtn.style.transform = 'rotate(90deg)';
        };
        closeBtn.onmouseout = () => {
            closeBtn.style.background = 'rgba(255, 255, 255, 0.05)';
            closeBtn.style.borderColor = 'rgba(255, 255, 255, 0.15)';
            closeBtn.style.color = '#b0b0d0';
            closeBtn.style.transform = 'rotate(0deg)';
        };
        closeBtn.onclick = () => CustomModal.close(onClose);

        header.appendChild(icon);
        header.appendChild(titleEl);
        header.appendChild(closeBtn);

        // Body
        const body = document.createElement('div');
        body.style.cssText = `
            padding: 30px;
            color: #b0b0d0;
            line-height: 1.7;
            font-size: 1rem;
            white-space: pre-line;
            word-wrap: break-word;
            overflow-y: auto;
            flex: 1;
        `;
        body.textContent = message;

        // Footer
        const footer = document.createElement('div');
        footer.style.cssText = `
            padding: 20px 30px;
            border-top: 1px solid rgba(255, 255, 255, 0.1);
            display: flex;
            justify-content: flex-end;
            background: rgba(0, 0, 0, 0.1);
        `;

        // OK button
        const okBtn = document.createElement('button');
        okBtn.style.cssText = `
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border: none;
            border-radius: 12px;
            padding: 12px 28px;
            color: #ffffff;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
            min-width: 120px;
        `;
        okBtn.innerHTML = '<i class="fas fa-check"></i><span>Понятно</span>';
        okBtn.onmouseover = () => {
            okBtn.style.transform = 'translateY(-2px)';
            okBtn.style.boxShadow = '0 6px 20px rgba(102, 126, 234, 0.6)';
            okBtn.style.background = 'linear-gradient(135deg, #7a8ef0 0%, #8a5fb8 100%)';
        };
        okBtn.onmouseout = () => {
            okBtn.style.transform = 'translateY(0)';
            okBtn.style.boxShadow = '0 4px 15px rgba(102, 126, 234, 0.4)';
            okBtn.style.background = 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)';
        };
        okBtn.onclick = () => CustomModal.close(onClose);

        footer.appendChild(okBtn);

        // Собираем модальное окно
        modal.appendChild(header);
        modal.appendChild(body);
        modal.appendChild(footer);
        overlay.appendChild(modal);
        document.body.appendChild(overlay);

        // Анимация появления
        requestAnimationFrame(() => {
            overlay.style.opacity = '1';
            modal.style.transform = 'scale(1) translateY(0)';
        });

        // Закрытие по клику на overlay
        overlay.addEventListener('click', (e) => {
            if (e.target === overlay) {
                CustomModal.close(onClose);
            }
        });

        // Закрытие по Escape
        const escapeHandler = (e) => {
            if (e.key === 'Escape') {
                CustomModal.close(onClose);
                document.removeEventListener('keydown', escapeHandler);
            }
        };
        document.addEventListener('keydown', escapeHandler);
    }

    /**
     * Закрыть модальное окно
     * @param {Function} onClose - Callback при закрытии (опционально)
     */
    static close(onClose = null) {
        const overlay = document.getElementById('custom-modal-overlay');
        if (overlay) {
            overlay.style.opacity = '0';
            const modal = overlay.querySelector('div');
            if (modal) {
                modal.style.transform = 'scale(0.9) translateY(20px)';
            }
            setTimeout(() => {
                overlay.remove();
                if (onClose && typeof onClose === 'function') {
                    onClose();
                }
            }, 300);
        }
    }
}

// Делаем доступным глобально
window.CustomModal = CustomModal;
