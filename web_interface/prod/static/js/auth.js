/**
 * Auth Module - NewsRank
 * Функции для аутентификации и авторизации
 */

const Auth = {
    /**
     * Регистрация нового пользователя
     */
    async register(formData) {
        try {
            const data = await api.post('/auth/register', formData, false);
            
            // Сохранить токены и данные пользователя
            api.setToken(data.access_token);
            localStorage.setItem('refresh_token', data.refresh_token);
            localStorage.setItem('user', JSON.stringify(data.user));
            
            UI.showAlert('Регистрация успешна!', 'success');
            return data;
        } catch (error) {
            UI.showAlert(error.message || 'Ошибка при регистрации', 'error');
            throw error;
        }
    },

    /**
     * Вход в систему
     */
    async login(username, password) {
        try {
            const data = await api.post('/auth/login', {
                username,
                password
            }, false);
            
            // Сохранить токены и данные пользователя
            api.setToken(data.access_token);
            localStorage.setItem('refresh_token', data.refresh_token);
            localStorage.setItem('user', JSON.stringify(data.user));
            
            UI.showAlert('Вход выполнен успешно!', 'success');
            return data;
        } catch (error) {
            UI.showAlert(error.message || 'Неверные учётные данные', 'error');
            throw error;
        }
    },

    /**
     * Выход из системы
     */
    async logout() {
        try {
            await api.post('/auth/logout', {});
        } catch (error) {
            console.error('Logout error:', error);
        } finally {
            // Очистить локальное хранилище
            api.removeToken();
            localStorage.removeItem('refresh_token');
            localStorage.removeItem('user');
            
            UI.showAlert('Вы вышли из системы', 'info');
            window.location.href = '/login';
        }
    },

    /**
     * Получить текущего пользователя
     */
    async getCurrentUser() {
        try {
            const data = await api.get('/auth/me');
            localStorage.setItem('user', JSON.stringify(data.user));
            return data.user;
        } catch (error) {
            console.error('Get current user error:', error);
            // Если токен недействителен, выйти
            if (error.message.includes('401')) {
                this.logout();
            }
            throw error;
        }
    },

    /**
     * Обновить токен
     */
    async refreshToken() {
        try {
            const refreshToken = localStorage.getItem('refresh_token');
            if (!refreshToken) {
                throw new Error('No refresh token');
            }

            const data = await api.post('/auth/refresh', {}, true);
            api.setToken(data.access_token);
            return data.access_token;
        } catch (error) {
            console.error('Refresh token error:', error);
            this.logout();
            throw error;
        }
    },

    /**
     * Запросить сброс пароля
     */
    async requestPasswordReset(email) {
        try {
            const data = await api.post('/auth/request-reset', { email }, false);
            UI.showAlert('Ссылка для сброса пароля отправлена на email', 'success');
            return data;
        } catch (error) {
            UI.showAlert(error.message || 'Ошибка при запросе сброса пароля', 'error');
            throw error;
        }
    },

    /**
     * Сбросить пароль
     */
    async resetPassword(token, newPassword) {
        try {
            const data = await api.post('/auth/reset-password', {
                token,
                new_password: newPassword
            }, false);
            
            UI.showAlert('Пароль успешно изменён!', 'success');
            return data;
        } catch (error) {
            UI.showAlert(error.message || 'Ошибка при сбросе пароля', 'error');
            throw error;
        }
    },

    /**
     * Проверить, авторизован ли пользователь
     */
    isAuthenticated() {
        return api.hasToken();
    },

    /**
     * Получить данные пользователя из localStorage
     */
    getUser() {
        const userStr = localStorage.getItem('user');
        return userStr ? JSON.parse(userStr) : null;
    },

    /**
     * Инициализировать защищённую страницу
     */
    initProtectedPage() {
        if (!this.isAuthenticated()) {
            window.location.href = '/login';
            return false;
        }
        
        // Отобразить информацию о пользователе
        const user = this.getUser();
        if (user) {
            this.displayUserInfo(user);
        }
        
        return true;
    },

    /**
     * Отобразить информацию о пользователе
     */
    displayUserInfo(user) {
        const userInfoElements = document.querySelectorAll('[data-user-info]');
        userInfoElements.forEach(el => {
            const field = el.getAttribute('data-user-info');
            if (user[field]) {
                el.textContent = user[field];
            }
        });
    }
};

// Обработка формы регистрации
document.addEventListener('DOMContentLoaded', () => {
    const registerForm = document.getElementById('register-form');
    if (registerForm) {
        registerForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const formData = {
                username: document.getElementById('username').value,
                email: document.getElementById('email').value,
                password: document.getElementById('password').value,
                full_name: document.getElementById('full-name')?.value || ''
            };
            
            const submitBtn = registerForm.querySelector('button[type="submit"]');
            UI.toggleLoader(true, submitBtn);
            
            try {
                await Auth.register(formData);
                setTimeout(() => window.location.href = '/dashboard', 1000);
            } catch (error) {
                console.error('Registration error:', error);
            } finally {
                UI.toggleLoader(false, submitBtn);
            }
        });
    }

    // Обработка формы входа
    const loginForm = document.getElementById('login-form');
    if (loginForm) {
        loginForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const username = document.getElementById('username').value;
            const password = document.getElementById('password').value;
            
            const submitBtn = loginForm.querySelector('button[type="submit"]');
            UI.toggleLoader(true, submitBtn);
            
            try {
                await Auth.login(username, password);
                setTimeout(() => window.location.href = '/dashboard', 1000);
            } catch (error) {
                console.error('Login error:', error);
            } finally {
                UI.toggleLoader(false, submitBtn);
            }
        });
    }

    // Обработка формы сброса пароля
    const resetForm = document.getElementById('reset-form');
    if (resetForm) {
        resetForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const email = document.getElementById('email').value;
            
            const submitBtn = resetForm.querySelector('button[type="submit"]');
            UI.toggleLoader(true, submitBtn);
            
            try {
                await Auth.requestPasswordReset(email);
                UI.clearForm('reset-form');
            } catch (error) {
                console.error('Reset error:', error);
            } finally {
                UI.toggleLoader(false, submitBtn);
            }
        });
    }

    // Обработка кнопки выхода
    const logoutBtns = document.querySelectorAll('[data-logout]');
    logoutBtns.forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.preventDefault();
            Auth.logout();
        });
    });

    // Валидация пароля
    const passwordInput = document.getElementById('password');
    if (passwordInput) {
        passwordInput.addEventListener('input', () => {
            const password = passwordInput.value;
            const strengthBar = document.querySelector('.strength-bar');
            
            if (!strengthBar) return;
            
            let strength = 0;
            if (password.length >= 8) strength++;
            if (/[a-z]/.test(password) && /[A-Z]/.test(password)) strength++;
            if (/\d/.test(password)) strength++;
            if (/[^a-zA-Z\d]/.test(password)) strength++;
            
            // Обновить визуальное отображение
            strengthBar.className = 'strength-bar';
            if (strength <= 1) {
                strengthBar.classList.add('weak');
            } else if (strength <= 3) {
                strengthBar.classList.add('medium');
            } else {
                strengthBar.classList.add('strong');
            }
        });
    }
});

