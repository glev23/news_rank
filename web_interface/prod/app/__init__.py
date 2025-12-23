"""Flask application factory."""

import os
from pathlib import Path
from flask import Flask
from flask_cors import CORS
from flask_jwt_extended import JWTManager
from flask_migrate import Migrate
from config.config import config
from models import db

jwt = JWTManager()
migrate = Migrate()


def create_app(config_name='production'):
    """Create and configure Flask application."""
    # Определяем корневую директорию веб-интерфейса
    web_root = Path(__file__).parent.parent
    
    app = Flask(__name__, 
                static_folder=str(web_root / 'static'),
                template_folder=str(web_root / 'templates'))
    
    # Load configuration
    app.config.from_object(config[config_name])
    
    # Устанавливаем правильный путь к migrations для Flask-Migrate
    app.config['SQLALCHEMY_MIGRATE_REPO'] = str(web_root / 'migrations')
    
    # Устанавливаем рабочую директорию для Alembic
    os.chdir(str(web_root))
    
    # Initialize extensions
    db.init_app(app)
    jwt.init_app(app)
    migrate.init_app(app, db, directory=str(web_root / 'migrations'))
    CORS(app, origins=app.config['CORS_ORIGINS'])
    
    # Register blueprints
    from app.routes import auth, classifier, history, main, analytics
    
    app.register_blueprint(auth.bp)
    app.register_blueprint(classifier.bp)
    app.register_blueprint(history.bp)
    app.register_blueprint(main.bp)
    app.register_blueprint(analytics.bp)
    
    # Health check endpoint
    @app.route('/health')
    def health():
        return {'status': 'healthy'}, 200
    
    return app

