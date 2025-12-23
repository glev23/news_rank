"""Analytics routes for model metrics and visualizations."""

from flask import Blueprint, jsonify
import csv
import os

bp = Blueprint('analytics', __name__, url_prefix='/api/analytics')


@bp.route('/models', methods=['GET'])
def get_models():
    """Get top models with their metrics."""
    try:
        # Читаем данные из CSV
        # Получаем путь относительно корня веб-интерфейса
        web_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        csv_path = os.path.join(web_root, 'static', 'visualizations', 'top5_models.csv')
        
        if not os.path.exists(csv_path):
            return jsonify({'error': 'Data file not found'}), 404
        
        models = []
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                models.append({
                    'model': row['model'],
                    'embedding': row['embedding'],
                    'test_accuracy': float(row['test_accuracy']),
                    'test_f1_macro': float(row['test_f1_macro']),
                    'test_precision_macro': float(row['test_precision_macro']),
                    'test_recall_macro': float(row['test_recall_macro'])
                })
        
        return jsonify({
            'success': True,
            'models': models
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'Failed to load models data: {str(e)}'}), 500


@bp.route('/summary', methods=['GET'])
def get_summary():
    """Get summary statistics about models."""
    try:
        # Получаем путь относительно корня веб-интерфейса
        web_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        csv_path = os.path.join(web_root, 'static', 'visualizations', 'top5_models.csv')
        
        if not os.path.exists(csv_path):
            return jsonify({'error': 'Data file not found'}), 404
        
        models = []
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                models.append({
                    'model': row['model'],
                    'embedding': row['embedding'],
                    'test_accuracy': float(row['test_accuracy']),
                    'test_f1_macro': float(row['test_f1_macro']),
                    'test_precision_macro': float(row['test_precision_macro']),
                    'test_recall_macro': float(row['test_recall_macro'])
                })
        
        if not models:
            return jsonify({'error': 'No models data available'}), 404
        
        # Находим лучшую модель
        best_model = max(models, key=lambda x: x['test_accuracy'])
        
        # Средние метрики
        avg_accuracy = sum(m['test_accuracy'] for m in models) / len(models)
        avg_f1 = sum(m['test_f1_macro'] for m in models) / len(models)
        avg_precision = sum(m['test_precision_macro'] for m in models) / len(models)
        avg_recall = sum(m['test_recall_macro'] for m in models) / len(models)
        
        # Подсчет по типам моделей
        model_types = {}
        for m in models:
            model_type = m['model']
            if model_type not in model_types:
                model_types[model_type] = []
            model_types[model_type].append(m['test_accuracy'])
        
        # Подсчет по типам эмбеддингов
        embedding_types = {}
        for m in models:
            emb_type = m['embedding']
            if emb_type not in embedding_types:
                embedding_types[emb_type] = []
            embedding_types[emb_type].append(m['test_accuracy'])
        
        return jsonify({
            'success': True,
            'summary': {
                'best_model': {
                    'name': f"{best_model['model']} + {best_model['embedding']}",
                    'accuracy': best_model['test_accuracy'],
                    'f1': best_model['test_f1_macro'],
                    'precision': best_model['test_precision_macro'],
                    'recall': best_model['test_recall_macro']
                },
                'averages': {
                    'accuracy': avg_accuracy,
                    'f1': avg_f1,
                    'precision': avg_precision,
                    'recall': avg_recall
                },
                'total_models': len(models),
                'model_types': len(model_types),
                'embedding_types': len(embedding_types)
            }
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'Failed to load summary: {str(e)}'}), 500

