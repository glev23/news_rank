"""Classification routes."""

from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
import time

from models import db, ClassificationHistory

bp = Blueprint('classifier', __name__, url_prefix='/api/classify')

# Lazy initialization of services (to avoid loading models on import)
_ml_service = None
_llm_service = None

def get_ml_service():
    """Get or create ML service instance."""
    global _ml_service
    if _ml_service is None:
        from app.services.ml_service import MLService
        _ml_service = MLService()
    return _ml_service

def get_llm_service():
    """Get or create LLM service instance."""
    global _llm_service
    if _llm_service is None:
        from app.services.llm_service import LLMService
        _llm_service = LLMService()
    return _llm_service


@bp.route('/predict', methods=['POST'])
@jwt_required()
def predict():
    """Classify news text."""
    user_id = get_jwt_identity()
    data = request.get_json()
    
    print(f"📥 Received data: {data}")  # Debug
    
    if 'text' not in data or not data['text'].strip():
        return jsonify({'error': 'Text is required'}), 400
    
    text = data['text'].strip()
    
    # Start timer
    start_time = time.time()
    
    try:
        # Determine which model to use FIRST
        model_type = data.get('model', 'logreg_e5')
        print(f"🔍 Received model type: '{model_type}' (type: {type(model_type)})")  # Debug
        
        if model_type == 'llm':
            print("🤖 Using LLM (GigaChat) for classification")  # Debug
            # Use LLM for classification - don't load ML service
            llm_service = get_llm_service()
            result = llm_service.classify(text)
            model_name = 'Gemma 12B'
            embedding_type = 'llm'
            
            # Check if text is news
            is_news = result.get('is_news', True)
            print(f"🔍 is_news: {is_news}, result keys: {list(result.keys())}")  # Debug
            if not is_news:
                # Text is not news - return special response
                message = result.get('analysis', result.get('reason', 'Текст не является новостной статьей'))
                print(f"⚠️ Text is not news: {message}")  # Debug
                response_data = {
                    'success': False,
                    'error': 'not_news',
                    'message': message,
                    'is_news': False
                }
                print(f"📤 Sending response: {response_data}")  # Debug
                return jsonify(response_data), 200
            
            llm_analysis = result.get('analysis', result.get('reason', ''))
            llm_keywords = result.get('keywords', [])
        else:
            print("📊 Using ML model (LogReg + E5) for classification")  # Debug
            # Use ML model for classification
            ml_service = get_ml_service()
            result = ml_service.classify(text)
            model_name = 'Logistic Regression + E5'
            embedding_type = 'multilingual_e5'
            
            # LLM analysis is NOT used for ML model - only for LLM model
            llm_analysis = None
            llm_keywords = None
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Check if result is valid (predicted_class should be >= 0 for news)
        if result.get('predicted_class', -1) < 0:
            # This shouldn't happen if we handled is_news above, but just in case
            return jsonify({
                'success': False,
                'error': 'not_news',
                'message': result.get('analysis', 'Текст не является новостной статьей'),
                'is_news': False
            }), 200
        
        # Save to history
        history = ClassificationHistory(
            user_id=user_id,
            text=text,
            text_length=len(text),
            predicted_class=result['predicted_class'],
            predicted_label=result['predicted_label'],
            confidence=result['confidence'],
            probabilities=result['probabilities'],
            llm_analysis=llm_analysis,
            llm_keywords=llm_keywords,
            model_name=model_name,
            embedding_type=embedding_type,
            processing_time=processing_time
        )
        
        db.session.add(history)
        db.session.commit()
        
        # Return result
        return jsonify({
            'success': True,
            'result': {
                'id': history.id,
                'predicted_class': result['predicted_class'],
                'predicted_label': result['predicted_label'],
                'confidence': result['confidence'],
                'probabilities': result['probabilities'],
                'llm_analysis': llm_analysis,
                'llm_keywords': llm_keywords,
                'processing_time': processing_time,
                'model_name': model_name
            }
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'Classification failed: {str(e)}'}), 500


@bp.route('/batch', methods=['POST'])
@jwt_required()
def batch_predict():
    """Classify multiple texts at once."""
    user_id = get_jwt_identity()
    data = request.get_json()
    
    if 'texts' not in data or not isinstance(data['texts'], list):
        return jsonify({'error': 'Texts array is required'}), 400
    
    if len(data['texts']) > 50:
        return jsonify({'error': 'Maximum 50 texts per batch'}), 400
    
    ml_service = get_ml_service()
    results = []
    
    for text in data['texts']:
        if not text or not text.strip():
            continue
            
        try:
            result = ml_service.classify(text.strip())
            
            # Save to history
            history = ClassificationHistory(
                user_id=user_id,
                text=text.strip(),
                text_length=len(text.strip()),
                predicted_class=result['predicted_class'],
                predicted_label=result['predicted_label'],
                confidence=result['confidence'],
                probabilities=result['probabilities'],
                model_name='Logistic Regression + E5',
                embedding_type='multilingual_e5'
            )
            
            db.session.add(history)
            results.append(result)
            
        except Exception as e:
            results.append({'error': str(e)})
    
    db.session.commit()
    
    return jsonify({
        'success': True,
        'results': results,
        'total': len(results)
    }), 200


@bp.route('/rank', methods=['POST'])
@jwt_required()
def rank():
    """Rank news texts by relevance to a specific category."""
    user_id = get_jwt_identity()
    data = request.get_json()
    
    if 'texts' not in data or not isinstance(data['texts'], list):
        return jsonify({'error': 'Texts array is required'}), 400
    
    if 'category' not in data:
        return jsonify({'error': 'Category is required'}), 400
    
    if len(data['texts']) < 2:
        return jsonify({'error': 'At least 2 texts required for ranking'}), 400
    
    if len(data['texts']) > 50:
        return jsonify({'error': 'Maximum 50 texts per ranking'}), 400
    
    category = int(data['category'])
    category_labels = {0: 'World', 1: 'Sports', 2: 'Business', 3: 'Sci/Tech'}
    
    if category not in category_labels:
        return jsonify({'error': 'Invalid category'}), 400
    
    start_time = time.time()
    
    try:
        ml_service = get_ml_service()
        
        # Классифицируем все тексты
        results = []
        for text in data['texts']:
            if not text or not text.strip():
                continue
            
            result = ml_service.classify(text.strip())
            
            # Берем вероятность выбранной категории для ранжирования
            # probabilities - это dict с ключами как числа (0, 1, 2, 3)
            category_prob = result['probabilities'].get(category, 0.0)
            
            results.append({
                'text': text.strip(),
                'predicted_class': result['predicted_class'],
                'predicted_label': result['predicted_label'],
                'category_probability': category_prob,
                'confidence': result['confidence'],
                'probabilities': result['probabilities']
            })
        
        # Сортируем по вероятности выбранной категории (по убыванию)
        results.sort(key=lambda x: x['category_probability'], reverse=True)
        
        # Сохраняем в историю
        for idx, result in enumerate(results):
            history = ClassificationHistory(
                user_id=user_id,
                text=result['text'],
                text_length=len(result['text']),
                predicted_class=result['predicted_class'],
                predicted_label=result['predicted_label'],
                confidence=result['confidence'],
                probabilities=result['probabilities'],
                model_name='Logistic Regression + E5',
                embedding_type='multilingual_e5',
                processing_time=0.0,
                extra_metadata={
                    'ranking_mode': True,
                    'target_category': category,
                    'target_category_label': category_labels[category],
                    'rank': idx + 1,
                    'category_probability': result['category_probability']
                }
            )
            db.session.add(history)
        
        db.session.commit()
        
        processing_time = time.time() - start_time
        
        return jsonify({
            'success': True,
            'result': {
                'category': category,
                'category_label': category_labels[category],
                'ranked_texts': results,
                'total': len(results),
                'processing_time': processing_time,
                'model_name': 'Logistic Regression + E5'
            }
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'Ranking failed: {str(e)}'}), 500


@bp.route('/models', methods=['GET'])
def get_models():
    """Get available models information."""
    return jsonify({
        'models': [
            {
                'name': 'Logistic Regression + E5',
                'description': 'Logistic Regression classifier with Multilingual E5 embeddings',
                'accuracy': 92.14,
                'f1_score': 92.13,
                'is_default': True
            }
        ],
        'llm': {
            'name': 'Gemma 12B',
            'description': 'Advanced language model for text analysis',
            'capabilities': ['text_analysis', 'keyword_extraction', 'summarization']
        }
    }), 200

