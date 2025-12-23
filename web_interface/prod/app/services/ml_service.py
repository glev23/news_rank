"""Machine Learning service for text classification."""

import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import os


class MLService:
    """Service for text classification using ML model."""
    
    def __init__(self):
        """Initialize ML service."""
        self.model = None
        self.embeddings_model = None
        self.class_labels = {
            0: 'World',
            1: 'Sports',
            2: 'Business',
            3: 'Sci/Tech'
        }
        self.load_models()
    
    def load_models(self):
        """Load classification model and embeddings model."""
        # Load classification model
        model_path = os.getenv('MODEL_PATH', 'models/saved/logistic_regression_multilingual_e5.pkl')
        
        # Если путь относительный, делаем его абсолютным относительно корня проекта
        if not os.path.isabs(model_path):
            # Получаем корень проекта (web_interface/prod)
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            model_path = os.path.join(project_root, model_path)
        
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"✅ Loaded classification model from {model_path}")
        else:
            print(f"⚠️ Model not found at {model_path}")
            print(f"   Current working directory: {os.getcwd()}")
            print(f"   Project root: {os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}")
        
        # Load embeddings model
        embeddings_model_name = os.getenv('EMBEDDINGS_MODEL', 'intfloat/multilingual-e5-large')
        
        try:
            self.embeddings_model = SentenceTransformer(embeddings_model_name)
            print(f"✅ Loaded embeddings model: {embeddings_model_name}")
        except Exception as e:
            print(f"⚠️ Failed to load embeddings model: {e}")
    
    def get_embedding(self, text):
        """Get text embedding using sentence transformers."""
        if not self.embeddings_model:
            raise RuntimeError("Embeddings model not loaded")
        
        # Add prefix for E5 models
        text_with_prefix = f"query: {text}"
        
        # Get embedding
        embedding = self.embeddings_model.encode(
            text_with_prefix,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        
        return embedding
    
    def classify(self, text):
        """Classify news text."""
        if not self.model:
            raise RuntimeError("Classification model not loaded")
        
        # Get embedding
        embedding = self.get_embedding(text)
        
        # Reshape for prediction
        embedding = embedding.reshape(1, -1)
        
        # Predict
        prediction = self.model.predict(embedding)[0]
        probabilities = self.model.predict_proba(embedding)[0]
        
        # Get label
        predicted_label = self.class_labels[prediction]
        confidence = probabilities[prediction]
        
        # Format probabilities (use class index as key for frontend)
        probabilities_dict = {
            i: float(prob)
            for i, prob in enumerate(probabilities)
        }
        
        return {
            'predicted_class': int(prediction),
            'predicted_label': predicted_label,
            'confidence': float(confidence),
            'probabilities': probabilities_dict
        }
    
    def classify_batch(self, texts):
        """Classify multiple texts."""
        results = []
        
        for text in texts:
            try:
                result = self.classify(text)
                results.append(result)
            except Exception as e:
                results.append({'error': str(e)})
        
        return results
    
    def rank_by_category(self, texts, category_id):
        """
        Rank texts by relevance to a specific category.
        Uses the probability of the selected category as the ranking score.
        
        Args:
            texts: List of text strings to rank
            category_id: Category ID (0-3) to rank by
            
        Returns:
            List of dictionaries with text, score, and classification info, sorted by score (descending)
        """
        if not self.model:
            raise RuntimeError("Classification model not loaded")
        
        if category_id not in [0, 1, 2, 3]:
            raise ValueError(f"Invalid category_id: {category_id}. Must be 0-3")
        
        # Get embeddings for all texts
        embeddings = []
        for text in texts:
            embedding = self.get_embedding(text)
            embeddings.append(embedding)
        
        # Convert to numpy array
        embeddings = np.array(embeddings)
        
        # Get probabilities for all texts at once
        probabilities = self.model.predict_proba(embeddings)
        
        # Get scores (probability of the selected category)
        scores = probabilities[:, category_id]
        
        # Create results with text, score, and classification info
        results = []
        for i, text in enumerate(texts):
            pred_class = np.argmax(probabilities[i])
            results.append({
                'text': text,
                'score': float(scores[i]),
                'category_probability': float(scores[i]),
                'predicted_class': int(pred_class),
                'predicted_label': self.class_labels[pred_class],
                'confidence': float(probabilities[i][pred_class]),
                'probabilities': {
                    j: float(prob) for j, prob in enumerate(probabilities[i])
                }
            })
        
        # Sort by score (descending - highest score first)
        results.sort(key=lambda x: x['score'], reverse=True)
        
        return results

