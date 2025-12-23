"""Classification history model."""

from datetime import datetime
from .database import db


class ClassificationHistory(db.Model):
    """Model to store classification history for users."""
    
    __tablename__ = 'classification_history'
    
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Input data
    text = db.Column(db.Text, nullable=False)
    text_length = db.Column(db.Integer)
    
    # Classification results
    predicted_class = db.Column(db.Integer, nullable=False)
    predicted_label = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    probabilities = db.Column(db.JSON)  # All class probabilities
    
    # LLM Analysis
    llm_analysis = db.Column(db.Text)
    llm_keywords = db.Column(db.JSON)
    
    # Model info
    model_name = db.Column(db.String(100), default='Logistic Regression + E5')
    embedding_type = db.Column(db.String(50), default='multilingual_e5')
    
    # Processing metrics
    processing_time = db.Column(db.Float)  # in seconds
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Additional metadata
    extra_metadata = db.Column(db.JSON)
    
    def to_dict(self):
        """Convert classification history to dictionary."""
        return {
            'id': self.id,
            'user_id': self.user_id,
            'text': self.text,
            'text_length': self.text_length,
            'predicted_class': self.predicted_class,
            'predicted_label': self.predicted_label,
            'confidence': self.confidence,
            'probabilities': self.probabilities,
            'llm_analysis': self.llm_analysis,
            'llm_keywords': self.llm_keywords,
            'model_name': self.model_name,
            'embedding_type': self.embedding_type,
            'processing_time': self.processing_time,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'metadata': self.extra_metadata
        }
    
    def __repr__(self):
        return f'<ClassificationHistory {self.id}: {self.predicted_label}>'

