"""Database models for NewsRank Web Interface."""

from .database import db
from .user import User
from .classification_history import ClassificationHistory

__all__ = ['db', 'User', 'ClassificationHistory']

