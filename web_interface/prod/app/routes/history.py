"""Classification history routes."""

from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from sqlalchemy import desc

from models import db, ClassificationHistory

bp = Blueprint('history', __name__, url_prefix='/api/history')


@bp.route('/', methods=['GET'])
@jwt_required()
def get_history():
    """Get user's classification history."""
    user_id = get_jwt_identity()
    
    # Pagination parameters
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    
    # Filter by label
    label_filter = request.args.get('label', None)
    
    # Build query
    query = ClassificationHistory.query.filter_by(user_id=user_id)
    
    if label_filter:
        query = query.filter_by(predicted_label=label_filter)
    
    # Order by timestamp descending
    query = query.order_by(desc(ClassificationHistory.timestamp))
    
    # Paginate
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)
    
    return jsonify({
        'history': [item.to_dict() for item in pagination.items],
        'total': pagination.total,
        'page': page,
        'per_page': per_page,
        'pages': pagination.pages
    }), 200


@bp.route('/<int:id>', methods=['GET'])
@jwt_required()
def get_history_item(id):
    """Get specific classification history item."""
    user_id = get_jwt_identity()
    
    item = ClassificationHistory.query.filter_by(id=id, user_id=user_id).first()
    
    if not item:
        return jsonify({'error': 'History item not found'}), 404
    
    return jsonify({'history': item.to_dict()}), 200


@bp.route('/<int:id>', methods=['DELETE'])
@jwt_required()
def delete_history_item(id):
    """Delete specific classification history item."""
    user_id = get_jwt_identity()
    
    item = ClassificationHistory.query.filter_by(id=id, user_id=user_id).first()
    
    if not item:
        return jsonify({'error': 'History item not found'}), 404
    
    db.session.delete(item)
    db.session.commit()
    
    return jsonify({'message': 'History item deleted successfully'}), 200


@bp.route('/stats', methods=['GET'])
@jwt_required()
def get_stats():
    """Get user's classification statistics."""
    user_id = get_jwt_identity()
    
    # Total classifications
    total = ClassificationHistory.query.filter_by(user_id=user_id).count()
    
    # Count by class
    from sqlalchemy import func
    class_counts = db.session.query(
        ClassificationHistory.predicted_label,
        func.count(ClassificationHistory.id)
    ).filter_by(user_id=user_id).group_by(
        ClassificationHistory.predicted_label
    ).all()
    
    # Average confidence
    avg_confidence = db.session.query(
        func.avg(ClassificationHistory.confidence)
    ).filter_by(user_id=user_id).scalar() or 0
    
    # Average processing time
    avg_time = db.session.query(
        func.avg(ClassificationHistory.processing_time)
    ).filter_by(user_id=user_id).scalar() or 0
    
    # Most used model
    top_model = db.session.query(
        ClassificationHistory.model_name,
        func.count(ClassificationHistory.id).label('count')
    ).filter_by(user_id=user_id)\
     .group_by(ClassificationHistory.model_name)\
     .order_by(desc('count'))\
     .first()
    
    best_model = top_model[0] if top_model else 'Logistic Regression + E5'
    
    # Recent activity (last 7 days)
    from datetime import datetime, timedelta
    week_ago = datetime.utcnow() - timedelta(days=7)
    recent = ClassificationHistory.query.filter(
        ClassificationHistory.user_id == user_id,
        ClassificationHistory.timestamp >= week_ago
    ).count()
    
    return jsonify({
        'total_classifications': total,
        'recent_classifications': recent,
        'average_confidence': round(avg_confidence * 100, 2),
        'avg_processing_time': round(avg_time, 2),
        'best_model': best_model,
        'model_accuracy': 92.7,  # Из тестирования модели
        'by_category': {label: count for label, count in class_counts}
    }), 200


@bp.route('/export', methods=['GET'])
@jwt_required()
def export_history():
    """Export classification history as CSV."""
    user_id = get_jwt_identity()
    
    history = ClassificationHistory.query.filter_by(user_id=user_id).order_by(
        desc(ClassificationHistory.timestamp)
    ).all()
    
    # Create CSV
    import csv
    from io import StringIO
    
    output = StringIO()
    writer = csv.writer(output)
    
    # Write header
    writer.writerow(['ID', 'Date', 'Text', 'Category', 'Confidence', 'Model'])
    
    # Write data
    for item in history:
        writer.writerow([
            item.id,
            item.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            item.text[:100] + '...' if len(item.text) > 100 else item.text,
            item.predicted_label,
            f'{item.confidence * 100:.2f}%',
            item.model_name
        ])
    
    output.seek(0)
    
    return output.getvalue(), 200, {
        'Content-Type': 'text/csv',
        'Content-Disposition': 'attachment; filename=classification_history.csv'
    }

