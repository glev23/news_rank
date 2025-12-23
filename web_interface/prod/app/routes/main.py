"""Main routes for serving HTML pages."""

from flask import Blueprint, render_template, send_from_directory
import os

bp = Blueprint('main', __name__)


@bp.route('/')
def index():
    """Serve the main login page."""
    return render_template('index.html')


@bp.route('/index.html')
def index_html():
    """Redirect /index.html to /."""
    from flask import redirect, url_for
    return redirect(url_for('main.index'))


@bp.route('/login')
def login_page():
    """Serve the login page."""
    return render_template('index.html')


@bp.route('/register')
def register_page():
    """Serve the registration page."""
    return render_template('register.html')


@bp.route('/reset')
def reset_page():
    """Serve the password reset page."""
    return render_template('reset.html')


@bp.route('/dashboard')
def dashboard():
    """Serve the dashboard page."""
    return render_template('dashboard.html')


@bp.route('/results')
def results():
    """Serve the results page."""
    return render_template('results.html')


@bp.route('/history')
def history():
    """Serve the history page."""
    return render_template('history.html')


@bp.route('/analytics')
def analytics():
    """Serve the analytics page."""
    return render_template('analytics.html')


@bp.route('/about')
def about():
    """Serve the about page."""
    return render_template('about.html')


@bp.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files."""
    return send_from_directory('static', filename)


@bp.route('/favicon.ico')
def favicon():
    """Serve favicon or return 204."""
    from flask import current_app
    import os
    try:
        # Try to serve favicon from static folder
        static_folder = current_app.static_folder
        favicon_path = os.path.join(static_folder, 'favicon.ico')
        if os.path.exists(favicon_path):
            return send_from_directory(static_folder, 'favicon.ico', mimetype='image/vnd.microsoft.icon')
        else:
            # Return 204 No Content if favicon doesn't exist
            return '', 204
    except:
        # Return 204 No Content if favicon doesn't exist
        return '', 204

