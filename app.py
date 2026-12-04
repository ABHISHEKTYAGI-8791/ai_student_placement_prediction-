"""
AI-Based Student Placement Prediction and Career Recommendation System
Flask application factory.

Run locally:   python app.py        ->  http://127.0.0.1:5000
"""
import logging
import os

from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
from werkzeug.middleware.proxy_fix import ProxyFix

from config import Config
from extensions import db
from ml import paths, predict
from utils import csrf, formatters
from utils.icons import icon
from utils.auth import current_user

CHARTJS_CDN = "https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"
CHARTJS_LOCAL = "js/vendor/chart.umd.min.js"      # optional offline copy (see README)


def create_app(config_overrides=None):
    app = Flask(__name__, instance_path=str(paths.INSTANCE_DIR))
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)
    app.config.from_object(Config)
    if config_overrides:
        app.config.update(config_overrides)

    for folder in (paths.INSTANCE_DIR, paths.UPLOAD_DIR, paths.MODEL_DIR):
        os.makedirs(folder, exist_ok=True)
    logging.basicConfig(level=logging.INFO)

    db.init_app(app)
    formatters.register(app)
    app.jinja_env.globals["icon"] = icon

    # ---- blueprints
    from routes.admin import admin_bp
    from routes.auth import auth_bp
    from routes.chatbot import chatbot_bp
    from routes.main import main_bp
    from routes.prediction import prediction_bp
    from routes.student import student_bp
    for bp in (main_bp, auth_bp, student_bp, prediction_bp, admin_bp, chatbot_bp):
        app.register_blueprint(bp)

    # ---- request hooks
    app.before_request(csrf.protect)

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        if request.endpoint != "static" and "user_id" in session:
            response.headers["Cache-Control"] = "no-store"      # do not show private pages via the Back button after logout
        return response

    @app.context_processor
    def inject_globals():
        chart_local = (paths.BASE_DIR / "static" / CHARTJS_LOCAL).exists()
        return {
            "csrf_token": csrf.get_token,
            "current_user": current_user(),
            "app_name": app.config["APP_NAME"],
            "app_short_name": app.config["APP_SHORT_NAME"],
            "chartjs_src": url_for("static", filename=CHARTJS_LOCAL) if chart_local else CHARTJS_CDN,
            "model_ready": predict.is_ready(),
        }

    # ---- error handlers (friendly pages instead of stack traces)
    def render_error(code, title, message):
        if request.path.startswith("/api/"):
            return jsonify({"error": message}), code
        return render_template("error.html", code=code, title=title, message=message), code

    @app.errorhandler(403)
    def forbidden(_e):
        return render_error(403, "Access denied", "You do not have permission to open this page.")

    @app.errorhandler(404)
    def not_found(_e):
        return render_error(404, "Page not found", "The page or record you are looking for does not exist.")

    @app.errorhandler(405)
    def not_allowed(_e):
        return render_error(405, "Method not allowed", "This URL does not support that action.")

    @app.errorhandler(413)
    def too_large(_e):
        limit = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        if request.path.startswith("/admin/datasets"):
            flash(f"The file is too large. The maximum upload size is {limit} MB.", "danger")
            return redirect(url_for("admin.datasets"))
        return render_error(413, "File too large", f"The upload exceeds the {limit} MB limit.")

    @app.errorhandler(500)
    def server_error(_e):
        db.session.rollback()
        return render_error(500, "Something went wrong", "An unexpected error occurred. Your data is safe - please try again.")

    # ---- database, model and demo data
    with app.app_context():
        from services.bootstrap import init_app_data
        init_app_data(app)

    return app


app = create_app()

if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    port = int(os.environ.get("PORT", 5000))
    host = os.environ.get("HOST") or ("0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    print(f"\n  PlacementAI is running at  http://{host}:{port}\n")
    # threaded=True so a slow AI Career Assistant reply (which can take tens of seconds) does not
    # block other pages/users from being served while it's in flight.
    app.run(host=host, port=port, debug=debug, use_reloader=False, threaded=True)
