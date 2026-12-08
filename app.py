"""Application factory for the AI Watermark Remover tool."""
from __future__ import annotations

from datetime import datetime

from apscheduler.schedulers.background import BackgroundScheduler
from flask import Flask, jsonify, render_template
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_wtf import CSRFProtect
from werkzeug.middleware.proxy_fix import ProxyFix

from config import get_config
from routes import register_blueprints
from utils.exceptions import AppError
from utils.logger import configure_logging, get_logger

csrf = CSRFProtect()
limiter = Limiter(key_func=get_remote_address)
_scheduler: BackgroundScheduler | None = None


def create_app() -> Flask:
    config = get_config()
    config.ensure_storage_dirs()
    configure_logging(config.LOG_FOLDER)
    logger = get_logger(__name__)

    app = Flask(__name__)
    app.config.from_object(config)

    if config.TRUST_PROXY:
        # Behind nginx/Apache: trust one hop of X-Forwarded-* so url_for(),
        # request.scheme, and sub-path mounting (X-Forwarded-Prefix) work correctly.
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)

    csrf.init_app(app)
    limiter.init_app(app)
    if config.CORS_ALLOWED_ORIGINS:
        CORS(app, resources={r"/api/*": {"origins": config.CORS_ALLOWED_ORIGINS}})

    register_blueprints(app)
    _apply_rate_limits(app, config)
    _register_error_handlers(app)
    _register_security_headers(app)
    _start_scheduler(config)

    @app.context_processor
    def inject_globals():
        return {"current_year": datetime.now().year}

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/robots.txt")
    def robots_txt():
        body = (
            "User-agent: *\n"
            "Allow: /\n"
            "Disallow: /api/\n"
            f"Sitemap: {config.SITE_URL}{config.TOOL_PATH}/sitemap.xml\n"
        )
        return app.response_class(body, mimetype="text/plain")

    @app.get("/sitemap.xml")
    def sitemap_xml():
        page_url = f"{config.SITE_URL}{config.TOOL_PATH}/"
        body = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            "  <url>\n"
            f"    <loc>{page_url}</loc>\n"
            "    <changefreq>weekly</changefreq>\n"
            "    <priority>1.0</priority>\n"
            "  </url>\n"
            "</urlset>\n"
        )
        return app.response_class(body, mimetype="application/xml")

    logger.info("Application initialized in %s mode", "debug" if app.debug else "production")
    return app


def _start_scheduler(config) -> None:
    """Start the background retention-cleanup scheduler exactly once per process."""
    global _scheduler
    if _scheduler is not None:
        return

    from utils.cleanup import run_cleanup

    _scheduler = BackgroundScheduler(daemon=True)
    _scheduler.add_job(run_cleanup, "interval", minutes=config.CLEANUP_INTERVAL_MINUTES)
    _scheduler.start()


def _apply_rate_limits(app: Flask, config) -> None:
    upload_view = app.view_functions.get("upload.upload_files")
    if upload_view:
        limiter.limit(config.RATE_LIMIT_UPLOAD)(upload_view)

    # Detection/removal are CPU-bound; cap more tightly than plain uploads.
    for endpoint in ("process.detect", "process.remove", "batch.process_batch", "download.download_all"):
        view = app.view_functions.get(endpoint)
        if view:
            limiter.limit(config.RATE_LIMIT_PROCESS)(view)


def _register_security_headers(app: Flask) -> None:
    @app.after_request
    def add_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
        )
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'self' "
            "https://fastclippingpath.com https://www.fastclippingpath.com",
        )
        # Only meaningful (and only sent) once the site is actually served over HTTPS.
        if not app.debug:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response


def _register_error_handlers(app: Flask) -> None:
    logger = get_logger("errors")

    @app.errorhandler(AppError)
    def handle_app_error(exc: AppError):
        if exc.status_code >= 500:
            logger.error("Unhandled AppError: %s", exc.message)
        return jsonify(exc.to_dict()), exc.status_code

    # JSON error handlers for now (this tool is API-driven from Phase 2 onward).
    # Friendly HTML error pages are added in Phase 5.
    @app.errorhandler(413)
    def handle_too_large(_exc):
        return {"error": "The uploaded file(s) exceed the maximum allowed size."}, 413

    @app.errorhandler(404)
    def handle_not_found(_exc):
        return {"error": "The requested resource was not found."}, 404

    @app.errorhandler(500)
    def handle_server_error(_exc):
        return {"error": "An unexpected server error occurred."}, 500


if __name__ == "__main__":
    import os

    application = create_app()
    port = int(os.environ.get("PORT", "5050"))
    application.run(host="127.0.0.1", port=port, debug=application.debug, use_reloader=True)
