"""Blueprint registration for the application."""
from __future__ import annotations

from flask import Flask


def register_blueprints(app: Flask) -> None:
    from routes.batch import batch_bp
    from routes.download import download_bp
    from routes.preview import preview_bp
    from routes.process import process_bp
    from routes.upload import upload_bp

    app.register_blueprint(upload_bp, url_prefix="/api")
    app.register_blueprint(preview_bp, url_prefix="/api")
    app.register_blueprint(process_bp, url_prefix="/api")
    app.register_blueprint(batch_bp, url_prefix="/api")
    app.register_blueprint(download_bp, url_prefix="/api")
