"""Gunicorn production server config.

IMPORTANT: upload_service and process_service track state (uploaded files,
processed results) in in-process memory. That state is NOT shared across
worker processes, so running with workers > 1 will cause /api/preview,
/api/remove, and /api/download to intermittently 404 depending on which
worker handled the preceding /api/upload. Scale concurrency via threads,
not workers, until that state is moved to Redis/SQLite. See README.md.
"""
import os

bind = f"0.0.0.0:{os.environ.get('PORT', '8000')}"
workers = int(os.environ.get("GUNICORN_WORKERS", "1"))
threads = int(os.environ.get("GUNICORN_THREADS", "4"))
timeout = int(os.environ.get("GUNICORN_TIMEOUT", "120"))
worker_class = "gthread"
accesslog = "-"
errorlog = "-"
