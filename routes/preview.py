"""GET /preview/<file_id> - serve an uploaded image for inline preview.
GET /preview/result/<result_id> - serve a processed (watermark-removed) image.
"""
from __future__ import annotations

from flask import Blueprint, send_file

from services.process_service import get_processed_result
from services.upload_service import get_uploaded_file
from utils.exceptions import FileNotFoundInStoreError

preview_bp = Blueprint("preview", __name__)

_MIME_BY_FORMAT = {
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "bmp": "image/bmp",
    "tiff": "image/tiff",
}


@preview_bp.get("/preview/result/<result_id>")
def preview_result(result_id: str):
    result = get_processed_result(result_id)
    if result is None or not result.storage_path.exists():
        raise FileNotFoundInStoreError("Result not found or has expired.")

    mimetype = _MIME_BY_FORMAT.get(result.output_format, "application/octet-stream")
    return send_file(result.storage_path, mimetype=mimetype, as_attachment=False, max_age=300)


@preview_bp.get("/preview/<file_id>")
def preview(file_id: str):
    uploaded = get_uploaded_file(file_id)
    if uploaded is None or not uploaded.storage_path.exists():
        raise FileNotFoundInStoreError("File not found or has expired.")

    mimetype = _MIME_BY_FORMAT.get(uploaded.detected_format, "application/octet-stream")
    return send_file(
        uploaded.storage_path,
        mimetype=mimetype,
        as_attachment=False,
        max_age=300,
    )
