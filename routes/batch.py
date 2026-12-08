"""POST /batch - auto-detect and remove watermarks from multiple uploaded
images in one request. Each file is processed independently so one failure
(e.g. no watermark detected) doesn't abort the rest of the batch.
"""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from config import get_config
from services.process_service import run_detection, run_removal
from utils.exceptions import AppError, InvalidFileError
from utils.logger import get_logger

batch_bp = Blueprint("batch", __name__)
logger = get_logger(__name__)


@batch_bp.post("/batch")
def process_batch():
    payload = request.get_json(silent=True) or {}
    file_ids = payload.get("file_ids")
    output_format = payload.get("output_format")

    if not file_ids or not isinstance(file_ids, list):
        raise InvalidFileError("file_ids (a non-empty list) is required.")

    config = get_config()
    if len(file_ids) > config.MAX_FILES_PER_BATCH:
        raise InvalidFileError(f"Too many files in one batch (max {config.MAX_FILES_PER_BATCH}).")

    results = []
    for file_id in file_ids:
        try:
            detection = run_detection(file_id)
            if not detection.found:
                results.append({
                    "file_id": file_id,
                    "success": False,
                    "error": "No watermark detected automatically. Open this image in the editor to select it manually.",
                })
                continue

            result = run_removal(file_id, detection.mask, config, output_format)
            results.append({
                "file_id": file_id,
                "success": True,
                "result_id": result.result_id,
                "filename": result.original_filename,
                "format": result.output_format,
                "width": result.width,
                "height": result.height,
                "size_bytes": result.size_bytes,
                "processing_ms": result.processing_ms,
                "preview_url": f"/api/preview/result/{result.result_id}",
                "download_url": f"/api/download/{result.result_id}",
            })
        except AppError as exc:
            logger.warning("Batch item failed for %s: %s", file_id, exc.message)
            results.append({"file_id": file_id, "success": False, "error": exc.message})
        except Exception:  # noqa: BLE001
            logger.exception("Unexpected batch failure for %s", file_id)
            results.append({
                "file_id": file_id,
                "success": False,
                "error": "Watermark removal failed for this image.",
            })

    return jsonify({"results": results}), 200
