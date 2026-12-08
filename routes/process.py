"""POST /detect - AI watermark detection. POST /remove - inpaint a mask."""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from ai.preprocessing import decode_mask_data_url
from config import get_config
from services.process_service import detection_to_response, run_detection, run_removal
from services.upload_service import get_uploaded_file
from utils.exceptions import FileNotFoundInStoreError, InvalidFileError

process_bp = Blueprint("process", __name__)


@process_bp.post("/detect")
def detect():
    payload = request.get_json(silent=True) or {}
    file_id = payload.get("file_id")
    if not file_id:
        raise InvalidFileError("file_id is required.")

    result = run_detection(file_id)
    return jsonify(detection_to_response(file_id, result)), 200


@process_bp.post("/remove")
def remove():
    payload = request.get_json(silent=True) or {}
    file_id = payload.get("file_id")
    mask_data_url = payload.get("mask")
    output_format = payload.get("output_format")

    if not file_id:
        raise InvalidFileError("file_id is required.")
    if not mask_data_url:
        raise InvalidFileError("A mask is required. Auto-detect or select a region first.")

    uploaded = get_uploaded_file(file_id)
    if uploaded is None:
        raise FileNotFoundInStoreError("Uploaded file not found or has expired.")

    mask = decode_mask_data_url(mask_data_url, (uploaded.height, uploaded.width))
    config = get_config()
    result = run_removal(file_id, mask, config, output_format)

    return jsonify({
        "result_id": result.result_id,
        "file_id": file_id,
        "filename": result.original_filename,
        "format": result.output_format,
        "width": result.width,
        "height": result.height,
        "size_bytes": result.size_bytes,
        "processing_ms": result.processing_ms,
        "backend": result.backend,
        "preview_url": f"/api/preview/result/{result.result_id}",
        "download_url": f"/api/download/{result.result_id}",
    }), 201
