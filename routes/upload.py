"""POST /upload - accept one or more images, validate, and persist them.
DELETE /upload/<file_id> - discard a previously uploaded file.
"""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from config import get_config
from services.upload_service import discard_uploaded_file, save_uploaded_files
from utils.exceptions import FileNotFoundInStoreError

upload_bp = Blueprint("upload", __name__)


@upload_bp.post("/upload")
def upload_files():
    files = request.files.getlist("files")
    results = save_uploaded_files(files, get_config())

    response = []
    for result in results:
        if result["success"]:
            f = result["file"]
            response.append({
                "success": True,
                "file_id": f.file_id,
                "filename": f.original_filename,
                "extension": f.extension,
                "format": f.detected_format,
                "size_bytes": f.size_bytes,
                "width": f.width,
                "height": f.height,
                "preview_url": f"/api/preview/{f.file_id}",
            })
        else:
            response.append({
                "success": False,
                "filename": result["filename"],
                "error": result["error"],
            })

    return jsonify({"files": response}), 201


@upload_bp.delete("/upload/<file_id>")
def delete_upload(file_id: str):
    removed = discard_uploaded_file(file_id)
    if not removed:
        raise FileNotFoundInStoreError("File not found or already removed.")
    return jsonify({"success": True}), 200
