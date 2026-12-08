"""GET /download/<result_id> - download a single processed image.
GET /download-all?ids=<result_id>,<result_id>,... - download several as a ZIP.
"""
from __future__ import annotations

import io
import zipfile

from flask import Blueprint, request, send_file
from werkzeug.utils import secure_filename

from services.process_service import get_processed_result
from utils.exceptions import FileNotFoundInStoreError, InvalidFileError

download_bp = Blueprint("download", __name__)


@download_bp.get("/download/<result_id>")
def download(result_id: str):
    result = get_processed_result(result_id)
    if result is None or not result.storage_path.exists():
        raise FileNotFoundInStoreError("Result not found or has expired.")

    download_name = f"watermark-removed.{result.output_format}"
    return send_file(
        result.storage_path,
        as_attachment=True,
        download_name=download_name,
    )


@download_bp.get("/download-all")
def download_all():
    ids_param = request.args.get("ids", "")
    result_ids = [rid.strip() for rid in ids_param.split(",") if rid.strip()]
    if not result_ids:
        raise InvalidFileError("At least one result id is required (?ids=a,b,c).")

    buffer = io.BytesIO()
    used_names: set[str] = set()
    included = 0

    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for result_id in result_ids:
            result = get_processed_result(result_id)
            if result is None or not result.storage_path.exists():
                continue

            # secure_filename strips path separators/traversal sequences so a
            # crafted original filename can't escape the ZIP's flat namespace
            # (zip-slip) when a user later extracts the archive.
            safe_original = secure_filename(result.original_filename) or "image"
            base = safe_original.rsplit(".", 1)[0] or "image"
            name = f"{base}-no-watermark.{result.output_format}"
            suffix = 1
            while name in used_names:
                name = f"{base}-no-watermark-{suffix}.{result.output_format}"
                suffix += 1
            used_names.add(name)

            zf.write(result.storage_path, arcname=name)
            included += 1

    if included == 0:
        raise FileNotFoundInStoreError("None of the requested results were found or they have expired.")

    buffer.seek(0)
    return send_file(
        buffer,
        mimetype="application/zip",
        as_attachment=True,
        download_name="watermark-removed-images.zip",
    )
