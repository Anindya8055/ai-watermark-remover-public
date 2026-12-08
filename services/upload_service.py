"""Upload orchestration: validate incoming files, persist them safely,
and register their metadata so later /detect and /remove requests can
reference them by file_id.
"""
from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path

from werkzeug.datastructures import FileStorage

from config import Config
from models.schemas import UploadedFile
from utils.exceptions import FileTooLargeError, InvalidFileError
from utils.file_manager import build_storage_name, ensure_dir, human_readable_size, remove_dir
from utils.logger import get_logger
from utils.validators import validate_upload

logger = get_logger(__name__)

# file_id -> UploadedFile, guarded by _lock. In-process only; swap for
# Redis/SQLite before running multiple worker processes (see README).
_registry: dict[str, UploadedFile] = {}
_lock = threading.Lock()


def _register(uploaded: UploadedFile) -> None:
    with _lock:
        _registry[uploaded.file_id] = uploaded


def get_uploaded_file(file_id: str) -> UploadedFile | None:
    with _lock:
        return _registry.get(file_id)


def discard_uploaded_file(file_id: str) -> bool:
    with _lock:
        uploaded = _registry.pop(file_id, None)
    if uploaded is None:
        return False
    remove_dir(uploaded.storage_path.parent)
    return True


def prune_expired_uploads() -> int:
    from config import get_config

    ttl_seconds = get_config().FILE_RETENTION_MINUTES * 60
    cutoff = time.time() - ttl_seconds
    with _lock:
        expired_ids = [fid for fid, f in _registry.items() if f.created_at < cutoff]
        expired = [_registry.pop(fid) for fid in expired_ids]
    for uploaded in expired:
        remove_dir(uploaded.storage_path.parent)
    return len(expired)


def save_uploaded_file(file_storage: FileStorage, config: type[Config]) -> UploadedFile:
    """Validate and persist a single uploaded file. Raises AppError on failure."""
    data = file_storage.read()
    if len(data) > config.MAX_CONTENT_LENGTH:
        raise FileTooLargeError(
            f"'{file_storage.filename}' exceeds the maximum upload size "
            f"({config.MAX_UPLOAD_SIZE_MB} MB)."
        )

    validation = validate_upload(
        file_storage.filename or "unnamed",
        data,
        config.ALLOWED_INPUT_EXTENSIONS,
        config.MAX_IMAGE_PIXELS,
    )

    file_id = uuid.uuid4().hex
    file_dir = config.UPLOAD_FOLDER / file_id
    ensure_dir(file_dir)

    storage_name, ext = build_storage_name(file_storage.filename or "unnamed")
    storage_path = file_dir / storage_name
    storage_path.write_bytes(data)

    uploaded = UploadedFile(
        file_id=file_id,
        original_filename=file_storage.filename or "unnamed",
        storage_filename=storage_name,
        storage_path=storage_path,
        extension=ext,
        detected_format=validation.detected_format,
        size_bytes=len(data),
        width=validation.width,
        height=validation.height,
    )
    _register(uploaded)
    logger.info(
        "Uploaded file stored: %s id=%s (%s, %dx%d, %s)",
        uploaded.original_filename,
        uploaded.file_id,
        uploaded.detected_format,
        uploaded.width or 0,
        uploaded.height or 0,
        human_readable_size(uploaded.size_bytes),
    )
    return uploaded


def save_uploaded_files(files: list[FileStorage], config: type[Config]) -> list[dict]:
    """Validate and persist a batch of files. Each result reports success or a
    per-file error so one bad file doesn't fail the whole batch."""
    if not files:
        raise InvalidFileError("No files were uploaded.")
    if len(files) > config.MAX_FILES_PER_BATCH:
        raise FileTooLargeError(
            f"Too many files in one batch (max {config.MAX_FILES_PER_BATCH})."
        )

    results: list[dict] = []
    for file_storage in files:
        try:
            uploaded = save_uploaded_file(file_storage, config)
            results.append({"success": True, "file": uploaded})
        except Exception as exc:  # noqa: BLE001 - collected per-file, not re-raised
            from utils.exceptions import AppError

            message = exc.message if isinstance(exc, AppError) else "Upload failed."
            logger.warning("Upload failed for %s: %s", file_storage.filename, message)
            results.append({
                "success": False,
                "filename": file_storage.filename or "unnamed",
                "error": message,
            })

    return results
