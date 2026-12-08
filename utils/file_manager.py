"""Filesystem helpers: safe naming, path scoping, and size utilities."""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from werkzeug.utils import secure_filename

from utils.exceptions import StorageError


def get_extension(filename: str) -> str:
    """Return the lowercase extension without the leading dot, or "" if none."""
    return Path(filename).suffix.lower().lstrip(".")


def build_storage_name(original_filename: str) -> tuple[str, str]:
    """Generate a UUID-based storage filename, preserving the original extension.

    Returns (storage_filename, extension).
    """
    ext = get_extension(original_filename)
    storage_name = f"{uuid.uuid4().hex}.{ext}" if ext else uuid.uuid4().hex
    return storage_name, ext


def safe_join(base_dir: Path, filename: str) -> Path:
    """Join filename to base_dir, guaranteeing the result stays within base_dir.

    Prevents directory traversal via crafted filenames (e.g. "../../etc/passwd").
    """
    candidate = (base_dir / secure_filename(filename)).resolve()
    base_resolved = base_dir.resolve()
    if base_resolved not in candidate.parents and candidate != base_resolved:
        raise StorageError("Invalid file path.")
    return candidate


def human_readable_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def ensure_dir(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StorageError("Unable to prepare storage directory.") from exc


def remove_file(path: Path) -> None:
    """Best-effort file removal; never raises on missing files."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def remove_dir(path: Path) -> None:
    """Best-effort recursive directory removal; never raises on missing dirs."""
    shutil.rmtree(path, ignore_errors=True)
