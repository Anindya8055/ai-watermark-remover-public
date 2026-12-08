"""Custom exception hierarchy for user-facing, safe error handling.

Every exception carries an HTTP status code and a message safe to show
directly to end users. Route handlers let AppError propagate to the
app-level error handler and never leak raw tracebacks to the client.
"""
from __future__ import annotations


class AppError(Exception):
    """Base class for all application errors safe to surface to users."""

    status_code: int = 400

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code

    def to_dict(self) -> dict[str, str]:
        return {"error": self.message}


class InvalidFileError(AppError):
    """Raised when an uploaded file fails validation (extension/MIME/content)."""

    status_code = 400


class FileTooLargeError(AppError):
    """Raised when an uploaded file (or batch) exceeds configured size limits."""

    status_code = 413


class CorruptFileError(AppError):
    """Raised when a file cannot be decoded/parsed by the imaging engine."""

    status_code = 422


class EmptyFileError(AppError):
    """Raised when an uploaded file has zero bytes."""

    status_code = 400


class FileNotFoundInStoreError(AppError):
    """Raised when a file_id does not exist or has expired from the registry."""

    status_code = 404


class StorageError(AppError):
    """Raised on filesystem/permission failures during storage operations."""

    status_code = 500


class ProcessingError(AppError):
    """Raised when AI detection/removal fails for a reason not otherwise classified."""

    status_code = 500
