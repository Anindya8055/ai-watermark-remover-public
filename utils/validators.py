"""Upload validation: extension, content-sniffing, size and integrity checks.

Deliberately avoids a hard dependency on python-magic (inconsistent install
story on Windows) and instead sniffs known magic byte signatures directly,
then confirms decodability via Pillow. This gives content-based validation
without trusting the client-supplied extension or MIME type.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

from utils.exceptions import CorruptFileError, EmptyFileError, InvalidFileError
from utils.file_manager import get_extension

# Signature -> canonical format name. Checked in order against the file header.
_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"BM", "bmp"),
    (b"RIFF", "webp"),  # further disambiguated below (RIFF....WEBP)
    (b"II*\x00", "tiff"),
    (b"MM\x00*", "tiff"),
)

_EXTENSION_TO_FORMAT = {
    "jpg": "jpeg",
    "jpeg": "jpeg",
    "png": "png",
    "webp": "webp",
    "bmp": "bmp",
    "tiff": "tiff",
    "tif": "tiff",
}


@dataclass(frozen=True)
class ValidationResult:
    detected_format: str
    extension: str
    width: int
    height: int


def _sniff_format(header: bytes) -> str | None:
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "webp"
    for signature, fmt in _SIGNATURES:
        if header.startswith(signature):
            return fmt
    return None


def validate_upload(filename: str, data: bytes, allowed_extensions: frozenset[str],
                     max_pixels: int) -> ValidationResult:
    """Validate an uploaded image's extension, content signature, and integrity.

    Raises EmptyFileError, InvalidFileError, or CorruptFileError on failure.
    """
    if not data:
        raise EmptyFileError("The uploaded file is empty.")

    ext = get_extension(filename)
    if ext not in allowed_extensions:
        raise InvalidFileError(f"File type '.{ext}' is not supported.")

    detected = _sniff_format(data[:64])
    if detected is None:
        raise InvalidFileError("Unable to verify file content; the file may be corrupted or unsupported.")

    expected = _EXTENSION_TO_FORMAT.get(ext)
    if expected != detected:
        raise InvalidFileError(
            f"File extension '.{ext}' does not match its actual content ('{detected}')."
        )

    width, height = _validate_image_integrity(data, max_pixels)

    return ValidationResult(detected_format=detected, extension=ext, width=width, height=height)


def _validate_image_integrity(data: bytes, max_pixels: int) -> tuple[int, int]:
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            if width * height > max_pixels:
                raise InvalidFileError("Image dimensions exceed the maximum allowed size.")
            return width, height
    except UnidentifiedImageError as exc:
        raise CorruptFileError("The image file appears to be corrupted.") from exc
    except (OSError, ValueError) as exc:
        raise CorruptFileError("The image file could not be read; it may be corrupted.") from exc
