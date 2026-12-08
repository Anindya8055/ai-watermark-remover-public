"""Unit tests for content-sniffing upload validation."""
from __future__ import annotations

import io

import pytest
from PIL import Image

from utils.exceptions import CorruptFileError, EmptyFileError, InvalidFileError
from utils.validators import validate_upload

ALLOWED = frozenset({"jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif"})
MAX_PIXELS = 8000 * 8000


def _png_bytes(size=(50, 40)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_valid_png_passes():
    result = validate_upload("photo.png", _png_bytes((120, 80)), ALLOWED, MAX_PIXELS)
    assert result.detected_format == "png"
    assert result.width == 120
    assert result.height == 80


def test_empty_file_rejected():
    with pytest.raises(EmptyFileError):
        validate_upload("photo.png", b"", ALLOWED, MAX_PIXELS)


def test_unsupported_extension_rejected():
    with pytest.raises(InvalidFileError):
        validate_upload("document.pdf", _png_bytes(), ALLOWED, MAX_PIXELS)


def test_spoofed_extension_rejected():
    """A PNG's bytes saved under a .jpg name must be rejected — the magic
    bytes don't match what the extension claims."""
    with pytest.raises(InvalidFileError):
        validate_upload("photo.jpg", _png_bytes(), ALLOWED, MAX_PIXELS)


def test_corrupt_image_rejected():
    with pytest.raises((InvalidFileError, CorruptFileError)):
        validate_upload("photo.png", b"\x89PNG\r\n\x1a\nnot really a png", ALLOWED, MAX_PIXELS)


def test_oversized_dimensions_rejected():
    huge = _png_bytes((4000, 4000))
    with pytest.raises(InvalidFileError):
        validate_upload("huge.png", huge, ALLOWED, max_pixels=1000)
