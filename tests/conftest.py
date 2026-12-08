"""Shared pytest fixtures: an isolated Flask app per test with storage
folders redirected to a temp directory, and clean in-memory registries.
"""
from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw, ImageFont

import config as config_module
from services import process_service, upload_service


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASK_ENV", "testing")

    testing_config = config_module.TestingConfig
    testing_config.UPLOAD_FOLDER = tmp_path / "uploads"
    testing_config.OUTPUT_FOLDER = tmp_path / "outputs"
    testing_config.TEMP_FOLDER = tmp_path / "temp"
    testing_config.LOG_FOLDER = tmp_path / "logs"
    # The plumbing/heuristic tests use tiny synthetic fixtures and must be
    # deterministic without depending on the 323MB trained model download.
    # Model-path quality is covered separately (test_detection_model.py,
    # which skips when weights/deps are unavailable).
    testing_config.WATERMARK_DETECTION_BACKEND = "heuristic"

    from app import create_app

    flask_app = create_app()
    flask_app.config["WTF_CSRF_ENABLED"] = False
    flask_app.config["RATELIMIT_ENABLED"] = False

    yield flask_app

    upload_service._registry.clear()
    process_service._registry.clear()


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def sample_png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (300, 200), (60, 90, 140)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def sample_jpeg_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (300, 200), (0, 128, 255)).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def watermarked_png_bytes() -> bytes:
    """An image with a crisp, high-contrast text watermark the detection
    heuristic (edge density + corner bias) reliably picks up."""
    img = Image.new("RGB", (300, 200), (60, 90, 140))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arialbd.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    draw.text((150, 160), "WATERMARK", fill=(255, 255, 255), font=font)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def tiled_watermark_png_bytes() -> bytes:
    """A smooth-gradient image with a low-alpha watermark repeated many
    times across the whole frame (stock-photo-preview style) — the case a
    single-region, corner-biased heuristic misses entirely."""
    w, h = 480, 320
    img = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / h
        draw.line([(0, y), (w, y)], fill=(int(60 + 100 * t), int(90 + 40 * (1 - t)), int(150 + 60 * t)))

    try:
        font = ImageFont.truetype("segoeui.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    wm_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for row in range(3):
        for col in range(3):
            tmp = Image.new("RGBA", (200, 40), (0, 0, 0, 0))
            ImageDraw.Draw(tmp).text((5, 5), "© Sample Photo Co", font=font, fill=(255, 255, 255, 130))
            tmp = tmp.rotate(15, expand=True)
            wm_layer.paste(tmp, (col * 170 - 30, row * 110 + 10), tmp)

    composed = Image.alpha_composite(img.convert("RGBA"), wm_layer).convert("RGB")
    buffer = io.BytesIO()
    composed.save(buffer, format="PNG")
    return buffer.getvalue()
