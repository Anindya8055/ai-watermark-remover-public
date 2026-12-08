"""Model-path detection tests. These require the trained segmentation model
(torch + segmentation-models-pytorch + timm + the ~323MB weights), so they
skip cleanly when those aren't present — e.g. on a minimal CI runner."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import config as config_module

pytestmark = pytest.mark.filterwarnings("ignore")


def _model_ready(cfg) -> bool:
    from ai import detection_model

    return detection_model.is_available(cfg) and (cfg.AI_MODEL_PATH / "watermark_seg_mit_b5.pth").exists()


def _tiled_watermark_bgr():
    import cv2

    w, h = 480, 320
    img = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / h
        draw.line([(0, y), (w, y)], fill=(int(60 + 120 * t), int(90 + 40 * (1 - t)), int(160 + 60 * t)))
    try:
        font = ImageFont.truetype("arialbd.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for row in range(3):
        for col in range(3):
            tmp = Image.new("RGBA", (200, 40), (0, 0, 0, 0))
            ImageDraw.Draw(tmp).text((5, 5), "SAMPLE TEXT", font=font, fill=(255, 255, 255, 140))
            tmp = tmp.rotate(20, expand=True)
            layer.paste(tmp, (col * 170 - 30, row * 110 + 10), tmp)
    composed = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)


def test_model_detects_watermark_and_ignores_clean_texture():
    cfg = config_module.get_config()
    if not _model_ready(cfg):
        pytest.skip("trained detection model / deps not available")

    import cv2
    from ai.inference import detect_watermark_model

    # Watermarked image → should produce a non-trivial mask.
    wm = _tiled_watermark_bgr()
    result = detect_watermark_model(wm, cfg)
    assert result.found is True
    assert result.mask is not None
    coverage = (result.mask > 0).mean()
    assert coverage > 0.01, "watermark mask should cover a meaningful area"

    # Pure random texture with NO watermark → should stay essentially empty.
    # This is the exact case the classical heuristic false-fired on.
    noise = np.zeros((300, 500, 3), dtype=np.uint8)
    cv2.randn(noise, (120, 130, 110), (40, 40, 40))
    clean_result = detect_watermark_model(noise, cfg)
    clean_coverage = 0.0 if clean_result.mask is None else (clean_result.mask > 0).mean()
    assert clean_coverage < 0.02, "clean random texture must not be flagged as watermark"
