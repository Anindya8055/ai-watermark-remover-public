"""Evaluate watermark detection against real files in test_images/.

Run from the ai-watermark-remover directory:
    python -m scripts.eval_detection

For every image in test_images/ it reports whether auto-detect fires, the
mask coverage, and writes a `<name>_detected.png` overlay next to it so the
detection can be inspected and tuned against the real files (not synthetics).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from config import get_config  # noqa: E402
from ai.inference import detect  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def main() -> int:
    config = get_config()
    test_dir = BASE / "test_images"
    files = sorted(
        p for p in test_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTS and not p.name.endswith("_detected.png")
    )
    if not files:
        print(f"No test images found in {test_dir}. Drop your real files there first.")
        return 1

    print(f"Detection backend: {config.WATERMARK_DETECTION_BACKEND}  "
          f"multiscale={getattr(config, 'DETECTION_MODEL_MULTISCALE', None)}  "
          f"threshold={getattr(config, 'DETECTION_MODEL_THRESHOLD', None)}\n")

    for path in files:
        bgr = cv2.imread(str(path))
        if bgr is None:
            print(f"{path.name}: could not read")
            continue
        result = detect(bgr, config)
        coverage = 0.0 if result.mask is None else (result.mask > 0).mean() * 100
        status = "DETECTED" if result.found else "NOTHING FOUND"
        print(f"{path.name:32s} {status:14s} "
              f"candidates={len(result.candidates):3d} coverage={coverage:5.1f}%")

        if result.mask is not None:
            overlay = bgr.copy()
            overlay[result.mask > 0] = [0, 140, 255]
            blended = cv2.addWeighted(bgr, 0.55, overlay, 0.45, 0)
            out = path.with_name(path.stem + "_detected.png")
            cv2.imwrite(str(out), blended)
            print(f"{'':32s} overlay -> {out.name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
