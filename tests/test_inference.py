"""Unit tests for the watermark detection heuristic (ai/inference.py).

These target a real regression: a single corner-logo watermark on a busy/
textured photo (e.g. rocky terrain) was being completely missed because an
unrelated, incorrectly-detected "tiled pattern" elsewhere in the image
suppressed the single-watermark search entirely.
"""
from __future__ import annotations

import random

import cv2
import numpy as np

from ai.inference import _is_regular_grid, detect_watermark


def test_regular_grid_is_accepted():
    grid_rects = [(col * 150 + 10, row * 100 + 10, 50, 30) for row in range(3) for col in range(3)]
    assert _is_regular_grid(grid_rects, list(range(len(grid_rects)))) is True


def test_scattered_same_size_rects_are_rejected():
    """Random same-size regions (e.g. coincidentally similar rock facets)
    must not pass as a tiled pattern just because they're the same size."""
    rng = random.Random(42)
    scattered = [(rng.randint(0, 700), rng.randint(0, 400), 50, 30) for _ in range(8)]
    assert _is_regular_grid(scattered, list(range(len(scattered)))) is False


def test_fewer_than_three_points_rejected():
    assert _is_regular_grid([(0, 0, 10, 10), (100, 100, 10, 10)], [0, 1]) is False


def test_single_watermark_not_suppressed_by_unrelated_tiled_cluster():
    """Regression test: plant a real corner-logo watermark on an image that
    also contains an artificial, correctly-spaced (but unrelated) repeated
    pattern elsewhere. The real single watermark must still be found — a
    tiled detection elsewhere must never suppress it."""
    img = np.full((300, 500, 3), (150, 150, 150), dtype=np.uint8)

    # An unrelated but genuinely regular repeated pattern (small squares in a
    # grid) in the top-left, simulating a correctly-detected tiled result
    # that has nothing to do with the real watermark.
    for row in range(3):
        for col in range(3):
            x, y = 10 + col * 40, 10 + row * 30
            cv2.rectangle(img, (x, y), (x + 15, y + 12), (30, 30, 30), -1)

    # The real watermark: crisp text in the bottom-right corner.
    cv2.putText(img, "WATERMARK", (330, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    result = detect_watermark(img)

    assert result.found is True
    watermark_candidates = [c for c in result.candidates if c.watermark_type != "tiled"]
    assert len(watermark_candidates) >= 1, (
        "the real corner watermark must be found even when a tiled pattern "
        "was also detected elsewhere in the image"
    )
    # Sanity check it's actually near where the text was drawn, not a stray box.
    found = watermark_candidates[0]
    assert found.x > 250 and found.y > 200
