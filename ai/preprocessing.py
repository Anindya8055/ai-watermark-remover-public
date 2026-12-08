"""Mask preparation helpers shared by detection and manual-selection flows."""
from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image

from utils.exceptions import InvalidFileError


def decode_mask_data_url(data_url: str, target_shape: tuple[int, int]) -> np.ndarray:
    """Decode a client-supplied mask (PNG data URL, alpha or white-on-black)
    into a binary uint8 mask resized to (height, width) = target_shape.

    Any pixel with non-zero alpha, or non-black RGB, is treated as "selected".
    """
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]

    try:
        raw = base64.b64decode(data_url)
        with Image.open(io.BytesIO(raw)) as img:
            img = img.convert("RGBA")
            arr = np.array(img)
    except Exception as exc:
        raise InvalidFileError("The mask image could not be decoded.") from exc

    alpha = arr[:, :, 3]
    rgb_sum = arr[:, :, :3].sum(axis=2)
    mask = np.where((alpha > 10) & (rgb_sum > 10), 255, 0).astype(np.uint8)

    height, width = target_shape
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    return mask


def dilate_mask(mask: np.ndarray, px: int = 4) -> np.ndarray:
    """Grow the mask slightly so inpainting covers watermark edge halos/anti-aliasing."""
    if px <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px * 2 + 1, px * 2 + 1))
    return cv2.dilate(mask, kernel, iterations=1)


def close_then_dilate_mask(mask: np.ndarray) -> np.ndarray:
    """Prepare a mask for inpainting (not for the on-screen detection preview).

    A tight, letter-accurate mask (from the trained model, or a careful manual
    brush stroke) traces watermark strokes almost exactly -- verified this
    leaves a faint but legible ghost of the text after inpainting, because
    there's no margin for anti-aliased edges and disconnected thin strokes
    don't give LaMa enough surrounding masked context to blend cleanly.
    Closing first bridges small gaps between nearby strokes so the follow-up
    dilation doesn't need to be huge (which would bleed into unrelated
    content); the dilation margin then covers anti-aliasing/halo pixels.
    """
    h, w = mask.shape[:2]
    close_k = max(5, int(min(h, w) * 0.015)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    dilate_px = max(10, int(min(h, w) * 0.02))
    return dilate_mask(mask, px=dilate_px)


def mask_to_data_url(mask: np.ndarray) -> str:
    """Encode a binary mask as a PNG data URL (white where selected) for client preview."""
    ok, buf = cv2.imencode(".png", mask)
    if not ok:
        raise InvalidFileError("Failed to encode mask preview.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def load_bgr(path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidFileError("The image could not be read for processing.")
    return image


def save_bgr(image: np.ndarray, path, quality: int = 92) -> None:
    ext = str(path).rsplit(".", 1)[-1].lower()
    params: list[int] = []
    if ext in ("jpg", "jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext == "webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]
    elif ext == "png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 6]
    cv2.imwrite(str(path), image, params)
