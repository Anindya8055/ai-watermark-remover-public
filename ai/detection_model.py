"""Trained watermark-segmentation detector.

A SegFormer (MIT-B5) encoder in a U-Net decoder, trained on synthetically
watermarked images to output a precise per-pixel mask of visible watermarks
(logos and text). Architecture and pretrained weights from the open-source
Diffusion-Dynamics/watermark-segmentation project (MIT-licensed).

Unlike the classical heuristic (ai/inference.py), this reliably ignores
natural photo texture — snow grain, rock facets, foliage — that has no
watermark, because it was trained to distinguish "overlay added on top" from
"content that was always there". That distinction is exactly what edge/
contrast heuristics cannot make, and is the whole reason this backend exists.

Loaded lazily and cached process-wide. Weights (~323MB) download to
AI_MODEL_PATH on first use, or point DETECTION_MODEL_URL at a local file.
"""
from __future__ import annotations

import threading

import cv2
import numpy as np

from config import Config
from utils.exceptions import ProcessingError
from utils.file_manager import ensure_dir
from utils.logger import get_logger

logger = get_logger(__name__)

_model = None
_model_lock = threading.Lock()
_ENCODER = "mit_b5"
_WEIGHTS_FILENAME = "watermark_seg_mit_b5.pth"
# If present in AI_MODEL_PATH, loaded INSTEAD of the base weights: a locally
# fine-tuned checkpoint (same architecture) trained on the deployment's own
# watermark styles. Produced by the fine-tuning workflow; never downloaded.
_FINETUNED_FILENAME = "watermark_seg_finetuned.pth"


def _build_model():
    """Construct the inference model and load the pretrained weights, matching
    the training-time WatermarkModel(Unet, mit_b5) so the checkpoint keys line
    up exactly (verified: 0 missing / 0 unexpected on load)."""
    import torch
    import torch.nn as nn
    import segmentation_models_pytorch as smp

    class WatermarkModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = smp.create_model(
                "Unet", encoder_name=_ENCODER, in_channels=3, classes=1, encoder_weights=None
            )
            params = smp.encoders.get_preprocessing_params(_ENCODER)
            self.register_buffer("std", torch.tensor(params["std"]).view(1, 3, 1, 1))
            self.register_buffer("mean", torch.tensor(params["mean"]).view(1, 3, 1, 1))

        def forward(self, image):
            return self.model((image - self.mean) / self.std)

    return WatermarkModel()


def _weights_path(config: type[Config]):
    return config.AI_MODEL_PATH / _WEIGHTS_FILENAME


def _ensure_weights(config: type[Config]):
    finetuned = config.AI_MODEL_PATH / _FINETUNED_FILENAME
    if finetuned.exists():
        logger.info("Using fine-tuned detection weights: %s", finetuned)
        return finetuned

    path = _weights_path(config)
    if path.exists():
        return path

    ensure_dir(config.AI_MODEL_PATH)
    url = config.DETECTION_MODEL_URL
    logger.info("Downloading watermark detection model (~323MB) from %s", url)
    try:
        import urllib.request

        tmp = path.with_suffix(".partial")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    except Exception as exc:  # noqa: BLE001
        raise ProcessingError(
            "Could not download the watermark detection model. Check network "
            "access or set WATERMARK_DETECTION_BACKEND=heuristic.",
            status_code=500,
        ) from exc
    logger.info("Watermark detection model cached at %s", path)
    return path


def is_available(config: type[Config]) -> bool:
    """True if the model backend can run (deps import). Does NOT trigger the
    weights download — that happens on first real detection call."""
    try:
        import torch  # noqa: F401
        import segmentation_models_pytorch  # noqa: F401
        import timm  # noqa: F401
    except ImportError:
        return False
    return True


def _get_model(config: type[Config]):
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        try:
            import torch
        except ImportError as exc:
            raise ProcessingError(
                "WATERMARK_DETECTION_BACKEND=model requires torch, "
                "segmentation-models-pytorch and timm. Install them or set "
                "WATERMARK_DETECTION_BACKEND=heuristic.",
                status_code=500,
            ) from exc

        weights = _ensure_weights(config)
        model = _build_model()
        state = torch.load(weights, map_location="cpu")
        model.load_state_dict(state, strict=True)
        model.eval()
        _model = model
        return _model


def _clahe_enhance(image_bgr: np.ndarray) -> np.ndarray:
    """Local contrast enhancement (CLAHE on the L channel). Boosts faint,
    low-contrast overlays — e.g. a light-gray logo over bright water — so the
    model can see a watermark that's nearly invisible at native contrast."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _infer_prob(model, image_bgr: np.ndarray, max_dim: int) -> np.ndarray:
    """Single forward pass → full-resolution probability map (0..1).

    Preprocessing preserves aspect ratio (padding to a multiple of 32 as the
    encoder requires) — squishing to a square badly degraded quality in
    testing. The model normalizes internally, so we feed raw 0-1 RGB.
    """
    import torch

    h0, w0 = image_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h0, w0))
    w, h = int(round(w0 * scale)), int(round(h0 * scale))
    w32, h32 = ((w + 31) // 32) * 32, ((h + 31) // 32) * 32

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    canvas = np.zeros((h32, w32, 3), dtype=np.uint8)
    canvas[:h, :w] = cv2.resize(rgb, (w, h))
    tensor = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    with torch.inference_mode():
        prob = model(tensor).sigmoid()[0, 0].cpu().numpy()

    prob = prob[:h, :w]  # remove padding
    if (w, h) != (w0, h0):
        prob = cv2.resize(prob, (w0, h0))
    return prob


def segment_watermark(image_bgr: np.ndarray, config: type[Config]) -> np.ndarray:
    """Return a full-resolution binary uint8 mask (255 = watermark pixel).

    With multi-scale test-time augmentation (default on), the model is run
    over several passes and the per-pixel probabilities are max-pooled before
    thresholding: a watermark that only becomes visible at a particular scale
    or after contrast enhancement still surfaces. Union-by-max never lowers a
    confident detection, and clean images stay clean because a pass only adds
    signal where the model actually sees a watermark.
    """
    model = _get_model(config)
    base_dim = config.DETECTION_MODEL_MAX_DIM

    if getattr(config, "DETECTION_MODEL_MULTISCALE", True):
        base = np.maximum(
            _infer_prob(model, image_bgr, base_dim),
            _infer_prob(model, image_bgr, int(base_dim * 1.5)),
        )
        # CLAHE boosts genuinely faint marks, but on busy texture (rock,
        # foliage) it also manufactures detections out of nothing — measured
        # on real files: watermark strokes retain base-pass signal >= ~0.05
        # while CLAHE-only hallucinations sit at ~0.02 or below. Gate the
        # CLAHE pass to pixels where the un-enhanced passes already show at
        # least that much signal: boost where real, mute where invented.
        clahe = _infer_prob(model, _clahe_enhance(image_bgr), base_dim)
        gate = getattr(config, "DETECTION_CLAHE_GATE", 0.05)
        prob = np.maximum(base, np.where(base > gate, clahe, 0.0))
    else:
        prob = _infer_prob(model, image_bgr, base_dim)

    mask = (prob > config.DETECTION_MODEL_THRESHOLD).astype(np.uint8) * 255
    return mask
