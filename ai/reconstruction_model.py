"""Direct watermark-removal reconstruction model.

Alternative to the detect-mask-then-inpaint pipeline (ai/detection_model.py +
ai/model.py's LaMa/SD backends). That pipeline treats the masked region as
fully missing and hallucinates replacement content -- fine for genuinely
opaque covers, but most real watermarks are semi-transparent overlays, so the
real underlying pixels are still mathematically present in the image (just
dimmed). LaMa/SD discard that signal; this model is trained end-to-end on
(watermarked, clean) pairs to recover it directly.

Architecture mirrors ai/detection_model.py's SegFormer(MIT-B5)+U-Net, but
with two output heads instead of one: channels 0-2 are the reconstructed RGB
image, channel 3 is an auxiliary watermark-mask logit (training-time
supervision only; unused at inference). See notebooks/
watermark_reconstruction_colab.ipynb for the training recipe -- the class
below must stay architecturally identical to that notebook's
WatermarkRemovalNet or checkpoint loading will fail.

Selected via REMOVAL_BACKEND=reconstruction (default remains
"detect_inpaint", i.e. the existing pipeline, until explicitly opted into).
Loaded lazily and cached process-wide, mirroring ai/detection_model.py.
"""
from __future__ import annotations

import threading

import cv2
import numpy as np

from config import Config
from utils.exceptions import ProcessingError
from utils.logger import get_logger

logger = get_logger(__name__)

_model = None
_model_lock = threading.Lock()
_ENCODER = "mit_b5"
_WEIGHTS_FILENAME = "watermark_removal_net.pth"


def is_available(config: type[Config]) -> bool:
    try:
        import torch  # noqa: F401
        import segmentation_models_pytorch  # noqa: F401
        import timm  # noqa: F401
    except ImportError:
        return False
    return (config.AI_MODEL_PATH / _WEIGHTS_FILENAME).exists()


def _build_model():
    import torch
    import torch.nn as nn
    import segmentation_models_pytorch as smp

    class WatermarkRemovalNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = smp.create_model(
                "Unet", encoder_name=_ENCODER, in_channels=3, classes=4, encoder_weights=None
            )
            params = smp.encoders.get_preprocessing_params(_ENCODER)
            self.register_buffer("std", torch.tensor(params["std"]).view(1, 3, 1, 1))
            self.register_buffer("mean", torch.tensor(params["mean"]).view(1, 3, 1, 1))

        def forward(self, image):
            out = self.model((image - self.mean) / self.std)
            recon_logits, mask_logits = out[:, :3], out[:, 3:4]
            return torch.sigmoid(recon_logits), mask_logits

    return WatermarkRemovalNet()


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
                "REMOVAL_BACKEND=reconstruction requires torch, "
                "segmentation-models-pytorch and timm.",
                status_code=500,
            ) from exc

        weights = config.AI_MODEL_PATH / _WEIGHTS_FILENAME
        if not weights.exists():
            raise ProcessingError(
                f"REMOVAL_BACKEND=reconstruction but {weights} is missing -- "
                "train it via notebooks/watermark_reconstruction_colab.ipynb "
                "and copy the checkpoint there, or set REMOVAL_BACKEND=detect_inpaint.",
                status_code=500,
            )
        model = _build_model()
        state = torch.load(weights, map_location="cpu")
        model.load_state_dict(state, strict=True)
        model.eval()
        _model = model
        logger.info("Loaded watermark reconstruction model: %s", weights)
        return _model


def remove_watermark(image_bgr: np.ndarray, config: type[Config], max_dim: int = 1024) -> np.ndarray:
    """Full-image direct reconstruction: returns a same-size BGR image with
    watermarks removed, without needing a separate detection/mask step.
    Downscales to max_dim for inference (network capacity/speed) then
    upscales the result back to the original resolution.
    """
    import torch

    model = _get_model(config)
    h, w = image_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    new_h, new_w = max(32, int(round(h * scale / 32)) * 32), max(32, int(round(w * scale / 32)) * 32)

    small = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        recon, _mask_logits = model(tensor)

    recon_np = (recon[0].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    recon_bgr = cv2.cvtColor(recon_np, cv2.COLOR_RGB2BGR)
    return cv2.resize(recon_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)
