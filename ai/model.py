"""Inpainting backend selection.

Two backends share one interface (`InpaintBackend.inpaint`):

- LamaInpaintBackend: deep-learning inpainting (LaMa, via simple-lama-inpainting
  + torch). Texture-aware reconstruction — this is the default
  (AI_MODEL_BACKEND=lama) because classical inpainting produces an obvious
  smeared blur on anything but small watermarks over flat backgrounds. Slower
  per-image on CPU (seconds, not milliseconds) and pulls in torch (~1-2GB).

- OpenCVInpaintBackend: classical Telea inpainting via OpenCV. No extra
  dependencies, near-instant, but only acceptable for small/simple watermark
  regions on flat/low-detail backgrounds — larger regions or textured
  backgrounds (water, foliage, skin) come out visibly blurred. Available as
  AI_MODEL_BACKEND=opencv for constrained deployments that can't install torch.

Swapping backends never touches routes/services/frontend code — everything
downstream just calls `get_backend(config).inpaint(image, mask)`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np

from config import Config
from utils.exceptions import ProcessingError


class InpaintBackend(ABC):
    name: str = "base"

    @abstractmethod
    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Reconstruct the masked region of `image`.

        image: BGR uint8 array, shape (H, W, 3).
        mask: uint8 array, shape (H, W), non-zero where content should be removed.
        Returns a BGR uint8 array of the same shape as `image`.
        """


class OpenCVInpaintBackend(InpaintBackend):
    name = "opencv"

    def __init__(self, radius: int = 8) -> None:
        self.radius = radius

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        # Telea gives cleaner edges than Navier-Stokes for the typical
        # watermark case (compact regions on photographic backgrounds).
        return cv2.inpaint(image, mask, self.radius, cv2.INPAINT_TELEA)


class LamaInpaintBackend(InpaintBackend):
    name = "lama"

    def __init__(self, model_path) -> None:
        try:
            from simple_lama_inpainting import SimpleLama
        except ImportError as exc:
            raise ProcessingError(
                "AI_MODEL_BACKEND=lama requires the optional 'torch' and "
                "'simple-lama-inpainting' dependencies. Install them (see "
                "requirements.txt) or set AI_MODEL_BACKEND=opencv.",
                status_code=500,
            ) from exc

        # Downloads the ~200MB torchscript weights to the torch hub cache on
        # first run (respects the LAMA_MODEL env var to point at a local
        # file instead — useful for offline/air-gapped deployments).
        self._model = SimpleLama()

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        from PIL import Image

        rgb_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        mask_image = Image.fromarray(mask)

        result = self._model(rgb_image, mask_image)

        result_bgr = cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)
        # LaMa pads internally to a multiple of 8 before inference; crop back
        # to the original size if it added any padding.
        return result_bgr[: image.shape[0], : image.shape[1]]


class StableDiffusionInpaintBackend(InpaintBackend):
    """Higher-quality inpainting via a Stable Diffusion inpainting checkpoint.

    LaMa reconstructs texture but can't hallucinate plausible new content —
    on a watermark overlapping fine detail (a face, dense fine text) it can
    leave a faint ghost. SD inpainting genuinely generates new content
    conditioned on the surrounding image, closer to what commercial tools do.
    Tradeoff: dramatically slower (a real diffusion model, not a single
    forward pass) — expect minutes per image on CPU with no GPU configured.
    """

    name = "sd"

    def __init__(self, config: type[Config]) -> None:
        try:
            import torch
            from diffusers import StableDiffusionInpaintPipeline
        except ImportError as exc:
            raise ProcessingError(
                "AI_MODEL_BACKEND=sd requires the optional 'diffusers', "
                "'transformers' and 'accelerate' dependencies. Install them "
                "(see requirements.txt) or set AI_MODEL_BACKEND=lama.",
                status_code=500,
            ) from exc

        self._torch = torch
        self._steps = config.SD_INPAINT_STEPS
        self._guidance = config.SD_INPAINT_GUIDANCE
        self._resolution = config.SD_INPAINT_RESOLUTION

        # Downloads ~4-5GB to the HuggingFace cache on first run.
        self._pipe = StableDiffusionInpaintPipeline.from_pretrained(
            config.SD_INPAINT_MODEL,
            torch_dtype=torch.float32,  # CPU has no fp16 tensor cores; fp32 avoids NaN issues
            safety_checker=None,
        )
        self._pipe.set_progress_bar_config(disable=True)

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        from PIL import Image

        h0, w0 = image.shape[:2]
        res = self._resolution

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb_sq = cv2.resize(rgb, (res, res), interpolation=cv2.INTER_LANCZOS4)
        mask_sq = cv2.resize(mask, (res, res), interpolation=cv2.INTER_NEAREST)

        result = self._pipe(
            prompt="",
            image=Image.fromarray(rgb_sq),
            mask_image=Image.fromarray(mask_sq),
            num_inference_steps=self._steps,
            guidance_scale=self._guidance,
        ).images[0]

        result_full = cv2.resize(np.array(result), (w0, h0), interpolation=cv2.INTER_LANCZOS4)
        result_bgr = cv2.cvtColor(result_full, cv2.COLOR_RGB2BGR)

        # Only the masked region should change; compositing back over the
        # original avoids SD's tendency to subtly shift color/tone across
        # the whole square canvas during resize/generation.
        mask_bool = mask > 0
        out = image.copy()
        out[mask_bool] = result_bgr[mask_bool]
        return out


_backend_cache: dict[str, InpaintBackend] = {}


def get_backend(config: type[Config]) -> InpaintBackend:
    backend_name = config.AI_MODEL_BACKEND
    if backend_name in _backend_cache:
        return _backend_cache[backend_name]

    if backend_name == "opencv":
        backend: InpaintBackend = OpenCVInpaintBackend()
    elif backend_name == "lama":
        backend = LamaInpaintBackend(config.AI_MODEL_PATH)
    elif backend_name == "sd":
        backend = StableDiffusionInpaintBackend(config)
    else:
        raise ProcessingError(f"Unknown AI_MODEL_BACKEND '{backend_name}'.", status_code=500)

    _backend_cache[backend_name] = backend
    return backend
