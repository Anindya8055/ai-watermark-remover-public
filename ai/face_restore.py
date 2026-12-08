"""Post-inpainting face restoration.

LaMa (ai/model.py) reconstructs texture well but has no notion of face
structure: when a watermark removal mask overlaps a face, LaMa blends nearby
pixels statistically and can produce a visibly disfigured nose/mouth/eyes
instead of a plausible face. This module detects any face in the inpainted
output and repaints it with a structurally coherent one.

Two backends:
- "codeformer" (default): retains more natural skin texture/detail; has a
  tunable fidelity weight (0=favor quality/smoothness, 1=favor identity/
  sharpness). Empirically looked less "plastic" than GFPGAN on real photos.
- "gfpgan": simpler, no fidelity knob, tends to over-smooth skin.

Applied as a targeted post-process: only the pixels the backend restores that
also fall inside the watermark-removal mask are kept, so a face far from the
watermark -- including an untouched face elsewhere in the photo -- is never
altered.

Optional dependency (codeformer-pip or gfpgan, both pull in torch/basicsr/
facexlib). If unavailable, or no face is found, the image is returned
unchanged -- this is a pure quality improvement, never required for removal
to work.

IMPORTANT: never import `codeformer.app` -- its top-level module code
downloads weights using hardcoded *relative* paths ("CodeFormer/weights/...")
with no anchor to the package location, so it writes into whatever the
process's current working directory happens to be. This module only uses
the lower-level codeformer.basicsr / codeformer.facelib classes directly,
which anchor their own auxiliary-weight downloads to the package's install
location (safe regardless of cwd) since the model.

Loaded lazily and cached process-wide, mirroring ai/detection_model.py.
"""
from __future__ import annotations

import threading

import numpy as np

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)

_restorer = None
_restorer_lock = threading.Lock()
_unavailable = False


def is_available() -> bool:
    try:
        if Config.FACE_RESTORE_BACKEND == "gfpgan":
            import gfpgan  # noqa: F401
        else:
            import codeformer.basicsr  # noqa: F401
            import codeformer.facelib  # noqa: F401
    except ImportError:
        return False
    return True


class _CodeFormerRestorer:
    """Thin wrapper around CodeFormer's face-restoration classes, bypassing
    codeformer.app entirely (see module docstring)."""

    def __init__(self, config: type[Config]) -> None:
        import torch
        from codeformer.basicsr.utils.registry import ARCH_REGISTRY
        from codeformer.facelib.utils.face_restoration_helper import FaceRestoreHelper

        self._torch = torch
        self._img2tensor = __import__(
            "codeformer.basicsr.utils", fromlist=["img2tensor", "tensor2img"]
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fidelity = config.FACE_RESTORE_FIDELITY

        self.net = ARCH_REGISTRY.get("CodeFormer")(
            dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
            connect_list=["32", "64", "128", "256"],
        ).to(self.device)
        checkpoint = torch.load(config.FACE_RESTORE_MODEL_PATH, map_location=self.device)
        self.net.load_state_dict(checkpoint["params_ema"])
        self.net.eval()

        self._helper_kwargs = dict(
            upscale_factor=1, face_size=512, crop_ratio=(1, 1),
            det_model="retinaface_resnet50", save_ext="png", use_parse=True,
            device=self.device,
        )
        self._FaceRestoreHelper = FaceRestoreHelper

    def restore(self, image_bgr: np.ndarray) -> np.ndarray | None:
        import cv2
        from torchvision.transforms.functional import normalize

        img2tensor = self._img2tensor.img2tensor
        tensor2img = self._img2tensor.tensor2img
        orig_h, orig_w = image_bgr.shape[:2]

        face_helper = self._FaceRestoreHelper(
            self._helper_kwargs["upscale_factor"],
            face_size=self._helper_kwargs["face_size"],
            crop_ratio=self._helper_kwargs["crop_ratio"],
            det_model=self._helper_kwargs["det_model"],
            save_ext=self._helper_kwargs["save_ext"],
            use_parse=self._helper_kwargs["use_parse"],
            device=self._helper_kwargs["device"],
        )
        face_helper.read_image(image_bgr)
        num_faces = face_helper.get_face_landmarks_5(
            only_center_face=False, resize=640, eye_dist_threshold=5
        )
        if not num_faces:
            return None
        face_helper.align_warp_face()

        for cropped_face in face_helper.cropped_faces:
            t = img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
            normalize(t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            t = t.unsqueeze(0).to(self.device)
            try:
                with self._torch.no_grad():
                    output = self.net(t, w=self.fidelity, adain=True)[0]
                    restored_face = tensor2img(output, rgb2bgr=True, min_max=(-1, 1))
                del output
            except RuntimeError:
                logger.exception("CodeFormer inference failed for one face; using source crop.")
                restored_face = tensor2img(t, rgb2bgr=True, min_max=(-1, 1))
            face_helper.add_restored_face(restored_face.astype("uint8"))

        face_helper.get_inverse_affine(None)
        restored_img = face_helper.paste_faces_to_input_image(upsample_img=None, draw_box=False)

        # FaceRestoreHelper.read_image() internally upsizes any image whose
        # shorter side is < 512px, so the result may not match the caller's
        # original resolution -- resize back so the mask blend in
        # restore_faces() lines up.
        if restored_img.shape[:2] != (orig_h, orig_w):
            restored_img = cv2.resize(restored_img, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
        return restored_img


class _GfpganRestorer:
    def __init__(self, config: type[Config]) -> None:
        from gfpgan import GFPGANer

        self._gfpganer = GFPGANer(
            model_path=config.FACE_RESTORE_MODEL_PATH or config.FACE_RESTORE_MODEL_URL,
            upscale=1, arch="clean", channel_multiplier=2, bg_upsampler=None,
        )

    def restore(self, image_bgr: np.ndarray) -> np.ndarray | None:
        _, _, restored_img = self._gfpganer.enhance(
            image_bgr, has_aligned=False, only_center_face=False, paste_back=True
        )
        return restored_img


def _get_restorer(config: type[Config]):
    global _restorer, _unavailable
    if _restorer is not None or _unavailable:
        return _restorer
    with _restorer_lock:
        if _restorer is not None or _unavailable:
            return _restorer
        try:
            if config.FACE_RESTORE_BACKEND == "gfpgan":
                _restorer = _GfpganRestorer(config)
            else:
                _restorer = _CodeFormerRestorer(config)
        except Exception:  # noqa: BLE001
            logger.exception(
                "Failed to load face-restoration backend '%s'; skipping face restoration.",
                config.FACE_RESTORE_BACKEND,
            )
            _unavailable = True
            return None
        return _restorer


def restore_faces(image_bgr: np.ndarray, mask: np.ndarray, config: type[Config]) -> np.ndarray:
    """Repaint any detected face, but only apply the change inside `mask`
    (the watermark-removal region) so untouched parts of the photo --
    including untouched faces -- are never altered.
    """
    if not config.FACE_RESTORE_ENABLED:
        return image_bgr

    restorer = _get_restorer(config)
    if restorer is None:
        return image_bgr

    try:
        restored_img = restorer.restore(image_bgr)
    except Exception:  # noqa: BLE001
        logger.exception("Face restoration failed; keeping inpainted result unchanged.")
        return image_bgr

    if restored_img is None:
        return image_bgr

    blend = mask > 0
    if not np.any(blend):
        return image_bgr

    out = image_bgr.copy()
    out[blend] = restored_img[blend]
    return out
