"""Detection and removal orchestration: loads an uploaded file by id, runs
the AI pipeline (ai/inference.py), and registers the resulting image so
/preview and /download can serve it back by result_id.
"""
from __future__ import annotations

import threading
import time
import uuid

from ai.face_restore import restore_faces
from ai.inference import DetectionResult, detect, run_inpaint
from ai.model import get_backend
from ai.preprocessing import close_then_dilate_mask, load_bgr, mask_to_data_url, save_bgr
from config import Config
from models.schemas import ProcessedResult
from services.upload_service import get_uploaded_file
from utils.exceptions import FileNotFoundInStoreError, InvalidFileError, ProcessingError
from utils.file_manager import ensure_dir, remove_dir
from utils.logger import get_logger

logger = get_logger(__name__)

_registry: dict[str, ProcessedResult] = {}
_lock = threading.Lock()


def _register(result: ProcessedResult) -> None:
    with _lock:
        _registry[result.result_id] = result


def get_processed_result(result_id: str) -> ProcessedResult | None:
    with _lock:
        return _registry.get(result_id)


def discard_processed_result(result_id: str) -> bool:
    with _lock:
        result = _registry.pop(result_id, None)
    if result is None:
        return False
    remove_dir(result.storage_path.parent)
    return True


def prune_expired_results() -> int:
    from config import get_config

    ttl_seconds = get_config().FILE_RETENTION_MINUTES * 60
    cutoff = time.time() - ttl_seconds
    with _lock:
        expired_ids = [rid for rid, r in _registry.items() if r.created_at < cutoff]
        expired = [_registry.pop(rid) for rid in expired_ids]
    for result in expired:
        remove_dir(result.storage_path.parent)
    return len(expired)


def run_detection(file_id: str) -> DetectionResult:
    uploaded = get_uploaded_file(file_id)
    if uploaded is None or not uploaded.storage_path.exists():
        raise FileNotFoundInStoreError("Uploaded file not found or has expired.")

    started = time.perf_counter()
    image = load_bgr(uploaded.storage_path)
    from config import get_config

    result = detect(image, get_config())
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    logger.info(
        "Detection for %s: %d candidate(s) in %dms",
        file_id, len(result.candidates), elapsed_ms,
    )
    return result


def detection_to_response(file_id: str, result: DetectionResult) -> dict:
    return {
        "file_id": file_id,
        "found": result.found,
        "tiled": result.tiled,
        "candidates": [
            {
                "x": c.x, "y": c.y, "width": c.width, "height": c.height,
                "confidence": c.confidence, "type": c.watermark_type,
            }
            for c in result.candidates
        ],
        "mask_preview": mask_to_data_url(result.mask) if result.mask is not None else None,
    }


def run_removal(file_id: str, mask, config: type[Config], output_format: str | None = None) -> ProcessedResult:
    """mask: binary uint8 np.ndarray, full resolution, non-zero = remove."""
    import numpy as np

    uploaded = get_uploaded_file(file_id)
    if uploaded is None or not uploaded.storage_path.exists():
        raise FileNotFoundInStoreError("Uploaded file not found or has expired.")

    if mask is None or not np.any(mask):
        raise InvalidFileError("No watermark area was selected. Use auto-detect or select a region manually.")

    fmt = (output_format or config.DEFAULT_OUTPUT_FORMAT or "png").lower()
    if fmt not in config.ALLOWED_OUTPUT_EXTENSIONS:
        raise InvalidFileError(f"Output format '{fmt}' is not supported.")

    started = time.perf_counter()
    image = load_bgr(uploaded.storage_path)

    if mask.shape[:2] != image.shape[:2]:
        raise ProcessingError("Mask dimensions do not match the source image.", status_code=400)

    backend_name = config.REMOVAL_BACKEND

    if backend_name == "reconstruction":
        # Direct image-to-image reconstruction: the model was trained to
        # recover the real underlying pixels of a (typically semi-transparent)
        # watermark, not to hallucinate a replacement for a "hole" -- no
        # separate mask-dilation/inpaint/face-restore steps needed, it
        # handles the whole image in one pass.
        from ai.reconstruction_model import remove_watermark

        try:
            output = remove_watermark(image, config)
        except ProcessingError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Reconstruction failed for %s", file_id)
            raise ProcessingError("Watermark removal failed while processing the image.") from exc
        backend_display_name = "reconstruction"
    else:
        # A tight, pixel-accurate mask traces watermark strokes almost exactly,
        # but that leaves little margin for anti-aliased edges and for LaMa to
        # blend seams -- verified empirically to leave a faint but legible ghost
        # of the text behind if dilated only a couple pixels.
        mask = close_then_dilate_mask(mask)
        backend = get_backend(config)

        try:
            output = run_inpaint(image, mask, backend)
        except ProcessingError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Inpainting failed for %s", file_id)
            raise ProcessingError("Watermark removal failed while processing the image.") from exc

        # LaMa has no notion of face structure and can visibly disfigure a face
        # the mask overlaps (melted nose/mouth). Repaint just that region with a
        # face-restoration model -- a no-op if no face is present or restoration
        # is unavailable/disabled.
        output = restore_faces(output, mask, config)
        backend_display_name = backend.name

    elapsed_ms = int((time.perf_counter() - started) * 1000)

    result_id = uuid.uuid4().hex
    result_dir = config.OUTPUT_FOLDER / result_id
    ensure_dir(result_dir)
    output_path = result_dir / f"result.{fmt}"
    save_bgr(output, output_path, quality=config.OUTPUT_QUALITY)

    size_bytes = output_path.stat().st_size
    height, width = output.shape[:2]

    result = ProcessedResult(
        result_id=result_id,
        source_file_id=file_id,
        original_filename=uploaded.original_filename,
        storage_path=output_path,
        output_format=fmt,
        size_bytes=size_bytes,
        width=width,
        height=height,
        processing_ms=elapsed_ms,
        backend=backend_display_name,
    )
    _register(result)
    logger.info(
        "Watermark removed for %s -> result=%s backend=%s in %dms",
        file_id, result_id, backend_display_name, elapsed_ms,
    )
    return result
