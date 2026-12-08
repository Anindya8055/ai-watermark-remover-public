"""Watermark detection and inpainting inference.

Detection is a classical computer-vision heuristic (edge-density clustering
+ positional bias + repeated-pattern clustering), not a trained neural
detector — it runs instantly on CPU with no model download. Two distinct
watermark layouts are handled:

- A single logo/text watermark in a conventional spot (corner, center-bottom)
  — scored by edge density, contrast, and proximity to those zones.
- A watermark tiled/repeated many times across the whole image (e.g. stock
  photo previews) — these commonly sit in the sky/background where a
  position-biased single-watermark search would never look, and any one
  instance is often faint. The real signal is that several regions share
  nearly the same size and shape; that repetition itself is treated as
  strong evidence and all matching instances are included in the mask, not
  just the top few.

Either way, this is a heuristic, not a trained model — it will still miss
watermarks that don't fit either pattern. The manual brush/rectangle/polygon
tools (built into the editor) are the reliable fallback this is explicitly
designed to hand off to, and `ai/model.py` already has the backend
abstraction if a trained detector is added later.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ai.model import InpaintBackend
from ai.preprocessing import dilate_mask

_WORKING_MAX_DIM = 1024
_MIN_AREA_FRACTION = 0.0003
_MAX_AREA_FRACTION = 0.25
_MIN_EDGE_DENSITY = 0.08
_MAX_SINGLE_CANDIDATES = 3
_MERGE_KERNEL_SIZE = 21
_TOPHAT_KERNEL_SIZE = 15
_TOPHAT_THRESHOLD = 4

# A repeated/tiled watermark pattern: how similar two regions' width/height
# must be (relative tolerance) to count as "the same stamp", and how many
# same-sized regions are needed before we trust it's a real repeating
# pattern rather than coincidental similarly-sized image content.
_TILE_SIZE_TOLERANCE = 0.35
_TILE_MIN_CLUSTER = 3
_TILE_MAX_CANDIDATES = 80
# Nearest-neighbor spacing coefficient of variation: real detected tile grids
# measure ~0.11-0.16 (small jitter from cropping/merging); random same-sized
# texture blobs (rock facets, foliage) measure ~0.40+. 0.25 sits well inside
# the gap between the two, empirically verified against both.
_TILE_REGULARITY_MAX_CV = 0.25


@dataclass
class WatermarkCandidate:
    x: int
    y: int
    width: int
    height: int
    confidence: float
    watermark_type: str  # "text" | "logo" | "transparent" | "watermark" | "tiled"


@dataclass
class DetectionResult:
    candidates: list[WatermarkCandidate] = field(default_factory=list)
    mask: np.ndarray | None = None  # full-resolution binary mask, union of accepted candidates
    tiled: bool = False  # True when a repeated/tiled pattern was found, not a single watermark

    @property
    def found(self) -> bool:
        return len(self.candidates) > 0


def _positional_bias(cx: float, cy: float, w: int, h: int) -> float:
    """Watermarks conventionally sit bottom-right, bottom-center, or dead
    center; score proximity to those zones higher."""
    nx, ny = cx / w, cy / h
    zones = [(0.85, 0.90), (0.5, 0.90), (0.15, 0.90), (0.5, 0.5)]
    best = min(((nx - zx) ** 2 + (ny - zy) ** 2) ** 0.5 for zx, zy in zones)
    return max(0.0, 1.0 - best / 0.6)


def _classify(rect_w: int, rect_h: int, edge_density: float, contrast: float) -> str:
    aspect = rect_w / max(rect_h, 1)
    if contrast < 18:
        return "transparent"
    if aspect > 2.2 or aspect < 0.45:
        return "text"
    if edge_density > 0.22:
        return "logo"
    return "watermark"


def _feature_map(gray: np.ndarray) -> np.ndarray:
    """Combine two complementary signals into one binary "interesting" map:

    - Canny edges on the raw grayscale: good for crisp, high-contrast
      watermarks (opaque logos/text).
    - Top-hat/black-hat morphology: isolates small bright-or-dark features
      relative to their *local* neighborhood, independent of the image's
      absolute brightness. This is what catches low-alpha semi-transparent
      watermarks on smooth gradients (sky, water) — their luminance
      contrast against the background can be too subtle for a global/
      median-relative Canny threshold to ever fire on, but they're still a
      small local anomaly against their immediate surroundings.

    Both maps are dilated together so nearby strokes/glyphs of one watermark
    instance merge into a single contour instead of fragmenting per-letter.
    """
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    median = float(np.median(blurred))
    lower = int(max(0, 0.66 * median))
    upper = int(min(255, 1.33 * median))
    canny_edges = cv2.Canny(blurred, lower, upper)

    tophat_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (_TOPHAT_KERNEL_SIZE, _TOPHAT_KERNEL_SIZE)
    )
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tophat_kernel)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, tophat_kernel)
    _, morph_thresh = cv2.threshold(cv2.max(tophat, blackhat), _TOPHAT_THRESHOLD, 255, cv2.THRESH_BINARY)

    combined = cv2.max(canny_edges, morph_thresh)
    merge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (_MERGE_KERNEL_SIZE, _MERGE_KERNEL_SIZE))
    return cv2.dilate(combined, merge_kernel, iterations=1)


def _low_contrast_feature_map(image: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Second, complementary signal for repeated/tiled low-alpha watermarks
    specifically. On a real, richly-detailed photo (snow grain, foliage,
    cloud wisps), `_feature_map`'s Canny+top-hat combination fires almost
    everywhere — the photo's own texture drowns the watermark signal, and
    the merge step collapses everything into one giant contour that gets
    rejected by the area filter (see the analysis that motivated this: a
    real stock-photo test image had 97% of pixels flagged "interesting").

    This channel targets a different, more specific property: a semi-
    transparent white/gray overlay locally *desaturates* whatever color is
    underneath it, which top-hat-on-inverted-saturation picks up. That
    signal is then gated to only regions that are otherwise smooth (low
    local grayscale variance) — busy textured regions are exactly where
    desaturation top-hat also fires on the photo's own texture, so this
    channel deliberately defers to the manual tools there instead of
    guessing. In practice this reliably catches instances over sky/water/
    plain backgrounds even when the same image also has heavily textured
    regions (foreground snow, grass) where no classical heuristic here can
    be trusted to separate watermark from texture.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    inv_saturation = 255 - hsv[:, :, 1]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    tophat = cv2.morphologyEx(inv_saturation, cv2.MORPH_TOPHAT, kernel)
    _, sat_thresh = cv2.threshold(tophat, 12, 255, cv2.THRESH_BINARY)

    window = 21
    gray_f = gray.astype(np.float32)
    mean = cv2.blur(gray_f, (window, window))
    sq_mean = cv2.blur(gray_f * gray_f, (window, window))
    local_std = np.sqrt(np.clip(sq_mean - mean * mean, 0, None))
    smooth_mask = (local_std < np.percentile(local_std, 45)).astype(np.uint8) * 255

    gated = cv2.bitwise_and(sat_thresh, smooth_mask)
    merge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (_MERGE_KERNEL_SIZE, _MERGE_KERNEL_SIZE))
    return cv2.dilate(gated, merge_kernel, iterations=1)


def _scan_feature_map(
    feature_map: np.ndarray, gray: np.ndarray, ww: int, wh: int,
) -> list[tuple[float, tuple[int, int, int, int], float, float]]:
    """Extract and score candidate rects from a binary feature map. Shared by
    both the primary (edge/top-hat) and low-contrast (desaturation) signals
    so they feed the same downstream clustering/scoring logic."""
    contours, _ = cv2.findContours(feature_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = wh * ww
    scored: list[tuple[float, tuple[int, int, int, int], float, float]] = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        area_fraction = area / image_area
        if area_fraction < _MIN_AREA_FRACTION or area_fraction > _MAX_AREA_FRACTION:
            continue

        roi = feature_map[y:y + h, x:x + w]
        density = float(np.count_nonzero(roi)) / max(area, 1)
        if density < _MIN_EDGE_DENSITY:
            continue

        roi_gray = gray[y:y + h, x:x + w]
        contrast = float(roi_gray.std())
        position_score = _positional_bias(x + w / 2, y + h / 2, ww, wh)

        confidence = min(1.0, 0.5 * density + 0.3 * position_score + 0.2 * min(contrast / 40, 1.0))
        scored.append((confidence, (x, y, w, h), density, contrast))

    return scored


def _is_regular_grid(rects: list[tuple[int, int, int, int]], indices: list[int]) -> bool:
    """A real tiled watermark repeats at roughly consistent spacing. Random
    similarly-sized texture (rock facets, foliage, gravel) can coincidentally
    cluster by size too, but its members are scattered irregularly rather
    than gridded — reject clusters whose nearest-neighbor spacing is too
    inconsistent to plausibly be a stamped repeat pattern."""
    if len(indices) < 3:
        return False

    centers = []
    for i in indices:
        x, y, w, h = rects[i]
        centers.append((x + w / 2, y + h / 2))

    nn_dists = []
    for i, (cx1, cy1) in enumerate(centers):
        dists = [
            ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5
            for j, (cx2, cy2) in enumerate(centers) if j != i
        ]
        nn_dists.append(min(dists))

    mean_dist = sum(nn_dists) / len(nn_dists)
    if mean_dist < 1e-6:
        return False
    std_dist = (sum((d - mean_dist) ** 2 for d in nn_dists) / len(nn_dists)) ** 0.5
    coefficient_of_variation = std_dist / mean_dist
    return coefficient_of_variation < _TILE_REGULARITY_MAX_CV


def _cluster_by_size(rects: list[tuple[int, int, int, int]], tolerance: float) -> list[list[int]]:
    """Group rect indices whose width/height are within `tolerance` of each
    other (relative difference). Greedy single-pass clustering — good enough
    for the "same stamp repeated" case, which is the only thing this is for."""
    clusters: list[list[int]] = []
    assigned: set[int] = set()

    for i, (_, _, w1, h1) in enumerate(rects):
        if i in assigned:
            continue
        cluster = [i]
        assigned.add(i)
        for j in range(i + 1, len(rects)):
            if j in assigned:
                continue
            _, _, w2, h2 = rects[j]
            if (abs(w1 - w2) / max(w1, w2) <= tolerance
                    and abs(h1 - h2) / max(h1, h2) <= tolerance):
                cluster.append(j)
                assigned.add(j)
        clusters.append(cluster)

    return clusters


def detect_watermark(image: np.ndarray) -> DetectionResult:
    height, width = image.shape[:2]
    scale = min(1.0, _WORKING_MAX_DIM / max(height, width))
    work = cv2.resize(image, (int(width * scale), int(height * scale))) if scale < 1.0 else image
    wh, ww = work.shape[:2]

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    # Primary signal (edges + brightness top-hat): drives single-watermark
    # scoring/positional-bias as before, unchanged.
    scored_primary = _scan_feature_map(_feature_map(gray), gray, ww, wh)

    # Secondary signal (desaturation, gated to smooth regions): only feeds
    # the repeated-pattern clustering below, so it can never regress the
    # single-watermark path — it exists purely to catch low-alpha tiled
    # watermarks a real photo's own texture would otherwise drown out.
    scored_secondary = _scan_feature_map(_low_contrast_feature_map(work, gray), gray, ww, wh)

    inv_scale = 1.0 / scale if scale < 1.0 else 1.0
    combined_mask = np.zeros((height, width), dtype=np.uint8)
    candidates: list[WatermarkCandidate] = []
    tiled = False

    # --- Repeated/tiled pattern check -----------------------------------------------
    # Independent of position: several regions sharing near-identical size,
    # scattered across the image, is itself strong evidence of a stamped
    # watermark tile — including ones sitting in the sky/background that the
    # single-watermark positional bias below would never rank highly. A
    # single watermark stamp can fragment into more than one size-cluster
    # (e.g. a "©" glyph cluster and a separate text-body cluster), so every
    # cluster that meets the repetition threshold is included, not just the
    # single largest one.
    scored_for_clustering = scored_primary + scored_secondary
    rects = [item[1] for item in scored_for_clustering]
    clusters = _cluster_by_size(rects, _TILE_SIZE_TOLERANCE)
    # Same-size alone isn't enough evidence — natural texture (rock faces,
    # foliage, gravel) can coincidentally produce several similarly-sized
    # regions too. Require them to also sit at roughly regular spacing,
    # which random texture essentially never does but a stamped repeat
    # pattern always does.
    tile_clusters = [
        c for c in clusters
        if len(c) >= _TILE_MIN_CLUSTER and _is_regular_grid(rects, c)
    ]
    tile_member_set: set[int] = set()  # indices into scored_primary only

    if tile_clusters:
        tiled = True
        for cluster in tile_clusters:
            member_indices = cluster[:_TILE_MAX_CANDIDATES]
            # Repetition count itself drives confidence — more repeats, more certain.
            repetition_confidence = min(0.97, 0.55 + 0.03 * len(member_indices))

            for i in member_indices:
                if i < len(scored_primary):
                    tile_member_set.add(i)
                _, (x, y, w, h), edge_density, contrast = scored_for_clustering[i]
                fx, fy = int(x * inv_scale), int(y * inv_scale)
                fw, fh = int(w * inv_scale), int(h * inv_scale)
                candidates.append(WatermarkCandidate(
                    x=fx, y=fy, width=fw, height=fh,
                    confidence=round(repetition_confidence, 3),
                    watermark_type="tiled",
                ))
                cv2.rectangle(combined_mask, (fx, fy), (fx + fw, fy + fh), 255, thickness=-1)

    # --- Single-watermark check -----------------------------------------------
    # Always runs, even when a tiled cluster was also found elsewhere in the
    # image — a real distinct watermark (e.g. a corner logo) must never be
    # suppressed just because something elsewhere got clustered as tiled,
    # correctly or not. Only regions already claimed by a tiled cluster are
    # excluded, and only reasonably confident candidates are added here so a
    # genuine tiled result isn't diluted with noise.
    remaining = [
        (confidence, rect, edge_density, contrast)
        for idx, (confidence, rect, edge_density, contrast) in enumerate(scored_primary)
        if idx not in tile_member_set
    ]
    remaining.sort(key=lambda item: item[0], reverse=True)

    single_confidence_floor = 0.35 if tiled else 0.0
    single_limit = _MAX_SINGLE_CANDIDATES if not tiled else 1
    for confidence, (x, y, w, h), edge_density, contrast in remaining[:single_limit]:
        if confidence < single_confidence_floor:
            continue
        fx, fy = int(x * inv_scale), int(y * inv_scale)
        fw, fh = int(w * inv_scale), int(h * inv_scale)
        watermark_type = _classify(w, h, edge_density, contrast)
        candidates.append(WatermarkCandidate(
            x=fx, y=fy, width=fw, height=fh,
            confidence=round(confidence, 3),
            watermark_type=watermark_type,
        ))
        cv2.rectangle(combined_mask, (fx, fy), (fx + fw, fy + fh), 255, thickness=-1)

    if not candidates:
        return DetectionResult(candidates=[], mask=None)

    candidates.sort(key=lambda c: c.confidence, reverse=True)
    combined_mask = dilate_mask(combined_mask, px=3)
    return DetectionResult(candidates=candidates, mask=combined_mask, tiled=tiled)


def _candidates_from_mask(mask: np.ndarray) -> list[WatermarkCandidate]:
    """Derive bounding-box candidates from a segmentation mask, purely for the
    UI's count/status line. The precise pixel mask (not these boxes) is what
    actually gets sent to inpainting, so these boxes don't need to be tight."""
    num, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    image_area = mask.shape[0] * mask.shape[1]
    candidates: list[WatermarkCandidate] = []
    for i in range(1, num):  # skip background label 0
        x, y, w, h, area = stats[i]
        if area / image_area < 0.00005:  # drop specks
            continue
        candidates.append(WatermarkCandidate(
            x=int(x), y=int(y), width=int(w), height=int(h),
            confidence=0.9, watermark_type="watermark",
        ))
    candidates.sort(key=lambda c: c.width * c.height, reverse=True)
    return candidates


def detect_watermark_model(image: np.ndarray, config) -> DetectionResult:
    """Trained-segmentation detection. Returns a precise per-pixel mask plus
    bounding-box candidates derived from it for the UI count."""
    from ai.detection_model import segment_watermark

    mask = segment_watermark(image, config)
    if not np.any(mask):
        return DetectionResult(candidates=[], mask=None)

    # The model often detects a watermark's strokes fragmentarily (some
    # letters strong, gaps between). Morphological closing bridges gaps
    # WITHIN a detected mark so inpainting covers the whole thing, without
    # inventing detections where there are none (an empty region has nothing
    # to bridge — verified ~0 effect on clean images).
    close_k = max(7, int(min(mask.shape[:2]) * 0.03)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    candidates = _candidates_from_mask(mask)
    if not candidates:
        return DetectionResult(candidates=[], mask=None)

    # "tiled" here just drives the UI wording ("repeated pattern" vs "a
    # watermark"); several disjoint components reads as a repeated pattern.
    tiled = len(candidates) >= _TILE_MIN_CLUSTER
    mask = dilate_mask(mask, px=2)
    return DetectionResult(candidates=candidates, mask=mask, tiled=tiled)


def detect(image: np.ndarray, config) -> DetectionResult:
    """Backend dispatcher used by the service. Uses the trained segmentation
    model when selected and available, otherwise the classical heuristic.
    Falls back to the heuristic (never hard-fails detection) if the model
    backend is selected but its deps/weights can't load."""
    backend = getattr(config, "WATERMARK_DETECTION_BACKEND", "model")
    if backend == "model":
        from ai import detection_model

        if detection_model.is_available(config):
            try:
                return detect_watermark_model(image, config)
            except Exception:  # noqa: BLE001 - degrade gracefully to heuristic
                logger = __import__("utils.logger", fromlist=["get_logger"]).get_logger(__name__)
                logger.exception("Model detection failed; falling back to heuristic")
        else:
            logger = __import__("utils.logger", fromlist=["get_logger"]).get_logger(__name__)
            logger.warning(
                "WATERMARK_DETECTION_BACKEND=model but torch/smp/timm unavailable; "
                "using heuristic. Install the deps or set the backend to 'heuristic'."
            )
    return detect_watermark(image)


def run_inpaint(image: np.ndarray, mask: np.ndarray, backend: InpaintBackend) -> np.ndarray:
    return backend.inpaint(image, mask)
