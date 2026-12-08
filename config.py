"""Application configuration loaded from environment variables.

All tunables an admin might need to change for deployment live here:
upload limits, allowed formats, output quality, storage paths, AI model
path, processing timeout, batch limit, and theme colors used to seed the
CSS custom properties consumed by the templates.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    """Base configuration shared across environments."""

    SECRET_KEY: str = os.environ.get("SECRET_KEY", "dev-secret-key-change-me")

    # --- Storage paths -----------------------------------------------
    UPLOAD_FOLDER: Path = BASE_DIR / os.environ.get("UPLOAD_FOLDER", "uploads")
    OUTPUT_FOLDER: Path = BASE_DIR / os.environ.get("OUTPUT_FOLDER", "outputs")
    TEMP_FOLDER: Path = BASE_DIR / os.environ.get("TEMP_FOLDER", "temp")
    LOG_FOLDER: Path = BASE_DIR / os.environ.get("LOG_FOLDER", "logs")

    # --- Upload limits -------------------------------------------------
    MAX_UPLOAD_SIZE_MB: int = int(os.environ.get("MAX_UPLOAD_SIZE_MB", "50"))
    MAX_CONTENT_LENGTH: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    MAX_FILES_PER_BATCH: int = int(os.environ.get("MAX_FILES_PER_BATCH", "20"))

    # Pillow decompression-bomb guard: reject images above this many pixels.
    MAX_IMAGE_PIXELS: int = 8000 * 8000

    ALLOWED_INPUT_EXTENSIONS: frozenset[str] = frozenset(
        {"jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif"}
    )
    ALLOWED_OUTPUT_EXTENSIONS: frozenset[str] = frozenset({"jpg", "jpeg", "png", "webp"})

    # --- Output defaults -------------------------------------------------
    DEFAULT_OUTPUT_FORMAT: str = os.environ.get("DEFAULT_OUTPUT_FORMAT", "png")
    OUTPUT_QUALITY: int = int(os.environ.get("OUTPUT_QUALITY", "92"))  # JPEG/WEBP quality 1-100

    # --- Removal strategy -------------------------------------------------
    # "detect_inpaint" (default): the existing detect-a-mask-then-inpaint
    # pipeline (AI_MODEL_BACKEND below + face restoration). Treats the masked
    # region as fully missing and reconstructs plausible replacement content
    # -- correct for opaque covers, but discards real recoverable detail on
    # semi-transparent watermarks (the common case), which is why a large
    # watermark over a face or fine background texture (e.g. a distant
    # mountain silhouette) can come out melted/hazier than the source.
    # "reconstruction": a single model trained end-to-end on (watermarked,
    # clean) image pairs to directly predict the clean image, recovering
    # real underlying pixels instead of hallucinating a replacement. Needs
    # ai/weights/watermark_removal_net.pth (train via notebooks/
    # watermark_reconstruction_colab.ipynb) -- falls back to raising a clear
    # error if the checkpoint is missing, it does NOT silently use the old
    # pipeline, so a misconfiguration is obvious rather than a silent quality
    # regression.
    REMOVAL_BACKEND: str = os.environ.get("REMOVAL_BACKEND", "detect_inpaint")

    # --- AI / inpainting (used when REMOVAL_BACKEND=detect_inpaint) -------------------------------------------------
    # "lama" (default) is deep-learning inpainting via torch — texture-aware,
    # fast (seconds on CPU), no visible smearing on complex backgrounds.
    # "sd" is Stable Diffusion inpainting — noticeably higher quality
    # reconstruction (hallucinates plausible detail LaMa can't), but each
    # image takes several DIFFUSION_STEPS forward passes through a much
    # bigger network: expect ~2-6 minutes per image on CPU (no GPU
    # acceleration configured). "opencv" is the classical Telea fallback (no
    # torch dependency, near-instant, but visibly blurs anything but small
    # watermarks on flat backgrounds) for deployments that can't install torch.
    AI_MODEL_BACKEND: str = os.environ.get("AI_MODEL_BACKEND", "lama")
    AI_MODEL_PATH: Path = BASE_DIR / os.environ.get("AI_MODEL_PATH", "ai/weights")
    PROCESSING_TIMEOUT_SECONDS: int = int(os.environ.get("PROCESSING_TIMEOUT_SECONDS", "120"))

    # --- Stable Diffusion inpainting (AI_MODEL_BACKEND=sd) -------------------------------------------------
    # Runwayml's SD 1.5 inpainting checkpoint — the standard, well-tested
    # choice; downloads ~4-5GB to the HuggingFace cache on first use.
    SD_INPAINT_MODEL: str = os.environ.get("SD_INPAINT_MODEL", "runwayml/stable-diffusion-inpainting")
    # Fewer steps = faster but lower quality; 20 is a reasonable CPU-feasible
    # middle ground (default pipelines often use 50).
    SD_INPAINT_STEPS: int = int(os.environ.get("SD_INPAINT_STEPS", "20"))
    SD_INPAINT_GUIDANCE: float = float(os.environ.get("SD_INPAINT_GUIDANCE", "7.5"))
    # SD inpainting works at a fixed square resolution internally; the result
    # is composited back into the original image at full resolution so this
    # doesn't limit output quality, only how much detail the model "sees"
    # while reconstructing.
    SD_INPAINT_RESOLUTION: int = int(os.environ.get("SD_INPAINT_RESOLUTION", "512"))

    # --- Face restoration (post-inpainting quality fix) -------------------------------------------------
    # LaMa/SD inpainting has no notion of face structure, so a watermark
    # removal mask crossing a face can come out visibly disfigured (melted
    # nose/mouth). This detects any face in the inpainted output and repaints
    # a structurally coherent one; only the repainted pixels that also fall
    # inside the removal mask are kept, so untouched parts of the photo --
    # including untouched faces -- are never altered. No-ops automatically if
    # the backend package isn't installed or no face is found.
    FACE_RESTORE_ENABLED: bool = _bool(os.environ.get("FACE_RESTORE_ENABLED"), True)
    # "codeformer" (default) keeps more natural skin texture than "gfpgan",
    # which tends to over-smooth faces into a plastic/AI look.
    FACE_RESTORE_BACKEND: str = os.environ.get("FACE_RESTORE_BACKEND", "codeformer")
    # CodeFormer's quality/fidelity tradeoff: 0 = smoother, more generated
    # detail; 1 = sharper, closer to the (degraded) input. 0.5 is CodeFormer's
    # own recommended default for real-world photos.
    FACE_RESTORE_FIDELITY: float = float(os.environ.get("FACE_RESTORE_FIDELITY", "0.5"))
    # Absolute path to the main face-restoration checkpoint (codeformer.pth or
    # GFPGANv1.3.pth depending on FACE_RESTORE_BACKEND). Auxiliary detection/
    # parsing weights download automatically to the package's own install
    # location the first time a backend runs (~200MB, one-time, NOT affected
    # by this path) -- keep the venv itself off a nearly-full drive if that
    # matters for your deployment.
    FACE_RESTORE_MODEL_PATH: str = os.environ.get(
        "FACE_RESTORE_MODEL_PATH", str(AI_MODEL_PATH / "codeformer.pth")
    )
    FACE_RESTORE_MODEL_URL: str = os.environ.get(
        "FACE_RESTORE_MODEL_URL",
        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth",
    )

    # --- Watermark detection -------------------------------------------------
    # "model" (default) uses a trained SegFormer(MIT-B5) segmentation network
    # that outputs a precise per-pixel watermark mask — reliably ignores
    # natural photo texture (snow, rock, foliage) that the classical
    # "heuristic" backend false-fires on. Falls back to "heuristic"
    # automatically if torch / the model weights aren't available.
    WATERMARK_DETECTION_BACKEND: str = os.environ.get("WATERMARK_DETECTION_BACKEND", "model")
    # ~323MB SegFormer(MIT-B5) U-Net weights, downloaded to AI_MODEL_PATH on
    # first use. Overridable so an offline deployment can point at a local file.
    DETECTION_MODEL_URL: str = os.environ.get(
        "DETECTION_MODEL_URL",
        "https://pub-1039b7ab1ee541c1a1f5ff68ddc309ce.r2.dev/best_watermark_model_mit_b5_best.pth",
    )
    DETECTION_MODEL_MAX_DIM: int = int(os.environ.get("DETECTION_MODEL_MAX_DIM", "768"))
    DETECTION_MODEL_THRESHOLD: float = float(os.environ.get("DETECTION_MODEL_THRESHOLD", "0.5"))
    # Multi-scale test-time augmentation: run the detector at several scales +
    # a contrast-enhanced pass and union the results, to catch faint/low-
    # contrast watermarks (e.g. a light logo over bright water) that a single
    # pass misses. ~3x slower detection; disable for fastest single-pass.
    DETECTION_MODEL_MULTISCALE: bool = _bool(os.environ.get("DETECTION_MODEL_MULTISCALE"), True)
    # The contrast-enhanced (CLAHE) pass only counts where the normal passes
    # already show at least this much signal — blocks CLAHE from hallucinating
    # watermarks out of busy texture (measured: real strokes >= ~0.05, texture
    # hallucinations <= ~0.02).
    DETECTION_CLAHE_GATE: float = float(os.environ.get("DETECTION_CLAHE_GATE", "0.05"))

    # --- Retention / cleanup -------------------------------------------------
    FILE_RETENTION_MINUTES: int = int(os.environ.get("FILE_RETENTION_MINUTES", "60"))
    CLEANUP_INTERVAL_MINUTES: int = int(os.environ.get("CLEANUP_INTERVAL_MINUTES", "15"))

    # --- Sessions / cookies -------------------------------------------------
    SESSION_COOKIE_HTTPONLY: bool = True
    SESSION_COOKIE_SAMESITE: str = "Lax"
    SESSION_COOKIE_SECURE: bool = _bool(os.environ.get("SESSION_COOKIE_SECURE"), False)
    PERMANENT_SESSION_LIFETIME: int = int(os.environ.get("SESSION_LIFETIME_MINUTES", "120")) * 60

    # --- Rate limiting -------------------------------------------------
    RATE_LIMIT_DEFAULT: str = os.environ.get("RATE_LIMIT_DEFAULT", "200 per hour")
    RATE_LIMIT_UPLOAD: str = os.environ.get("RATE_LIMIT_UPLOAD", "20 per minute")
    RATE_LIMIT_PROCESS: str = os.environ.get("RATE_LIMIT_PROCESS", "15 per minute")

    # Origins allowed to call /api/* cross-origin when embedded elsewhere
    # (e.g. as a widget on fastclippingpath.com served from a different subdomain).
    # Comma-separated; empty means same-origin only (no CORS headers added).
    CORS_ALLOWED_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.environ.get("CORS_ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    ]

    # Set to true when running behind a reverse proxy (nginx/Apache) that sets
    # X-Forwarded-For / X-Forwarded-Proto / X-Forwarded-Prefix.
    TRUST_PROXY: bool = _bool(os.environ.get("TRUST_PROXY"), False)

    # --- Site metadata (used by SEO tags / templates) -------------------------------------------------
    SITE_NAME: str = os.environ.get("SITE_NAME", "FastClippingPath")
    SITE_URL: str = os.environ.get("SITE_URL", "https://fastclippingpath.com")
    TOOL_PATH: str = os.environ.get("TOOL_PATH", "/tools/ai-watermark-remover")

    # --- Theme (seeds CSS custom properties via layout.html) -------------------------------------------------
    THEME_COLOR_PRIMARY: str = os.environ.get("THEME_COLOR_PRIMARY", "#1a5cff")
    THEME_COLOR_PRIMARY_DARK: str = os.environ.get("THEME_COLOR_PRIMARY_DARK", "#0f3fc4")
    THEME_COLOR_ACCENT: str = os.environ.get("THEME_COLOR_ACCENT", "#10b981")
    THEME_COLOR_ACCENT_ORANGE: str = os.environ.get("THEME_COLOR_ACCENT_ORANGE", "#ff7a30")

    @classmethod
    def ensure_storage_dirs(cls) -> None:
        for folder in (cls.UPLOAD_FOLDER, cls.OUTPUT_FOLDER, cls.TEMP_FOLDER, cls.LOG_FOLDER):
            folder.mkdir(parents=True, exist_ok=True)


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False
    SESSION_COOKIE_SECURE = True


class TestingConfig(Config):
    TESTING = True
    DEBUG = True


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
}


def get_config() -> type[Config]:
    env = os.environ.get("FLASK_ENV", "development")
    return CONFIG_MAP.get(env, DevelopmentConfig)
