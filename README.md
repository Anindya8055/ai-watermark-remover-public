# AI Watermark Remover

![Watermark Remover](docs/cover.jpg)


A self-hosted Flask tool that removes watermarks from images using AI-assisted detection
and inpainting — automatic detection plus manual brush/rectangle/polygon/eraser tools,
batch processing, and ZIP downloads. Built to run as a sibling tool alongside
[Image Converter](../README.md) on fastclippingpath.com — same theme, same
architecture pattern, own Flask process.

## Screenshots

**Upload an image**

![Upload an image](docs/screenshots/upload.jpg)

**Brush over the watermark**

![Brush over the watermark](docs/screenshots/mask.jpg)

**Before and after**

![Before and after](docs/screenshots/result.jpg)

## Stack

Python 3.12+, Flask, PyTorch, OpenCV, Pillow, NumPy, vanilla HTML/CSS/ES6 (no frontend
framework, no build step).

## How watermark removal works

1. **Detection** (`POST /api/detect`) uses a **trained segmentation model** by default
   (`WATERMARK_DETECTION_BACKEND=model`): a SegFormer (MIT-B5) U-Net trained specifically
   to output a precise per-pixel mask of visible logo/text watermarks
   (`ai/detection_model.py`, architecture + weights from the MIT-licensed
   [Diffusion-Dynamics/watermark-segmentation](https://github.com/Diffusion-Dynamics/watermark-segmentation)
   project). Crucially, it **ignores natural photo texture** — snow grain, rock, foliage —
   because it was trained to tell "overlay added on top" from "content that was always
   there", the exact distinction a heuristic cannot make. A `heuristic` backend
   (edge/contrast clustering, `ai/inference.py`) remains available for deployments that
   can't install torch, and the app **falls back to it automatically** if the model deps
   or weights are unavailable. The ~323MB model weights download to `ai/weights/` on first
   detection.
2. **Manual selection** (brush, rectangle, polygon, eraser, undo/redo in the in-browser
   editor) is the reliable fallback for anything auto-detection misses — it's a
   first-class tool, not an afterthought. Auto-detect paints its result as an editable
   mask, so you can refine it before removing.
3. **Removal** (`POST /api/remove`) runs **LaMa deep-inpainting** by default
   (`AI_MODEL_BACKEND=lama`, via `simple-lama-inpainting` + torch, `ai/model.py`) —
   texture-aware reconstruction, not pixel-propagation blur. This matters: classical
   inpainting (the `opencv` backend, still available as a no-torch fallback) produces an
   obvious smeared blob on anything but a small watermark over a flat background — logos
   over water, foliage, or any textured surface come out visibly fake. LaMa reconstructs
   the actual texture pattern instead. It's slower on CPU (several seconds per image
   instead of milliseconds) and needs torch (~1-2GB), which is why the lightweight
   fallback still exists for constrained deployments.

## Local development

```bash
python -m venv venv
source venv/Scripts/activate   # Windows Git Bash; use venv\Scripts\activate.bat on cmd

# CPU-only torch build (~200MB) instead of the multi-GB default CUDA wheel:
pip install torch --index-url https://download.pytorch.org/whl/cpu
# simple-lama-inpainting pins an old numpy with no prebuilt wheel for newer
# Python versions — install without deps, since numpy/opencv/pillow below
# already satisfy everything it actually imports:
pip install simple-lama-inpainting --no-deps

pip install -r requirements.txt
cp .env.example .env            # adjust SECRET_KEY etc.
python app.py                   # http://127.0.0.1:5050
```

On first use each model downloads its weights once: the ~323MB detection model to
`ai/weights/` (on the first Auto-Detect) and the ~200MB LaMa inpainting model to the
torch hub cache (`~/.cache/torch/hub/checkpoints`, on the first Remove). Each takes a few extra seconds; every
request after that reuses the cached weights and a warm in-process model instance.

> This tool shares its Python environment/dependency set with the sibling Image
> Converter project when developed side-by-side; if running standalone, the venv above
> is self-contained.

## Fine-tuning detection on your own watermark styles

The stock detection model only knows the watermark styles it was trained on. If
auto-detect misses a style you care about (verified via
`python -m scripts.eval_detection` against real files in `test_images/`), you can
fine-tune it locally — no GPU required:

1. Put ~100+ diverse clean background photos in `scripts/train_bg/`.
2. Put your real watermarked files in `test_images/` (they become the validation set).
3. Adjust the style generators in `scripts/wm_dataset.py` to resemble your watermarks
   (script fonts, faint corner logos, tiled caps are included).
4. `python -m scripts.finetune_wm` — trains decoder-only (~1-2h CPU), validating
   against your real files every 50 steps and keeping the best checkpoint.
5. Copy `scripts/wm_finetuned.pth` to `ai/weights/watermark_seg_finetuned.pth`.
   The detector automatically prefers that file; delete it to revert to stock weights.

This exact workflow took the bundled model from *zero* signal on a faint corner
logo and a cursive script watermark to detecting both, without adding false
positives on clean images (the training loss penalizes them explicitly).

## Tests

```bash
python -m pytest -q
```

Covers content-sniffing upload validation (spoofed extensions, corrupt files,
decompression-bomb guard), filename/path-traversal safety, and a full integration flow
through Flask's test client: upload → detect → remove → download, plus batch
(partial-failure handling) and ZIP download.

## Project structure

```
app.py          Application factory: CSRF, rate limiting, security headers, scheduler
config.py       All tunables, sourced from environment variables
wsgi.py         Production WSGI entrypoint (gunicorn/waitress target: wsgi:app)
routes/         HTTP layer only — request parsing, response shaping
services/       Orchestration: upload_service, process_service (in-memory registries + TTL)
ai/             model.py (backend selection), inference.py (detection heuristic +
                inpainting call), preprocessing.py (mask decode/encode, image I/O)
utils/          validators (content-sniffing), file_manager (secure naming/paths),
                exceptions, logger, cleanup (retention sweep)
models/         Dataclasses shared across services/routes
static/js/      upload.js (drag-drop/paste/progress), editor.js (canvas masking tools +
                detect/remove), batch.js (multi-image processing + ZIP),
                compare-slider.js (before/after drag slider), main.js (button ripple)
tests/          pytest suite (validators, file_manager, full integration flow)
```

## Configuration

All configuration lives in `config.py`, sourced from environment variables (see
`.env.example`). Key settings:

| Variable | Purpose |
|---|---|
| `SECRET_KEY` | Flask session/CSRF signing key — set a real random value in production |
| `MAX_UPLOAD_SIZE_MB` / `MAX_FILES_PER_BATCH` | Upload and batch limits |
| `DEFAULT_OUTPUT_FORMAT` / `OUTPUT_QUALITY` | Default download format and JPEG/WEBP quality |
| `AI_MODEL_BACKEND` | `lama` (default, deep-learning inpainting, needs torch) or `opencv` (classical, no-torch fallback — visibly blurs textured backgrounds) |
| `PROCESSING_TIMEOUT_SECONDS` | Soft budget for detection/removal (not a hard kill switch — see Troubleshooting) |
| `FILE_RETENTION_MINUTES` / `CLEANUP_INTERVAL_MINUTES` | How long uploads/results live before the background cleanup job purges them |
| `CORS_ALLOWED_ORIGINS` | Comma-separated origins allowed to call `/api/*` cross-origin (empty = same-origin only) |
| `TRUST_PROXY` | Set `True` when behind nginx/Apache so `X-Forwarded-*` headers are honored |
| `RATE_LIMIT_UPLOAD` / `RATE_LIMIT_PROCESS` | Per-IP rate limits on upload vs. CPU-bound detect/remove/batch endpoints |

## API endpoints

| Endpoint | Description |
|---|---|
| `POST /api/upload` | Upload one or more images (multipart `files` field) |
| `DELETE /api/upload/<file_id>` | Discard an uploaded file |
| `POST /api/detect` | Run automatic watermark detection on an uploaded file |
| `POST /api/remove` | Inpaint a mask (from detection or manual selection) |
| `POST /api/batch` | Auto-detect + remove across multiple file_ids in one request |
| `GET /api/preview/<file_id>` | Inline preview of an uploaded image |
| `GET /api/preview/result/<result_id>` | Inline preview of a processed result |
| `GET /api/download/<result_id>` | Download a single processed image |
| `GET /api/download-all?ids=a,b,c` | Download several results as one ZIP |
| `GET /health` | Liveness check |
| `GET /robots.txt`, `GET /sitemap.xml` | SEO |

## Security

- Uploads are validated by **content-sniffing magic bytes**, not the client-supplied
  extension/MIME type (`utils/validators.py`) — a `.png` that isn't really a PNG is
  rejected even if the extension and declared MIME type both claim otherwise.
- Pillow decompression-bomb guard (`MAX_IMAGE_PIXELS`) rejects abnormally large images
  before they're processed.
- All storage uses server-generated UUID filenames; the original filename is only ever
  used for display and download names, and is passed through `secure_filename()` before
  being used as a ZIP archive entry name (prevents zip-slip on extraction).
- CSRF protection (Flask-WTF) on all state-changing requests; rate limiting
  (Flask-Limiter) on upload and on the CPU-bound detect/remove/batch/download-all
  endpoints.
- Security headers: CSP (with `frame-ancestors` scoped to fastclippingpath.com for
  embedding), `X-Content-Type-Options`, `Referrer-Policy`, `Permissions-Policy`, and HSTS
  in production.
- Background retention sweep (APScheduler) purges uploaded/processed files after
  `FILE_RETENTION_MINUTES`.

## Production deployment

### Docker

```bash
docker build -t ai-watermark-remover .
docker run -p 8000:8000 --env-file .env ai-watermark-remover
```

The container runs `gunicorn` via `gunicorn.conf.py` as a non-root user, with a
`/health` healthcheck baked in.

**Known constraint:** upload/result metadata is tracked in in-process memory
(`services/upload_service.py`, `services/process_service.py`), not a shared store. Keep
`GUNICORN_WORKERS=1` (the default) — scaling to multiple worker processes will cause
`/api/preview`, `/api/remove`, and `/api/download` to intermittently 404 depending on
which worker handled the preceding `/api/upload`. Scale concurrency via
`GUNICORN_THREADS` instead. Move that state to Redis/SQLite before running multiple
worker processes or multiple container replicas.

### Windows (no gunicorn support)

`requirements.txt` installs `waitress` instead of `gunicorn` on Windows automatically.
Serve production-style with:

```bash
waitress-serve --host=0.0.0.0 --port=8000 wsgi:app
```

### Reverse proxy / embedding on fastclippingpath.com

- Set `TRUST_PROXY=True` and have your proxy forward `X-Forwarded-For`,
  `X-Forwarded-Proto`, `X-Forwarded-Host`, and `X-Forwarded-Prefix` (if mounting under
  a sub-path like `/tools/ai-watermark-remover`, matching `TOOL_PATH`).
- If the tool is served from a different origin than the parent site and called via
  JS `fetch()`, set `CORS_ALLOWED_ORIGINS` to the parent site's origin(s).
- The CSP's `frame-ancestors` directive (`app.py`) already allows framing from
  `fastclippingpath.com` — update it if the embedding domain changes.
- Nginx should also enforce `client_max_body_size` matching `MAX_UPLOAD_SIZE_MB`.
- Update `SITE_URL` / `TOOL_PATH` in `.env` — they drive canonical URLs, Open Graph tags,
  `robots.txt`, and `sitemap.xml`.

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `ModuleNotFoundError: cv2`, `numpy`, or `torch` | `pip install -r requirements.txt`, plus the two extra `pip install` commands in Local development above — `torch` and `simple-lama-inpainting` need special install flags and won't resolve correctly from a plain `pip install -r requirements.txt` alone |
| First detect/remove request hangs for a while / large download in the logs | Expected once per machine — the ~323MB detection model (to `ai/weights/`) and ~200MB LaMa weights (to the torch hub cache) download on first use. Subsequent requests reuse the cached weights |
| Auto-detect finds nothing on the model backend | The trained model targets typical visible logo/text watermarks; it won't flag arbitrary marks (hand-drawn annotations, etc.). Refine with the brush/rectangle/polygon tools — auto-detect's result is an editable mask. If torch/smp/timm or the weights are missing it silently falls back to the weaker `heuristic` backend (check logs) |
| `/api/preview` or `/api/download` returns 404 after a successful upload | If running multiple gunicorn workers, this is the in-memory-state constraint above — set `GUNICORN_WORKERS=1` |
| Removal takes several seconds per image | Expected with the default `lama` backend on CPU — that's the cost of texture-aware inpainting instead of a blurred smear. Set `AI_MODEL_BACKEND=opencv` to trade quality for near-instant (but visibly blurrier) results. There's no hard timeout kill-switch on `PROCESSING_TIMEOUT_SECONDS` yet — very large batches of very large images can take a while synchronously |
| 413 error on upload | File exceeds `MAX_UPLOAD_SIZE_MB` (default 50MB) |
| CSRF errors from a custom frontend | Send the token from the `<meta name="csrf-token">` tag as an `X-CSRFToken` header on every POST/DELETE |

## Logging

Rotating logs at `logs/app.log` (info+) and `logs/error.log` (error+). No `print()`
anywhere in the codebase.
