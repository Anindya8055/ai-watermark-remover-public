// Phase 3: watermark editor — AI auto-detect, manual brush/rectangle/polygon/
// eraser masking, undo/redo, and the removal (inpainting) request.

(() => {
  const MAX_EDITOR_DIM = 1200;
  const MASK_COLOR = "255, 122, 48"; // matches --color-accent-orange
  const HISTORY_LIMIT = 25;

  const fileList = document.getElementById("file-list");
  const editorRoot = document.getElementById("editor-root");
  if (!fileList || !editorRoot) return;

  let overlay = null;
  let imageCanvas, maskCanvas, imgCtx, maskCtx;
  let currentTool = "brush";
  let brushSize = 24;
  let scale = 1; // editor canvas px -> natural image px
  let naturalWidth = 0;
  let naturalHeight = 0;
  let currentFileId = null;
  let currentFilename = "";

  let history = [];
  let historyIndex = -1;
  let isDrawing = false;
  let lastPoint = null;
  let preDragSnapshot = null;
  let polygonPoints = [];
  let lastFocusedBeforeOpen = null;

  function csrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.content : "";
  }

  const REQUEST_TIMEOUT_MS = 120000;

  async function fetchJson(url, options = {}) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    try {
      const resp = await fetch(url, { ...options, signal: controller.signal });
      let data;
      try {
        data = await resp.json();
      } catch (err) {
        throw new Error("The server returned an unexpected response. Please try again.");
      }
      if (!resp.ok) throw new Error(data.error || "Request failed.");
      return data;
    } catch (err) {
      if (err.name === "AbortError") {
        throw new Error("This is taking longer than expected. Please try again.");
      }
      if (err instanceof TypeError) {
        throw new Error("Network error — please check your connection and try again.");
      }
      throw err;
    } finally {
      clearTimeout(timeout);
    }
  }

  function buildModal() {
    overlay = document.createElement("div");
    overlay.className = "editor-overlay hidden";
    overlay.innerHTML = `
      <div class="editor-modal" role="dialog" aria-modal="true" aria-label="Watermark editor">
        <div class="editor-header">
          <h3>Remove Watermark</h3>
          <button type="button" class="editor-close" aria-label="Close editor">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none"><path d="M6 6l12 12M18 6 6 18" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
          </button>
        </div>
        <div class="editor-body">
          <div class="editor-toolbar" role="toolbar" aria-label="Masking tools">
            <button type="button" class="tool-btn active" data-tool="brush">Brush</button>
            <button type="button" class="tool-btn" data-tool="rect">Rectangle</button>
            <button type="button" class="tool-btn" data-tool="polygon">Polygon</button>
            <button type="button" class="tool-btn" data-tool="eraser">Eraser</button>
            <div class="toolbar-sep"></div>
            <label class="brush-size-control">
              Size
              <input type="range" id="brush-size" min="6" max="90" value="24" aria-label="Brush size">
            </label>
            <div class="toolbar-sep"></div>
            <button type="button" id="undo-btn" class="icon-btn" disabled>Undo</button>
            <button type="button" id="redo-btn" class="icon-btn" disabled>Redo</button>
            <button type="button" id="clear-mask-btn" class="icon-btn">Clear</button>
            <div class="toolbar-sep"></div>
            <button type="button" id="auto-detect-btn" class="btn btn-secondary btn-sm">✨ Auto-Detect Watermark</button>
          </div>
          <p id="detect-status" class="detect-status"></p>
          <div class="editor-canvas-wrap">
            <canvas id="image-canvas" aria-hidden="true"></canvas>
            <canvas id="mask-canvas" role="img"
                    aria-label="Watermark selection area. Use the toolbar above to mark the watermark with the brush, rectangle, or polygon tool, or click Auto-Detect Watermark."
                    tabindex="0"></canvas>
          </div>
          <div class="editor-footer">
            <label class="output-format-field">
              Output format
              <select id="output-format-select" class="select">
                <option value="png">PNG</option>
                <option value="jpg">JPG</option>
                <option value="webp">WEBP</option>
              </select>
            </label>
            <button type="button" id="remove-watermark-btn" class="btn btn-primary btn-lg">Remove Watermark</button>
          </div>
          <div id="editor-result" class="editor-result hidden"></div>
        </div>
      </div>
    `;
    editorRoot.appendChild(overlay);

    imageCanvas = overlay.querySelector("#image-canvas");
    maskCanvas = overlay.querySelector("#mask-canvas");
    imgCtx = imageCanvas.getContext("2d");
    maskCtx = maskCanvas.getContext("2d", { willReadFrequently: true });

    overlay.querySelector(".editor-close").addEventListener("click", closeEditor);
    overlay.addEventListener("click", (event) => {
      if (event.target === overlay) closeEditor();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !overlay.classList.contains("hidden")) closeEditor();
      trapFocus(event);
    });

    overlay.querySelectorAll("[data-tool]").forEach((btn) => {
      btn.addEventListener("click", () => selectTool(btn.dataset.tool));
    });

    overlay.querySelector("#brush-size").addEventListener("input", (event) => {
      brushSize = Number(event.target.value);
    });

    overlay.querySelector("#undo-btn").addEventListener("click", undo);
    overlay.querySelector("#redo-btn").addEventListener("click", redo);
    overlay.querySelector("#clear-mask-btn").addEventListener("click", clearMask);
    overlay.querySelector("#auto-detect-btn").addEventListener("click", runAutoDetect);
    overlay.querySelector("#remove-watermark-btn").addEventListener("click", runRemoval);

    maskCanvas.addEventListener("pointerdown", onPointerDown);
    maskCanvas.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    maskCanvas.addEventListener("dblclick", (event) => {
      if (currentTool === "polygon") finishPolygon();
      event.preventDefault();
    });
  }

  function selectTool(tool) {
    if (currentTool === "polygon" && tool !== "polygon") polygonPoints = [];
    currentTool = tool;
    overlay.querySelectorAll("[data-tool]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tool === tool);
    });
  }

  function pointFromEvent(event) {
    const rect = maskCanvas.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * maskCanvas.width;
    const y = ((event.clientY - rect.top) / rect.height) * maskCanvas.height;
    return { x, y };
  }

  function pushHistory() {
    const snapshot = maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
    history = history.slice(0, historyIndex + 1);
    history.push(snapshot);
    if (history.length > HISTORY_LIMIT) history.shift();
    historyIndex = history.length - 1;
    updateUndoRedoButtons();
  }

  function updateUndoRedoButtons() {
    overlay.querySelector("#undo-btn").disabled = historyIndex <= 0;
    overlay.querySelector("#redo-btn").disabled = historyIndex >= history.length - 1;
  }

  function undo() {
    if (historyIndex <= 0) return;
    historyIndex -= 1;
    maskCtx.putImageData(history[historyIndex], 0, 0);
    updateUndoRedoButtons();
  }

  function redo() {
    if (historyIndex >= history.length - 1) return;
    historyIndex += 1;
    maskCtx.putImageData(history[historyIndex], 0, 0);
    updateUndoRedoButtons();
  }

  function clearMask() {
    maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
    polygonPoints = [];
    pushHistory();
  }

  function onPointerDown(event) {
    if (currentTool === "polygon") {
      polygonPoints.push(pointFromEvent(event));
      drawPolygonPreview();
      return;
    }

    isDrawing = true;
    maskCanvas.setPointerCapture(event.pointerId);
    preDragSnapshot = maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
    lastPoint = pointFromEvent(event);

    if (currentTool === "brush" || currentTool === "eraser") {
      drawDot(lastPoint);
    }
  }

  function onPointerMove(event) {
    if (currentTool === "polygon") {
      if (polygonPoints.length) drawPolygonPreview(pointFromEvent(event));
      return;
    }
    if (!isDrawing) return;
    const point = pointFromEvent(event);

    if (currentTool === "brush" || currentTool === "eraser") {
      drawLine(lastPoint, point);
      lastPoint = point;
    } else if (currentTool === "rect") {
      maskCtx.putImageData(preDragSnapshot, 0, 0);
      drawRectPreview(lastPoint, point);
    }
  }

  function onPointerUp(event) {
    if (!isDrawing) return;
    isDrawing = false;

    if (currentTool === "rect" && lastPoint) {
      const point = pointFromEvent(event);
      maskCtx.putImageData(preDragSnapshot, 0, 0);
      commitRect(lastPoint, point);
    }

    lastPoint = null;
    preDragSnapshot = null;
    pushHistory();
  }

  function setDrawStyle(tool) {
    maskCtx.globalCompositeOperation = tool === "eraser" ? "destination-out" : "source-over";
    maskCtx.fillStyle = `rgba(${MASK_COLOR}, 0.55)`;
    maskCtx.strokeStyle = `rgba(${MASK_COLOR}, 0.55)`;
    maskCtx.lineJoin = "round";
    maskCtx.lineCap = "round";
    maskCtx.lineWidth = brushSize;
  }

  function drawDot(point) {
    setDrawStyle(currentTool);
    maskCtx.beginPath();
    maskCtx.arc(point.x, point.y, brushSize / 2, 0, Math.PI * 2);
    maskCtx.fill();
  }

  function drawLine(from, to) {
    setDrawStyle(currentTool);
    maskCtx.beginPath();
    maskCtx.moveTo(from.x, from.y);
    maskCtx.lineTo(to.x, to.y);
    maskCtx.stroke();
    drawDot(to);
  }

  function drawRectPreview(from, to) {
    setDrawStyle("brush");
    const x = Math.min(from.x, to.x);
    const y = Math.min(from.y, to.y);
    maskCtx.fillRect(x, y, Math.abs(to.x - from.x), Math.abs(to.y - from.y));
  }

  function commitRect(from, to) {
    drawRectPreview(from, to);
  }

  function drawPolygonPreview(cursor) {
    maskCtx.putImageData(
      history[historyIndex] || maskCtx.createImageData(maskCanvas.width, maskCanvas.height),
      0, 0
    );
    if (!polygonPoints.length) return;
    maskCtx.save();
    maskCtx.strokeStyle = `rgba(${MASK_COLOR}, 0.9)`;
    maskCtx.lineWidth = 2;
    maskCtx.beginPath();
    maskCtx.moveTo(polygonPoints[0].x, polygonPoints[0].y);
    polygonPoints.slice(1).forEach((p) => maskCtx.lineTo(p.x, p.y));
    if (cursor) maskCtx.lineTo(cursor.x, cursor.y);
    maskCtx.stroke();
    polygonPoints.forEach((p) => {
      maskCtx.beginPath();
      maskCtx.arc(p.x, p.y, 4, 0, Math.PI * 2);
      maskCtx.fillStyle = `rgba(${MASK_COLOR}, 1)`;
      maskCtx.fill();
    });
    maskCtx.restore();
  }

  function finishPolygon() {
    if (polygonPoints.length < 3) {
      polygonPoints = [];
      drawPolygonPreview();
      return;
    }
    setDrawStyle("brush");
    maskCtx.beginPath();
    maskCtx.moveTo(polygonPoints[0].x, polygonPoints[0].y);
    polygonPoints.slice(1).forEach((p) => maskCtx.lineTo(p.x, p.y));
    maskCtx.closePath();
    maskCtx.fill();
    polygonPoints = [];
    pushHistory();
  }

  function setDetectStatus(message, kind) {
    const el = overlay.querySelector("#detect-status");
    el.textContent = message;
    el.className = `detect-status${kind ? " " + kind : ""}`;
  }

  // Paint a server-returned mask (white = watermark on black, full image
  // resolution) onto the mask canvas as the editor's orange selection, so the
  // exact detected pixels — not coarse boxes — are what gets removed.
  function paintMaskFromDataUrl(maskUrl) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        const tmp = document.createElement("canvas");
        tmp.width = maskCanvas.width;
        tmp.height = maskCanvas.height;
        const tctx = tmp.getContext("2d");
        // The mask is a sharp binary (0/255) image. Default smoothed scaling
        // blurs thin strokes across pixels, which can push their peak value
        // below the threshold below and silently drop them from the mask
        // before it's ever sent back for removal. Nearest-neighbor keeps it
        // crisp regardless of the display/native resolution ratio.
        tctx.imageSmoothingEnabled = false;
        tctx.drawImage(img, 0, 0, tmp.width, tmp.height);
        const src = tctx.getImageData(0, 0, tmp.width, tmp.height);

        const existing = maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
        for (let i = 0; i < src.data.length; i += 4) {
          if (src.data[i] > 40) {
            existing.data[i] = 255;      // orange R (matches MASK_COLOR)
            existing.data[i + 1] = 122;  // G
            existing.data[i + 2] = 48;    // B
            existing.data[i + 3] = 140;   // ~0.55 alpha
          }
        }
        maskCtx.putImageData(existing, 0, 0);
        resolve();
      };
      img.onerror = () => resolve();
      img.src = maskUrl;
    });
  }

  async function runAutoDetect() {
    const btn = overlay.querySelector("#auto-detect-btn");
    btn.disabled = true;
    setDetectStatus("Analyzing image for watermarks…");

    try {
      const data = await fetchJson("/api/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRFToken": csrfToken() },
        body: JSON.stringify({ file_id: currentFileId }),
      });

      if (!data.found) {
        setDetectStatus(
          "No watermark detected automatically. Use the brush, rectangle, or polygon tool to select it manually.",
          "warning"
        );
        return;
      }

      // Prefer the precise per-pixel mask when the backend returns one (the
      // trained model does) — painting exact watermark pixels instead of
      // coarse bounding boxes is essential for tiled/diagonal-text watermarks,
      // where box fills would cover (and destroy) huge areas of real photo.
      if (data.mask_preview) {
        await paintMaskFromDataUrl(data.mask_preview);
      } else {
        data.candidates.forEach((c) => {
          setDrawStyle("brush");
          maskCtx.fillRect(c.x * scale, c.y * scale, c.width * scale, c.height * scale);
        });
      }
      pushHistory();

      if (data.tiled) {
        setDetectStatus(
          `Detected a repeated watermark pattern (${data.candidates.length} instances found across the image). ` +
          `Adjust the highlighted areas if needed, then click Remove Watermark.`,
          "success"
        );
      } else {
        const top = data.candidates[0];
        setDetectStatus(
          `Detected a likely ${top.type} watermark (${Math.round(top.confidence * 100)}% confidence). ` +
          `Adjust the highlighted area if needed, then click Remove Watermark.`,
          "success"
        );
      }
    } catch (err) {
      setDetectStatus(err.message || "Detection failed. Try selecting the area manually.", "warning");
    } finally {
      btn.disabled = false;
    }
  }

  async function runRemoval() {
    const hasMask = history.length > 0 && historyIndex >= 0 &&
      Array.from(history[historyIndex].data).some((v, i) => i % 4 === 3 && v > 0);
    if (!hasMask) {
      setDetectStatus("Select the watermark area first (auto-detect or a manual tool).", "warning");
      return;
    }

    const removeBtn = overlay.querySelector("#remove-watermark-btn");
    const resultEl = overlay.querySelector("#editor-result");
    const format = overlay.querySelector("#output-format-select").value;

    removeBtn.disabled = true;
    resultEl.classList.remove("hidden");
    resultEl.innerHTML = `
      <div class="editor-loading">
        <div class="spinner" aria-hidden="true"></div>
        <span>Removing watermark…</span>
      </div>
    `;

    try {
      const maskDataUrl = maskCanvas.toDataURL("image/png");
      const data = await fetchJson("/api/remove", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRFToken": csrfToken() },
        body: JSON.stringify({ file_id: currentFileId, mask: maskDataUrl, output_format: format }),
      });

      const originalSrc = document.querySelector(`[data-file-id="${currentFileId}"]`)?.dataset.objectUrl || "";
      resultEl.innerHTML = `
        <p class="result-meta">Done in ${(data.processing_ms / 1000).toFixed(1)}s • ${data.width}×${data.height} • ${data.format.toUpperCase()}</p>
        <div data-role="slider-mount"></div>
        <a class="btn btn-primary btn-lg btn-block" href="${data.download_url}" download>Download Result</a>
      `;
      if (window.WatermarkUI) {
        window.WatermarkUI.mountCompareSlider(
          resultEl.querySelector('[data-role="slider-mount"]'),
          originalSrc,
          data.preview_url
        );
      }

      // Mark this file as done in the list so the batch flow can skip it and
      // the user has a quick way back to the result without redoing the mask.
      const listItem = document.querySelector(`[data-file-id="${currentFileId}"]`);
      if (listItem) {
        listItem.dataset.resultId = data.result_id;
        listItem.dataset.downloadUrl = data.download_url;
      }
    } catch (err) {
      resultEl.innerHTML = `<p class="form-error">${err.message || "Watermark removal failed. Please try again."}</p>`;
    } finally {
      removeBtn.disabled = false;
    }
  }

  function loadImage(objectUrl) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = objectUrl;
    });
  }

  async function openEditor({ fileId, objectUrl, width, height, filename }) {
    if (!overlay) buildModal();

    currentFileId = fileId;
    currentFilename = filename;
    naturalWidth = width;
    naturalHeight = height;
    scale = Math.min(1, MAX_EDITOR_DIM / Math.max(width, height));
    const editorW = Math.round(width * scale);
    const editorH = Math.round(height * scale);

    imageCanvas.width = editorW;
    imageCanvas.height = editorH;
    maskCanvas.width = editorW;
    maskCanvas.height = editorH;

    const img = await loadImage(objectUrl);
    imgCtx.clearRect(0, 0, editorW, editorH);
    imgCtx.drawImage(img, 0, 0, editorW, editorH);
    maskCtx.clearRect(0, 0, editorW, editorH);

    history = [];
    historyIndex = -1;
    pushHistory();
    polygonPoints = [];
    selectTool("brush");
    setDetectStatus("");
    overlay.querySelector("#editor-result").classList.add("hidden");
    overlay.querySelector("#editor-result").innerHTML = "";

    lastFocusedBeforeOpen = document.activeElement;
    overlay.classList.remove("hidden");
    document.body.style.overflow = "hidden";
    overlay.querySelector(".editor-close").focus();
  }

  function closeEditor() {
    if (!overlay) return;
    overlay.classList.add("hidden");
    document.body.style.overflow = "";
    if (lastFocusedBeforeOpen && typeof lastFocusedBeforeOpen.focus === "function") {
      lastFocusedBeforeOpen.focus();
    }
  }

  function trapFocus(event) {
    if (event.key !== "Tab" || overlay.classList.contains("hidden")) return;
    const focusable = overlay.querySelectorAll(
      'button:not(:disabled), a[href], input:not(:disabled), select:not(:disabled), [tabindex]:not([tabindex="-1"])'
    );
    if (!focusable.length) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];

    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  }

  fileList.addEventListener("click", (event) => {
    const btn = event.target.closest('[data-role="edit"]');
    if (!btn) return;
    const item = btn.closest("[data-file-item]");
    if (!item || !item.dataset.fileId) return;

    openEditor({
      fileId: item.dataset.fileId,
      objectUrl: item.dataset.objectUrl,
      width: Number(item.dataset.width),
      height: Number(item.dataset.height),
      filename: item.dataset.filename,
    });
  });
})();
