// Phase 2: upload system — drag & drop, browse, paste, mobile upload,
// client-side validation, per-file progress, and error handling.

(() => {
  const ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif"];
  const MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024;
  const MAX_FILES_PER_BATCH = 20;

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const uploadError = document.getElementById("upload-error");
  const filesCard = document.getElementById("files-card");
  const fileList = document.getElementById("file-list");
  const progressSummary = document.getElementById("progress-summary");
  const overallProgressFill = document.getElementById("progress-bar-fill");
  const clearFilesBtn = document.getElementById("clear-files");
  const itemTemplate = document.getElementById("file-item-template");

  if (!dropzone || !fileInput) return;

  // localId -> { file, xhr, status, progress, fileId, objectUrl, el }
  const entries = new Map();
  let idCounter = 0;

  function csrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.content : "";
  }

  function showUploadError(message) {
    uploadError.textContent = message;
    if (message) {
      setTimeout(() => {
        if (uploadError.textContent === message) uploadError.textContent = "";
      }, 6000);
    }
  }

  function extensionOf(filename) {
    const parts = filename.split(".");
    return parts.length > 1 ? parts.pop().toLowerCase() : "";
  }

  function formatSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function validateClientSide(file) {
    const ext = extensionOf(file.name);
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      return `"${file.name}" has an unsupported format. Use JPG, PNG, WEBP, BMP, or TIFF.`;
    }
    if (file.size === 0) {
      return `"${file.name}" is empty.`;
    }
    if (file.size > MAX_FILE_SIZE_BYTES) {
      return `"${file.name}" exceeds the 50MB size limit.`;
    }
    return null;
  }

  function setDropzoneActive(active) {
    dropzone.classList.toggle("dragover", active);
  }

  function updateOverallProgress() {
    const list = Array.from(entries.values());
    if (!list.length) {
      filesCard.classList.add("hidden");
      return;
    }
    filesCard.classList.remove("hidden");

    const total = list.length;
    const done = list.filter((e) => e.status === "uploaded" || e.status === "failed").length;
    const uploading = list.filter((e) => e.status === "uploading").length;
    const avgProgress = list.reduce((sum, e) => sum + (e.progress || 0), 0) / total;

    const clampedProgress = Math.min(100, avgProgress);
    overallProgressFill.style.width = `${clampedProgress}%`;
    const progressTrack = document.getElementById("progress-bar-track");
    if (progressTrack) progressTrack.setAttribute("aria-valuenow", String(Math.round(clampedProgress)));

    if (done === total) {
      const failedCount = list.filter((e) => e.status === "failed").length;
      progressSummary.textContent = failedCount
        ? `${total - failedCount} of ${total} uploaded (${failedCount} failed)`
        : `${total} of ${total} uploaded`;
    } else if (uploading > 0) {
      progressSummary.textContent = `Uploading ${done + 1} of ${total}…`;
    } else {
      progressSummary.textContent = `${total} file${total > 1 ? "s" : ""} queued`;
    }
  }

  function setItemStatus(entry, status, label) {
    entry.status = status;
    entry.el.dataset.status = status;
    entry.el.querySelector('[data-role="status"]').textContent = label;
    entry.el.querySelector('[data-role="status"]').className = `file-status ${status}`;
  }

  function removeEntry(localId) {
    const entry = entries.get(localId);
    if (!entry) return;
    if (entry.xhr && entry.status === "uploading") {
      entry.xhr.abort();
    }
    if (entry.objectUrl) URL.revokeObjectURL(entry.objectUrl);
    if (entry.fileId) {
      // Best-effort cleanup on the server; ignore failures (file may already be gone).
      fetch(`/api/upload/${entry.fileId}`, {
        method: "DELETE",
        headers: { "X-CSRFToken": csrfToken() },
      }).catch(() => {});
    }
    entry.el.remove();
    entries.delete(localId);
    updateOverallProgress();
  }

  function uploadEntry(entry) {
    const formData = new FormData();
    formData.append("files", entry.file);

    const xhr = new XMLHttpRequest();
    entry.xhr = xhr;
    setItemStatus(entry, "uploading", "Uploading…");

    xhr.upload.addEventListener("progress", (event) => {
      if (!event.lengthComputable) return;
      entry.progress = (event.loaded / event.total) * 100;
      entry.el.querySelector('[data-role="progress-fill"]').style.width = `${entry.progress}%`;
      updateOverallProgress();
    });

    xhr.addEventListener("load", () => {
      let payload;
      try {
        payload = JSON.parse(xhr.responseText);
      } catch (err) {
        payload = null;
      }

      const result = payload && payload.files && payload.files[0];
      if (xhr.status >= 200 && xhr.status < 300 && result && result.success) {
        entry.fileId = result.file_id;
        entry.progress = 100;
        entry.el.querySelector('[data-role="progress-fill"]').style.width = "100%";
        entry.el.querySelector('[data-role="details"]').textContent =
          `${result.width}×${result.height} • ${formatSize(result.size_bytes)} • ${result.format.toUpperCase()}`;
        setItemStatus(entry, "uploaded", "Uploaded");

        // Exposed via dataset (not shared JS state) so editor.js can pick this
        // file up purely through event delegation on #file-list.
        entry.el.dataset.fileId = result.file_id;
        entry.el.dataset.objectUrl = entry.objectUrl;
        entry.el.dataset.width = result.width;
        entry.el.dataset.height = result.height;
        entry.el.dataset.filename = entry.file.name;
      } else {
        const message = (result && result.error) || (payload && payload.error) || "Upload failed.";
        entry.el.querySelector('[data-role="error"]').textContent = message;
        setItemStatus(entry, "failed", "Failed");
      }
      updateOverallProgress();
    });

    xhr.addEventListener("error", () => {
      entry.el.querySelector('[data-role="error"]').textContent =
        "Network error — please check your connection and try again.";
      setItemStatus(entry, "failed", "Failed");
      updateOverallProgress();
    });

    xhr.addEventListener("abort", () => {
      setItemStatus(entry, "failed", "Cancelled");
      updateOverallProgress();
    });

    xhr.open("POST", "/api/upload");
    xhr.setRequestHeader("X-CSRFToken", csrfToken());
    xhr.send(formData);
  }

  function addFiles(fileListLike) {
    const incoming = Array.from(fileListLike);
    if (!incoming.length) return;

    if (entries.size + incoming.length > MAX_FILES_PER_BATCH) {
      showUploadError(`You can upload up to ${MAX_FILES_PER_BATCH} images at once.`);
      return;
    }

    incoming.forEach((file) => {
      const error = validateClientSide(file);
      if (error) {
        showUploadError(error);
        return;
      }

      const localId = `f${++idCounter}`;
      const fragment = itemTemplate.content.cloneNode(true);
      const el = fragment.querySelector("[data-file-item]");
      el.dataset.localId = localId;
      el.dataset.status = "pending";

      const objectUrl = URL.createObjectURL(file);
      const thumb = el.querySelector('[data-role="thumb"]');
      thumb.alt = file.name;
      thumb.addEventListener("error", () => thumb.classList.add("hidden"), { once: true });
      thumb.src = objectUrl;

      el.querySelector('[data-role="name"]').textContent = file.name;
      el.querySelector('[data-role="details"]').textContent = formatSize(file.size);

      el.querySelector('[data-role="remove"]').addEventListener("click", () => removeEntry(localId));

      fileList.appendChild(el);

      const entry = { file, status: "pending", progress: 0, objectUrl, el };
      entries.set(localId, entry);
      updateOverallProgress();
      uploadEntry(entry);
    });

    fileInput.value = "";
  }

  // --- Browse / click-to-upload -----------------------------------------------
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("click", (event) => event.stopPropagation());
  fileInput.addEventListener("change", () => addFiles(fileInput.files));

  // --- Drag & drop -----------------------------------------------
  ["dragenter", "dragover"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      event.stopPropagation();
      setDropzoneActive(true);
    });
  });

  ["dragleave", "dragend"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      setDropzoneActive(false);
    });
  });

  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    event.stopPropagation();
    setDropzoneActive(false);
    if (event.dataTransfer && event.dataTransfer.files.length) {
      addFiles(event.dataTransfer.files);
    }
  });

  // --- Paste (Ctrl+V) -----------------------------------------------
  document.addEventListener("paste", (event) => {
    const items = event.clipboardData && event.clipboardData.items;
    if (!items) return;
    const imageFiles = Array.from(items)
      .filter((item) => item.kind === "file" && item.type.startsWith("image/"))
      .map((item) => item.getAsFile())
      .filter(Boolean);
    if (imageFiles.length) addFiles(imageFiles);
  });

  // --- Clear all -----------------------------------------------
  clearFilesBtn.addEventListener("click", () => {
    Array.from(entries.keys()).forEach(removeEntry);
    showUploadError("");
  });
})();
