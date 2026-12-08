// Phase 4: batch processing (auto-detect + remove across multiple uploaded
// images in one request) and "Download All as ZIP".

(() => {
  const REQUEST_TIMEOUT_MS = 5 * 60 * 1000; // batches of many images can take a while

  const fileList = document.getElementById("file-list");
  const batchActions = document.getElementById("batch-actions");
  const batchBtn = document.getElementById("batch-remove-btn");
  const batchLabel = batchBtn ? batchBtn.querySelector('[data-role="label"]') : null;
  const batchFormatSelect = document.getElementById("batch-output-format");
  const batchError = document.getElementById("batch-error");
  const downloadAllBtn = document.getElementById("download-all-btn");

  if (!fileList || !batchActions || !batchBtn) return;

  function csrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.content : "";
  }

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
        throw new Error("Batch processing is taking longer than expected. Please try again with fewer images.");
      }
      if (err instanceof TypeError) {
        throw new Error("Network error — please check your connection and try again.");
      }
      throw err;
    } finally {
      clearTimeout(timeout);
    }
  }

  function setItemStatus(item, status, label) {
    item.dataset.status = status;
    const statusEl = item.querySelector('[data-role="status"]');
    statusEl.textContent = label;
    statusEl.className = `file-status ${status}`;
  }

  function collectDoneResultIds() {
    return Array.from(fileList.querySelectorAll("[data-file-item]"))
      .map((item) => item.dataset.resultId)
      .filter(Boolean);
  }

  function refreshBatchUI() {
    const items = Array.from(fileList.querySelectorAll("[data-file-item]"));
    const uploadedCount = items.filter((i) => i.dataset.status === "uploaded").length;
    const doneIds = collectDoneResultIds();

    batchActions.classList.toggle("hidden", items.length < 2 && doneIds.length === 0);
    batchBtn.disabled = uploadedCount === 0;
    if (batchLabel) {
      batchLabel.textContent = uploadedCount > 0
        ? `Remove Watermarks from All (${uploadedCount})`
        : "Remove Watermarks from All";
    }

    if (doneIds.length > 0) {
      downloadAllBtn.classList.remove("hidden");
      downloadAllBtn.href = `/api/download-all?ids=${doneIds.join(",")}`;
    } else {
      downloadAllBtn.classList.add("hidden");
      downloadAllBtn.removeAttribute("href");
    }
  }

  async function runBatch() {
    const items = Array.from(fileList.querySelectorAll('[data-file-item][data-status="uploaded"]'));
    if (!items.length) return;

    const fileIds = items.map((item) => item.dataset.fileId);
    const format = batchFormatSelect.value;

    batchBtn.disabled = true;
    batchError.textContent = "";
    items.forEach((item) => setItemStatus(item, "processing", "Processing…"));
    if (batchLabel) batchLabel.textContent = `Processing ${items.length} image${items.length > 1 ? "s" : ""}…`;

    try {
      const data = await fetchJson("/api/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRFToken": csrfToken() },
        body: JSON.stringify({ file_ids: fileIds, output_format: format }),
      });

      data.results.forEach((result) => {
        const item = fileList.querySelector(`[data-file-id="${result.file_id}"]`);
        if (!item) return;

        if (result.success) {
          item.dataset.resultId = result.result_id;
          item.dataset.downloadUrl = result.download_url;
          const downloadBtn = item.querySelector('[data-role="download"]');
          downloadBtn.href = result.download_url;
          downloadBtn.hidden = false;
          setItemStatus(item, "done", "Done");
        } else {
          item.querySelector('[data-role="error"]').textContent = result.error;
          setItemStatus(item, "failed", "Needs manual edit");
        }
      });
    } catch (err) {
      batchError.textContent = err.message || "Batch processing failed. Please try again.";
      // Revert items back to "uploaded" so the user can retry.
      items.forEach((item) => {
        if (item.dataset.status === "processing") setItemStatus(item, "uploaded", "Uploaded");
      });
    } finally {
      batchBtn.disabled = false;
      refreshBatchUI();
    }
  }

  batchBtn.addEventListener("click", runBatch);

  const observer = new MutationObserver(refreshBatchUI);
  observer.observe(fileList, { childList: true, subtree: true, attributes: true, attributeFilter: ["data-status"] });
  refreshBatchUI();
})();
