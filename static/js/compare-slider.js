// Reusable before/after drag slider. Exposes window.WatermarkUI.mountCompareSlider.
(() => {
  function mountCompareSlider(container, beforeSrc, afterSrc) {
    container.innerHTML = `
      <div class="compare-slider" data-role="compare-slider">
        <img class="compare-img compare-after" src="${afterSrc}" alt="Watermark removed" loading="lazy">
        <div class="compare-before-wrap" data-role="before-wrap">
          <img class="compare-img compare-before" src="${beforeSrc}" alt="Original with watermark" loading="lazy">
        </div>
        <div class="compare-handle" data-role="handle" tabindex="0" role="slider"
             aria-label="Drag to compare before and after" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50">
          <span class="compare-handle-grip">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none"><path d="m9 6-6 6 6 6M15 6l6 6-6 6" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
          </span>
        </div>
        <span class="compare-badge compare-badge-before">Before</span>
        <span class="compare-badge compare-badge-after">After</span>
      </div>
    `;

    const slider = container.querySelector('[data-role="compare-slider"]');
    const beforeWrap = container.querySelector('[data-role="before-wrap"]');
    const handle = container.querySelector('[data-role="handle"]');
    let dragging = false;

    function setPosition(percent) {
      const clamped = Math.min(100, Math.max(0, percent));
      beforeWrap.style.width = `${clamped}%`;
      handle.style.left = `${clamped}%`;
      handle.setAttribute("aria-valuenow", String(Math.round(clamped)));
    }

    function percentFromClientX(clientX) {
      const rect = slider.getBoundingClientRect();
      return ((clientX - rect.left) / rect.width) * 100;
    }

    handle.addEventListener("pointerdown", (event) => {
      dragging = true;
      handle.setPointerCapture(event.pointerId);
    });
    window.addEventListener("pointermove", (event) => {
      if (!dragging) return;
      setPosition(percentFromClientX(event.clientX));
    });
    window.addEventListener("pointerup", () => {
      dragging = false;
    });
    slider.addEventListener("click", (event) => {
      if (event.target === handle || handle.contains(event.target)) return;
      setPosition(percentFromClientX(event.clientX));
    });
    handle.addEventListener("keydown", (event) => {
      const current = Number(handle.getAttribute("aria-valuenow"));
      if (event.key === "ArrowLeft") setPosition(current - 5);
      else if (event.key === "ArrowRight") setPosition(current + 5);
      else return;
      event.preventDefault();
    });

    setPosition(50);
    return slider;
  }

  window.WatermarkUI = Object.assign(window.WatermarkUI || {}, { mountCompareSlider });
})();
