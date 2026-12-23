const state = {
  selectedFile: null,
  lastResult: null,
  activeView: "annotated",
  selectedFindingId: null,
};

const el = {
  statusPill: document.getElementById("model-status-pill"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  fileMeta: document.getElementById("file-meta"),
  fileName: document.getElementById("file-name"),
  fileSize: document.getElementById("file-size"),
  optGrayscale: document.getElementById("opt-grayscale"),
  optClahe: document.getElementById("opt-clahe"),
  claheParams: document.getElementById("clahe-params"),
  optClaheClip: document.getElementById("opt-clahe-clip"),
  valClaheClip: document.getElementById("val-clahe-clip"),
  optClaheGrid: document.getElementById("opt-clahe-grid"),
  valClaheGrid: document.getElementById("val-clahe-grid"),
  optNormContrast: document.getElementById("opt-norm-contrast"),
  optDenoise: document.getElementById("opt-denoise"),
  optConfidence: document.getElementById("opt-confidence"),
  valConfidence: document.getElementById("val-confidence"),
  btnPredict: document.getElementById("btn-predict"),
  btnPredictText: document.getElementById("btn-predict-text"),
  errorBox: document.getElementById("error-box"),
  kpiCount: document.getElementById("kpi-count"),
  kpiMaxConf: document.getElementById("kpi-max-conf"),
  kpiTime: document.getElementById("kpi-time"),
  kpiRes: document.getElementById("kpi-res"),
  tabs: document.querySelectorAll(".tab"),
  optOverlay: document.getElementById("opt-overlay"),
  btnDlAnnotated: document.getElementById("btn-dl-annotated"),
  btnDlPreprocessed: document.getElementById("btn-dl-preprocessed"),
  btnDlJson: document.getElementById("btn-dl-json"),
  stepsBar: document.getElementById("applied-steps-bar"),
  stepsChips: document.getElementById("steps-chips"),
  emptyState: document.getElementById("empty-state"),
  singleView: document.getElementById("single-view"),
  viewerImg: document.getElementById("viewer-img"),
  overlaySvg: document.getElementById("overlay-svg"),
  compareView: document.getElementById("compare-view"),
  comparePrepImg: document.getElementById("compare-prep-img"),
  comparePredImg: document.getElementById("compare-pred-img"),
  detectionsBody: document.getElementById("detections-body"),
  mMap50: document.getElementById("m-map50"),
  mMap5095: document.getElementById("m-map5095"),
  mPrec: document.getElementById("m-prec"),
  mRec: document.getElementById("m-rec"),
  modelScopeNote: document.getElementById("model-scope-note"),
};

async function init() {
  try {
    const [healthRes, infoRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/model-info"),
    ]);
    const health = await healthRes.json();
    if (health.status === "ok") {
      el.statusPill.textContent = `Ready • ${health.weights} (${health.imgsz}px, ${health.device})`;
      el.statusPill.className = "pill pill-ready";
    } else {
      el.statusPill.textContent = "Model loading...";
    }

    const info = await infoRes.json();
    const m = info.evaluation_metrics || {};
    if (m.mAP50 !== undefined) {
      el.mMap50.textContent = `${(m.mAP50 * 100).toFixed(1)}%`;
      el.mMap5095.textContent = `${(m.mAP50_95 * 100).toFixed(1)}%`;
      el.mPrec.textContent = `${(m.precision * 100).toFixed(1)}%`;
      el.mRec.textContent = `${(m.recall * 100).toFixed(1)}%`;
      el.modelScopeNote.textContent = `Evaluated on ${m.test_images} pediatric test radiographs.`;
    }
  } catch (err) {
    el.statusPill.textContent = "Backend unreachable";
    el.statusPill.className = "pill pill-error";
  }
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function handleFileSelect(file) {
  if (!file) return;
  state.selectedFile = file;
  el.fileName.textContent = file.name;
  el.fileSize.textContent = formatBytes(file.size);
  el.fileMeta.classList.remove("hidden");
  el.btnPredict.disabled = false;
  el.errorBox.classList.add("hidden");

  // Preview original image immediately before running prediction
  const reader = new FileReader();
  reader.onload = (e) => {
    if (!state.lastResult) {
      el.emptyState.classList.add("hidden");
      el.singleView.classList.remove("hidden");
      el.viewerImg.src = e.target.result;
      el.overlaySvg.innerHTML = "";
    }
  };
  reader.readAsDataURL(file);
}

el.dropzone.addEventListener("click", () => el.fileInput.click());
el.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    el.fileInput.click();
  }
});
el.fileInput.addEventListener("change", (e) => handleFileSelect(e.target.files[0]));

el.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  el.dropzone.classList.add("dragover");
});
el.dropzone.addEventListener("dragleave", () => el.dropzone.classList.remove("dragover"));
el.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  el.dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) {
    handleFileSelect(e.dataTransfer.files[0]);
  }
});

el.optClahe.addEventListener("change", () => {
  el.claheParams.style.opacity = el.optClahe.checked ? "1" : "0.45";
});

el.optClaheClip.addEventListener("input", () => {
  el.valClaheClip.textContent = Number(el.optClaheClip.value).toFixed(1);
});

el.optClaheGrid.addEventListener("change", () => {
  const g = el.optClaheGrid.value;
  el.valClaheGrid.textContent = `${g}×${g}`;
});

el.optConfidence.addEventListener("input", () => {
  el.valConfidence.textContent = Number(el.optConfidence.value).toFixed(2);
});

el.tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    el.tabs.forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    state.activeView = tab.dataset.view;
    renderViewer();
  });
});

el.optOverlay.addEventListener("change", renderOverlay);

async function runPrediction() {
  if (!state.selectedFile) return;

  el.btnPredict.disabled = true;
  el.btnPredictText.textContent = "Preprocessing & Predicting...";
  el.errorBox.classList.add("hidden");

  const formData = new FormData();
  formData.append("file", state.selectedFile);
  formData.append("confidence", el.optConfidence.value);
  formData.append("grayscale_standardize", String(el.optGrayscale.checked));
  formData.append("apply_clahe", String(el.optClahe.checked));
  formData.append("clahe_clip", el.optClaheClip.value);
  formData.append("clahe_grid", el.optClaheGrid.value);
  formData.append("denoise", el.optDenoise.value);
  formData.append("normalize_contrast", String(el.optNormContrast.checked));

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Prediction failed.");
    }

    state.lastResult = data;
    state.selectedFindingId = null;
    renderResults(data);
  } catch (err) {
    el.errorBox.textContent = err.message;
    el.errorBox.classList.remove("hidden");
  } finally {
    el.btnPredict.disabled = false;
    el.btnPredictText.textContent = "Run Preprocessing & Predict";
  }
}

el.btnPredict.addEventListener("click", runPrediction);

function renderResults(data) {
  const { summary, detections, preprocessing } = data;

  el.kpiCount.textContent = summary.total_findings;
  el.kpiMaxConf.textContent =
    summary.total_findings > 0 ? `${(summary.max_confidence * 100).toFixed(1)}%` : "None";
  el.kpiTime.textContent = `${summary.inference_time_ms} ms`;
  el.kpiRes.textContent = `${preprocessing.processed_width} × ${preprocessing.processed_height}`;

  // Applied preprocessing chips
  el.stepsChips.innerHTML = "";
  const steps = preprocessing.applied_steps.length ? preprocessing.applied_steps : ["raw_input"];
  steps.forEach((step) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = step;
    el.stepsChips.appendChild(chip);
  });
  el.stepsBar.classList.remove("hidden");

  el.btnDlAnnotated.disabled = false;
  el.btnDlPreprocessed.disabled = false;
  el.btnDlJson.disabled = false;

  renderViewer();
  renderDetectionsTable(detections);
}

function renderViewer() {
  if (!state.lastResult) return;
  const { images } = state.lastResult;

  el.emptyState.classList.add("hidden");

  if (state.activeView === "compare") {
    el.singleView.classList.add("hidden");
    el.compareView.classList.remove("hidden");
    el.comparePrepImg.src = images.preprocessed;
    el.comparePredImg.src = images.annotated;
    return;
  }

  el.compareView.classList.add("hidden");
  el.singleView.classList.remove("hidden");

  if (state.activeView === "annotated") {
    // If interactive overlay is enabled, draw on preprocessed image for crisp vector boxes;
    // otherwise show backend-annotated PNG directly.
    el.viewerImg.src = el.optOverlay.checked ? images.preprocessed : images.annotated;
  } else if (state.activeView === "preprocessed") {
    el.viewerImg.src = images.preprocessed;
  } else {
    el.viewerImg.src = images.original;
  }

  renderOverlay();
}

function renderOverlay() {
  el.overlaySvg.innerHTML = "";
  if (!state.lastResult || state.activeView !== "annotated" || !el.optOverlay.checked) {
    return;
  }

  const { detections, preprocessing } = state.lastResult;
  const w = preprocessing.processed_width;
  const h = preprocessing.processed_height;
  el.overlaySvg.setAttribute("viewBox", `0 0 ${w} ${h}`);

  // When interactive overlay is on, show preprocessed image underneath so boxes aren't doubled
  el.viewerImg.src = state.lastResult.images.preprocessed;

  const ns = "http://www.w3.org/2000/svg";
  detections.forEach((d) => {
    const [x1, y1, x2, y2] = d.bbox_xyxy;
    const isSelected = state.selectedFindingId === d.finding_id;
    const strokeColor = isSelected ? "#38bdf8" : "#f43f5e";
    const strokeW = Math.max(2, Math.round(w / 450)) * (isSelected ? 1.8 : 1);

    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("x", x1);
    rect.setAttribute("y", y1);
    rect.setAttribute("width", Math.max(1, x2 - x1));
    rect.setAttribute("height", Math.max(1, y2 - y1));
    rect.setAttribute("fill", isSelected ? "rgba(56,189,248,0.18)" : "rgba(244,63,94,0.08)");
    rect.setAttribute("stroke", strokeColor);
    rect.setAttribute("stroke-width", strokeW);
    el.overlaySvg.appendChild(rect);

    const fontSize = Math.max(13, Math.round(w / 75));
    const labelText = `#${d.finding_id} ${(d.confidence * 100).toFixed(1)}%`;
    const padX = 6;
    const tagH = fontSize + 8;
    const tagW = labelText.length * (fontSize * 0.6) + padX * 2;
    const tagY = Math.max(0, y1 - tagH);

    const bg = document.createElementNS(ns, "rect");
    bg.setAttribute("x", x1);
    bg.setAttribute("y", tagY);
    bg.setAttribute("width", tagW);
    bg.setAttribute("height", tagH);
    bg.setAttribute("fill", strokeColor);
    bg.setAttribute("rx", 3);
    el.overlaySvg.appendChild(bg);

    const txt = document.createElementNS(ns, "text");
    txt.setAttribute("x", x1 + padX);
    txt.setAttribute("y", tagY + fontSize + 1);
    txt.setAttribute("fill", isSelected ? "#06131f" : "#ffffff");
    txt.setAttribute("font-size", fontSize);
    txt.setAttribute("font-weight", "700");
    txt.setAttribute("font-family", "sans-serif");
    txt.textContent = labelText;
    el.overlaySvg.appendChild(txt);
  });
}

function renderDetectionsTable(detections) {
  el.detectionsBody.innerHTML = "";
  if (!detections.length) {
    el.detectionsBody.innerHTML = `
      <tr>
        <td colspan="5" class="empty-cell">No suspected cavities detected above the current confidence threshold.</td>
      </tr>
    `;
    return;
  }

  detections.forEach((d) => {
    const [x1, y1, x2, y2] = d.bbox_xyxy;
    const bw = x2 - x1;
    const bh = y2 - y1;
    const pct = (d.confidence * 100).toFixed(1);

    const tr = document.createElement("tr");
    tr.className = "finding-row";
    if (state.selectedFindingId === d.finding_id) {
      tr.classList.add("selected");
    }
    tr.innerHTML = `
      <td class="mono">#${d.finding_id}</td>
      <td>${d.label}</td>
      <td>
        <div class="conf-bar-wrap">
          <div class="conf-bar"><div class="conf-fill" style="width:${pct}%"></div></div>
          <span class="mono">${pct}%</span>
        </div>
      </td>
      <td class="mono">[${x1}, ${y1}, ${x2}, ${y2}]</td>
      <td class="mono">${bw} × ${bh}</td>
    `;
    tr.addEventListener("click", () => {
      state.selectedFindingId =
        state.selectedFindingId === d.finding_id ? null : d.finding_id;
      if (state.activeView !== "annotated") {
        el.tabs.forEach((t) => t.classList.toggle("active", t.dataset.view === "annotated"));
        state.activeView = "annotated";
      }
      renderViewer();
      renderDetectionsTable(detections);
    });
    el.detectionsBody.appendChild(tr);
  });
}

function triggerDownload(dataUrl, filename) {
  const a = document.createElement("a");
  a.href = dataUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

el.btnDlAnnotated.addEventListener("click", () => {
  if (!state.lastResult) return;
  const base = state.lastResult.summary.filename.replace(/\.[^.]+$/, "");
  triggerDownload(state.lastResult.images.annotated, `${base}_annotated.png`);
});

el.btnDlPreprocessed.addEventListener("click", () => {
  if (!state.lastResult) return;
  const base = state.lastResult.summary.filename.replace(/\.[^.]+$/, "");
  triggerDownload(state.lastResult.images.preprocessed, `${base}_preprocessed.png`);
});

el.btnDlJson.addEventListener("click", () => {
  if (!state.lastResult) return;
  const base = state.lastResult.summary.filename.replace(/\.[^.]+$/, "");
  const report = {
    summary: state.lastResult.summary,
    preprocessing: state.lastResult.preprocessing,
    detections: state.lastResult.detections,
  };
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  triggerDownload(url, `${base}_report.json`);
  URL.revokeObjectURL(url);
});

init();
