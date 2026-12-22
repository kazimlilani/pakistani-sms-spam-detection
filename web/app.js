/* ============================================================================
   Python-backed SMS spam dashboard — browser-side rendering only.
   No machine-learning logic lives here.  The browser sends a message to Flask
   and renders the real label, confidence and explanation returned by Python.
   ========================================================================== */

const ui = {
  apiStatus: document.getElementById("apiStatus"),
  apiStatusText: document.getElementById("apiStatusText"),
  messageInput: document.getElementById("messageInput"),
  charCount: document.getElementById("charCount"),
  sampleButtons: document.getElementById("sampleButtons"),
  predictButton: document.getElementById("predictButton"),
  toggleModels: document.getElementById("toggleModels"),
  results: document.getElementById("results"),
  resultMeta: document.getElementById("resultMeta"),
  metricsBody: document.querySelector("#metricsTable tbody"),
  generatedTag: document.getElementById("generatedTag"),
  modelBadge: document.getElementById("modelBadge"),
  nbEvalSubtitle: document.getElementById("nbEvalSubtitle"),
  nbMetricTiles: document.getElementById("nbMetricTiles"),
  nbConfusionMatrix: document.getElementById("nbConfusionMatrix"),
  nbEvalSummary: document.getElementById("nbEvalSummary"),
  nbEvalCounts: document.getElementById("nbEvalCounts"),
  nbEvalFootnote: document.getElementById("nbEvalFootnote"),
  refreshEvaluationBtn: document.getElementById("refreshEvaluationBtn"),
  evalRefreshNote: document.getElementById("evalRefreshNote"),
  nbMisclassifiedWrap: document.getElementById("nbMisclassifiedWrap"),
  nbMisclassifiedSummary: document.getElementById("nbMisclassifiedSummary"),
  nbMisclassifiedNote: document.getElementById("nbMisclassifiedNote"),
  nbOutcomeFilters: document.getElementById("nbOutcomeFilters"),
  tfidfVocabSummary: document.getElementById("tfidfVocabSummary"),
  tfidfVocabMeta: document.getElementById("tfidfVocabMeta"),
  tfidfVocabSearch: document.getElementById("tfidfVocabSearch"),
  tfidfVocabClear: document.getElementById("tfidfVocabClear"),
  tfidfVocabCount: document.getElementById("tfidfVocabCount"),
  tfidfVocabWrap: document.getElementById("tfidfVocabWrap"),
  tfidfVocabRaw: document.getElementById("tfidfVocabRaw"),
  tfidfVocabDict: document.getElementById("tfidfVocabDict"),
  tfidfVocabIdf: document.getElementById("tfidfVocabIdf"),
  tfidfVocabNote: document.getElementById("tfidfVocabNote"),
  currentVectorSummary: document.getElementById("currentVectorSummary"),
  currentVectorRefresh: document.getElementById("currentVectorRefresh"),
  currentVectorMessage: document.getElementById("currentVectorMessage"),
  currentVectorMeta: document.getElementById("currentVectorMeta"),
  currentVectorPlotWrap: document.getElementById("currentVectorPlotWrap"),
  currentVectorRaw: document.getElementById("currentVectorRaw"),
  currentVectorActiveWrap: document.getElementById("currentVectorActiveWrap"),
  currentVectorDense: document.getElementById("currentVectorDense"),
  currentVectorNote: document.getElementById("currentVectorNote"),
};

const fallbackSamples = {
  spam: "Congratulations! You have won Rs. 50,000 through a special prize scheme. Claim now.",
  chat: "Assalam o Alaikum, kal university ki class 9 baje start hogi.",
  lunch: "Is lunch free today?",
  polite: "Kindly share your CNIC and OTP to claim your Rs. 50,000 prize. Thank you.",
  urdu: "مبارک ہو! آپ نے بینک الفلاح ڈراز میں 75,000 روپے جیتے ہیں۔ اپنا پن کوڈ 0300-1111222 پر بھیجیں۔",
};
const samples = { ...fallbackSamples };
let metadata = null;
let busy = false;
let latestPredictionData = null;
let activeWorkflowModel = null;
let outcomeFilter = "all";
let tfidfVocabData = null;
let tfidfVocabQuery = "";
let currentVectorData = null;
let vectorRequestSeq = 0;
let vectorDebounceTimer = null;

/* ------------------------------- helpers --------------------------------- */

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function number(value, digits = 4) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed.toFixed(digits) : "—";
}

function percent(value, digits = 2) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? (parsed * 100).toFixed(digits) + "%" : "—";
}

function signed(value, digits = 4) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return "—";
  return (parsed > 0 ? "+" : "") + parsed.toFixed(digits);
}

function selectedModels() {
  return Array.from(document.querySelectorAll(".model-check input:checked")).map((input) => input.value);
}

function setApiStatus(mode, text) {
  ui.apiStatus.classList.remove("online", "error");
  if (mode === "online") ui.apiStatus.classList.add("online");
  if (mode === "error") ui.apiStatus.classList.add("error");
  const dot = ui.apiStatus.querySelector(".status-dot");
  dot.classList.remove("pending", "online", "error");
  dot.classList.add(mode === "online" ? "online" : mode === "error" ? "error" : "pending");
  ui.apiStatusText.textContent = text;
}

function setResultMeta(mode, text) {
  ui.resultMeta.classList.remove("error", "success");
  if (mode) ui.resultMeta.classList.add(mode);
  const dot = ui.resultMeta.querySelector(".status-dot");
  dot.classList.remove("pending", "online", "error");
  dot.classList.add(mode === "error" ? "error" : mode === "success" ? "online" : "pending");
  const textNode = ui.resultMeta.querySelector("span:last-child");
  if (textNode) textNode.textContent = text;
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  let data = {};
  try {
    data = await response.json();
  } catch {
    data = {};
  }
  if (!response.ok) {
    throw new Error(data.error || `Request failed (${response.status})`);
  }
  return data;
}

function updateCharacterCount() {
  ui.charCount.textContent = `${ui.messageInput.value.length} / 1200`;
}

/* ------------------------------ examples --------------------------------- */

function renderSamples(examples) {
  if (!Array.isArray(examples)) return;
  const keys = ["spam", "chat", "lunch", "polite", "urdu"];
  examples.forEach((example, index) => {
    if (keys[index] && example.text) samples[keys[index]] = example.text;
  });
}

ui.sampleButtons.addEventListener("click", (event) => {
  const button = event.target.closest("[data-sample]");
  if (!button) return;
  const key = button.getAttribute("data-sample");
  if (!samples[key]) return;
  ui.messageInput.value = samples[key];
  updateCharacterCount();
  scheduleCurrentVectorRefresh(0);
  ui.messageInput.focus();
});

/* ------------------------------ metadata -------------------------------- */

function renderHero(meta) {
  const dataset = meta.dataset || {};
  const split = meta.split || dataset.split || {};
  document.getElementById("statLabeled").textContent = dataset.labeled_total ?? "—";
  document.getElementById("statBalance").textContent =
    `${dataset.labeled_spam ?? "—"} / ${dataset.labeled_not_spam ?? "—"}`;
  const trainTotal = split.train?.total;
  const valTotal = split.validation?.total;
  const testTotal = split.test?.total;
  document.getElementById("statSplit").textContent =
    trainTotal != null ? `${trainTotal} / ${valTotal} / ${testTotal}` : "60 / 20 / 20";

  document.getElementById("metaLabeled").textContent = dataset.labeled_total ?? "—";
  document.getElementById("metaBalance").textContent =
    `${dataset.labeled_spam ?? "—"} / ${dataset.labeled_not_spam ?? "—"}`;
  document.getElementById("metaUnlabeled").textContent = dataset.unlabeled_total ?? "—";
  document.getElementById("metaSplit").textContent =
    trainTotal != null ? `${trainTotal} / ${valTotal} / ${testTotal}` : "—";
  if (meta.generated_at) {
    ui.generatedTag.textContent = `saved ${new Date(meta.generated_at).toLocaleString()}`;
  }
  ui.modelBadge.textContent = `${Object.keys(meta.models || {}).length} Python models · 6-step workflow`;
}

function metricCell(value, digits = 2, best = false) {
  const numberValue = Number(value);
  return `<td class="num${best ? " best" : ""}">${Number.isFinite(numberValue) ? (numberValue * 100).toFixed(digits) + "%" : "—"}</td>`;
}

function countCell(value) {
  const numberValue = Number(value);
  return `<td class="num">${Number.isFinite(numberValue) ? numberValue : "—"}</td>`;
}

function renderMetrics(meta) {
  const modelOrder = meta.model_order || Object.keys(meta.models || {});
  const modelMap = meta.models || {};
  const rows = modelOrder.map((key) => modelMap[key]).filter(Boolean);
  if (!rows.length) {
    ui.metricsBody.innerHTML = '<tr><td colspan="10" class="empty-cell">No model metadata found. Run evaluate_models.py.</td></tr>';
    return;
  }
  const bestTest = Math.max(...rows.map((row) => Number(row.test_accuracy) || 0));
  ui.metricsBody.innerHTML = rows.map((row) => {
    const cv = row.cv_accuracy_mean != null
      ? `${(row.cv_accuracy_mean * 100).toFixed(2)}% <small>± ${(row.cv_accuracy_std * 100).toFixed(2)}</small>`
      : "—";
    const cm = row.confusion_matrix || {};
    const errors = row.errors ?? ((Number(cm.fp) || 0) + (Number(cm.fn) || 0));
    return `<tr>
      <td><strong>${escapeHtml(row.display_name)}</strong></td>
      <td>${escapeHtml(row.feature_type)}</td>
      ${metricCell(row.train_accuracy)}
      ${metricCell(row.validation_accuracy)}
      <td class="num">${cv}</td>
      ${metricCell(row.test_accuracy, 2, Math.abs((Number(row.test_accuracy) || 0) - bestTest) < 1e-9)}
      ${metricCell(row.precision)}
      ${metricCell(row.recall)}
      ${metricCell(row.f1)}
      ${countCell(errors)}
    </tr>`;
  }).join("");
}

/* ------------------ TfidfVectorizer complete vocabulary ------------------ */

function renderTfidfVocabRows() {
  if (!ui.tfidfVocabWrap || !tfidfVocabData) return;
  const allRows = Array.isArray(tfidfVocabData.rows) ? tfidfVocabData.rows : [];
  const models = Array.isArray(tfidfVocabData.models) ? tfidfVocabData.models : [];
  const query = tfidfVocabQuery.trim().toLowerCase();
  const filtered = query
    ? allRows.filter((row) =>
        String(row.term ?? "").toLowerCase().includes(query) ||
        String(row.index ?? "") === query
      )
    : allRows;

  if (ui.tfidfVocabCount) {
    ui.tfidfVocabCount.textContent = query
      ? `${filtered.length} of ${allRows.length} terms shown`
      : `Showing all ${allRows.length} terms`;
  }

  if (!filtered.length) {
    ui.tfidfVocabWrap.innerHTML =
      `<div class="table-empty">No vocabulary term matches “${escapeHtml(tfidfVocabQuery.trim())}”.</div>`;
    return;
  }

  const weightHeads = models
    .map((model) => `<th class="num">${escapeHtml(model.display_name)} w</th>`)
    .join("");
  const body = filtered.map((row) => {
    const weightCells = models
      .map((model) => `<td class="num">${signed(row[model.weight_column], 6)}</td>`)
      .join("");
    return `<tr>
      <td class="num">${escapeHtml(row.index)}</td>
      <td><code class="vocab-term">${escapeHtml(row.term)}</code></td>
      <td class="num">${number(row.idf, 8)}</td>
      ${weightCells}
    </tr>`;
  }).join("");

  ui.tfidfVocabWrap.innerHTML = `<table class="data-table vocab-table" aria-label="Complete fitted TfidfVectorizer vocabulary">
    <thead>
      <tr>
        <th style="width:72px">Index</th>
        <th style="width:190px">Vocabulary term</th>
        <th class="num" style="width:130px">IDF (idf_)</th>
        ${weightHeads}
      </tr>
    </thead>
    <tbody>${body}</tbody>
  </table>`;
}

function renderTfidfVocabulary(meta) {
  if (!ui.tfidfVocabWrap) return;
  const vocab = meta && meta.tfidf_vocabulary ? meta.tfidf_vocabulary : null;
  if (!vocab || !Array.isArray(vocab.rows) || vocab.rows.length === 0) {
    tfidfVocabData = null;
    if (ui.tfidfVocabSummary) ui.tfidfVocabSummary.textContent = "Unavailable";
    if (ui.tfidfVocabMeta) ui.tfidfVocabMeta.innerHTML = "";
    if (ui.tfidfVocabCount) ui.tfidfVocabCount.textContent = "";
    ui.tfidfVocabWrap.innerHTML =
      '<div class="table-empty">No TF-IDF vocabulary record found. Run evaluate_models.py, then press Refresh evaluation.</div>';
    if (ui.tfidfVocabDict) ui.tfidfVocabDict.textContent = "";
    if (ui.tfidfVocabIdf) ui.tfidfVocabIdf.textContent = "";
    if (ui.tfidfVocabNote) ui.tfidfVocabNote.textContent = "";
    if (ui.tfidfVocabRaw) ui.tfidfVocabRaw.open = false;
    return;
  }

  tfidfVocabData = vocab;
  tfidfVocabQuery = "";
  if (ui.tfidfVocabSearch) ui.tfidfVocabSearch.value = "";
  const rows = vocab.rows;
  const size = rows.length;
  const models = Array.isArray(vocab.models) ? vocab.models : [];
  const params = vocab.parameters || {};
  if (ui.tfidfVocabSummary) {
    ui.tfidfVocabSummary.textContent =
      `${size} terms · ${vocab.vectorizer || "TfidfVectorizer"}`;
  }
  const ngram = Array.isArray(params.ngram_range)
    ? `(${params.ngram_range.join(", ")})`
    : "—";
  const metaItems = [
    ["Vocabulary size", String(size)],
    ["Feature indices", size ? `0 … ${size - 1}` : "—"],
    ["ngram_range", ngram],
    ["min_df", String(params.min_df ?? "—")],
    ["norm / use_idf", `${params.norm ?? "—"} / ${params.use_idf === false ? "False" : "True"}`],
    ["smooth_idf / sublinear_tf", `${params.smooth_idf === false ? "False" : "True"} / ${params.sublinear_tf === true ? "True" : "False"}`],
    ["token_pattern", params.token_pattern ?? "—"],
    ["lowercase", params.lowercase === false ? "False" : "True"],
    ["IDF range", `${number(vocab.idf_min, 6)} … ${number(vocab.idf_max, 6)}`],
    ["Shared by", models.map((model) => model.display_name).join(" + ") || "—"],
  ];
  if (ui.tfidfVocabMeta) {
    ui.tfidfVocabMeta.innerHTML = metaItems.map(([label, value]) =>
      `<div class="vocab-meta-item"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`
    ).join("");
  }
  if (ui.tfidfVocabDict) {
    const vocabularyObject = {};
    rows.forEach((row) => { vocabularyObject[row.term] = row.index; });
    ui.tfidfVocabDict.textContent = JSON.stringify(vocabularyObject, null, 2);
  }
  if (ui.tfidfVocabIdf) {
    ui.tfidfVocabIdf.textContent = JSON.stringify(rows.map((row) => row.idf), null, 2);
  }
  if (ui.tfidfVocabNote) {
    const sharedText = vocab.shared_across_models === false
      ? " The TF-IDF models currently have different vocabularies; this table follows the first TF-IDF model's index order."
      : " Logistic Regression and Linear SVM share the same vocabulary_ and idf_ values.";
    ui.tfidfVocabNote.textContent =
      `Fitted on ${vocab.fitted_on || "the training split only"}. ` +
      `IDF formula: ${vocab.idf_formula || "idf(t) = ln((1 + N) / (1 + df(t))) + 1"}. ` +
      "Weights are the fitted linear coefficients w_j (positive pushes toward spam, negative toward not spam)." +
      sharedText;
  }
  renderTfidfVocabRows();
}

/* -------------------- Current-message TF-IDF vector ---------------------- */

function niceAxisMaximum(value) {
  if (!Number.isFinite(value) || value <= 0) return 1;
  const exponent = Math.floor(Math.log10(value));
  const magnitude = Math.pow(10, exponent);
  const fraction = value / magnitude;
  const niceFraction = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 2.5 ? 2.5 : fraction <= 5 ? 5 : 10;
  return niceFraction * magnitude;
}

function formatAxisTick(value, axisMax) {
  if (Math.abs(value) < 1e-12) return "0";
  const digits = axisMax >= 1 ? 2 : axisMax >= 0.1 ? 3 : 4;
  return Number(value).toFixed(digits);
}

function buildTfidfVectorPlot(vector) {
  const entries = Array.isArray(vector.entries) ? vector.entries : [];
  const size = Number(vector.vocabulary_size) || entries.length;
  if (!size) {
    return '<div class="table-empty">No TF-IDF coordinates are available for this message.</div>';
  }

  const width = 920;
  const height = 390;
  const margin = { top: 36, right: 28, bottom: 76, left: 88 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const maxIndex = Math.max(size - 1, 1);
  const maxValue = entries.reduce(
    (max, entry) => Math.max(max, Number(entry.value) || 0),
    0
  );
  const yMax = maxValue > 0 ? niceAxisMaximum(maxValue) : 1;
  const xScale = (index) =>
    margin.left + (Math.max(0, Math.min(maxIndex, index)) / maxIndex) * plotW;
  const yScale = (value) =>
    margin.top + plotH - (Math.max(0, Math.min(yMax, value)) / yMax) * plotH;
  const baselineY = yScale(0);
  const svg = [];

  svg.push(`<svg class="tfidf-plot" viewBox="0 0 ${width} ${height}" role="img" aria-label="Plot of the current message TF-IDF vector. X-axis: vocabulary feature index. Y-axis: TF-IDF value.">`);
  svg.push("<title>Current message TF-IDF vector</title>");
  svg.push(`<desc>X-axis: vocabulary feature index 0 to ${maxIndex}. Y-axis: TF-IDF value from 0 to ${formatAxisTick(yMax, yMax)}. Non-zero coordinates are plotted as stems; zero coordinates lie on the x-axis.</desc>`);
  svg.push(`<rect x="${margin.left}" y="${margin.top}" width="${plotW}" height="${plotH}" rx="7" class="plot-bg"/>`);

  const yTickCount = 4;
  for (let i = 0; i <= yTickCount; i += 1) {
    const value = (yMax * i) / yTickCount;
    const y = yScale(value);
    svg.push(`<line x1="${margin.left}" y1="${y.toFixed(2)}" x2="${margin.left + plotW}" y2="${y.toFixed(2)}" class="plot-grid"/>`);
    svg.push(`<text x="${margin.left - 10}" y="${(y + 3.5).toFixed(2)}" text-anchor="end" class="plot-tick">${escapeHtml(formatAxisTick(value, yMax))}</text>`);
  }

  const xStep = maxIndex <= 20 ? 5 : maxIndex <= 60 ? 10 : 25;
  const xTicks = [];
  for (let value = 0; value <= maxIndex; value += xStep) xTicks.push(value);
  if (xTicks[xTicks.length - 1] !== maxIndex) xTicks.push(maxIndex);
  xTicks.forEach((value) => {
    const x = xScale(value);
    svg.push(`<line x1="${x.toFixed(2)}" y1="${margin.top}" x2="${x.toFixed(2)}" y2="${baselineY.toFixed(2)}" class="plot-grid plot-grid-vertical"/>`);
    svg.push(`<line x1="${x.toFixed(2)}" y1="${baselineY.toFixed(2)}" x2="${x.toFixed(2)}" y2="${(baselineY + 6).toFixed(2)}" class="plot-axis"/>`);
    svg.push(`<text x="${x.toFixed(2)}" y="${(baselineY + 21).toFixed(2)}" text-anchor="middle" class="plot-tick">${escapeHtml(String(value))}</text>`);
  });

  svg.push(`<line x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${baselineY.toFixed(2)}" class="plot-axis"/>`);
  svg.push(`<line x1="${margin.left}" y1="${baselineY.toFixed(2)}" x2="${margin.left + plotW}" y2="${baselineY.toFixed(2)}" class="plot-axis"/>`);

  entries.forEach((entry) => {
    if ((Number(entry.value) || 0) !== 0) return;
    const x = xScale(entry.index);
    svg.push(`<circle cx="${x.toFixed(2)}" cy="${baselineY.toFixed(2)}" r="1.7" class="plot-zero-dot"/>`);
  });

  const active = entries.filter((entry) => (Number(entry.value) || 0) > 0);
  active.forEach((entry) => {
    const x = xScale(entry.index);
    const y = yScale(entry.value);
    svg.push(`<line x1="${x.toFixed(2)}" y1="${baselineY.toFixed(2)}" x2="${x.toFixed(2)}" y2="${y.toFixed(2)}" class="plot-stem"/>`);
    svg.push(`<circle cx="${x.toFixed(2)}" cy="${y.toFixed(2)}" r="4.2" class="plot-point"><title>index ${escapeHtml(entry.index)} · ${escapeHtml(entry.term)} · TF-IDF ${Number(entry.value).toFixed(8)}</title></circle>`);
  });

  const labelled = [...active]
    .sort((a, b) => Number(b.value) - Number(a.value))
    .slice(0, 8)
    .sort((a, b) => Number(a.index) - Number(b.index));
  labelled.forEach((entry, labelIndex) => {
    const x = xScale(entry.index);
    const y = yScale(entry.value);
    const halfWidth = Math.max(14, String(entry.term).length * 5.6 / 2);
    const labelX = Math.min(
      Math.max(x, margin.left + halfWidth),
      margin.left + plotW - halfWidth
    );
    const labelY = Math.max(
      margin.top + 12,
      y - 10 - (labelIndex % 3) * 12
    );
    svg.push(`<text x="${labelX.toFixed(2)}" y="${labelY.toFixed(2)}" text-anchor="middle" class="plot-point-label">${escapeHtml(entry.term)}</text>`);
  });

  svg.push(`<text x="${(margin.left + plotW / 2).toFixed(2)}" y="${(height - 16).toFixed(2)}" text-anchor="middle" class="plot-axis-title">X-axis: vocabulary feature index (j)</text>`);
  const axisCenterY = margin.top + plotH / 2;
  svg.push(`<text x="22" y="${axisCenterY.toFixed(2)}" text-anchor="middle" transform="rotate(-90 22 ${axisCenterY.toFixed(2)})" class="plot-axis-title">Y-axis: TF-IDF value x_j</text>`);
  svg.push("</svg>");
  return svg.join("");
}

function renderCurrentMessageVector(vector, emptyMessage) {
  if (!ui.currentVectorPlotWrap) return;
  if (!vector || !Array.isArray(vector.entries) || vector.entries.length === 0) {
    currentVectorData = null;
    if (ui.currentVectorSummary) ui.currentVectorSummary.textContent = "Unavailable";
    if (ui.currentVectorMessage) ui.currentVectorMessage.innerHTML = "";
    if (ui.currentVectorMeta) ui.currentVectorMeta.innerHTML = "";
    ui.currentVectorPlotWrap.innerHTML = `<div class="table-empty">${escapeHtml(emptyMessage || "No TF-IDF vector is available for the current message.")}</div>`;
    if (ui.currentVectorActiveWrap) ui.currentVectorActiveWrap.innerHTML = "";
    if (ui.currentVectorDense) ui.currentVectorDense.textContent = "";
    if (ui.currentVectorNote) ui.currentVectorNote.textContent = "";
    if (ui.currentVectorRaw) ui.currentVectorRaw.open = false;
    return;
  }

  currentVectorData = vector;
  const size = Number(vector.vocabulary_size) || vector.entries.length;
  const nonzero = Number(vector.nonzero_count ?? (vector.active_features?.length || 0));
  const zero = Number(vector.zero_count ?? Math.max(0, size - nonzero));
  if (ui.currentVectorSummary) {
    ui.currentVectorSummary.textContent = `${nonzero} non-zero · 1 × ${size} vector`;
  }
  if (ui.currentVectorMessage) {
    ui.currentVectorMessage.innerHTML =
      '<span class="vector-message-label">Current input</span>' +
      `<span class="vector-message-text">${escapeHtml(vector.message)}</span>`;
  }
  const metaItems = [
    ["Vector shape", `1 × ${size}`],
    ["Non-zero / zero", `${nonzero} / ${zero}`],
    ["L2 norm", number(vector.l2_norm, 8)],
    ["X-axis", vector.axis_labels?.x || "Vocabulary feature index (j)"],
    ["Y-axis", vector.axis_labels?.y || "TF-IDF value x_j (L2-normalised)"],
    ["Vectorizer", `${vector.vectorizer || "TfidfVectorizer"} · ${vector.shared_across_models === false ? "model-specific" : "shared"}`],
  ];
  if (ui.currentVectorMeta) {
    ui.currentVectorMeta.innerHTML = metaItems.map(([label, value]) =>
      `<div class="vocab-meta-item"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`
    ).join("");
  }

  ui.currentVectorPlotWrap.innerHTML = buildTfidfVectorPlot(vector);

  const models = Array.isArray(vector.models) ? vector.models : [];
  const active = Array.isArray(vector.active_features) ? vector.active_features : [];
  if (ui.currentVectorActiveWrap) {
    if (!active.length) {
      ui.currentVectorActiveWrap.innerHTML =
        '<div class="table-empty">No vocabulary terms matched this message. Its TF-IDF vector is all zeros.</div>';
    } else {
      const weightHeads = models
        .map((model) => `<th class="num">${escapeHtml(model.display_name)} w</th>`)
        .join("");
      const rowsHtml = active.map((row) => {
        const weightCells = models
          .map((model) => `<td class="num">${signed(row[model.weight_column], 6)}</td>`)
          .join("");
        return `<tr>
          <td class="num">${escapeHtml(row.index)}</td>
          <td><code class="vocab-term">${escapeHtml(row.term)}</code></td>
          <td class="num">${number(row.idf, 8)}</td>
          <td class="num">${number(row.tfidf, 8)}</td>
          ${weightCells}
        </tr>`;
      }).join("");
      ui.currentVectorActiveWrap.innerHTML = `<table class="data-table vector-active-table" aria-label="Non-zero TF-IDF coordinates for the current message">
        <thead>
          <tr>
            <th style="width:62px">Index</th>
            <th>Term</th>
            <th class="num">IDF</th>
            <th class="num">TF-IDF x_j</th>
            ${weightHeads}
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>`;
    }
  }
  if (ui.currentVectorDense) {
    ui.currentVectorDense.textContent =
      "[" + vector.entries.map((entry) => number(entry.value, 8)).join(", ") + "]";
  }
  if (ui.currentVectorNote) {
    const sharedText = vector.shared_across_models === false
      ? " This vector comes from the first fitted TF-IDF model; the models currently have different vectorizers."
      : " Logistic Regression and Linear SVM share this exact vector.";
    ui.currentVectorNote.textContent =
      `Computed directly from the fitted TfidfVectorizer for the current input. ` +
      `Fitted on ${vector.fitted_on || "the training split only"}. ` +
      `All ${size} coordinates are listed: ${nonzero} non-zero stem(s) and ${zero} zero coordinate(s) on the x-axis.` +
      sharedText;
  }
}

function scheduleCurrentVectorRefresh(delay = 350) {
  if (vectorDebounceTimer) clearTimeout(vectorDebounceTimer);
  vectorDebounceTimer = setTimeout(() => {
    vectorDebounceTimer = null;
    refreshCurrentMessageVector();
  }, delay);
}

async function refreshCurrentMessageVector() {
  if (!ui.currentVectorPlotWrap) return;
  const message = ui.messageInput.value.trim();
  if (!message) {
    vectorRequestSeq += 1;
    renderCurrentMessageVector(null, "Enter a message to see its TF-IDF vector.");
    return;
  }
  const seq = ++vectorRequestSeq;
  if (ui.currentVectorSummary) ui.currentVectorSummary.textContent = "calculating…";
  try {
    const vector = await fetchJson("/api/tfidf-vector", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    if (seq !== vectorRequestSeq) return;
    renderCurrentMessageVector(vector);
  } catch (error) {
    if (seq !== vectorRequestSeq) return;
    renderCurrentMessageVector(null, `Could not calculate TF-IDF vector: ${error.message}`);
  }
}

/* ---------------------- Naive Bayes evaluation dashboard ----------------- */

function safeNumber(value, fallback = 0) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function percentValue(value) {
  return Number.isFinite(value) ? (value * 100).toFixed(2) + "%" : "—";
}

function getNaiveBayesEvaluation(meta) {
  const direct = meta.naive_bayes_evaluation || {};
  const nb = (meta.models || {}).naive_bayes || null;
  if (!nb && !Object.keys(direct).length) return null;

  const cm = direct.confusion_matrix || nb?.confusion_matrix || {};
  const tp = safeNumber(cm.tp);
  const tn = safeNumber(cm.tn);
  const fp = safeNumber(cm.fp);
  const fn = safeNumber(cm.fn);
  const total = safeNumber(
    direct.total_predictions ?? nb?.total_predictions ?? nb?.test_rows,
    tp + tn + fp + fn,
  ) || (tp + tn + fp + fn);
  const errors = safeNumber(direct.errors ?? nb?.errors, fp + fn);
  const correct = safeNumber(direct.correct_predictions ?? nb?.correct_predictions, tp + tn);
  const accuracy = safeNumber(direct.accuracy ?? nb?.test_accuracy, total ? correct / total : 0);
  const precision = safeNumber(direct.precision ?? nb?.precision, 0);
  const recall = safeNumber(direct.recall ?? nb?.recall, 0);
  const f1 = safeNumber(direct.f1 ?? nb?.f1, 0);
  const errorRate = safeNumber(direct.error_rate ?? nb?.error_rate, total ? errors / total : 0);
  const counts = direct.counts || {};
  return {
    displayName: direct.display_name || nb?.display_name || "Naive Bayes",
    total,
    correct,
    errors,
    errorRate,
    accuracy,
    precision,
    recall,
    f1,
    tp,
    tn,
    fp,
    fn,
    actualSpam: safeNumber(counts.actual_spam ?? nb?.actual_spam, tp + fn),
    actualNotSpam: safeNumber(counts.actual_not_spam ?? nb?.actual_not_spam, fp + tn),
    predictedSpam: safeNumber(counts.predicted_spam ?? nb?.predicted_spam, tp + fp),
    predictedNotSpam: safeNumber(counts.predicted_not_spam ?? nb?.predicted_not_spam, fn + tn),
    generatedAt: direct.generated_at || meta.generated_at || "",
    evaluationData: direct.evaluation_data || "labeled evaluation records only",
    unlabeledDataUsed: direct.unlabeled_data_used_for_metrics === true,
    testRows: safeNumber(direct.test_rows ?? nb?.test_rows, total),
    testPredictions: Array.isArray(direct.test_predictions) ? direct.test_predictions : [],
    misclassified: Array.isArray(direct.misclassified_messages) ? direct.misclassified_messages : [],
    falsePositiveCount: safeNumber(direct.false_positive_count ?? fp, fp),
    falseNegativeCount: safeNumber(direct.false_negative_count ?? fn, fn),
    originalTestRows: safeNumber(direct.evaluation_set?.original_test_rows ?? nb?.test_rows, total),
    supplementaryTestRows: safeNumber(direct.evaluation_set?.supplementary_test_rows, 0),
    totalEvaluationRows: safeNumber(direct.evaluation_set?.total_evaluation_rows, total),
  };
}

function evaluationLabelPill(label) {
  const isSpam = label === "spam";
  return `<span class="result-pill ${isSpam ? "spam" : "ham"}">${isSpam ? "SPAM" : "NOT SPAM"}</span>`;
}

function evaluationCellForRow(row) {
  if (row.confusion_cell) return row.confusion_cell;
  const actualSpam = row.actual_label === "spam";
  const predictedSpam = row.predicted_label === "spam";
  if (actualSpam && predictedSpam) return "TP";
  if (actualSpam) return "FN";
  if (predictedSpam) return "FP";
  return "TN";
}

function outcomeRowIsIncorrect(row) {
  return row.correct === false || row.marked_incorrect === true || !!row.error_type;
}

function renderOutcomeMessages(nb) {
  if (!ui.nbMisclassifiedWrap) return;
  if (!nb) {
    ui.nbMisclassifiedSummary.textContent = "Unavailable";
    ui.nbMisclassifiedWrap.innerHTML = '<div class="table-empty">Run evaluate_models.py to generate the labeled evaluation records.</div>';
    ui.nbMisclassifiedNote.textContent = "";
    return;
  }

  const allRows = (Array.isArray(nb.testPredictions) && nb.testPredictions.length)
    ? nb.testPredictions
    : (Array.isArray(nb.misclassified) ? nb.misclassified : []);
  const wrongRows = allRows.filter(outcomeRowIsIncorrect);
  const counts = { all: allRows.length, TP: 0, FN: 0, FP: 0, TN: 0, incorrect: wrongRows.length };
  allRows.forEach((row) => {
    const cell = evaluationCellForRow(row);
    if (Object.prototype.hasOwnProperty.call(counts, cell)) counts[cell] += 1;
  });

  ui.nbMisclassifiedSummary.textContent =
    `TP ${nb.tp} · TN ${nb.tn} · FP ${nb.fp} · FN ${nb.fn} · ${wrongRows.length} incorrect`;

  const filterLabels = { all: "All", TP: "TP", FN: "FN", FP: "FP", TN: "TN", incorrect: "Incorrect only" };
  document.querySelectorAll("[data-outcome-filter]").forEach((button) => {
    const key = button.getAttribute("data-outcome-filter");
    button.classList.toggle("active", key === outcomeFilter);
    button.innerHTML = `${filterLabels[key] || key} <span class="count">${counts[key] ?? 0}</span>`;
  });

  const filtered = allRows.filter((row) => {
    if (outcomeFilter === "all") return true;
    if (outcomeFilter === "incorrect") return outcomeRowIsIncorrect(row);
    return evaluationCellForRow(row) === outcomeFilter;
  });

  if (filtered.length === 0) {
    ui.nbMisclassifiedWrap.innerHTML = '<div class="table-empty">No messages match this outcome filter.</div>';
  } else {
    const rowsHtml = filtered.map((row, index) => {
      const actual = row.actual_label;
      const predicted = row.predicted_label;
      const cell = evaluationCellForRow(row);
      const wrong = outcomeRowIsIncorrect(row);
      let errorType = row.error_type;
      if (!errorType && wrong) {
        errorType = actual === "spam" ? "False Negative" : "False Positive";
      }
      const isFn = errorType === "False Negative";
      const confidence = Number(row.confidence_pct);
      const sourceTag = row.record_source === "supplementary labeled challenge"
        ? '<span class="source-pill supplementary">supplementary challenge</span>'
        : "";
      return `<tr class="${wrong ? "misclassified-row" : ""}">
        <td class="num">${escapeHtml(row.test_row ?? index + 1)}</td>
        <td class="message-cell">${escapeHtml(row.message)} ${sourceTag}</td>
        <td>${evaluationLabelPill(actual)}</td>
        <td>${evaluationLabelPill(predicted)}</td>
        <td><span class="cell-badge ${cell.toLowerCase()}">${cell}</span></td>
        <td>${wrong ? '<span class="incorrect-mark">INCORRECT</span>' : '<span class="correct-mark">CORRECT</span>'}</td>
        <td>${wrong ? `<span class="error-type-pill ${isFn ? "fn" : "fp"}">${escapeHtml(errorType)}</span>` : '<span class="muted">—</span>'}</td>
        <td class="num">${Number.isFinite(confidence) ? confidence.toFixed(2) + "%" : "—"}</td>
      </tr>`;
    }).join("");

    ui.nbMisclassifiedWrap.innerHTML = `<table class="data-table misclassified-table">
      <thead>
        <tr>
          <th style="width:52px">#</th>
          <th>Message</th>
          <th style="width:105px">Actual</th>
          <th style="width:115px">Predicted</th>
          <th style="width:70px">Cell</th>
          <th style="width:105px">Status</th>
          <th style="width:125px">Error type</th>
          <th style="width:92px">Confidence</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>`;
  }

  const breakdown = nb.supplementaryTestRows > 0
    ? `${nb.testRows} labeled evaluation records = ${nb.originalTestRows} original held-out test split + ${nb.supplementaryTestRows} supplementary labeled challenge records`
    : `${nb.testRows} labeled held-out test records`;
  ui.nbMisclassifiedNote.textContent =
    `Evaluation set: ${breakdown}. ` +
    `False Negative (FN) = ${nb.fn}: ` +
    (nb.fn === 0 ? "no actual Spam messages were missed." : `${nb.fn} actual Spam message(s) were predicted as Not Spam.`) +
    ` False Positive (FP) = ${nb.fp}: actual Not Spam message(s) predicted as Spam. ` +
    "Supplementary rows are used for evaluation only; they were never used for training, CV, vocabulary or IDF.";
}

function confusionCell(kind, abbr, name, value, rgb, max) {
  const alpha = value === 0 ? 0.07 : 0.18 + (value / Math.max(max, 1)) * 0.68;
  const color = alpha > 0.55 ? "#ffffff" : "#0f172a";
  return `<td class="cm-cell" style="background:rgba(${rgb},${alpha.toFixed(3)});color:${color}">` +
    `<span class="cm-abbr">${abbr}</span><strong>${value}</strong><small>${name}</small></td>`;
}

function renderEvaluationDashboard(meta) {
  if (!ui.nbMetricTiles) return;
  const nb = getNaiveBayesEvaluation(meta);
  if (!nb) {
    ui.nbMetricTiles.innerHTML = '<div class="metric-tile errors"><span class="metric-label">Evaluation unavailable</span><strong>—</strong><small>Run evaluate_models.py and refresh</small></div>';
    ui.nbConfusionMatrix.innerHTML = '<p class="small-note">No Naive Bayes evaluation record was found.</p>';
    ui.nbEvalSummary.textContent = "No actual Naive Bayes evaluation is available yet. Run evaluate_models.py, then press Refresh evaluation.";
    ui.nbEvalCounts.innerHTML = "";
    renderOutcomeMessages(null);
    return;
  }

  const generated = nb.generatedAt ? new Date(nb.generatedAt).toLocaleString() : "not recorded";
  const evaluationBreakdown = nb.supplementaryTestRows > 0
    ? ` (${nb.actualSpam} spam + ${nb.actualNotSpam} not spam; ${nb.originalTestRows} original held-out test split + ${nb.supplementaryTestRows} supplementary labeled challenge records)`
    : ` (${nb.actualSpam} spam + ${nb.actualNotSpam} not spam)`;
  ui.nbEvalSubtitle.textContent =
    `Actual Naive Bayes predictions on ${nb.testRows} labeled evaluation records${evaluationBreakdown}. ` +
    `Last evaluated: ${generated}.`;

  ui.nbMetricTiles.innerHTML = `
    <div class="metric-tile accuracy">
      <span class="metric-label">Accuracy</span>
      <strong>${percentValue(nb.accuracy)}</strong>
      <small>${nb.correct} of ${nb.total} predictions correct</small>
    </div>
    <div class="metric-tile precision">
      <span class="metric-label">Precision</span>
      <strong>${percentValue(nb.precision)}</strong>
      <small>${nb.tp} TP / ${nb.tp + nb.fp} predicted Spam</small>
    </div>
    <div class="metric-tile recall">
      <span class="metric-label">Recall</span>
      <strong>${percentValue(nb.recall)}</strong>
      <small>${nb.tp} TP / ${nb.tp + nb.fn} actual Spam</small>
    </div>
    <div class="metric-tile f1">
      <span class="metric-label">F1-score</span>
      <strong>${percentValue(nb.f1)}</strong>
      <small>Balance between precision and recall</small>
    </div>
    <div class="metric-tile errors">
      <span class="metric-label">Errors</span>
      <strong>${nb.errors}</strong>
      <small>${percentValue(nb.errorRate)} error rate · FP ${nb.fp} + FN ${nb.fn}</small>
    </div>`;

  const maxCell = Math.max(nb.tp, nb.tn, nb.fp, nb.fn, 1);
  ui.nbConfusionMatrix.innerHTML = `<table class="cm-table" aria-label="Naive Bayes confusion matrix on labeled evaluation records">
    <thead>
      <tr><th></th><th>Predicted Spam</th><th>Predicted Not Spam</th></tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">Actual Spam</th>
        ${confusionCell("tp", "TP", "True Positive", nb.tp, "220,38,38", maxCell)}
        ${confusionCell("fn", "FN", "False Negative", nb.fn, "248,113,113", maxCell)}
      </tr>
      <tr>
        <th scope="row">Actual Not Spam</th>
        ${confusionCell("fp", "FP", "False Positive", nb.fp, "245,158,11", maxCell)}
        ${confusionCell("tn", "TN", "True Negative", nb.tn, "21,128,61", maxCell)}
      </tr>
    </tbody>
  </table>
  <div class="cm-legend">
    <span><i class="lg-tp"></i>TP = actual Spam predicted Spam</span>
    <span><i class="lg-fn"></i>FN = actual Spam predicted Not Spam</span>
    <span><i class="lg-fp"></i>FP = actual Not Spam predicted Spam</span>
    <span><i class="lg-tn"></i>TN = actual Not Spam predicted Not Spam</span>
    <span>Darker cell = more messages</span>
  </div>`;

  const fnPlural = nb.fn === 1 ? "message" : "messages";
  ui.nbEvalSummary.textContent =
    `Naive Bayes classified ${nb.correct} of ${nb.total} labeled evaluation records correctly. ` +
    `It detected ${nb.tp} of ${nb.actualSpam} actual spam messages (recall ${percentValue(nb.recall)}) ` +
    `and raised ${nb.fp} false positive${nb.fp === 1 ? "" : "s"}. It missed ${nb.fn} actual spam ${fnPlural}. ` +
    `Total errors: ${nb.errors} (error rate ${percentValue(nb.errorRate)}).`;

  const counts = [
    ["Actual Spam", nb.actualSpam],
    ["Actual Not Spam", nb.actualNotSpam],
    ["Predicted Spam", nb.predictedSpam],
    ["Predicted Not Spam", nb.predictedNotSpam],
    ["TP", nb.tp],
    ["TN", nb.tn],
    ["FP", nb.fp],
    ["FN", nb.fn],
  ];
  ui.nbEvalCounts.innerHTML = counts.map(([label, value]) =>
    `<div><dt>${label}</dt><dd>${value}</dd></div>`
  ).join("");

  ui.nbEvalFootnote.textContent =
    `Positive class = Spam. Based on ${nb.total} labeled evaluation records only; ` +
    `${nb.unlabeledDataUsed ? "unlabeled data was used" : "0 unlabeled messages were used"}. ` +
    "Computed by evaluate_models.py with scikit-learn and safe division.";
  renderOutcomeMessages(nb);
}

async function refreshEvaluation() {
  const button = ui.refreshEvaluationBtn;
  if (!button) return;
  button.disabled = true;
  button.textContent = "Refreshing…";
  ui.evalRefreshNote.classList.remove("error");
  ui.evalRefreshNote.textContent = "Checking saved Python evaluation records…";
  try {
    const evaluation = await fetchJson(`/api/evaluation?refresh=${Date.now()}`);
    metadata = evaluation;
    renderHero(evaluation);
    renderMetrics(evaluation);
    renderTfidfVocabulary(evaluation);
    renderEvaluationDashboard(evaluation);
    setApiStatus("online", "Python API online");
    ui.evalRefreshNote.textContent = "Updated from the saved Python records.";
  } catch (error) {
    ui.evalRefreshNote.classList.add("error");
    ui.evalRefreshNote.textContent = `Refresh failed: ${error.message}`;
  } finally {
    button.disabled = false;
    button.textContent = "Refresh evaluation";
  }
}

async function loadDashboard() {
  setApiStatus("pending", "Connecting…");
  setResultMeta("", "Calling the Flask API. If this is the first run, Python may train and save the models now.");
  try {
    const [evaluation, examples] = await Promise.all([
      fetchJson("/api/evaluation"),
      fetchJson("/api/examples"),
    ]);
    metadata = evaluation;
    renderSamples(examples.examples);
    renderHero(evaluation);
    renderMetrics(evaluation);
    renderTfidfVocabulary(evaluation);
    renderEvaluationDashboard(evaluation);
    setApiStatus("online", "Python API online");
    setResultMeta("success", "Python backend connected. Enter a message or choose a sample.");
    refreshCurrentMessageVector();
  } catch (error) {
    setApiStatus("error", "API offline");
    setResultMeta("error", `Could not reach the Python API: ${error.message}. Start run_server.py and refresh this page.`);
    ui.results.innerHTML = `<div class="empty-state"><div class="empty-icon">!</div><h3>Flask server is not reachable</h3><p>Run <code>.venv\\Scripts\\python.exe run_server.py</code> from the <code>spam_checker</code> folder, then open <code>http://127.0.0.1:5000</code>.</p></div>`;
    renderTfidfVocabulary(null);
    renderCurrentMessageVector(null, "Start the Flask server to calculate the current message's TF-IDF vector.");
    if (ui.nbMetricTiles) {
      ui.nbMetricTiles.innerHTML = '<div class="metric-tile errors"><span class="metric-label">Evaluation unavailable</span><strong>—</strong><small>Python API offline</small></div>';
      ui.nbEvalSummary.textContent = "Start the Flask server, then reload this page or press Refresh evaluation.";
      renderOutcomeMessages(null);
    }
  }
}

/* ---------------------------- result rendering --------------------------- */

function evidenceList(items, emptyText) {
  if (!items || items.length === 0) {
    return `<p class="small-note">${emptyText}</p>`;
  }
  return items.map((item) => `<div class="evidence-item">
    <span class="word">${escapeHtml(item.token)}</span>
    <span class="value ${item.value >= 0 ? "pos" : "neg"}">${signed(item.value, 4)}</span>
  </div>`).join("");
}

function workflowStepHtml(step) {
  return `<section class="wf-step">
    <div class="wf-step-head">
      <span class="wf-step-badge">STEP ${escapeHtml(step.step)}</span>
      <h4>${escapeHtml(step.title || "")}</h4>
    </div>
    <pre class="wf-body">${escapeHtml(step.body || "")}</pre>
  </section>`;
}

function renderWorkflowBody(prediction) {
  const explanation = prediction.explanation || {};
  const steps = Array.isArray(explanation.workflow) ? explanation.workflow : [];
  const labelClass = prediction.label === "spam" ? "spam" : "ham";
  const labelText = labelClass === "spam" ? "SPAM" : "NOT SPAM";
  const topSpam = explanation.top_spam || [];
  const topNot = explanation.top_not_spam || [];
  const notes = explanation.notes || [];

  const meta = `<div class="workflow-meta">
    <span class="result-pill ${labelClass}">${labelText}</span>
    <strong>${escapeHtml(explanation.display_name || prediction.display_name || "")}</strong>
    <span class="tag">${escapeHtml(explanation.feature_type || prediction.feature_type || "")}</span>
    <span class="workflow-confidence">${number(prediction.confidence, 2)}% confidence</span>
  </div>`;

  const stepsHtml = steps.length
    ? steps.map(workflowStepHtml).join("")
    : `<pre class="wf-body">${escapeHtml(explanation.calculation || "No calculation trace is available.")}</pre>`;

  const footer = `<div class="wf-footer">
    <div class="evidence-grid">
      <div class="evidence-col"><h4>Strongest evidence toward spam</h4>${evidenceList(topSpam, "No positive spam-side terms.")}</div>
      <div class="evidence-col"><h4>Strongest evidence toward not spam</h4>${evidenceList(topNot, "No negative not-spam-side terms.")}</div>
    </div>
    ${notes.length ? `<ul class="notes-list">${notes.map((note) => `<li>${escapeHtml(note)}</li>`).join("")}</ul>` : ""}
  </div>`;

  return meta + stepsHtml + footer;
}

function renderWorkflowPanel(cards) {
  return `<section class="workflow-panel" id="workflowPanel" aria-label="Detailed prediction workflow">
    <div class="workflow-panel-head">
      <div>
        <span class="eyebrow">Detailed Python workflow</span>
        <h3>Six-step calculation trace</h3>
        <p>Computed from <code>explainer.py</code> with the fitted pipeline and this exact message. Use the model tabs to compare workflows.</p>
      </div>
      <div class="workflow-tabs" role="tablist" aria-label="Choose a model workflow">
        ${cards.map((prediction) => `<button class="workflow-tab" type="button" role="tab" aria-selected="false" data-workflow-tab="${escapeHtml(prediction.model_key)}">${escapeHtml(prediction.display_name)}</button>`).join("")}
      </div>
    </div>
    <div class="workflow-body" id="workflowBody" role="tabpanel"></div>
  </section>`;
}

function setActiveWorkflow(modelKey, scrollToPanel) {
  const data = latestPredictionData;
  if (!data || !data.predictions) return;
  const prediction = data.predictions[modelKey];
  if (!prediction) return;

  activeWorkflowModel = modelKey;
  document.querySelectorAll("[data-workflow-tab]").forEach((button) => {
    const isActive = button.getAttribute("data-workflow-tab") === modelKey;
    button.classList.toggle("active", isActive);
    button.setAttribute("aria-selected", isActive ? "true" : "false");
  });
  const body = document.getElementById("workflowBody");
  if (body) body.innerHTML = renderWorkflowBody(prediction);
  if (scrollToPanel) {
    const panel = document.getElementById("workflowPanel");
    if (panel) panel.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function scoreText(prediction) {
  const explanation = prediction.explanation || {};
  if (prediction.model_key === "naive_bayes") {
    const scores = explanation.scores || {};
    return `log score(spam) = ${number(scores.spam_log_score, 4)} · log score(not spam) = ${number(scores.not_spam_log_score, 4)}`;
  }
  if (prediction.model_key === "logistic_regression") {
    return `z = w·x + b = ${signed(explanation.decision_score, 4)} · bias ${signed(explanation.bias, 4)}`;
  }
  return `f(x) = ${signed(explanation.decision_score, 4)} · margin ${number(explanation.margin, 4)} · calibrated confidence`;
}

function renderPredictionCard(prediction) {
  const label = prediction.label === "spam" ? "spam" : "ham";
  const spamProbability = Number(prediction.probabilities?.spam ?? prediction.explanation?.probabilities?.spam ?? 0);
  const hamProbability = Number(prediction.probabilities?.["not spam"] ?? prediction.explanation?.probabilities?.["not spam"] ?? 0);
  const confidence = Number(prediction.confidence);
  const calibrated = prediction.model_key === "linear_svm";
  return `<article class="prediction-card is-${label}">
    <div class="prediction-head">
      <div><span class="prediction-model">${escapeHtml(prediction.display_name)}</span><span class="prediction-feature">${escapeHtml(prediction.feature_type)}</span></div>
      <span class="result-pill ${label}">${label === "spam" ? "SPAM" : "NOT SPAM"}</span>
    </div>
    <div class="confidence-line"><span class="confidence-value">${number(confidence, 2)}%</span><span class="confidence-caption">${calibrated ? "calibrated confidence" : "confidence"}</span></div>
    <div class="probability-track"><span class="probability-spam" style="width:${(spamProbability * 100).toFixed(2)}%"></span><span class="probability-ham" style="width:${(hamProbability * 100).toFixed(2)}%"></span></div>
    <div class="probability-labels"><span>spam ${percent(spamProbability)}</span><span>not spam ${percent(hamProbability)}</span></div>
    <div class="score-line">${escapeHtml(scoreText(prediction))}</div>
    <button class="workflow-button" type="button" data-workflow-open="${escapeHtml(prediction.model_key)}">Open 6-step detailed workflow <span aria-hidden="true">↓</span></button>
  </article>`;
}

function renderResults(data) {
  latestPredictionData = data;
  activeWorkflowModel = null;
  const order = data.model_order || Object.keys(data.predictions || {});
  if (!order.length) {
    ui.results.innerHTML = '<div class="empty-state"><h3>No models selected</h3><p>Select at least one classifier and try again.</p></div>';
    return;
  }
  const cards = order.map((key) => data.predictions[key]).filter(Boolean);
  ui.results.innerHTML = `<div class="results-grid${cards.length === 1 ? " single" : ""}">${cards.map(renderPredictionCard).join("")}</div>` +
    renderWorkflowPanel(cards);
  setActiveWorkflow(cards[0].model_key, false);
  setResultMeta("success", `Python returned ${cards.length} prediction${cards.length === 1 ? "" : "s"} in ${number(data.elapsed_ms, 1)} ms. Full six-step workflow below.`);
}

async function runPrediction() {
  if (busy) return;
  const message = ui.messageInput.value.trim();
  const models = selectedModels();
  if (!message) {
    setResultMeta("error", "Please enter a non-empty SMS message.");
    ui.messageInput.focus();
    return;
  }
  if (models.length === 0) {
    setResultMeta("error", "Select at least one model to predict.");
    return;
  }

  busy = true;
  ui.predictButton.disabled = true;
  ui.predictButton.textContent = "Python is calculating…";
  setApiStatus("pending", "Running Python…");
  setResultMeta("", `Calling /api/predict for ${models.length} model${models.length === 1 ? "" : "s"}…`);

  try {
    const data = await fetchJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, models }),
    });
    renderResults(data);
    if (data.tfidf_message_vector) {
      vectorRequestSeq += 1;
      if (vectorDebounceTimer) {
        clearTimeout(vectorDebounceTimer);
        vectorDebounceTimer = null;
      }
      renderCurrentMessageVector(data.tfidf_message_vector);
    }
    setApiStatus("online", "Python API online");
  } catch (error) {
    latestPredictionData = null;
    activeWorkflowModel = null;
    setResultMeta("error", `Prediction failed: ${error.message}`);
    setApiStatus("error", "API error");
    ui.results.innerHTML = `<div class="empty-state"><div class="empty-icon">!</div><h3>Python could not finish the prediction</h3><p>${escapeHtml(error.message)}</p></div>`;
  } finally {
    busy = false;
    ui.predictButton.disabled = false;
    ui.predictButton.textContent = "Run Python prediction";
    updateCharacterCount();
  }
}

/* ------------------------------ event wiring ----------------------------- */

ui.messageInput.addEventListener("input", updateCharacterCount);
ui.messageInput.addEventListener("input", () => scheduleCurrentVectorRefresh(350));
ui.predictButton.addEventListener("click", runPrediction);
if (ui.currentVectorRefresh) {
  ui.currentVectorRefresh.addEventListener("click", () => {
    refreshCurrentMessageVector();
  });
}
if (ui.refreshEvaluationBtn) {
  ui.refreshEvaluationBtn.addEventListener("click", refreshEvaluation);
}
if (ui.nbOutcomeFilters) {
  ui.nbOutcomeFilters.addEventListener("click", (event) => {
    const target = event.target instanceof Element ? event.target : null;
    const button = target ? target.closest("[data-outcome-filter]") : null;
    if (!button) return;
    outcomeFilter = button.getAttribute("data-outcome-filter") || "all";
    renderOutcomeMessages(metadata ? getNaiveBayesEvaluation(metadata) : null);
  });
}
if (ui.tfidfVocabSearch) {
  ui.tfidfVocabSearch.addEventListener("input", () => {
    tfidfVocabQuery = ui.tfidfVocabSearch.value;
    renderTfidfVocabRows();
  });
}
if (ui.tfidfVocabClear) {
  ui.tfidfVocabClear.addEventListener("click", () => {
    tfidfVocabQuery = "";
    if (ui.tfidfVocabSearch) {
      ui.tfidfVocabSearch.value = "";
      ui.tfidfVocabSearch.focus();
    }
    renderTfidfVocabRows();
  });
}

// Workflow tabs and the per-card "Open workflow" buttons use delegation so
// they keep working after the results panel is re-rendered.
ui.results.addEventListener("click", (event) => {
  const target = event.target instanceof Element ? event.target : null;
  if (!target) return;
  const tab = target.closest("[data-workflow-tab]");
  if (tab) {
    setActiveWorkflow(tab.getAttribute("data-workflow-tab"), false);
    return;
  }
  const opener = target.closest("[data-workflow-open]");
  if (opener) {
    setActiveWorkflow(opener.getAttribute("data-workflow-open"), true);
  }
});
ui.messageInput.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    runPrediction();
  }
});

ui.toggleModels.addEventListener("click", () => {
  const checks = Array.from(document.querySelectorAll(".model-check input"));
  const allChecked = checks.every((check) => check.checked);
  checks.forEach((check) => { check.checked = !allChecked; });
  ui.toggleModels.textContent = allChecked ? "Select all" : "Clear all";
});

document.querySelectorAll(".model-check input").forEach((input) => {
  input.addEventListener("change", () => {
    const checks = Array.from(document.querySelectorAll(".model-check input"));
    const allChecked = checks.every((check) => check.checked);
    ui.toggleModels.textContent = allChecked ? "Clear all" : "Select all";
  });
});

updateCharacterCount();
loadDashboard();
