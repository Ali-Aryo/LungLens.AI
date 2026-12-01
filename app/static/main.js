// Everything here is driven by /api/models, so new tasks, classes and models
// added in app/model.py show up without changes to this file.

const CLASS_COLORS = {
  NORMAL: "var(--normal)",
  PNEUMONIA: "var(--pneumonia)",
  BACTERIA: "var(--bacteria)",
  VIRUS: "var(--virus)",
};
// used for any class not listed above (e.g. new classes in the final)
const FALLBACK_COLORS = ["#2f6fa3", "#b7791f", "#4a6d7c", "#8a5a44", "#5b7a2f"];

// big result heading
const RESULT_NAMES = {
  NORMAL: "Normal",
  PNEUMONIA: "Pneumonia",
  BACTERIA: "Bacterial pneumonia",
  VIRUS: "Viral pneumonia",
};

// probability rows, legend
const SHORT_NAMES = {
  NORMAL: "Normal",
  PNEUMONIA: "Pneumonia",
  BACTERIA: "Bacterial",
  VIRUS: "Viral",
};

const ALL = "all"; // model picker value for the compare view

const el = (id) => document.getElementById(id);

const state = {
  tasks: [],
  models: [],
  task: null,
  modelId: null,
  file: null,
  imageUrl: null,
  requestId: 0,
};

function percent(p) {
  return `${(p * 100).toFixed(1)}%`;
}

function titleCase(name) {
  return name.charAt(0) + name.slice(1).toLowerCase();
}

function resultName(c) {
  return RESULT_NAMES[c] || titleCase(c);
}

function shortName(c) {
  return SHORT_NAMES[c] || titleCase(c);
}

function currentTask() {
  return state.tasks.find((t) => t.id === state.task);
}

function classColor(c) {
  if (CLASS_COLORS[c]) return CLASS_COLORS[c];
  const i = currentTask().classes.indexOf(c);
  return FALLBACK_COLORS[(i < 0 ? 0 : i) % FALLBACK_COLORS.length];
}

function taskModels(task = state.task) {
  return state.models.filter((m) => m.task === task);
}

function readyModels(task = state.task) {
  return taskModels(task).filter((m) => m.available);
}

/* ---------- task + model pickers ---------- */

async function loadModels() {
  try {
    const res = await fetch("/api/models");
    const data = await res.json();
    state.tasks = data.tasks;
    state.models = data.models;
  } catch {
    showError("Can't reach the server. Start it with python -m app.server and reload.");
    return;
  }

  const firstTask = state.tasks.find((t) => readyModels(t.id).length) || state.tasks[0];
  selectTask(firstTask.id);
}

function selectTask(task) {
  state.task = task;
  // keep the same model type (e.g. ResNet-18) when switching tasks, if it's ready
  const prev = state.models.find((m) => m.id === state.modelId);
  const same = prev && readyModels().find((m) => m.name.split(" ")[0] === prev.name.split(" ")[0]);
  if (state.modelId === ALL && readyModels().length > 1) {
    // stay on compare
  } else if (same) {
    state.modelId = same.id;
  } else {
    const first = readyModels()[0] || taskModels()[0];
    state.modelId = first ? first.id : null;
  }
  renderPickers();
  renderModelCard();
}

function segment(groupName, value, text, checked, disabled, title, onChange) {
  const label = document.createElement("label");
  label.className = "segment";
  label.title = title;
  label.innerHTML = `<input type="radio"><span></span>`;
  const input = label.querySelector("input");
  input.name = groupName;
  input.value = value;
  input.checked = checked;
  input.disabled = disabled;
  input.addEventListener("change", onChange);
  label.querySelector("span").textContent = text;
  return label;
}

function renderPickers() {
  const taskBox = el("task-options");
  taskBox.innerHTML = "";
  for (const t of state.tasks) {
    const ready = readyModels(t.id).length > 0;
    taskBox.appendChild(
      segment("task", t.id, t.name, t.id === state.task, !ready,
        ready ? t.name : "No models for this task in models/ yet",
        () => {
          selectTask(t.id);
          if (state.file) runPrediction();
        })
    );
  }

  const modelBox = el("model-options");
  modelBox.innerHTML = "";
  for (const m of taskModels()) {
    modelBox.appendChild(
      segment("model", m.id, m.name, m.id === state.modelId, !m.available,
        m.available ? m.name : `${m.file} is missing from models/`,
        () => pickModel(m.id))
    );
  }
  const canCompare = readyModels().length > 1;
  modelBox.appendChild(
    segment("model", ALL, "All models", state.modelId === ALL, !canCompare,
      canCompare ? "Run every model on the same X-ray" : "Needs at least two models in models/",
      () => pickModel(ALL))
  );
}

function pickModel(id) {
  state.modelId = id;
  renderModelCard();
  if (state.file) runPrediction();
}

/* ---------- model card ---------- */

function renderModelCard() {
  const stats = el("stats");
  const tableWrap = el("compare-table-wrap");
  const missing = el("model-missing");
  const note = el("model-card-note");
  stats.innerHTML = "";
  tableWrap.hidden = true;
  missing.hidden = true;

  if (state.modelId === ALL) {
    renderCompareTable();
    return;
  }

  const m = state.models.find((x) => x.id === state.modelId);
  if (!m) return;
  el("model-card-title").textContent = `${m.name}: ${currentTask().name.toLowerCase()}`;

  if (!m.available) {
    missing.hidden = false;
    missing.textContent = m.kind === "knn"
      ? `KNN needs the training images in models/${m.file}. Build it with python -m app.build_knn_data (see README), then restart the server.`
      : `Weights not found. Put ${m.file} in the models/ folder and restart the server.`;
  }

  if (!m.metrics) {
    note.textContent = "Test results for this model aren't in yet.";
    return;
  }
  note.textContent = m.metrics_source;
  for (const [label, value] of m.metrics) {
    const row = document.createElement("div");
    row.innerHTML = "<dd></dd><dt></dt>";
    row.querySelector("dd").textContent = value.toFixed(3);
    row.querySelector("dt").textContent = label;
    stats.appendChild(row);
  }
}

function renderCompareTable() {
  const models = taskModels().filter((m) => m.metrics);
  el("model-card-title").textContent = `All models: ${currentTask().name.toLowerCase()}`;
  el("model-card-note").textContent = models.length
    ? models[0].metrics_source
    : "Test results for these models aren't in yet.";
  if (!models.length) return;

  // one column per model, one row per metric (in the order the first model lists them);
  // the best value in each row is bold
  const metrics = models[0].metrics.map(([label]) => label);
  const value = (m, label) => (m.metrics.find(([l]) => l === label) || [])[1];

  const table = el("compare-table");
  table.innerHTML = "";
  const head = table.createTHead().insertRow();
  head.appendChild(Object.assign(document.createElement("th"), { scope: "col", textContent: "Test score" }));
  for (const m of models) {
    head.appendChild(Object.assign(document.createElement("th"), { scope: "col", textContent: m.name }));
  }
  const body = table.createTBody();
  for (const label of metrics) {
    const row = body.insertRow();
    row.appendChild(Object.assign(document.createElement("th"), { scope: "row", textContent: label }));
    const best = Math.max(...models.map((m) => value(m, label) ?? -Infinity));
    for (const m of models) {
      const v = value(m, label);
      const cell = row.insertCell();
      cell.textContent = v == null ? "–" : v.toFixed(3);
      if (v != null && v === best) cell.className = "best";
    }
  }
  el("compare-table-wrap").hidden = false;
}

/* ---------- image input ---------- */

function setImage(file) {
  if (!file || !file.type.startsWith("image/")) {
    showError("That file isn't an image. Use a JPEG or PNG.");
    return;
  }
  state.file = file;
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.imageUrl = URL.createObjectURL(file);

  const img = el("xray");
  const lightbox = el("lightbox");
  lightbox.classList.remove("lit");
  img.onload = () => requestAnimationFrame(() => lightbox.classList.add("lit"));
  img.src = state.imageUrl;
  img.alt = `Chest X-ray: ${file.name}`;
  img.hidden = false;
  el("dropzone").hidden = true;

  el("filename").textContent = file.name;
  el("viewer-bar").hidden = false;

  runPrediction();
}

el("file-input").addEventListener("change", (e) => {
  setImage(e.target.files[0]);
  e.target.value = ""; // allow picking the same file again
});

const lightbox = el("lightbox");
["dragenter", "dragover"].forEach((type) =>
  lightbox.addEventListener(type, (e) => {
    e.preventDefault();
    lightbox.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((type) =>
  lightbox.addEventListener(type, (e) => {
    e.preventDefault();
    lightbox.classList.remove("dragover");
  })
);
lightbox.addEventListener("drop", (e) => setImage(e.dataTransfer.files[0]));

// paste from clipboard works too
window.addEventListener("paste", (e) => {
  const item = [...e.clipboardData.items].find((i) => i.type.startsWith("image/"));
  if (item) setImage(item.getAsFile());
});

/* ---------- prediction ---------- */

async function runPrediction() {
  if (!state.file || !state.modelId) return;
  const comparing = state.modelId === ALL;
  const requestId = ++state.requestId;

  el("result").classList.add("loading");
  el("result-error").hidden = true;
  if (el("result-body").hidden && el("compare-body").hidden) {
    el("result-empty").hidden = false;
    el("result-empty").textContent = comparing ? "Running every model…" : "Reading the X-ray…";
  }

  const form = new FormData();
  form.append("file", state.file);
  if (comparing) form.append("task", state.task);
  else form.append("model", state.modelId);

  let data;
  try {
    const res = await fetch(comparing ? "/api/compare" : "/api/predict", { method: "POST", body: form });
    data = await res.json();
    if (!res.ok) throw new Error(data.detail || `Server returned ${res.status}.`);
  } catch (err) {
    if (requestId === state.requestId) showError(err.message);
    return;
  } finally {
    if (requestId === state.requestId) el("result").classList.remove("loading");
  }

  // ignore responses from an older request (e.g. user switched model mid-request)
  if (requestId !== state.requestId) return;
  if (comparing) renderCompare(data);
  else renderResult(data);
}

function showOnly(id) {
  for (const x of ["result-empty", "result-body", "compare-body", "result-error"]) el(x).hidden = x !== id;
}

function renderResult(data) {
  const probs = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
  const model = state.models.find((m) => m.id === data.model);
  showOnly("result-body");

  const label = el("result-label");
  label.textContent = resultName(data.label);
  label.style.setProperty("--label-color", classColor(data.label));

  el("result-sub").textContent =
    `${percent(data.probabilities[data.label])} confident, using ${model ? model.name : data.model}`;

  const list = el("probs");
  list.innerHTML = "";
  const hasThreshold = data.threshold != null;
  const positive = currentTask().classes[1];

  for (const [name, p] of probs) {
    const li = document.createElement("li");
    li.className = "prob-row";
    li.innerHTML = `
      <span class="prob-name"></span>
      <span class="prob-value"></span>
      <div class="prob-track" role="presentation"><div class="prob-fill"></div></div>`;
    li.querySelector(".prob-name").textContent = shortName(name);
    li.querySelector(".prob-value").textContent = percent(p);
    const fill = li.querySelector(".prob-fill");
    fill.style.setProperty("--bar-color", classColor(name));

    if (hasThreshold && name === positive) {
      const tick = document.createElement("div");
      tick.className = "prob-threshold";
      tick.style.left = `${data.threshold * 100}%`;
      tick.title = `Decision threshold (${data.threshold})`;
      li.querySelector(".prob-track").appendChild(tick);
    }
    list.appendChild(li);
    requestAnimationFrame(() => (fill.style.width = `${p * 100}%`));
  }

  const note = document.createElement("li");
  note.innerHTML = `<p class="threshold-note"></p>`;
  note.firstChild.textContent = hasThreshold
    ? `The line marks the ${data.threshold} cutoff: above it the model calls ${shortName(positive).toLowerCase()}.`
    : "The model picks whichever class has the highest probability.";
  list.appendChild(note);
}

function renderCompare(data) {
  showOnly("compare-body");
  const classes = currentTask().classes;
  const labels = new Set(data.results.map((r) => r.label));

  const summary = el("compare-summary");
  if (labels.size === 1) {
    const only = [...labels][0];
    summary.textContent = `All ${data.results.length} models say ${resultName(only).toLowerCase()}`;
    summary.style.setProperty("--label-color", classColor(only));
  } else {
    summary.textContent = "The models disagree";
    summary.style.setProperty("--label-color", "var(--ink)");
  }

  const list = el("compare-list");
  list.innerHTML = "";
  for (const r of data.results) {
    const model = state.models.find((m) => m.id === r.model);
    const li = document.createElement("li");
    li.className = "compare-row";
    li.innerHTML = `
      <span class="compare-model"></span>
      <span class="compare-pred"></span>
      <div class="stack" role="img"></div>`;
    li.querySelector(".compare-model").textContent = model ? model.name : r.model;
    const pred = li.querySelector(".compare-pred");
    pred.textContent = `${shortName(r.label)} ${percent(r.probabilities[r.label])}`;
    pred.style.setProperty("--label-color", classColor(r.label));

    const stack = li.querySelector(".stack");
    stack.setAttribute("aria-label",
      classes.map((c) => `${shortName(c)} ${percent(r.probabilities[c])}`).join(", "));
    for (const c of classes) {
      const seg = document.createElement("div");
      seg.className = "stack-seg";
      seg.style.background = classColor(c);
      seg.style.width = "0";
      seg.title = `${shortName(c)} ${percent(r.probabilities[c])}`;
      stack.appendChild(seg);
      requestAnimationFrame(() => (seg.style.width = `${r.probabilities[c] * 100}%`));
    }
    list.appendChild(li);
  }

  const legend = el("legend");
  legend.innerHTML = "";
  for (const c of classes) {
    const li = document.createElement("li");
    li.innerHTML = `<span class="swatch"></span><span></span>`;
    li.querySelector(".swatch").style.background = classColor(c);
    li.lastChild.textContent = shortName(c);
    legend.appendChild(li);
  }
}

function showError(message) {
  showOnly("result-error");
  el("result-error").textContent = message;
}

loadModels();
