// Everything here is driven by /api/models, so new milestones, classes and models
// added in app/model.py show up without changes to this file.

const CLASS_COLORS = {
  NORMAL: "var(--normal)",
  PNEUMONIA: "var(--pneumonia)",
  BACTERIA: "var(--bacteria)",
  VIRUS: "var(--virus)",
  COVID: "var(--covid)",
  LUNG_OPACITY: "var(--opacity)",
  VIRAL_PNEUMONIA: "var(--virus)",
};
// used for any class not listed above (e.g. new classes in the final)
const FALLBACK_COLORS = ["#b7791f", "#2f6fa3", "#4a6d7c", "#8a5a44", "#5b7a2f"];

// big result heading
const RESULT_NAMES = {
  NORMAL: "Normal",
  PNEUMONIA: "Pneumonia",
  BACTERIA: "Bacterial pneumonia",
  VIRUS: "Viral pneumonia",
  COVID: "COVID-19",
  LUNG_OPACITY: "Lung opacity",
  VIRAL_PNEUMONIA: "Viral pneumonia",
};

// probability rows, legend
const SHORT_NAMES = {
  NORMAL: "Normal",
  PNEUMONIA: "Pneumonia",
  BACTERIA: "Bacterial",
  VIRUS: "Viral",
  COVID: "COVID-19",
  LUNG_OPACITY: "Lung opacity",
  VIRAL_PNEUMONIA: "Viral pneumonia",
};

const ALL = "all";     // model picker value: every model in the current set
const EVERY = "all";   // set menu value: every model from every set (sent to /api/compare as set=all)

const el = (id) => document.getElementById(id);

const state = {
  sets: [],
  models: [],
  setId: null,
  modelId: null,
  file: null,
  imageUrl: null,
  requestId: 0,
};

function percent(p) {
  return `${(p * 100).toFixed(1)}%`;
}

function titleCase(name) {
  return name.charAt(0) + name.slice(1).toLowerCase().replace(/_/g, " ");
}

function resultName(c) {
  return RESULT_NAMES[c] || titleCase(c);
}

function shortName(c) {
  return SHORT_NAMES[c] || titleCase(c);
}

function setById(id) {
  return state.sets.find((s) => s.id === id);
}

// every class across all sets, in first-seen order (keeps fallback colours stable)
function allClasses() {
  return [...new Set(state.sets.flatMap((s) => s.classes))];
}

function classColor(c) {
  if (CLASS_COLORS[c]) return CLASS_COLORS[c];
  const extra = allClasses().filter((x) => !CLASS_COLORS[x]);
  return FALLBACK_COLORS[Math.max(0, extra.indexOf(c)) % FALLBACK_COLORS.length];
}

function setModels(setId = state.setId) {
  return state.models.filter((m) => m.set === setId);
}

function readyModels(setId = state.setId) {
  return setId === EVERY
    ? state.models.filter((m) => m.available)
    : setModels(setId).filter((m) => m.available);
}

function modelName(m) {
  return m ? m.name : "";
}

/* ---------- model set + model pickers ---------- */

async function loadModels() {
  try {
    const res = await fetch("/api/models");
    const data = await res.json();
    state.sets = data.sets;
    state.models = data.models;
  } catch {
    showError("Can't reach the server. Start it with python -m app.server and reload.");
    return;
  }

  const first = state.sets.find((s) => readyModels(s.id).length) || state.sets[0];
  renderSetSelect();
  selectSet(first.id);
}

function renderSetSelect() {
  const select = el("set-select");
  select.innerHTML = "";
  for (const s of state.sets) {
    const opt = new Option(s.name, s.id);
    if (!readyModels(s.id).length) {
      opt.disabled = true;
      opt.textContent = `${s.name} (no files in models/)`;
    }
    select.appendChild(opt);
  }
  const every = new Option("Every model, all milestones", EVERY);
  every.disabled = readyModels(EVERY).length < 2;
  select.appendChild(every);
}

el("set-select").addEventListener("change", (e) => {
  selectSet(e.target.value);
  if (state.file) runPrediction();
});

function selectSet(setId) {
  const prev = state.models.find((m) => m.id === state.modelId);
  state.setId = setId;
  el("set-select").value = setId;

  if (setId === EVERY) {
    state.modelId = ALL;
  } else if (state.modelId === ALL && readyModels().length > 1) {
    // stay on the comparison
  } else {
    // keep the same kind of model (e.g. ResNet-18) when switching sets, if it's ready
    const same = prev && readyModels().find((m) => m.name === prev.name);
    const first = same || readyModels()[0] || setModels()[0];
    state.modelId = first ? first.id : null;
  }
  renderModelPills();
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

function renderModelPills() {
  const picker = el("model-picker");
  picker.hidden = state.setId === EVERY;
  if (picker.hidden) return;

  const box = el("model-options");
  box.innerHTML = "";
  for (const m of setModels()) {
    box.appendChild(
      segment("model", m.id, m.name, m.id === state.modelId, !m.available,
        m.available ? m.name : `${m.file} is missing from models/`,
        () => pickModel(m.id))
    );
  }
  const canCompare = readyModels().length > 1;
  box.appendChild(
    segment("model", ALL, "All models", state.modelId === ALL, !canCompare,
      canCompare ? "Run every model in this set on the same X-ray" : "Needs at least two models in models/",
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
  const tables = el("compare-tables");
  const missing = el("model-missing");
  const note = el("model-card-note");
  stats.innerHTML = "";
  tables.innerHTML = "";
  tables.hidden = true;
  missing.hidden = true;

  if (state.setId === EVERY) {
    el("model-card-title").textContent = "Scores by model set";
    note.textContent = "Each table comes from its own milestone's evaluation, listed under its name.";
    for (const s of state.sets) {
      const models = setModels(s.id).filter((m) => m.metrics);
      if (models.length) tables.appendChild(scoreTable(models, s.name, models[0].metrics_source));
    }
    tables.hidden = false;
    return;
  }

  const set = setById(state.setId);
  if (state.modelId === ALL) {
    const models = setModels().filter((m) => m.metrics);
    el("model-card-title").textContent = `All models: ${set.name}`;
    note.textContent = models.length ? models[0].metrics_source : "Scores for these models aren't in yet.";
    if (models.length) {
      tables.appendChild(scoreTable(models));
      tables.hidden = false;
    }
    return;
  }

  const m = state.models.find((x) => x.id === state.modelId);
  if (!m) return;
  el("model-card-title").textContent = `${m.name}: ${set.name}`;

  if (!m.available) {
    missing.hidden = false;
    missing.textContent = m.kind === "knn"
      ? `KNN needs the training images in models/${m.file}. Build it with python -m app.build_knn_data (see README), then restart the server.`
      : `Weights not found. Put ${m.file} in the models/ folder and restart the server.`;
  }

  if (!m.metrics) {
    note.textContent = "Scores for this model aren't in yet.";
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

// one column per model, one row per metric; the best value in each row is bold
function scoreTable(models, heading, source) {
  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  if (heading) {
    const h = document.createElement("h4");
    h.className = "table-heading";
    h.textContent = heading;
    wrap.appendChild(h);
    const p = document.createElement("p");
    p.className = "table-source";
    p.textContent = source;
    wrap.appendChild(p);
  }

  const metrics = [...new Set(models.flatMap((m) => m.metrics.map(([label]) => label)))];
  const value = (m, label) => (m.metrics.find(([l]) => l === label) || [])[1];

  const table = document.createElement("table");
  table.className = "compare-table";
  const head = table.createTHead().insertRow();
  head.appendChild(Object.assign(document.createElement("th"), { scope: "col", textContent: "Score" }));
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
      if (v != null && v === best && models.length > 1) cell.className = "best";
    }
  }
  wrap.appendChild(table);
  return wrap;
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
  if (comparing) form.append("set", state.setId);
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
  const set = setById(model.set);
  showOnly("result-body");

  const label = el("result-label");
  label.textContent = resultName(data.label);
  label.style.setProperty("--label-color", classColor(data.label));

  el("result-sub").textContent =
    `${percent(data.probabilities[data.label])} confident, using ${modelName(model)} (${set.name.split(":")[0]})`;

  const list = el("probs");
  list.innerHTML = "";
  const hasThreshold = data.threshold != null;
  const positive = set.classes[1];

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

function compareRow(r) {
  const model = state.models.find((m) => m.id === r.model);
  const classes = setById(model.set).classes;
  const li = document.createElement("li");
  li.className = "compare-row";
  li.innerHTML = `
    <span class="compare-model"></span>
    <span class="compare-pred"></span>
    <div class="stack" role="img"></div>`;
  li.querySelector(".compare-model").textContent = modelName(model);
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
  return li;
}

function renderCompare(data) {
  showOnly("compare-body");
  const everything = data.set === EVERY;
  const summary = el("compare-summary");
  const list = el("compare-list");
  list.innerHTML = "";

  if (everything) {
    const sets = new Set(data.results.map((r) => state.models.find((m) => m.id === r.model).set));
    summary.textContent = `${data.results.length} models across ${sets.size} model sets`;
    summary.style.setProperty("--label-color", "var(--ink)");
    // group rows under each set's name, in the same order as the set menu
    for (const s of state.sets) {
      const rows = data.results.filter((r) => state.models.find((m) => m.id === r.model).set === s.id);
      if (!rows.length) continue;
      const heading = document.createElement("li");
      heading.className = "compare-group";
      heading.textContent = s.name;
      list.appendChild(heading);
      rows.forEach((r) => list.appendChild(compareRow(r)));
    }
  } else {
    const labels = new Set(data.results.map((r) => r.label));
    if (labels.size === 1) {
      const only = [...labels][0];
      summary.textContent = `All ${data.results.length} models say ${resultName(only).toLowerCase()}`;
      summary.style.setProperty("--label-color", classColor(only));
    } else {
      summary.textContent = "The models disagree";
      summary.style.setProperty("--label-color", "var(--ink)");
    }
    data.results.forEach((r) => list.appendChild(compareRow(r)));
  }

  // legend: every class that appears in these results' sets
  const shown = new Set(data.results.flatMap((r) => Object.keys(r.probabilities)));
  const legend = el("legend");
  legend.innerHTML = "";
  for (const c of allClasses().filter((x) => shown.has(x))) {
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
