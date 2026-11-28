const CLASS_COLORS = {
  NORMAL: "var(--normal)",
  PNEUMONIA: "var(--pneumonia)",
  BACTERIA: "var(--bacteria)",
  VIRUS: "var(--virus)",
};

// big result heading
const RESULT_NAMES = {
  NORMAL: "Normal",
  PNEUMONIA: "Pneumonia",
  BACTERIA: "Bacterial pneumonia",
  VIRUS: "Viral pneumonia",
};

// probability rows
const SHORT_NAMES = {
  NORMAL: "Normal",
  PNEUMONIA: "Pneumonia",
  BACTERIA: "Bacterial",
  VIRUS: "Viral",
};

const el = (id) => document.getElementById(id);

const state = {
  tasks: {},
  models: [],
  task: null,
  arch: null,
  file: null,
  imageUrl: null,
  requestId: 0,
};

function percent(p) {
  return `${(p * 100).toFixed(1)}%`;
}

function currentModel() {
  return state.models.find((m) => m.task === state.task && m.arch === state.arch);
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

  const first = state.models.find((m) => m.available) || state.models[0];
  state.task = first.task;
  state.arch = first.arch;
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
  for (const [task, text] of Object.entries(state.tasks)) {
    const anyReady = state.models.some((m) => m.task === task && m.available);
    taskBox.appendChild(
      segment("task", task, text, task === state.task, !anyReady,
        anyReady ? text : "No weights for this task in models/ yet",
        () => {
          state.task = task;
          // keep the same model type if it's ready for this task, otherwise switch
          const m = currentModel();
          if (!m || !m.available) {
            const ready = state.models.find((x) => x.task === task && x.available);
            if (ready) state.arch = ready.arch;
          }
          renderPickers();
          renderModelCard();
          if (state.file) runPrediction();
        })
    );
  }

  const archBox = el("arch-options");
  archBox.innerHTML = "";
  const archs = [...new Set(state.models.map((m) => m.arch))];
  for (const arch of archs) {
    const m = state.models.find((x) => x.task === state.task && x.arch === arch);
    const ready = m && m.available;
    archBox.appendChild(
      segment("arch", arch, arch, arch === state.arch, !ready,
        ready ? arch : `${m ? m.file : arch} is missing from models/`,
        () => {
          state.arch = arch;
          renderModelCard();
          if (state.file) runPrediction();
        })
    );
  }
}

function renderModelCard() {
  const m = currentModel();
  if (!m) return;
  el("model-card-title").textContent = `${m.arch}: ${state.tasks[m.task].toLowerCase()}`;

  const stats = el("stats");
  stats.innerHTML = "";
  el("model-missing").hidden = m.available;
  el("missing-file").textContent = m.file;

  const note = el("model-card-note");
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
  const m = currentModel();
  if (!state.file || !m) return;
  const requestId = ++state.requestId;

  el("result").classList.add("loading");
  el("result-error").hidden = true;
  if (el("result-body").hidden) {
    el("result-empty").hidden = false;
    el("result-empty").textContent = "Reading the X-ray…";
  }

  const form = new FormData();
  form.append("file", state.file);
  form.append("model", m.id);

  let data;
  try {
    const res = await fetch("/api/predict", { method: "POST", body: form });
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
  renderResult(data);
}

function renderResult(data) {
  const probs = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
  const model = state.models.find((m) => m.id === data.model);

  el("result-empty").hidden = true;
  el("result-error").hidden = true;
  el("result-body").hidden = false;

  const label = el("result-label");
  label.textContent = RESULT_NAMES[data.label] || data.label;
  label.style.setProperty("--label-color", CLASS_COLORS[data.label] || "var(--ink)");

  el("result-sub").textContent =
    `${percent(data.probabilities[data.label])} confident, using ${model ? model.arch : data.model}`;

  const list = el("probs");
  list.innerHTML = "";
  const hasThreshold = data.threshold != null;

  for (const [name, p] of probs) {
    const li = document.createElement("li");
    li.className = "prob-row";
    li.innerHTML = `
      <span class="prob-name"></span>
      <span class="prob-value"></span>
      <div class="prob-track" role="presentation"><div class="prob-fill"></div></div>`;
    li.querySelector(".prob-name").textContent = SHORT_NAMES[name] || name;
    li.querySelector(".prob-value").textContent = percent(p);
    const fill = li.querySelector(".prob-fill");
    fill.style.setProperty("--bar-color", CLASS_COLORS[name] || "var(--blue)");

    if (hasThreshold && name === "PNEUMONIA") {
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
    ? `The line marks the ${data.threshold} cutoff: above it the model calls pneumonia.`
    : "The model picks whichever class has the highest probability.";
  list.appendChild(note);
}

function showError(message) {
  el("result-empty").hidden = true;
  el("result-body").hidden = true;
  const err = el("result-error");
  err.textContent = message;
  err.hidden = false;
}

loadModels();
