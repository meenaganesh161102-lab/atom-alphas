const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

const state = {
  markets: { regions: [], byRegion: {} },
  verdict: "PASSED",
  mode: "ai",
  selectedUniverses: new Set(),
  selectedNeut: new Set(),
  selectedDatasets: new Set(),
  datasets: [],
};

function toast(msg) {
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = msg;
  $("#toast-area").appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : {}; } catch { data = { detail: text }; }
  if (!res.ok) {
    const msg = typeof data?.detail === "string" ? data.detail : data?.detail?.message || JSON.stringify(data);
    throw new Error(msg);
  }
  return data;
}

function switchTab(name) {
  $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name === "passed") loadPassed();
  if (name === "tasks") loadTasks();
  if (name === "settings") loadSettings();
  if (name === "dashboard") loadDashboard();
}

$$(".nav-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
$$("[data-goto]").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.goto)));

async function refreshHeader() {
  try {
    const [h, eng] = await Promise.all([api("/api/health"), api("/api/simulations/engine")]);
    $("#kpi-passed").textContent = h.passedAlphas ?? 0;
    $("#nav-passed-count").textContent = h.passedAlphas ?? 0;
    $("#kpi-checking").textContent = h.checkingAlphas ?? 0;
    $("#kpi-active").textContent = h.activeSimulations ?? 0;
    $("#kpi-tasks").textContent = h.runningTasks ?? 0;
    $("#nav-running-count").textContent = h.runningTasks ?? 0;
    $("#kpi-cores-hint").textContent = `${eng.slotsUsed ?? 0} / ${eng.slots ?? 8} cores busy`;

    const used = eng.slotsUsed || 0;
    $$("#cores-strip .core-pill").forEach((el, idx) => el.classList.toggle("active", idx < used));

    const pill = $("#brain-pill");
    if (h.session?.authenticated) {
      pill.textContent = `BRAIN · ${h.session.userId || "Connected"}`;
      pill.className = "status-pill ok";
    } else {
      pill.textContent = "BRAIN · Signed out";
      pill.className = "status-pill bad";
    }
  } catch (e) {
    console.error(e);
  }
}

async function loadDashboard() {
  await refreshHeader();
  try {
    const data = await api("/api/passed-alphas?verdict=PASSED&limit=10");
    const box = $("#dash-passed-list");
    if (!data.alphas.length) {
      box.innerHTML = `<div class="empty-note">No Atom Alphas have passed all metrics &amp; correlations yet. Start a task across any region in <b>New Atom Task</b>.</div>`;
      return;
    }
    box.innerHTML = `<table><thead><tr><th>Alpha</th><th>Market</th><th>Dataset</th><th class="num">Sharpe</th><th class="num">Fitness</th><th class="num">Turnover</th><th>Expression</th></tr></thead><tbody>${
      data.alphas.map((a) => `<tr>
        <td><a href="${a.brainUrl}" target="_blank" rel="noopener noreferrer" style="color:#60a5fa">${a.alphaId}</a></td>
        <td>${a.region} D${a.delay} · ${a.universe || ""}</td>
        <td><code>${a.datasetId}</code></td>
        <td class="num green"><b>${fmtNum(a.sharpe)}</b></td>
        <td class="num">${fmtNum(a.fitness)}</td>
        <td class="num">${fmtPct(a.turnover)}</td>
        <td class="expr-cell">${esc(a.expression)}</td>
      </tr>`).join("")
    }</tbody></table>`;
  } catch (e) { console.error(e); }
}

async function loadMarkets() {
  const m = await api("/api/auth/markets");
  state.markets = m;
  const regSel = $("#f-region");
  const filterReg = $("#filter-region");
  const curReg = regSel.value || "USA";
  regSel.innerHTML = m.regions.map((r) => `<option value="${r}">${r}</option>`).join("");
  if (m.regions.includes(curReg)) regSel.value = curReg;

  filterReg.innerHTML = `<option value="">All Regions</option>` + m.regions.map((r) => `<option value="${r}">${r}</option>`).join("");
  updateMarketChoices();
}

function updateMarketChoices() {
  const region = $("#f-region").value;
  const info = state.markets.byRegion?.[region];
  const delaySel = $("#f-delay");
  if (info?.delays?.length) {
    const curD = Number(delaySel.value);
    delaySel.innerHTML = info.delays.map((d) => `<option value="${d}">Delay ${d} (D${d})</option>`).join("");
    if (info.delays.includes(curD)) delaySel.value = String(curD);
  }
  const delay = delaySel.value;
  const dInfo = info?.byDelay?.[delay] || { universes: ["TOP3000", "TOP1000", "TOP500"], neutralizations: ["SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET", "STATISTICAL"] };

  state.selectedUniverses = new Set(dInfo.universes.slice(0, 2));
  $("#f-universes").innerHTML = dInfo.universes.map((u) => `<span class="chip ${state.selectedUniverses.has(u) ? "selected" : ""}" data-u="${u}">${u}</span>`).join("");
  $$("#f-universes .chip").forEach((c) => c.addEventListener("click", () => {
    const u = c.dataset.u;
    if (state.selectedUniverses.has(u)) { if (state.selectedUniverses.size > 1) state.selectedUniverses.delete(u); }
    else state.selectedUniverses.add(u);
    c.classList.toggle("selected", state.selectedUniverses.has(u));
    loadDatasets();
  }));

  state.selectedNeut = new Set(dInfo.neutralizations.slice(0, 4));
  $("#f-neutralizations").innerHTML = dInfo.neutralizations.map((n) => `<span class="chip ${state.selectedNeut.has(n) ? "selected" : ""}" data-n="${n}">${n}</span>`).join("");
  $$("#f-neutralizations .chip").forEach((c) => c.addEventListener("click", () => {
    const n = c.dataset.n;
    if (state.selectedNeut.has(n)) { if (state.selectedNeut.size > 1) state.selectedNeut.delete(n); }
    else state.selectedNeut.add(n);
    c.classList.toggle("selected", state.selectedNeut.has(n));
  }));

  loadDatasets();
}

$("#f-region").addEventListener("change", updateMarketChoices);
$("#f-delay").addEventListener("change", updateMarketChoices);
$("#f-ds-search").addEventListener("input", renderDatasets);
$("#btn-reload-ds").addEventListener("click", loadDatasets);

async function loadDatasets() {
  const region = $("#f-region").value;
  const delay = $("#f-delay").value;
  const univ = Array.from(state.selectedUniverses)[0] || "";
  if (!region) return;
  const res = await api(`/api/catalog/datasets?region=${encodeURIComponent(region)}&delay=${delay}&universe=${encodeURIComponent(univ)}`);
  state.datasets = res.datasets || [];
  state.selectedDatasets = new Set(state.datasets.slice(0, 1).map((d) => d.id));
  renderDatasets();
}

function renderDatasets() {
  const q = ($("#f-ds-search").value || "").trim().toLowerCase();
  const list = state.datasets.filter((d) => !q || d.id.toLowerCase().includes(q) || (d.name || "").toLowerCase().includes(q) || (d.category || "").toLowerCase().includes(q));
  const box = $("#f-datasets");
  if (!list.length) {
    box.innerHTML = `<div class="empty-note">No synced datasets found for this market. Click <b>Sync Selected Region/Market</b> above.</div>`;
    return;
  }
  box.innerHTML = list.map((d) => `
    <div class="ds-item ${state.selectedDatasets.has(d.id) ? "selected" : ""}" data-ds="${d.id}">
      <div class="ds-title">${esc(d.id)}</div>
      <div class="ds-meta">${esc(d.name || "")} · ${d.fieldCount} fields · ${esc(d.category || "")}</div>
    </div>`).join("");
  $$("#f-datasets .ds-item").forEach((el) => el.addEventListener("click", () => {
    const id = el.dataset.ds;
    if (state.mode === "manual") {
      state.selectedDatasets = new Set([id]);
      renderDatasets();
      return;
    }
    if (state.selectedDatasets.has(id)) { if (state.selectedDatasets.size > 1) state.selectedDatasets.delete(id); }
    else state.selectedDatasets.add(id);
    el.classList.toggle("selected", state.selectedDatasets.has(id));
  }));
}

$$("#mode-tabs .seg").forEach((b) => b.addEventListener("click", () => {
  state.mode = b.dataset.mode;
  $$("#mode-tabs .seg").forEach((x) => x.classList.toggle("active", x.dataset.mode === state.mode));
  $$(".mode-only").forEach((el) => el.classList.toggle("hidden", el.dataset.for !== state.mode));
}));

$("#launch-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("#launch-error").textContent = "";
  try {
    const payload = {
      name: $("#f-name").value,
      mode: state.mode,
      region: $("#f-region").value,
      delay: Number($("#f-delay").value),
      universes: Array.from(state.selectedUniverses),
      neutralizations: Array.from(state.selectedNeut),
      dataset_ids: Array.from(state.selectedDatasets),
      cores: Number($("#f-cores").value),
      max_simulations: Number($("#f-max-sims").value),
      truncation: Number($("#f-trunc").value),
      max_trade: $("#f-maxtrade").checked,
      model: $("#f-model").value || "",
      hypothesis: $("#f-hypothesis").value,
      templates: ($("#f-templates").value || "").split("\n").map((s) => s.trim()).filter(Boolean),
      expressions: ($("#f-expressions").value || "").split("\n").map((s) => s.trim()).filter(Boolean),
    };
    const res = await api("/api/atom-tasks", { method: "POST", body: JSON.stringify(payload) });
    toast(`Started Atom Task #${res.id}`);
    switchTab("tasks");
  } catch (e) {
    $("#launch-error").textContent = e.message;
  }
});

$("#btn-sync-market").addEventListener("click", async () => {
  try {
    const region = $("#f-region").value;
    const delay = Number($("#f-delay").value);
    await api("/api/catalog/sync", { method: "POST", body: JSON.stringify({ region, delay }) });
    toast(`Started BRAIN sync for ${region} D${delay}…`);
  } catch (e) { toast(e.message); }
});

$$("#verdict-tabs .seg").forEach((b) => b.addEventListener("click", () => {
  state.verdict = b.dataset.verdict;
  $$("#verdict-tabs .seg").forEach((x) => x.classList.toggle("active", x.dataset.verdict === state.verdict));
  loadPassed();
}));
$("#filter-region").addEventListener("change", loadPassed);
$("#filter-delay").addEventListener("change", loadPassed);
$("#filter-search").addEventListener("input", loadPassed);
$("#btn-refresh-passed").addEventListener("click", loadPassed);

async function loadPassed() {
  const r = $("#filter-region").value;
  const d = $("#filter-delay").value;
  const q = $("#filter-search").value;
  const qs = new URLSearchParams({ verdict: state.verdict });
  if (r) qs.set("region", r);
  if (d !== "") qs.set("delay", d);
  if (q) qs.set("q", q);
  const data = await api(`/api/passed-alphas?${qs.toString()}`);
  $("#cnt-PASSED").textContent = data.counts.PASSED ?? 0;
  $("#cnt-CHECKING").textContent = data.counts.CHECKING ?? 0;
  $("#cnt-FAILED").textContent = data.counts.FAILED ?? 0;
  $("#btn-export-csv").href = r ? `/api/passed-alphas/export.csv?region=${encodeURIComponent(r)}` : `/api/passed-alphas/export.csv`;

  const tbody = $("#passed-tbody");
  if (!data.alphas.length) {
    tbody.innerHTML = `<tr><td colspan="11" class="empty-note">No Alphas in this filter yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = data.alphas.map((a) => {
    const badgeCls = a.verdictTier === "PASSED" ? "badge-pass" : (a.verdictTier === "CHECKING" ? "badge-check" : "badge-fail");
    return `<tr>
      <td><a href="${a.brainUrl || "#"}" target="_blank" rel="noopener noreferrer" style="color:#60a5fa;font-weight:600">${a.alphaId || "—"}</a></td>
      <td>${a.region} D${a.delay}<div class="muted">${a.universe || ""}</div></td>
      <td><code>${esc(a.datasetId)}</code><div class="muted">${a.isSingleDataset === true ? "Single Data Set ✓" : (a.isSingleDataset === false ? "Not Single Set ✗" : "Checking…")}</div></td>
      <td class="num"><b>${fmtNum(a.sharpe)}</b></td>
      <td class="num">${fmtNum(a.sharpe2y)}</td>
      <td class="num">${fmtNum(a.fitness)}</td>
      <td class="num">${fmtPct(a.turnover)}</td>
      <td class="num">${fmtPct(a.returns)}</td>
      <td class="num">${a.selfCorr != null ? a.selfCorr.toFixed(2) : "—"} / ${a.prodCorr != null ? a.prodCorr.toFixed(2) : "—"}</td>
      <td><span class="badge ${badgeCls}">${a.verdictTier}</span><div class="muted" style="max-width:190px">${esc(a.verdictReason || "")}</div></td>
      <td>
        <div class="expr-cell">${esc(a.expression)}</div>
        <div class="row gap" style="margin-top:6px">
          <button class="btn btn-sm" onclick="copyText(${JSON.stringify(a.expression)})">Copy</button>
          <button class="btn btn-sm" onclick="inspectAlpha(${a.id})">Checks</button>
          <button class="btn btn-sm" onclick="recheckAlpha(${a.id})">Re-check BRAIN</button>
        </div>
      </td>
    </tr>`;
  }).join("");
}

window.copyText = (txt) => { navigator.clipboard?.writeText(txt); toast("Expression copied"); };
window.recheckAlpha = async (id) => {
  toast("Running BRAIN check…");
  try {
    const res = await api(`/api/passed-alphas/${id}/check`, { method: "POST" });
    toast(`Verdict: ${res.verdict} — ${res.reason}`);
    loadPassed();
    refreshHeader();
  } catch (e) { toast(e.message); }
};
window.inspectAlpha = async (id) => {
  const data = await api(`/api/passed-alphas?verdict=ALL&limit=500`);
  const a = data.alphas.find((x) => x.id === id);
  if (!a) return;
  $("#modal-title").textContent = `${a.alphaId || "Trial"} · ${a.region} D${a.delay} · ${a.verdictTier}`;
  $("#modal-body").innerHTML = `
    <p class="mb"><code>${esc(a.expression)}</code></p>
    <div class="muted mb">Settings: <code>${esc(JSON.stringify(a.settings))}</code></div>
    <div class="checks-grid">${(a.checks || []).map((c) => {
      const cls = c.result === "PASS" ? "badge-pass" : (c.result === "PENDING" ? "badge-check" : "badge-fail");
      return `<div class="check-box">
        <div class="row justify-between"><b>${esc(c.name)}</b><span class="badge ${cls}">${esc(c.result)}</span></div>
        <div class="muted">value: ${c.value ?? "—"} · limit: ${c.limit ?? "—"}</div>
      </div>`;
    }).join("")}</div>`;
  $("#alpha-modal").classList.remove("hidden");
};
$("#modal-close").addEventListener("click", () => $("#alpha-modal").classList.add("hidden"));
$(".modal-backdrop").addEventListener("click", () => $("#alpha-modal").classList.add("hidden"));

$("#btn-refresh-tasks").addEventListener("click", loadTasks);
async function loadTasks() {
  const data = await api("/api/atom-tasks");
  const box = $("#tasks-list");
  if (!data.tasks.length) {
    box.innerHTML = `<div class="card empty-note">No tasks yet. Create one in <b>New Atom Task</b>.</div>`;
    return;
  }
  box.innerHTML = data.tasks.map((t) => `
    <div class="card">
      <div class="row justify-between gap">
        <div>
          <div style="font-weight:600;font-size:14px">${esc(t.name)}</div>
          <div class="muted">${t.mode.toUpperCase()} · ${t.region} D${t.delay} · ${t.cores} cores · Datasets: ${t.datasets.join(", ")}</div>
        </div>
        <div class="row gap">
          <span class="badge ${t.status === "RUNNING" ? "badge-check" : "badge-pass"}">${t.status}</span>
          ${t.status === "RUNNING" ? `<button class="btn btn-sm" onclick="pauseTask(${t.id})">Pause</button>` : (t.status === "PAUSED" ? `<button class="btn btn-sm btn-primary" onclick="resumeTask(${t.id})">Resume</button>` : "")}
          <button class="btn btn-sm btn-danger" onclick="deleteTask(${t.id})">Delete</button>
        </div>
      </div>
      <div class="row gap mt">
        <span class="badge badge-pass">Passed All: ${t.counts.passed}</span>
        <span class="badge badge-check">Checking Corr: ${t.counts.checking}</span>
        <span class="badge">Completed: ${t.counts.completed} / ${t.maxSimulations}</span>
        <span class="badge">In Flight: ${t.counts.inFlight}</span>
        <span class="badge badge-fail">Atom Rejected Offline: ${t.counts.rejected}</span>
      </div>
      ${t.message ? `<div class="muted mt">${esc(t.message)}</div>` : ""}
    </div>`).join("");
}

window.pauseTask = async (id) => { await api(`/api/atom-tasks/${id}/pause`, { method: "POST" }); loadTasks(); };
window.resumeTask = async (id) => { await api(`/api/atom-tasks/${id}/resume`, { method: "POST" }); loadTasks(); };
window.deleteTask = async (id) => { await api(`/api/atom-tasks/${id}`, { method: "DELETE" }); loadTasks(); };

async function loadSettings() {
  const [auth, scopes, llm] = await Promise.all([api("/api/auth/status"), api("/api/catalog/scopes"), api("/api/llm/status")]);
  $("#auth-detail").textContent = auth.session?.authenticated
    ? `Signed in as ${auth.session.userId}${auth.email ? ` (${auth.email})` : ""}`
    : `Not signed in.${auth.email ? ` Saved email: ${auth.email}` : ""}`;

  $("#sync-scopes").innerHTML = scopes.scopes.length
    ? scopes.scopes.map((s) => `<div class="small-item"><span>${s.region} D${s.delay} · ${s.universe}</span><span>${s.datasets} datasets · ${s.fields} fields</span></div>`).join("")
    : `<div class="muted">No markets synced yet in ~/.atom-alphas. Click <b>Sync Catalog</b> above.</div>`;

  $("#llm-info").innerHTML = llm.keys.length
    ? llm.keys.map((k) => `<div class="small-item"><span>${k.provider} · ${esc(k.label)} (${k.hint})</span><span class="muted">${k.lastError ? esc(k.lastError.slice(0, 60)) : "OK"}</span></div>`).join("")
    : `<div class="muted">No LLM keys configured yet. Click <b>Import BRAIN &amp; LLM Keys from Alpha Harness</b> or add one below.</div>`;

  const modelSel = $("#f-model");
  modelSel.innerHTML = llm.runnable.length
    ? llm.runnable.map((m) => `<option value="${esc(m.ref)}">${esc(m.ref)} (${m.remainingToday} left today)</option>`).join("")
    : `<option value="">Add or import LLM key first</option>`;
}

async function importHarness() {
  try {
    const res = await api("/api/auth/import-harness", { method: "POST" });
    toast(`Imported ${res.imported.credentials} BRAIN login, ${res.imported.keys} LLM keys, ${res.imported.models} models.`);
    await Promise.all([refreshHeader(), loadMarkets(), loadSettings()]);
  } catch (e) { toast(e.message); }
}
$("#btn-quick-import").addEventListener("click", importHarness);
$("#btn-import-harness").addEventListener("click", importHarness);
$("#btn-logout").addEventListener("click", async () => { await api("/api/auth/logout", { method: "POST" }); refreshHeader(); loadSettings(); });

$("#login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await api("/api/auth/login", { method: "POST", body: JSON.stringify({ email: $("#login-email").value, password: $("#login-pass").value }) });
    toast("Signed in to BRAIN");
    await Promise.all([refreshHeader(), loadMarkets(), loadSettings()]);
  } catch (err) { toast(err.message); }
});

$("#btn-start-sync").addEventListener("click", async () => {
  try {
    const region = $("#sync-region").value || null;
    await api("/api/catalog/sync", { method: "POST", body: JSON.stringify({ region }) });
    toast(`Catalog sync started (${region || "ALL regions"})`);
    setTimeout(loadSettings, 3000);
  } catch (e) { toast(e.message); }
});

$("#key-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await api("/api/llm/keys", {
      method: "POST",
      body: JSON.stringify({ provider: $("#key-provider").value, label: $("#key-label").value, secret: $("#key-secret").value }),
    });
    $("#key-secret").value = "";
    toast("API key saved");
    loadSettings();
  } catch (err) { toast(err.message); }
});

function fmtNum(v) { return v == null ? "—" : Number(v).toFixed(2); }
function fmtPct(v) { return v == null ? "—" : `${(Number(v) * 100).toFixed(2)}%`; }
function esc(s) {
  return String(s ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
}

function connectWs() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = () => {
    refreshHeader();
    if ($("#tab-tasks").classList.contains("active")) loadTasks();
    if ($("#tab-passed").classList.contains("active")) loadPassed();
    if ($("#tab-dashboard").classList.contains("active")) loadDashboard();
  };
  ws.onclose = () => setTimeout(connectWs, 3000);
}

(async function init() {
  await Promise.all([refreshHeader(), loadMarkets(), loadSettings(), loadDashboard()]);
  connectWs();
  setInterval(refreshHeader, 4000);
})();
