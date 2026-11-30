import { loadPredictor, NAMES } from "./model.js";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const label = (p) => (p >= 0.5 ? "positive" : "negative");
const ORDER = ["lstm", "bilstm", "bilstm_attention", "tfidf", "ensemble"];
const EXAMPLES = [
  "I expected to hate this film, but by the end it had completely won me over.",
  "The cast is great and the trailer looked brilliant, yet the film itself is a dull, lifeless mess.",
  "Not the worst thing I've seen this year, but definitely not good either.",
  "A quiet, beautifully acted drama. The ending stayed with me for days.",
];

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", x === b));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === b.dataset.tab));
}));

// ---------------------------------------------------------------- loading
let loaded = 0;
let total = 1;
let space = null;

async function fetchResponse(name) {
  let res = await fetch(name);
  // Large files are stored with Git LFS; if the static host returns the pointer, use the Hub URL.
  if (res.ok && Number(res.headers.get("content-length") || 1e9) < 300 && space) {
    const text = await res.clone().text();
    if (text.startsWith("version https://git-lfs")) res = await fetch(`https://huggingface.co/spaces/${space}/resolve/main/${name}`);
  }
  if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
  return res;
}

async function fetchJSON(name) {
  return (await fetchResponse(name)).json();
}

async function fetchBytes(name) {
  const res = await fetchResponse(name);
  if (!res.body) return res.arrayBuffer();
  const reader = res.body.getReader();
  const chunks = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.length;
    loaded += value.length;
    $("load-bar").style.width = `${Math.min(100, (100 * loaded) / total).toFixed(1)}%`;
    $("load-note").textContent = `${(loaded / 1e6).toFixed(1)} of about ${(total / 1e6).toFixed(0)} MB`;
  }
  const out = new Uint8Array(size);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out.buffer;
}

let predictor = null;

async function start() {
  try {
    const cfg = await fetchJSON("config.json");
    space = cfg.space_id || null;
    total = Object.values(cfg.models).reduce(
      (s, m) => s + m.tensors.reduce((a, t) => a + t.shape.reduce((x, y) => x * y, 1), 0) * (m.dtype === "float16" ? 2 : 4), 0) + 2e6;
    showHeadline(cfg);
    predictor = await loadPredictor(fetchJSON, fetchBytes, (step) => { $("load-title").textContent = `Loading ${step}…`; });
    $("loading").remove();
    for (const id of ["go", "pair-btn", "csv"]) $(id).disabled = false;
    showResults(cfg);
  } catch (err) {
    $("load-title").innerHTML = `<span class="err">Could not load the models: ${esc(err.message)}</span>`;
  }
}

function showHeadline(cfg) {
  const chips = (cfg.headline || []).map((h) =>
    `<span class="chip">${esc(NAMES[h.model] || h.model)} <b>${h.test_acc.toFixed(2)}%</b></span>`);
  $("headline").innerHTML = chips.length
    ? `<span class="chip">Test accuracy on 25,000 reviews of unseen movies:</span>${chips.join("")}` : "";
  if (cfg.github) $("gh").href = cfg.github;
}

// ---------------------------------------------------------------- analyse
EXAMPLES.forEach((t) => {
  const b = document.createElement("button");
  b.className = "ghost";
  b.textContent = t.length > 60 ? `${t.slice(0, 58)}…` : t;
  b.addEventListener("click", () => { $("review").value = t; analyse(); });
  $("examples").append(b);
});

function verdictRows(results) {
  return ORDER.filter((k) => results[k]).map((k) => {
    const r = results[k];
    const pct = (100 * r.p).toFixed(1);
    return `<tr><td>${NAMES[k]}</td><td><span class="pill ${label(r.p)}">${label(r.p)}</span></td>
      <td class="meter-col"><div class="meter" title="${pct}%"><span style="width:${pct}%"></span></div></td>
      <td>${r.p.toFixed(3)}</td><td>${r.stars ? r.stars.toFixed(1) : ""}</td></tr>`;
  }).join("");
}

function highlight(tokens, alpha) {
  if (!alpha) return tokens.map(esc).join(" ");
  const n = alpha.length, max = Math.max(...alpha);
  return tokens.map((t, i) => {
    const rel = Math.max(0, Math.min(1, (alpha[i] * n - 1) / Math.max(max * n - 1, 1e-9)));
    return `<span style="background: rgba(27,175,122,${(0.85 * rel).toFixed(2)})" title="${alpha[i].toFixed(4)}">${esc(t)}</span>`;
  }).join(" ");
}

function analyse() {
  const text = $("review").value;
  if (!predictor) return;
  const res = predictor.analyse(text);
  if (!res) { $("out").innerHTML = '<p class="note err">Paste a review with some words first.</p>'; return; }
  const cut = res.truncated
    ? `<p class="note">The review has ${res.nTokens} tokens; the models read the first and last ${predictor.maxLen / 2}.</p>` : "";
  $("out").innerHTML = `
    <div class="card"><table><thead><tr><th>Model</th><th>Verdict</th><th class="meter-col"></th><th>P(positive)</th><th>Stars</th></tr></thead>
      <tbody>${verdictRows(res.results)}</tbody></table></div>
    <div class="card"><b>Where BiLSTM-Attention looked</b>
      <p class="note" style="margin-top:2px">Green marks words that got more than an equal share of attention.</p>
      <div class="tokens">${highlight(res.tokens, res.alpha)}</div>${cut}</div>`;
}
$("go").addEventListener("click", analyse);
$("review").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyse(); });

// ---------------------------------------------------------------- flip test
$("pair-btn").addEventListener("click", () => {
  const pairs = predictor.config.examples || [];
  if (!pairs.length) return;
  const pair = pairs[Math.floor(Math.random() * pairs.length)];
  const a = predictor.analyse(pair.original_text), b = predictor.analyse(pair.edited_text);
  const truth = [pair.original_label ? "positive" : "negative", pair.edited_label ? "positive" : "negative"];
  const rows = ORDER.filter((k) => a.results[k]).map((k) => {
    const la = label(a.results[k].p), lb = label(b.results[k].p);
    const both = la === truth[0] && lb === truth[1];
    return `<tr><td>${NAMES[k]}</td><td>${la}</td><td>${lb}</td><td class="${both ? "ok" : "bad"}">${both ? "yes" : "no"}</td></tr>`;
  }).join("");
  $("pair-out").innerHTML = `
    <div class="card pair">
      <div><b>Original (${truth[0]})</b><p>${esc(pair.original_text)}</p></div>
      <div><b>Edited (${truth[1]})</b><p>${esc(pair.edited_text)}</p></div>
    </div>
    <div class="card"><table><thead><tr><th>Model</th><th>Original</th><th>Edited</th><th>Both right</th></tr></thead>
      <tbody>${rows}</tbody></table>
      <p class="note">Source: ${pair.source === "contrast" ? "contrast sets" : "counterfactual reviews"}.</p></div>`;
});

// ---------------------------------------------------------------- batch CSV
function parseCSV(text) {
  const rows = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(field); rows.push(row); row = []; field = "";
    } else field += c;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  return rows.filter((r) => r.length > 1 || r[0] !== "");
}

const csvCell = (v) => (/[",\n\r]/.test(v) ? `"${String(v).replace(/"/g, '""')}"` : String(v));

$("csv").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const rows = parseCSV(await file.text());
  const header = rows.shift() || [];
  const col = header.findIndex((h) => h.trim().toLowerCase() === "text");
  if (col < 0) { $("batch-note").innerHTML = '<span class="err">The CSV needs a column named <code>text</code>.</span>'; return; }
  const todo = rows.slice(0, 200);
  const keys = ORDER.filter((k) => k !== "ensemble" || predictor.models.bilstm_attention);
  const outHeader = [...header, ...keys.map((k) => `${k}_p_positive`), "bilstm_attention_stars"];
  const out = [outHeader];
  for (let i = 0; i < todo.length; i++) {
    const res = predictor.analyse(todo[i][col] || "");
    out.push([...todo[i], ...keys.map((k) => (res ? res.results[k].p.toFixed(4) : "")),
      res && res.results.bilstm_attention ? res.results.bilstm_attention.stars.toFixed(2) : ""]);
    $("batch-note").textContent = `Scored ${i + 1} of ${todo.length} rows…`;
    if (i % 5 === 4) await new Promise((r) => setTimeout(r));
  }
  const blob = new Blob([out.map((r) => r.map(csvCell).join(",")).join("\n")], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  $("batch-note").innerHTML = `Scored ${todo.length} rows${rows.length > 200 ? ` (of ${rows.length})` : ""}. <a href="${url}" download="predictions.csv">Download predictions.csv</a>`;
  const preview = out.slice(0, 11).map((r, i) => `<tr>${r.map((v) => (i ? `<td>${esc(String(v).slice(0, 80))}</td>` : `<th>${esc(v)}</th>`)).join("")}</tr>`).join("");
  $("batch-out").innerHTML = `<div class="card" style="overflow-x:auto"><table>${preview}</table></div>`;
});

// ---------------------------------------------------------------- results
function showResults(cfg) {
  const rows = (cfg.headline || []).map((h) =>
    `<tr><td>${esc(NAMES[h.model] || h.model)}</td><td>${h.test_acc.toFixed(2)}${h.std != null ? ` ± ${h.std.toFixed(2)}` : ""}</td></tr>`).join("");
  const raw = `${(cfg.github || "").replace("github.com", "raw.githubusercontent.com")}/main/reports/figures`;
  const figs = [["accuracy", "Accuracy by embedding"], ["robustness", "Original vs edited reviews"],
    ["erasure", "Deleting the most-attended words"], ["length", "Accuracy by review length"]]
    .map(([f, t]) => `<b>${t}</b><img class="fig" src="${raw}/${f}.png" alt="${t}" onerror="this.previousSibling.remove(); this.remove()">`).join("");
  $("results-card").innerHTML = `
    <table><thead><tr><th>Model</th><th>Test accuracy (%)</th></tr></thead><tbody>${rows}</tbody></table>
    <p class="note">Neural models use the ${esc(cfg.embedding || "")} embedding, chosen on validation accuracy.
      The full report is in the <a href="${esc(cfg.github)}" target="_blank" rel="noopener">GitHub repository</a>.</p>
    ${figs}`;
}

start();
