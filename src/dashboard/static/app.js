"use strict";
// Dashboard page. Sections follow the data path: sensing -> features -> model -> reminder.

const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";
const COLORS = { study: "#2f6fd6", play: "#e8842c", other: "#8e959e", away: "#d5d9df" };
const STATES = ["study", "play", "other", "away"];
const TAP_S = 0.12;       // a key stays lit at least this long, so a quick tap is visible
const TRAIL_S = 2.0;      // mouse trail length

function el(tag, attrs = {}, parent = null, text = null) {
  const node = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== null) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}
function html(tag, attrs = {}, parent = null, text = null) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== null) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}
async function api(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}
const fmt = (v, digits = 2) => (v === null || v === undefined || Number.isNaN(v)) ? "–"
  : (Math.abs(v) >= 100 ? Math.round(v).toString() : Number(v).toFixed(digits));
const hm = (minutes) => minutes >= 60 ? `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, "0")} min` : `${minutes} min`;

const tooltip = $("tooltip");
function tip(event, text) {
  if (!text) { tooltip.hidden = true; return; }
  tooltip.textContent = text;
  tooltip.hidden = false;
  const x = Math.min(event.clientX + 12, window.innerWidth - tooltip.offsetWidth - 8);
  tooltip.style.left = `${x}px`;
  tooltip.style.top = `${event.clientY - 30}px`;
}

// ---------------------------------------------------------------- keyboard layout
// [key ids as stored by the collector, label, width in key units]
const L = (c) => [[`vk:${c.charCodeAt(0)}`], c, 1];
const KEY_ROWS = [
  [[["esc"], "Esc", 1], [[], "", 0.5], ...[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12].map((n) => [[`f${n}`], `F${n}`, 1]), [[], "", 0.5], [["delete"], "Del", 1]],
  [[["vk:192"], "`", 1], ..."1234567890".split("").map(L), [["vk:189"], "-", 1], [["vk:187"], "=", 1], [["backspace"], "Backspace", 2]],
  [[["tab"], "Tab", 1.5], ..."QWERTYUIOP".split("").map(L), [["vk:219"], "[", 1], [["vk:221"], "]", 1], [["vk:220"], "\\", 1.5]],
  [[["caps_lock"], "Caps", 1.75], ..."ASDFGHJKL".split("").map(L), [["vk:186"], ";", 1], [["vk:222"], "'", 1], [["enter"], "Enter", 2.25]],
  [[["shift", "shift_l"], "Shift", 2.25], ..."ZXCVBNM".split("").map(L), [["vk:188"], ",", 1], [["vk:190"], ".", 1], [["vk:191"], "/", 1], [["shift_r"], "Shift", 2.75]],
  [[["ctrl_l", "ctrl"], "Ctrl", 1.25], [["cmd", "cmd_l"], "Win", 1.25], [["alt_l", "alt"], "Alt", 1.25], [["space"], "Space", 6.25],
   [["alt_r", "alt_gr"], "Alt", 1.25], [["cmd_r"], "Win", 1.25], [["menu"], "Menu", 1.25], [["ctrl_r"], "Ctrl", 1.25]],
];
const ARROWS = [[["up"], "↑", 16.25, 4], [["left"], "←", 15.25, 5], [["down"], "↓", 16.25, 5], [["right"], "→", 17.25, 5]];

function drawKeyboard(svg) {
  const U = 34, GAP = 3;
  svg.setAttribute("viewBox", `0 0 ${18.25 * U} ${6 * U}`);
  svg.innerHTML = "";
  const keys = {};
  const add = (ids, label, x, y, w) => {
    const g = el("g", {}, svg);
    el("rect", { x: x * U + GAP / 2, y: y * U + GAP / 2, width: w * U - GAP, height: U - GAP, rx: 4 }, g);
    el("text", { x: x * U + w * U / 2, y: y * U + U / 2 }, g, label);
    ids.forEach((id) => { keys[id] = g; });
  };
  KEY_ROWS.forEach((row, y) => {
    let x = 0;
    for (const [ids, label, w] of row) { if (label) add(ids, label, x, y, w); x += w; }
  });
  for (const [ids, label, x, y] of ARROWS) add(ids, label, x, y, 1);
  return keys;
}

// ---------------------------------------------------------------- 1. sensing
const sense = {
  base: null, session: null, held: new Set(), taps: new Map(), mouse: [], events: [], input: null, inputState: "off",
  keyEls: drawKeyboard($("liveKeyboard")), lit: new Set(), camId: null, cam: null, preview: null,
};
$("hideFrame").checked = localStorage.getItem("hideFrame") === "1";
$("hideFrame").onchange = (e) => { localStorage.setItem("hideFrame", e.target.checked ? "1" : "0"); renderCamera(); };

// Session time now, estimated from the server's clock at the last poll.
function elapsedNow() {
  return sense.base ? sense.base.elapsed + (performance.now() - sense.base.perf) / 1000 : 0;
}

async function pollLive() {
  try {
    const data = await api("/api/live");
    const s = data.session;
    if (!s) return;
    if (!sense.session || sense.session.id !== s.id) {
      sense.cam = null; sense.camId = null; renderCamera();   // do not keep the last session's frame
    }
    sense.session = s;
    sense.base = { elapsed: s.now_elapsed, perf: performance.now() };
    syncInput();
    if (data.camera && data.camera.id !== sense.camId) { sense.cam = data.camera; sense.camId = data.camera.id; renderCamera(); }
  } catch (error) { /* the server may be restarting; keep trying */ }
}

// Keyboard and mouse come straight from the dashboard server's own listeners (display only,
// nothing of it is stored): the stream is open only while the collector is collecting and
// the keyboard or the mouse is on screen.
function syncInput() {
  const want = page === "sense" && sense.pane !== "camera" && !document.hidden && !!sense.session && sense.session.collecting;
  if (want && !sense.input) {
    sense.input = new EventSource("/api/input");
    sense.input.onmessage = (message) => {
      const data = JSON.parse(message.data), now = performance.now() / 1000;
      sense.inputState = data.state;
      sense.held = new Set(data.held);
      for (const item of data.items) {
        if (item.k === "d") sense.taps.set(item.id, now);
        else if (item.k === "m") sense.mouse.push({ t: now, x: item.x, y: item.y, v: item.v });
        else if (item.k === "c") sense.events.push({ t: now, kind: "press", button: item.button });
        else if (item.k === "s") sense.events.push({ t: now, kind: "scroll" });
      }
    };
    sense.input.onerror = () => { sense.held = new Set(); sense.inputState = "off"; };   // it reconnects by itself
  } else if (!want && sense.input) {
    sense.input.close(); sense.input = null;
    sense.held = new Set(); sense.taps.clear(); sense.mouse = []; sense.events = []; sense.inputState = "off";
  }
}
document.addEventListener("visibilitychange", syncInput);

const EMOTIONS = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear", "contempt"];
function emotionBars(source) {   // fixed order, so the bars do not jump between frames
  const bars = $("emoBars");
  if (!source || !source.face_present) { bars.innerHTML = ""; return; }
  if (!bars.children.length) {
    for (const name of EMOTIONS) {
      const row = html("div", { class: "emo" }, bars);
      html("span", {}, row, name); html("i", {}, html("div", {}, row)); html("span", {}, row, "");
    }
  }
  const top = EMOTIONS.reduce((a, b) => (source[b] || 0) > (source[a] || 0) ? b : a);
  EMOTIONS.forEach((name, i) => {
    const row = bars.children[i], value = source[name] || 0;
    row.className = name === top ? "emo top" : "emo";
    row.querySelector("i").style.width = `${Math.round(value * 100)}%`;
    row.lastChild.textContent = value.toFixed(2);
  });
}

// The picture, face box and bars come from the live preview while it runs (display only);
// otherwise from the last frame the collector stored.
function renderCamera() {
  const p = sense.preview, cam = sense.cam, box = $("frameBox"), img = $("frameImg"), face = $("faceBox");
  const hide = $("hideFrame").checked;
  const usePreview = !!p && p.seq > 0 && (p.state === "live" || p.state === "paused");
  const src = usePreview ? p : cam;
  const badge = $("previewBadge");
  badge.hidden = !usePreview;
  badge.textContent = usePreview && p.state === "paused" ? "PAUSED" : "LIVE";
  badge.classList.toggle("paused", usePreview && p.state === "paused");
  $("camTitle").textContent = usePreview ? "live preview · display only, not stored" : "last frame stored by the collector";
  $("previewMeta").textContent = usePreview
    ? (p.state === "live" ? `Live preview: about ${p.fps} frames per second, ${Math.round(p.process_ms)} ms analysis each · not stored, not used by the model`
                          : `Live preview ${p.reason}`)
    : `Live preview off${p && p.reason ? ": " + p.reason : ""}`;
  if (!src) {
    img.removeAttribute("src"); img.dataset.url = ""; face.style.display = "none";
    $("framePlaceholder").style.display = "grid"; $("framePlaceholder").textContent = "no frame yet";
    $("camFace").textContent = "–"; emotionBars(null);
    return;
  }
  if (src.frame_w && src.frame_h) box.style.aspectRatio = `${src.frame_w} / ${src.frame_h}`;
  box.classList.toggle("hidden", hide);
  const showImage = (usePreview || cam.has_frame) && !hide;
  $("framePlaceholder").style.display = showImage ? "none" : "grid";
  $("framePlaceholder").textContent = hide ? "frame hidden" : (src.error || "no frame saved");
  const url = usePreview ? `/preview.jpg?seq=${p.seq}` : `/frame?id=${cam.id}`;
  if (!showImage) { img.removeAttribute("src"); img.dataset.url = ""; }
  else if (img.dataset.url !== url) { img.src = url; img.dataset.url = url; }
  if (src.face_present && src.frame_w) {
    face.style.display = "block";
    face.style.left = `${100 * src.face_x / src.frame_w}%`;
    face.style.top = `${100 * src.face_y / src.frame_h}%`;
    face.style.width = `${100 * src.face_w / src.frame_w}%`;
    face.style.height = `${100 * src.face_h / src.frame_h}%`;
  } else face.style.display = "none";
  $("camFace").textContent = src.error ? `error: ${src.error}` : src.face_present ? `Face ✓  ${src.dominant_emotion}` : "No face";
  emotionBars(src);
}

let previewBusy = false;
async function pollPreview() {
  if (page !== "sense" || sense.pane !== "camera" || document.hidden || previewBusy) return;
  previewBusy = true;
  try { sense.preview = await api("/api/preview"); renderCamera(); }
  catch (error) { /* the server may be restarting */ }
  finally { previewBusy = false; }
}

const canvas = $("mouseCanvas"), ctx = canvas.getContext("2d");
function drawSensing() {
  requestAnimationFrame(drawSensing);
  if (page !== "sense") return;
  const s = sense.session;
  const head = performance.now() / 1000;
  const live = s && s.collecting && sense.inputState === "live";

  // keyboard
  const lit = new Set(live ? sense.held : []);
  for (const [id, t] of sense.taps) {
    if (head - t > TAP_S) sense.taps.delete(id); else if (live) lit.add(id);
  }
  for (const id of sense.lit) if (!lit.has(id) && sense.keyEls[id]) sense.keyEls[id].classList.remove("on");
  for (const id of lit) if (sense.keyEls[id]) sense.keyEls[id].classList.add("on");
  sense.lit = lit;

  // mouse
  const screen = s && s.screen_w ? s : { screen_left: 0, screen_top: 0, screen_w: 2560, screen_h: 1600 };
  const ratio = screen.screen_h / screen.screen_w;
  if (Math.abs(canvas.height - canvas.width * ratio) > 1) canvas.height = Math.round(canvas.width * ratio);
  const sx = canvas.width / screen.screen_w, sy = canvas.height / screen.screen_h;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  sense.mouse = sense.mouse.filter((m) => m.t > head - TRAIL_S - 1);
  const trail = live ? sense.mouse.filter((m) => m.t <= head && m.t > head - TRAIL_S) : [];
  ctx.lineCap = "round";
  for (let i = 1; i < trail.length; i++) {
    const a = trail[i - 1], b = trail[i], age = (head - b.t) / TRAIL_S;
    ctx.strokeStyle = `rgba(80, 220, 140, ${Math.max(0, 1 - age)})`;
    ctx.lineWidth = 1 + 2.5 * (1 - age);
    ctx.beginPath();
    ctx.moveTo((a.x - screen.screen_left) * sx, (a.y - screen.screen_top) * sy);
    ctx.lineTo((b.x - screen.screen_left) * sx, (b.y - screen.screen_top) * sy);
    ctx.stroke();
  }
  const last = trail[trail.length - 1];
  if (last) {
    ctx.fillStyle = "#fff";
    ctx.beginPath();
    ctx.arc((last.x - screen.screen_left) * sx, (last.y - screen.screen_top) * sy, 4, 0, 2 * Math.PI);
    ctx.fill();
    $("mouseSpeed").textContent = Math.round(last.v || 0);
  } else {
    ctx.fillStyle = "#7d8794"; ctx.font = "13px Segoe UI"; ctx.textAlign = "center";
    ctx.fillText(s && s.collecting ? "waiting for samples…" : "collector not running", canvas.width / 2, canvas.height / 2);
    $("mouseSpeed").textContent = "0";
  }
  sense.events = sense.events.filter((e) => e.t > head - 1);
  const recent = (test) => live && sense.events.some((e) => e.t <= head && e.t > head - 0.3 && test(e));
  $("lampLeft").classList.toggle("on", recent((e) => e.kind === "press" && e.button === "left"));
  $("lampRight").classList.toggle("on", recent((e) => e.kind === "press" && e.button === "right"));
  $("lampScroll").classList.toggle("on", recent((e) => e.kind === "scroll"));

  // camera countdown
  const cam = sense.cam;
  if (cam && s) {
    const age = s.now_elapsed !== undefined ? elapsedNow() - cam.elapsed_s : null;
    const next = s.camera_period_s ? Math.max(0, Math.ceil(s.camera_period_s - age)) : null;
    const what = cam.error ? cam.error : cam.face_present ? cam.dominant_emotion : "no face";
    $("camMeta").textContent = `Stored by the collector (1 frame per minute, used by the model): ${(cam.observed_at || "").slice(11, 19)} · ${what}` + (live && next !== null ? ` · next in ${next} s` : "");
  } else $("camMeta").textContent = "Stored by the collector: nothing yet";
}

// ---------------------------------------------------------------- small charts
// One feature per row: name and latest value on the left, a line over the minutes on the right.
function featureRows(container, minutes, names) {
  container.innerHTML = "";
  if (!minutes.length) return;
  const W = 600, H = 58, n = minutes.length;
  const x = (i) => n === 1 ? W / 2 : 4 + (W - 8) * i / (n - 1);
  const hover = (svg, describe) => {
    svg.addEventListener("mousemove", (event) => {
      const box = svg.getBoundingClientRect();
      const i = Math.max(0, Math.min(n - 1, Math.round((event.clientX - box.left) / box.width * (n - 1))));
      tip(event, describe(minutes[i]));
    });
    svg.addEventListener("mouseleave", () => tip(null));
  };
  for (const name of names) {
    const values = minutes.map((m) => m[name]);
    const present = values.filter((v) => v !== null && v !== undefined);
    const lo = Math.min(0, ...present), hi = Math.max(...present, lo + 1e-9);
    const row = html("div", { class: "chartrow" }, container);
    const label = html("div", { class: "name" }, row);
    html("b", {}, label, name);
    html("span", {}, label, `now ${fmt(values[n - 1])} · max ${fmt(hi)}`);
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none" }, row);
    const y = (v) => H - 5 - (H - 10) * (v - lo) / (hi - lo);
    let d = "", pen = false;
    values.forEach((v, i) => {
      const gap = i > 0 && minutes[i].minute - minutes[i - 1].minute > 60;
      if (v === null || v === undefined) { pen = false; return; }
      d += `${pen && !gap ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    el("path", { d, fill: "none", stroke: "#1d2430", "stroke-width": 1.4, "vector-effect": "non-scaling-stroke" }, svg);
    hover(svg, (m) => `${m.t} · ${name} = ${fmt(m[name], 3)} · ${m.state || "no result"}`);
  }
  // the model's state under the features
  const row = html("div", { class: "chartrow band" }, container);
  const label = html("div", { class: "name" }, row);
  html("b", {}, label, "model state");
  html("span", {}, label, `${minutes[0].t} – ${minutes[n - 1].t}`);
  const svg = el("svg", { viewBox: `0 0 ${W} 26`, preserveAspectRatio: "none" }, row);
  const w = (W - 8) / n;
  minutes.forEach((m, i) => el("rect", { x: 4 + i * w, y: 3, width: w + 0.3, height: 20, fill: COLORS[m.state] || "#f1f3f5" }, svg));
  hover(svg, (m) => `${m.t} · ${m.state || "no result"}`);
}

function table(container, columns, rows, rowClass = null) {
  container.innerHTML = "";
  const t = html("table", {}, container), head = html("tr", {}, html("thead", {}, t)), body = html("tbody", {}, t);
  columns.forEach((c) => html("th", {}, head, c.title));
  rows.forEach((r) => {
    const tr = html("tr", rowClass ? { class: rowClass(r) } : {}, body);
    columns.forEach((c) => {
      const td = html("td", {}, tr), value = c.get(r);
      if (value instanceof Node) td.appendChild(value); else td.textContent = value;
    });
  });
}
const chip = (state) => state ? html("span", { class: `chip ${state}` }, null, state) : "–";

// ---------------------------------------------------------------- 2. signal analysis
// Optional start-up view from the address, e.g. /?date=2026-11-19&tab=mouse.
const START = new URLSearchParams(location.search);
const analysis = { scope: START.get("date") || null, data: null,
                   tab: ["keyboard", "mouse", "camera"].includes(START.get("tab")) ? START.get("tab") : "keyboard" };
document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === analysis.tab));

function heatKeyboard(container, title, counts) {
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  const wrap = html("div", {}, container);
  html("h4", {}, wrap, `${title} · ${total.toLocaleString()} key presses`);
  const svg = el("svg", { class: "keyboard heat" }, null);
  wrap.appendChild(svg);
  const keys = drawKeyboard(svg);
  const peak = Math.max(...Object.values(counts), 1);
  const merged = new Map();  // several ids can share one drawn key
  for (const [id, n] of Object.entries(counts)) if (keys[id]) merged.set(keys[id], (merged.get(keys[id]) || 0) + n);
  for (const [g, n] of merged) {
    const strength = Math.sqrt(n / peak);
    g.querySelector("rect").style.fill = `rgba(214, 73, 51, ${0.08 + 0.92 * strength})`;
    if (strength > 0.55) g.querySelector("text").style.fill = "#fff";
    g.addEventListener("mousemove", (e) => tip(e, `${g.querySelector("text").textContent}: ${n} (${(100 * n / total).toFixed(1)}%)`));
    g.addEventListener("mouseleave", () => tip(null));
  }
}

function speedHistogram(container, hist) {
  container.innerHTML = "";
  const W = 600, H = 210, left = 36, bottom = 26, edges = hist.edges, n = edges.length - 1;
  const series = (hist.study && hist.play) ? [["study", hist.study], ["play", hist.play]] : [["all", hist.all]];
  if (!series[0][1]) { container.textContent = "No moving samples."; return; }
  const peak = Math.max(...series.flatMap((s) => s[1]));
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}` }, container);
  const x = (i) => left + (W - left - 6) * i / n, y = (v) => H - bottom - (H - bottom - 8) * v / peak;
  for (const [name, values] of series) {
    let d = `M${x(0)},${y(0)}`;
    values.forEach((v, i) => { d += `L${x(i)},${y(v)}L${x(i + 1)},${y(v)}`; });
    d += `L${x(n)},${y(0)}Z`;
    const color = COLORS[name] || "#5b6b80";
    el("path", { d, fill: color, "fill-opacity": 0.3, stroke: color, "stroke-width": 1.5 }, svg);
  }
  for (const tick of [1, 10, 100, 1000, 10000]) {
    const i = n * Math.log10(tick) / Math.log10(edges[n]);
    el("text", { x: x(i), y: H - 8, class: "axis", "text-anchor": "middle" }, svg, `${tick}`);
  }
  el("text", { x: W - 6, y: H - 8, class: "axis", "text-anchor": "end" }, svg, "px/s");
  el("text", { x: 4, y: 14, class: "axis" }, svg, `share (peak ${(peak * 100).toFixed(0)}%)`);
  series.forEach(([name], i) => {
    el("rect", { x: W - 150, y: 8 + i * 16, width: 11, height: 11, fill: COLORS[name] || "#5b6b80" }, svg);
    el("text", { x: W - 134, y: 18 + i * 16, class: "axis" }, svg, `${name} (${hist[name + "_n"].toLocaleString()} samples)`);
  });
}

function featureTable(container, features, modality) {
  const rows = features.filter((f) => f.modality === modality || (modality === "keyboard" && f.modality === "both"));
  table(container, [
    { title: "feature", get: (f) => f.name },
    { title: "used by model", get: (f) => f.used ? "✓" : "–" },
    { title: "Cohen's d (play − study)", get: (f) => f.d === null ? "–" : f.d.toFixed(2) },
    { title: "latest minute", get: (f) => fmt(f.now, 3) },
  ], rows, (f) => f.used ? "used" : "unused");
}

function renderAnalysis() {
  const data = analysis.data;
  const empty = !data || !data.minutes || !data.minutes.length;
  $("analysisEmpty").hidden = !empty;
  $("analysisEmpty").textContent = empty ? ((data && data.empty) || "No data.") : "";
  document.querySelectorAll(".tab").forEach((t) => { t.hidden = empty || t.id !== `tab-${analysis.tab}`; });
  $("analysisRange").textContent = empty ? "" :
    `${data.range[0].replace("T", " ")} – ${data.range[1].slice(11)} · ${data.minutes.length} minutes` +
    (data.sessions.length > 1 ? ` · ${data.sessions.length} sessions (gaps removed)` : "");
  if (empty) return;
  const used = (modality) => data.features.filter((f) => f.used && f.modality === modality).map((f) => f.name);
  if (analysis.tab === "keyboard") {
    const heat = $("keyHeat");
    heat.innerHTML = ""; heat.className = "heatpair";
    const both = Object.keys(data.keys.study).length && Object.keys(data.keys.play).length;
    if (both) { heatKeyboard(heat, "Study", data.keys.study); heatKeyboard(heat, "Play", data.keys.play); }
    else heatKeyboard(heat, "All minutes", data.keys.all);
    featureRows($("kbCharts"), data.minutes, [...used("keyboard"), "key_presses"]);
    featureTable($("kbTable"), data.features, "keyboard");
  } else if (analysis.tab === "mouse") {
    featureRows($("msCharts"), data.minutes, used("mouse"));
    speedHistogram($("speedHist"), data.speed);
    featureTable($("msTable"), data.features, "mouse");
  } else {
    const emotions = data.camera.emotions;
    table($("camStats"), [
      { title: "state", get: (r) => chip(r.state) }, { title: "minutes", get: (r) => r.minutes },
      { title: "face present", get: (r) => r.face_present === null ? "–" : `${(100 * r.face_present).toFixed(0)}%` },
      { title: "face area", get: (r) => fmt(r.face_area, 3) },
      ...emotions.map((e) => ({ title: e, get: (r) => fmt(r[e], 2) })),
    ], data.camera.stats);
    featureRows($("camCharts"), data.minutes, ["cam_face_area", "emo_neutral"]);
    featureTable($("camTable"), data.features, "camera");
    table($("camObs"), [
      { title: "time", get: (r) => r.t }, { title: "state", get: (r) => chip(r.state) },
      { title: "face", get: (r) => r.face_present ? "✓" : "–" },
      { title: "dominant", get: (r) => r.dominant_emotion || "–" },
      ...["neutral", "happy", "surprise", "disgust"].map((e) => ({ title: e, get: (r) => fmt(r[e], 2) })),
      { title: "face px", get: (r) => r.face_px ? r.face_px.toLocaleString() : "–" },
      { title: "ms", get: (r) => fmt(r.process_ms, 0) },
    ], [...data.camera.obs].reverse());
  }
}

async function loadAnalysis() {
  try {
    analysis.data = analysis.scope === "live" ? await api("/api/analysis?scope=live")
      : analysis.scope ? await api(`/api/analysis?scope=date&date=${analysis.scope}`)
      : { minutes: [], empty: "No recorded data." };
  } catch (error) { analysis.data = { minutes: [], empty: "Could not load the analysis." }; }
  renderAnalysis();
}
$("tabs").addEventListener("click", (e) => {
  if (!e.target.dataset.tab) return;
  analysis.tab = e.target.dataset.tab;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b === e.target));
  renderAnalysis();
});
$("scope").onchange = (e) => { analysis.scope = e.target.value; loadAnalysis(); };

// ---------------------------------------------------------------- 3. activity recognition
const view = { dates: [], day: null, today: null, status: null, loaded: false, lastRun: null };
let mode = "demo";   // demo: the four later pages show the recorded dataset; live: the session being collected
const source = () => `source=${mode === "live" ? "live" : "dataset"}`;

// p(play) for every minute of the selected day, with the state band below.
function renderProb(day) {
  const box = $("probChart");
  box.innerHTML = "";
  const rows = day.minutes.filter((r) => r.p_play !== null && r.p_play !== undefined);
  if (!rows.length) { box.innerHTML = `<p class="note">${day.source === "simulated" ? "Simulated day: only states are simulated, there are no model probabilities." : "No results on this day."}</p>`; return; }
  const W = 1200, H = 170, left = 34, top = 8, bandH = 16, plotH = H - top - bandH - 22, n = rows.length;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}` }, box);
  const w = (W - left - 8) / n, x = (i) => left + w * (i + 0.5), y = (p) => top + plotH * (1 - p);
  const thr = view.status ? view.status.other_threshold : 0.6;
  el("rect", { x: left, y: y(thr), width: W - left - 8, height: y(1 - thr) - y(thr), fill: "#eceef1" }, svg);
  for (const p of [0, 0.5, 1]) {
    el("line", { x1: left, x2: W - 8, y1: y(p), y2: y(p), stroke: "#dfe3e8" }, svg);
    el("text", { x: left - 6, y: y(p) + 4, class: "axis", "text-anchor": "end" }, svg, p.toFixed(1));
  }
  let d = "";
  rows.forEach((r, i) => {   // a new session or a gap starts a new line
    const gap = i === 0 || r.session_id !== rows[i - 1].session_id || r.minute - rows[i - 1].minute > 60;
    d += `${gap ? "M" : "L"}${x(i).toFixed(1)},${y(r.p_play).toFixed(1)}`;
    if (gap && i) el("line", { x1: x(i) - w / 2, x2: x(i) - w / 2, y1: top, y2: top + plotH + 6 + bandH, stroke: "#9aa3ae", "stroke-dasharray": "3 3" }, svg);
    const cell = el("rect", { x: x(i) - w / 2, y: top + plotH + 6, width: w + 0.2, height: bandH, fill: COLORS[r.state] || "#f1f3f5" }, svg);
    cell.addEventListener("mousemove", (e) => tip(e, `${r.minute_start.slice(11)} · ${r.state} · p(play) ${r.p_play.toFixed(2)}`));
    cell.addEventListener("mouseleave", () => tip(null));
  });
  el("path", { d, fill: "none", stroke: COLORS.play, "stroke-width": 2 }, svg);
  el("text", { x: x(0), y: H - 3, class: "axis", "text-anchor": "start" }, svg, rows[0].minute_start.slice(11));
  el("text", { x: x(n - 1), y: H - 3, class: "axis", "text-anchor": "end" }, svg, rows[n - 1].minute_start.slice(11));
  el("text", { x: left + 6, y: top + 10, class: "axis" }, svg, "p(play)");
}

function renderDay(day) {
  const box = $("timeline");
  box.innerHTML = "";
  renderProb(day);
  const source = $("daySource");
  source.className = `source ${day.source || ""}`;
  source.textContent = day.source === "real" ? "Real data" : day.source === "simulated" ? "Simulated data" : "";
  if (!day.minutes.length) {
    box.innerHTML = '<p class="note">No results on this day yet.</p>';
    $("dayStats").textContent = ""; $("blockTable").innerHTML = ""; $("blockSummary").textContent = "Activity blocks";
    return;
  }
  const minuteOfDay = (m) => { const [h, mi] = m.minute_start.slice(11).split(":").map(Number); return h * 60 + mi; };
  const first = minuteOfDay(day.minutes[0]), last = minuteOfDay(day.minutes[day.minutes.length - 1]);
  let lo = Math.max(0, Math.floor((first - 30) / 60) * 60), hi = Math.min(1440, Math.ceil((last + 31) / 60) * 60);
  if (hi - lo < 120) { lo = Math.max(0, hi - 120); hi = Math.min(1440, lo + 120); }
  const W = 1200, H = 74, left = 8, barY = 22, barH = 34;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}` }, box);
  const x = (m) => left + (W - 2 * left) * (m - lo) / (hi - lo), w = (W - 2 * left) / (hi - lo);
  el("rect", { x: left, y: barY, width: W - 2 * left, height: barH, fill: "#f1f3f5", rx: 3 }, svg);
  const step = (hi - lo) > 600 ? 120 : 60;
  for (let m = lo; m <= hi; m += step) {
    el("line", { x1: x(m), x2: x(m), y1: barY - 4, y2: barY + barH, stroke: "#cfd5dc" }, svg);
    el("text", { x: x(m), y: 12, class: "axis", "text-anchor": m === lo ? "start" : m === hi ? "end" : "middle" }, svg, `${String(Math.floor(m / 60) % 24).padStart(2, "0")}:00`);
  }
  for (const m of day.minutes) {
    const cell = el("rect", { x: x(minuteOfDay(m)), y: barY, width: w + 0.2, height: barH, fill: COLORS[m.state] || "#f1f3f5" }, svg);
    cell.addEventListener("mousemove", (e) => tip(e, `${m.minute_start.slice(11)} · ${m.state}` + (m.confidence !== null ? ` · confidence ${m.confidence.toFixed(2)}` : "") + (day.source === "simulated" ? " · simulated" : "")));
    cell.addEventListener("mouseleave", () => tip(null));
  }
  if (day.source === "simulated") {
    el("rect", { x: left, y: barY, width: W - 2 * left, height: barH, fill: "url(#hatch)", "pointer-events": "none" }, svg);
    el("text", { x: W - left, y: H - 3, class: "axis", "text-anchor": "end", "font-weight": 600 }, svg, "Simulated");
  }
  const t = day.totals;
  $("dayStats").innerHTML = "";
  for (const state of STATES) { $("dayStats").appendChild(chip(state)); $("dayStats").append(` ${hm(t[state])}  `); }
  html("span", { class: "note" }, $("dayStats"), ` · longest study streak ${hm(day.longest_study)} · study↔play switches ${day.switches} · ${day.blocks.length} activity blocks`);
  $("blockSummary").textContent = `Activity blocks (${day.blocks.length})`;
  table($("blockTable"), [
    { title: "start", get: (b) => b.start }, { title: "end", get: (b) => b.end },
    { title: "state", get: (b) => chip(b.state) }, { title: "duration", get: (b) => hm(b.minutes) },
    { title: "mean confidence", get: (b) => fmt(b.confidence, 2) },
  ], day.blocks);
}

function renderWeek(week) {
  const box = $("week");
  box.innerHTML = "";
  const W = 1200, H = 210, left = 40, bottom = 40, top = 10;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}` }, box);
  const totals = week.days.map((d) => STATES.reduce((sum, s) => sum + d.totals[s], 0));
  const peakH = Math.max(1, Math.ceil(Math.max(...totals) / 60));
  const y = (minutes) => H - bottom - (H - bottom - top) * minutes / (peakH * 60);
  for (let h = 0; h <= peakH; h += peakH > 4 ? 2 : 1) {
    el("line", { x1: left, x2: W - 6, y1: y(h * 60), y2: y(h * 60), stroke: "#e6e9ed" }, svg);
    el("text", { x: left - 6, y: y(h * 60) + 4, class: "axis", "text-anchor": "end" }, svg, `${h} h`);
  }
  const slot = (W - left - 6) / 7, bar = slot * 0.5;
  week.days.forEach((d, i) => {
    const g = el("g", { class: "day" }, svg), x0 = left + slot * i + (slot - bar) / 2;
    let acc = 0;
    for (const state of STATES) {
      if (!d.totals[state]) continue;
      el("rect", { x: x0, y: y(acc + d.totals[state]), width: bar, height: y(acc) - y(acc + d.totals[state]), fill: COLORS[state] }, g);
      acc += d.totals[state];
    }
    if (d.source === "simulated") el("rect", { x: x0, y: y(acc), width: bar, height: y(0) - y(acc), fill: "url(#hatch)" }, g);
    el("rect", { x: left + slot * i, y: top, width: slot, height: H - top, fill: "transparent" }, g);
    const weekday = new Date(`${d.date}T12:00`).toLocaleDateString("en-GB", { weekday: "short" });
    el("text", { x: x0 + bar / 2, y: H - 22, class: "axis", "text-anchor": "middle", "font-weight": d.date === view.today ? 700 : 400 }, svg, `${weekday} ${d.date.slice(5)}${d.date === view.today ? " (today)" : ""}`);
    el("text", { x: x0 + bar / 2, y: H - 8, class: "axis", "text-anchor": "middle", "font-weight": 600, fill: d.source === "simulated" ? "#8a6d00" : "#17803f" }, svg, d.source === "simulated" ? "Simulated" : d.source === "real" ? "Real" : "no data");
    if (acc) el("text", { x: x0 + bar / 2, y: y(acc) - 4, class: "axis", "text-anchor": "middle" }, svg, hm(acc));
    g.addEventListener("click", () => { if (d.source) selectDay(d.date, true); });
    g.addEventListener("mousemove", (e) => tip(e, `${d.date} · ` + STATES.filter((s) => d.totals[s]).map((s) => `${s} ${hm(d.totals[s])}`).join(" · ") + (d.source === "simulated" ? " · simulated" : "")));
    g.addEventListener("mouseleave", () => tip(null));
  });
  const sum = (state, source) => week.days.filter((d) => !source || d.source === source).reduce((a, d) => a + d.totals[state], 0);
  const sim = week.days.filter((d) => d.source === "simulated").length, real = week.days.filter((d) => d.source === "real").length;
  $("weekStats").innerHTML = "";
  $("weekStats").append("Week total: "); $("weekStats").appendChild(chip("study")); $("weekStats").append(` ${hm(sum("study"))}  `);
  $("weekStats").appendChild(chip("play")); $("weekStats").append(` ${hm(sum("play"))}`);
  html("span", { class: "note" }, $("weekStats"), ` · ${sim} of 7 days simulated, ${real} real` +
    (real ? ` (real: study ${hm(sum("study", "real"))}, play ${hm(sum("play", "real"))})` : ""));
}

async function loadDates() {
  const data = await api(`/api/dates?${source()}`);
  const dates = data.dates;
  view.today = mode === "live" ? data.today : null;
  if (mode === "live" && !dates.some((d) => d.date === data.today)) dates.push({ date: data.today, source: null, minutes: 0 });
  view.dates = dates;
  const select = $("daySelect"), scope = $("scope");
  select.innerHTML = "";
  for (const d of dates) html("option", { value: d.date }, select, `${d.date}${d.source === "simulated" ? " · simulated" : ""}`);
  // start on the recorded day with the most minutes
  const real = dates.filter((d) => d.source === "real");
  const best = real.length ? real.reduce((a, b) => b.minutes > a.minutes ? b : a).date : (dates[0] || {}).date;
  if (!view.day) view.day = mode === "live" ? data.today : dates.some((d) => d.date === START.get("date")) ? START.get("date") : best;
  select.value = view.day;
  scope.innerHTML = "";
  if (mode === "live") { html("option", { value: "live" }, scope, "Live session (last 60 min)"); analysis.scope = "live"; }
  else {
    for (const d of real) html("option", { value: d.date }, scope, `${d.date} · ${d.minutes} min`);
    if (!real.some((d) => d.date === analysis.scope)) analysis.scope = real.some((d) => d.date === view.day) ? view.day : best;
  }
  scope.value = analysis.scope;
}
async function loadDay() { if (view.day) renderDay(await api(`/api/day?date=${view.day}&${source()}`)); }
async function loadWeek() { renderWeek(await api("/api/week")); }
function selectDay(day, alsoAnalysis = false) {
  view.day = day;
  $("daySelect").value = day;
  loadDay().catch(console.error);
  const entry = view.dates.find((d) => d.date === day);
  if (alsoAnalysis && mode !== "live" && entry && entry.source === "real") {
    analysis.scope = day; $("scope").value = day; loadAnalysis();
  }
}
$("daySelect").onchange = (e) => selectDay(e.target.value, true);
const stepDay = (delta) => {
  const i = view.dates.findIndex((d) => d.date === view.day) + delta;
  if (i >= 0 && i < view.dates.length) selectDay(view.dates[i].date, true);
};
$("prevDay").onclick = () => stepDay(-1);
$("nextDay").onclick = () => stepDay(1);

// ---------------------------------------------------------------- 5. act
const reminder = { loaded: false, seen: Number(localStorage.getItem("seenReminder") || 0), dismissed: Number(localStorage.getItem("dismissedReminder") || 0) };

function notifyState() { $("notifState").textContent = "Notification" in window ? Notification.permission : "not supported"; }
function notify(title, body) {
  if (!("Notification" in window) || Notification.permission !== "granted") return false;
  new Notification(title, { body, requireInteraction: false });
  return true;
}
$("notifTest").onclick = async () => {
  if ("Notification" in window && Notification.permission === "default") await Notification.requestPermission();
  notifyState();
  notify("Desk Activity Monitor", "Test notification: this is what a play-time reminder looks like.");
};
async function saveSettings() {
  const body = { reminder_enabled: $("remEnabled").checked, reminder_minutes: Number($("remMinutes").value) || 15,
                 study_start: $("remStart").value || "00:00", study_end: $("remEnd").value || "23:59" };
  const response = await fetch("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  $("settingsSaved").textContent = response.ok ? `saved ${new Date().toLocaleTimeString("en-GB")}` : "could not save";
  loadReplay().catch(console.error);
}
["remEnabled", "remMinutes", "remStart", "remEnd"].forEach((id) => { $(id).onchange = saveSettings; });
$("bannerDismiss").onclick = () => {
  reminder.dismissed = Number($("banner").dataset.id || 0);
  localStorage.setItem("dismissedReminder", reminder.dismissed);
  $("banner").hidden = true;
};

// The reminder rule applied to the recorded dataset: when it would have fired.
async function loadReplay() {
  const n = Number($("remMinutes").value) || 15;
  const data = await api(`/api/replay?minutes=${n}`);
  const list = data.reminders, days = new Set(list.map((r) => r.date));
  $("replaySummary").innerHTML = "";
  html("b", {}, $("replaySummary"), String(list.length));
  $("replaySummary").append(` reminder${list.length === 1 ? "" : "s"} on ${days.size} day${days.size === 1 ? "" : "s"} with a threshold of ${data.threshold} min`);
  if (mode !== "live") {
    $("flowAct").textContent = `${list.length} reminder${list.length === 1 ? "" : "s"}`;
    $("flowActN").textContent = `after ${data.threshold} min of play`;
  }
  if (!list.length) { $("replayList").innerHTML = '<p class="note">The rule never fires on the recorded sessions with this threshold.</p>'; return; }
  table($("replayList"), [
    { title: "date", get: (r) => r.date }, { title: "fires at", get: (r) => r.time },
    { title: "state", get: () => chip("play") },
    { title: "play in a row", get: (r) => `${r.play_minutes} min` },
    { title: "session", get: (r) => r.session_id },
    { title: "", get: (r) => { const b = html("button", {}, null, "show day"); b.onclick = () => { selectDay(r.date); location.hash = "#model"; }; return b; } },
  ], list);
}

function renderReminder(status) {
  const s = status.settings;
  if (!reminder.loaded) {
    $("remEnabled").checked = s.reminder_enabled; $("remMinutes").value = s.reminder_minutes;
    $("remStart").value = s.study_start; $("remEnd").value = s.study_end;
    reminder.loaded = true;
    loadReplay().catch(console.error);
  }
  $("liveReminder").hidden = mode !== "live";
  $("replayCard").hidden = mode === "live";
  if (mode !== "live") { $("banner").hidden = true; return; }
  $("flowAct").textContent = `${status.reminders_today} reminder${status.reminders_today === 1 ? "" : "s"} today`;
  $("flowActN").textContent = s.reminder_enabled ? `after ${s.reminder_minutes} min of play` : "reminder off";
  const run = status.play_run || 0, n = s.reminder_minutes;
  $("playRun").textContent = `${run} min`;
  $("playRunNote").textContent = `of play in a row · reminder at ${n} min`;
  $("playRunBar").style.width = `${Math.min(100, 100 * run / n)}%`;
  const list = $("reminderList");
  if (!status.reminders.length) list.innerHTML = '<p class="note">No live reminders yet.</p>';
  else table(list, [
    { title: "time", get: (r) => r.created_at.replace("T", " ") },
    { title: "what", get: (r) => `play for ${r.play_minutes} min in a row (threshold ${r.threshold_minutes} min)` },
    { title: "session", get: (r) => r.session_id },
  ], status.reminders);
  const newest = status.reminders[0];
  if (newest && newest.id > reminder.seen) {
    reminder.seen = newest.id;
    localStorage.setItem("seenReminder", newest.id);
    if (Date.now() - new Date(newest.created_at).getTime() < 3 * 60 * 1000) {
      notify("Time to get back to study", `You have been playing for ${newest.play_minutes} minutes in a row.`);
    }
  }
  const banner = $("banner"), b = status.banner;
  if (b && b.reminder_id > reminder.dismissed) {
    banner.dataset.id = b.reminder_id;
    $("bannerText").textContent = `⚠ You have been playing for ${b.play_minutes} min in a row during study hours. Time to get back to study.`;
    banner.hidden = false;
  } else banner.hidden = true;
}

// ---------------------------------------------------------------- header, flow bar, polling
// The Sense step is always live; the other four show the dataset (demo) or the live session.
function renderHeader(status) {
  const s = status.session, live = s && s.collecting;
  $("collectDot").classList.toggle("on", !!live);
  $("collectText").textContent = live ? `Collecting · session ${s.id}` : "Not collecting";
  const button = $("collectBtn");
  if (!button.dataset.busy) {
    button.textContent = live ? "Stop" : "Start collecting";
    button.classList.toggle("stop", !!live);
    button.hidden = !!live && !status.collector_managed;   // started in a terminal: stop it there
  }
  document.querySelectorAll("#modeSwitch button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  const c = status.counts, d = status.dataset, last = status.recent[status.recent.length - 1];
  $("flowSense").textContent = live && c ? `${(c.keys + c.mouse + c.events + c.camera + c.process).toLocaleString()} rows/min` : "idle";
  if (mode === "live") {
    $("flowStore").textContent = `${(status.db_bytes / 1048576).toFixed(1)} MB`;
    $("flowDb").textContent = "SQLite · live database";
    $("flowFeat").textContent = live && last ? `${last.minute_start.slice(11)} done` : "–";
    $("flowModel").textContent = live && last && last.state ? `${last.state.toUpperCase()} ${last.confidence !== null ? last.confidence.toFixed(2) : ""}` : "–";
  } else if (d) {
    $("flowStore").textContent = `${d.raw_rows.toLocaleString()} rows`;
    $("flowDb").textContent = `SQLite · ${d.sessions} sessions · ${d.days} days`;
    $("flowFeat").textContent = `${d.minutes} minutes`;
    $("flowModel").textContent = `${d.minutes} results`;
  }
  $("flowFeatN").textContent = `${status.features_used} of ${status.features_total} features used`;
  $("flowModelN").textContent = `MLP · ${status.window_minutes}-minute windows`;
  if (c) { $("keyRate").textContent = c.keys; $("mouseRate").textContent = c.mouse; }
  // live mode: the current result at the top of the Model page
  const card = $("liveNow");
  card.hidden = mode !== "live";
  if (mode === "live") {
    card.className = "statecard none"; $("stateConf").textContent = ""; $("stateMinute").textContent = "";
    if (live && last && last.state) {
      card.className = `statecard ${last.state}`;
      $("stateName").textContent = last.state.toUpperCase();
      $("stateConf").textContent = last.confidence === null ? "" : `confidence ${last.confidence.toFixed(2)}`;
      $("stateMinute").textContent = `minute ${last.minute_start.slice(11)} · next update in ${status.next_update_s} s`;
    } else if (live) {
      $("stateName").textContent = "Waiting for first result";
      $("stateConf").textContent = `${Math.min(status.whole_minutes || 0, status.window_minutes)} of ${status.window_minutes} full minutes collected`;
    } else $("stateName").textContent = "Not collecting";
  }
}

async function post(path, body) {
  const response = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!response.ok) throw new Error((await response.json()).error || `${path}: ${response.status}`);
  return response.json();
}
$("modeSwitch").addEventListener("click", async (e) => {
  if (!e.target.dataset.mode || e.target.dataset.mode === mode) return;
  await post("/api/mode", { mode: e.target.dataset.mode }).catch(console.error);
  pollStatus();
});
$("collectBtn").onclick = async () => {
  const button = $("collectBtn"), stopping = button.classList.contains("stop");
  button.dataset.busy = "1"; button.disabled = true;
  button.textContent = stopping ? "Stopping…" : "Starting…";
  try { await post("/api/collector", { action: stopping ? "stop" : "start" }); }
  catch (error) { $("collectText").textContent = error.message; }
  // the page sees the collector through the database: give it a moment to show up or finish
  setTimeout(() => { delete button.dataset.busy; button.disabled = false; pollStatus(); }, stopping ? 1500 : 4000);
};

let statusBusy = false;
async function pollStatus() {
  if (statusBusy) return;
  statusBusy = true;
  try {
    const status = await api("/api/status");
    if (!status.mode) {                // a server started before the last update is still running
      $("collectText").textContent = "Old server process is still running: stop it and start the server again";
      return;
    }
    view.status = status;
    if (status.mode !== mode) {        // switched between demo and live: load everything again
      mode = status.mode; view.loaded = false; view.day = null; analysis.scope = null; analysis.data = null;
    }
    renderHeader(status); renderReminder(status);
    const run = mode === "live" ? status.pipeline.last_run : null;   // live views follow the pipeline
    if (run !== view.lastRun) { view.lastRun = run; view.loaded = false; }
    if (!view.loaded) {                // the dataset does not change: its views are loaded once
      await loadDates();
      await Promise.all([loadDay(), loadWeek()]);
      loadAnalysis();
      if (page === "store") loadStore().catch(console.error);
      if (reminder.loaded) loadReplay().catch(console.error);
      view.loaded = true;              // only after success, so a failed load is tried again
    }
  } catch (error) {
    if (error instanceof TypeError) {  // fetch failed: the server is not running
      $("collectText").textContent = "Dashboard server not reachable";
      $("collectDot").classList.remove("on");
    } else console.error(error);
  } finally { statusBusy = false; }
}

// Browsers slow down the timers of a tab that is hidden (for example behind a game); a
// worker's timer keeps its pace. Falls back to a page timer.
function every(ms, fn) {
  try {
    const source = new Blob([`setInterval(() => postMessage(0), ${ms});`], { type: "text/javascript" });
    new Worker(URL.createObjectURL(source)).onmessage = fn;
  } catch (error) { setInterval(fn, ms); }
}

// ---------------------------------------------------------------- 2. store
const cell = (v) => v === null || v === undefined ? "–"
  : typeof v === "number" ? (Number.isInteger(v) ? String(v) : String(Number(v.toFixed(4))))
  : String(v).length > 44 ? String(v).slice(0, 42) + "…" : String(v);
const megabytes = (bytes) => `${(bytes / 1048576).toFixed(1)} MB`;
async function loadStore() {
  const data = await api(`/api/store?${source()}`);
  const select = $("rowTable"), set = data.dataset;
  $("storeTitle").textContent = mode === "live" ? "Tables · live database" : "Tables · recorded dataset";
  if (!select.options.length) data.tables.forEach((t) => html("option", { value: t }, select, t));
  if (set.missing) { $("dataTables").innerHTML = '<p class="note">Dataset not found.</p>'; return; }
  $("dataDbMeta").textContent = `${set.path} · ${megabytes(set.bytes)} · read-only`;
  table($("dataTables"), [{ title: "table", get: (t) => t.name }, { title: "rows", get: (t) => t.rows.toLocaleString() }], set.tables);
  const minutes = (r) => r.ended_elapsed_s ? r.ended_elapsed_s / 60 : null;
  table($("sessionTable"), [
    { title: "session", get: (r) => r.id }, { title: "phase", get: (r) => r.phase },
    { title: "started", get: (r) => r.started_at.slice(0, 16).replace("T", " ") },
    { title: "length", get: (r) => minutes(r) === null ? "–" : `${minutes(r).toFixed(0)} min` },
    { title: "key events", get: (r) => (r.key_events || 0).toLocaleString() },
    { title: "mouse samples", get: (r) => (r.mouse_samples || 0).toLocaleString() },
    { title: "camera frames", get: (r) => (r.camera_obs || 0).toLocaleString() },
    { title: "samples per s", get: (r) => minutes(r) ? (((r.key_events || 0) + (r.mouse_samples || 0) + (r.camera_obs || 0)) / (minutes(r) * 60)).toFixed(1) : "–" },
  ], set.sessions);
  const newest = await api(`/api/rows?table=${select.value}&${source()}`);
  if (!newest.rows.length) { $("rowView").innerHTML = '<p class="note">No rows in this table.</p>'; return; }
  table($("rowView"), newest.columns.map((name, i) => ({ title: name, get: (r) => cell(r[i]) })), newest.rows);
}
$("rowTable").onchange = () => loadStore().catch(console.error);

// ---------------------------------------------------------------- pages
// One page per step of the flow bar; the address keeps the page (#sense, #store, ...).
const PAGES = ["sense", "store", "features", "model", "act"];
var page = "sense";
function showPage(name) {
  page = PAGES.includes(name) ? name : "sense";
  PAGES.forEach((p) => { $(`page-${p}`).hidden = p !== page; });
  document.querySelectorAll(".flow .step").forEach((a) => a.classList.toggle("on", a.dataset.page === page));
  window.scrollTo(0, 0);
  if (page === "store") loadStore().catch(console.error);
  if (page === "features") renderAnalysis();
  if (page === "act" && reminder.loaded) loadReplay().catch(console.error);
}
window.addEventListener("hashchange", () => showPage(location.hash.slice(1)));
showPage(location.hash.slice(1) || (START.get("tab") || START.get("date") ? "features" : "sense"));

// Sense: keyboard, mouse and camera share the page, one at a time.
function showPane(name) {
  sense.pane = ["keyboard", "mouse", "camera"].includes(name) ? name : "keyboard";
  localStorage.setItem("sensePane", sense.pane);
  for (const p of ["keyboard", "mouse", "camera"]) $(`pane-${p}`).hidden = p !== sense.pane;
  syncInput();
  document.querySelectorAll("#senseTabs button").forEach((b) => b.classList.toggle("on", b.dataset.pane === sense.pane));
}
$("senseTabs").addEventListener("click", (e) => { if (e.target.dataset.pane) showPane(e.target.dataset.pane); });
showPane(START.get("sense") || localStorage.getItem("sensePane"));

setInterval(() => { $("clock").textContent = new Date().toLocaleTimeString("en-GB"); }, 250);
notifyState();
pollLive(); setInterval(pollLive, 500);
setInterval(pollPreview, 200);
pollStatus(); every(2000, pollStatus);
requestAnimationFrame(drawSensing);
