"use strict";
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const num = (v, d = 0) => new Intl.NumberFormat("en", { minimumFractionDigits: d, maximumFractionDigits: d }).format(v);
const kb = b => `${num(b / 1000)}\u00a0KB`, clock = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const text = (id, v) => { $("#" + id).textContent = v; };
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const press = (group, on) => group.forEach(b => b.setAttribute("aria-pressed", String(b === on)));
const params = new URLSearchParams(location.search);
const keep = (k, v) => { params.set(k, v); try { history.replaceState(null, "", "?" + params + location.hash); } catch { /* file pages may refuse */ } };
let name = DATA[params.get("lecture")] ? params.get("lecture") : "query_optimization", D = DATA[name], samples = 29, metric = "lip_correlation";

/* ---------- opening picture: every pixel, or only the meaning ---------- */
{
  const c = $("#tiles"), g = c.getContext("2d"), P = 30, COLS = 34, ROWS = 24, lit = new Map();
  const fill = (r, x, w, kind, h = 1) => { for (let i = 0; i < h; i++) for (let k = 0; k < w; k++) lit.set((r + i) * COLS + x + k, kind); };
  fill(2, 2, 15, "title", 2);
  [13, 16, 10].forEach((n, i) => { fill(6 + 2 * i, 2, 1, "dot"); fill(6 + 2 * i, 4, n - 2, "text"); });
  [2, 4, 3, 6].forEach((h, i) => fill(18 - h, 3 + 3 * i, 2, "chart", h));
  ["..####..", ".######.", ".######.", ".######.", ".######.", "..####..", "........", ".######.", "########"].forEach((row, r) => [...row].forEach((v, x) => v === "#" && lit.set((2 + r) * COLS + 23 + x, "person")));
  for (let x = 2; x < 32; x++) { const h = Math.round(.6 + 2 * Math.abs(Math.sin(x * .9) * Math.cos(x * .37 + .4))); for (let r = -h + 1; r < h; r++) lit.set((21 + r) * COLS + x, "voice"); }
  const B = { title: [255, 255, 255], dot: [228, 98, 42], text: [185, 214, 208], chart: [46, 160, 146], person: [242, 177, 52], voice: [228, 98, 42] };
  const A = { title: [21, 36, 34], dot: [190, 80, 40], text: [90, 108, 105], chart: [46, 130, 120], person: [205, 150, 110], voice: [200, 90, 50] };
  let s = 9; const rnd = () => (s = s * 16807 % 2147483647) / 2147483647;
  const tiles = Array.from({ length: COLS * ROWS }, (_, i) => {
    const x = i % COLS, r = Math.floor(i / COLS), k = lit.get(i), inBox = x >= 21 && x < 33 && r >= 1 && r < 11, n = rnd() * 22;
    const dim = 24 + rnd() * 12;
    return { x, r, a: k ? A[k] : inBox ? [120 + n, 128 + n, 134 + n] : [222 + n, 228 + n, 226 + n], b: k ? B[k] : [dim, dim + 50, dim + 47], wait: rnd() * .55 };
  });
  let at = calm.matches ? 1 : 0, goal = at, raf = 0;
  const draw = () => {
    g.clearRect(0, 0, c.width, c.height);
    for (const t of tiles) {
      let p = Math.min(1, Math.max(0, (at - t.wait) / .45)); p = p * p * (3 - 2 * p);
      g.fillStyle = `rgb(${t.a.map((v, i) => Math.round(v + (t.b[i] - v) * p)).join()})`;
      g.beginPath(); g.roundRect(t.x * P + 2, t.r * P + 2, P - 4, P - 4, 4); g.fill();
    }
  };
  let last = 0;
  const step = now => { const d = Math.min(50, now - (last || now)) / 1400; last = now; at += Math.sign(goal - at) * Math.min(d, Math.abs(goal - at)); draw(); raf = at === goal ? 0 : requestAnimationFrame(step); };
  const go = v => { goal = v; if (calm.matches) { at = v; draw(); } else if (!raf) { last = 0; raf = requestAnimationFrame(step); } };
  const bs = $$("[data-keep]"); bs.forEach(b => b.addEventListener("click", () => { press(bs, b); go(b.dataset.keep === "all" ? 0 : 1); }));
  draw(); setTimeout(() => go($("[data-keep=all]").getAttribute("aria-pressed") === "true" ? 0 : 1), 900);
}

/* ---------- synchronised player ---------- */
const main = $("#original"), re = $("#rebuilt"), face = $("#face"), stage = $("#stage"), line = $("#line");
let playing = false, view = "side", sound = "rebuilt", shown = -2;
const seen = () => view === "face" ? [face] : [re];
const level = () => { main.muted = sound !== "original"; re.muted = sound !== "rebuilt"; };
function seek(t) { t = Math.max(0, Math.min(D.duration - .05, t)); [main, re, face].forEach(v => { v.currentTime = t; }); paint(t); }
function setPlaying(on) {
  playing = on; $("#playIcon").setAttribute("d", on ? "M6 4h4v16H6zM14 4h4v16h-4z" : "M7 4v16l13-8z"); text("playText", on ? "Pause" : "Play");
  if (!on) { [main, re, face].forEach(v => v.pause()); return; }
  if (main.currentTime >= D.duration - .2) seek(0);
  Promise.all([main, re, face].map(v => v.play())).catch(() => setPlaying(false)); requestAnimationFrame(tick);
}
function tick() {
  if (!playing) return;
  const t = main.currentTime;
  for (const v of [re, face]) { const d = v.currentTime - t; if (Math.abs(d) > .25) v.currentTime = t; else v.playbackRate = Math.abs(d) > .03 ? 1 - Math.sign(d) * .04 : 1; }
  paint(t); requestAnimationFrame(tick);
}
main.addEventListener("ended", () => setPlaying(false));
$("#play").addEventListener("click", () => setPlaying(!playing));
$$("[data-view]:not(.stage)").forEach((b, _, all) => b.addEventListener("click", () => { press(all, b); view = stage.dataset.view = b.dataset.view; if (!playing) seek(main.currentTime); }));
$$("[data-sound]").forEach((b, _, all) => b.addEventListener("click", () => { press(all, b); sound = b.dataset.sound; level(); }));
$("#wipe").addEventListener("input", e => stage.style.setProperty("--cut", e.target.value + "%"));

function paint(t) {
  text("now", clock(t)); line.setAttribute("aria-valuenow", t.toFixed(1)); line.setAttribute("aria-valuetext", `${clock(t)} of ${clock(D.duration)}`); drawLine(t);
  let w = -1; while (w + 1 < D.wordStarts.length && D.wordStarts[w + 1] <= t) w++;
  if (w === shown) return; shown = w;
  const from = Math.max(0, Math.floor(Math.max(0, w) / 12) * 12), box = $("#caption"); box.replaceChildren();
  D.words.slice(from, from + 12).forEach((word, i) => { const e = document.createElement(from + i === w ? "b" : "span"); e.textContent = word + " "; box.append(e); });
}

const L = { pad: 92, h: 210 };
function drawLine(t) {
  const W = line.clientWidth, k = Math.min(2, devicePixelRatio || 1); if (!W) return;
  if (line.width !== Math.round(W * k)) { line.width = Math.round(W * k); line.height = L.h * k; }
  const g = line.getContext("2d"), pad = L.pad, X = s => pad + s / D.duration * (W - pad - 8); g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, W, L.h); g.font = "14px Instrument, sans-serif"; g.textBaseline = "middle";
  [...D.starts, D.duration].forEach((s, i, a) => { if (!i) return; const x = X(a[i - 1]), w = X(s) - x - 2, on = t >= a[i - 1] && t < s; g.fillStyle = on ? "#f2b134" : "#1f5350"; g.beginPath(); g.roundRect(x, 0, Math.max(1, w), 24, 4); g.fill(); if (w > 26) { g.fillStyle = on ? "#152422" : "#b9d6d0"; g.textAlign = "center"; g.fillText(i, x + w / 2, 13); } });
  const top = Math.max(...D.importance), y = v => 128 - v / top * 88, I = D.importance, path = () => { I.forEach((v, i) => g[i ? "lineTo" : "moveTo"](X(i / (I.length - 1) * D.duration), y(v))); };
  g.beginPath(); path(); g.lineTo(X(D.duration), 128); g.lineTo(X(0), 128); g.fillStyle = "#1f5350"; g.fill(); g.beginPath(); path(); g.strokeStyle = "#8fd0c6"; g.lineWidth = 1.75; g.stroke();
  g.textAlign = "left"; g.fillStyle = "#b9d6d0"; [["Slides", 13], ["Importance", 90], ["Even", 156], ["Recall", 188]].forEach(([s, v]) => g.fillText(s, 0, v));
  [[D.uniform, 156, "#8fa8a4"], [D.samples, 188, "#f2793f"]].forEach(([list, v, col]) => { g.fillStyle = col; list.forEach(s => { g.beginPath(); g.arc(X(s), v, W < 600 ? 2.5 : 4, 0, 7); g.fill(); }); });
  g.fillStyle = "#fff"; g.fillRect(X(t) - 1, 0, 2, L.h - 8);
}
const jump = e => { const r = line.getBoundingClientRect(); seek((e.clientX - r.left - L.pad) / (r.width - L.pad - 8) * D.duration); };
line.addEventListener("pointerdown", e => { line.setPointerCapture(e.pointerId); jump(e); });
line.addEventListener("pointermove", e => { if (line.hasPointerCapture(e.pointerId)) jump(e); });
line.addEventListener("keydown", e => { const d = { ArrowRight: 2, ArrowUp: 2, ArrowLeft: -2, ArrowDown: -2, PageUp: 10, PageDown: -10 }[e.key]; if (d) seek(main.currentTime + d); else if (e.key === "Home") seek(0); else if (e.key === "End") seek(D.duration); else if (e.key === " ") setPlaying(!playing); else return; e.preventDefault(); });

/* ---------- package squares ---------- */
const PARTS = [["slides", "Slides, lossless", "#1c8378"], ["speech", "Speech", "#e4622a"], ["mouth_motion", "Mouth motion", "#0f3d3a"], ["reference", "One speaker picture", "#f2b134"], ["manifest_and_container", "Transcript and timing", "#71827f"], ["motion_samples", "Head motion samples", "#a3302b"]];
function drawPackage() {
  const box = $("#squares"), list = $("#legend"); box.replaceChildren(); list.replaceChildren(); delete box.dataset.only;
  box.style.setProperty("--sq", D.total > 9e5 ? "11px" : "17px");
  text("totalKb", kb(D.total)); text("minKb", kb(D.minimum)); text("compactKb", kb(D.compact)); text("motionKb", kb(D.parts.mouth_motion + D.parts.motion_samples + D.parts.reference));
  box.setAttribute("aria-label", "One square per kilobyte. " + PARTS.map(([k, n]) => `${n}: ${num(D.parts[k] / 1000, 1)} KB`).join(", ") + ".");
  for (const [key, label, col] of PARTS) {
    for (let i = 0; i < Math.max(1, Math.round(D.parts[key] / 1000)); i++) { const s = document.createElement("i"); s.style.background = col; s.dataset.k = key; box.append(s); }
    const li = document.createElement("li"), b = document.createElement("button"), i = document.createElement("i"), n = document.createElement("span"), v = document.createElement("b");
    b.type = "button"; b.setAttribute("aria-pressed", "false"); i.style.background = col; n.textContent = label; v.textContent = `${num(D.parts[key] / 1000, 1)}\u00a0KB`; b.append(i, n, v); li.append(b); list.append(li);
    b.addEventListener("click", () => { const on = b.getAttribute("aria-pressed") !== "true"; $$("button", list).forEach(o => o.setAttribute("aria-pressed", "false")); b.setAttribute("aria-pressed", String(on)); if (on) box.dataset.only = key; else delete box.dataset.only; $$("i", box).forEach(s => s.classList.toggle("on", on && s.dataset.k === key)); });
  }
}

/* ---------- allocation ---------- */
const METHODS = [["uniform", "Evenly spaced"], ["reconstruction", "Largest error first"], ["semantic", "Weighted by meaning (ours)"]];
const score = (d, n, m) => d.allocation.find(a => a.samples === n && a.method === m).important;
const SIZES = [...new Set(D.allocation.map(a => a.samples))].sort((a, b) => a - b);
SIZES.forEach(n => { const b = document.createElement("button"); b.type = "button"; b.textContent = `${n} samples`; b.setAttribute("aria-pressed", String(n === samples)); b.addEventListener("click", () => { samples = n; press($$("#budgets button"), b); drawBars(); }); $("#budgets").append(b); });
METHODS.forEach(([m, label]) => { const r = document.createElement("div"); r.className = "row " + m; r.innerHTML = "<span></span><div><i></i><b></b></div>"; $("span", r).textContent = label; $("#bars").append(r); });
function drawBars() {
  const v = Object.fromEntries(METHODS.map(([m]) => [m, score(D, samples, m)])), top = Math.max(...Object.values(v));
  METHODS.forEach(([m]) => { const r = $(".row." + m); $("i", r).style.setProperty("--v", v[m] / top); $("b", r).textContent = num(v[m], 3); });
  const u = Math.round((1 - v.semantic / v.uniform) * 100), d = Math.round((1 - v.semantic / v.reconstruction) * 100);
  text("verdict", d > 0 ? `${u}% less error than even spacing, and ${d}% less than largest error first.` : `${u}% less error than even spacing. Here, largest error first is ${-d}% better than ours.`);
}
{ let w = 0, n = 0; for (const d of Object.values(DATA)) for (const s of SIZES) { n++; if (score(d, s, "semantic") < Math.min(score(d, s, "uniform"), score(d, s, "reconstruction"))) w++; } text("wins", `${w} of ${n} tests`); }

/* ---------- codecs ---------- */
const label = s => s.startsWith("recall") ? (s.includes("compact") ? "Recall, near-lossless slides" : "Recall, lossless slides") : s.replace("av1", "AV1").replace("h264", "H.264");
const METRIC = { lip_correlation: ["How closely the lips follow the original. Higher is better, and 1 is identical.", 2, 0, 1, ""], identity: ["How much the face still looks like the same person. Higher is better, and 1 is identical.", 2, 0, 1, ""], pose_deg: ["How far the head angle is from the original, in degrees. Lower is better. This is where AV1 and H.264 usually win.", 2, 0, 3, "°"] };
function drawCodecs() {
  const svg = $("#plot"), [about, dp, lo, hi, unit] = METRIC[metric], small = svg.parentNode.clientWidth < 640, W = small ? 420 : 1100, H = small ? 380 : 430, l = 44, r = small ? 16 : 130, b = 46, t = 20;
  text("metricText", about); svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.replaceChildren();
  const el = (n, a, s) => { const e = document.createElementNS("http://www.w3.org/2000/svg", n); for (const k in a) e.setAttribute(k, a[k]); if (s != null) e.textContent = s; svg.append(e); return e; };
  const most = Math.max(...D.systems.map(s => s.bytes)) / 1000, end = Math.ceil(most / 200) * 200, X = v => l + v / end * (W - l - r), Y = v => H - b - (v - lo) / (hi - lo) * (H - b - t);
  for (let i = 0; i <= 4; i++) { const v = lo + (hi - lo) * i / 4; el("line", { x1: l, x2: W - r, y1: Y(v), y2: Y(v), stroke: "#d5e1de" }); el("text", { x: l - 8, y: Y(v) + 5, "text-anchor": "end" }, num(v, 2) + unit); }
  for (let v = 0; v <= end; v += end > 1000 || small ? 400 : 200) el("text", { x: X(v), y: H - b + 22, "text-anchor": "middle" }, num(v));
  el("text", { x: (l + W - r) / 2, y: H - 4, "text-anchor": "middle" }, "Size of the whole lecture, KB");
  for (const [p, n, col] of [["h264", "H.264", "#71827f"], ["av1", "AV1", "#1c8378"], ["recall", "Recall", "#e4622a"]]) {
    const s = D.systems.filter(x => x.system.startsWith(p)).sort((a, b) => a.bytes - b.bytes), pts = s.map(x => [X(x.bytes / 1000), Y(x[metric])]);
    el("polyline", { points: pts.join(" "), fill: "none", stroke: col, "stroke-width": 2.5 });
    s.forEach((x, i) => { const dot = el("circle", { cx: pts[i][0], cy: pts[i][1], r: p === "recall" ? 8 : 6, fill: col, stroke: "#f5f9f8", "stroke-width": 2 }); dot.append(el("title", {}, `${label(x.system)}: ${kb(x.bytes)}, ${num(x[metric], dp)}${unit}`)); });
    const e = pts[pts.length - 1]; if (p === "av1") el("text", { x: pts[0][0] - 14, y: pts[0][1] + 5, "text-anchor": "end", class: "tag" }, n); else if (small) el("text", { x: e[0], y: e[1] - 14, "text-anchor": e[0] > W - 60 ? "end" : "middle", class: "tag" }, n); else el("text", { x: e[0] + 14, y: e[1] + 5, class: "tag" }, n);
  }
  svg.setAttribute("aria-label", `${about} ` + D.systems.map(s => `${label(s.system)}, ${num(s.bytes / 1000)} KB: ${num(s[metric], dp)}${unit}`).join("; "));
  const head = ["Version", "Size", "Lip match", "Face identity", "Head pose error", "Slide similarity"], tb = $("#table"); tb.replaceChildren();
  tb.createCaption().textContent = D.title; const hr = tb.createTHead().insertRow(); head.forEach(h => { const th = document.createElement("th"); th.scope = "col"; th.textContent = h; hr.append(th); });
  const body = tb.createTBody(); [...D.systems].sort((a, b) => a.bytes - b.bytes).forEach(s => { const row = body.insertRow(); if (s.system.startsWith("recall")) row.className = "ours"; const th = document.createElement("th"); th.scope = "row"; th.textContent = label(s.system); row.append(th); [kb(s.bytes), num(s.lip_correlation, 2), num(s.identity, 2), num(s.pose_deg, 2) + "°", num(s.slide_ssim, 3)].forEach(v => { row.insertCell().textContent = v; }); });
}
$$("[data-metric]").forEach((b, _, all) => b.addEventListener("click", () => { press(all, b); metric = b.dataset.metric; drawCodecs(); }));

/* ---------- lecture choice ---------- */
function load() {
  setPlaying(false); shown = -2; D = DATA[name];
  main.src = `clips/originals/${name}.mp4`; re.src = `demo/${name}.mp4`; face.src = `web/face_${name}.mp4`; face.style.aspectRatio = String(D.faceRatio * 3); level();
  text("pkg", kb(D.total)); text("faceRecall", `${kb(D.compact)}, whole lecture`); text("faceAv1", `${kb(D.av1.bytes)}, whole lecture`); text("len", clock(D.duration)); text("decode", num(D.decode, 1)); line.setAttribute("aria-valuemax", D.duration);
  $("#wipe").value = D.faceAt; stage.style.setProperty("--cut", D.faceAt + "%");
  seek(Math.min(7, D.duration)); drawPackage(); drawBars(); drawCodecs();
}
for (const k of Object.keys(DATA)) { const b = document.createElement("button"); b.type = "button"; b.textContent = DATA[k].title; b.setAttribute("aria-pressed", String(k === name)); b.addEventListener("click", () => { name = k; keep("lecture", k); press($$("#lectures button"), b); load(); }); $("#lectures").append(b); }
$("#copy").addEventListener("click", async e => { const b = e.target; try { await navigator.clipboard.writeText($(".term code").textContent); b.textContent = "Copied"; } catch { getSelection().selectAllChildren($(".term code")); b.textContent = "Selected, press Ctrl+C"; } setTimeout(() => { b.textContent = "Copy commands"; }, 2000); });
let wait; addEventListener("resize", () => { clearTimeout(wait); wait = setTimeout(() => { drawLine(main.currentTime); drawCodecs(); }, 120); });
load(); document.fonts.ready.then(() => drawLine(main.currentTime));
