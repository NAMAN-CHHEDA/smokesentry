// SmokeSentry replay page: plain JS, no frameworks. Reads only the /api endpoints (C9).
"use strict";

const $ = (id) => document.getElementById(id);
const state = { grid: null, timeline: null, idx: 0, ws: null };

function reportError(error) {
  $("status").textContent = String(error);
}

function stopReplay() {
  if (state.ws) state.ws.close();
  state.ws = null;
  $("play").textContent = "▶ replay";
}

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status} ${await r.text()}`);
  return r.json();
}

function qs(params) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== "" && v != null) p.set(k, v);
  const s = p.toString();
  return s ? `?${s}` : "";
}

function fillSelect(sel, items, blank) {
  sel.innerHTML = "";
  if (blank) sel.add(new Option(blank, ""));
  for (const [value, text] of items) sel.add(new Option(text, value));
}

async function loadRuns() {
  const runs = await getJSON("/api/runs");
  fillSelect($("run"), runs.filter((r) => r.pred_splits.length).map((r) => [r.run_id, r.run_id]),
             "(none)");
  fillSelect($("detRun"), runs.filter((r) => r.det_splits.length).map((r) => [r.run_id, r.run_id]),
             "(none)");
  fillSelect($("xaiRun"), runs.filter((r) => r.has_heatmaps).map((r) => [r.run_id, r.run_id]),
             "(none)");
  if ($("run").options.length > 1) $("run").selectedIndex = 1;
}

async function loadFires() {
  const fires = await getJSON(`/api/fires${qs({ split: $("split").value })}`);
  fillSelect($("fire"), fires.map((f) => [f.fire_id, `${f.fire_id} (${f.n_frames})`]));
  await loadTimeline();
}

async function loadTimeline() {
  stopReplay();
  state.timeline = null;
  const fire = $("fire").value;
  if (!fire) { $("status").textContent = "No fires in this split."; return; }
  const t = await getJSON(`/api/fires/${encodeURIComponent(fire)}/timeline${qs({
    run_id: $("run").value, theta: $("theta").value, k: $("k").value })}`);
  state.timeline = t;
  if ($("theta").value === "") $("theta").value = t.theta;
  if ($("k").value === "") $("k").value = t.k;
  const first = t.labels.indexOf(1);
  state.idx = first >= 0 ? first : 0;
  await showFrame();
}

async function showFrame() {
  const t = state.timeline;
  if (!t || !t.offsets.length) return;
  const fire = $("fire").value;
  const off = t.offsets[state.idx];
  $("frame").src = `/api/frames/${encodeURIComponent(fire)}/${off}/image`;
  const ov = await getJSON(`/api/frames/${encodeURIComponent(fire)}/${off}/overlays${qs({
    run_id: $("run").value, det_run: $("detRun").value, xai_run: $("xaiRun").value })}`);
  drawOverlay(ov);
  const heat = $("heat");
  if (ov.heatmap_url && $("showHeat").checked) { heat.src = ov.heatmap_url; heat.style.display = "block"; }
  else heat.style.display = "none";
  const p = t.p_smoke ? t.p_smoke[state.idx].toFixed(3) : "n/a";
  const alarm = t.alarm_offset == null ? "no alarm" : `alarm at ${t.alarm_offset}s`;
  $("status").textContent = `${fire} · offset ${off}s · label ${t.labels[state.idx]} · p(smoke) ${p} · `;
  const alarmText = document.createElement("span");
  alarmText.className = t.alarm_offset == null ? "" : "alarm";
  alarmText.textContent = alarm;
  $("status").append(alarmText);
  drawTimeline();
}

function drawOverlay(ov) {
  const g = state.grid, c = $("overlay"), ctx = c.getContext("2d");
  c.width = g.img_w; c.height = g.img_h;
  ctx.clearRect(0, 0, c.width, c.height);
  if (ov.p_tiles && $("showGrid").checked) {
    for (let i = 0; i < g.n_tiles; i++) {
      const r = Math.floor(i / g.cols), col = i % g.cols;
      const x = col * g.stride, y = r * g.stride, p = ov.p_tiles[i];
      ctx.fillStyle = `rgba(255, 80, 0, ${0.55 * p})`;
      ctx.fillRect(x, y, g.tile, g.tile);
      ctx.strokeStyle = "rgba(255,255,255,0.25)";
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, g.tile, g.tile);
      ctx.fillStyle = "rgba(255,255,255,0.85)";
      ctx.font = "22px system-ui";
      ctx.fillText(p.toFixed(2), x + 8, y + 28);
    }
  }
  for (const [x1, y1, x2, y2, conf] of ov.boxes) {
    ctx.strokeStyle = "#22d3ee"; ctx.lineWidth = 4;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.fillStyle = "#22d3ee"; ctx.font = "24px system-ui";
    ctx.fillText(conf.toFixed(2), x1 + 4, Math.max(24, y1 - 6));
  }
}

function drawTimeline() {
  const t = state.timeline, c = $("timeline"), ctx = c.getContext("2d");
  c.width = c.clientWidth; c.height = c.clientHeight;
  const W = c.width, H = c.height, pad = 28;
  const css = getComputedStyle(document.documentElement);
  ctx.clearRect(0, 0, W, H);
  const o0 = t.offsets[0], o1 = t.offsets[t.offsets.length - 1] || o0 + 1;
  const X = (o) => pad + (W - 2 * pad) * (o - o0) / Math.max(1, o1 - o0);
  const Y = (p) => H - pad - (H - 2 * pad) * p;
  ctx.strokeStyle = css.getPropertyValue("--line"); ctx.lineWidth = 1;
  ctx.strokeRect(pad, pad, W - 2 * pad, H - 2 * pad);
  ctx.fillStyle = css.getPropertyValue("--muted"); ctx.font = "11px system-ui";
  ctx.fillText(`${o0}s`, pad, H - 8); ctx.fillText(`${o1}s`, W - pad - 30, H - 8);
  ctx.fillText("ignition", X(0) + 3, pad - 6);
  ctx.beginPath(); ctx.moveTo(X(0), pad); ctx.lineTo(X(0), H - pad); ctx.stroke();
  if (t.p_smoke) {
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(pad, Y(t.theta)); ctx.lineTo(W - pad, Y(t.theta)); ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = css.getPropertyValue("--accent"); ctx.lineWidth = 2;
    ctx.beginPath();
    t.offsets.forEach((o, i) => (i ? ctx.lineTo(X(o), Y(t.p_smoke[i])) : ctx.moveTo(X(o), Y(t.p_smoke[i]))));
    ctx.stroke();
    t.offsets.forEach((o, i) => { ctx.beginPath(); ctx.arc(X(o), Y(t.p_smoke[i]), 3, 0, 7); ctx.fill(); });
  }
  if (t.alarm_offset != null) {
    ctx.strokeStyle = css.getPropertyValue("--alarm"); ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(X(t.alarm_offset), pad); ctx.lineTo(X(t.alarm_offset), H - pad); ctx.stroke();
    ctx.fillStyle = css.getPropertyValue("--alarm"); ctx.fillText("ALARM", X(t.alarm_offset) + 4, pad + 12);
  }
  ctx.strokeStyle = css.getPropertyValue("--fg"); ctx.lineWidth = 1;
  const xc = X(t.offsets[state.idx]);
  ctx.beginPath(); ctx.moveTo(xc, pad); ctx.lineTo(xc, H - pad); ctx.stroke();
}

$("timeline").addEventListener("click", (ev) => {
  const t = state.timeline;
  if (!t) return;
  const rect = ev.target.getBoundingClientRect(), pad = 28, W = rect.width;
  const o0 = t.offsets[0], o1 = t.offsets[t.offsets.length - 1];
  const o = o0 + (o1 - o0) * (ev.clientX - rect.left - pad) / (W - 2 * pad);
  let best = 0;
  t.offsets.forEach((v, i) => { if (Math.abs(v - o) < Math.abs(t.offsets[best] - o)) best = i; });
  state.idx = best;
  showFrame().catch(reportError);
});

$("play").addEventListener("click", () => {
  if (state.ws) { stopReplay(); return; }
  const run = $("run").value;
  if (!run) { $("status").textContent = "Pick a run to replay."; return; }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/api/replay/${encodeURIComponent($("fire").value)}${qs({
    run_id: run, speed: $("speed").value, theta: $("theta").value, k: $("k").value })}`);
  state.ws = ws;
  $("play").textContent = "■ stop";
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.error) { $("status").textContent = msg.error; return; }
    state.idx = state.timeline.offsets.indexOf(msg.offset_s);
    showFrame().catch(reportError);
  };
  ws.onclose = () => { if (state.ws === ws) stopReplay(); };
  ws.onerror = () => reportError("Replay connection failed; check the selected run and parameters.");
});

$("run").addEventListener("change", () => {
  $("theta").value = "";
  $("k").value = "";
  return loadTimeline().catch(reportError);
});
for (const id of ["theta", "k", "fire"]) {
  $(id).addEventListener("change", () => loadTimeline().catch(reportError));
}
for (const id of ["detRun", "xaiRun", "showGrid", "showHeat"]) {
  $(id).addEventListener("change", () => showFrame().catch(reportError));
}
$("split").addEventListener("change", () => loadFires().catch(reportError));
$("frame").addEventListener("error", () => reportError("Processed frame is missing or unreadable."));
$("heat").addEventListener("error", () => {
  $("heat").style.display = "none";
  reportError("Heatmap is missing or unreadable.");
});
window.addEventListener("resize", () => state.timeline && drawTimeline());

(async () => {
  try {
    state.grid = await getJSON("/api/grid");
    await loadRuns();
    await loadFires();
  } catch (e) {
    $("status").textContent = String(e);
  }
})();
