// SmokeSentry replay page: plain JS, no frameworks. Reads only the /api endpoints (C9).
// The page replays saved predictions; it never runs a model and never changes a score.
"use strict";

const $ = (id) => document.getElementById(id);
const state = { grid: null, timeline: null, idx: 0, ws: null };

// Small guarded DOM helpers (the page tests stub a minimal DOM).
function setText(id, text) { const el = $(id); if (el) el.textContent = text; }
function setAttr(id, name, value) { const el = $(id); if (el && el.setAttribute) el.setAttribute(name, value); }

const ICONS = {
  below: '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 9.5"/>',
  above: '<path d="M12 3l9.5 17h-19z"/><path d="M12 10v4.5M12 17.6v.1"/>',
  alarm: '<path d="M6 17V11a6 6 0 0 1 12 0v6l1.5 2h-15z"/><path d="M10 21a2 2 0 0 0 4 0"/>',
  loading: '<circle cx="12" cy="12" r="9" stroke-dasharray="14 8"/>',
  error: '<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.4v.1"/>',
  wait: '<circle cx="12" cy="12" r="9"/><path d="M8 12h8"/>',
  none: '<circle cx="12" cy="12" r="9"/>',
};

function setConn(kind, text) {
  setAttr("conn", "data-state", kind);
  setText("connText", text);
}

// panel states: loading, wait (no run), below, above, alarm, error, none
function setPanel(kind, label, why) {
  setAttr("panel", "data-state", kind);
  const icon = $("stateIcon");
  if (icon) icon.innerHTML = ICONS[kind] || ICONS.none;
  setText("stateText", label);
  if (why != null) setText("why", why);
}

function reportError(error) {
  const msg = String(error);
  setText("status", msg);
  const unreachable = error instanceof TypeError;
  const shown = unreachable ? `The replay server is not reachable (${msg}). Start it again and reload the page.` : msg;
  const banner = $("banner");
  if (banner) { banner.textContent = shown; banner.hidden = false; }
  setPanel("error", unreachable ? "Server unreachable" : "Cannot show this frame", shown);
  const badge = $("stageBadge");
  if (badge) badge.hidden = true;
  const empty = $("stageEmpty");
  if (empty && !$("frame").complete) { empty.hidden = false; setText("stageEmpty", msg); }
}

function clearBanner() {
  const banner = $("banner");
  if (banner) { banner.hidden = true; banner.textContent = ""; }
}

function stopReplay() {
  if (state.ws) state.ws.close();
  state.ws = null;
  $("play").textContent = "▶ Replay";
  setAttr("play", "aria-label", "Replay the sequence");
  setAttr("play", "data-on", "false");
}

async function getJSON(url) {
  let r;
  try {
    r = await fetch(url);
  } catch (e) {
    setConn("bad", "Server unreachable");
    throw e;
  }
  setConn("ok", "Server connected");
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
  if (!fire) {
    $("status").textContent = "No fires in this split.";
    setPanel("none", "No sequence", "This split has no fires. Pick another split.");
    return;
  }
  setPanel("loading", "Loading saved predictions", "Reading the saved predictions for this sequence.");
  setText("runName", $("run").value || "none");
  const t = await getJSON(`/api/fires/${encodeURIComponent(fire)}/timeline${qs({
    run_id: $("run").value, theta: $("theta").value, k: $("k").value })}`);
  state.timeline = t;
  if ($("theta").value === "") $("theta").value = t.theta;
  if ($("k").value === "") $("k").value = t.k;
  const first = t.labels.indexOf(1);
  state.idx = first >= 0 ? first : 0;
  await showFrame();
}

// What the page says about one frame. Uses only the saved score, the alarm rule and the label.
function frameState(t, i) {
  if (!t.p_smoke) {
    return { kind: "wait", label: "Waiting for a run",
             why: "No run is selected, so there are no scores. Pick a run to see the model's output." };
  }
  const p = t.p_smoke[i], off = t.offsets[i];
  const thr = Number(t.theta).toFixed(2), score = p.toFixed(3);
  if (t.alarm_offset != null && off >= t.alarm_offset) {
    return { kind: "alarm", label: "Alarm rule fired",
             why: `The score stayed at or above ${thr} for ${t.k} consecutive frame${t.k > 1 ? "s" : ""}; the first alarm came ${t.alarm_offset} s after ignition. A score is not a confirmed fire.` };
  }
  if (p >= t.theta) {
    return { kind: "above", label: "Above threshold",
             why: `The score ${score} is at or above ${thr}, but the alarm needs ${t.k} consecutive frame${t.k > 1 ? "s" : ""}.` };
  }
  return { kind: "below", label: "Below threshold",
           why: `The score ${score} is under the alarm threshold ${thr}. This is the model's output for this frame, not a statement that no smoke is present.` };
}

function renderPanel(t, i, fire, off) {
  const s = frameState(t, i), g = state.grid;
  setPanel(s.kind, s.label, s.why);
  const p = t.p_smoke ? t.p_smoke[i] : null;
  setText("scoreNum", p == null ? "–" : p.toFixed(2));
  const fill = $("meterFill"), thr = $("meterThr");
  if (fill) fill.style.width = p == null ? "0%" : `${Math.max(0, Math.min(1, p)) * 100}%`;
  if (thr) thr.style.left = `${Math.max(0, Math.min(1, Number(t.theta))) * 100}%`;
  setText("meterLabel", t.p_smoke ? `threshold ${Number(t.theta).toFixed(2)}` : "threshold");
  setText("fFire", fire);
  const mins = off / 60;
  setText("fOffset", `${off >= 0 ? "+" : "−"}${Math.abs(off)} s (${off >= 0 ? "+" : "−"}${Math.abs(mins).toFixed(1)} min)`);
  setText("fIndex", `${i + 1} of ${t.offsets.length}`);
  setText("fLabel", t.labels[i] === 1 ? "Smoke visible (after ignition)" : "No smoke yet (before ignition)");
  setText("fAlarm", t.p_smoke ? (t.alarm_offset == null ? "none in this sequence" : `${t.alarm_offset} s after ignition`) : "–");
  setText("fRule", t.p_smoke ? `score ≥ ${Number(t.theta).toFixed(2)} for ${t.k} frame${t.k > 1 ? "s" : ""}` : "–");
  if (g) {
    setText("fInput", `${g.img_w} × ${g.img_h} px`);
    setText("fTiles", `${g.n_tiles} (${g.rows} × ${g.cols}), ${g.tile} px, stride ${g.stride}`);
  }
  const badge = $("stageBadge");
  if (badge) { badge.hidden = false; badge.textContent = `${s.label}${p == null ? "" : ` · ${p.toFixed(2)}`}`; }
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
  $("status").textContent = `${fire} · offset ${off}s · label ${t.labels[state.idx]} · p(smoke) ${p} · ${alarm}`;
  clearBanner();
  renderPanel(t, state.idx, fire, off);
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
      ctx.fillStyle = `rgba(217, 130, 53, ${0.6 * p})`;
      ctx.fillRect(x, y, g.tile, g.tile);
      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, g.tile, g.tile);
      ctx.fillStyle = "rgba(255,255,255,0.92)";
      ctx.font = "600 24px -apple-system, system-ui, sans-serif";
      ctx.fillText(p.toFixed(2), x + 10, y + 32);
    }
  }
  for (const [x1, y1, x2, y2, conf] of ov.boxes) {
    ctx.strokeStyle = "#3ec9b0"; ctx.lineWidth = 5;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.fillStyle = "#3ec9b0"; ctx.font = "600 26px -apple-system, system-ui, sans-serif";
    ctx.fillText(conf.toFixed(2), x1 + 4, Math.max(26, y1 - 8));
  }
}

const TL_PAD = 30;

function drawTimeline() {
  const t = state.timeline, c = $("timeline"), ctx = c.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth, H = c.clientHeight, pad = TL_PAD;
  c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const css = getComputedStyle(document.documentElement);
  const v = (name) => css.getPropertyValue(name).trim();
  ctx.clearRect(0, 0, W, H);
  const sans = "-apple-system, system-ui, sans-serif";
  const o0 = t.offsets[0], o1 = t.offsets[t.offsets.length - 1] || o0 + 1;
  const X = (o) => pad + (W - 2 * pad) * (o - o0) / Math.max(1, o1 - o0);
  const Y = (p) => H - pad - (H - 2 * pad) * p;
  ctx.strokeStyle = v("--line-c"); ctx.lineWidth = 1;
  ctx.strokeRect(pad, pad, W - 2 * pad, H - 2 * pad);
  ctx.fillStyle = v("--muted"); ctx.font = `12px ${sans}`;
  ctx.fillText(`${o0}s`, pad, H - 9); ctx.fillText(`${o1}s`, W - pad - 34, H - 9);
  ctx.fillText("1.0", 4, pad + 4); ctx.fillText("0", 12, H - pad + 4);
  ctx.fillText("ignition", X(0) + 4, pad - 9);
  ctx.beginPath(); ctx.moveTo(X(0), pad); ctx.lineTo(X(0), H - pad); ctx.stroke();
  if (!t.p_smoke) {
    ctx.fillStyle = v("--fg-2"); ctx.font = `14px ${sans}`;
    ctx.fillText("No run selected: pick a run to see the score over time.", pad + 14, H / 2);
    return;
  }
  ctx.setLineDash([5, 5]);
  ctx.beginPath(); ctx.moveTo(pad, Y(t.theta)); ctx.lineTo(W - pad, Y(t.theta)); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = v("--muted"); ctx.fillText(`θ ${Number(t.theta).toFixed(2)}`, W - pad - 48, Y(t.theta) - 6);
  ctx.strokeStyle = v("--accent"); ctx.lineWidth = 2.5; ctx.lineJoin = "round";
  ctx.beginPath();
  t.offsets.forEach((o, i) => (i ? ctx.lineTo(X(o), Y(t.p_smoke[i])) : ctx.moveTo(X(o), Y(t.p_smoke[i]))));
  ctx.stroke();
  ctx.fillStyle = v("--accent");
  t.offsets.forEach((o, i) => { ctx.beginPath(); ctx.arc(X(o), Y(t.p_smoke[i]), 3, 0, 7); ctx.fill(); });
  if (t.alarm_offset != null) {
    ctx.strokeStyle = v("--alarm"); ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(X(t.alarm_offset), pad); ctx.lineTo(X(t.alarm_offset), H - pad); ctx.stroke();
    ctx.fillStyle = v("--alarm"); ctx.font = `600 12px ${sans}`;
    ctx.fillText("ALARM", X(t.alarm_offset) + 6, pad + 14);
  }
  const xc = X(t.offsets[state.idx]), yc = Y(t.p_smoke[state.idx]);
  ctx.strokeStyle = v("--fg"); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(xc, pad); ctx.lineTo(xc, H - pad); ctx.stroke();
  ctx.fillStyle = v("--fg");
  ctx.beginPath(); ctx.arc(xc, yc, 5.5, 0, 7); ctx.fill();
  ctx.strokeStyle = v("--accent"); ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(xc, yc, 8, 0, 7); ctx.stroke();
}

function moveTo(index) {
  const t = state.timeline;
  if (!t) return;
  state.idx = Math.max(0, Math.min(t.offsets.length - 1, index));
  showFrame().catch(reportError);
}

$("timeline").addEventListener("click", (ev) => {
  const t = state.timeline;
  if (!t) return;
  const rect = ev.target.getBoundingClientRect(), pad = TL_PAD, W = rect.width;
  const o0 = t.offsets[0], o1 = t.offsets[t.offsets.length - 1];
  const o = o0 + (o1 - o0) * (ev.clientX - rect.left - pad) / (W - 2 * pad);
  let best = 0;
  t.offsets.forEach((v, i) => { if (Math.abs(v - o) < Math.abs(t.offsets[best] - o)) best = i; });
  moveTo(best);
});

$("timeline").addEventListener("keydown", (ev) => {
  const t = state.timeline;
  if (!t) return;
  const keys = { ArrowLeft: state.idx - 1, ArrowRight: state.idx + 1, Home: 0, End: t.offsets.length - 1 };
  if (ev.key in keys) { ev.preventDefault(); moveTo(keys[ev.key]); }
});

$("play").addEventListener("click", () => {
  if (state.ws) { stopReplay(); return; }
  const run = $("run").value;
  if (!run) { $("status").textContent = "Pick a run to replay."; setPanel("wait", "Waiting for a run", "Pick a run to replay."); return; }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/api/replay/${encodeURIComponent($("fire").value)}${qs({
    run_id: run, speed: $("speed").value, theta: $("theta").value, k: $("k").value })}`);
  state.ws = ws;
  $("play").textContent = "■ Stop";
  setAttr("play", "aria-label", "Stop the replay");
  setAttr("play", "data-on", "true");
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.error) { reportError(msg.error); return; }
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
$("frame").addEventListener("load", () => {
  const e = $("stageEmpty");
  if (e) e.hidden = true;
});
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
    reportError(e);
  }
})();
