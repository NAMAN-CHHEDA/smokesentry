// SmokeSentry replay page: plain JS, no frameworks. Reads only the /api endpoints (C9).
// The page replays saved predictions; it never runs a model and never changes a score.
// Everything below is presentation: scores, theta, k and the first alarm come from the server.
"use strict";

const $ = (id) => document.getElementById(id);
const state = { grid: null, timeline: null, idx: 0, ws: null, runs: {}, fires: {}, lastKind: null };

// Small guarded DOM helpers (the page tests stub a minimal DOM).
function setText(id, text) { const el = $(id); if (el) el.textContent = text; }
function setAttr(id, name, value) { const el = $(id); if (el && el.setAttribute) el.setAttribute(name, value); }
function setHTML(id, html) { const el = $(id); if (el) el.innerHTML = html; }
function setHidden(id, hidden) { const el = $(id); if (el) el.hidden = hidden; }
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

const ICONS = {
  below: '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 9.5"/>',
  above: '<path d="M12 3l9.5 17h-19z"/><path d="M12 10v4.5M12 17.6v.1"/>',
  prealarm: '<path d="M12 3l9.5 17h-19z"/><path d="M12 10v4.5M12 17.6v.1"/>',
  alarm: '<path d="M6 17V11a6 6 0 0 1 12 0v6l1.5 2h-15z"/><path d="M10 21a2 2 0 0 0 4 0"/>',
  loading: '<circle cx="12" cy="12" r="9" stroke-dasharray="14 8"/>',
  error: '<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.4v.1"/>',
  wait: '<circle cx="12" cy="12" r="9"/><path d="M8 12h8"/>',
  none: '<circle cx="12" cy="12" r="9"/>',
};
const PLAY_HTML = '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M7 4.5v15l13-7.5z"/></svg><span>Play from start</span>';
const STOP_HTML = '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/></svg><span>Stop</span>';

// ---------- readable names (display only; the raw id is always shown next to it) ----------
const ENCODERS = { dinov2s: "DINOv2 ViT-S/14", mnv3l: "MobileNetV3-L" };
const HEADS = { none: "Per-frame head", lstm: "LSTM", gru: "GRU", cfc: "CfC" };

function friendlyRun(id) {
  if (!id) return "";
  const enc = Object.keys(ENCODERS).find((e) => id.includes(`-${e}`));
  const encName = enc ? ENCODERS[enc] : "";
  const seed = (id.match(/-s(\d+)(?:-\d{8})?$/) || [])[1];
  const seedTxt = seed != null ? ` · seed ${seed}` : "";
  let m;
  if (id.startsWith("encoder-")) return `${encName || "Encoder"} encoder${id.includes("-frozen") ? " (frozen)" : ""} · single frame${seedTxt}`;
  if ((m = id.match(/^temporal-([a-z]+)-.*-T(\d+)(?:-([a-z]+))?-s\d/))) {
    const head = HEADS[m[1]] || m[1].toUpperCase();
    const variant = m[3] ? ` (${m[3]})` : "";
    return `${head}${m[1] === "none" ? "" : " temporal head"}${variant} · ${plural(Number(m[2]), "frame")}${encName ? ` · ${encName}` : ""}${seedTxt}`;
  }
  if ((m = id.match(/^det-([a-z0-9]+)/))) return `${m[1].toUpperCase().replace("YOLO", "YOLO")} detector${seedTxt}`.replace(/^YOLO(\d+)S/, "YOLO$1s");
  if (id.startsWith("xai-") && id.includes("gradcam")) return `Grad-CAM${encName ? ` · ${encName} encoder` : ""}`;
  return id;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function friendlyFire(id, camera) {
  const parts = String(id).split("_");
  const d = parts[0];
  if (parts.length < 2 || !/^\d{8}$/.test(d)) return String(id);
  const date = `${Number(d.slice(6, 8))} ${MONTHS[Number(d.slice(4, 6)) - 1] || "?"} ${d.slice(0, 4)}`;
  const cam = camera || parts[parts.length - 1];
  let name = parts.slice(1, parts.length > 2 ? -1 : undefined).join(" ") || "Fire";
  if (/^fire$/i.test(name)) name = "Unnamed fire";
  return `${name} · ${date} · ${cam}`;
}

function optionText(sel) {
  if (!sel) return "";
  const o = sel.options && sel.options[sel.selectedIndex];
  return o ? o.text : sel.value || "";
}

function fmtOffset(off) {
  const sign = off > 0 ? "+" : off < 0 ? "−" : "";
  return `${sign}${Math.abs(off)} s (${sign}${(Math.abs(off) / 60).toFixed(1)} min)`;
}
function fmtMin(off) {
  const sign = off > 0 ? "+" : off < 0 ? "−" : "";
  return `${sign}${(Math.abs(off) / 60).toFixed(1)} min`;
}
function ruleText(t) {
  return `score ≥ ${Number(t.theta).toFixed(2)} for ${plural(Number(t.k), "frame")} in a row`;
}

// ---------- status ----------
function setConn(kind, text) {
  setAttr("conn", "data-state", kind);
  setText("connText", text);
}

// panel states: loading, wait (no run), below, above, prealarm, alarm, error, none
function setPanel(kind, label, why) {
  setAttr("panel", "data-state", kind);
  const icon = $("stateIcon");
  if (icon) icon.innerHTML = ICONS[kind] || ICONS.none;
  setText("stateText", label);
  if (why != null) setText("why", why);
  if (kind !== state.lastKind) {
    state.lastKind = kind;
    setText("announce", `Detection state: ${label}.`);
  }
}

function reportError(error) {
  const msg = String(error);
  setText("status", msg);
  const unreachable = error instanceof TypeError;
  const shown = unreachable ? `The replay server is not reachable (${msg}). Start it again and reload the page.` : msg;
  const banner = $("banner");
  if (banner) { banner.textContent = shown; banner.hidden = false; }
  setPanel("error", unreachable ? "Server unreachable" : "Cannot show this frame", shown);
  setHidden("stageBadge", true);
  setHidden("stageTime", true);
  const empty = $("stageEmpty");
  const frame = $("frame");
  if (empty && !(frame && frame.complete && frame.naturalWidth)) { empty.hidden = false; setText("stageEmpty", shown); }
}

function clearBanner() {
  const banner = $("banner");
  if (banner) { banner.hidden = true; banner.textContent = ""; }
}

function stopReplay() {
  if (state.ws) state.ws.close();
  state.ws = null;
  setHTML("play", PLAY_HTML);
  setAttr("play", "aria-label", "Play the sequence from the first frame");
  setAttr("play", "data-on", "false");
  updateSpeedHint();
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
  for (const [value, text] of items) {
    const o = new Option(text, value);
    o.title = value;
    sel.add(o);
  }
}

// ---------- loading ----------
async function loadRuns() {
  const runs = await getJSON("/api/runs");
  const opt = (r) => [r.run_id, friendlyRun(r.run_id)];
  fillSelect($("run"), runs.filter((r) => r.pred_splits.length).map(opt), "No model (frames only)");
  fillSelect($("detRun"), runs.filter((r) => r.det_splits.length).map(opt), "Off");
  fillSelect($("xaiRun"), runs.filter((r) => r.has_heatmaps).map(opt), "Off");
  const run = $("run");
  if (run.options.length > 1) {
    const enc = [...run.options].findIndex((o) => o.value.startsWith("encoder-"));
    run.selectedIndex = enc > 0 ? enc : 1;
  }
  updateIds();
  syncHeatToggle();
}

async function loadFires() {
  const fires = await getJSON(`/api/fires${qs({ split: $("split").value })}`);
  state.fires = {};
  for (const f of fires) state.fires[f.fire_id] = f;
  fillSelect($("fire"), fires.map((f) => [f.fire_id, `${friendlyFire(f.fire_id, f.camera)} · ${plural(f.n_frames, "frame")}`]));
  await loadTimeline();
}

function updateIds() {
  for (const [sel, id] of [["run", "runId"], ["detRun", "detId"], ["xaiRun", "xaiId"], ["fire", "fireId"]]) {
    const el = $(sel);
    const v = el ? el.value : "";
    setText(id, v || " ");
    setAttr(id, "title", v || "");
    if (el && el.setAttribute) el.setAttribute("title", v ? `${optionText(el)}\n${v}` : optionText(el));
  }
}

function updateContext() {
  const run = $("run") ? $("run").value : "";
  const name = run ? friendlyRun(run) : "No model selected";
  setText("runName", name);
  setAttr("runChip", "title", run ? `Model being replayed: ${run}` : "No model selected");
  updateIds();
}

async function loadTimeline() {
  stopReplay();
  state.timeline = null;
  const fire = $("fire").value;
  updateContext();
  if (!fire) {
    $("status").textContent = "No fires in this split.";
    setPanel("none", "No sequence", "This split has no sequences. Pick another split.");
    return;
  }
  setPanel("loading", "Loading saved predictions", "Reading the saved predictions for this sequence.");
  const t = await getJSON(`/api/fires/${encodeURIComponent(fire)}/timeline${qs({
    run_id: $("run").value, theta: $("theta").value, k: $("k").value })}`);
  state.timeline = t;
  if ($("theta").value === "") $("theta").value = t.theta;
  if ($("k").value === "") $("k").value = t.k;
  const first = t.labels.indexOf(1);
  state.idx = first >= 0 ? first : 0;
  await showFrame();
}

// ---------- the alarm rule, as displayed ----------
// Same rule as smokesentry/temporal/alarm.py: a frame meets the rule when it ends a run of
// k consecutive frames with p >= theta. The first alarm is the first such frame at or after
// ignition (from the server); a frame that meets the rule before ignition is a false alarm.
function streakAt(t, i) {
  let n = 0;
  for (let j = i; j >= 0 && t.p_smoke[j] >= t.theta; j--) n++;
  return n;
}

// What the page says about one frame. Uses only the saved score, the alarm rule and the label.
function frameState(t, i) {
  if (!t.p_smoke) {
    return { kind: "wait", label: "Waiting for a model",
             why: "No scoring model is selected, so there are no scores. Pick a model in Analysis setup." };
  }
  const p = t.p_smoke[i], off = t.offsets[i], k = Number(t.k);
  const thr = Number(t.theta).toFixed(2), score = p.toFixed(3);
  const streak = streakAt(t, i);
  if (t.alarm_offset != null && off >= t.alarm_offset) {
    const at = off === t.alarm_offset
      ? `This is the frame where the rule was first met after ignition: the score was at or above ${thr} for ${plural(k, "consecutive frame")}.`
      : `The alarm was raised ${t.alarm_offset} s after ignition and stays raised for the rest of the replay. This frame scores ${score}, ${p >= t.theta ? "at or above" : "below"} the threshold.`;
    return { kind: "alarm", label: "Alarm triggered", streak,
             status: `Triggered at ${t.alarm_offset >= 0 ? "+" : ""}${t.alarm_offset} s`,
             why: `${at} An alarm is the model's output, not a confirmed fire.` };
  }
  if (off < 0 && streak >= k) {
    return { kind: "prealarm", label: "Rule met before ignition", streak,
             status: "False alarm (before ignition)",
             why: `The score has been at or above ${thr} for ${plural(streak, "frame")} in a row, which meets the rule, but this frame is before ignition. Evaluation counts this as a false alarm, so it is not the first alarm.` };
  }
  if (p >= t.theta) {
    const left = k - streak;
    return { kind: "above", label: "Above threshold", streak,
             status: `Pending: ${streak} of ${k} frames`,
             why: `The score ${score} is at or above ${thr}, but the alarm rule needs ${plural(k, "consecutive frame")}. This is ${streak} of ${k}, so ${plural(left, "more qualifying frame")} ${left === 1 ? "is" : "are"} needed before an alarm.` };
  }
  return { kind: "below", label: "Below threshold", streak, status: "Not triggered",
           why: `The score ${score} is under the alarm threshold ${thr}. This is the model's output for this frame, not a statement that no smoke is present.` };
}

function renderPanel(t, i, fire, off) {
  const s = frameState(t, i), g = state.grid;
  setPanel(s.kind, s.label, s.why);
  maybeSoundAlarm(s.kind, fire, $("run") ? $("run").value : "");
  const n = t.offsets.length;
  setText("panelFrame", `Frame ${i + 1} of ${n}`);
  const p = t.p_smoke ? t.p_smoke[i] : null;
  setText("scoreNum", p == null ? "–" : p.toFixed(2));
  const fill = $("meterFill"), thr = $("meterThr");
  if (fill) fill.style.width = p == null ? "0%" : `${Math.max(0, Math.min(1, p)) * 100}%`;
  if (thr) thr.style.left = `${Math.max(0, Math.min(1, Number(t.theta))) * 100}%`;
  setText("meterLabel", t.p_smoke ? `threshold θ ${Number(t.theta).toFixed(2)}` : "threshold");

  const k = Number(t.k);
  if (t.p_smoke) {
    const on = Math.min(s.streak, k);
    setText("streakText", s.streak > k ? `${s.streak} (rule needs ${k})` : `${on} of ${k} needed`);
    const shown = Math.min(k, 12);
    setHTML("streakDots", Array.from({ length: shown }, (_, j) => `<i class="${j < Math.min(on, shown) ? "on" : ""}"></i>`).join(""));
  } else {
    setText("streakText", "–");
    setHTML("streakDots", "");
  }
  setText("alarmStatus", s.status || "–");
  setText("fAlarm", t.p_smoke ? (t.alarm_offset == null ? "None: rule never met after ignition" : `${fmtOffset(t.alarm_offset)} after ignition`) : "–");

  const f = state.fires[fire];
  setHTML("fFire", `${esc(friendlyFire(fire, f && f.camera))}<small title="${esc(fire)}">${esc(fire)}</small>`);
  setText("fCam", (f && f.camera) || String(fire).split("_").pop());
  setText("fIndex", `${i + 1} of ${n}`);
  setText("fOffset", fmtOffset(off));
  setText("fLabel", t.labels[i] === 1 ? "Smoke visible (after ignition)" : "No smoke yet (before ignition)");
  const run = $("run") ? $("run").value : "";
  setHTML("fModel", run
    ? `${esc(friendlyRun(run))}<small><span title="${esc(run)}">${esc(run)}</span></small><button class="copy" type="button" data-copy="${esc(run)}" aria-label="Copy the model run ID">Copy ID</button>`
    : "None");
  setText("fRule", t.p_smoke ? ruleText(t) : "–");
  if (g) {
    setText("fInput", `${g.img_w} × ${g.img_h} px`);
    setText("fTiles", `${g.n_tiles} (${g.rows} × ${g.cols}), ${g.tile} px, stride ${g.stride}`);
  }
  const badge = $("stageBadge");
  if (badge) {
    badge.hidden = false;
    if (badge.setAttribute) badge.setAttribute("data-state", s.kind);
    setText("stageBadgeText", `${s.label}${p == null ? "" : ` · ${p.toFixed(2)}`}`);
  }
  const st = $("stageTime");
  if (st) { st.hidden = false; st.textContent = `${fmtMin(off)} from ignition`; }
  setText("pFrame", `Frame ${i + 1} of ${n}`);
  setText("pTime", `${fmtMin(off)} · ${t.labels[i] === 1 ? "smoke visible" : "before ignition"}`);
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
  const wantHeat = $("showHeat").checked && $("xaiRun").value;
  if (ov.heatmap_url && wantHeat) { heat.src = ov.heatmap_url; heat.style.display = "block"; }
  else heat.style.display = "none";
  const layers = [];
  if (ov.p_tiles && $("showGrid").checked) layers.push("tile scores");
  if ($("detRun").value) layers.push(`detector boxes (${ov.boxes.length})`);
  if (ov.heatmap_url && wantHeat) layers.push("Grad-CAM heatmap");
  let label = layers.length ? `Showing: ${layers.join(" · ")}` : "Camera frame only";
  if (wantHeat && !ov.heatmap_url) label += " · no heatmap saved for this frame";
  setText("evSub", label);
  const p = t.p_smoke ? t.p_smoke[state.idx].toFixed(3) : "n/a";
  const alarm = t.alarm_offset == null ? "no alarm" : `alarm at ${t.alarm_offset}s`;
  $("status").textContent = `${fire} · offset ${off}s · label ${t.labels[state.idx]} · p(smoke) ${p} · ${alarm}`;
  clearBanner();
  renderPanel(t, state.idx, fire, off);
  drawTimeline();
}

// ---------- evidence overlay ----------
function drawOverlay(ov) {
  const g = state.grid, c = $("overlay"), ctx = c.getContext("2d");
  c.width = g.img_w; c.height = g.img_h;
  ctx.clearRect(0, 0, c.width, c.height);
  const sans = "-apple-system, BlinkMacSystemFont, system-ui, sans-serif";
  if (ov.p_tiles && $("showGrid").checked) {
    // Tiles overlap by (tile - stride) px; each cell is drawn once over its own stride so the
    // shading never doubles up. The last row and column take the full tile width.
    for (let i = 0; i < g.n_tiles; i++) {
      const r = Math.floor(i / g.cols), col = i % g.cols;
      const x = col * g.stride, y = r * g.stride, p = ov.p_tiles[i];
      const w = col === g.cols - 1 ? g.img_w - x : g.stride;
      const h = r === g.rows - 1 ? g.img_h - y : g.stride;
      ctx.fillStyle = `rgba(210, 138, 53, ${0.62 * p})`;
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.10)";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x + 0.75, y + 0.75, w - 1.5, h - 1.5);
      ctx.font = `600 22px ${sans}`;
      ctx.shadowColor = "rgba(0, 0, 0, 0.65)"; ctx.shadowBlur = 6;
      ctx.fillStyle = p >= 0.05 ? "rgba(255, 255, 255, 0.95)" : "rgba(255, 255, 255, 0.42)";
      ctx.fillText(p.toFixed(2), x + 12, y + 32);
      ctx.shadowBlur = 0;
    }
  }
  for (const [x1, y1, x2, y2, conf] of ov.boxes) {
    ctx.strokeStyle = "#79a6e6"; ctx.lineWidth = 4;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `detector ${conf.toFixed(2)}`;
    ctx.font = `600 24px ${sans}`;
    const tw = ctx.measureText(label).width, ly = Math.max(0, y1 - 36);
    ctx.fillStyle = "rgba(8, 11, 15, 0.82)";
    ctx.fillRect(x1, ly, tw + 16, 32);
    ctx.fillStyle = "#cfe0f7";
    ctx.fillText(label, x1 + 8, ly + 24);
  }
}

// ---------- timeline ----------
const TL = { l: 44, r: 18, t: 16, b: 28 };

function drawTimeline() {
  const t = state.timeline, c = $("timeline");
  if (!t || !c || !c.getContext) return;
  const ctx = c.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth, H = c.clientHeight;
  c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const css = getComputedStyle(document.documentElement);
  const v = (name) => css.getPropertyValue(name).trim();
  ctx.clearRect(0, 0, W, H);
  const sans = "-apple-system, BlinkMacSystemFont, system-ui, sans-serif";
  const n = t.offsets.length;
  const o0 = t.offsets[0], o1 = t.offsets[n - 1] > o0 ? t.offsets[n - 1] : o0 + 1;
  const pw = W - TL.l - TL.r, ph = H - TL.t - TL.b;
  const X = (o) => TL.l + pw * (o - o0) / (o1 - o0);
  const Y = (p) => TL.t + ph * (1 - p);

  // ground truth: frames labelled as smoke visible
  const firstPos = t.labels.indexOf(1);
  if (firstPos >= 0) {
    ctx.fillStyle = v("--c-post");
    ctx.fillRect(X(t.offsets[firstPos]), TL.t, X(o1) - X(t.offsets[firstPos]), ph);
  }
  // y grid
  ctx.font = `11.5px ${sans}`; ctx.textBaseline = "middle"; ctx.textAlign = "right";
  for (const p of [0, 0.5, 1]) {
    ctx.strokeStyle = v("--c-grid"); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(TL.l, Math.round(Y(p)) + 0.5); ctx.lineTo(W - TL.r, Math.round(Y(p)) + 0.5); ctx.stroke();
    ctx.fillStyle = v("--c-axis"); ctx.fillText(p.toFixed(1), TL.l - 10, Y(p));
  }
  // x ticks in minutes from ignition
  const span = (o1 - o0) / 60, step = span > 60 ? 20 : span > 24 ? 10 : 5;
  ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
  for (let m = Math.ceil(o0 / 60 / step) * step; m * 60 <= o1; m += step) {
    const x = X(m * 60);
    ctx.fillStyle = v("--c-axis");
    ctx.fillText(m === 0 ? "0" : `${m > 0 ? "+" : "−"}${Math.abs(m)} min`, x, H - 8);
    ctx.fillRect(Math.round(x), TL.t + ph, 1, 4);
  }
  // ignition
  if (0 >= o0 && 0 <= o1) {
    ctx.strokeStyle = v("--c-ign"); ctx.lineWidth = 1.2; ctx.setLineDash([2, 4]);
    ctx.beginPath(); ctx.moveTo(Math.round(X(0)) + 0.5, TL.t); ctx.lineTo(Math.round(X(0)) + 0.5, TL.t + ph); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = v("--c-ign"); ctx.font = `600 11.5px ${sans}`; ctx.textAlign = "right";
    ctx.fillText("Ignition", X(0) - 6, TL.t + 12);
  }
  if (!t.p_smoke) {
    ctx.fillStyle = v("--fg-2"); ctx.font = `14px ${sans}`; ctx.textAlign = "left";
    ctx.fillText("No scoring model selected: pick one in Analysis setup to see the score over time.", TL.l + 14, TL.t + ph / 2);
    setAttr("timeline", "aria-label", "No scores: no scoring model is selected.");
    setText("tlFoot", "");
    return;
  }
  // threshold
  const yT = Math.round(Y(t.theta)) + 0.5;
  ctx.strokeStyle = v("--c-thr"); ctx.lineWidth = 1.4; ctx.setLineDash([6, 5]);
  ctx.beginPath(); ctx.moveTo(TL.l, yT); ctx.lineTo(W - TL.r, yT); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = v("--c-thr"); ctx.font = `600 11.5px ${sans}`; ctx.textAlign = "right";
  ctx.fillText(`θ ${Number(t.theta).toFixed(2)}`, W - TL.r - 2, yT - 6);
  // rule met before ignition (counted as false alarms by the evaluation)
  let faCount = 0, run = 0;
  ctx.fillStyle = v("--c-fa");
  t.p_smoke.forEach((p, i) => {
    run = p >= t.theta ? run + 1 : 0;
    if (run >= t.k && t.offsets[i] < 0) { faCount++; ctx.fillRect(Math.round(X(t.offsets[i])) - 1.5, TL.t + ph - 9, 3, 9); }
  });
  // score
  ctx.strokeStyle = v("--c-score"); ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.lineCap = "round";
  ctx.beginPath();
  t.offsets.forEach((o, i) => (i ? ctx.lineTo(X(o), Y(t.p_smoke[i])) : ctx.moveTo(X(o), Y(t.p_smoke[i]))));
  ctx.stroke();
  ctx.fillStyle = v("--c-score");
  if (pw / n > 6) t.offsets.forEach((o, i) => { ctx.beginPath(); ctx.arc(X(o), Y(t.p_smoke[i]), 2.2, 0, 7); ctx.fill(); });
  // first alarm
  if (t.alarm_offset != null) {
    const xa = Math.round(X(t.alarm_offset)) + 0.5;
    ctx.strokeStyle = v("--c-alarm"); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(xa, TL.t); ctx.lineTo(xa, TL.t + ph); ctx.stroke();
    ctx.fillStyle = v("--c-alarm"); ctx.font = `600 11.5px ${sans}`; ctx.textAlign = "left";
    ctx.fillText(`Alarm ${t.alarm_offset >= 0 ? "+" : ""}${t.alarm_offset} s`, xa + 6, TL.t + 12);
  }
  // current frame
  const xc = X(t.offsets[state.idx]), yc = Y(t.p_smoke[state.idx]);
  ctx.strokeStyle = "rgba(244, 247, 245, 0.45)"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(Math.round(xc) + 0.5, TL.t); ctx.lineTo(Math.round(xc) + 0.5, TL.t + ph); ctx.stroke();
  ctx.fillStyle = v("--bg");
  ctx.beginPath(); ctx.arc(xc, yc, 6, 0, 7); ctx.fill();
  ctx.strokeStyle = v("--c-cur"); ctx.lineWidth = 2.2; ctx.beginPath(); ctx.arc(xc, yc, 6, 0, 7); ctx.stroke();

  const alarmTxt = t.alarm_offset == null ? "the rule is never met after ignition" : `the first alarm is ${t.alarm_offset} s after ignition`;
  setAttr("timeline", "aria-label", `Smoke score for ${n} frames from ${fmtMin(o0)} to ${fmtMin(o1)} around ignition. Threshold ${Number(t.theta).toFixed(2)}; ${alarmTxt}. Current frame ${state.idx + 1}, score ${t.p_smoke[state.idx].toFixed(2)}. Use the left and right arrow keys to move between frames.`);
  setText("tlFoot", `${n} frames, about ${Math.round((o1 - o0) / Math.max(1, n - 1))} s apart. ${faCount ? `${plural(faCount, "frame")} met the rule before ignition (false-alarm frames). ` : "No frame met the rule before ignition. "}${t.alarm_offset == null ? "No alarm after ignition." : `First alarm ${fmtOffset(t.alarm_offset)} after ignition.`}`);
}

function moveTo(index) {
  const t = state.timeline;
  if (!t) return;
  state.idx = Math.max(0, Math.min(t.offsets.length - 1, index));
  showFrame().catch(reportError);
}

// Index of the frame nearest to a pointer position on the timeline.
function nearestFrame(ev) {
  const t = state.timeline;
  const rect = ev.target.getBoundingClientRect(), W = rect.width;
  const o0 = t.offsets[0], o1 = t.offsets[t.offsets.length - 1];
  const o = o0 + (o1 - o0) * (ev.clientX - rect.left - TL.l) / (W - TL.l - TL.r);
  let best = 0;
  t.offsets.forEach((v, i) => { if (Math.abs(v - o) < Math.abs(t.offsets[best] - o)) best = i; });
  return { best, x: ev.clientX - rect.left };
}

$("timeline").addEventListener("click", (ev) => {
  if (!state.timeline) return;
  moveTo(nearestFrame(ev).best);
});

$("timeline").addEventListener("mousemove", (ev) => {
  const t = state.timeline, tip = $("tlTip");
  if (!t || !tip) return;
  const { best, x } = nearestFrame(ev);
  const score = t.p_smoke ? ` · score <b>${t.p_smoke[best].toFixed(2)}</b>` : "";
  tip.innerHTML = `Frame ${best + 1} <span>· ${fmtMin(t.offsets[best])}</span>${score}`;
  const w = ev.target.getBoundingClientRect().width;
  tip.style.left = `${Math.max(70, Math.min(w - 70, x))}px`;
  tip.hidden = false;
});
$("timeline").addEventListener("mouseleave", () => setHidden("tlTip", true));

$("timeline").addEventListener("keydown", (ev) => {
  const t = state.timeline;
  if (!t) return;
  const keys = { ArrowLeft: state.idx - 1, ArrowRight: state.idx + 1, Home: 0, End: t.offsets.length - 1 };
  if (ev.key in keys) { ev.preventDefault(); ev.stopPropagation(); moveTo(keys[ev.key]); }
});

// ---------- replay ----------
function setSpeedHint(text) {
  setText("speedHint", text);
  setAttr("speed", "title", text ? `Replay speed relative to real time: ${text}` : "Replay speed relative to real time");
}

function updateSpeedHint(changedWhilePlaying) {
  const t = state.timeline, sp = Number($("speed") ? $("speed").value : 0);
  if (changedWhilePlaying) { setSpeedHint("applies when you play again"); return; }
  if (!t || !t.offsets || t.offsets.length < 2 || !sp) { setSpeedHint(""); return; }
  const gap = (t.offsets[t.offsets.length - 1] - t.offsets[0]) / (t.offsets.length - 1);
  setSpeedHint(`≈ ${(gap / sp).toFixed(1)} s per frame`);
}

function startReplay() {
  const run = $("run").value;
  if (!run) { $("status").textContent = "Pick a run to replay."; setPanel("wait", "Waiting for a model", "Pick a scoring model in Analysis setup to replay."); return; }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/api/replay/${encodeURIComponent($("fire").value)}${qs({
    run_id: run, speed: $("speed").value, theta: $("theta").value, k: $("k").value })}`);
  state.ws = ws;
  setHTML("play", STOP_HTML);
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
}

$("play").addEventListener("click", () => {
  if (state.ws) { stopReplay(); return; }
  startReplay();
});
$("prev").addEventListener("click", () => moveTo(state.idx - 1));
$("next").addEventListener("click", () => moveTo(state.idx + 1));
$("speed").addEventListener("change", () => updateSpeedHint(Boolean(state.ws)));

// ---------- setup controls ----------
function syncHeatToggle() {
  const has = Boolean($("xaiRun").value), box = $("showHeat");
  box.disabled = !has;
  setAttr("heatToggle", "data-disabled", String(!has));
  setAttr("heatToggle", "title", has ? "Show the saved Grad-CAM heatmap" : "Choose a heatmap source in Analysis setup first");
  setHidden("heatOpacityWrap", !(has && box.checked));
}

$("run").addEventListener("change", () => {
  $("theta").value = "";
  $("k").value = "";
  return loadTimeline().catch(reportError);
});
for (const id of ["theta", "k", "fire"]) {
  $(id).addEventListener("change", () => loadTimeline().catch(reportError));
}
$("resetRule").addEventListener("click", () => {
  $("theta").value = "";
  $("k").value = "";
  return loadTimeline().catch(reportError);
});
$("xaiRun").addEventListener("change", () => {
  if ($("xaiRun").value) $("showHeat").checked = true;
  syncHeatToggle();
  updateIds();
  return showFrame().catch(reportError);
});
$("detRun").addEventListener("change", () => { updateIds(); return showFrame().catch(reportError); });
for (const id of ["showGrid", "showHeat"]) {
  $(id).addEventListener("change", () => { syncHeatToggle(); return showFrame().catch(reportError); });
}
$("heatOpacity").addEventListener("input", () => { $("heat").style.opacity = String(Number($("heatOpacity").value) / 100); });
$("fModel").addEventListener("click", (ev) => {
  const b = ev.target && ev.target.closest ? ev.target.closest("[data-copy]") : null;
  if (!b || !navigator.clipboard) return;
  navigator.clipboard.writeText(b.getAttribute("data-copy")).then(() => {
    b.textContent = "Copied";
    setTimeout(() => { b.textContent = "Copy ID"; }, 1400);
  }).catch(() => {});
});
$("split").addEventListener("change", () => loadFires().catch(reportError));
$("frame").addEventListener("load", () => {
  const e = $("stageEmpty");
  if (e) e.hidden = true;
});
$("frame").addEventListener("error", () => reportError("Processed frame is missing or unreadable. Only some sequences are on this computer; pick another sequence."));
$("heat").addEventListener("error", () => {
  $("heat").style.display = "none";
  reportError("Heatmap is missing or unreadable.");
});
window.addEventListener("resize", () => state.timeline && drawTimeline());

// Space plays or stops; arrow keys step frames, unless a form control has focus.
if (document.addEventListener) {
  document.addEventListener("keydown", (ev) => {
    const tag = ev.target && ev.target.tagName;
    if (["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(tag) || ev.metaKey || ev.ctrlKey || ev.altKey) return;
    if (ev.key === " ") { ev.preventDefault(); $("play").click(); }
    else if (ev.key === "ArrowLeft") { ev.preventDefault(); moveTo(state.idx - 1); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); moveTo(state.idx + 1); }
  });
}

(async () => {
  try {
    state.grid = await getJSON("/api/grid");
    await loadRuns();
    await loadFires();
  } catch (e) {
    reportError(e);
  }
})();

// ---------- alarm sound ----------
// Plays a short 6-second tone the first time a fire's alarm is shown in this page.
// Browsers only allow sound after a click on the page, so the first click on the toggle or
// the test button (or any earlier click) unlocks it.
const ALARM_SECONDS = 6;
let alarmSoundOn = true, alarmSoundKey = null, alarmCtx = null, alarmOsc = null;

function unlockAlarmSound() {
  // Creating or resuming the audio context inside a click makes later automatic sound allowed.
  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    if (!alarmCtx) alarmCtx = new AC();
    if (alarmCtx.state === "suspended") alarmCtx.resume();
  } catch (e) { /* unavailable */ }
}

function stopAlarmSound() {
  try { if (alarmOsc) alarmOsc.stop(); } catch (e) { /* already stopped */ }
  alarmOsc = null;
}

function playAlarmSound() {
  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    if (!alarmCtx) alarmCtx = new AC();
    if (alarmCtx.state === "suspended") alarmCtx.resume();
    stopAlarmSound();
    const osc = alarmCtx.createOscillator(), gain = alarmCtx.createGain();
    osc.type = "square";
    gain.gain.value = 0.05;
    osc.connect(gain);
    gain.connect(alarmCtx.destination);
    const t0 = alarmCtx.currentTime;
    for (let s = 0; s < ALARM_SECONDS; s += 0.5) {
      osc.frequency.setValueAtTime(Math.floor(s) % 2 === 0 ? 880 : 660, t0 + s);
    }
    osc.start(t0);
    osc.stop(t0 + ALARM_SECONDS);
    alarmOsc = osc;
    osc.onended = () => { if (alarmOsc === osc) alarmOsc = null; };
  } catch (e) {
    /* audio blocked or unavailable: the rest of the page still works */
  }
}

function maybeSoundAlarm(kind, fire, run) {
  if (kind !== "alarm") return;
  const key = `${fire}|${run}`;
  if (!alarmSoundOn || alarmSoundKey === key) return;
  alarmSoundKey = key;
  playAlarmSound();
}

$("soundToggle").addEventListener("click", () => {
  alarmSoundOn = !alarmSoundOn;
  if (alarmSoundOn) unlockAlarmSound(); else stopAlarmSound();
  $("soundToggle").textContent = `Sound ${alarmSoundOn ? "on" : "off"}`;
  $("soundToggle").setAttribute("aria-label", `Alarm sound: ${alarmSoundOn ? "on" : "off"}`);
  $("soundToggle").setAttribute("aria-pressed", String(alarmSoundOn));
});

$("soundTest").addEventListener("click", () => { unlockAlarmSound(); playAlarmSound(); });
