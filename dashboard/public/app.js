// Gait devices dashboard: status, walks and safe actions for every Pi.
//
// Reads what firestore.rules allow a signed-in staff account to read, and asks
// a device to do something by creating a command document. The device runs
// it (edge/gaitedge/remote.py) and writes back the outcome, which appears
// under "Recent actions". Nothing here holds a secret.
import { initializeApp } from "https://www.gstatic.com/firebasejs/10.12.2/firebase-app.js";
import {
  getAuth, onAuthStateChanged, signInWithEmailAndPassword, signOut, sendPasswordResetEmail,
} from "https://www.gstatic.com/firebasejs/10.12.2/firebase-auth.js";
import {
  getFirestore, collection, doc, getDoc, onSnapshot, query, orderBy, limit, addDoc,
  serverTimestamp,
} from "https://www.gstatic.com/firebasejs/10.12.2/firebase-firestore.js";
import { firebaseConfig, OFFLINE_AFTER_S } from "./firebase-config.js";

const app = initializeApp(firebaseConfig);
const auth = getAuth(app);
const db = getFirestore(app);

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const state = {
  user: null, devices: {}, deviceId: null, walks: [], commands: [], walkId: null,
  unsub: { devices: null, walks: null, commands: null },
};

// ---------------------------------------------------------------- helpers
function toDate(v) {
  if (!v) return null;
  if (typeof v.toDate === "function") return v.toDate();
  const d = new Date(String(v).replace(/([+-]\d\d)(\d\d)$/, "$1:$2"));
  return isNaN(d) ? null : d;
}
function when(v) {
  const d = toDate(v);
  if (!d) return "";
  const today = new Date().toDateString() === d.toDateString();
  return (today ? "" : d.toLocaleDateString([], { day: "numeric", month: "short" }) + " ") +
    d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}
function ago(v) {
  const d = toDate(v);
  if (!d) return "never";
  const s = Math.max(0, (Date.now() - d.getTime()) / 1000);
  if (s < 90) return `${Math.round(s)} s ago`;
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 172800) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}
function dur(s) {
  if (s == null) return "";
  s = Math.round(s);
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
}
const num = (v, d = 1, unit = "") => (v == null ? "–" : (+v).toFixed(d) + unit);
const pill = (cls, text) => `<span class="pill ${esc(cls)}">${esc(text)}</span>`;
const tile = (k, v, s) =>
  `<div class="tile"><div class="k">${esc(k)}</div><div class="v">${v}</div>${s ? `<div class="s">${s}</div>` : ""}</div>`;
function toast(msg, bad = false) {
  const t = $("toast");
  t.textContent = msg; t.className = bad ? "bad" : ""; t.hidden = false;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => (t.hidden = true), 6000);
}
function online(device) {
  const seen = toDate(device.last_seen);
  return seen && (Date.now() - seen.getTime()) / 1000 < OFFLINE_AFTER_S;
}
// Only Cloudinary URLs are put in a <video>; anything else is ignored.
function safeVideoUrl(video) {
  const url = video && video.url;
  if (typeof url !== "string" || !url.startsWith("https://res.cloudinary.com/")) return null;
  // A replay that browsers cannot play natively is converted by Cloudinary.
  return video.browser_playable === false ? url.replace("/upload/", "/upload/vc_h264,f_mp4/") : url;
}

// ---------------------------------------------------------------- sign-in
onAuthStateChanged(auth, async (user) => {
  stopAll();
  state.user = user;
  $("signOut").hidden = !user;
  $("who").textContent = user ? user.email || user.uid : "";
  $("login").hidden = !!user; $("notStaff").hidden = true; $("app").hidden = true;
  if (!user) return;
  let staff = false;
  try { staff = (await getDoc(doc(db, "staff", user.uid))).exists(); } catch (e) { staff = false; }
  if (!staff) { $("uid").textContent = user.uid; $("notStaff").hidden = false; return; }
  $("app").hidden = false;
  watchDevices();
});

$("loginForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("loginMsg").textContent = "";
  try { await signInWithEmailAndPassword(auth, $("email").value.trim(), $("password").value); }
  catch (err) { $("loginMsg").textContent = "Sign-in failed: check the email and password."; }
});
$("reset").addEventListener("click", async () => {
  const email = $("email").value.trim();
  if (!email) { $("loginMsg").textContent = "Enter your email first."; return; }
  try { await sendPasswordResetEmail(auth, email); toast("Password reset email sent."); }
  catch (err) { $("loginMsg").textContent = "Could not send the reset email."; }
});
$("signOut").addEventListener("click", () => signOut(auth));

function stopAll() {
  for (const k of Object.keys(state.unsub)) { if (state.unsub[k]) state.unsub[k](); state.unsub[k] = null; }
  Object.assign(state, { devices: {}, deviceId: null, walks: [], commands: [], walkId: null });
  for (const id of ["devices", "device", "walkDetail", "walks", "commands"]) $(id).innerHTML = "";
  $("walksCard").hidden = true; $("commandsCard").hidden = true;
}

// ---------------------------------------------------------------- data
function watchDevices() {
  state.unsub.devices = onSnapshot(collection(db, "devices"), (snap) => {
    state.devices = {};
    snap.forEach((d) => (state.devices[d.id] = d.data()));
    const ids = Object.keys(state.devices).sort();
    if (!state.deviceId && ids.length) selectDevice(ids[0]);
    renderDevices(); renderDevice();
  }, (err) => toast(`Could not read devices: ${err.message}`, true));
}

function selectDevice(id) {
  if (state.unsub.walks) state.unsub.walks();
  if (state.unsub.commands) state.unsub.commands();
  Object.assign(state, { deviceId: id, walks: [], commands: [], walkId: null });
  $("walkDetail").innerHTML = "";
  state.unsub.walks = onSnapshot(
    query(collection(db, "devices", id, "walks"), orderBy("created_at", "desc"), limit(200)),
    (snap) => {
      state.walks = snap.docs.map((d) => ({ _id: d.id, ...d.data() }));
      renderWalks();
      if (state.walkId) renderWalkDetail();
    }, (err) => toast(`Could not read walks: ${err.message}`, true));
  state.unsub.commands = onSnapshot(
    query(collection(db, "devices", id, "commands"), orderBy("created_at", "desc"), limit(25)),
    (snap) => {
      state.commands = snap.docs.map((d) => ({ _id: d.id, ...d.data() }));
      renderCommands(); renderWalks();
    }, (err) => toast(`Could not read actions: ${err.message}`, true));
  renderDevices(); renderDevice();
}

async function command(action, extra = {}) {
  if (!state.deviceId) return;
  const data = {
    action, status: "pending", created_at: serverTimestamp(), created_by: state.user.uid, ...extra,
  };
  if (state.user.email) data.created_by_email = state.user.email;
  try {
    await addDoc(collection(db, "devices", state.deviceId, "commands"), data);
    const device = state.devices[state.deviceId] || {};
    toast(online(device) ? "Sent. The device picks it up within about 15 seconds."
      : "Sent, but the device looks offline: it will run when it reconnects (restart, pause and logs expire after 15 minutes).");
  } catch (err) { toast(`Not sent: ${err.message}`, true); }
}

// ---------------------------------------------------------------- devices
function renderDevices() {
  const ids = Object.keys(state.devices).sort();
  $("devices").innerHTML = ids.length ? ids.map((id) => {
    const d = state.devices[id], h = d.health || {}, on = online(d);
    return `<div class="devcard ${id === state.deviceId ? "sel" : ""}" data-id="${esc(id)}">
      <div class="row"><span class="name">${esc(d.site || id)}</span>
        ${on ? pill(h.status || "", h.status || "?") : pill("offline", "offline")}</div>
      <div class="muted">${esc(id)} · seen ${esc(ago(d.last_seen))}</div>
      <div class="muted">${esc((d.recording && d.recording.now) || "")}</div></div>`;
  }).join("") : `<div class="card muted">No device has reported yet. Turn on <code>cloud.enabled</code> on a Pi and run <code>gaitedge cloud-check</code>.</div>`;
  $("devices").querySelectorAll(".devcard").forEach((el) => (el.onclick = () => selectDevice(el.dataset.id)));
}

function renderDevice() {
  const id = state.deviceId, d = id && state.devices[id];
  $("walksCard").hidden = !d; $("commandsCard").hidden = !d;
  if (!d) { $("device").innerHTML = ""; return; }
  const h = d.health || {}, q = d.queue || {}, r = d.recording || {}, on = online(d);
  const issues = h.issues || [];
  const paused = !!(r.paused || h.recording_paused);
  const cloud = h.cloud || {};
  $("device").innerHTML = `<section class="card">
    <div class="row"><h2>${esc(d.site || id)}</h2>
      ${on ? pill(h.status || "", "health " + (h.status || "?")) : pill("offline", "offline")}
      <span class="muted">${esc(id)} · version ${esc(d.version || "?")} · last report ${esc(ago(d.last_seen))}</span></div>
    ${!on ? `<p class="muted">No report for over ${Math.round(OFFLINE_AFTER_S / 60)} minutes: the Pi may be off, offline, or its service stopped. Actions you send now run when it reconnects.</p>` : ""}
    <div class="tiles">
      ${tile("Recording", esc(r.now || "–"), esc(r.detail || ""))}
      ${tile("Waiting", (q.pending || 0) + (q.processing || 0), `${q.processing ? "analysing now" : "to analyse"}`)}
      ${tile("To upload", q.upload || 0, `${q.failed || 0} failed · ${q.done || 0} done`)}
      ${tile("Disk", `${num(d.disk_free_gb, 1)} GB free`, `${num(d.disk_used_gb, 1)} GB of walks`)}
      ${tile("CPU", d.cpu_temp_c != null ? `${num(d.cpu_temp_c, 0)} °C` : "–", d.cpu_temp_c > 80 ? "hot: throttling likely" : "temperature")}
      ${tile("Last walk", esc(ago(h.last_walk_at)), `motion ${esc(ago(h.last_motion_at))}`)}
      ${tile("Camera", h.camera && h.camera.actual_fps ? `${num(h.camera.actual_fps, 0)} fps` : "–",
        h.camera ? `${esc(h.camera.width)}×${esc(h.camera.height)}, set to ${esc(h.camera.configured_fps)} fps` : "")}
      ${tile("Cloud", cloud.pending_deletions ? `${cloud.pending_deletions} deleting` : "in sync", esc(cloud.error || ""))}
    </div>
    ${issues.length ? `<ul class="issues">${issues.map((i) => `<li class="${esc(i.severity)}">${esc(i.message)}</li>`).join("")}</ul>` : ""}
    <div class="actions">
      ${paused ? `<button class="btn primary" data-act="resume_recording">Resume recording</button>`
               : `<button class="btn" data-act="pause_recording">Pause recording</button>`}
      <button class="btn" data-act="refresh_status">Refresh status</button>
      <button class="btn" data-act="get_logs">Get recent logs</button>
      <button class="btn" data-act="retry_uploads">Retry uploads now</button>
      <button class="btn" data-act="sync_existing">Send older walks</button>
      <button class="btn" data-act="restart_service">Restart service</button>
      <button class="btn danger" data-act="clear_walks">Clear all walks…</button>
    </div></section>`;
  $("device").querySelectorAll("[data-act]").forEach((b) => (b.onclick = () => deviceAction(b.dataset.act)));
}

function deviceAction(action) {
  const name = state.devices[state.deviceId]?.site || state.deviceId;
  if (action === "restart_service" &&
      !confirm(`Restart the service on ${name}? A walk being recorded is saved first; it is back in about 30 seconds.`)) return;
  if (action === "clear_walks") {
    const typed = prompt(`Delete ALL walks of ${name}: on the device, the records here, and the videos in Cloudinary?\n` +
      "Walks being recorded or analysed right now are kept. Calibration and settings are kept.\n\n" +
      "This cannot be undone. Type CLEAR to confirm.");
    if (typed === null) return;
    if (typed.trim().toUpperCase() !== "CLEAR") { toast("Not cleared: type CLEAR to confirm.", true); return; }
  }
  command(action);
}

// ---------------------------------------------------------------- walks
function deletingIds() {
  const ids = new Set();
  let all = false;
  for (const c of state.commands) {
    if (!["pending", "running"].includes(c.status)) continue;
    if (c.action === "delete_walk") ids.add(c.walk_id);
    if (c.action === "delete_walks" && Array.isArray(c.walk_ids)) c.walk_ids.forEach((id) => ids.add(id));
    if (c.action === "clear_walks") all = true;
  }
  return { ids, all };
}

function renderWalks() {
  const del = deletingIds();
  $("walkCount").textContent = state.walks.length ? `${state.walks.length} shown, newest first` : "";
  $("noWalks").hidden = state.walks.length > 0;
  $("walks").innerHTML = state.walks.map((w) => {
    const s = w.summary || {}, m = w.metrics || {};
    const deleting = del.all || del.ids.has(w._id);
    return `<tr data-id="${esc(w._id)}" class="${w._id === state.walkId ? "sel" : ""} ${deleting ? "deleting" : ""}">
      <td style="white-space:nowrap">${esc(when(w.created_at))}</td>
      <td>${deleting ? pill("pending", "deleting") : pill(s.tone || "", s.tone || "?")} ${esc(s.headline || "")}</td>
      <td class="num">${m.gait_speed_mps != null ? num(m.gait_speed_mps, 2, " m/s") : ""}</td>
      <td class="num">${m.cadence_spm != null ? num(m.cadence_spm, 0) : ""}</td>
      <td class="num">${s.quality_score != null ? num(s.quality_score, 2) : ""}</td>
      <td class="num">${s.strides_valid ?? ""}</td>
      <td class="num">${esc(dur(w.duration_s))}</td>
      <td>${safeVideoUrl(w.video) ? "▶" : ""}</td></tr>`;
  }).join("");
  $("walks").querySelectorAll("tr").forEach((tr) => (tr.onclick = () => selectWalk(tr.dataset.id)));
}

function selectWalk(id) {
  state.walkId = id;
  renderWalks(); renderWalkDetail();
  $("walkDetail").scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderWalkDetail() {
  const w = state.walks.find((x) => x._id === state.walkId);
  if (!w) {
    $("walkDetail").innerHTML = state.walkId
      ? `<section class="card muted">This walk is no longer stored. <button class="btn close" id="closeWalk">close</button></section>` : "";
    const c = $("closeWalk"); if (c) c.onclick = closeWalk;
    return;
  }
  const s = w.summary || {}, m = w.metrics || {}, g = w.geometry || {}, z = w.walk_zone || {};
  const url = safeVideoUrl(w.video);
  const deleting = deletingIds();
  const pendingDelete = deleting.all || deleting.ids.has(w._id);
  let h = `<section class="card"><button class="btn close" id="closeWalk">close</button>
    <h2>${esc(when(w.created_at))} ${pill(s.tone || "", s.tone || "?")}</h2>
    <p><b>${esc(s.headline || "")}</b></p><p class="muted">${esc(s.detail || "")}</p>`;
  if (Array.isArray(w.cards) && w.cards.length) {
    h += `<h3>Measures</h3><div class="metrics">` + w.cards.map((c) => `<div class="metric ${esc(c.status)}">
      <div class="n">${esc(c.name)}</div><div class="val">${c.value ? esc(c.value) : '<span class="muted">not measured</span>'}</div>
      <div class="note">${esc(c.note || "")}</div></div>`).join("") + `</div>`;
  }
  h += `<div class="grid2" style="margin-top:1rem"><div>`;
  h += url ? `<video controls preload="metadata" src="${esc(url)}"></video>`
           : `<p class="muted">No replay video for this walk.</p>`;
  const feedback = w.recording_feedback || [];
  if (feedback.length) {
    h += `<h3>Recording feedback</h3>` + feedback.map((f) => `<div class="fb ${esc(f.severity)}">
      <b>${esc(f.title)}</b> <span class="muted">· ${esc(f.severity)}</span>
      <div class="d">${esc(f.detail)}</div>${f.fix ? `<div class="d"><b>Fix:</b> ${esc(f.fix)}</div>` : ""}</div>`).join("");
  }
  const flags = w.flags || [];
  if (flags.length) {
    h += `<h3>Flags</h3>` + flags.map((f) => `<div class="fb ${esc(f.severity)}">
      <b>${esc(f.code)}</b> <span class="muted">· ${esc(f.severity)}</span><div class="d">${esc(f.message)}</div></div>`).join("");
  }
  const missing = Object.entries(w.unavailable || {});
  if (missing.length) {
    h += `<h3>Why some measures are missing</h3><dl>` +
      missing.map(([k, v]) => `<dt>${esc(k.replace(/_/g, " "))}</dt><dd class="muted">${esc(v)}</dd>`).join("") + `</dl>`;
  }
  h += `</div><div><h3 style="margin-top:0">Details</h3><dl>`;
  const facts = [
    ["Length", dur(w.duration_s)], ["Trigger", w.trigger],
    ["View", s.view], ["Quality", s.quality_score != null ? num(s.quality_score, 2) + (s.low_confidence ? " (low confidence)" : "") : ""],
    ["Strides", m.n_strides_valid != null ? `${m.n_strides_valid} valid of ${m.n_strides_total}` : ""],
    ["Speed", m.gait_speed_mps != null ? num(m.gait_speed_mps, 2, " m/s") : ""],
    ["Cadence", m.cadence_spm != null ? num(m.cadence_spm, 0, " steps/min") : ""],
    ["Speed from", g.speed_from], ["Lens correction", g.lens ? "applied" : g.speed_from ? "none" : ""],
    ["Walk zone", z.enabled ? `${z.included_strides} strides inside, ${z.excluded_strides} outside` : ""],
    ["Baseline", s.baseline_eligible === false ? `not used: ${s.baseline_ineligible_reason || ""}` : ""],
    ["Analysis time", dur(w.analysis_s)], ["Algorithm", w.algo_version], ["Walk id", w._id],
  ].filter(([, v]) => v !== "" && v != null);
  h += facts.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("") + `</dl>`;
  if (Array.isArray(w.notes) && w.notes.length) {
    h += `<details style="margin-top:.8rem"><summary class="muted">Analysis notes (${w.notes.length})</summary><ul>` +
      w.notes.map((n) => `<li class="muted">${esc(n)}</li>`).join("") + `</ul></details>`;
  }
  h += `<div class="actions">${pendingDelete ? pill("pending", "deletion requested")
    : `<button class="btn danger" id="deleteWalk">Delete this walk…</button>`}</div>`;
  h += `</div></div></section>`;
  $("walkDetail").innerHTML = h;
  $("closeWalk").onclick = closeWalk;
  const del = $("deleteWalk");
  if (del) del.onclick = () => {
    if (!confirm("Delete this walk everywhere: the device's copy, this record, and the video in Cloudinary?\n\nThis cannot be undone.")) return;
    command("delete_walk", { walk_id: w._id });
  };
}

function closeWalk() { state.walkId = null; $("walkDetail").innerHTML = ""; renderWalks(); }

// ---------------------------------------------------------------- actions log
const ACTION_NAMES = {
  refresh_status: "Refresh status", get_logs: "Get logs", pause_recording: "Pause recording",
  resume_recording: "Resume recording", restart_service: "Restart service", retry_uploads: "Retry uploads",
  sync_existing: "Send older walks", delete_walk: "Delete walk", delete_walks: "Delete walks",
  clear_walks: "Clear all walks",
};

function renderCommands() {
  $("commands").innerHTML = state.commands.map((c) => `<tr>
    <td style="white-space:nowrap">${esc(when(c.created_at))}</td>
    <td>${esc(ACTION_NAMES[c.action] || c.action)}${c.walk_id ? `<div class="muted" style="font-size:.78rem">${esc(c.walk_id)}</div>` : ""}${Array.isArray(c.walk_ids) ? `<div class="muted" style="font-size:.78rem">${c.walk_ids.length} walk(s)</div>` : ""}</td>
    <td class="muted">${esc(c.created_by_email || "")}</td>
    <td>${pill(c.status, c.status)}</td>
    <td>${esc(c.result || "")}${c.output ? `<details><summary class="muted">show</summary><pre>${esc(c.output)}</pre></details>` : ""}</td>
  </tr>`).join("") || `<tr><td colspan="5" class="muted">No actions yet.</td></tr>`;
}

// Keep "seen x min ago" and offline states current between updates.
setInterval(() => { if (state.user && !$("app").hidden) { renderDevices(); renderDevice(); } }, 30000);
