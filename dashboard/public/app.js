// CadenceCare dashboard: people first, then walks and device administration.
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
  getFirestore, collection, collectionGroup, doc, getDoc, onSnapshot, query, where,
  orderBy, limit, addDoc, updateDoc, serverTimestamp,
} from "https://www.gstatic.com/firebasejs/10.12.2/firebase-firestore.js";
import { firebaseConfig, OFFLINE_AFTER_S } from "./firebase-config.js";

const app = initializeApp(firebaseConfig);
const auth = getAuth(app);
const db = getFirestore(app);

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const state = {
  user: null, view: "people", devices: {}, deviceId: null, walks: [], commands: [],
  walkId: null, pendingWalkId: null, people: [], personId: null, personWalks: [],
  peopleSearch: "", peopleFilter: "all", walksSearch: "", staffName: "", peopleError: "", personFormDirty: false,
  personWalksLoaded: false, personWalksError: "",
  unsub: { devices: null, walks: null, commands: null, people: null, personWalks: null },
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

const asNumber = (v) => (v == null || v === "" || isNaN(+v) ? null : +v);
const signed = (v, d, unit = "") => {
  const n = asNumber(v);
  return n == null ? "–" : `${n > 0 ? "+" : ""}${n.toFixed(d)}${unit}`;
};
const baselineFormed = (p) =>
  ["formed", "complete", "completed", "ready"].includes(String(p?.baseline?.status || "").toLowerCase());
const personName = (p) => (p?.display_name || "").trim() ||
  `Unnamed group ${p?._unnamedNo || ""}`.trim();
const personStatus = (p) => ((p?.display_name || "").trim() ? "named" : "unnamed");
function notSeenRecently(p) {
  const seen = toDate(p?.last_usable_walk_at || p?.last_seen_at);
  return !seen || Date.now() - seen.getTime() > 7 * 86400000;
}
function baselineProgress(p) {
  const b = p?.baseline || {};
  const days = b.contributing_days ?? b.distinct_days ?? 0;
  const reqDays = b.required_days ?? 3;
  return { days, reqDays, strides: b.total_strides ?? 0,
    reqStridesPerDay: b.required_strides_per_day ?? 6,
    pct: Math.min(100, Math.round(100 * (reqDays ? days / reqDays : 1))) };
}
function personAttention(p) {
  const b = baselineProgress(p), r = p.recent || {};
  const unnamed = personStatus(p) === "unnamed";
  if (notSeenRecently(p) && p.last_usable_walk_at) {
    return { priority: 1, label: "Not seen recently", tone: "warning",
      why: `No usable walk since ${when(p.last_usable_walk_at)}. Check resident, hallway, or device.${unnamed ? " Name also needed." : ""}` };
  }
  if (unnamed) {
    return { priority: 2, label: "Name needed", tone: "warning",
      why: "Name on the hallway device while face pictures are visible." };
  }
  if (!baselineFormed(p)) {
    return { priority: 3, label: "Baseline forming", tone: "watch",
      why: `Keep collecting: ${b.days} of ${b.reqDays} good days. A good day pools ${b.reqStridesPerDay} strides across walks.` };
  }
  if (r.speed_mps_median == null && r.cadence_spm_median == null) {
    return { priority: 4, label: "Collecting recent walks", tone: "watch",
      why: `Baseline formed. Recent window has ${r.contributing_days ?? r.distinct_days ?? 0} of ${r.required_days ?? 3} good days.` };
  }
  return { priority: 5, label: "No action", tone: "ok",
    why: "Baseline formed and recent walks are available. Open trend only if staff have a concern." };
}
function walkState(w) {
  const s = w?.summary || {};
  if (w?.interrupted === true || s.interrupted === true) return "interrupted";
  if (w?.provisional === true || s.provisional === true) return "provisional";
  if (w?.baseline_eligible === true || s.baseline_eligible === true) return "eligible";
  if (w?.baseline_eligible === false || s.baseline_eligible === false) return "not eligible";
  return "unknown";
}
function walkResult(w) {
  const s = w?.summary || {}, m = w?.metrics || {};
  const measured = asNumber(m.gait_speed_mps) != null || asNumber(m.cadence_spm) != null;
  if (walkState(w) === "interrupted") {
    return { tone: "watch", headline: "Interrupted walk; not counted toward baseline" };
  }
  if (walkState(w) === "provisional" && measured) {
    return { tone: "watch",
      headline: "Short walk measured; more strides needed to count toward baseline" };
  }
  return { tone: s.tone || "", headline: s.headline || "" };
}
function personForWalk(w) {
  const id = w?.person_group_id || w?.person_id;
  return id ? state.people.find((p) => p.person_group_id === id || p._id === id) : null;
}
function effectivePersonWalks() {
  // Collection-group query is authoritative across devices. Device walks
  // already loaded for Walks view are a same-device fallback while that
  // query loads or if it fails, so a known grouped walk never vanishes.
  const byKey = new Map();
  for (const w of state.walks) {
    if ((w.person_group_id || w.person_id) === state.personId) {
      byKey.set(`${w.device_id || state.deviceId || ""}/${w._id}`, w);
    }
  }
  for (const w of state.personWalks) {
    byKey.set(`${w.device_id || ""}/${w._id}`, w);
  }
  return [...byKey.values()].sort((a, b) =>
    (toDate(b.created_at)?.getTime() || 0) - (toDate(a.created_at)?.getTime() || 0));
}

// ---------------------------------------------------------------- sign-in
onAuthStateChanged(auth, async (user) => {
  stopAll();
  state.user = user;
  $("signOut").hidden = !user;
  state.staffName = "";
  $("who").textContent = user ? user.displayName || user.email || user.uid : "";
  $("login").hidden = !!user; $("notStaff").hidden = true; $("app").hidden = true;
  if (!user) return;
  let staffDoc = null;
  try { staffDoc = await getDoc(doc(db, "staff", user.uid)); } catch (e) { staffDoc = null; }
  if (!staffDoc?.exists()) { $("uid").textContent = user.uid; $("notStaff").hidden = false; return; }
  const staffData = staffDoc.data() || {};
  state.staffName = String(staffData.display_name || staffData.name || "").trim();
  $("who").textContent = state.staffName || user.displayName || user.email || user.uid;
  $("app").hidden = false;
  applyHashRoute();
  watchDevices();
  watchPeople();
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
  Object.assign(state, { devices: {}, deviceId: null, walks: [], commands: [], walkId: null,
    pendingWalkId: null, people: [], personId: null, personWalks: [], peopleError: "",
    personFormDirty: false, personWalksLoaded: false, personWalksError: "" });
  for (const id of ["devices", "device", "walkDetail", "walks", "commands",
                    "peopleSummary", "peopleList", "personDetail"]) $(id).innerHTML = "";
  $("walksCard").hidden = true; $("commandsCard").hidden = true;
}

// ---------------------------------------------------------------- routing
function setView(view, updateHash = true) {
  if (!["people", "walks", "devices"].includes(view)) view = "people";
  state.view = view;
  $("peopleView").hidden = view !== "people";
  $("walksView").hidden = view !== "walks";
  $("devicesView").hidden = view !== "devices";
  document.querySelectorAll(".navbtn").forEach((b) => {
    const active = b.dataset.view === view;
    b.classList.toggle("primary", active);
    b.setAttribute("aria-current", active ? "page" : "false");
  });
  if (updateHash) {
    const hash = view === "people" && state.personId
      ? `#people/${encodeURIComponent(state.personId)}` : `#${view}`;
    if (location.hash !== hash) history.pushState(null, "", hash);
  }
}
function applyHashRoute() {
  const parts = location.hash.replace(/^#/, "").split("/").filter(Boolean);
  if (parts[0] === "people" && parts[1]) {
    const id = decodeURIComponent(parts.slice(1).join("/"));
    setView("people", false);
    if (state.personId !== id) selectPerson(id, false);
  } else if (parts[0] === "walks" || parts[0] === "devices") {
    setView(parts[0], false);
  } else {
    setView("people", false);
  }
}
document.querySelectorAll(".navbtn").forEach((b) =>
  b.addEventListener("click", () => setView(b.dataset.view)));
window.addEventListener("hashchange", () => { if (state.user) applyHashRoute(); });
$("peopleSearch").addEventListener("input", (e) => {
  state.peopleSearch = e.target.value.trim().toLowerCase(); renderPeople();
});
$("peopleFilter").addEventListener("change", (e) => {
  state.peopleFilter = e.target.value; renderPeople();
});
$("walksSearch").addEventListener("input", (e) => {
  state.walksSearch = e.target.value.trim().toLowerCase(); renderWalks();
});
$("walkDevice").addEventListener("change", (e) => selectDevice(e.target.value));
$("deleteUngrouped").addEventListener("click", deleteUngroupedWalks);

// ---------------------------------------------------------------- data
function watchDevices() {
  state.unsub.devices = onSnapshot(collection(db, "devices"), (snap) => {
    state.devices = {};
    snap.forEach((d) => (state.devices[d.id] = d.data()));
    const ids = Object.keys(state.devices).sort();
    if (!state.deviceId && ids.length) selectDevice(ids[0]);
    renderDevices(); renderDevice(); renderPeopleSummary(); renderWalkDeviceOptions();
  }, (err) => toast(`Could not read devices: ${err.message}`, true));
}

function watchPeople() {
  state.unsub.people = onSnapshot(collectionGroup(db, "people"), (snap) => {
    state.peopleError = "";
    state.people = snap.docs.map((d) => ({
      _id: d.id,
      _facilityId: d.ref.parent.parent?.id || d.data().facility_id || "",
      ...d.data(),
    }));
    state.people.forEach((p) => { p.person_group_id = p.person_group_id || p._id; });
    const unnamed = state.people
      .filter((p) => !(p.display_name || "").trim())
      .sort((a, b) => (toDate(a.first_seen_at)?.getTime() || 0) -
                      (toDate(b.first_seen_at)?.getTime() || 0) ||
        a.person_group_id.localeCompare(b.person_group_id));
    unnamed.forEach((p, i) => (p._unnamedNo = i + 1));
    state.people.sort((a, b) =>
      personName(a).localeCompare(personName(b), undefined, { numeric: true }));
    renderPeople();
    renderWalks();
    if (state.personId) renderPersonDetail();
  }, (err) => {
    state.peopleError = err.message;
    renderPeople();
    toast(`Could not read people: ${err.message}`, true);
  });
}

function selectPerson(id, updateHash = true) {
  if (state.unsub.personWalks) state.unsub.personWalks();
  Object.assign(state, { personId: id, personWalks: [], personFormDirty: false,
    personWalksLoaded: false, personWalksError: "" });
  setView("people", updateHash);
  renderPeople();
  renderPersonDetail();
  if (!id) return;
  state.unsub.personWalks = onSnapshot(
    query(collectionGroup(db, "walks"), where("person_group_id", "==", id), limit(200)),
    (snap) => {
      state.personWalks = snap.docs.map((d) => ({ _id: d.id, ...d.data() }))
        .sort((a, b) => (toDate(b.created_at)?.getTime() || 0) -
                        (toDate(a.created_at)?.getTime() || 0));
      state.personWalksLoaded = true;
      state.personWalksError = "";
      renderPersonDetail();
    }, (err) => {
      state.personWalksLoaded = true;
      state.personWalksError = err.message;
      renderPersonDetail();
      toast(`Could not read this person's walks: ${err.message}`, true);
    });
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
      if (state.personId) renderPersonDetail();
      if (state.pendingWalkId && state.walks.some((w) => w._id === state.pendingWalkId)) {
        const pending = state.pendingWalkId;
        state.pendingWalkId = null;
        selectWalk(pending);
      } else if (state.walkId) renderWalkDetail();
    }, (err) => toast(`Could not read walks: ${err.message}`, true));
  state.unsub.commands = onSnapshot(
    query(collection(db, "devices", id, "commands"), orderBy("created_at", "desc"), limit(25)),
    (snap) => {
      state.commands = snap.docs.map((d) => ({ _id: d.id, ...d.data() }));
      renderCommands(); renderWalks();
    }, (err) => toast(`Could not read actions: ${err.message}`, true));
  renderDevices(); renderDevice(); renderWalkDeviceOptions();
}

function renderWalkDeviceOptions() {
  const select = $("walkDevice");
  const ids = Object.keys(state.devices).sort();
  select.innerHTML = ids.map((id) =>
    `<option value="${esc(id)}" ${id === state.deviceId ? "selected" : ""}>${esc(state.devices[id].site || id)}</option>`).join("");
  select.disabled = !ids.length;
}

async function command(action, extra = {}) {
  if (!state.deviceId) return;
  const data = {
    action, status: "pending", created_at: serverTimestamp(), created_by: state.user.uid, ...extra,
  };
  if (state.user.email) data.created_by_email = state.user.email;
  if (state.staffName) data.created_by_name = state.staffName;
  try {
    await addDoc(collection(db, "devices", state.deviceId, "commands"), data);
    const device = state.devices[state.deviceId] || {};
    toast(online(device) ? "Sent. The device picks it up within about 15 seconds."
      : "Sent, but the device looks offline: it will run when it reconnects (restart, pause and logs expire after 15 minutes).");
  } catch (err) { toast(`Not sent: ${err.message}`, true); }
}

// ---------------------------------------------------------------- people
function renderPeopleSummary() {
  const people = state.people;
  const onlineCount = Object.values(state.devices).filter(online).length;
  const queueTile = (filter, label, value, sub) =>
    `<button class="tile queue-tile" type="button" data-people-filter="${filter}">
      <span class="k">${esc(label)}</span><span class="v">${esc(value)}</span>
      <span class="s">${esc(sub)}</span></button>`;
  $("peopleSummary").innerHTML = [
    queueTile("attention", "Needs attention",
      people.filter((p) => personAttention(p).priority <= 2).length,
      "not seen or name needed"),
    queueTile("stale", "Not seen recently",
      people.filter((p) => personAttention(p).priority === 1).length,
      "no usable walk in 7 days"),
    queueTile("unnamed", "Unnamed",
      people.filter((p) => personStatus(p) === "unnamed").length,
      "name on hallway device"),
    queueTile("forming", "Baseline forming",
      people.filter((p) => !baselineFormed(p)).length,
      "keep collecting walks"),
    queueTile("all", "Devices online",
      `${onlineCount} / ${Object.keys(state.devices).length}`,
      "hallway units reporting"),
  ].join("");
  $("peopleSummary").querySelectorAll("[data-people-filter]").forEach((b) => {
    b.onclick = () => {
      state.peopleFilter = b.dataset.peopleFilter;
      $("peopleFilter").value = state.peopleFilter;
      renderPeople();
    };
  });
}

function filteredPeople() {
  return state.people.filter((p) => {
    if (state.peopleFilter === "attention" && personAttention(p).priority > 2) return false;
    if (state.peopleFilter === "noaction" && personAttention(p).priority !== 5) return false;
    if (state.peopleFilter === "unnamed" && personStatus(p) !== "unnamed") return false;
    if (state.peopleFilter === "forming" && baselineFormed(p)) return false;
    if (state.peopleFilter === "formed" && !baselineFormed(p)) return false;
    if (state.peopleFilter === "stale" && !notSeenRecently(p)) return false;
    if (!state.peopleSearch) return true;
    return [personName(p), p.room, personAttention(p).label, personAttention(p).why]
      .join(" ").toLowerCase().includes(state.peopleSearch);
  }).sort((a, b) =>
    personAttention(a).priority - personAttention(b).priority ||
    (toDate(a.last_usable_walk_at)?.getTime() || 0) -
      (toDate(b.last_usable_walk_at)?.getTime() || 0) ||
    personName(a).localeCompare(personName(b), undefined, { numeric: true }));
}

function renderPeople() {
  const detailOpen = Boolean(state.personId);
  $("peopleSummary").hidden = detailOpen;
  $("peopleCard").hidden = detailOpen;
  renderPeopleSummary();
  const people = filteredPeople();
  $("peopleCount").textContent = state.people.length
    ? `${people.length} of ${state.people.length} shown` : "";
  if (state.peopleError) {
    $("peopleList").innerHTML = `<div class="empty"><h3>People could not be loaded</h3>
      <p class="muted">${esc(state.peopleError)}</p>
      <p class="muted">Check that the updated Firestore rules have been published.</p></div>`;
    return;
  }
  if (!state.people.length) {
    $("peopleList").innerHTML = `<div class="empty"><h3>No confirmed people yet</h3>
      <p>On the hallway device, open the local <code>/people</code> page, check the faces,
      enter the person's name and room, and confirm the group. After sync, that person
      will appear here for baseline tracking.</p>
      <p class="muted">Face pictures and face data stay on the device.</p></div>`;
    return;
  }
  if (!people.length) {
    $("peopleList").innerHTML = `<p class="muted">No people match this search or filter.</p>`;
    return;
  }
  $("peopleList").innerHTML = `<div class="scroll"><table class="people-table">
    <thead><tr><th>Resident</th><th>Attention</th><th>Why</th>
      <th>Last usable walk</th><th>Walking change</th><th>Baseline</th></tr></thead>
    <tbody>${people.map((p) => {
      const b = baselineProgress(p), r = p.recent || {}, a = personAttention(p);
      const change = [
        r.speed_change_mps != null ? `Speed ${signed(r.speed_change_mps, 2, " m/s")}` : "",
        r.cadence_change_spm != null ? `Cadence ${signed(r.cadence_change_spm, 0)} steps/min` : "",
      ].filter(Boolean).join("<br>");
      return `<tr data-person="${esc(p.person_group_id)}" class="${p.person_group_id === state.personId ? "sel" : ""}">
        <td><b>${esc(personName(p))}</b>${p.room ? `<div class="muted">Room ${esc(p.room)}</div>` : ""}</td>
        <td>${pill(a.tone, a.label)}</td>
        <td>${esc(a.why)}</td>
        <td>${p.last_usable_walk_at ? `${esc(when(p.last_usable_walk_at))}<div class="muted small">${esc(ago(p.last_usable_walk_at))}</div>` : "–"}</td>
        <td>${change || "–"}${change ? `<div class="muted small">vs own baseline</div>` : ""}</td>
        <td>${baselineFormed(p) ? pill("ok", "formed") : pill("watch", "forming")}
          <div class="muted small">${b.days} of ${b.reqDays} good days</div>
          <div class="progress"><span style="width:${b.pct}%"></span></div></td></tr>`;
    }).join("")}</tbody></table></div>`;
  $("peopleList").querySelectorAll("[data-person]").forEach((row) =>
    row.onclick = () => selectPerson(row.dataset.person));
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}
function chartSvg(title, unit, walks, metric, baseline, recent, digits) {
  const byDay = new Map();
  walks.filter((w) => ["eligible", "provisional"].includes(walkState(w)) &&
                      asNumber(w.metrics?.[metric]) != null && toDate(w.created_at))
    .forEach((w) => {
      const day = String(w.created_at_local || "").slice(0, 10) ||
        toDate(w.created_at).toLocaleDateString("en-CA");
      if (!byDay.has(day)) byDay.set(day, []);
      byDay.get(day).push(w);
    });
  const points = [...byDay.entries()].sort().map(([day, dayWalks]) => {
    const values = dayWalks.map((w) => asNumber(w.metrics[metric]));
    const strides = dayWalks.reduce((n, w) => n + (w.summary?.strides_valid || 0), 0);
    const maxStrides = Math.max(...dayWalks.map((w) => w.summary?.strides_valid || 0));
    return { day, walks: dayWalks, x: new Date(`${day}T12:00:00`).getTime(),
      y: median(values), min: Math.min(...values), max: Math.max(...values),
      strides, complete: day < new Date().toLocaleDateString("en-CA"),
      contributing: day < new Date().toLocaleDateString("en-CA") &&
        strides >= 6 && (dayWalks.length >= 2 || maxStrides >= 4) };
  });
  if (!points.length) {
    const tickStep = Math.max(1, Math.ceil(points.length / 6));
  const xTicks = points.filter((_, i) => i % tickStep === 0 || i === points.length - 1)
    .map((point) => `<text x="${Math.min(W - R - 18, Math.max(L + 18, X(point.x))).toFixed(1)}"
      y="${H - 12}" text-anchor="middle">${esc(new Date(point.x).toLocaleDateString([], { day: "numeric", month: "short" }))}</text>`).join("");
  return `<div class="chartcard"><h3>${esc(title)}</h3>
      <p class="muted">No measured walks for this chart yet.</p></div>`;
  }
  const W = 640, H = 220, L = 54, R = 18, T = 18, B = 38;
  let minX = Math.min(...points.map((p) => p.x)), maxX = Math.max(...points.map((p) => p.x));
  if (minX === maxX) { minX -= 43200000; maxX += 43200000; }
  const refs = [baseline?.median, baseline?.min, baseline?.max, recent]
    .map(asNumber).filter((v) => v != null);
  let minY = Math.min(...points.map((p) => p.min), ...refs);
  let maxY = Math.max(...points.map((p) => p.max), ...refs);
  const pad = Math.max((maxY - minY) * 0.15, metric === "gait_speed_mps" ? 0.05 : 3);
  minY -= pad; maxY += pad;
  const X = (v) => L + (v - minX) / (maxX - minX) * (W - L - R);
  const Y = (v) => T + (maxY - v) / (maxY - minY) * (H - T - B);
  const band = asNumber(baseline?.min) != null && asNumber(baseline?.max) != null
    ? `<rect x="${L}" y="${Y(baseline.max)}" width="${W - L - R}"
        height="${Math.max(1, Y(baseline.min) - Y(baseline.max))}" class="chart-band"></rect>` : "";
  const baselineLine = asNumber(baseline?.median) != null
    ? `<line x1="${L}" x2="${W - R}" y1="${Y(baseline.median)}" y2="${Y(baseline.median)}" class="chart-baseline"></line>` : "";
  const recentLine = asNumber(recent) != null
    ? `<line x1="${L}" x2="${W - R}" y1="${Y(recent)}" y2="${Y(recent)}" class="chart-recent"></line>` : "";
  const dots = points.map((point) => {
    const range = point.min !== point.max
      ? `<g class="chart-range"><line x1="${X(point.x).toFixed(1)}" x2="${X(point.x).toFixed(1)}"
          y1="${Y(point.max).toFixed(1)}" y2="${Y(point.min).toFixed(1)}"></line>
          <line x1="${(X(point.x) - 7).toFixed(1)}" x2="${(X(point.x) + 7).toFixed(1)}"
          y1="${Y(point.max).toFixed(1)}" y2="${Y(point.max).toFixed(1)}"></line>
          <line x1="${(X(point.x) - 7).toFixed(1)}" x2="${(X(point.x) + 7).toFixed(1)}"
          y1="${Y(point.min).toFixed(1)}" y2="${Y(point.min).toFixed(1)}"></line></g>` : "";
    return `${range}<circle cx="${X(point.x).toFixed(1)}" cy="${Y(point.y).toFixed(1)}" r="6"
      class="${point.contributing ? "dot-eligible" : "dot-provisional"}">
      <title>${esc(point.day)}: daily median ${esc(num(point.y, digits, unit))}, ${point.walks.length} walk(s), ${point.strides} strides, range ${esc(num(point.min, digits))}-${esc(num(point.max, digits, unit))}${point.contributing ? "" : point.complete ? " (not enough pooled strides)" : " (today, still collecting)"}</title></circle>`;
  }).join("");
  const tickStep = Math.max(1, Math.ceil(points.length / 6));
  const xTicks = points.filter((_, i) => i % tickStep === 0 || i === points.length - 1)
    .map((point) => `<text x="${Math.min(W - R - 18, Math.max(L + 18, X(point.x))).toFixed(1)}"
      y="${H - 12}" text-anchor="middle">${esc(new Date(point.x).toLocaleDateString([], { day: "numeric", month: "short" }))}</text>`).join("");
  return `<div class="chartcard"><h3>${esc(title)}</h3>
    <svg class="trendchart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)} trend">
      ${band}${baselineLine}${recentLine}
      <line x1="${L}" x2="${L}" y1="${T}" y2="${H - B}" class="chart-axis"></line>
      <line x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}" class="chart-axis"></line>
      <text x="${L - 6}" y="${T + 4}" text-anchor="end">${esc(num(maxY, digits))}</text>
      <text x="${L - 6}" y="${H - B}" text-anchor="end">${esc(num(minY, digits))}</text>
      ${xTicks}
      ${dots}
    </svg>
    <div class="chartlegend muted">One dot per day: daily median · Thick line with caps: that day's range · Filled: completed good day · Hollow: today or not enough pooled strides</div></div>`;
}

function renderPersonDetail() {
  const p = state.people.find((x) => x.person_group_id === state.personId);
  if (!state.personId) { $("personDetail").innerHTML = ""; return; }
  if (!p) {
    $("personDetail").innerHTML = `<section class="card"><button class="btn" id="backPeople">Back to People</button>
      <p class="muted">Loading this person, or the group is no longer available.</p></section>`;
    $("backPeople").onclick = () => selectPerson(null);
    return;
  }
  const b = p.baseline || {}, r = p.recent || {}, progress = baselineProgress(p);
  const summary = baselineFormed(p)
    ? `Baseline formed from ${progress.days} good days. ` +
      (r.speed_mps_median != null
        ? `Recent speed is ${num(r.speed_mps_median, 2, " m/s")} (${signed(r.speed_change_mps, 2, " m/s")} from baseline), ` +
          `and recent cadence is ${num(r.cadence_spm_median, 0, " steps/min")} (${signed(r.cadence_change_spm, 0)} from baseline).`
        : `Recent change appears after ${r.required_days ?? 3} good days within ${r.window_days ?? 14} days.`)
    : `Baseline is still forming: ${progress.days} of ${progress.reqDays} good days. ` +
      `A good day pools at least ${progress.reqStridesPerDay} strides across good walks, or has one walk with at least 4 strides, and counts after that day ends.`;
  const walks = effectivePersonWalks();
  const draft = state.personFormDirty ? {
    name: $("personDisplayName")?.value, room: $("personRoom")?.value,
    open: document.querySelector(".nameform")?.open,
  } : null;
  const latest = walks[0];
  const latestLine = latest
    ? `Last walk: ${when(latest.created_at)} · ${walkState(latest)} · ` +
      `${num(latest.metrics?.gait_speed_mps, 2, " m/s")} · ${num(latest.metrics?.cadence_spm, 0, " steps/min")}`
    : state.personWalksError ? `Walks could not be loaded: ${state.personWalksError}`
    : state.personWalksLoaded ? "No synced walks yet." : "Loading walks…";
  $("personDetail").innerHTML = `<section class="card person-detail">
    <button class="btn" id="backPeople">Back to People</button>
    <div class="row" style="margin-top:.8rem"><h2>${esc(personName(p))}${p.room ? ` <span class="muted">· Room ${esc(p.room)}</span>` : ""}</h2>
      ${baselineFormed(p) ? pill("ok", "baseline formed") : pill("watch", "baseline forming")}</div>
    <p>${esc(summary)}</p>
    <p class="muted">${esc(latestLine)}</p>
    <div class="grid2 charts">
      ${chartSvg("Walking speed", " m/s", walks, "gait_speed_mps",
        { median: b.speed_mps_median, min: b.speed_mps_min, max: b.speed_mps_max },
        r.speed_mps_median, 2)}
      ${chartSvg("Cadence", " steps/min", walks, "cadence_spm",
        { median: b.cadence_spm_median, min: b.cadence_spm_min, max: b.cadence_spm_max },
        r.cadence_spm_median, 0)}
    </div>
    <details class="nameform" ${draft?.open ? "open" : ""}><summary>Edit name and room</summary>
    <form id="personNameForm">
      <div class="controls">
        <label>Name <input id="personDisplayName" maxlength="100" value="${esc(draft?.name ?? p.display_name ?? "")}" placeholder="Resident name"></label>
        <label>Room <input id="personRoom" maxlength="50" value="${esc(draft?.room ?? p.room ?? "")}" placeholder="Room"></label>
        <button class="btn primary" type="submit">Save</button>
      </div>
    </form></details>
    <h3>Walks</h3>
    ${walks.length ? `<div class="scroll"><table class="person-walks">
      <thead><tr><th>Recorded</th><th>Device</th><th>Result</th><th>Baseline</th>
        <th class="num">Speed</th><th class="num">Cadence</th><th class="num">Quality</th><th class="num">Strides</th></tr></thead>
      <tbody>${walks.map((w) => {
        const s = w.summary || {}, m = w.metrics || {}, ws = walkState(w);
        return `<tr data-walk="${esc(w._id)}" data-device="${esc(w.device_id || "")}">
          <td>${esc(when(w.created_at))}</td><td>${esc(w.device_id || "")}</td>
          <td>${pill(walkResult(w).tone, walkResult(w).tone || "?")} ${esc(walkResult(w).headline)}</td>
          <td>${pill(ws === "eligible" ? "ok" : ws === "provisional" ? "watch" : "", ws)}</td>
          <td class="num">${m.gait_speed_mps != null ? num(m.gait_speed_mps, 2, " m/s") : ""}</td>
          <td class="num">${m.cadence_spm != null ? num(m.cadence_spm, 0) : ""}</td>
          <td class="num">${s.quality_score != null ? num(s.quality_score, 2) : ""}</td>
          <td class="num">${s.strides_valid ?? m.n_strides_valid ?? ""}</td></tr>`;
      }).join("")}</tbody></table></div>`
    : `<p class="muted">${state.personWalksError ? esc(state.personWalksError)
        : state.personWalksLoaded ? "No synced walks for this person yet." : "Loading walks…"}</p>`}
  </section>`;
  $("backPeople").onclick = () => selectPerson(null);
  const form = $("personNameForm");
  form.addEventListener("input", () => (state.personFormDirty = true));
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const facilityId = p.facility_id || p._facilityId;
    if (!facilityId) { toast("This person has no facility id, so the name cannot be saved.", true); return; }
    const data = {
      display_name: $("personDisplayName").value.trim(),
      room: $("personRoom").value.trim(),
      updated_at: serverTimestamp(),
      naming_updated_at: serverTimestamp(),
      naming_source: "dashboard",
      updated_by: state.user.uid,
    };
    if (state.user.email) data.updated_by_email = state.user.email;
    if (state.staffName) data.updated_by_name = state.staffName;
    try {
      await updateDoc(doc(db, "facilities", facilityId, "people", p.person_group_id), data);
      state.personFormDirty = false;
      toast("Name and room saved.");
    } catch (err) { toast(`Not saved: ${err.message}`, true); }
  });
  $("personDetail").querySelectorAll("[data-walk]").forEach((row) => {
    row.onclick = () => {
      const deviceId = row.dataset.device;
      if (!deviceId || !state.devices[deviceId]) {
        toast("That walk's device is not available in the Walks view.", true);
        return;
      }
      state.pendingWalkId = row.dataset.walk;
      setView("walks");
      if (state.deviceId === deviceId && state.walks.some((w) => w._id === row.dataset.walk)) {
        state.pendingWalkId = null;
        selectWalk(row.dataset.walk);
      } else {
        selectDevice(deviceId);
      }
    };
  });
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
  renderWalkDeviceOptions();
  if (!d) { $("device").innerHTML = ""; return; }
  const h = d.health || {}, q = d.queue || {}, r = d.recording || {}, on = online(d);
  const issues = h.issues || [];
  const paused = !!(r.paused || h.recording_paused);
  const viewOnly = !!(d.view_only || r.view_only || h.view_only);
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
      ${tile("Camera", viewOnly ? "off" : h.camera && h.camera.actual_fps ? `${num(h.camera.actual_fps, 0)} fps` : "–",
        viewOnly ? "view-only maintenance mode" : h.camera ? `${esc(h.camera.width)}×${esc(h.camera.height)}, set to ${esc(h.camera.configured_fps)} fps` : "")}
      ${tile("Cloud", cloud.pending_deletions ? `${cloud.pending_deletions} deleting` : "in sync", esc(cloud.error || ""))}
    </div>
    ${issues.length ? `<ul class="issues">${issues.map((i) => `<li class="${esc(i.severity)}">${esc(i.message)}</li>`).join("")}</ul>` : ""}
    <div class="actions">
      ${viewOnly ? "" : paused ? `<button class="btn primary" data-act="resume_recording">Resume recording</button>`
               : `<button class="btn" data-act="pause_recording">Pause recording</button>`}
      <button class="btn" data-act="refresh_status">Refresh status</button>
      <button class="btn" data-act="get_logs">Get recent logs</button>
      <button class="btn" data-act="retry_uploads">Retry uploads now</button>
      <button class="btn" data-act="sync_existing">Send older walks</button>
      ${q.failed ? `<button class="btn danger" data-act="delete_failed_walks">Delete ${q.failed} failed walks…</button>` : ""}
      ${viewOnly ? "" : `<button class="btn" data-act="restart_service">Restart service</button>`}
      <button class="btn danger" data-act="clear_walks">Clear all walks…</button>
    </div></section>`;
  $("device").querySelectorAll("[data-act]").forEach((b) => (b.onclick = () => deviceAction(b.dataset.act)));
}

function deviceAction(action) {
  const name = state.devices[state.deviceId]?.site || state.deviceId;
  if (action === "restart_service" &&
      !confirm(`Restart the service on ${name}? A walk being recorded is saved first; it is back in about 30 seconds.`)) return;
  if (action === "delete_failed_walks") {
    const failed = state.devices[state.deviceId]?.queue?.failed || 0;
    const typed = prompt(`Delete ${failed} failed walk(s) from ${name}? Done and grouped walks will be kept. Any cloud copies of failed walks will also be deleted.\n\nThis cannot be undone. Type DELETE to confirm.`);
    if (typed === null) return;
    if (typed.trim().toUpperCase() !== "DELETE") { toast("Not deleted: type DELETE to confirm.", true); return; }
  }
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
    if (["delete_walks", "delete_ungrouped_walks"].includes(c.action) &&
        Array.isArray(c.walk_ids)) c.walk_ids.forEach((id) => ids.add(id));
    if (c.action === "clear_walks") all = true;
  }
  return { ids, all };
}

function ungroupedWalks() {
  const del = deletingIds();
  return state.walks.filter((w) =>
    !w.person_group_id && !w.person_id && !del.all && !del.ids.has(w._id));
}

function deleteUngroupedWalks() {
  const walks = ungroupedWalks();
  if (!walks.length) return;
  const device = state.devices[state.deviceId] || {};
  const name = device.site || state.deviceId;
  const grouped = state.walks.length - walks.length;
  const dates = walks.map((w) => toDate(w.created_at)).filter(Boolean)
    .sort((a, b) => a - b);
  const range = dates.length
    ? `\nDates: ${when(dates[0])} to ${when(dates[dates.length - 1])}.` : "";
  const typed = prompt(
    `Delete ${walks.length} ungrouped walk(s) from ${name}: on the device, ` +
    `the records here, and any replay videos?${range}\n` +
    `${grouped} grouped walk(s) shown here will be kept. ` +
    "Walks confirmed into a group before this runs will also be kept.\n\n" +
    "This includes new walks not yet confirmed into a person group. " +
    "This cannot be undone. Type DELETE to confirm.");
  if (typed === null) return;
  if (typed.trim().toUpperCase() !== "DELETE") {
    toast("Not deleted: type DELETE to confirm.", true);
    return;
  }
  command("delete_ungrouped_walks", { walk_ids: walks.map((w) => w._id) });
}

function walkMatchesSearch(w) {
  if (!state.walksSearch) return true;
  const s = w.summary || {}, m = w.metrics || {}, person = personForWalk(w);
  const device = state.devices[state.deviceId] || {};
  const haystack = [
    w._id, w.device_id, device.name, device.site, w.site, w.created_at,
    w.created_at_local, when(w.created_at), personName(person), person?.room,
    person ? `Room ${person.room || ""}` : "Not grouped", w.person_group_id,
    w.grouping_status, walkState(w), walkResult(w).tone, walkResult(w).headline,
    s.detail, s.view, w.trigger, m.gait_speed_mps, m.cadence_spm,
    s.quality_score, s.strides_valid, w.duration_s,
    ...(w.flags || []).flatMap((f) => [f.code, f.message]),
  ].filter((v) => v != null).join(" ").toLowerCase();
  return state.walksSearch.split(/\s+/).every((term) => haystack.includes(term));
}

function renderWalks() {
  const del = deletingIds();
  const ungrouped = ungroupedWalks();
  const deleteButton = $("deleteUngrouped");
  deleteButton.hidden = !ungrouped.length;
  deleteButton.textContent = `Delete ${ungrouped.length} ungrouped…`;
  const shownWalks = state.walks.filter(walkMatchesSearch);
  $("walkCount").textContent = state.walks.length
    ? `${shownWalks.length} of ${state.walks.length} shown, newest first` : "";
  $("noWalks").hidden = shownWalks.length > 0;
  $("noWalks").textContent = state.walks.length
    ? "No walks match this search." : "No walks from this device yet.";
  $("walks").innerHTML = shownWalks.map((w) => {
    const s = w.summary || {}, m = w.metrics || {};
    const deleting = del.all || del.ids.has(w._id);
    const person = personForWalk(w), ws = walkState(w);
    return `<tr data-id="${esc(w._id)}" class="${w._id === state.walkId ? "sel" : ""} ${deleting ? "deleting" : ""}">
      <td style="white-space:nowrap">${esc(when(w.created_at))}</td>
      <td>${person ? `<b>${esc(personName(person))}</b>${person.room ? `<div class="muted small">Room ${esc(person.room)}</div>` : ""}`
                    : `<span class="muted">${w.person_group_id ? esc(w.person_group_id) : "Not grouped"}</span>`}</td>
      <td>${deleting ? pill("pending", "deleting") : pill(walkResult(w).tone, walkResult(w).tone || "?")} ${esc(walkResult(w).headline)}</td>
      <td>${pill(ws === "eligible" ? "ok" : ws === "provisional" ? "watch" : "", ws)}</td>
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
    <p><b>${esc(walkResult(w).headline)}</b></p><p class="muted">${esc(s.detail || "")}</p>`;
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
  const person = personForWalk(w);
  const facts = [
    ["Person", person ? personName(person) : w.person_group_id || "Not grouped"],
    ["Room", person?.room || ""],
    ["Grouping", [w.grouping_status, w.grouping_reason].filter(Boolean).join(": ")],
    ["Baseline state", walkState(w)],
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
  delete_ungrouped_walks: "Delete ungrouped walks",
  delete_failed_walks: "Delete failed walks",
  clear_walks: "Clear all walks",
};

function renderCommands() {
  $("commands").innerHTML = state.commands.map((c) => `<tr>
    <td style="white-space:nowrap">${esc(when(c.created_at))}</td>
    <td>${esc(ACTION_NAMES[c.action] || c.action)}${c.walk_id ? `<div class="muted" style="font-size:.78rem">${esc(c.walk_id)}</div>` : ""}${Array.isArray(c.walk_ids) ? `<div class="muted" style="font-size:.78rem">${c.walk_ids.length} walk(s)</div>` : ""}</td>
    <td class="muted">${esc(c.created_by_name || c.created_by_email || "")}</td>
    <td>${pill(c.status, c.status)}</td>
    <td>${esc(c.result || "")}${c.output ? `<details><summary class="muted">show</summary><pre>${esc(c.output)}</pre></details>` : ""}</td>
  </tr>`).join("") || `<tr><td colspan="5" class="muted">No actions yet.</td></tr>`;
}

// Keep "seen x min ago" and offline states current between updates.
setInterval(() => {
  if (state.user && !$("app").hidden) { renderDevices(); renderDevice(); renderPeopleSummary(); }
}, 30000);
