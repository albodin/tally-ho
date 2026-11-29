// Locations & alerts page: watched locations (cards + add/edit form with a
// pick-on-map pin), per-location alert preferences, and the ntfy tokens.
// The map sits beside the form, so editing a location never scrolls its pin
// out of view (the old dashboard form lived 4,000 px below its map).
import { $, api, cssColor, esc, fnum, reducedMotion, status } from "./util.js";
import { cased, ringLatLngs, ringPolygon } from "./rings.js";
import { initTokens, refreshTokens, setTokenSelect } from "./tokens.js";

const ALL_TYPES = ["inbound", "update", "landed", "outlook"];
const TYPE_LABEL = { inbound: "Coming down", update: "Updates", landed: "Landed", outlook: "Outlook" };
let subs = [], defaultOutlookP = 0.15, editingId = null;

// ---- map ------------------------------------------------------------------
const map = L.map("map", { worldCopyJump: true, preferCanvas: true,
  zoomAnimation: !reducedMotion(), fadeAnimation: !reducedMotion() });
map.setView([30, 0], 2);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" '
    + 'target="_blank" rel="noopener noreferrer">OpenStreetMap</a> contributors',
  referrerPolicy: "strict-origin-when-cross-origin",
}).addTo(map);
const ringLayer = L.layerGroup().addTo(map);
const draftLayer = L.layerGroup().addTo(map);
let draftMarker = null, draftCircle = null, picking = false, didFit = false;
const watchColor = () => cssColor("--watch", "#7bd88f");

function drawRings() {
  ringLayer.clearLayers();
  const pts = [];
  for (const s of subs) {
    if (s.id === editingId) continue;   // the draft stands in for it while editing
    const c = s.active ? watchColor() : "#5a6a7a";
    cased((o) => ringPolygon(s.lat, s.lon, s.radius_km * 1000, o), {
      color: c, weight: s.active ? 3 : 1.5, dashArray: "5,5", opacity: s.active ? .95 : .5,
      fillColor: c, fillOpacity: s.active ? .12 : .04, interactive: false }, ringLayer);
    L.marker([s.lat, s.lon], { keyboard: false, interactive: false,
      icon: L.divIcon({ className: "ring-label", html: `<span>${esc(s.name)}</span>`, iconSize: null }) })
      .addTo(ringLayer);
    pts.push(...ringLatLngs(s.lat, s.lon, s.radius_km * 1000).filter((_, i) => i % 30 === 0));
  }
  if (!didFit && pts.length) { map.fitBounds(pts, { padding: [30, 30], maxZoom: 9 }); didFit = true; }
}

const radiusMeters = () => {
  const r = parseFloat($("f-radius").value);
  return Number.isFinite(r) && r > 0 ? r * 1000 : 0;
};
function setLatLon(lat, lon) {
  $("f-lat").value = Number(lat).toFixed(5);
  $("f-lon").value = Number(lon).toFixed(5);
}
function clearDraft() { draftLayer.clearLayers(); draftMarker = null; draftCircle = null; }
function drawDraft(lat, lon) {
  clearDraft();
  draftCircle = ringPolygon(lat, lon, radiusMeters(), { color: cssColor("--accent", "#4ea1ff"),
    weight: 2, dashArray: "5,5", fillOpacity: .08, interactive: false }).addTo(draftLayer);
  draftMarker = L.marker([lat, lon], { draggable: true, title: "Drag to move the location",
                                       alt: "Location pin" }).addTo(draftLayer);
  draftMarker.on("drag", (e) => {
    setLatLon(e.latlng.lat, e.latlng.lng);
    draftCircle.setLatLngs(ringLatLngs(e.latlng.lat, e.latlng.lng, radiusMeters()));
  });
}
function setPicking(on) {
  picking = on;
  const b = $("f-pick");
  b.setAttribute("aria-pressed", String(on));
  b.textContent = on ? "Click the map…" : "Pick on map";
  map.getContainer().style.cursor = on ? "crosshair" : "";
}
map.on("click", (e) => {
  if (!picking) return;
  setLatLon(e.latlng.lat, e.latlng.lng);
  drawDraft(e.latlng.lat, e.latlng.lng);
  setPicking(false);
  $("f-radius").focus();
});
const showOnMap = (s) => map.fitBounds(ringLatLngs(s.lat, s.lon, s.radius_km * 1000),
                                       { padding: [30, 30], maxZoom: 11 });

// ---- list -----------------------------------------------------------------
function prefsLine(s) {
  if (!s.notify) return "";
  const types = s.alert_types || ALL_TYPES;
  const parts = ALL_TYPES.filter((t) => types.includes(t)).map((t) =>
    t === "outlook" ? `Outlook ≥ ${Math.round((s.outlook_min_p ?? defaultOutlookP) * 100)}%` : TYPE_LABEL[t]);
  if (!parts.length) parts.push("no alert types selected");
  if (s.quiet_start && s.quiet_end) parts.push(`quiet ${s.quiet_start}–${s.quiet_end}`);
  return parts.join(" · ");
}
function renderList() {
  const ul = $("subs");
  if (!subs.length) {
    ul.innerHTML = `<li class="empty">No watched locations yet.</li>`;
    return;
  }
  ul.innerHTML = subs.map((s) => `<li class="loc${s.id === editingId ? " editing" : ""}" data-id="${s.id}">
    <div class="top">
      <button type="button" class="name" data-act="show" aria-label="Show ${esc(s.name)} on the map">${esc(s.name)}</button>
      <span class="chip ${s.active ? "on" : "off"}">${s.active ? "Active" : "Paused"}</span>
      ${s.notify ? "" : `<span class="chip watch">Watch only</span>`}
      <span class="acts">
        <button type="button" class="tiny secondary" data-act="edit" aria-label="Edit ${esc(s.name)}">Edit</button>
        <button type="button" class="tiny secondary" data-act="toggle" data-active="${s.active}"
          aria-label="${s.active ? "Pause" : "Resume"} ${esc(s.name)}">${s.active ? "Pause" : "Resume"}</button>
        <button type="button" class="tiny danger" data-act="del" aria-label="Delete ${esc(s.name)}">Delete</button>
      </span>
    </div>
    <div class="line muted">${fnum(s.lat, 3)}, ${fnum(s.lon, 3)} · ${fnum(s.radius_km, 0)} km radius</div>
    ${s.notify ? `<div class="line">Alerts → ${esc(s.ntfy_server.replace(/^https?:\/\//, ""))}/${esc(s.ntfy_topic)}${
      s.ntfy_token_ref ? ` <span class="muted">(token ${esc(s.ntfy_token_ref)})</span>` : ""}</div>
      <div class="line muted">${esc(prefsLine(s))}</div>` : ""}
  </li>`).join("");
}

async function loadSubs() {
  subs = await api("/api/subscribers");
  renderList();
  drawRings();
}

// ---- form -----------------------------------------------------------------
function updatePrefsState() {
  const ready = !!($("f-server").value.trim() && $("f-topic").value.trim());
  const b = $("f-test");
  b.disabled = !ready;
  b.title = ready ? "Send a sample alert to this server/topic" : "Fill in the ntfy server and topic to enable";
  $("prefs").disabled = !$("f-topic").value.trim();
  $("prefs-off").hidden = !$("prefs").disabled;
}
function formError(msg, field) {
  const el = $("form-err");
  el.textContent = msg || "";
  el.className = "notice" + (msg ? " err" : "");
  if (field) { field.setAttribute("aria-invalid", "true"); field.focus(); }
}

function openForm(s) {
  const f = $("sub-form");
  f.reset();
  formError(null);
  for (const el of f.querySelectorAll("[aria-invalid]")) el.removeAttribute("aria-invalid");
  editingId = s ? s.id : null;
  $("f-id").value = s ? s.id : "";
  $("form-title").textContent = s ? `Edit ${s.name}` : (subs.length ? "New location" : "Add your first location");
  $("f-submit").textContent = s ? "Save changes" : "Add location";
  $("f-server").value = s ? s.ntfy_server : "https://ntfy.sh";
  if (s) {
    $("f-name").value = s.name; $("f-lat").value = s.lat; $("f-lon").value = s.lon;
    $("f-radius").value = s.radius_km; $("f-topic").value = s.ntfy_topic;
    $("f-units").value = s.units || "metric";
    const types = s.alert_types || ALL_TYPES;
    for (const cb of f.querySelectorAll('input[name="atype"]')) cb.checked = types.includes(cb.value);
    $("f-quiet-start").value = s.quiet_start || "";
    $("f-quiet-end").value = s.quiet_end || "";
    $("f-outlook-p").value = s.outlook_min_p == null ? "" : Math.round(s.outlook_min_p * 100);
  }
  $("f-outlook-p").placeholder = String(Math.round(defaultOutlookP * 100));
  setTokenSelect(s ? (s.ntfy_token_ref || "") : "");
  f.hidden = false;
  $("add").hidden = true;
  setPicking(false);
  clearDraft();
  if (s) { drawDraft(s.lat, s.lon); showOnMap(s); }
  updatePrefsState();
  renderList();
  drawRings();
  f.scrollIntoView({ block: "start", behavior: reducedMotion() ? "auto" : "smooth" });
  $("form-title").focus();
}
function closeForm() {
  $("sub-form").hidden = true;
  $("add").hidden = false;
  editingId = null;
  clearDraft(); setPicking(false);
  renderList(); drawRings();
  if (location.search) history.replaceState(null, "", "/locations");
}

function readForm() {
  const f = $("sub-form");
  const num = (id) => parseFloat($(id).value);
  const name = $("f-name").value.trim(), lat = num("f-lat"), lon = num("f-lon"), radius = num("f-radius");
  if (!name) return formError("Give the location a name.", $("f-name"));
  if (!(Math.abs(lat) <= 90)) return formError("Latitude must be between -90 and 90 - or use Pick on map.", $("f-lat"));
  if (!(Math.abs(lon) <= 180)) return formError("Longitude must be between -180 and 180.", $("f-lon"));
  if (!(radius > 0)) return formError("Radius must be more than 0 km.", $("f-radius"));
  const qs = $("f-quiet-start").value, qe = $("f-quiet-end").value;
  if (!!qs !== !!qe) return formError("Set both ends of the quiet hours, or neither.", qs ? $("f-quiet-end") : $("f-quiet-start"));
  const pRaw = $("f-outlook-p").value.trim(), p = pRaw === "" ? null : Number(pRaw) / 100;
  if (p !== null && !(p > 0 && p <= 1)) return formError("Outlook threshold must be 1-100%.", $("f-outlook-p"));
  return {
    name, lat, lon, radius_km: radius,
    ntfy_server: $("f-server").value.trim(),
    ntfy_topic: $("f-topic").value.trim(),
    ntfy_token_ref: $("f-token").value.trim() || null,
    units: $("f-units").value,
    alert_types: [...f.querySelectorAll('input[name="atype"]:checked')].map((cb) => cb.value),
    quiet_start: qs || null, quiet_end: qe || null,
    outlook_min_p: p,
  };
}

async function save(e) {
  e.preventDefault();
  formError(null);
  const body = readForm();
  if (!body) return;
  const id = $("f-id").value;
  if (!id) body.active = true;
  else body.active = subs.find((s) => String(s.id) === id)?.active ?? true;
  try {
    await api(id ? `/api/subscribers/${id}` : "/api/subscribers", {
      method: id ? "PUT" : "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const msg = id ? `Saved ${body.name}.` : `Added ${body.name}.`;
    closeForm();
    status(msg, "ok");
    await Promise.all([loadSubs(), refreshTokens.now()]);
  } catch (err) {
    formError("Couldn't save: " + err.message.replace(/^\d+ /, ""));
  }
}

async function testNtfy() {
  const b = $("f-test"), label = b.textContent;
  b.disabled = true; b.textContent = "Sending…";
  try {
    const r = await api("/api/test-ntfy", { method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ntfy_server: $("f-server").value.trim(), ntfy_topic: $("f-topic").value.trim(),
                             ntfy_token_ref: $("f-token").value.trim() || null }) });
    status(r && r.note ? "Test sent - " + r.note : "Test alert sent - check your ntfy app.", "ok");
  } catch (err) {
    status("Test failed: " + err.message);
  } finally {
    b.textContent = label; updatePrefsState();
  }
}

// ---- wiring ---------------------------------------------------------------
$("logout").addEventListener("click", async () => {
  try { await api("/api/logout", { method: "POST" }); } catch {}
  location.href = "/login";
});
$("add").addEventListener("click", () => openForm(null));
$("f-cancel").addEventListener("click", closeForm);
$("sub-form").addEventListener("submit", save);
$("f-test").addEventListener("click", testNtfy);
$("f-pick").addEventListener("click", () => setPicking(!picking));
["f-server", "f-topic"].forEach((id) => $(id).addEventListener("input", updatePrefsState));
// keep the draft pin/circle in sync as coordinates or the radius are typed
["f-lat", "f-lon", "f-radius"].forEach((id) => $(id).addEventListener("input", () => {
  const lat = parseFloat($("f-lat").value), lon = parseFloat($("f-lon").value);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
  if (!draftMarker) drawDraft(lat, lon);
  else { draftMarker.setLatLng([lat, lon]);
         draftCircle.setLatLngs(ringLatLngs(lat, lon, radiusMeters())); }
}));
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && picking) setPicking(false);
});
$("subs").addEventListener("click", async (e) => {
  const li = e.target.closest("li[data-id]");
  if (!li) return;
  const s = subs.find((x) => String(x.id) === li.dataset.id);
  const btn = e.target.closest("button[data-act]");
  const act = btn ? btn.dataset.act : "show";
  try {
    if (act === "show") { showOnMap(s); return; }
    if (act === "edit") { openForm(await api(`/api/subscribers/${s.id}`)); return; }
    if (act === "toggle") {
      await api(`/api/subscribers/${s.id}/active`, { method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ active: btn.dataset.active !== "true" }) });
      status(`${s.name} ${btn.dataset.active === "true" ? "paused" : "resumed"}.`, "ok");
    } else if (act === "del") {
      if (!confirm(`Delete the watched location "${s.name}"?`)) return;
      await api(`/api/subscribers/${s.id}`, { method: "DELETE" });
      if (editingId === s.id) closeForm();
      status(`Deleted ${s.name}.`, "ok");
    }
    await Promise.all([loadSubs(), refreshTokens.now()]);
  } catch (err) { status("Action failed: " + err.message); }
});

initTokens();
async function boot() {
  try {
    const o = await api("/api/outlook?limit=1");
    if (typeof o.notify_probability === "number") defaultOutlookP = o.notify_probability;
  } catch { /* keep 15% */ }
  await Promise.all([loadSubs(), refreshTokens()]);
  const q = new URLSearchParams(location.search);
  if (!subs.length || q.has("new")) {
    if (q.has("welcome")) $("lead").textContent = "You're set up. Add the place you want alerts for - "
      + "home, the club field, anywhere you'd go to recover a sonde.";
    openForm(null);
  }
}
boot().catch((e) => status("Failed to load: " + e.message));
