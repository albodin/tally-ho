// Live tab: sondes aloft (and just landed) - phrased relative to your
// watched locations, sorted by what needs attention first, and patched in
// place so rows don't jump under the pointer or steal keyboard focus.
import { $, api, coalesced, copyText, esc, EXT, fnum, navUrl, nearestLocation,
         relEl, renderKeyed, whereText } from "./util.js";
import { mapEvents, selectFlight } from "./map.js";
import { currentTab, data, isDetailOpen, showTab } from "./panel.js";
import { openHistory } from "./history.js";

const FILTER_KEY = "tallyho.liveFilter";
const LANDED_WINDOW_MS = 6 * 3600 * 1000;   // "recently landed" horizon
const NEAR_FACTOR = 1.5;                    // "near" = within 1.5x a location's radius
const STALE_MS = 90 * 1000;                 // show "heard N min ago" after this

let filter = "near";
try { filter = localStorage.getItem(FILTER_KEY) || "near"; } catch { /* ignore */ }
let flights = [];
let selected = null;

// lookups for other modules (map "Details" buttons resolve a serial's launch day here)
export const launchDayOf = (serial) => flights.find((f) => f.serial === serial)?.launch_day;

// The point a flight is "about": its predicted landing, else where it is now.
function focusPoint(f) {
  if (f.state === "LANDED") return [f.last_lat, f.last_lon];
  if (f.prediction) return [f.prediction.land_lat, f.prediction.land_lon];
  return [f.last_lat, f.last_lon];
}
function nearInfo(f) {
  const [lat, lon] = focusPoint(f);
  return nearestLocation(lat, lon, data.subs);
}
const isNear = (n) => !!n && n.km <= n.sub.radius_km * NEAR_FACTOR;

// Descending first (soonest landing on top), then everything else by
// predicted landing time; serial breaks ties so the order is stable between
// updates (it used to be last-packet time - every row moved every second).
const RANK = { DESCENT: 0, FLOAT: 1, ASCENT: 2 };
const etaMs = (f) => f.prediction ? Date.parse(f.prediction.land_eta) : Infinity;
const byRelevance = (a, b) => (RANK[a.state] ?? 3) - (RANK[b.state] ?? 3)
  || etaMs(a) - etaMs(b) || a.serial.localeCompare(b.serial);

const altText = (m) => m == null ? "-" : m >= 1000 ? `${fnum(m / 1000, 1)} km` : `${fnum(m, 0)} m`;

function rowHtml(f, n) {
  const pr = f.prediction;
  const stale = f.last_seen && Date.now() - Date.parse(f.last_seen) > STALE_MS;
  const where = pr
    ? (n ? `<span class="${n.inside ? "" : "far"}">${esc(whereText(n))}</span>`
         : `${fnum(pr.land_lat, 3)}, ${fnum(pr.land_lon, 3)}`)
      + `<span class="sub">±${fnum(pr.uncertainty_radius_km, 1)} km · ${esc(pr.source)} winds</span>`
    : `<span class="muted">no prediction yet</span>`;
  return `
    <td><button type="button" class="linkish" data-pick="${esc(f.serial)}"
          aria-label="Show ${esc(f.serial)} on the map">${esc(f.serial)}</button>
        <span class="sub">${esc(f.type || "?")}<span class="st-inline"> · ${esc(String(f.state).toLowerCase())}</span></span></td>
    <td class="c-state"><span class="pill ${esc(f.state)}">${esc(f.state)}</span></td>
    <td class="num${stale ? " stale" : ""}">${altText(f.last_alt)}${stale
        ? `<span class="sub">heard ${relEl(f.last_seen)}</span>` : ""}</td>
    <td>${where}</td>
    <td class="eta">${pr ? relEl(pr.land_eta) : `<span class="muted">-</span>`}</td>
    <td class="num"><button type="button" class="tiny ghost" data-detail="${esc(f.serial)}"
          data-day="${esc(f.launch_day)}" aria-label="Details for ${esc(f.serial)}"><span class="lbl">Details</span><span class="ico" aria-hidden="true">›</span></button></td>`;
}

function landedCard(f, n) {
  const coords = `${fnum(f.last_lat, 5)}, ${fnum(f.last_lon, 5)}`;
  return `<div class="card" data-key="${esc(f.serial)}">
    <div class="t">${esc(f.serial)} <span class="muted">${esc(f.type || "")}</span> landed
      ${n ? esc(whereText(n)) : ""} · ${relEl(f.last_seen)}</div>
    <div class="coords">${coords}${f.last_alt != null ? ` · ${fnum(f.last_alt, 0)} m` : ""}</div>
    <div class="acts">
      <button type="button" class="tiny secondary" data-copy="${coords}">Copy coords</button>
      <a class="btn tiny secondary" href="${navUrl(f.last_lat, f.last_lon)}" ${EXT}>Navigate ↗</a>
      <button type="button" class="tiny secondary" data-pick="${esc(f.serial)}">Show on map</button>
      <button type="button" class="tiny ghost" data-detail="${esc(f.serial)}" data-day="${esc(f.launch_day)}">Details</button>
    </div></div>`;
}

function render() {
  const noSubs = !data.subs.length;
  $("onboard").hidden = !noSubs;
  const now = Date.now();
  const aloft = [], landed = [];
  for (const f of flights) {
    if (f.last_lat == null) continue;
    const n = nearInfo(f);
    const near = noSubs || isNear(n);
    if (f.state === "LANDED") {
      if (now - Date.parse(f.last_seen) <= LANDED_WINDOW_MS && (filter === "all" || near))
        landed.push([f, n]);
    } else if (filter === "all" || near) aloft.push([f, n]);
  }
  aloft.sort(([a], [b]) => byRelevance(a, b));
  landed.sort(([a], [b]) => Date.parse(b.last_seen) - Date.parse(a.last_seen));

  const totalAloft = flights.filter((f) => f.state !== "LANDED").length;
  const nearAloft = flights.filter((f) => f.state !== "LANDED" && isNear(nearInfo(f))).length;
  $("live-meta").textContent = noSubs ? `${totalAloft} aloft`
    : `${nearAloft} near · ${totalAloft} in capture area`;
  const c = $("c-live"), shown = filter === "all" || noSubs ? totalAloft : nearAloft;
  c.hidden = !shown;
  c.textContent = shown;
  c.classList.toggle("hot", aloft.some(([f, n]) => f.state === "DESCENT" && n && n.inside));
  for (const b of document.querySelectorAll("[data-filter]"))
    b.setAttribute("aria-pressed", String(b.dataset.filter === filter));

  const cards = $("landed");
  $("landed-wrap").hidden = !landed.length;
  if (!cards.contains(document.activeElement)) {
    const html = landed.map(([f, n]) => landedCard(f, n)).join("");
    if (cards._sig !== html) { cards.innerHTML = html; cards._sig = html; }
  }

  let empty;
  if (!totalAloft) empty = `<tr><td colspan="6" class="empty">No sondes aloft in the capture area right now.</td></tr>`;
  else empty = `<tr><td colspan="6" class="empty">No sondes heading near your locations right now.
    <br><button type="button" class="tiny secondary" data-filter="all">Show all ${totalAloft} in the capture area</button></td></tr>`;
  renderKeyed($("flights"), aloft.map(([f, n]) => ({
    key: f.serial, html: rowHtml(f, n),
    cls: "clickable" + (f.serial === selected ? " selected" : ""),
  })), empty);
}

async function loadLive() {
  // landed flights too: the "recently landed" strip is what a chaser needs
  // at exactly the moment the old table dropped the row
  flights = await api("/api/flights?include_landed=true&limit=150");
  render();
}
// "flights" doorbells ring ~1/s while anything is aloft; 2 s is plenty for a list
export const refreshLive = coalesced(loadLive, { minGapMs: 2000 });
export const rerenderLive = () => render();

function select(serial, { scroll = false } = {}) {
  selected = serial;
  render();
  if (scroll) {
    const tr = $("flights").querySelector(`tr[data-key="${CSS.escape(serial)}"]`);
    if (tr) tr.scrollIntoView({ block: "nearest" });
  }
}

export function initLive() {
  const panel = $("p-live");
  panel.addEventListener("click", (e) => {
    const f = e.target.closest("[data-filter]");
    if (f) {
      filter = f.dataset.filter;
      try { localStorage.setItem(FILTER_KEY, filter); } catch { /* ignore */ }
      render();
      return;
    }
    const det = e.target.closest("[data-detail]");
    if (det) { openHistory(det.dataset.detail, det.dataset.day).catch(() => {}); return; }
    const cp = e.target.closest("[data-copy]");
    if (cp) { copyText(cp.dataset.copy, cp); return; }
    if (e.target.closest("a")) return;
    const pick = e.target.closest("[data-pick]") || e.target.closest("tr[data-key]");
    if (pick) {
      const serial = pick.dataset.pick || pick.dataset.key;
      select(serial);
      selectFlight(serial);
    }
  });
  // marker clicked on the map -> highlight its row (switching to Live)
  mapEvents.addEventListener("select", (e) => {
    if (!isDetailOpen() && currentTab() !== "live") showTab("live");
    select(e.detail.serial, { scroll: true });
  });
  // keep the relative "near/far" styling right when locations change
  setInterval(() => { if (currentTab() === "live") render(); }, 30000);
}
