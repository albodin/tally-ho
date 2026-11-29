// The Leaflet map: layers, drawn icons, the layers+legend control, selection
// (row <-> marker) and the throttled rebuild (refreshMap). Leaflet itself is
// vendored (static/vendor/leaflet) and loaded as a classic script before the
// modules, so `L` is a global here.
import { api, coalesced, cssColor, cssNum, esc, fnum, clock, reducedMotion } from "./util.js";
import { cased, ringPolygon } from "./rings.js";

export { ringLatLngs, ringPolygon } from "./rings.js";

// preferCanvas: tracks/paths/circles render to one canvas instead of an SVG
// node per shape - SVG re-projection of thousands of points is what made
// zooming laggy.
export const map = L.map("map", { worldCopyJump: true, preferCanvas: true,
  zoomAnimation: !reducedMotion(), fadeAnimation: !reducedMotion(),
  markerZoomAnimation: !reducedMotion() });

// Map <-> panel coordination: "select" (a flight/prediction marker was
// clicked: {serial}), "details" (a popup's Details button: {serial}) and
// "outlook" (an outlook marker: {site_id, launch_time}).
export const mapEvents = new EventTarget();

// The view (center + zoom) is a per-browser preference: restored from
// localStorage instead of the default world view, and saved on every moveend.
// A restored view also suppresses the one-time auto-fit in refreshMap.
const VIEW_KEY = "tallyho.mapView";
const loadView = () => {
  try {
    const v = JSON.parse(localStorage.getItem(VIEW_KEY));
    if (v && [v.lat, v.lng, v.zoom].every(Number.isFinite) && Math.abs(v.lat) <= 90) return v;
  } catch { /* ignore */ }
  return null;
};
const savedView = loadView();
if (savedView) map.setView([savedView.lat, savedView.lng], savedView.zoom);
else map.setView([20, 0], 2);
map.on("moveend", () => {
  const c = map.getCenter().wrap();
  try { localStorage.setItem(VIEW_KEY, JSON.stringify({ lat: c.lat, lng: c.lng, zoom: map.getZoom() })); }
  catch { /* ignore */ }
});
// single-host tile URL: OSM retired the {s}. subdomains, and the page's CSP
// img-src allows exactly this origin
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" '
    + 'target="_blank" rel="noopener noreferrer">OpenStreetMap</a> contributors',
  updateWhenZooming: false, keepBuffer: 4,
  referrerPolicy: "strict-origin-when-cross-origin"
}).addTo(map);

const launchLayer = L.layerGroup().addTo(map);
const trackLayer = L.layerGroup().addTo(map);
const flightLayer = L.layerGroup().addTo(map);
const pathLayer = L.layerGroup().addTo(map);
const predLayer = L.layerGroup().addTo(map);
const landingLayer = L.layerGroup().addTo(map);
const subLayer = L.layerGroup().addTo(map);
const outlookLayer = L.layerGroup().addTo(map);
// per-sonde prediction-history overlay - refreshMap never clears it, so an
// open history trail survives the map rebuilds
export const historyLayer = L.layerGroup().addTo(map);

// Map colors are read at *draw* time, not module load: the CSS variables
// (dashboard.css fallbacks) are overwritten by the configured [colors]
// palette from /api/config, which arrives after this module is evaluated.
// Every read goes through cssColor(), so a value that isn't a strict
// "#rrggbb" falls back to these defaults instead of reaching icon markup.
const DEFAULT_COLOR = {
  "--track": "#5ad1c8", "--path-measured": "#4ea1ff", "--path-gfs": "#a98bff",
  "--path-extrapolation": "#8b9bb0", "--prediction": "#ffb454",
  "--landing": "#7bd88f", "--watch": "#7bd88f", "--outlook": "#e07be0",
  "--outlook-path": "#e07be0",
};
const color = (name) => cssColor(name, DEFAULT_COLOR[name]);
const SOURCE_VAR = { measured: "--path-measured", gfs: "--path-gfs",
                     extrapolation: "--path-extrapolation" };
// dashed predicted path + prediction-history dots, colored by wind source;
// unknown sources fall back to the prediction color
export const sourceColor = (src) => color(SOURCE_VAR[src] || "--prediction");
// solid line = where the sonde has actually been (vs the dashed predicted path)
export const trackColor = () => color("--track");
export const predColor = () => color("--prediction");
// actual-landing dot, shared with the history overlay
export const landingStyle = () => {
  const c = color("--landing");
  return { radius:5, color:c, weight:2, fillColor:c,
           fillOpacity: cssNum("--landing-fill-opacity") };
};

// ---- drawn SVG icons (consistent everywhere, unlike OS emoji fonts) ----
// The fills inside are illustration colors (balloon shades, parachute canvas),
// not theme - they stay literal.
const svgIcon = (svg, w, h, anchor, popup) => L.divIcon({
  className: "svg-icon", html: svg, iconSize: [w, h],
  iconAnchor: anchor, popupAnchor: popup,
});
// balloon + payload box; the GPS fix is the payload, so anchor there
const balloonSvg = (fill, stroke) =>
  `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="30" viewBox="0 0 24 30" aria-hidden="true">
    <ellipse cx="12" cy="9" rx="7" ry="8" fill="${fill}" stroke="${stroke}" stroke-width="1.2"/>
    <ellipse cx="9.5" cy="6" rx="2.2" ry="3" fill="#fff" opacity=".25"/>
    <path d="M12 17 l-1.6 2.2 h3.2 z" fill="${stroke}"/>
    <line x1="12" y1="19.2" x2="12" y2="23.5" stroke="#5b6878" stroke-width="1"/>
    <rect x="9.6" y="23.5" width="4.8" height="4.5" rx="1" fill="#dbe4ee" stroke="#5b6878" stroke-width="1"/>
  </svg>`;
const parachuteSvg =
  `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="28" viewBox="0 0 24 28" aria-hidden="true">
    <path d="M2.5 11 a9.5 8.5 0 0 1 19 0 z" fill="#ffb454" stroke="#a05a12" stroke-width="1.2"/>
    <path d="M2.5 11 L9.7 20.5 M12 11 L12 20.5 M21.5 11 L14.3 20.5" stroke="#a05a12" stroke-width=".9" fill="none"/>
    <rect x="9.6" y="20.5" width="4.8" height="4.8" rx="1" fill="#dbe4ee" stroke="#5b6878" stroke-width="1"/>
  </svg>`;
const landedPinSvg =
  `<svg xmlns="http://www.w3.org/2000/svg" width="22" height="28" viewBox="0 0 22 28" aria-hidden="true">
    <path d="M11 1.5 C5.8 1.5 1.8 5.6 1.8 10.7 c0 6.8 9.2 15.6 9.2 15.6 s9.2-8.8 9.2-15.6 C20.2 5.6 16.2 1.5 11 1.5 z"
          fill="#39b362" stroke="#1c6e3a" stroke-width="1.2"/>
    <path d="M7 10.5 l2.6 2.8 L15 7.6" fill="none" stroke="#fff" stroke-width="2"
          stroke-linecap="round" stroke-linejoin="round"/>
  </svg>`;
const rocketSvg =
  `<svg xmlns="http://www.w3.org/2000/svg" width="22" height="30" viewBox="0 0 22 30" aria-hidden="true">
    <path d="M11 1 C14 4 15.5 8.5 15.5 12.5 c0 2.6 -.4 5 -1.2 6.8 H7.7 C6.9 17.5 6.5 15.1 6.5 12.5 C6.5 8.5 8 4 11 1 z"
          fill="#cdd7e3" stroke="#4e5c6e" stroke-width="1.2"/>
    <circle cx="11" cy="10" r="2" fill="#4ea1ff" stroke="#1f5e9e" stroke-width=".8"/>
    <path d="M6.6 13.5 L3 19.5 L6.9 18 z" fill="#e5484d" stroke="#8c1d22" stroke-width=".8"/>
    <path d="M15.4 13.5 L19 19.5 L15.1 18 z" fill="#e5484d" stroke="#8c1d22" stroke-width=".8"/>
    <path d="M9 19.3 h4 l-.5 2 h-3 z" fill="#8a97a8"/>
    <path d="M11 21.5 c1.6 2.2 1.6 4.3 0 7 c-1.6 -2.7 -1.6 -4.8 0 -7 z" fill="#ffb454" stroke="#e07b1f" stroke-width=".7"/>
  </svg>`;
// crosshair in the (configurable) prediction color; the ring fill is the same
// color with an "aa" hex-alpha suffix, which works because colors are
// validated to 6-digit "#rrggbb" (cssColor here, settings_meta server-side)
const targetSvg = (c) =>
  `<svg xmlns="http://www.w3.org/2000/svg" width="26" height="26" viewBox="0 0 26 26" aria-hidden="true">
    <circle cx="13" cy="13" r="9" fill="${c}2e" stroke="${c}" stroke-width="2"/>
    <circle cx="13" cy="13" r="3.2" fill="${c}"/>
    <path d="M13 1 v5 M13 20 v5 M1 13 h5 M20 13 h5" stroke="${c}" stroke-width="2" stroke-linecap="round"/>
  </svg>`;
// balloon-pop starburst, marking where the ascent ends and the fall begins
const burstSvg = (fill, stroke) =>
  `<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
    <path d="M9 1 L10.3 5.8 L14.7 3.3 L12.2 7.7 L17 9 L12.2 10.3 L14.7 14.7 L10.3 12.2 L9 17 L7.7 12.2 L3.3 14.7 L5.8 10.3 L1 9 L5.8 7.7 L3.3 3.3 L7.7 5.8 Z"
          fill="${fill}" stroke="${stroke}" stroke-width="1" stroke-linejoin="round"/>
  </svg>`;
const BALLOON_ASCENT = balloonSvg("#e5484d", "#8c1d22");
const BALLOON_FLOAT = balloonSvg("#a78bfa", "#6d4fc4");
const FLIGHT_ICONS = {
  ASCENT: svgIcon(BALLOON_ASCENT, 24, 30, [12, 26], [0, -24]),
  FLOAT:  svgIcon(BALLOON_FLOAT, 24, 30, [12, 26], [0, -24]),
  DESCENT: svgIcon(parachuteSvg, 24, 28, [12, 23], [0, -21]),
  LANDED: svgIcon(landedPinSvg, 22, 28, [11, 27], [0, -25]),
};
const flightIcon = (state) => FLIGHT_ICONS[state] || FLIGHT_ICONS.ASCENT;
const launchIcon = svgIcon(rocketSvg, 22, 30, [11, 28], [0, -26]);
// predicted landing spot - a crosshair, not Leaflet's oversized default pin.
// Built per draw (like predBurstIcon) so it follows the configured color.
export const predIcon = () => svgIcon(targetSvg(predColor()), 26, 26, [13, 13], [0, -12]);
// burst markers: solid red pop = observed; hollow = predicted
export const burstIcon = svgIcon(burstSvg("#e5484d", "#8c1d22"), 18, 18, [9, 9], [0, -8]);
const predBurstIcon = () => {
  const c = predColor();
  return svgIcon(burstSvg(`${c}4d`, c), 18, 18, [9, 9], [0, -8]);
};

// ---- accessible markers -----------------------------------------------------
// Leaflet makes every keyboard-enabled marker a role=button with no name (89
// of them in one audit: a Tab-trap with nothing to announce). Flights and
// predictions stay keyboard-reachable WITH a name; reference markers (launch
// sites, bursts, outlook) are keyboard:false - the panel lists the same data.
const named = (marker, label) => {
  marker.on("add", () => {
    const el = marker.getElement();
    if (el) el.setAttribute("aria-label", label);
  });
  return marker;
};
// Opening a popup from the keyboard leaves focus on the marker, 100+ Tabs
// away from the popup's links: move it into the popup instead.
map.on("popupopen", (e) => {
  const src = e.popup._source && e.popup._source.getElement && e.popup._source.getElement();
  if (src && document.activeElement === src) {
    const target = e.popup.getElement().querySelector(".leaflet-popup-content a, .leaflet-popup-content button");
    if (target) target.focus();
  }
});

// ---- layers + legend control -----------------------------------------------
// Replaces L.control.layers: grouped toggles plus a legend for every symbol
// and line style (the map used to explain none of them), collapsed by
// default on narrow screens. Visibility persists per browser, keyed by the
// same labels as before so existing preferences carry over.
const LAYER_GROUPS = [
  ["Live", [["Sondes", flightLayer], ["Flown tracks", trackLayer],
            ["Predicted paths", pathLayer], ["Predicted landings", predLayer]]],
  ["Forecast", [["Outlook", outlookLayer]]],
  ["Reference", [["Watched locations", subLayer], ["Launch sites", launchLayer],
                 ["Actual landings", landingLayer], ["Prediction history", historyLayer]]],
];
const LAYERS_KEY = "tallyho.mapLayers", OPEN_KEY = "tallyho.mapLegendOpen";
const pref = {
  get(k, d) { try { const v = JSON.parse(localStorage.getItem(k)); return v ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* ignore */ } },
};
const savedLayers = pref.get(LAYERS_KEY, {});
for (const [, items] of LAYER_GROUPS)
  for (const [name, g] of items) if (savedLayers[name] === false) map.removeLayer(g);

// The outlook overlay (dozens of hypothetical landing rings) only shows while
// the Outlook tab is open - on the Live tab it buried the actual sondes. The
// checkbox still decides whether it shows there at all.
let outlookWanted = savedLayers["Outlook"] !== false, outlookContext = false;
const syncOutlook = () => {
  if (outlookWanted && outlookContext) map.addLayer(outlookLayer);
  else map.removeLayer(outlookLayer);
};
syncOutlook();
export function setOutlookContext(on) { outlookContext = on; syncOutlook(); }
// launches below this chance aren't drawn at all (the grid still lists them)
const OUTLOOK_MIN_P = 0.05;

const swatchLine = (c, dash = "", w = 3) =>
  `<svg width="26" height="10" aria-hidden="true"><line x1="1" y1="5" x2="25" y2="5" stroke="#0b0f14" stroke-opacity=".5" stroke-width="${w + 2.5}"/><line x1="1" y1="5" x2="25" y2="5" stroke="${c}" stroke-width="${w}" ${dash ? `stroke-dasharray="${dash}"` : ""}/></svg>`;
const swatchIcon = (svg) => `<span class="lg-ico" aria-hidden="true">${svg}</span>`;
function legendHtml() {
  const rows = [
    [swatchIcon(BALLOON_ASCENT), "Sonde ascending"],
    [swatchIcon(BALLOON_FLOAT), "Sonde floating"],
    [swatchIcon(parachuteSvg), "Sonde descending"],
    [swatchIcon(landedPinSvg), "Sonde landed"],
    [swatchIcon(targetSvg(predColor())), "Predicted landing (ring = uncertainty)"],
    [swatchIcon(burstSvg("#e5484d", "#8c1d22")), "Burst (hollow = predicted)"],
    [swatchIcon(rocketSvg), "Launch site"],
    [swatchLine(trackColor(), "", 2), "Flown track"],
    [swatchLine(sourceColor("measured"), "6,4", 2), "Predicted path · measured winds"],
    [swatchLine(sourceColor("gfs"), "6,4", 2), "Predicted path · GFS forecast"],
    [swatchLine(sourceColor("extrapolation"), "6,4", 2), "Predicted path · extrapolated"],
    [swatchLine(color("--watch"), "5,4", 3), "Watched location"],
    [swatchLine(color("--outlook"), "3,5", 2), "Outlook: future launch landing"],
  ];
  return rows.map(([sw, t]) => `<li>${sw}<span>${t}</span></li>`).join("");
}
const LayersControl = L.Control.extend({
  options: { position: "topright" },
  onAdd() {
    const el = L.DomUtil.create("div", "map-layers");
    const open = pref.get(OPEN_KEY, false);
    el.innerHTML = `
      <button type="button" class="ml-toggle" aria-expanded="${open}" aria-controls="ml-body">
        <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1 15 5 8 9 1 5z" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/><path d="M1 8l7 4 7-4M1 11l7 4 7-4" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></svg>
        <span>Layers &amp; legend</span></button>
      <div class="ml-body" id="ml-body" ${open ? "" : "hidden"}>
        ${LAYER_GROUPS.map(([title, items]) => `
          <fieldset><legend>${title}</legend>
            ${items.map(([name]) => `<label><input type="checkbox" data-layer="${esc(name)}"
               ${savedLayers[name] === false ? "" : "checked"}> ${esc(name)}${name === "Outlook"
               ? ` <span class="ml-note">(on the Outlook tab)</span>` : ""}</label>`).join("")}
          </fieldset>`).join("")}
        <details class="ml-legend"><summary>Legend</summary><ul></ul></details>
      </div>`;
    L.DomEvent.disableClickPropagation(el);
    L.DomEvent.disableScrollPropagation(el);
    const body = el.querySelector(".ml-body"), btn = el.querySelector(".ml-toggle");
    btn.addEventListener("click", () => {
      const now = body.hidden;
      body.hidden = !now;
      btn.setAttribute("aria-expanded", String(now));
      pref.set(OPEN_KEY, now);
    });
    // built on open, so it shows the configured [colors]
    el.querySelector("details").addEventListener("toggle", (e) => {
      if (e.target.open) e.target.querySelector("ul").innerHTML = legendHtml();
    });
    const byName = new Map(LAYER_GROUPS.flatMap(([, items]) => items));
    el.addEventListener("change", (e) => {
      const name = e.target.dataset.layer;
      if (!name) return;
      const g = byName.get(name);
      if (name === "Outlook") { outlookWanted = e.target.checked; syncOutlook(); }
      else if (e.target.checked) map.addLayer(g); else map.removeLayer(g);
      const state = {};
      for (const [n, layer] of byName) state[n] = n === "Outlook" ? outlookWanted : map.hasLayer(layer);
      pref.set(LAYERS_KEY, state);
    });
    return el;
  },
});
new LayersControl().addTo(map);

// ---- popup survival across rebuilds ---------------------------------------
// clearLayers() during a rebuild destroys the layer whose popup is open,
// which would close the popup - on a live sonde that happened seconds after
// clicking it. Instead the open popup survives the rebuild: its doomed source
// layer is disarmed, and afterwards the rebuilt layer with the same identity
// key adopts it - fresh content and position, no close/open blink.
let openKey = null, openPop = null;
map.on("popupopen", (e) => {
  openPop = e.popup;
  openKey = e.popup._source?._featureKey ?? null;
});
map.on("popupclose", () => { openPop = null; openKey = null; });
const keyed = (layer, key) => { layer._featureKey = key; return layer; };
const byKey = (key) => {
  for (const g of [launchLayer, trackLayer, flightLayer, pathLayer,
                   predLayer, landingLayer, outlookLayer]) {
    if (!map.hasLayer(g) && g !== outlookLayer) continue;
    let hit = null;
    g.eachLayer((l) => { if (l._featureKey === key) hit = l; });
    if (hit) return hit;
  }
  return null;
};
const adoptPopup = (pop, key) => {
  const hit = byKey(key);
  if (!hit) return false;
  const fresh = hit.getPopup().getContent();
  hit._popup = pop;
  pop._source = hit;
  if (fresh !== pop.getContent()) pop.setContent(fresh);
  if (hit.getLatLng) pop.setLatLng(hit.getLatLng());  // follow a moved marker
  return true;
};

// ---- selection (panel -> map) ---------------------------------------------
// Pan to a sonde and open its popup; falls back to its predicted landing.
// Returns false if neither is on the map (e.g. its layer is hidden).
const panOpts = () => ({ animate: !reducedMotion(), duration: .5 });
export function selectFlight(serial) {
  const m = byKey(`flight:${serial}`) || byKey(`pred:${serial}`) || byKey(`landing:${serial}`);
  if (!m) return false;
  map.setView(m.getLatLng(), Math.max(map.getZoom(), 8), panOpts());
  m.openPopup();
  return true;
}
export function selectOutlook(siteId, launchTime) {
  const m = byKey(`outlook:${siteId}:${launchTime}`);
  if (!m || !map.hasLayer(outlookLayer)) return false;
  map.setView(m.getLatLng(), Math.max(map.getZoom(), 7), panOpts());
  m.openPopup();
  return true;
}
export function focusPoint(lat, lon, zoom = 9) {
  map.setView([lat, lon], Math.max(map.getZoom(), zoom), panOpts());
}

// Popup buttons ("Details") live inside the map container; hand them to the panel.
map.getContainer().addEventListener("click", (e) => {
  const b = e.target.closest("[data-select]");
  if (!b) return;
  e.preventDefault();
  mapEvents.dispatchEvent(new CustomEvent("details", { detail: { serial: b.dataset.select } }));
});

const flightLabel = (p) =>
  `Sonde ${p.serial}, ${String(p.state || "").toLowerCase()}, ${fnum((p.alt || 0) / 1000, 1)} km`;
const detailsBtn = (serial) =>
  `<div class="popup-actions"><button type="button" class="tiny secondary" data-select="${esc(serial)}">Details</button></div>`;

// SSE "flights" doorbells arrive ~1/s while anything is aloft, and every one
// used to refetch + rebuild the whole map: single-flight (no overlapping or
// out-of-order paints) and at most one rebuild per MAP_MIN_GAP_MS.
const MAP_MIN_GAP_MS = 5000;
export const refreshMap = coalesced(refreshMapNow, { minGapMs: MAP_MIN_GAP_MS });
let didFit = savedView !== null;  // a remembered view beats the auto-fit
let lastMapJson = "";
async function refreshMapNow() {
  const fc = await api("/api/map");
  // Rebuilding every layer is the expensive part; skip it entirely when
  // nothing on the map has changed since last refresh.
  const fcJson = JSON.stringify(fc);
  if (fcJson === lastMapJson) return;
  lastMapJson = fcJson;
  const pop = openKey ? openPop : null, popKey = openKey;
  if (pop) pop._source._popup = null;
  launchLayer.clearLayers(); trackLayer.clearLayers();
  flightLayer.clearLayers(); pathLayer.clearLayers(); predLayer.clearLayers();
  landingLayer.clearLayers(); subLayer.clearLayers(); outlookLayer.clearLayers();
  const pts = [];
  const select = (serial) => () =>
    mapEvents.dispatchEvent(new CustomEvent("select", { detail: { serial } }));
  for (const f of fc.features) {
    const p = f.properties;
    if (p.kind === "track") {
      // solid line of where the sonde has actually flown (launch → now)
      const line = f.geometry.coordinates.map(([lon, lat]) => [lat, lon]);
      keyed(cased((o) => L.polyline(line, o), { color: trackColor(), weight:2,
        opacity: cssNum("--track-opacity") }, trackLayer), `track:${p.serial}`).bindPopup(
        `<b>${esc(p.serial)}</b> flown track`);
      if (p.burst_lat != null)
        keyed(L.marker([p.burst_lat, p.burst_lon], { icon: burstIcon, keyboard: false }),
              `burst:${p.serial}`).bindPopup(
          `<b>${esc(p.serial)}</b> burst<br>${fnum(p.burst_lat,5)}, ${fnum(p.burst_lon,5)}`
          + `<br>${fnum(p.burst_alt,0)} m`
        ).addTo(trackLayer);
      for (const ll of line) pts.push(ll);
      continue;
    }
    if (p.kind === "path") {
      const line = f.geometry.coordinates.map(([lon, lat]) => [lat, lon]);
      keyed(cased((o) => L.polyline(line, o), { color: sourceColor(p.source), weight:2,
        opacity: cssNum("--path-opacity"), dashArray:"6,6" }, pathLayer), `path:${p.serial}`).bindPopup(
        `<b>${esc(p.serial)}</b> predicted path<br>${esc(p.source)} winds · lands ${clock(p.eta)}`);
      if (p.burst_lat != null)
        keyed(L.marker([p.burst_lat, p.burst_lon], { icon: predBurstIcon(), keyboard: false }),
              `predburst:${p.serial}`).bindPopup(
          `<b>${esc(p.serial)}</b> predicted burst<br>${fnum(p.burst_lat,5)}, ${fnum(p.burst_lon,5)}`
          + `<br>~${fnum(p.burst_alt,0)} m`
        ).addTo(pathLayer);
      for (const ll of line) pts.push(ll);
      continue;
    }
    if (p.kind === "outlook_path") {
      // hypothetical future flight - not in pts: the initial fit frames live
      // activity, not a horizon of maybes
      if (p.p_max != null && p.p_max < OUTLOOK_MIN_P) continue;
      const line = f.geometry.coordinates.map(([lon, lat]) => [lat, lon]);
      L.polyline(line, { color: color("--outlook-path"), weight:1.5, interactive: false,
        opacity: cssNum("--outlook-path-opacity"), dashArray:"3,7" }).addTo(outlookLayer);
      continue;
    }
    const [lon, lat] = f.geometry.coordinates;  // GeoJSON is [lon, lat]
    if (p.kind === "launch") {
      keyed(L.marker([lat, lon], { icon: launchIcon, keyboard: false }), `launch:${p.serial}`).bindPopup(
        `<b>${esc(p.serial)}</b> launch site<br>${fnum(lat,5)}, ${fnum(lon,5)}`
        + `<br>first heard ${clock(p.first_seen)}`
      ).addTo(launchLayer);
      pts.push([lat, lon]);
    } else if (p.kind === "flight") {
      named(keyed(L.marker([lat, lon], { icon: flightIcon(p.state) }), `flight:${p.serial}`),
            flightLabel(p)).bindPopup(
        `<b>${esc(p.serial)}</b> (${esc(p.ftype||"?")})<br>${esc(p.state)} · ${fnum(p.alt,0)} m`
        + `<br><a href="https://sondehub.org/${encodeURIComponent(p.serial)}" target="_blank" rel="noopener noreferrer">SondeHub track ↗</a>`
        + detailsBtn(p.serial)
      ).on("click", select(p.serial)).addTo(flightLayer);
      pts.push([lat, lon]);
    } else if (p.kind === "prediction") {
      cased((o) => ringPolygon(lat, lon, (p.uncertainty_radius_km||0)*1000, o), {
        color: predColor(), weight:1, interactive: false,
        fillOpacity: cssNum("--prediction-fill-opacity") }, predLayer);
      named(keyed(L.marker([lat, lon], { icon: predIcon() }), `pred:${p.serial}`),
            `Predicted landing of ${p.serial}`).bindPopup(
        `<b>${esc(p.serial)}</b> predicted landing<br>${fnum(lat,5)}, ${fnum(lon,5)}`
        + `<br>lands ${clock(p.eta)} · ±${fnum(p.uncertainty_radius_km,1)} km · ${esc(p.source)}`
        + detailsBtn(p.serial)
      ).on("click", select(p.serial)).addTo(predLayer);
      pts.push([lat, lon]);
    } else if (p.kind === "landing") {
      keyed(L.circleMarker([lat, lon], landingStyle()), `landing:${p.serial}`).bindPopup(
        `<b>${esc(p.serial)}</b> (${esc(p.ftype||"?")}) landed<br>${fnum(lat,5)}, ${fnum(lon,5)}`
        + `<br>${clock(p.landed_at)} · ${fnum(p.alt,0)} m · ${esc(p.detected_by||"")}`
        + detailsBtn(p.serial)
      ).addTo(landingLayer);
      pts.push([lat, lon]);
    } else if (p.kind === "outlook") {
      // hypothetical future launch's predicted landing: dashed uncertainty
      // circle + crosshair in the outlook color
      if ((p.p_max || 0) < OUTLOOK_MIN_P) continue;
      const c = color("--outlook");
      cased((o) => ringPolygon(lat, lon, (p.radius_km||0)*1000, o), {
        color: c, weight:1, dashArray:"4,6", interactive: false,
        fillColor: c, fillOpacity: cssNum("--outlook-fill-opacity") }, outlookLayer);
      keyed(L.marker([lat, lon], { icon: svgIcon(targetSvg(c), 26, 26, [13, 13], [0, -12]),
                                   keyboard: false }),
            `outlook:${p.site_id}:${p.launch_time}`).bindPopup(
        `<b>${esc(p.site_name || p.site_id)}</b> launch ${clock(p.launch_time)}`
        + `<br>lands ~${clock(p.eta)} · ±${fnum(p.radius_km,0)} km`
        + `<br>${Math.round((p.p_max||0)*100)}% chance of landing in a watched area`
      ).on("click", () => mapEvents.dispatchEvent(new CustomEvent("outlook",
          { detail: { site_id: p.site_id, launch_time: p.launch_time } })))
       .addTo(outlookLayer);
    } else if (p.kind === "subscriber") {
      // pure range ring - non-interactive so clicks pass through to sondes
      // underneath; inactive rings stay a fixed "disabled" gray
      const ringColor = p.active ? color("--watch") : "#5a6a7a";
      cased((o) => ringPolygon(lat, lon, (p.radius_km||0)*1000, o), {
        color: ringColor, weight: p.active ? 3 : 1.5, dashArray:"5,5",
        opacity: p.active ? cssNum("--watch-opacity") : .5,
        fillColor: ringColor,
        fillOpacity: p.active ? cssNum("--watch-fill-opacity") : .04,
        interactive:false }, subLayer);
      pts.push([lat, lon]);
    }
  }
  if (pop && !adoptPopup(pop, popKey)) map.closePopup();  // feature vanished
  if (!didFit && pts.length) { map.fitBounds(pts, { padding:[40,40], maxZoom:10 }); didFit = true; }
}
