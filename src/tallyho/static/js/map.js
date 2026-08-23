// The Leaflet map: layers, drawn icons and the 15 s rebuild (refreshMap).
// Leaflet itself is vendored (static/vendor/leaflet) and loaded as a classic
// script before the modules, so `L` is a global here.
import { api, cssNum, cssVar, esc, fnum, hhmm } from "./util.js";

// preferCanvas: tracks/paths/circles render to one canvas instead of an SVG
// node per shape - SVG re-projection of thousands of points is what made
// zooming laggy.
export const map = L.map("map", { worldCopyJump: true, preferCanvas: true });

// The view (center + zoom) is a per-browser preference too: restored from
// localStorage instead of the default world view, and saved on every moveend
// (zooms end with one as well). Registered *after* the initial setView so
// that one doesn't persist the default. A restored view also suppresses the
// one-time auto-fit to the current features in refreshMap (didFit below).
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
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19, attribution: "© OpenStreetMap",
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
// per-sonde prediction-history overlay - refreshMap never clears it (like the
// subscriber form's draft layer), so an open history trail survives the 15 s
// map rebuilds
export const historyLayer = L.layerGroup().addTo(map);
const overlays = {
  "Launch sites": launchLayer, "Flown tracks": trackLayer, "Sondes": flightLayer,
  "Predicted paths": pathLayer, "Predicted landings": predLayer,
  "Actual landings": landingLayer, "Watched locations": subLayer,
  "Outlook": outlookLayer, "Prediction history": historyLayer
};

// Overlay visibility is a per-browser preference, so it lives in
// localStorage (keyed by the control's label; a layer missing from the saved
// state defaults to visible, so newly added overlays never start hidden).
// Storage can be absent or throw (private windows, blocked site data) - then
// everything simply stays on. Hidden layers are removed *before* the control
// is built so its checkboxes start out consistent with the map.
const LAYERS_KEY = "tallyho.mapLayers";
const loadLayerState = () => {
  try { return JSON.parse(localStorage.getItem(LAYERS_KEY)) || {}; }
  catch { return {}; }
};
const saveLayerState = () => {
  const state = {};
  for (const [name, g] of Object.entries(overlays)) state[name] = map.hasLayer(g);
  try { localStorage.setItem(LAYERS_KEY, JSON.stringify(state)); } catch { /* ignore */ }
};
const saved = loadLayerState();
for (const [name, g] of Object.entries(overlays)) {
  if (saved[name] === false) map.removeLayer(g);
}
L.control.layers(null, overlays, { collapsed: false }).addTo(map);
map.on("overlayadd overlayremove", saveLayerState);

// Map colors are read at *draw* time, not module load: the CSS variables
// (dashboard.css fallbacks) are overwritten by the configured [colors]
// palette from /api/config, which arrives after this module is evaluated
// (see dashboard.js loadConfig).
const SOURCE_VAR = { measured: "--path-measured", gfs: "--path-gfs",
                     extrapolation: "--path-extrapolation" };
// dashed predicted path + prediction-history dots, colored by wind source;
// unknown sources fall back to the prediction color
export const sourceColor = (src) => cssVar(SOURCE_VAR[src] || "--prediction");
// solid line = where the sonde has actually been (vs the dashed predicted path)
export const trackColor = () => cssVar("--track");
export const predColor = () => cssVar("--prediction");
// actual-landing dot, shared with the history overlay
export const landingStyle = () => {
  const c = cssVar("--landing");
  return { radius:5, color:c, weight:2, fillColor:c,
           fillOpacity: cssNum("--landing-fill-opacity") };
};

// Kilometer-scale range rings are polygons, not L.circle: the canvas renderer
// never clips circles, so once zoomed well inside one, a dashed ring's dash
// pattern is still rasterized along the FULL circumference (megapixels of
// off-screen arc) on every redraw - that made high zoom laggy. Polygons go
// through Leaflet's viewport clipping, so only the visible arc is stroked.
// Vertices come from the spherical destination-point formula (a true
// ground-distance ring); longitudes are left unwrapped so a ring straddling
// the antimeridian stays contiguous. smoothFactor:0 because Leaflet's default
// per-zoom simplification (~1px tolerance) collapses a small on-screen ring
// to a visibly cornered ~12-gon when zoomed out; 120 unsimplified vertices
// are cheap to stroke.
const RING_VERTICES = 120;
export const ringLatLngs = (lat, lon, radiusM) => {
  const d = radiusM / 6371000, la = lat * Math.PI / 180;
  const sinLa = Math.sin(la), cosLa = Math.cos(la);
  const sinD = Math.sin(d), cosD = Math.cos(d);
  const pts = [];
  for (let i = 0; i < RING_VERTICES; i++) {
    const th = 2 * Math.PI * i / RING_VERTICES;
    const la2 = Math.asin(sinLa * cosD + cosLa * sinD * Math.cos(th));
    const dLon = Math.atan2(Math.sin(th) * sinD * cosLa,
                            cosD - sinLa * Math.sin(la2));
    pts.push([la2 * 180 / Math.PI, lon + dLon * 180 / Math.PI]);
  }
  return pts;
};
export const ringPolygon = (lat, lon, radiusM, opts) =>
  L.polygon(ringLatLngs(lat, lon, radiusM), { smoothFactor: 0, ...opts });

// ---- drawn SVG icons (consistent everywhere, unlike OS emoji fonts) ----
// The fills inside are illustration colors (balloon shades, parachute canvas),
// not theme - they stay literal.
const svgIcon = (svg, w, h, anchor, popup) => L.divIcon({
  className: "svg-icon", html: svg, iconSize: [w, h],
  iconAnchor: anchor, popupAnchor: popup,
});
// balloon + payload box; the GPS fix is the payload, so anchor there
const balloonSvg = (fill, stroke) =>
  `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="30" viewBox="0 0 24 30">
    <ellipse cx="12" cy="9" rx="7" ry="8" fill="${fill}" stroke="${stroke}" stroke-width="1.2"/>
    <ellipse cx="9.5" cy="6" rx="2.2" ry="3" fill="#fff" opacity=".25"/>
    <path d="M12 17 l-1.6 2.2 h3.2 z" fill="${stroke}"/>
    <line x1="12" y1="19.2" x2="12" y2="23.5" stroke="#5b6878" stroke-width="1"/>
    <rect x="9.6" y="23.5" width="4.8" height="4.5" rx="1" fill="#dbe4ee" stroke="#5b6878" stroke-width="1"/>
  </svg>`;
const parachuteSvg =
  `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="28" viewBox="0 0 24 28">
    <path d="M2.5 11 a9.5 8.5 0 0 1 19 0 z" fill="#ffb454" stroke="#a05a12" stroke-width="1.2"/>
    <path d="M2.5 11 L9.7 20.5 M12 11 L12 20.5 M21.5 11 L14.3 20.5" stroke="#a05a12" stroke-width=".9" fill="none"/>
    <rect x="9.6" y="20.5" width="4.8" height="4.8" rx="1" fill="#dbe4ee" stroke="#5b6878" stroke-width="1"/>
  </svg>`;
const landedPinSvg =
  `<svg xmlns="http://www.w3.org/2000/svg" width="22" height="28" viewBox="0 0 22 28">
    <path d="M11 1.5 C5.8 1.5 1.8 5.6 1.8 10.7 c0 6.8 9.2 15.6 9.2 15.6 s9.2-8.8 9.2-15.6 C20.2 5.6 16.2 1.5 11 1.5 z"
          fill="#39b362" stroke="#1c6e3a" stroke-width="1.2"/>
    <path d="M7 10.5 l2.6 2.8 L15 7.6" fill="none" stroke="#fff" stroke-width="2"
          stroke-linecap="round" stroke-linejoin="round"/>
  </svg>`;
const rocketSvg =
  `<svg xmlns="http://www.w3.org/2000/svg" width="22" height="30" viewBox="0 0 22 30">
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
// validated to 6-digit "#rrggbb" (settings_meta)
const targetSvg = (c) =>
  `<svg xmlns="http://www.w3.org/2000/svg" width="26" height="26" viewBox="0 0 26 26">
    <circle cx="13" cy="13" r="9" fill="${c}2e" stroke="${c}" stroke-width="2"/>
    <circle cx="13" cy="13" r="3.2" fill="${c}"/>
    <path d="M13 1 v5 M13 20 v5 M1 13 h5 M20 13 h5" stroke="${c}" stroke-width="2" stroke-linecap="round"/>
  </svg>`;
// balloon-pop starburst, marking where the ascent ends and the fall begins
const burstSvg = (fill, stroke) =>
  `<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 18 18">
    <path d="M9 1 L10.3 5.8 L14.7 3.3 L12.2 7.7 L17 9 L12.2 10.3 L14.7 14.7 L10.3 12.2 L9 17 L7.7 12.2 L3.3 14.7 L5.8 10.3 L1 9 L5.8 7.7 L3.3 3.3 L7.7 5.8 Z"
          fill="${fill}" stroke="${stroke}" stroke-width="1" stroke-linejoin="round"/>
  </svg>`;
const FLIGHT_ICONS = {
  ASCENT: svgIcon(balloonSvg("#e5484d", "#8c1d22"), 24, 30, [12, 26], [0, -24]),
  FLOAT:  svgIcon(balloonSvg("#a78bfa", "#6d4fc4"), 24, 30, [12, 26], [0, -24]),
  DESCENT: svgIcon(parachuteSvg, 24, 28, [12, 23], [0, -21]),
  LANDED: svgIcon(landedPinSvg, 22, 28, [11, 27], [0, -25]),
};
const flightIcon = (state) => FLIGHT_ICONS[state] || FLIGHT_ICONS.ASCENT;
const launchIcon = svgIcon(rocketSvg, 22, 30, [11, 28], [0, -26]);
// predicted landing spot - a crosshair, not Leaflet's oversized default pin.
// Built per draw (like predBurstIcon) so it follows the configured color.
export const predIcon = () => svgIcon(targetSvg(predColor()), 26, 26, [13, 13], [0, -12]);
// burst markers: solid red pop = observed (an illustration color, like the
// balloons); hollow = predicted (on the dashed pre-burst path, matching the
// crosshair's palette)
export const burstIcon = svgIcon(burstSvg("#e5484d", "#8c1d22"), 18, 18, [9, 9], [0, -8]);
const predBurstIcon = () => {
  const c = predColor();
  return svgIcon(burstSvg(`${c}4d`, c), 18, 18, [9, 9], [0, -8]);
};

// clearLayers() during a rebuild destroys the layer whose popup is open,
// which would close the popup - on a live sonde that happened seconds after
// clicking it. Closing + re-opening visibly flickers (Leaflet fades the old
// popup out and the new one in), so instead the open popup itself survives
// the rebuild: its doomed source layer is disarmed (so the layer's removal
// can't close it), and afterwards the rebuilt layer with the same identity
// key adopts it - swapping in fresh content and position in place, with no
// close/open cycle to blink.
let openKey = null, openPop = null;
map.on("popupopen", (e) => {
  openPop = e.popup;
  openKey = e.popup._source?._featureKey ?? null;
});
map.on("popupclose", () => { openPop = null; openKey = null; });
const keyed = (layer, key) => { layer._featureKey = key; return layer; };
const adoptPopup = (pop, key) => {
  for (const g of [launchLayer, trackLayer, flightLayer, pathLayer,
                   predLayer, landingLayer, outlookLayer]) {
    let hit = null;
    g.eachLayer((l) => { if (l._featureKey === key) hit = l; });
    if (!hit) continue;
    // the rebuilt layer's freshly bound popup only donates its content; the
    // live popup keeps its DOM. Rewiring _popup/_source makes the layer's
    // click/remove handlers act on the adopted popup and re-anchors it.
    const fresh = hit.getPopup().getContent();
    hit._popup = pop;
    pop._source = hit;
    if (fresh !== pop.getContent()) pop.setContent(fresh);
    if (hit.getLatLng) pop.setLatLng(hit.getLatLng());  // follow a moved marker
    return true;                     // (line popups stay where the user clicked)
  }
  return false;
};

let didFit = savedView !== null;  // a remembered view beats the auto-fit
let lastMapJson = "";
export async function refreshMap() {
  const fc = await api("/api/map");
  // Rebuilding every layer is the expensive part; skip it entirely when
  // nothing on the map has changed since last refresh.
  const fcJson = JSON.stringify(fc);
  if (fcJson === lastMapJson) return;
  lastMapJson = fcJson;
  // keep the open popup alive through the rebuild: nulling the doomed source
  // layer's _popup disarms its remove→closePopup handler, so clearLayers()
  // below removes the layer but leaves the popup on the map for adoptPopup
  const pop = openKey ? openPop : null, popKey = openKey;
  if (pop) pop._source._popup = null;
  launchLayer.clearLayers(); trackLayer.clearLayers();
  flightLayer.clearLayers(); pathLayer.clearLayers(); predLayer.clearLayers();
  landingLayer.clearLayers(); subLayer.clearLayers(); outlookLayer.clearLayers();
  const pts = [];
  for (const f of fc.features) {
    const p = f.properties;
    if (p.kind === "track") {
      // solid line of where the sonde has actually flown (launch → now)
      const line = f.geometry.coordinates.map(([lon, lat]) => [lat, lon]);
      keyed(L.polyline(line, { color: trackColor(), weight:2,
        opacity: cssNum("--track-opacity") }), `track:${p.serial}`).bindPopup(
        `<b>${esc(p.serial)}</b> flown track`
      ).addTo(trackLayer);
      // observed burst point (the track's apogee), once the tracker called it
      if (p.burst_lat != null)
        keyed(L.marker([p.burst_lat, p.burst_lon], { icon: burstIcon }),
              `burst:${p.serial}`).bindPopup(
          `<b>${esc(p.serial)}</b> burst<br>${fnum(p.burst_lat,5)}, ${fnum(p.burst_lon,5)}`
          + `<br>${fnum(p.burst_alt,0)} m`
        ).addTo(trackLayer);
      for (const ll of line) pts.push(ll);
      continue;
    }
    if (p.kind === "path") {
      // GeoJSON LineString: [[lon, lat], ...] → Leaflet [lat, lon]
      const line = f.geometry.coordinates.map(([lon, lat]) => [lat, lon]);
      keyed(L.polyline(line, { color: sourceColor(p.source), weight:2,
        opacity: cssNum("--path-opacity"), dashArray:"6,6" }), `path:${p.serial}`).bindPopup(
        `<b>${esc(p.serial)}</b> predicted path<br>source ${esc(p.source)} · land ${hhmm(p.eta)}`
      ).addTo(pathLayer);
      // pre-burst paths carry their predicted burst point (~ marks an estimate)
      if (p.burst_lat != null)
        keyed(L.marker([p.burst_lat, p.burst_lon], { icon: predBurstIcon() }),
              `predburst:${p.serial}`).bindPopup(
          `<b>${esc(p.serial)}</b> predicted burst<br>${fnum(p.burst_lat,5)}, ${fnum(p.burst_lon,5)}`
          + `<br>~${fnum(p.burst_alt,0)} m`
        ).addTo(pathLayer);
      for (const ll of line) pts.push(ll);
      continue;
    }
    if (p.kind === "outlook_path") {
      // hypothetical future flight: dashed line in its own [colors] color +
      // opacity. Not pushed into pts - the initial fit frames live activity,
      // not a horizon of maybes.
      const line = f.geometry.coordinates.map(([lon, lat]) => [lat, lon]);
      L.polyline(line, { color: cssVar("--outlook-path"), weight:1.5,
        opacity: cssNum("--outlook-path-opacity"), dashArray:"3,7" })
        .addTo(outlookLayer);
      continue;
    }
    const [lon, lat] = f.geometry.coordinates;  // GeoJSON is [lon, lat]
    if (p.kind === "launch") {
      keyed(L.marker([lat, lon], { icon: launchIcon }), `launch:${p.serial}`).bindPopup(
        `<b>${esc(p.serial)}</b> launch site<br>${fnum(lat,5)}, ${fnum(lon,5)}`
        + `<br>first seen ${hhmm(p.first_seen)}`
      ).addTo(launchLayer);
      pts.push([lat, lon]);
    } else if (p.kind === "flight") {
      keyed(L.marker([lat, lon], { icon: flightIcon(p.state) }), `flight:${p.serial}`).bindPopup(
        `<b>${esc(p.serial)}</b> (${esc(p.ftype||"?")})<br>${esc(p.state)} · ${fnum(p.alt,0)} m`
        + `<br><a href="https://sondehub.org/${encodeURIComponent(p.serial)}" target="_blank">track ↗</a>`
      ).addTo(flightLayer);
      pts.push([lat, lon]);
    } else if (p.kind === "prediction") {
      ringPolygon(lat, lon, (p.uncertainty_radius_km||0)*1000, {
        color: predColor(), weight:1,
        fillOpacity: cssNum("--prediction-fill-opacity") }).addTo(predLayer);
      keyed(L.marker([lat, lon], { icon: predIcon() }), `pred:${p.serial}`).bindPopup(
        `<b>${esc(p.serial)}</b> predicted landing<br>${fnum(lat,5)}, ${fnum(lon,5)}`
        + `<br>ETA ${hhmm(p.eta)} · ±${fnum(p.uncertainty_radius_km,1)} km · ${esc(p.source)}`
      ).addTo(predLayer);
      pts.push([lat, lon]);
    } else if (p.kind === "landing") {
      keyed(L.circleMarker([lat, lon], landingStyle()), `landing:${p.serial}`).bindPopup(
        `<b>${esc(p.serial)}</b> (${esc(p.ftype||"?")}) landed<br>${fnum(lat,5)}, ${fnum(lon,5)}`
        + `<br>${hhmm(p.landed_at)} · ${fnum(p.alt,0)} m · ${esc(p.detected_by||"")}`
      ).addTo(landingLayer);
      pts.push([lat, lon]);
    } else if (p.kind === "outlook") {
      // hypothetical future launch's predicted landing: dashed uncertainty
      // circle + crosshair in the outlook color, with launch/probability info
      const c = cssVar("--outlook");
      ringPolygon(lat, lon, (p.radius_km||0)*1000, {
        color: c, weight:1, dashArray:"4,6",
        fillColor: c, fillOpacity: cssNum("--outlook-fill-opacity") })
        .addTo(outlookLayer);
      keyed(L.marker([lat, lon], { icon: svgIcon(targetSvg(c), 26, 26, [13, 13], [0, -12]) }),
            `outlook:${p.site_id}:${p.launch_time}`).bindPopup(
        `<b>${esc(p.site_name || p.site_id)}</b> outlook`
        + `<br>launch ${hhmm(p.launch_time)} · land ${hhmm(p.eta)}`
        + `<br>${fnum(lat,5)}, ${fnum(lon,5)} · ±${fnum(p.radius_km,0)} km`
        + `<br>${Math.round((p.p_max||0)*100)}% inside a watched circle`
      ).addTo(outlookLayer);
    } else if (p.kind === "subscriber") {
      // pure range ring - non-interactive so clicks pass through to sondes
      // underneath; inactive rings stay a fixed "disabled" gray
      const ringColor = p.active ? cssVar("--watch") : "#5a6a7a";
      ringPolygon(lat, lon, (p.radius_km||0)*1000, {
        color: ringColor, weight: p.active ? 3 : 1.5, dashArray:"5,5",
        opacity: p.active ? cssNum("--watch-opacity") : .5,
        fillColor: ringColor,
        fillOpacity: p.active ? cssNum("--watch-fill-opacity") : .04,
        interactive:false }).addTo(subLayer);
      pts.push([lat, lon]);
    }
  }
  if (pop && !adoptPopup(pop, popKey)) map.closePopup();  // feature vanished
  if (!didFit && pts.length) { map.fitBounds(pts, { padding:[40,40], maxZoom:10 }); didFit = true; }
}
