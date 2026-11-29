// Per-sonde detail view (opened inside the side panel, so the map and the
// details are on screen together): summary + actions, the error/drift chart,
// the full prediction log (collapsed), and the map overlay. Distance
// semantics: vs the actual landing once recorded, else vs the current latest
// prediction (drift) - the backend picks and reports which.
import { $, api, clock, coalesced, copyText, cssNum, cssVar, esc, EXT, fnum,
         navUrl, nearestLocation, relEl, whereText } from "./util.js";
import { burstIcon, historyLayer, landingStyle, map, predIcon,
         selectFlight, sourceColor, trackColor } from "./map.js";
import { closeDetailView, data, openDetailView } from "./panel.js";

const LINE = cssVar("--line"), MUTED = cssVar("--muted"),
      ACCENT = cssVar("--accent"), BAD = cssVar("--bad");

let historyKey = null;          // { serial, day } while the view is open
let lastHistJson = "";
// A LANDED flight with its landing recorded can't gain predictions or move -
// once rendered, stop re-fetching (reopening fetches fresh).
let histFinal = false;
// Bumped per fetch: only the newest request may render, so a slow response
// for flight A can't paint (or fit the map) after the user switched to B.
let histSeq = 0;
let lastPts = [];   // the open overlay's points, for "Show on map"
const histDistLabel = (ref) => ref === "landing"
  ? "error vs actual landing" : "drift vs latest prediction";

// concise hover line shared by chart points and map dots
const histTip = (p) => `${clock(p.predicted_at, { seconds: true })} · `
  + `${p.alt_at_pred==null ? "alt -" : fnum(p.alt_at_pred,0)+" m"} · `
  + `${fnum(p.distance_km,2)} km`;

function renderHistChart(preds, ref) {
  const el = $("hist-chart");
  const pts = preds.filter(p => p.distance_km != null && p.predicted_at);
  if (!pts.length) { el.innerHTML = ""; return; }
  const W = 560, H = 190, padL = 40, padR = 40, padT = 18, padB = 24;
  const ts = pts.map(p => Date.parse(p.predicted_at));
  const t0 = Math.min(...ts), t1 = Math.max(...ts);
  // Linear km scale: early high-altitude predictions can sit far out, which
  // compresses the late convergence tail - accepted, it shows the spread honestly.
  const dmax = Math.max(...pts.map(p => p.distance_km)) || 1;
  const x = t => t1 === t0 ? padL + (W - padL - padR) / 2
                           : padL + (W - padL - padR) * (t - t0) / (t1 - t0);
  const y = d => padT + (H - padT - padB) * (1 - d / dmax);
  const grid = [0, dmax / 2, dmax].map(v =>
    `<line x1="${padL}" y1="${y(v)}" x2="${W - padR}" y2="${y(v)}" stroke="${LINE}"/>
     <text x="${padL - 6}" y="${y(v) + 4}" text-anchor="end" font-size="11" fill="${MUTED}">${fnum(v, 1)}</text>`
  ).join("");
  // altitude-at-prediction on its own right-hand scale (km), so the error's
  // convergence can be read against where in the descent each prediction ran
  const apts = pts.filter(p => p.alt_at_pred != null);
  let altLine = "", altAxis = "";
  if (apts.length) {
    const trackC = trackColor();
    const amax = Math.max(...apts.map(p => p.alt_at_pred)) || 1;
    const ya = a => padT + (H - padT - padB) * (1 - a / amax);
    altLine = apts.length > 1 ? `<polyline fill="none" stroke="${trackC}"
      stroke-width="1.2" stroke-dasharray="4,3" opacity=".8"
      points="${apts.map(p => `${x(Date.parse(p.predicted_at))},${ya(p.alt_at_pred)}`).join(" ")}"/>` : "";
    altAxis = [0, amax / 2, amax].map(v =>
      `<text x="${W - padR + 6}" y="${ya(v) + 4}" font-size="11" fill="${trackC}">${fnum(v / 1000, 1)}</text>`
    ).join("") + `<text x="${W - padR}" y="${padT - 6}" text-anchor="end"
      font-size="11" fill="${trackC}">altitude (km)</text>`;
  }
  const line = pts.length > 1 ? `<polyline fill="none" stroke="${ACCENT}" stroke-width="1.5"
    points="${pts.map((p, i) => `${x(ts[i])},${y(p.distance_km)}`).join(" ")}"/>` : "";
  // each dot pairs with a larger invisible hit circle carrying a native
  // <title> tooltip - hover anywhere near a point to read its values
  const dots = pts.map((p, i) =>
    `<g><circle cx="${x(ts[i])}" cy="${y(p.distance_km)}" r="${i === pts.length - 1 ? 4 : 2.5}"
      fill="${sourceColor(p.source)}"/>
    <circle cx="${x(ts[i])}" cy="${y(p.distance_km)}" r="7" fill="transparent"
      ><title>${histTip(p)}</title></circle></g>`).join("");
  const last = pts[pts.length - 1];
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img"
      aria-labelledby="hist-chart-t"><title id="hist-chart-t">${pts.length} predictions; ${histDistLabel(ref)}
      went from ${fnum(pts[0].distance_km, 1)} km to ${fnum(last.distance_km, 1)} km</title>
    ${grid}${altLine}${line}${dots}${altAxis}
    <text x="${padL}" y="${H - 6}" font-size="11" fill="${MUTED}">${clock(pts[0].predicted_at)}</text>
    <text x="${W - padR}" y="${H - 6}" text-anchor="end" font-size="11" fill="${MUTED}">${clock(last.predicted_at)}</text>
    <text x="${padL}" y="${padT - 6}" font-size="11" fill="${ACCENT}">km ${histDistLabel(ref)}</text>
  </svg>`;
}

function renderHistPanel(d) {
  const state = esc(d.flight.state);
  const preds = d.predictions, latest = preds[preds.length - 1];
  $("detail-title").textContent = `${d.serial}${d.flight.type ? " · " + d.flight.type : ""}`;
  $("detail-state").innerHTML = `<span class="pill ${state}">${state}</span>`;

  // Summary: where it will land / did land, in words first, numbers second.
  const kv = [];
  const pt = d.landing ? [d.landing.land_lat, d.landing.land_lon]
           : latest ? [latest.land_lat, latest.land_lon] : null;
  if (d.landing) {
    const n = nearestLocation(d.landing.land_lat, d.landing.land_lon, data.subs);
    kv.push(["Landed", `${n ? esc(whereText(n)) + " · " : ""}${relEl(d.landing.landed_at)}`]);
    kv.push(["Position", `<code>${fnum(d.landing.land_lat,5)}, ${fnum(d.landing.land_lon,5)}</code>`]);
    if (latest && latest.distance_km != null)
      kv.push(["Final error", `${fnum(latest.distance_km, 2)} km`]);
  } else if (latest) {
    const n = nearestLocation(latest.land_lat, latest.land_lon, data.subs);
    kv.push(["Predicted landing", n ? esc(whereText(n)) : `<code>${fnum(latest.land_lat,4)}, ${fnum(latest.land_lon,4)}</code>`]);
    kv.push(["Lands", `${relEl(latest.land_eta)} <span class="muted">(${clock(latest.land_eta)})</span>`]);
    kv.push(["Uncertainty", `±${fnum(latest.uncertainty_radius_km, 1)} km · ${esc(latest.source)} winds`]);
    if (n) kv.push(["Position", `<code>${fnum(latest.land_lat,4)}, ${fnum(latest.land_lon,4)}</code>`]);
  }
  kv.push(["Predictions", `${preds.length}${d.burst ? ` · burst at ${fnum(d.burst.alt / 1000, 1)} km` : ""}`]);
  $("detail-kv").innerHTML = kv.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");

  const coords = pt ? `${fnum(pt[0], 5)}, ${fnum(pt[1], 5)}` : null;
  $("detail-acts").innerHTML = [
    `<button type="button" class="tiny secondary" data-act="map">Show on map</button>`,
    coords ? `<a class="btn tiny secondary" href="${navUrl(pt[0], pt[1])}" ${EXT}>Navigate ↗</a>` : "",
    coords ? `<button type="button" class="tiny secondary" data-act="copy" data-coords="${coords}">Copy coords</button>` : "",
    `<a class="btn tiny secondary" href="https://sondehub.org/${encodeURIComponent(d.serial)}" ${EXT}>SondeHub ↗</a>`,
  ].join("");

  $("hist-dist-col").textContent = d.distance_reference === "landing" ? "Error" : "Drift";
  $("hist-log-summary").textContent = `All ${preds.length} predictions`;
  const tb = $("hist-rows");
  if (!preds.length) {
    tb.innerHTML = `<tr><td colspan="7" class="empty">No predictions recorded for this flight.</td></tr>`;
  } else {
    // newest first - the latest prediction is what you act on
    tb.innerHTML = [...preds].reverse().map(p => `<tr>
      <td class="muted">${clock(p.predicted_at, { seconds: true })}</td>
      <td class="num">${fnum(p.alt_at_pred,0)} m</td>
      <td>${fnum(p.land_lat,4)}, ${fnum(p.land_lon,4)}</td>
      <td>${clock(p.land_eta)}</td>
      <td class="num">${p.uncertainty_radius_km==null?"-":fnum(p.uncertainty_radius_km,1)}</td>
      <td class="muted">${esc(p.source)}</td>
      <td class="num">${p.distance_km==null?"-":fnum(p.distance_km,2)}</td>
    </tr>`).join("");
  }
  renderHistChart(preds, d.distance_reference);
}

function drawHistoryOverlay(d) {
  historyLayer.clearLayers();
  const preds = d.predictions, n = preds.length, pts = [];
  if (d.track.length > 1) {
    // flown track of a LANDED flight - active flights' tracks are already on the map
    L.polyline(d.track.map(p => [p[0], p[1]]),
      { color: trackColor(), weight:2, opacity: cssNum("--track-opacity") })
      .bindPopup(`<b>${esc(d.serial)}</b> flown track`).addTo(historyLayer);
  }
  if (d.burst) {
    L.marker([d.burst.lat, d.burst.lon], { icon: burstIcon, keyboard: false })
      .bindTooltip(`burst · ${fnum(d.burst.alt,0)} m`).bindPopup(
      `<b>${esc(d.serial)}</b> burst<br>${fnum(d.burst.lat,5)}, ${fnum(d.burst.lon,5)}`
      + `<br>${fnum(d.burst.alt,0)} m`
    ).addTo(historyLayer);
  }
  if (n > 1)
    L.polyline(preds.map(p => [p.land_lat, p.land_lon]),
      { color: MUTED, weight:1.5, opacity:.5, interactive: false }).addTo(historyLayer);
  preds.forEach((p, i) => {
    const fade = .25 + .75 * (n > 1 ? i / (n - 1) : 1);   // older → fainter
    L.circleMarker([p.land_lat, p.land_lon], {
      radius:4, color: sourceColor(p.source), weight:1.5,
      opacity: fade, fillOpacity: .5 * fade,
    }).bindTooltip(histTip(p)).addTo(historyLayer);
    pts.push([p.land_lat, p.land_lon]);
  });
  if (n) {
    const last = preds[n - 1];
    L.marker([last.land_lat, last.land_lon], { icon: predIcon(), keyboard: false })
      .bindTooltip(`latest prediction · ${histTip(last)}`).addTo(historyLayer);
  }
  if (d.landing) {
    const lnd = d.landing;
    L.circleMarker([lnd.land_lat, lnd.land_lon], landingStyle())
      .bindTooltip(`actual landing · ${clock(lnd.landed_at)}`).bindPopup(
      `<b>${esc(d.serial)}</b> actual landing<br>${fnum(lnd.land_lat,5)}, ${fnum(lnd.land_lon,5)}`
      + `<br>${clock(lnd.landed_at)} · ${esc(lnd.detected_by||"")}`
    ).addTo(historyLayer);
    pts.push([lnd.land_lat, lnd.land_lon]);
    if (n) {
      const last = preds[n - 1];
      L.polyline([[last.land_lat, last.land_lon], [lnd.land_lat, lnd.land_lon]],
        { color: BAD, weight:1.5, dashArray:"3,5" })
        .bindTooltip(`final error ${fnum(last.distance_km,2)} km`, { sticky:true }).addTo(historyLayer);
    }
  }
  return pts;
}

// A failed refetch keeps the last good render and says so in the view;
// cleared by the next successful one.
function histError(msg) {
  const el = $("hist-error");
  el.textContent = msg || "";
  el.className = "notice" + (msg ? " err" : "");
}

async function loadHistory(fit) {
  if (!historyKey || histFinal) return;
  const key = historyKey, seq = ++histSeq;
  let d;
  try {
    d = await api(`/api/flights/${encodeURIComponent(key.serial)}/${encodeURIComponent(key.day)}/history`);
  } catch (e) {
    if (seq !== histSeq || historyKey !== key) return;   // superseded meanwhile
    // only a 404 means the flight is gone (history cleared / restart): fold
    // quietly. A 5xx or a dropped connection is transient - keep the view.
    if (e.status === 404) closeHistory();
    else histError(`History refresh failed (${e.message}) - showing the last loaded data.`);
    return;
  }
  if (seq !== histSeq || historyKey !== key) return;
  histError(null);
  histFinal = d.flight.state === "LANDED" && !!d.landing;
  const j = JSON.stringify(d);
  // unchanged data: skip the rebuild so open popups survive
  if (!fit && j === lastHistJson) return;
  lastHistJson = j;
  renderHistPanel(d);
  const pts = drawHistoryOverlay(d);
  lastPts = pts;
  if (fit && pts.length) map.fitBounds(pts, { padding:[40,40], maxZoom:12 });
}
// SSE/poll-driven refetch: single-flight like the other refreshers.
export const refreshHistory = coalesced(() => loadHistory(false));

export async function openHistory(serial, day) {
  const key = { serial, day };
  historyKey = key;
  lastHistJson = ""; histFinal = false;
  histError(null);
  $("detail-title").textContent = serial;
  $("detail-kv").innerHTML = ""; $("detail-acts").innerHTML = ""; $("hist-chart").innerHTML = "";
  $("hist-rows").innerHTML = "";
  openDetailView();
  $("detail-title").focus();
  await loadHistory(true);
}
export function closeHistory() {
  historyKey = null; lastHistJson = ""; histFinal = false;
  histSeq++;   // drop any response still in flight
  histError(null);
  historyLayer.clearLayers();
  closeDetailView();
}
$("hist-close").addEventListener("click", closeHistory);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && historyKey && !e.defaultPrevented
      && !document.querySelector(".leaflet-popup")) closeHistory();
});
$("detail-acts").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-act]");
  if (!b || !historyKey) return;
  if (b.dataset.act === "copy") copyText(b.dataset.coords, b);
  else if (b.dataset.act === "map" && !selectFlight(historyKey.serial) && lastPts.length)
    map.fitBounds(lastPts, { padding:[40,40], maxZoom:12 });
});
