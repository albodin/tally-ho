// Alerts + Accuracy tabs: paged server-side histories.
import { $, api, clock, coalesced, esc, fnum, fmtKm, nearestLocation, relEl,
         status, whereText } from "./util.js";
import { data } from "./panel.js";
import { openHistory } from "./history.js";

const PAGE_SIZE = 15;

// Render "‹ Newer  1-15 of 42  Older ›" into `el` and wire the buttons to
// go(newOffset); a failed page fetch surfaces in the status box. Hidden
// entirely while everything fits on one page.
function renderPager(el, { offset, limit, total }, go) {
  if (total <= limit) { el.innerHTML = ""; return; }
  const from = offset + 1, to = Math.min(offset + limit, total);
  el.innerHTML =
    `<button type="button" class="tiny secondary" data-pg="prev" ${offset <= 0 ? "disabled" : ""}>‹ Newer</button>`
    + `<span class="muted">${from}–${to} of ${total}</span>`
    + `<button type="button" class="tiny secondary" data-pg="next" ${to >= total ? "disabled" : ""}>Older ›</button>`;
  const turn = (o) => Promise.resolve().then(() => go(o))
    .catch((e) => status("Page load failed: " + e.message));
  el.querySelector('[data-pg="prev"]').onclick = () => turn(Math.max(0, offset - limit));
  el.querySelector('[data-pg="next"]').onclick = () => turn(offset + limit);
}
// Snap an offset back onto the last page when the history shrank under it.
const clampOffset = (offset, total, page = PAGE_SIZE) =>
  total === 0 ? 0 : Math.min(offset, (Math.ceil(total / page) - 1) * page);

// ---- alerts -----------------------------------------------------------------
const TYPE_LABEL = { INBOUND: "Inbound", UPDATE: "Update", LEFT_AREA: "Moved away",
                     LANDED: "Landed", OUTLOOK: "Outlook", AIRBORNE: "Launched" };
function about(a) {
  if (a.alert_type === "OUTLOOK")
    return `${esc(a.site_name || a.serial.split("@")[0])}<span class="sub">launch ${
      a.launch_time ? esc(clock(a.launch_time)) : esc(a.launch_day)}</span>`;
  if (a.alert_type === "AIRBORNE")
    return `${esc(a.serial)}<span class="sub">from ${esc(a.site_name || "a forecast launch")}</span>`;
  return esc(a.serial);
}
function delivery(a) {
  if (a.delivery === "sent") return `<span class="dlv sent" title="Delivered to ntfy">✓ sent</span>`;
  if (a.delivery === "failed")
    return `<span class="dlv failed" title="${esc(a.delivery_detail || "not delivered")}">✗ failed</span>`;
  if (a.delivery === "pending") return `<span class="dlv pending" title="Queued or retrying">… sending</span>`;
  return `<span class="muted" title="Recorded before delivery tracking existed">-</span>`;
}
let alertsOffset = 0;
async function loadAlerts() {
  const d = await api(`/api/alerts?limit=${PAGE_SIZE}&offset=${alertsOffset}`);
  const clamped = clampOffset(alertsOffset, d.total);
  if (clamped !== alertsOffset) { alertsOffset = clamped; return loadAlerts(); }
  const failed = d.items.filter((a) => a.delivery === "failed").length;
  $("alerts-meta").textContent = d.total
    ? `${d.total} alert${d.total === 1 ? "" : "s"}${failed ? ` · ${failed} failed on this page` : ""}` : "";
  $("alerts").innerHTML = d.total ? d.items.map((a) => `<tr>
    <td>${relEl(a.sent_at)}</td>
    <td><span class="atype ${esc(a.alert_type)}">${esc(TYPE_LABEL[a.alert_type] || a.alert_type)}</span></td>
    <td>${esc(a.subscriber_name || ("#" + a.subscriber_id))}</td>
    <td>${about(a)}</td>
    <td class="num">${a.distance_km == null ? "-" : fmtKm(a.distance_km)}</td>
    <td>${delivery(a)}</td>
  </tr>`).join("")
    : `<tr><td colspan="6" class="empty">No alerts yet. They appear here as soon as one is pushed.</td></tr>`;
  renderPager($("alerts-pager"), { offset: alertsOffset, limit: PAGE_SIZE, total: d.total },
              (o) => { alertsOffset = o; return refreshAlerts.now(); });
}
export const refreshAlerts = coalesced(loadAlerts);

// ---- accuracy ---------------------------------------------------------------
let accOffset = 0, accRows = [];
export const accuracyDayOf = (serial) => accRows.find((r) => r.serial === serial)?.launch_day;
const BUCKETS = ["20-99km", "10-20km", "5-10km", "2-5km", "0-2km"];
const BUCKET_LABEL = { "20-99km": "above 20 km", "10-20km": "10–20 km", "5-10km": "5–10 km",
                       "2-5km": "2–5 km", "0-2km": "below 2 km" };
async function loadAccuracy() {
  const d = await api(`/api/accuracy?limit=${PAGE_SIZE}&offset=${accOffset}`);
  const clamped = clampOffset(accOffset, d.total);
  if (clamped !== accOffset) { accOffset = clamped; return loadAccuracy(); }
  accRows = d.flights;
  const s = d.summary;
  $("acc-stats").innerHTML = s ? `
    <div class="stat"><b>${s.mean_final_error_km == null ? "-" : fnum(s.mean_final_error_km, 2) + " km"}</b>
      <span>mean final error · ${s.n_final ?? 0} followed to the ground</span></div>
    <div class="stat"><b>${s.calibration_rate == null ? "-" : Math.round(s.calibration_rate * 100) + "%"}</b>
      <span>landed inside the ± ring</span></div>
    <div class="stat"><b>${s.n_flights}</b><span>flights scored</span></div>` : "";
  // Typical (median) error by altitude-at-prediction, descent predictions and
  // pre-burst estimates apart: a still-climbing sonde's burst height and chute
  // are guesses, and its error runs several times a falling one's - one mixed
  // list read as "everything is 10 km off".
  const bars = (title, buckets, counts, order) => {
    const present = order.filter((k) => (counts[k] || 0) > 0 && buckets[k] != null);
    if (!present.length) return "";
    const max = Math.max(...present.map((k) => buckets[k] || 0)) || 1;
    return `<div class="muted">${title}</div>` + present.map((k) => `
      <div class="bucket" title="${counts[k]} predictions"><span class="lab">${BUCKET_LABEL[k]}</span>
        <span class="bar" style="width:${Math.max(2, 100 * (buckets[k] || 0) / max)}%"></span>
        <span class="val">${fnum(buckets[k], 1)} km</span></div>`).join("");
  };
  const bk = $("acc-buckets");
  if (s && s.bucket_counts) {
    const pre = s.preburst || {};
    bk.innerHTML =
      bars("Typical error while descending, by altitude when predicted",
           s.bucket_median_error_km || s.bucket_mean_error_km, s.bucket_counts, BUCKETS)
      + bars("Typical error of estimates made before burst, by altitude on the way up",
             pre.bucket_median_error_km || {}, pre.bucket_counts || {}, [...BUCKETS].reverse());
  } else bk.innerHTML = "";
  $("accuracy").innerHTML = d.total ? d.flights.map((r) => {
    const n = nearestLocation(r.truth_lat, r.truth_lon, data.subs);
    return `<tr>
      <td>${esc(r.serial)}<span class="sub">${esc(r.launch_day || "")}</span></td>
      <td>${n ? esc(whereText(n)) : ""}<span class="sub">${fnum(r.truth_lat, 4)}, ${fnum(r.truth_lon, 4)}</span></td>
      <td class="num"${r.truth === "projected" ? ' title="Lost before touchdown: scored against its final prediction"' : ""}>${
        r.final_error_km == null ? (r.truth === "projected" ? "lost in air" : "-") : fnum(r.final_error_km, 2) + " km"}</td>
      <td class="num">${r.n_predictions}</td>
      <td class="num">${r.launch_day ? `<button type="button" class="tiny ghost" data-detail="${esc(r.serial)}"
        data-day="${esc(r.launch_day)}" aria-label="Details for ${esc(r.serial)}">Details</button>` : ""}</td>
    </tr>`;
  }).join("")
    : `<tr><td colspan="5" class="empty">No landings scored yet - predictions are scored once a sonde lands.</td></tr>`;
  renderPager($("acc-pager"), { offset: accOffset, limit: PAGE_SIZE, total: d.total },
              (o) => { accOffset = o; return refreshAccuracy.now(); });
}
export const refreshAccuracy = coalesced(loadAccuracy);

export function initHistories(refreshAll) {
  $("accuracy").addEventListener("click", (e) => {
    const b = e.target.closest("[data-detail]");
    if (b) openHistory(b.dataset.detail, b.dataset.day).catch(() => {});
  });
  $("acc-clear").addEventListener("click", async () => {
    if (!confirm("Clear prediction-accuracy history?\nDeletes all recorded landings and "
                 + "finished flights' prediction records. Active flights are unaffected.")) return;
    try {
      await api("/api/accuracy", { method: "DELETE" });
      status("Accuracy history cleared.", "ok");
      await refreshAll(true);
    } catch (err) { status("Clear failed: " + err.message); }
  });
  $("alerts-clear").addEventListener("click", async () => {
    if (!confirm("Clear the sent-alert history?\nAlerts for flights still in the air "
                 + "are kept so they aren't re-sent.")) return;
    try {
      await api("/api/alerts", { method: "DELETE" });
      status("Alert history cleared.", "ok");
      await refreshAlerts.now();
    } catch (err) { status("Clear failed: " + err.message); }
  });
}
