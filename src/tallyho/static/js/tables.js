// The dashboard tables: pure fetch-and-render, re-run on the 15 s poll.
// Row actions are wired by delegation elsewhere: "history" links (data-hist)
// in history.js, subscriber buttons (data-act) in subscribers.js.
import { $, api, esc, fnum, hhmm } from "./util.js";

// The alerts + accuracy histories grow without bound (and a wide watch area
// can put thousands of launches in the outlook), so those tables are paged
// server-side. One page per fetch keeps the initial load small; the current
// offset lives here so an SSE-driven refetch stays on the same page. The
// outlook pages by launch *site* (each arriving complete with all its
// launches), the histories by row.
const PAGE_SIZE = 10;
// Sites per outlook page - an expanded page is ~5-40 rows depending on how
// many launches the horizon holds per site.
const SITE_PAGE_SIZE = 5;

// Render "‹ Newer  1-10 of 42  Older ›" into `el` and wire the buttons to
// go(newOffset). Labels name the sort direction: the histories page newest →
// older (the default), the outlook soonest → later. Hidden entirely while
// everything fits on one page.
function renderPager(el, { offset, limit, total }, go,
                     [prev, next] = ["‹ Newer", "Older ›"]) {
  if (total <= limit) { el.innerHTML = ""; return; }
  const from = offset + 1, to = Math.min(offset + limit, total);
  el.innerHTML =
    `<button class="tiny secondary" data-pg="prev" ${offset <= 0 ? "disabled" : ""}>${prev}</button>`
    + `<span class="muted">${from}–${to} of ${total}</span>`
    + `<button class="tiny secondary" data-pg="next" ${to >= total ? "disabled" : ""}>${next}</button>`;
  el.querySelector('[data-pg="prev"]').onclick = () => go(Math.max(0, offset - limit));
  el.querySelector('[data-pg="next"]').onclick = () => go(offset + limit);
}

// Snap an offset back onto the last page when the history shrank under it
// (rows aged out, or a "Clear history"); returns the clamped offset.
const clampOffset = (offset, total, page = PAGE_SIZE) =>
  total === 0 ? 0 : Math.min(offset, (Math.ceil(total / page) - 1) * page);

export async function refreshFlights() {
  const rows = await api("/api/flights");
  const tb = $("flights");
  if (!rows.length) { tb.innerHTML = `<tr><td colspan="10" class="empty">No active flights.</td></tr>`; return; }
  tb.innerHTML = rows.map(f => {
    const pr = f.prediction;
    const land = pr ? `<a href="https://www.openstreetmap.org/?mlat=${pr.land_lat}&mlon=${pr.land_lon}#map=11/${pr.land_lat}/${pr.land_lon}" target="_blank">${fnum(pr.land_lat,4)}, ${fnum(pr.land_lon,4)}</a>` : "-";
    return `<tr>
      <td><a href="https://sondehub.org/${encodeURIComponent(f.serial)}" target="_blank">${esc(f.serial)}</a></td>
      <td>${esc(f.type||"?")}</td>
      <td><span class="pill ${esc(f.state)}">${esc(f.state)}</span></td>
      <td>${fnum(f.last_alt,0)} m</td>
      <td>${land}</td>
      <td>${pr ? hhmm(pr.land_eta) : "-"}</td>
      <td>${pr ? "±"+fnum(pr.uncertainty_radius_km,1)+" km" : "-"}</td>
      <td class="muted">${pr ? esc(pr.source) : "-"}</td>
      <td class="muted">${hhmm(f.last_seen)}</td>
      <td><a href="#" data-hist data-serial="${esc(f.serial)}" data-day="${esc(f.launch_day)}">history</a></td>
    </tr>`;
  }).join("");
}

// The busy tag names the stage a refresh is in ("done of total" counts are
// completed work, so they can sit at 0/N while the first item runs). Unknown
// stages and the requested-but-not-started window fall back to the old label.
function outlookBusyLabel(data) {
  if (!data.busy) return "";
  const p = data.progress;
  if (!p) return "recomputing…";
  if (p.stage === "download") return `downloading forecast ${p.done}/${p.total}…`;
  if (p.stage === "sites") return "finding launch sites…";
  if (p.stage === "predict") return `predicting launches ${p.done}/${p.total}…`;
  return "recomputing…";
}

// Collapsed outlook site groups survive rerenders (the 15 s poll and SSE
// refetches rebuild the tbody) and page reloads: the collapsed site_ids live
// in localStorage and the render re-reads them every time.
const COLLAPSED_KEY = "tallyho.outlookCollapsed";
const loadCollapsed = () => {
  try { return new Set(JSON.parse(localStorage.getItem(COLLAPSED_KEY)) || []); }
  catch { return new Set(); }
};
const saveCollapsed = (set) => {
  try { localStorage.setItem(COLLAPSED_KEY, JSON.stringify([...set])); } catch { /* ignore */ }
};

let outlookOffset = 0, outlookData = null;

// Rebuild the grouped tbody from the last /api/outlook payload: one clickable
// header row per site (caret, name, summary), its launches beneath - omitted
// entirely while the site is collapsed, with the best probability folded into
// the summary so nothing actionable is hidden.
function renderOutlookRows(data) {
  const collapsed = loadCollapsed();
  $("outlook").innerHTML = data.sites.map(s => {
    const folded = collapsed.has(s.site_id);
    const summary = `· ${s.n_launches} launch${s.n_launches === 1 ? "" : "es"}`
      + ` · next ${hhmm(s.rows[0].launch_time)}`
      + (folded ? ` · best ${Math.round(s.p_max * 100)}%` : "");
    const head = `<tr class="group-row" data-site="${esc(s.site_id)}">
      <td colspan="6"><span class="caret">${folded ? "▸" : "▾"}</span>${esc(s.site_name || s.site_id)}
        <span class="muted">${summary}</span></td>
    </tr>`;
    if (folded) return head;
    return head + s.rows.map(o => {
      const land = o.land_lat != null
        ? `<a href="https://www.openstreetmap.org/?mlat=${o.land_lat}&mlon=${o.land_lon}#map=11/${o.land_lat}/${o.land_lon}" target="_blank">${fnum(o.land_lat,4)}, ${fnum(o.land_lon,4)}</a>`
        : "-";
      const best = o.probs.length ? o.probs[0] : null;
      return `<tr>
        <td>${hhmm(o.launch_time)}</td>
        <td>${land}</td>
        <td>${hhmm(o.land_eta)}</td>
        <td>${o.radius_km != null ? "±"+fnum(o.radius_km,0)+" km" : "-"}</td>
        <td>${best ? Math.round(best.p*100)+"%" : `<span class="muted">0%</span>`}</td>
        <td class="muted">${best ? esc(best.name) : "-"}</td>
      </tr>`;
    }).join("");
  }).join("");
}

// Fold/unfold on header click, rerendering from the cached payload - no
// refetch. Only header rows carry data-site, so the OSM links in launch rows
// keep working.
$("outlook").addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-site]");
  if (!tr) return;
  const set = loadCollapsed(), id = tr.dataset.site;
  if (!set.delete(id)) set.add(id);
  saveCollapsed(set);
  if (outlookData) renderOutlookRows(outlookData);
});

export async function refreshOutlook() {
  const data = await api(`/api/outlook?limit=${SITE_PAGE_SIZE}&offset=${outlookOffset}`);
  // If we're parked past the (now shorter) end, drop to the last page and refetch.
  const clamped = clampOffset(outlookOffset, data.total, SITE_PAGE_SIZE);
  if (clamped !== outlookOffset) { outlookOffset = clamped; return refreshOutlook(); }
  const meta = $("outlook-meta");
  // server-authoritative button state: disabled while a refresh is in flight,
  // in every open tab - the worker rings the "outlook" SSE event on both busy
  // transitions (and "outlook_progress" per stage tick), so this refetch
  // re-enables it when the pass finishes
  $("outlook-refresh").disabled = !!data.busy;
  const busyLabel = outlookBusyLabel(data);
  const busyNote = busyLabel ? " · " + busyLabel : "";
  if (!data.total) {
    $("outlook").innerHTML = `<tr><td colspan="6" class="empty">No upcoming launches - the outlook is disabled, still computing, or no launch sites are near your watched locations.</td></tr>`;
    meta.textContent = busyLabel;
    renderPager($("outlook-pager"), { offset: 0, limit: SITE_PAGE_SIZE, total: 0 });
    return;
  }
  // staleness hint: which forecast cycle these came from, computed when
  meta.textContent = `GFS cycle ${hhmm(data.gfs_cycle)} · computed ${hhmm(data.computed_at)}` + busyNote;
  // Only a page that provably holds the whole site set may prune collapsed
  // ids for sites that no longer exist - a partial page proves nothing about
  // the sites on other pages.
  if (outlookOffset === 0 && data.total <= SITE_PAGE_SIZE) {
    const ids = new Set(data.sites.map(s => s.site_id));
    const set = loadCollapsed(), kept = new Set([...set].filter(id => ids.has(id)));
    if (kept.size !== set.size) saveCollapsed(kept);
  }
  outlookData = data;
  renderOutlookRows(data);
  renderPager($("outlook-pager"), { offset: outlookOffset, limit: SITE_PAGE_SIZE, total: data.total },
              (o) => { outlookOffset = o; refreshOutlook(); }, ["‹ Sooner", "Later ›"]);
}

let alertsOffset = 0;
export async function refreshAlerts() {
  const data = await api(`/api/alerts?limit=${PAGE_SIZE}&offset=${alertsOffset}`);
  // If we're parked past the (now shorter) end, drop to the last page and refetch.
  const clamped = clampOffset(alertsOffset, data.total);
  if (clamped !== alertsOffset) { alertsOffset = clamped; return refreshAlerts(); }
  const tb = $("alerts");
  if (!data.total) {
    tb.innerHTML = `<tr><td colspan="6" class="empty">No alerts yet.</td></tr>`;
    renderPager($("alerts-pager"), { offset: 0, limit: PAGE_SIZE, total: 0 });
    return;
  }
  tb.innerHTML = data.items.map(a => `<tr>
    <td class="muted">${hhmm(a.sent_at)}</td>
    <td>${esc(a.alert_type)}</td>
    <td>${esc(a.subscriber_name||("#"+a.subscriber_id))}</td>
    <td>${esc(a.serial)}</td>
    <td>${a.distance_km==null?"-":fnum(a.distance_km,1)+" km"}</td>
    <td>${a.land_lat==null?"-":fnum(a.land_lat,4)+", "+fnum(a.land_lon,4)}</td>
  </tr>`).join("");
  renderPager($("alerts-pager"), { offset: alertsOffset, limit: PAGE_SIZE, total: data.total },
              (o) => { alertsOffset = o; refreshAlerts(); });
}

export async function refreshSubs() {
  const rows = await api("/api/subscribers");
  const tb = $("subs");
  if (!rows.length) { tb.innerHTML = `<tr><td colspan="7" class="empty">No watched locations yet - add one below.</td></tr>`; return; }
  tb.innerHTML = rows.map(s => `<tr>
    <td>${esc(s.name)}</td>
    <td>${fnum(s.lat,4)}, ${fnum(s.lon,4)}</td>
    <td>${fnum(s.radius_km,0)} km</td>
    <td class="muted">${s.notify ? esc(s.ntfy_server)+"/"+esc(s.ntfy_topic) : "watch-only (no ntfy)"}</td>
    <td class="muted">${esc(s.ntfy_token_ref||"-")}</td>
    <td>${s.active ? '<span class="ok">yes</span>' : '<span class="muted">no</span>'}</td>
    <td style="white-space:nowrap">
      <button class="tiny secondary" data-act="edit" data-id="${s.id}">Edit</button>
      <button class="tiny secondary" data-act="toggle" data-id="${s.id}" data-active="${s.active}">${s.active?"Deactivate":"Activate"}</button>
      <button class="tiny danger" data-act="del" data-id="${s.id}">Delete</button>
    </td>
  </tr>`).join("");
}

let accOffset = 0;
export async function refreshAccuracy() {
  const data = await api(`/api/accuracy?limit=${PAGE_SIZE}&offset=${accOffset}`);
  const clamped = clampOffset(accOffset, data.total);
  if (clamped !== accOffset) { accOffset = clamped; return refreshAccuracy(); }
  const sum = data.summary, tb = $("accuracy");
  $("acc-summary").textContent = sum
    ? `mean final error ${fnum(sum.mean_final_error_km,2)} km · calibration `
      + `${sum.calibration_rate==null?"-":Math.round(sum.calibration_rate*100)+"%"} `
      + `· ${sum.n_flights} flight(s)`
    : "";
  // Error by altitude-at-prediction (high → low): predictions are noisy up high
  // and converge as the sonde descends. "Final error" above is just the last,
  // lowest-altitude prediction - this row shows the whole convergence.
  const bkEl = $("acc-buckets");
  if (sum && sum.bucket_mean_error_km) {
    const order = ["20-99km", "10-20km", "5-10km", "2-5km", "0-2km"];
    const chips = order.filter(k => (sum.bucket_counts[k] || 0) > 0).map(k =>
      `${k.replace("km"," km")} alt: <b>${fnum(sum.bucket_mean_error_km[k],1)} km</b>`
      + ` <span class="muted">(n=${sum.bucket_counts[k]})</span>`);
    bkEl.innerHTML = chips.length
      ? "error by altitude-at-prediction - " + chips.join(" · ") : "";
  } else { bkEl.innerHTML = ""; }
  if (!data.total) {
    tb.innerHTML = `<tr><td colspan="5" class="empty">No landings scored yet - predictions are scored once a sonde lands.</td></tr>`;
    renderPager($("acc-pager"), { offset: 0, limit: PAGE_SIZE, total: 0 });
    return;
  }
  tb.innerHTML = data.flights.map(r => `<tr>
    <td><a href="https://sondehub.org/${encodeURIComponent(r.serial)}" target="_blank">${esc(r.serial)}</a></td>
    <td><a href="https://www.openstreetmap.org/?mlat=${r.truth_lat}&mlon=${r.truth_lon}#map=12/${r.truth_lat}/${r.truth_lon}" target="_blank">${fnum(r.truth_lat,4)}, ${fnum(r.truth_lon,4)}</a></td>
    <td>${r.final_error_km==null?"-":fnum(r.final_error_km,2)+" km"}</td>
    <td class="muted">${r.n_predictions}</td>
    <td>${r.launch_day ? `<a href="#" data-hist data-serial="${esc(r.serial)}" data-day="${esc(r.launch_day)}">history</a>` : ""}</td>
  </tr>`).join("");
  renderPager($("acc-pager"), { offset: accOffset, limit: PAGE_SIZE, total: data.total },
              (o) => { accOffset = o; refreshAccuracy(); });
}
