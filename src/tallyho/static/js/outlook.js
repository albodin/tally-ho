// Outlook tab: future launches as a site x launch-time grid of colored
// chances (one row per launch site instead of one row per launch), with the
// unlikely sites hidden by default and a detail box for the picked launch.
import { $, api, clock, coalesced, dayAndTime, esc, fnum, fmtKm, nearestLocation,
         relTime, status, whereText } from "./util.js";
import { mapEvents, selectOutlook } from "./map.js";
import { currentTab, data, showTab } from "./panel.js";

const LIKELY = 0.05;              // below this a cell shows "·"
const LIKELY_KEY = "tallyho.outlookLikelyOnly";
let payload = null, picked = null;   // picked = {site_id, launch_time}
try { $("outlook-likely").checked = localStorage.getItem(LIKELY_KEY) !== "false"; } catch { /* ignore */ }

const pct = (p) => `${Math.round((p || 0) * 100)}%`;
const level = (p) => p >= 0.5 ? "p3" : p >= 0.2 ? "p2" : p >= LIKELY ? "p1" : "";

// The busy tag names the stage a refresh is in ("done of total" counts are
// completed work, so they can sit at 0/N while the first item runs).
function busyLabel(d) {
  if (!d.busy) return "";
  const p = d.progress;
  if (!p) return "recomputing…";
  if (p.stage === "download") return `downloading forecast ${p.done}/${p.total}…`;
  if (p.stage === "sites") return "finding launch sites…";
  if (p.stage === "predict") return `predicting launches ${p.done}/${p.total}…`;
  return "recomputing…";
}
const cycleLabel = (iso) => {
  if (!iso) return "";
  const d = new Date(iso);
  return `GFS ${String(d.getUTCHours()).padStart(2, "0")}Z run`;
};

function emptyState(d) {
  if (d.enabled === false)
    return `<p class="empty">The outlook is off. It simulates the scheduled launches of nearby sites
      on forecast winds and warns you ahead of time.<br>
      <a class="btn tiny secondary" href="/settings#outlook">Turn it on in Settings</a></p>`;
  if (d.busy || !d.computed_at)
    return `<p class="empty">Computing the outlook… ${esc(busyLabel(d))}</p>`;
  if (!data.subs.length)
    return `<p class="empty">Add a watched location first - the outlook looks for launch sites near it.</p>`;
  return `<p class="empty">No launch sites near your watched locations.</p>`;
}

function render() {
  const d = payload;
  if (!d) return;
  const meta = $("outlook-meta");
  $("outlook-refresh").disabled = !!d.busy || d.enabled === false;
  const busy = busyLabel(d);
  meta.textContent = d.total
    ? [cycleLabel(d.gfs_cycle), d.computed_at ? `computed ${relTime(d.computed_at)}` : "", busy]
        .filter(Boolean).join(" · ")
    : busy;
  const thresh = d.notify_probability ?? 0.15;
  const likelyLaunches = d.sites.flatMap((s) => s.rows).filter((r) => r.p_max >= thresh).length;
  const c = $("c-outlook");
  c.hidden = !likelyLaunches;
  c.textContent = likelyLaunches;

  const body = $("outlook-body");
  if (!d.total) {
    body.innerHTML = emptyState(d);
    $("outlook-legend").hidden = true;
    $("outlook-count").textContent = "";
    $("outlook-detail").hidden = true;
    return;
  }
  const likelyOnly = $("outlook-likely").checked;
  const sites = d.sites
    .filter((s) => !likelyOnly || s.p_max >= LIKELY)
    .sort((a, b) => b.p_max - a.p_max
      || Date.parse(a.rows[0].launch_time) - Date.parse(b.rows[0].launch_time)
      || a.site_id.localeCompare(b.site_id));
  $("outlook-count").textContent = `${sites.length} of ${d.total} site${d.total === 1 ? "" : "s"}`
    + (d.total > d.sites.length ? ` (first ${d.sites.length})` : "");
  if (!sites.length) {
    body.innerHTML = `<p class="empty">No launch has a ≥ ${pct(LIKELY)} chance of landing near your
      locations in the forecast window. <button type="button" class="tiny secondary" id="outlook-all">Show all sites</button></p>`;
    $("outlook-legend").hidden = true;
    return;
  }
  const times = [...new Set(sites.flatMap((s) => s.rows.map((r) => r.launch_time)))]
    .sort((a, b) => Date.parse(a) - Date.parse(b));
  const head = times.map((t) => {
    const [day, hm] = dayAndTime(t);
    return `<th scope="col" class="lt">${esc(day)}<span>${esc(hm)}</span></th>`;
  }).join("");
  const rows = sites.map((s) => {
    const byTime = new Map(s.rows.map((r) => [r.launch_time, r]));
    const name = s.site_name || s.site_id;
    const cells = times.map((t) => {
      const r = byTime.get(t);
      if (!r) return `<td class="cell"><span class="none" aria-hidden="true"></span></td>`;
      const best = r.probs[0];
      const on = picked && picked.site_id === s.site_id && picked.launch_time === t;
      const label = `${name}, launch ${clock(t)}: ${pct(r.p_max)} chance of landing`
        + (best && r.p_max > 0 ? ` near ${best.name}` : " near a watched location");
      return `<td class="cell"><button type="button" class="${level(r.p_max)}" data-site="${esc(s.site_id)}"
        data-lt="${esc(t)}" aria-pressed="${on}" aria-label="${esc(label)}" title="${esc(label)}">${
        r.p_max >= LIKELY ? pct(r.p_max) : "·"}</button></td>`;
    }).join("");
    const n = nearestLocation(s.site_lat, s.site_lon, data.subs);
    return `<tr><td class="site" title="${esc(name)}">${esc(name)}${n
      ? `<span class="sub">${esc(whereText(n))}</span>` : ""}</td>${cells}</tr>`;
  }).join("");
  body.innerHTML = `<div class="table-wrap"><table class="ogrid">
    <caption class="sr-only">Chance of each upcoming launch landing near a watched location</caption>
    <thead><tr><th scope="col">Launch site</th>${head}</tr></thead><tbody>${rows}</tbody></table></div>`;
  $("outlook-legend").hidden = false;
  renderDetail();
}

function findRow(siteId, lt) {
  const s = payload?.sites.find((x) => x.site_id === siteId);
  return s ? [s, s.rows.find((r) => r.launch_time === lt)] : [null, null];
}

function renderDetail() {
  const box = $("outlook-detail");
  if (!picked) { box.hidden = true; return; }
  const [s, r] = findRow(picked.site_id, picked.launch_time);
  if (!s || !r) { box.hidden = true; return; }
  const n = r.land_lat != null ? nearestLocation(r.land_lat, r.land_lon, data.subs) : null;
  const probs = r.probs.filter((p) => p.p > 0);
  box.innerHTML = `<div class="t">${esc(s.site_name || s.site_id)} · launch ${esc(clock(r.launch_time))}</div>
    <div>Lands ~${esc(clock(r.land_eta))}${n ? `, ${esc(whereText(n))}` : ""}
      <span class="muted">(±${fmtKm(r.radius_km)} · ${r.land_lat != null ? `${fnum(r.land_lat, 2)}, ${fnum(r.land_lon, 2)}` : "-"})</span></div>
    ${probs.length ? `<ul>${probs.map((p) => `<li>${pct(p.p)} chance of landing near ${esc(p.name)}</li>`).join("")}</ul>`
                   : `<div class="muted">Not expected near any watched location.</div>`}`;
  box.hidden = false;
}

async function loadOutlook() {
  payload = await api("/api/outlook?limit=200&offset=0");
  render();
}
export const refreshOutlook = coalesced(loadOutlook);
export const rerenderOutlook = () => render();

export function initOutlook() {
  $("outlook-likely").addEventListener("change", (e) => {
    try { localStorage.setItem(LIKELY_KEY, String(e.target.checked)); } catch { /* ignore */ }
    render();
  });
  $("p-outlook").addEventListener("click", (e) => {
    if (e.target.id === "outlook-all") { $("outlook-likely").checked = false; render(); return; }
    const b = e.target.closest("button[data-site]");
    if (!b) return;
    picked = { site_id: b.dataset.site, launch_time: b.dataset.lt };
    render();
    selectOutlook(picked.site_id, picked.launch_time);
  });
  mapEvents.addEventListener("outlook", (e) => {
    picked = { site_id: e.detail.site_id, launch_time: e.detail.launch_time };
    if (currentTab() !== "outlook") showTab("outlook");
    render();
  });
  $("outlook-refresh").addEventListener("click", async (e) => {
    // fire-and-forget: the worker computes in the background; the "outlook"
    // SSE event refetches when the pass finishes (~20-80 s). Disable now
    // (optimistic) - render() keeps it server-authoritative from here on.
    const btn = e.currentTarget;
    btn.disabled = true;
    try {
      await api("/api/outlook/refresh", { method: "POST" });
      status("Outlook recompute requested - the grid updates when the pass finishes.", "ok");
      refreshOutlook().catch(() => {});
    } catch (err) {
      btn.disabled = false;
      status("Outlook recompute failed: " + err.message);
    }
  });
}
