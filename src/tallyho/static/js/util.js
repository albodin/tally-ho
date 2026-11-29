// Small helpers shared by the dashboard modules.

export const $ = (id) => document.getElementById(id);

// The palette lives in theme.css / dashboard.css as CSS variables; this is how
// JS-drawn things (map lines, the history chart) read them, so a color is
// never defined twice.
export const cssVar = (name) =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim();
// numeric CSS variable (the configurable map opacities); a missing/broken
// value degrades to fully opaque rather than an invisible NaN
export const cssNum = (name) => {
  const v = parseFloat(cssVar(name));
  return Number.isFinite(v) ? v : 1;
};

// A configurable map color as a CSS variable, but only if it is a strict
// "#rrggbb": these get interpolated into divIcon/SVG markup and suffixed with
// hex alpha ("#rrggbb2e"), so anything else (a hand-edited config.toml, an env
// override) falls back to the built-in default instead of reaching the HTML.
export const HEX_COLOR = /^#[0-9a-f]{6}$/i;
export const cssColor = (name, fallback) => {
  const v = cssVar(name);
  return HEX_COLOR.test(v) ? v : fallback;
};

export const fnum = (v, d=4) => (v === null || v === undefined) ? "-" : Number(v).toFixed(d);
export const esc = (s) => (s ?? "").toString().replace(/[&<>"']/g, c =>
  ({ "&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;" }[c]));

// IANA timezone all times are shown in - server-provided (from TZ /
// TALLYHO_DISPLAY_TZ via /api/config), so the dashboard clock matches the
// server's configured zone, not each viewer's. Defaults to UTC until loaded.
let DISPLAY_TZ = "UTC";
export function setDisplayTz(tz) { DISPLAY_TZ = tz; }

// HH:MM:SS in DISPLAY_TZ with a zone-name suffix (e.g. "14:23:05 EDT"). When
// the timestamp falls on a different calendar day than now (in DISPLAY_TZ) the
// date is prefixed (e.g. "15 Jun 14:23:05 EDT", "15 Jun 2024 …" across years)
// so cross-day times aren't mistaken for today. Formatters are rebuilt only
// when DISPLAY_TZ changes (after /api/config).
let _timeFmt = null, _dateFmt = null, _dayKeyFmt = null, _timeFmtTz = null;
export const hhmm = (iso) => {
  if (!iso) return "-";
  try {
    if (_timeFmtTz !== DISPLAY_TZ) {
      const tz = DISPLAY_TZ;
      _timeFmt = new Intl.DateTimeFormat("en-GB", { timeZone: tz,
        hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false,
        timeZoneName: "short" });
      _dateFmt = new Intl.DateTimeFormat("en-GB", { timeZone: tz,
        day: "2-digit", month: "short" });
      // en-CA yields a sortable YYYY-MM-DD day key for same-day comparison.
      _dayKeyFmt = new Intl.DateTimeFormat("en-CA", { timeZone: tz,
        year: "numeric", month: "2-digit", day: "2-digit" });
      _timeFmtTz = tz;
    }
    const d = new Date(iso), time = _timeFmt.format(d);
    const key = _dayKeyFmt.format(d), nowKey = _dayKeyFmt.format(new Date());
    if (key === nowKey) return time;
    const date = key.slice(0, 4) === nowKey.slice(0, 4)
      ? _dateFmt.format(d) : `${_dateFmt.format(d)} ${key.slice(0, 4)}`;
    return `${date} ${time}`;
  } catch { return esc(iso); }   // callers splice this into HTML
};

// ---- compact times ----------------------------------------------------------
// The zone is named once per page (tzShort() in the panel footer), so cells
// carry no suffix and no seconds: "14:23" today, "Mon 14:23" within the week,
// "15 Jun 14:23" beyond. ``seconds`` keeps them for the 10 s prediction log.
const _fmtCache = new Map();
const fmt = (opts) => {
  const k = DISPLAY_TZ + JSON.stringify(opts);
  if (!_fmtCache.has(k))
    _fmtCache.set(k, new Intl.DateTimeFormat("en-GB", { timeZone: DISPLAY_TZ, ...opts }));
  return _fmtCache.get(k);
};
const _dayFmt = new Map();
const dayKey = (d) => {   // sortable YYYY-MM-DD in DISPLAY_TZ
  if (!_dayFmt.has(DISPLAY_TZ))
    _dayFmt.set(DISPLAY_TZ, new Intl.DateTimeFormat("en-CA", { timeZone: DISPLAY_TZ,
      year: "numeric", month: "2-digit", day: "2-digit" }));
  return _dayFmt.get(DISPLAY_TZ).format(d);
};
export function clock(iso, { seconds = false } = {}) {
  if (!iso) return "-";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "-";
  const time = fmt({ hour: "2-digit", minute: "2-digit", hour12: false,
                     ...(seconds ? { second: "2-digit" } : {}) }).format(d);
  const days = Math.round((Date.parse(dayKey(d)) - Date.parse(dayKey(new Date()))) / 864e5);
  if (days === 0) return time;
  if (Math.abs(days) <= 6) return `${fmt({ weekday: "short" }).format(d)} ${time}`;
  return `${fmt({ day: "numeric", month: "short" }).format(d)} ${time}`;
}
// Two-line column header for the outlook grid: ["Mon", "11:15"]
export function dayAndTime(iso) {
  const d = new Date(iso);
  const days = Math.round((Date.parse(dayKey(d)) - Date.parse(dayKey(new Date()))) / 864e5);
  const day = days === 0 ? "Today" : days === 1 ? "Tmrw" : fmt({ weekday: "short" }).format(d);
  return [day, fmt({ hour: "2-digit", minute: "2-digit", hour12: false }).format(d)];
}
export function tzShort() {
  try {
    return fmt({ timeZoneName: "short" }).formatToParts(new Date())
      .find((p) => p.type === "timeZoneName")?.value || DISPLAY_TZ;
  } catch { return DISPLAY_TZ; }
}

// "in 9 min", "in 2 h 5 min", "3 min ago", "now" - for anything within the
// next/last few hours; further out it falls back to the clock() label.
export function relTime(iso, now = Date.now()) {
  if (!iso) return "-";
  const s = (Date.parse(iso) - now) / 1000, a = Math.abs(s);
  if (!Number.isFinite(s)) return "-";
  if (a < 45) return "now";
  if (a > 6 * 3600) return clock(iso);
  const m = Math.round(a / 60);
  const txt = m < 60 ? `${m} min` : `${Math.floor(m / 60)} h${m % 60 ? ` ${m % 60} min` : ""}`;
  return s > 0 ? `in ${txt}` : `${txt} ago`;
}
// A self-updating relative time: startRelTicker() rewrites every
// time[data-rel] in place (text only - focus and selection survive).
export const relEl = (iso, cls = "") => iso
  ? `<time datetime="${esc(iso)}" data-rel class="${cls}" title="${esc(clock(iso))} ${esc(tzShort())}">${esc(relTime(iso))}</time>`
  : `<span class="muted">-</span>`;
let _ticker = null;
export function startRelTicker() {
  if (_ticker) return;
  _ticker = setInterval(() => {
    for (const el of document.querySelectorAll("time[data-rel]")) {
      const t = relTime(el.getAttribute("datetime"));
      if (el.textContent !== t) el.textContent = t;
    }
  }, 15000);
}

// ---- geo ------------------------------------------------------------------
const R_KM = 6371.0088, rad = (d) => d * Math.PI / 180;
export function haversineKm(lat1, lon1, lat2, lon2) {
  const dLat = rad(lat2 - lat1), dLon = rad(lon2 - lon1);
  const a = Math.sin(dLat / 2) ** 2 + Math.cos(rad(lat1)) * Math.cos(rad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 2 * R_KM * Math.asin(Math.min(1, Math.sqrt(a)));
}
export function bearingDeg(lat1, lon1, lat2, lon2) {
  const y = Math.sin(rad(lon2 - lon1)) * Math.cos(rad(lat2));
  const x = Math.cos(rad(lat1)) * Math.sin(rad(lat2))
          - Math.sin(rad(lat1)) * Math.cos(rad(lat2)) * Math.cos(rad(lon2 - lon1));
  return (Math.atan2(y, x) * 180 / Math.PI + 360) % 360;
}
const POINTS = ["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW"];
export const compass = (deg) => POINTS[Math.round(deg / 22.5) % 16];
// km with sensible precision: "8.4 km", "36 km"
export const fmtKm = (km) => km == null ? "-" : (km < 10 ? km.toFixed(1) : Math.round(km).toString()) + " km";
// Nearest *active* watched location to a point: {sub, km, dir, inside}.
// "dir" is the compass direction FROM the location TO the point, which is how
// people say it ("18 km NE of home").
export function nearestLocation(lat, lon, subs) {
  let best = null;
  if (lat == null || lon == null) return null;
  for (const s of subs || []) {
    if (!s.active) continue;
    const km = haversineKm(s.lat, s.lon, lat, lon);
    if (!best || km - s.radius_km < best.km - best.sub.radius_km) best = { sub: s, km };
  }
  if (!best) return null;
  best.dir = compass(bearingDeg(best.sub.lat, best.sub.lon, lat, lon));
  best.inside = best.km <= best.sub.radius_km;
  return best;
}
export const whereText = (n) => n
  ? `${n.km < 1 ? "<1 km" : fmtKm(n.km)} ${n.km < 1 ? "from" : n.dir + " of"} ${n.sub.name}` : "";

// Google Maps directions to a point - opens the maps app on phones, a route
// planner on desktop (geo: URIs do nothing in desktop browsers).
export const navUrl = (lat, lon) =>
  `https://www.google.com/maps/dir/?api=1&destination=${Number(lat).toFixed(5)},${Number(lon).toFixed(5)}`;
export const osmUrl = (lat, lon, z = 12) =>
  `https://www.openstreetmap.org/?mlat=${lat}&mlon=${lon}#map=${z}/${lat}/${lon}`;
export const EXT = 'target="_blank" rel="noopener noreferrer"';

export const reducedMotion = () =>
  window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// ---- keyed table rendering -----------------------------------------------
// Rebuilding a tbody with innerHTML every second (SSE) made rows jump, killed
// keyboard focus and closed nothing-in-particular under the pointer. This
// patches rows by key instead: unchanged rows are left alone, a changed row
// is rewritten only if it doesn't hold focus, and rows are reordered only
// while focus is outside the table. ``rows`` = [{key, html, cls?, attrs?}].
export function renderKeyed(tbody, rows, emptyHtml) {
  const focusInside = tbody.contains(document.activeElement);
  if (!rows.length) {
    if (!focusInside) tbody.innerHTML = emptyHtml || "";
    return;
  }
  const existing = new Map();
  for (const tr of [...tbody.children]) {
    if (tr.dataset.key) existing.set(tr.dataset.key, tr);
    else if (!focusInside) tr.remove();
  }
  const wanted = new Set(rows.map((r) => r.key));
  for (const [k, tr] of existing)
    if (!wanted.has(k) && !tr.contains(document.activeElement)) { tr.remove(); existing.delete(k); }
  let prev = null;
  for (const r of rows) {
    let tr = existing.get(r.key);
    if (!tr) {
      tr = document.createElement("tr");
      tr.dataset.key = r.key;
    }
    const sig = r.html + "|" + (r.cls || "");
    if (tr._sig !== sig && !tr.contains(document.activeElement)) {
      tr.innerHTML = r.html;
      tr.className = r.cls || "";
      tr._sig = sig;
    }
    for (const [a, v] of Object.entries(r.attrs || {})) tr.setAttribute(a, v);
    const want = prev ? prev.nextSibling : tbody.firstChild;
    if (tr !== want && (!focusInside || !tr.isConnected)) tbody.insertBefore(tr, want);
    prev = tr;
  }
}

// Copy text to the clipboard with a transient confirmation on the button.
export async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
    if (btn) { const t = btn.textContent; btn.textContent = "Copied"; setTimeout(() => { btn.textContent = t; }, 1500); }
  } catch { window.prompt("Copy:", text); }
}

// Human-readable text for a FastAPI error body's ``detail``: a plain string
// (our own HTTPExceptions) as-is, pydantic's list of {loc, msg} as
// "field: message" lines, anything else as JSON.
export function detailText(detail) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.every((d) => d && typeof d.msg === "string"))
    return detail.map((d) => {
      const loc = (d.loc || []).filter((x) => x !== "body").join(".");
      return loc ? `${loc}: ${d.msg}` : d.msg;
    }).join("; ");
  return JSON.stringify(detail);
}

export async function api(path, opts) {
  const r = await fetch(path, opts);
  if (r.status === 401) { location.href = "/login"; throw new Error("signed out"); }
  if (!r.ok) {
    let detail = r.statusText;
    try { const j = await r.json(); detail = detailText(j.detail ?? j); } catch {}
    const err = new Error(`${r.status} ${detail}`);
    err.status = r.status;   // lets callers tell "gone" (404) from transient failures
    throw err;
  }
  return r.status === 204 ? null : r.json();
}

// Visibility is class-driven (.notice is display:none until .ok/.err), so
// clearing only needs to drop the class. Success confirmations dismiss
// themselves; errors persist until the next successful refresh clears them.
let statusTimer = null;
export function status(msg, kind) {
  const el = $("status");
  clearTimeout(statusTimer);
  if (!msg) { el.className = "notice"; return; }
  el.textContent = msg; el.className = `notice ${kind || "err"}`;
  if (kind === "ok") statusTimer = setTimeout(() => status(null), 4000);
}

// Single-flight wrapper for the SSE-driven refreshers. While a run is in
// flight, further calls share ONE queued trailing run (so a burst of doorbells
// costs at most two fetches, and responses can never land out of order);
// ``minGapMs`` also spaces run starts out (a trailing-edge throttle). ``.now()``
// skips the gap - for user actions that should repaint promptly - but still
// waits for an in-flight run. Every call resolves/rejects with the outcome of
// a run that started after it was made. ``fn`` must not call its own wrapper
// (the queued run would wait on itself): recurse on the raw function instead.
export function coalesced(fn, { minGapMs = 0 } = {}) {
  let inFlight = null, queued = null, urgent = false, lastStart = -Infinity;
  const start = () => {
    lastStart = Date.now();
    const p = Promise.resolve().then(fn).finally(() => { if (inFlight === p) inFlight = null; });
    inFlight = p;
    return p;
  };
  const call = (force) => {
    if (force) urgent = true;
    if (queued) return queued;
    if (!inFlight && (urgent || Date.now() - lastStart >= minGapMs)) {
      urgent = false;
      return start();
    }
    queued = (async () => {
      for (;;) {
        if (inFlight) { await inFlight.catch(() => {}); continue; }
        const wait = urgent ? 0 : minGapMs - (Date.now() - lastStart);
        if (wait <= 0) break;
        // short naps so a later .now() can cut a long throttle wait short
        await new Promise((r) => setTimeout(r, Math.min(wait, 250)));
      }
      queued = null; urgent = false;
      return start();
    })();
    return queued;
  };
  const run = () => call(false);
  run.now = () => call(true);
  return run;
}
