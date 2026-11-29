// Dashboard entry point: header, panel wiring, and the refresh loop that
// drives every module - pushed by SSE (see events.js), with a 15 s poll as
// an automatic fallback while SSE is down.
import { $, api, coalesced, HEX_COLOR, setDisplayTz, startRelTicker, status, tzShort } from "./util.js";
import { mapEvents, refreshMap, setOutlookContext } from "./map.js";
import { currentTab, initPanel, onTabShown, refreshSubsData } from "./panel.js";
import { initLive, launchDayOf, refreshLive, rerenderLive } from "./live.js";
import { initOutlook, refreshOutlook, rerenderOutlook } from "./outlook.js";
import { accuracyDayOf, initHistories, refreshAccuracy, refreshAlerts } from "./alerts.js";
import { openHistory, refreshHistory } from "./history.js";
import { connectEvents } from "./events.js";

const REFRESH_MS = 15000;

const refreshHealth = coalesced(async () => {
  try {
    const h = await api("/api/stats");
    $("health").textContent = `${h.active_flights} aloft · ${h.subscribers} location${h.subscribers === 1 ? "" : "s"}`;
  } catch { $("health").textContent = ""; }
});

// Watched locations feed every tab's "18 km NE of home" phrasing.
const refreshSubs = async () => {
  await refreshSubsData();
  rerenderLive();
  rerenderOutlook();
};

// One-time: learn which timezone to render times in (see util.js) and inject
// the configured [colors] palette as CSS variables - the map/history modules
// read colors via cssVar() at draw time. Values are checked first (strict
// "#rrggbb" colors, opacities in [0, 1]): config.toml and env overrides skip
// the settings editor's validation, and these colors end up inside icon
// markup - a bad value keeps the stylesheet default.
const validColorValue = (key, v) => key.endsWith("_opacity")
  ? typeof v === "number" && Number.isFinite(v) && v >= 0 && v <= 1
  : typeof v === "string" && HEX_COLOR.test(v);
async function loadConfig() {
  try {
    const c = await api("/api/config");
    if (c && c.tz) setDisplayTz(c.tz);
    for (const [k, v] of Object.entries(c.colors || {})) {
      if (!/^[a-z0-9_]+$/.test(k) || !validColorValue(k, v)) continue;
      document.documentElement.style.setProperty("--" + k.replaceAll("_", "-"), String(v));
    }
  } catch { /* keep the defaults */ }
  $("tz-note").textContent = `All times in ${tzShort()}.`;
}

// now=true for user actions (clear history): repaint the map without
// waiting out its SSE throttle. Every refresher is single-flight either way.
async function refreshAll(now = false) {
  const map = now ? refreshMap.now() : refreshMap();
  try {
    await refreshSubs();
    await Promise.all([refreshHealth(), map, refreshLive(), refreshAlerts(),
                       refreshAccuracy(), refreshHistory(), refreshOutlook()]);
    if ($("status").classList.contains("err")) status(null);
  } catch (e) { status("Refresh failed: " + e.message); }
}

$("logout").addEventListener("click", async () => {
  try { await api("/api/logout", { method: "POST" }); } catch {}
  location.href = "/login";
});

initPanel();
initLive();
initOutlook();
initHistories(refreshAll);
startRelTicker();
// a popup's "Details" button: resolve the flight's launch day from whichever
// list knows it (live/landed flights, then scored landings)
mapEvents.addEventListener("details", (e) => {
  const serial = e.detail.serial, day = launchDayOf(serial) || accuracyDayOf(serial);
  if (day) openHistory(serial, day).catch(() => {});
  else status(`No details loaded for ${serial} yet.`);
});
// the outlook grid is rebuilt from cache on show (relative "computed" label),
// and the map shows the outlook rings only while its tab is open
onTabShown((t) => {
  setOutlookContext(t === "outlook");
  if (t === "outlook") rerenderOutlook();
});
setOutlookContext(currentTab() === "outlook");

// event -> refetchers
const EVENT_REFETCH = {
  flights:     [refreshLive, refreshMap, refreshHistory, refreshHealth],
  accuracy:    [refreshAccuracy, refreshMap, refreshLive],
  alerts:      [refreshAlerts],
  // subscriber edits also refetch the outlook: its probabilities are per-circle
  subscribers: [refreshSubs, refreshMap, refreshHealth, refreshOutlook],
  outlook:     [refreshOutlook, refreshMap],
  // stage ticks (download x/y, launch n/m) only move the busy tag - no map redraw
  outlook_progress: [refreshOutlook],
  stats:       [refreshHealth],
  changed:     [() => refreshAll()],
};

let fallbackTimer = null;
const startFallbackPoll = () => { if (!fallbackTimer) fallbackTimer = setInterval(() => refreshAll(), REFRESH_MS); };
const stopFallbackPoll  = () => { if (fallbackTimer) { clearInterval(fallbackTimer); fallbackTimer = null; } };

// Load DISPLAY_TZ before the first paint so times never flash in UTC first,
// then hand the refresh loop to SSE (poll only while it's down).
loadConfig().then(() => {
  refreshAll();
  connectEvents(EVENT_REFETCH, {
    onUp: () => {                       // (re)connected: resync anything missed
      $("conn").hidden = true;
      stopFallbackPoll();
      refreshAll();
    },
    onDown: (closed) => {               // live updates paused: say so, poll meanwhile
      const el = $("conn");
      el.textContent = closed ? "offline - retrying" : "reconnecting…";
      el.className = closed ? "conn down" : "conn";
      el.title = "live updates are paused; the page polls every "
        + `${REFRESH_MS / 1000} s until the event stream is back`;
      el.hidden = false;
      startFallbackPoll();
    },
  });
});
// Slow safety net even while connected: cheap insurance for the day labels
// crossing midnight and any missed doorbell.
setInterval(() => refreshAll(), 10 * 60 * 1000);
