// The dashboard side panel: tabs (Live / Outlook / Alerts / Accuracy), the
// detail view that temporarily replaces them, the phone "Hide map" toggle,
// and a little shared data (watched locations) the tabs all need for
// "18 km NE of home" phrasing.
import { $, api, coalesced } from "./util.js";
import { map } from "./map.js";

export const data = { subs: [] };
export const refreshSubsData = coalesced(async () => {
  data.subs = await api("/api/subscribers");
});

const TABS = ["live", "outlook", "alerts", "accuracy"];
const TAB_KEY = "tallyho.tab";
const listeners = [];
let current = "live", detailOpen = false;

export const currentTab = () => current;
export const isDetailOpen = () => detailOpen;
export const onTabShown = (fn) => listeners.push(fn);

function paint() {
  for (const t of TABS) {
    const on = !detailOpen && t === current;
    $(`p-${t}`).hidden = !on;
    const tab = $(`t-${t}`);
    tab.setAttribute("aria-selected", String(t === current));
    tab.tabIndex = t === current ? 0 : -1;
  }
  $("detail").hidden = !detailOpen;
}

export function showTab(name, { focus = false } = {}) {
  if (!TABS.includes(name)) return;
  current = name;
  detailOpen = false;
  paint();
  try { localStorage.setItem(TAB_KEY, name); } catch { /* ignore */ }
  if (location.hash !== `#${name}`) history.replaceState(null, "", `#${name}`);
  if (focus) $(`t-${name}`).focus();
  listeners.forEach((fn) => fn(name));
}
export function openDetailView() { detailOpen = true; paint(); $("panel").scrollTop = 0; }
export function closeDetailView() {
  detailOpen = false;
  paint();
  $(`t-${current}`).focus();
}

export function initPanel() {
  let start = "live";
  try { start = localStorage.getItem(TAB_KEY) || start; } catch { /* ignore */ }
  const fromHash = location.hash.replace("#", "");
  if (TABS.includes(fromHash)) start = fromHash;
  showTab(start);

  const tablist = document.querySelector('[role="tablist"]');
  tablist.addEventListener("click", (e) => {
    const tab = e.target.closest('[role="tab"]');
    if (tab) showTab(tab.id.slice(2));
  });
  // WAI-ARIA tabs: arrows/Home/End move between tabs (roving tabindex)
  tablist.addEventListener("keydown", (e) => {
    const tab = e.target.closest('[role="tab"]');
    if (!tab) return;
    let i = TABS.indexOf(tab.id.slice(2));
    if (e.key === "ArrowRight") i = (i + 1) % TABS.length;
    else if (e.key === "ArrowLeft") i = (i + TABS.length - 1) % TABS.length;
    else if (e.key === "Home") i = 0;
    else if (e.key === "End") i = TABS.length - 1;
    else return;
    e.preventDefault();
    showTab(TABS[i], { focus: true });
  });
  window.addEventListener("hashchange", () => {
    const h = location.hash.replace("#", "");
    if (TABS.includes(h) && h !== current) showTab(h);
  });

  // phones: let the list use the whole screen when the map isn't needed
  const btn = $("map-toggle");
  btn.addEventListener("click", () => {
    const collapsed = document.body.classList.toggle("map-collapsed");
    btn.setAttribute("aria-pressed", String(collapsed));
    const label = collapsed ? "Show map" : "Hide map";
    btn.setAttribute("aria-label", label);
    btn.title = label;
    btn.querySelector(".mt-lbl").textContent = label;
    setTimeout(() => map.invalidateSize(), 50);
  });
}
