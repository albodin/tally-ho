// Settings editor: renders the reflective schema from GET /api/settings as
// one form section per config section, PUTs back only the edited fields
// (keyed by dotted name), maps per-field validation errors onto the form, and
// drives the restart flow for startup-captured ("restart required") keys.
// Navigation: a section list, a search box (searches advanced sections too),
// "Show advanced" (engine tuning sections, hidden by default) and "Only
// changed from default", plus a per-field reset to the default.
import { $, api, detailText, status } from "./util.js";

const fields = new Map();   // dotted key -> {spec, input, initial, errEl}
let writable = true;

const dotted = (section, key) => (section ? `${section}.${key}` : key);

// ---- value <-> input ------------------------------------------------------
function renderValue(spec, value) {
  if (spec.kind === "int_list") return (value || []).join(", ");
  if (spec.kind === "opt_int") return value === null ? "" : String(value);
  return String(value);
}

// The input's current content as the JSON value the API expects; throws a
// user-facing message on unparseable input (server-side validation still has
// the final word - this just catches "abc" in a number box early).
function parseValue(spec, input) {
  if (spec.kind === "bool") return input.checked;
  const raw = input.value.trim();
  // color inputs always hold a browser-normalized lowercase "#rrggbb"
  if (spec.kind === "str" || spec.kind === "enum" || spec.kind === "color") {
    return spec.kind === "str" ? input.value : raw;
  }
  if (spec.kind === "opt_int") {
    if (raw === "") return null;
    const n = Number(raw);
    if (!Number.isInteger(n)) throw new Error("expected an integer (or blank for unset)");
    return n;
  }
  if (spec.kind === "int" || spec.kind === "float") {
    const n = Number(raw);
    if (raw === "" || !Number.isFinite(n)) throw new Error("expected a number");
    if (spec.kind === "int" && !Number.isInteger(n)) throw new Error("expected an integer");
    if (spec.min != null && n < spec.min) throw new Error(`must be at least ${spec.min}`);
    if (spec.max != null && n > spec.max) throw new Error(`must be at most ${spec.max}`);
    return n;
  }
  if (spec.kind === "int_list") {
    if (raw === "") return [];
    return raw.split(",").map((part) => {
      const n = Number(part.trim());
      if (part.trim() === "" || !Number.isInteger(n)) {
        throw new Error("expected comma-separated integers, e.g. 0, 1, 2");
      }
      return n;
    });
  }
  throw new Error(`unknown kind ${spec.kind}`);
}

function isDirty(f) {
  try { return JSON.stringify(parseValue(f.spec, f.input)) !== JSON.stringify(f.initial); }
  catch { return true; }   // unparseable = edited (and will be flagged on save)
}

// ---- rendering ------------------------------------------------------------
function makeInput(spec) {
  let input;
  if (spec.kind === "bool") {
    input = document.createElement("input");
    input.type = "checkbox";
    input.checked = spec.value;
  } else if (spec.kind === "enum") {
    input = document.createElement("select");
    for (const c of spec.choices) {
      const opt = document.createElement("option");
      opt.value = opt.textContent = c;
      opt.selected = c === spec.value;
      input.appendChild(opt);
    }
  } else if (spec.kind === "color") {
    input = document.createElement("input");
    input.type = "color";                    // native swatch + picker
    input.value = spec.value;
    input.title = `default ${spec.default}`; // color inputs can't show a placeholder
  } else {
    input = document.createElement("input");
    if (spec.kind === "int") { input.type = "number"; input.step = "1"; }
    else if (spec.kind === "float") { input.type = "number"; input.step = "any"; }
    else input.type = "text";
    if (input.type === "number") {
      if (spec.min != null) input.min = String(spec.min);
      if (spec.max != null) input.max = String(spec.max);
    }
    input.value = renderValue(spec, spec.value);
    input.placeholder = renderValue(spec, spec.default);
  }
  return input;
}

function badge(cls, text, title) {
  const b = document.createElement("span");
  b.className = `badge ${cls}`;
  b.textContent = text;
  if (title) b.title = title;
  return b;
}

// "health_stale_seconds" -> "Health stale (s)": readable names for TOML keys
// (the key itself stays visible underneath, for config.toml users).
const UNIT_SUFFIX = [["_seconds", " (s)"], ["_minutes", " (min)"], ["_hours", " (h)"],
  ["_days", " (days)"], ["_km", " (km)"], ["_mb", " (MB)"], ["_m", " (m)"], ["_ms", " (ms)"],
  ["_deg", " (°)"], ["_mps", " (m/s)"], ["_pct", " (%)"]];
const ACRONYM = { gfs: "GFS", dem: "DEM", hrrr: "HRRR", roi: "ROI", tz: "TZ", url: "URL", mqtt: "MQTT",
  eta: "ETA", id: "ID", db: "DB", ntfy: "ntfy", sigma: "σ", utc: "UTC", gfs_product: "GFS product" };
function humanize(key) {
  let k = key, unit = "";
  for (const [suf, u] of UNIT_SUFFIX) if (k.endsWith(suf)) { k = k.slice(0, -suf.length); unit = u; break; }
  const words = k.split("_").map((w) => ACRONYM[w] || w);
  const s = words.join(" ");
  return s.charAt(0).toUpperCase() + s.slice(1) + unit;
}
const sectionId = (name) => `sec-${name || "general"}`;
const sectionTitle = (sec) => sec.name ? humanize(sec.name) : "General";

function isDefault(f) {
  try { return JSON.stringify(parseValue(f.spec, f.input)) === JSON.stringify(f.spec.default); }
  catch { return false; }
}
function setInputValue(f, value) {
  if (f.spec.kind === "bool") f.input.checked = value;
  else f.input.value = renderValue(f.spec, value);
}

let fieldSeq = 0;
function renderSection(sec, frag) {
  const el = document.createElement("section");
  el.id = sectionId(sec.name);
  el.dataset.advanced = String(!!sec.advanced);
  const h2 = document.createElement("h2");
  h2.id = `${el.id}-h`;
  h2.append(sectionTitle(sec));
  if (sec.name) { const c = document.createElement("code"); c.textContent = `[${sec.name}]`; h2.append(c); }
  if (sec.advanced) h2.append(badge("badge-adv", "advanced", "engine tuning - the defaults are calibrated"));
  el.setAttribute("aria-labelledby", h2.id);
  el.appendChild(h2);
  if (sec.help) {
    const p = document.createElement("p");
    p.className = "section-help";
    p.textContent = sec.help;
    el.appendChild(p);
  }
  for (const f of sec.fields) {
    const key = dotted(sec.name, f.key);
    const id = `f${++fieldSeq}`;
    const row = document.createElement("div");
    row.className = "srow";
    row.dataset.key = key;
    row.dataset.search = `${key} ${humanize(f.key)} ${f.help || ""} ${sec.name || "general"}`.toLowerCase();

    const label = document.createElement("label");
    label.htmlFor = id;
    label.append(humanize(f.key));
    const code = document.createElement("code");
    code.textContent = f.key;
    label.append(code);
    const badges = document.createElement("span");
    badges.className = "badges";
    if (f.restart_required) badges.append(badge("badge-restart", "restart", "applied on the next app restart"));
    if (f.env_overridden) badges.append(badge("badge-env", "env", `set by ${f.env_var}, which overrides the config file`));
    const changed = badge("badge-changed", "changed", "differs from the default");
    changed.hidden = true;
    badges.append(changed);
    label.append(badges);

    const input = makeInput(f);
    input.id = id;
    input.dataset.key = key;
    if (f.env_overridden || !writable) input.disabled = true;
    const help = document.createElement("div");
    help.className = "help";
    help.id = `${id}-help`;
    help.textContent = f.help || "";
    const def = document.createElement("span");
    def.className = "def";
    def.textContent = `Default: ${f.kind === "bool" ? (f.default ? "on" : "off")
      : renderValue(f, f.default) === "" ? "(empty)" : renderValue(f, f.default)}`;
    help.append(def);
    if (f.env_overridden) {
      // visible, not tooltip-only: an editable-looking-but-locked field with
      // no stated reason reads as a bug
      const note = document.createElement("div");
      note.className = "env-note";
      note.textContent = `set by ${f.env_var} in the environment - edit it there`;
      help.appendChild(note);
    }
    const errEl = document.createElement("div");
    errEl.className = "field-error";
    errEl.id = `${id}-err`;
    errEl.setAttribute("role", "alert");
    input.setAttribute("aria-describedby", `${help.id} ${errEl.id}`);

    const ctl = document.createElement("div");
    ctl.className = "ctl";
    ctl.append(input);
    const reset = document.createElement("button");
    reset.type = "button";
    reset.className = "reset";
    reset.textContent = "Reset";
    reset.setAttribute("aria-label", `Reset ${humanize(f.key)} to its default`);
    reset.hidden = true;
    if (!input.disabled) ctl.append(reset);

    row.append(label, ctl, help, errEl);
    el.appendChild(row);
    const entry = { spec: f, input, initial: f.value, errEl, row, reset, changed, section: sec };
    reset.addEventListener("click", () => {
      setInputValue(entry, f.default);
      refreshDirty();
      input.focus();
    });
    fields.set(key, entry);
  }
  frag.appendChild(el);
}

// ---- nav + filters ------------------------------------------------------------
let sectionsMeta = [];
const ADV_KEY = "tallyho.settingsAdvanced";
function buildNav() {
  const nav = $("snav");
  const basic = sectionsMeta.filter((s) => !s.advanced), adv = sectionsMeta.filter((s) => s.advanced);
  const link = (s) => `<a href="#${s.name || "general"}" data-sec="${sectionId(s.name)}">${sectionTitle(s)}<span class="n">${s.fields.length}</span></a>`;
  nav.innerHTML = basic.map(link).join("")
    + (adv.length ? `<h3>Advanced</h3>` + adv.map(link).join("") : "")
    + `<h3>&nbsp;</h3><a href="#account" data-sec="account">Account</a>`;
}
function applyFilters() {
  const q = $("q").value.trim().toLowerCase();
  const showAdv = $("show-adv").checked || !!q;   // a search looks everywhere
  const onlyChanged = $("only-changed").checked;
  let shown = 0;
  for (const s of sectionsMeta) {
    const el = $(sectionId(s.name));
    let visible = 0;
    for (const f of s.fields) {
      const entry = fields.get(dotted(s.name, f.key));
      const hit = (!q || entry.row.dataset.search.includes(q)) && (!onlyChanged || !isDefault(entry));
      entry.row.hidden = !hit;
      if (hit) visible++;
    }
    const secOn = (showAdv || !s.advanced) && visible > 0;
    el.hidden = !secOn;
    if (secOn) shown += visible;
    const a = document.querySelector(`#snav a[data-sec="${sectionId(s.name)}"]`);
    if (a) { a.hidden = !showAdv && s.advanced; a.classList.toggle("dim", !secOn); }
  }
  const filtering = q || onlyChanged;
  $("match-count").textContent = filtering ? `${shown} matching setting${shown === 1 ? "" : "s"}` : "";
  $("no-match").hidden = !(filtering && shown === 0);
  $("account").hidden = !!filtering;
}
// highlight the nav entry of the section in view
function trackActiveSection() {
  const obs = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) {
      for (const a of document.querySelectorAll("#snav a")) a.classList.toggle("active", a.dataset.sec === e.target.id);
    }
  }, { rootMargin: "-10% 0px -80% 0px" });
  for (const el of document.querySelectorAll("#sections section, #account")) obs.observe(el);
}
function jumpToHash() {
  const name = location.hash.replace("#", "");
  if (!name) return;
  const meta = sectionsMeta.find((s) => (s.name || "general") === name);
  if (meta && meta.advanced && !$("show-adv").checked) { $("show-adv").checked = true; applyFilters(); }
  const el = name === "account" ? $("account") : $(sectionId(meta ? meta.name : name));
  if (el) el.scrollIntoView({ block: "start" });
}

function refreshDirty() {
  let n = 0;
  for (const f of fields.values()) {
    const dirty = !f.input.disabled && isDirty(f);
    f.input.classList.toggle("dirty", dirty);
    if (dirty) n += 1;
    const atDefault = isDefault(f);
    f.reset.hidden = atDefault;
    f.changed.hidden = atDefault;
  }
  $("savebar").hidden = n === 0;
  $("dirty-count").textContent = `${n} unsaved change${n === 1 ? "" : "s"}`;
  return n;
}

function clearFieldErrors() {
  for (const f of fields.values()) {
    f.errEl.textContent = "";
    f.input.removeAttribute("aria-invalid");
  }
}

function showFieldErrors(errors) {
  let firstBad = null;
  for (const [key, msg] of Object.entries(errors)) {
    const f = fields.get(key);
    if (!f) continue;
    f.errEl.textContent = msg;
    f.input.setAttribute("aria-invalid", "true");
    f.row.hidden = false;
    $(sectionId(f.section.name)).hidden = false;
    if (!firstBad) firstBad = f.input;
  }
  if (firstBad) { firstBad.scrollIntoView({ block: "center" }); firstBad.focus({ preventScroll: true }); }
}

function showRestartBanner(pending) {
  const banner = $("restart-banner");
  if (!pending || pending.length === 0) { banner.hidden = true; return; }
  $("restart-banner-text").textContent =
    `Saved but waiting for a restart to take effect: ${pending.join(", ")} - ` +
    `use "Restart app" above when ready.`;
  banner.hidden = false;
}

// ---- save -----------------------------------------------------------------
async function save() {
  clearFieldErrors();
  const values = {};
  const parseErrors = {};
  for (const [key, f] of fields) {
    if (f.input.disabled || !isDirty(f)) continue;
    try { values[key] = parseValue(f.spec, f.input); }
    catch (e) { parseErrors[key] = e.message; }
  }
  if (Object.keys(parseErrors).length) {
    showFieldErrors(parseErrors);
    status("Fix the marked fields before saving.");
    return;
  }
  if (Object.keys(values).length === 0) { status("Nothing to save.", "ok"); return; }
  $("save").disabled = true;
  try {
    // plain fetch (not api()): a 422 body carries the per-field error map
    const r = await fetch("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ values }),
    });
    if (r.status === 401) { location.href = "/login"; return; }
    const body = await r.json().catch(() => ({}));
    if (!r.ok) {
      if (body.detail && body.detail.errors) {
        showFieldErrors(body.detail.errors);
        status("Some settings were rejected - see the marked fields.");
      } else {
        status(`Save failed: ${r.status} ${JSON.stringify(body.detail || body)}`);
      }
      return;
    }
    for (const [key, v] of Object.entries(values)) {
      const f = fields.get(key);
      f.initial = v;
      f.input.classList.remove("dirty");
    }
    status(body.changed.length
      ? `Saved: ${body.changed.join(", ")}`
      : "No changes (values already match).", "ok");
    showRestartBanner(body.pending_restart);
    refreshDirty();
  } catch (e) {
    status("Save failed: " + e.message);
  } finally {
    $("save").disabled = false;
  }
}

function revert() {
  clearFieldErrors();
  for (const f of fields.values()) {
    if (f.input.disabled) continue;
    if (f.spec.kind === "bool") f.input.checked = f.initial;
    else f.input.value = renderValue(f.spec, f.initial);
  }
  refreshDirty();
  status(null);
}

// ---- restart --------------------------------------------------------------
const sleep = (ms) => new Promise((res) => setTimeout(res, ms));

async function healthUp() {
  try { await fetch("/api/health", { cache: "no-store" }); return true; }
  catch { return false; }   // any HTTP response (even 503) means it's serving
}

async function restartApp() {
  if (refreshDirty() > 0 &&
      !confirm("There are unsaved edits - restart anyway? They will be lost.")) return;
  if (!confirm("Restart tally-ho now?\nUnder Docker (restart: unless-stopped) it is "
               + "back in seconds; without a supervisor the process just stops.")) return;
  try { await api("/api/restart", { method: "POST" }); }
  catch (e) { status("Restart request failed: " + e.message); return; }
  $("restart-overlay").hidden = false;
  // phase 1: wait for the old process to actually go down, so an early health
  // "ok" from the not-yet-exited server isn't mistaken for the new one
  for (let i = 0; i < 20 && await healthUp(); i++) await sleep(1000);
  // phase 2: wait for the new process to come up
  $("overlay-text").textContent = "Waiting for the server to come back…";
  for (let i = 0; i < 90; i++) {
    await sleep(2000);
    if (await healthUp()) { location.reload(); return; }
  }
  $("overlay-title").textContent = "Still down";
  $("overlay-text").textContent =
    "The server has not come back - if it runs without a supervisor it must "
    + "be started by hand. Reload this page once it's up.";
}

// ---- change password ------------------------------------------------------
function pwMsg(text, ok) {
  const el = $("pw-msg");
  el.textContent = text || "";
  el.className = "notice" + (text ? (ok ? " ok" : " err") : "");
}

async function changePassword(e) {
  e.preventDefault();
  const current = $("pw-current").value, next = $("pw-new").value;
  if (next !== $("pw-confirm").value) { pwMsg("The new passwords don't match."); return; }
  if (next.length < 8) { pwMsg("The new password needs at least 8 characters."); return; }
  $("pw-go").disabled = true;
  pwMsg(null);
  try {
    // plain fetch (not api()): here a 401 usually means "wrong current
    // password", which must not bounce the page to /login
    const r = await fetch("/api/password", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ current_password: current, new_password: next }),
    });
    if (r.ok) {
      $("pw-form").reset();
      pwMsg("Password changed - other signed-in sessions were signed out.", true);
      return;
    }
    let detail = r.statusText;
    try { const j = await r.json(); detail = detailText(j.detail ?? j); } catch {}
    if (r.status === 401 && detail === "authentication required") {   // session gone
      location.href = "/login";
      return;
    }
    pwMsg(r.status === 401 ? "The current password is incorrect." : detail);
  } catch (err) {
    pwMsg("Request failed: " + err.message);
  } finally {
    $("pw-go").disabled = false;
  }
}

// ---- boot -----------------------------------------------------------------
async function load() {
  const body = await api("/api/settings");
  writable = body.writable;
  $("intro").textContent = writable
    ? `Edits are saved to ${body.config_path}. Most settings apply immediately; `
      + `those marked "restart" apply on the next restart, and "env" fields are `
      + `controlled by an environment variable.`
    : "Read-only: this server was started without a config file to write.";
  if (writable) $("intro").textContent = `Saved to ${body.config_path}. Most settings apply at once; `
    + `"restart" ones on the next restart; "env" ones are set by an environment variable.`;
  sectionsMeta = body.sections;
  const frag = document.createDocumentFragment();
  for (const sec of body.sections) renderSection(sec, frag);
  const root = $("sections");
  root.textContent = "";
  root.appendChild(frag);
  $("save").disabled = !writable;
  try { $("show-adv").checked = localStorage.getItem(ADV_KEY) === "true"; } catch { /* ignore */ }
  buildNav();
  showRestartBanner(body.pending_restart);
  refreshDirty();
  applyFilters();
  trackActiveSection();
  jumpToHash();
}

$("logout").addEventListener("click", async () => {
  try { await api("/api/logout", { method: "POST" }); } catch {}
  location.href = "/login";
});
$("save").addEventListener("click", save);
$("pw-form").addEventListener("submit", changePassword);
$("revert").addEventListener("click", revert);
$("restart").addEventListener("click", restartApp);
$("sections").addEventListener("input", refreshDirty);
$("sections").addEventListener("change", () => { refreshDirty(); if ($("only-changed").checked) applyFilters(); });
$("q").addEventListener("input", applyFilters);
$("only-changed").addEventListener("change", applyFilters);
$("show-adv").addEventListener("change", (e) => {
  try { localStorage.setItem(ADV_KEY, String(e.target.checked)); } catch { /* ignore */ }
  applyFilters();
});
$("clear-q").addEventListener("click", () => {
  $("q").value = ""; $("only-changed").checked = false; applyFilters(); $("q").focus();
});
window.addEventListener("hashchange", jumpToHash);

load().catch((e) => status("Failed to load settings: " + e.message));
