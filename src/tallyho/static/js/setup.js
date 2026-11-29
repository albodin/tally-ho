// First-run setup wizard (setup.html). External file, not an inline
// <script>: the pages are served with a CSP whose script-src is 'self' only.
import { $, detailText } from "./util.js";

const msg = (text, ok) => {
  const el = $("msg");
  el.textContent = text;
  el.className = "notice " + (ok ? "ok" : "err");
};

// After the wizard finishes, the setup server hands over to the real app on
// the same port - poll until it's up, then go straight to adding the first
// watched location (the wizard already signed us in).
async function waitForApp() {
  for (let i = 0; i < 90; i++) {
    await new Promise((r) => setTimeout(r, 1500));
    try {
      const h = await (await fetch("/api/health")).json();
      if (h.status !== "setup") { location.href = "/locations?welcome=1"; return; }
    } catch {}
  }
  msg("The app didn't come back up - check the container logs.", false);
}

$("f").addEventListener("submit", async (e) => {
  e.preventDefault();
  if ($("password").value !== $("confirm").value) {
    msg("Passwords don't match.", false);
    return;
  }
  $("go").disabled = true;
  try {
    const r = await fetch("/api/setup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        // whitespace is never part of the code - forgive a sloppy paste
        setup_code: $("code").value.replace(/\s+/g, ""),
        username: $("username").value.trim(),
        password: $("password").value,
        gfs_enabled: $("gfs").checked,
        hrrr_enabled: $("hrrr").checked,
        dem_enabled: $("dem").checked,
        gfs_keep_hours: Math.max(0, parseFloat($("keep").value) || 0),
      }),
    });
    if (r.ok) {
      msg("Setup complete - starting the app…", true);
      waitForApp();
      return;
    }
    let detail = r.statusText;
    try { const j = await r.json(); detail = detailText(j.detail ?? j); } catch {}
    if (r.status === 403) $("code").focus();
    msg(detail, false);
  } catch (err) {
    msg("server unreachable - " + err.message, false);
  }
  $("go").disabled = false;
});
