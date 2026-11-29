// Sign-in page (login.html). External file, not an inline <script>: the
// pages are served with a CSP whose script-src is 'self' only.
import { $, detailText } from "./util.js";

const err = (text) => {
  $("err").textContent = text;
  $("err").className = "notice" + (text ? " err" : "");
};

$("f").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("go").disabled = true;
  err("");
  try {
    const r = await fetch("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: $("username").value.trim(),
                             password: $("password").value }),
    });
    if (r.ok) { location.href = "/"; return; }
    let detail = r.statusText;
    try { const j = await r.json(); detail = detailText(j.detail ?? detail); } catch {}
    err(detail);
  } catch (e2) {
    err("server unreachable - " + e2.message);
  }
  $("go").disabled = false;
});
