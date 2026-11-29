// ntfy token manager (locations page): the form PUTs a value, the table and the watched-location
// dropdown only ever show names + a last-4 hint - the server never returns a
// saved token (write-only API).
import { $, api, clock, coalesced, esc, status } from "./util.js";

let names = [];

// The subscriber form's token <select>. Editing a location whose token was
// deleted (or saved under a name we don't know) gets an explicit "(missing)"
// option instead of silently clearing the reference on the next save.
function rebuildSelect(selected) {
  const sel = $("f-token");
  sel.innerHTML = `<option value="">none (public topic)</option>` +
    names.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
  if (selected && !names.includes(selected)) {
    sel.insertAdjacentHTML("beforeend",
      `<option value="${esc(selected)}">${esc(selected)} (missing - save it below)</option>`);
  }
  sel.value = selected || "";
}
export function setTokenSelect(name) { rebuildSelect(name); }

export const refreshTokens = coalesced(loadTokens);
async function loadTokens() {
  const rows = await api("/api/tokens");
  names = rows.map(t => t.name);
  rebuildSelect($("f-token").value);
  const tb = $("tokens");
  if (!rows.length) {
    tb.innerHTML = `<tr><td colspan="6" class="empty">No tokens saved - only needed for private ntfy topics.</td></tr>`;
    return;
  }
  // server = the ntfy origin the token is bound to; null = saved before
  // binding existed, which the daemon refuses to send until it is re-saved
  tb.innerHTML = rows.map(t => `<tr>
    <td>${esc(t.name)}</td>
    <td class="muted">${t.server ? esc(t.server)
      : `<span class="warn-note">not bound to a server - re-save it</span>`}</td>
    <td class="muted">${esc(t.hint)}</td>
    <td class="muted">${t.refs ? `${t.refs} location${t.refs === 1 ? "" : "s"}` : "-"}</td>
    <td class="muted">${clock(t.updated_at)}</td>
    <td class="num">
      <button type="button" class="tiny danger" data-tok-del="${esc(t.name)}"
        aria-label="Delete token ${esc(t.name)}">Delete</button>
    </td>
  </tr>`).join("");
}

export function initTokens() {
  $("tok-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = $("t-name").value.trim();
    try {
      await api(`/api/tokens/${encodeURIComponent(name)}`, { method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token: $("t-value").value,
                               server: $("t-server").value.trim() }) });
      $("tok-form").reset();   // restores the server field's https://ntfy.sh default
      status(`Token "${name}" saved.`, "ok");
      await refreshTokens.now();
    } catch (err) { status("Save failed: " + err.message); }
  });

  $("tokens").addEventListener("click", async (e) => {
    const btn = e.target.closest("button[data-tok-del]");
    if (!btn) return;
    const name = btn.dataset.tokDel;
    if (!confirm(`Delete token "${name}"?`)) return;
    try {
      await api(`/api/tokens/${encodeURIComponent(name)}`, { method: "DELETE" });
      status(`Token "${name}" deleted.`, "ok");
      await refreshTokens.now();
    } catch (err) { status("Delete failed: " + err.message); }
  });
}
