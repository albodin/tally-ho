// Doorbell listener. Reconnect handling is ours; refetching stays in the
// existing modules. `map` is eventName -> [refresher, ...].
//
// onDown(closed) fires as soon as the stream drops: closed=false while the
// browser is auto-retrying (readyState CONNECTING), closed=true once it gave
// up (CLOSED - e.g. a 401 after the session expired) and we retry ourselves.
// onUp() fires on every (re)connect, so the caller can resync what it missed.
import { api } from "./util.js";

export function connectEvents(map, { onUp, onDown }) {
  let es = null, retryMs = 2000;
  const open = () => {
    es = new EventSource("/api/events");
    es.onopen = () => { retryMs = 2000; onUp(); };
    for (const [name, fns] of Object.entries(map))
      es.addEventListener(name, () => fns.forEach(f => f().catch(() => {})));
    es.onerror = async () => {
      if (es.readyState !== EventSource.CLOSED) {   // browser is auto-retrying
        onDown(false);
        return;
      }
      // Permanent failure (spec: any non-200 - e.g. 401 after the 14-day session
      // expires; stops EventSource retrying forever). Probe with fetch:
      // api() redirects to /login on 401; otherwise back off and retry ourselves.
      onDown(true);
      try { await api("/api/stats"); } catch {}
      setTimeout(open, retryMs = Math.min(retryMs * 2, 30000));
    };
  };
  open();
}
