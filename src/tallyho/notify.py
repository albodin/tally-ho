"""ntfy notifications + alert lifecycle.

* :class:`NtfyMessage` - the publish contract (title/priority/tags/click/
  actions, plus an ntfy *sequence id* and a publish/delete op).
* :class:`NtfySink` - pluggable transport; :class:`HttpNtfySink` posts to a real
  ntfy server, :class:`QueuedNtfySink` sends from a background thread with
  retries, :class:`FakeNtfySink` records messages for tests. Sinks report each
  message's final delivery outcome through ``on_result`` so the alert rows it
  stands for show whether the push actually went out.
* :class:`AlertManager` - the alert lifecycle with persistent de-dup:

  - one evolving notification per (watched location, flight): AIRBORNE (an
    outlook launch is now up) -> INBOUND (descent-gated) -> UPDATE (throttled)
    / LEFT_AREA -> LANDED, all on one ntfy sequence id so each replaces the
    last on clients that support it (Android, web);
  - one evolving outlook *digest* per location, re-pushed only when the set
    of likely launches materially changes, deleted when they have all flown.

Per-location preferences (:class:`~tallyho.models.Subscriber`): which alert
kinds to push, quiet hours (every push inside them is capped at priority 2 -
silent), and the outlook probability threshold.

Secrets: a subscriber stores only a *token reference* (the name of a token
saved in the DB); :class:`HttpNtfySink` resolves it to the bearer token at
send time via its injected ``token_lookup`` (normally ``Store.get_ntfy_token``)
and attaches it only when the message goes to the origin the token is bound to.

Untrusted text: serials, sonde types and launch-site names come from public
SondeHub data. Messages are published as ntfy JSON (not headers - a header
can't carry non-Latin-1 text or a CR/LF, and ``Actions`` header syntax lets a
``;`` in a serial add buttons), URLs get the serial percent-encoded, and the
bodies are plain text (no markdown: iOS shows it raw, and plain text can't be
made into a link), with untrusted values reduced to printable characters.
"""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import re
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, time as dtime, timedelta, timezone

from .config import Config, display_tzinfo
from windfall.geo import bearing_deg, compass_point, haversine_km
from .geofence import Match, geofence_matches
from .models import (NTFY_TOPIC_RE, QUIET_TIME_RE, AlertType, FlightState,
                     Prediction, Subscriber, ntfy_origin, ntfy_server_error)
from .outlook import outlook_serial
from .store import Store

log = logging.getLogger(__name__)

_KM_PER_MI = 1.609344
_M_PER_FT = 0.3048


def _dist(km: float, units: str) -> str:
    """Distance for a push: one decimal under 10, whole numbers above."""
    v, u = (km / _KM_PER_MI, "mi") if units == "imperial" else (km, "km")
    return f"{v:.1f} {u}" if v < 10 else f"{v:.0f} {u}"


def _dist5(km: float, units: str) -> str:
    """A forecast distance, rounded to 5 (km or mi) - an outlook landing is
    good to tens of km, so 185.4 km would be false precision."""
    v, u = (km / _KM_PER_MI, "mi") if units == "imperial" else (km, "km")
    r = int(round(v / 5.0)) * 5
    return f"<5 {u}" if r == 0 else f"{r} {u}"


def _alt(m: float, units: str) -> str:
    return f"{m / _M_PER_FT:.0f} ft" if units == "imperial" else f"{m:.0f} m"


def _plain(text: object, limit: int = 120) -> str:
    """Untrusted value for a plain-text field: printable only, length-capped."""
    return "".join(ch for ch in str(text) if ch.isprintable())[:limit]


# ntfy sequence ids share the topic charset; serials can carry '.', and a
# long one could overflow the 64-char cap (then a hash keeps it unique).
_SEQ_BAD = re.compile(r"[^-_A-Za-z0-9]")


def _seq_id(*parts: object) -> str:
    s = "-".join(_SEQ_BAD.sub("_", str(p)) for p in parts)
    if len(s) > 64:
        s = s[:47] + "-" + hashlib.sha1(s.encode()).hexdigest()[:16]
    return s


@dataclass(slots=True)
class NtfyMessage:
    server: str
    topic: str
    title: str
    body: str
    priority: int = 3
    tags: list[str] = field(default_factory=list)
    click: str | None = None
    # ntfy JSON action objects, e.g. {"action": "view", "label": ..., "url": ...}
    actions: list[dict] = field(default_factory=list)
    token_ref: str | None = None
    markdown: bool = False
    # ntfy sequence id: a later message with the same id replaces (or, with
    # op="delete", removes) the earlier notification on supporting clients
    sequence_id: str | None = None
    op: str = "publish"                  # "publish" | "delete"
    kind: str | None = None              # AlertType value this push carries
    # (subscriber_id, serial, launch_day, alert_type) of the alert rows this
    # push stands for - their delivery status follows its outcome
    alert_keys: list[tuple] = field(default_factory=list)


# HttpNtfySink.deliver outcomes
SENT, RETRY, FAILED = "sent", "retry", "failed"


class NtfySink:
    # set by AlertManager: called as on_result(msg, outcome, detail) once a
    # message's delivery has settled (SENT or FAILED, after any retries)
    on_result = None

    def send(self, msg: NtfyMessage) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def _report(self, msg: NtfyMessage, outcome: str, detail: str | None = None) -> None:
        cb = self.on_result
        if cb is None or not msg.alert_keys:
            return
        try:
            cb(msg, outcome, detail)
        except Exception:  # noqa: BLE001 - a status write must never break a send
            log.exception("recording ntfy delivery status failed")


class FakeNtfySink(NtfySink):
    """Records messages instead of sending - the offline test sink."""

    def __init__(self):
        self.sent: list[NtfyMessage] = []

    def send(self, msg: NtfyMessage) -> bool:
        self.sent.append(msg)
        self._report(msg, SENT)
        return True


def _without_copy(actions: list[dict]) -> list[dict]:
    return [a for a in actions if a.get("action") != "copy"]


class HttpNtfySink(NtfySink):
    """Publishes to a real ntfy server as JSON via stdlib urllib (no extra
    dependency): ``POST <server>/`` with the topic in the body, the form ntfy
    documents for JSON publishing; ``op="delete"`` is ``DELETE
    <server>/<topic>/<sequence_id>``.

    ``token_lookup`` maps a token name (``Subscriber.ntfy_token_ref``) to
    ``{"token", "server"}`` (normally ``Store.get_ntfy_token``) - resolved per
    send so a token saved or rotated in the web UI takes effect immediately.
    The token is attached only when the message's server has the token's
    bound origin; otherwise it is withheld (and the send likely fails auth -
    logged), so a saved token can never be steered to another host."""

    def __init__(self, timeout: float = 10.0, token_lookup=None):
        self.timeout = timeout
        self.token_lookup = token_lookup

    def _token_for(self, msg: NtfyMessage) -> str | None:
        if not msg.token_ref or self.token_lookup is None:
            return None
        entry = self.token_lookup(msg.token_ref)
        if not entry:
            return None
        bound = entry.get("server")
        if bound is None or bound != ntfy_origin(msg.server):
            log.warning("ntfy token %r is bound to %s, not %s - sending without it",
                        msg.token_ref, bound or "no server (re-save it)",
                        ntfy_origin(msg.server))
            return None
        return entry.get("token")

    def _request(self, msg: NtfyMessage, method: str, url: str,
                 payload: dict | None, info: dict | None) -> tuple[str, int | None]:
        import urllib.error
        import urllib.request

        headers = {}
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        token = self._token_for(msg)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if 200 <= resp.status < 300:
                    return SENT, resp.status
                if info is not None:
                    info["detail"] = f"HTTP {resp.status}"
                return FAILED, resp.status
        except urllib.error.HTTPError as e:
            retry = e.code == 429 or e.code >= 500
            if info is not None:
                info["detail"] = f"HTTP {e.code} from the ntfy server"
            log.warning("ntfy rejected the message for topic %s: HTTP %d%s",
                        msg.topic, e.code, " (will retry)" if retry else "")
            return (RETRY if retry else FAILED), e.code
        except Exception as e:  # noqa: BLE001 - network errors of every flavour
            if info is not None:
                info["detail"] = _plain(f"network error: {e}", 200)
            log.warning("ntfy send failed for topic %s: %s", msg.topic, e)
            return RETRY, None

    def deliver(self, msg: NtfyMessage, info: dict | None = None) -> str:
        """One delivery attempt: SENT, RETRY (network error, 429, 5xx - worth
        another try) or FAILED (bad destination, rejected 4xx). ``info`` (a
        dict) receives a human ``detail`` on failure."""
        err = ntfy_server_error(msg.server)
        if err is not None or not NTFY_TOPIC_RE.fullmatch(msg.topic or ""):
            log.error("ntfy send skipped: invalid destination %r / topic %r%s",
                      msg.server, msg.topic, f" (server {err})" if err else "")
            if info is not None:
                info["detail"] = "invalid ntfy server or topic"
            return FAILED
        base = msg.server.strip().rstrip("/")
        if msg.op == "delete":
            if not msg.sequence_id or not NTFY_TOPIC_RE.fullmatch(msg.sequence_id):
                return FAILED
            outcome, code = self._request(
                msg, "DELETE", f"{base}/{msg.topic}/{msg.sequence_id}", None, info)
            # already gone (or a server without delete support): nothing to retry
            return SENT if code in (404, 405, 410) else outcome
        payload = {"topic": msg.topic, "title": msg.title, "message": msg.body,
                   "priority": msg.priority}
        if msg.tags:
            payload["tags"] = list(msg.tags)
        if msg.click:
            payload["click"] = msg.click
        if msg.actions:
            payload["actions"] = list(msg.actions)
        if msg.markdown:
            payload["markdown"] = True
        if msg.sequence_id:
            payload["sequence_id"] = msg.sequence_id
        outcome, code = self._request(msg, "POST", base + "/", payload, info)
        if code == 400 and msg.actions and len(_without_copy(msg.actions)) < len(msg.actions):
            # A server older than the "copy" action (ntfy < 2.17) rejects the
            # whole message over it: the alert matters more than the button.
            log.info("ntfy server rejected the copy action; resending without it")
            payload["actions"] = _without_copy(msg.actions)
            if not payload["actions"]:
                del payload["actions"]
            outcome, code = self._request(msg, "POST", base + "/", payload, info)
        return outcome

    def send(self, msg: NtfyMessage) -> bool:
        info: dict = {}
        outcome = self.deliver(msg, info)
        self._report(msg, SENT if outcome == SENT else FAILED, info.get("detail"))
        return outcome == SENT


class QueuedNtfySink(NtfySink):
    """Hands messages to a background sender thread, so the ingest consumer
    never waits on ntfy (a blackholed server costs ``timeout`` per send, and
    an outlook refresh can fire several at once). Transient failures are
    retried with backoff - the alert de-dup row is written before the send,
    so a send that is simply dropped would be lost for good.

    Until :meth:`start` it sends inline (one attempt, the inner sink's
    result) - like PredictWorker, so tests and replay stay synchronous. Once
    started, ``send`` returns True when the message is queued ("accepted for
    delivery"); the final outcome reaches ``on_result`` from the sender
    thread. The queue is bounded; on overflow the oldest pending message is
    dropped (and reported failed) with a warning."""

    def __init__(self, inner: HttpNtfySink, retry_delays=(5.0, 30.0, 120.0),
                 maxsize: int = 1000):
        self.inner = inner
        self.retry_delays = tuple(retry_delays)
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run, name="ntfy-sender", daemon=True)
            self._thread.start()

    def send(self, msg: NtfyMessage) -> bool:
        if self._thread is None:
            info: dict = {}
            outcome = self.inner.deliver(msg, info)
            self._report(msg, SENT if outcome == SENT else FAILED, info.get("detail"))
            return outcome == SENT
        while True:
            try:
                self._q.put_nowait(msg)
                return True
            except queue.Full:
                try:
                    dropped = self._q.get_nowait()
                    log.warning("ntfy send queue full; dropped the oldest pending "
                                "message (topic %s)", dropped.topic)
                    self._report(dropped, FAILED, "dropped: the send queue was full")
                except queue.Empty:
                    pass

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                msg = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._deliver_with_retry(msg)
            except Exception:  # noqa: BLE001 - the sender thread must survive
                log.exception("ntfy sender error")

    def _deliver_with_retry(self, msg: NtfyMessage) -> None:
        info: dict = {}
        for attempt in range(len(self.retry_delays) + 1):
            info.clear()
            outcome = self.inner.deliver(msg, info)
            if outcome != RETRY:
                self._report(msg, outcome, info.get("detail"))
                return
            if attempt == len(self.retry_delays) or self._stop.is_set():
                break
            if self._stop.wait(self.retry_delays[attempt]):
                break
        log.error("ntfy alert for topic %s not delivered after %d attempt(s): %s",
                  msg.topic, attempt + 1, msg.title)
        detail = info.get("detail") or "not delivered"
        self._report(msg, FAILED, f"{detail} (gave up after {attempt + 1} attempt(s))")

    def pending(self) -> int:
        return self._q.qsize()

    def stop(self, drain_seconds: float = 5.0) -> None:
        """Give queued messages up to ``drain_seconds`` to go out (first
        attempt only - no backoff waits), then stop the thread."""
        deadline = time.monotonic() + drain_seconds
        while not self._q.empty() and time.monotonic() < deadline \
                and self._thread is not None and self._thread.is_alive():
            time.sleep(0.05)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(0.0, deadline - time.monotonic()) + 1.0)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse_dt(s: str | None) -> datetime | None:
    if not s:
        return None
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _parse_hhmm(s: str | None) -> dtime | None:
    if not s or not QUIET_TIME_RE.fullmatch(s):
        return None
    h, m = s.split(":")
    return dtime(int(h), int(m))


# AIRBORNE matching: a live flight is "the launch the outlook warned about"
# when it went up within this distance of the site and this long of the
# planned launch time (releases drift either side of the schedule)
AIRBORNE_SITE_KM = 15.0
AIRBORNE_WINDOW = timedelta(hours=2)


class AlertManager:
    """Lifecycle-aware alerting with persistent de-dup."""

    def __init__(self, cfg: Config, store: Store, sink: NtfySink):
        self.cfg = cfg
        self.store = store
        self.sink = sink
        self._tz = display_tzinfo(cfg)   # human-facing time zone (see config)
        if hasattr(sink, "on_result"):
            sink.on_result = self._on_delivery

    # ---- delivery status -------------------------------------------------
    def _on_delivery(self, msg: NtfyMessage, outcome: str, detail: str | None) -> None:
        """Sink callback (any thread): mirror the final outcome onto the alert
        rows the push stands for."""
        self.store.set_alert_delivery(
            msg.alert_keys, "sent" if outcome == SENT else "failed",
            None if outcome == SENT else (detail or "not delivered"), _utcnow())

    def _send(self, msg: NtfyMessage) -> bool:
        return self.sink.send(msg)

    # ---- per-location preferences ------------------------------------------
    def _quiet(self, sub: Subscriber, now: datetime) -> bool:
        start, end = _parse_hhmm(sub.quiet_start), _parse_hhmm(sub.quiet_end)
        if start is None or end is None or start == end:
            return False
        t = now.astimezone(self._tz).time().replace(second=0, microsecond=0)
        if start < end:
            return start <= t < end
        return t >= start or t < end            # the window wraps midnight

    def _msg(self, sub: Subscriber, now: datetime, **kw) -> NtfyMessage:
        """A message to ``sub``'s ntfy target, with quiet hours applied."""
        msg = NtfyMessage(server=sub.ntfy_server, topic=sub.ntfy_topic,
                          token_ref=sub.ntfy_token_ref, **kw)
        if self._quiet(sub, now):
            msg.priority = min(msg.priority, 2)
        return msg

    @staticmethod
    def _pushable(sub: Subscriber) -> bool:
        return sub.active and sub.notify_enabled and sub.id is not None

    # ---- INBOUND / UPDATE / LEFT_AREA (called per descent prediction) ------
    def handle_prediction(
        self,
        flight,
        prediction: Prediction,
        subscribers: list[Subscriber],
        now: datetime | None = None,
    ) -> list[NtfyMessage]:
        """Process a fresh prediction. INBOUND only fires from DESCENT."""
        if flight.state != FlightState.DESCENT:
            return []
        now = now or _utcnow()
        sent: list[NtfyMessage] = []
        inside: set[int] = set()
        for m in geofence_matches(prediction.land_lat, prediction.land_lon, subscribers):
            sub = m.subscriber
            inside.add(sub.id)
            if not sub.notify_enabled:
                continue  # watch-only location: matched for the map, never pushed
            inbound = self.store.get_alert(sub.id, flight.serial, flight.launch_day,
                                           AlertType.INBOUND)
            if inbound is None:
                if not sub.wants("inbound"):
                    continue
                msg = self._inbound_msg(flight, prediction, m, now)
                if self.store.record_alert(sub.id, flight.serial, flight.launch_day,
                                           AlertType.INBOUND, m.distance_km,
                                           prediction.land_lat, prediction.land_lon,
                                           now, delivery="pending"):
                    if self._send(msg):
                        sent.append(msg)
            elif sub.wants("update"):
                upd = self._maybe_update(flight, prediction, m, inbound, now)
                if upd is not None:
                    sent.append(upd)
        for sub in subscribers:
            if sub.id in inside or not self._pushable(sub) or not sub.wants("update"):
                continue
            left = self._maybe_left_area(flight, prediction, sub, now)
            if left is not None:
                sent.append(left)
        return sent

    def _maybe_update(self, flight, prediction, m: Match, inbound: dict,
                      now: datetime) -> NtfyMessage | None:
        if self.cfg.notify.update_move_km <= 0:
            return None
        sub = m.subscriber
        prev = self.store.get_alert(sub.id, flight.serial, flight.launch_day, AlertType.UPDATE)
        ref = prev or inbound
        ref_lat, ref_lon = ref.get("land_lat"), ref.get("land_lon")
        if ref_lat is None or ref_lon is None:
            return None
        moved = haversine_km(prediction.land_lat, prediction.land_lon, ref_lat, ref_lon)
        if moved < self.cfg.notify.update_move_km:
            return None
        last_sent = self.store.last_alert_at(sub.id, flight.serial, flight.launch_day,
                                             AlertType.UPDATE)
        if last_sent is not None:
            if (now - last_sent).total_seconds() < self.cfg.notify.update_throttle_seconds:
                return None
        msg = self._update_msg(flight, prediction, m, moved, now)
        self.store.upsert_alert(sub.id, flight.serial, flight.launch_day, AlertType.UPDATE,
                                m.distance_km, prediction.land_lat, prediction.land_lon,
                                now, delivery="pending")
        return msg if self._send(msg) else None

    def _maybe_left_area(self, flight, prediction, sub: Subscriber,
                         now: datetime) -> NtfyMessage | None:
        """Once per (location, flight): an INBOUND flight's landing is now
        clearly outside the circle - by more than the prediction's own
        uncertainty (min 1 km), so one wobble across the edge doesn't fire."""
        if self.store.get_alert(sub.id, flight.serial, flight.launch_day,
                                AlertType.INBOUND) is None:
            return None
        d = haversine_km(sub.lat, sub.lon, prediction.land_lat, prediction.land_lon)
        if d <= sub.radius_km + max(1.0, prediction.uncertainty_radius_km or 0.0):
            return None
        if not self.store.record_alert(sub.id, flight.serial, flight.launch_day,
                                       AlertType.LEFT_AREA, d, prediction.land_lat,
                                       prediction.land_lon, now, delivery="pending"):
            return None
        msg = self._left_area_msg(flight, prediction, sub, d, now)
        return msg if self._send(msg) else None

    # ---- LANDED (called on the LANDED transition) ------------------------
    def handle_landed(
        self, flight, subscribers: list[Subscriber], now: datetime | None = None
    ) -> list[NtfyMessage]:
        """Final 'go recover it' alert keyed on the actual last-known position.

        Sent to subscribers within radius of the actual landing *and* to any who
        received an INBOUND (so a wandered INBOUND gets corrected)."""
        now = now or _utcnow()
        if flight.last_lat is None or flight.last_lon is None:
            return []
        sent: list[NtfyMessage] = []
        for sub in subscribers:
            if not sub.active or not sub.notify_enabled or not sub.wants("landed"):
                continue
            d = haversine_km(sub.lat, sub.lon, flight.last_lat, flight.last_lon)
            inside = d <= sub.radius_km
            had_inbound = self.store.get_alert(
                sub.id, flight.serial, flight.launch_day, AlertType.INBOUND) is not None
            if not (inside or had_inbound):
                continue
            if self.store.record_alert(sub.id, flight.serial, flight.launch_day,
                                       AlertType.LANDED, d, flight.last_lat,
                                       flight.last_lon, now, delivery="pending"):
                msg = self._landed_msg(flight, sub, d, now)
                if self._send(msg):
                    sent.append(msg)
        return sent

    # ---- AIRBORNE (a warned-about outlook launch is now in the air) ---------
    def handle_airborne(
        self, flight, subscribers: list[Subscriber],
        prediction: Prediction | None = None, now: datetime | None = None,
    ) -> list[NtfyMessage]:
        """Tie a live flight back to the outlook launch a location was warned
        about: launched within AIRBORNE_SITE_KM of a site that has an OUTLOOK
        alert row for that location, first heard within AIRBORNE_WINDOW of the
        row's launch time. Pushed once per (location, flight), on the flight's
        sequence id - so the INBOUND that may follow replaces it."""
        if flight.state == FlightState.LANDED or flight.first_seen is None \
                or flight.launch_lat is None or flight.launch_lon is None:
            return []
        subs = {s.id: s for s in subscribers if self._pushable(s) and s.wants("outlook")}
        if not subs:
            return []
        now = now or _utcnow()
        day = flight.first_seen.date()
        sent: list[NtfyMessage] = []
        rows = self.store.outlook_alert_rows([day - timedelta(days=1), day,
                                              day + timedelta(days=1)])
        for row in rows:
            sub = subs.get(row["subscriber_id"])
            det = row["detail"]
            launch = _parse_dt(det.get("launch_time"))
            if sub is None or launch is None or det.get("site_lat") is None:
                continue
            if haversine_km(det["site_lat"], det["site_lon"], flight.launch_lat,
                            flight.launch_lon) > AIRBORNE_SITE_KM:
                continue
            if abs(flight.first_seen - launch) > AIRBORNE_WINDOW:
                continue
            d = lat = lon = None
            if prediction is not None:
                lat, lon = prediction.land_lat, prediction.land_lon
                d = haversine_km(sub.lat, sub.lon, lat, lon)
            if self.store.record_alert(sub.id, flight.serial, flight.launch_day,
                                       AlertType.AIRBORNE, d, lat, lon, now,
                                       detail=det, delivery="pending"):
                msg = self._airborne_msg(flight, sub, det, prediction, d, now)
                if self._send(msg):
                    sent.append(msg)
        return sent

    # ---- OUTLOOK digest (called per applied outlook refresh) ---------------
    def handle_outlook(
        self, rows: list[dict], subscribers: list[Subscriber],
        now: datetime | None = None,
    ) -> list[NtfyMessage]:
        """One evolving heads-up per watched location listing the future
        launches likely to land inside its circle: probability >= the
        location's threshold (``outlook_min_p``, else
        ``outlook.notify_probability``) and launch within
        ``outlook.notify_lead_hours``. Re-pushed (replacing the previous one
        via its sequence id) only on a material change - a launch newly
        qualifies, one's probability moves by ``outlook.notify_change``, one
        firms up (inside ``notify_firm_hours`` at ``notify_firm_probability``)
        or drops out because its chance fell. Launches that just flew drop
        silently, and once all have, the notification is deleted."""
        now = now or _utcnow()
        sent: list[NtfyMessage] = []
        cycle = next((r.get("gfs_cycle") for r in rows if r.get("gfs_cycle")), None)
        for sub in subscribers:
            if not self._pushable(sub) or not sub.wants("outlook"):
                continue
            msg = self._outlook_digest(sub, rows, cycle, now)
            if msg is not None:
                sent.append(msg)
        return sent

    def _outlook_items(self, sub: Subscriber, rows: list[dict],
                       now: datetime) -> dict[str, dict]:
        oc = self.cfg.outlook
        lead = oc.notify_lead_hours * 3600.0
        thr = sub.outlook_min_p if sub.outlook_min_p is not None else oc.notify_probability
        items: dict[str, dict] = {}
        for row in rows:
            launch = row["launch_time"]
            until = (launch - now).total_seconds()
            if not (0.0 < until <= lead) or row.get("land_lat") is None:
                continue
            p = float((row.get("probs") or {}).get(sub.id, 0.0))
            if p < thr:
                continue
            eta = row.get("land_eta")
            items[f"{row['site_id']}|{launch.isoformat()}"] = {
                "site_id": row["site_id"],
                "site_name": _plain(row.get("site_name") or row["site_id"], 60),
                "site_lat": row.get("site_lat"), "site_lon": row.get("site_lon"),
                "launch_time": launch.isoformat(),
                "land_lat": row["land_lat"], "land_lon": row["land_lon"],
                "land_eta": eta.isoformat() if eta else None,
                "radius_km": row.get("radius_km"),
                "distance_km": haversine_km(sub.lat, sub.lon, row["land_lat"],
                                            row["land_lon"]),
                "p": round(p, 3),
                "firm": until <= oc.notify_firm_hours * 3600.0
                        and p >= oc.notify_firm_probability,
            }
        return items

    def _outlook_digest(self, sub: Subscriber, rows: list[dict],
                        cycle: datetime | None, now: datetime) -> NtfyMessage | None:
        current = self._outlook_items(sub, rows, now)
        state = self.store.get_outlook_digest(sub.id)
        prev: dict[str, dict] = (state or {}).get("items") or {}
        change = self.cfg.outlook.notify_change
        new = [k for k in current if k not in prev]
        moved = [k for k in current if k in prev
                 and abs(current[k]["p"] - prev[k]["p"]) >= change]
        firmed = [k for k in current if k in prev
                  and current[k]["firm"] and not prev[k].get("firm")]
        fell, flown = [], []
        for k, it in prev.items():
            if k not in current:
                lt = _parse_dt(it.get("launch_time"))
                (flown if lt is not None and lt <= now else fell).append(it)

        if not (new or moved or firmed or fell):
            if prev and not current:
                # every listed launch has flown: take the heads-up down
                self.store.delete_outlook_digest(sub.id)
                msg = self._msg(sub, now, title="", body="", op="delete",
                                sequence_id=self._digest_seq(sub), kind="OUTLOOK")
                self._send(msg)
                return msg
            if flown:
                # quietly forget the flown ones; keep the values as last shown
                self.store.set_outlook_digest(
                    sub.id, {k: prev[k] for k in current}, state["sent_at"] or now)
            return None

        if not current:
            msg = self._outlook_gone_msg(sub, fell, now)
            self.store.delete_outlook_digest(sub.id)
            self._send(msg)
            return msg

        keys = []
        for it in current.values():
            launch = _parse_dt(it["launch_time"])
            serial = outlook_serial(it["site_id"], launch)
            detail = {k: it[k] for k in ("site_id", "site_name", "site_lat",
                                         "site_lon", "launch_time", "p")}
            if not self.store.record_alert(sub.id, serial, launch.date(),
                                           AlertType.OUTLOOK, it["distance_km"],
                                           it["land_lat"], it["land_lon"], now,
                                           detail=detail, delivery="pending"):
                self.store.update_alert_detail(sub.id, serial, launch.date(),
                                               AlertType.OUTLOOK, detail)
            keys.append((sub.id, serial, launch.date(), AlertType.OUTLOOK.value))
        self.store.set_alert_delivery(keys, "pending", None, now)
        msg = self._outlook_digest_msg(sub, current, fell, cycle, now)
        msg.alert_keys = keys
        self.store.set_outlook_digest(sub.id, current, now)
        self._send(msg)
        return msg

    # ---- message formatting ----------------------------------------------
    def _local(self, dt: datetime) -> datetime:
        return dt.astimezone(self._tz)

    def _hhmm_tz(self, dt: datetime) -> str:
        return self._local(dt).strftime("%H:%M %Z")

    def _when(self, dt: datetime, now: datetime) -> str:
        """HH:MM in the display tz, with the weekday when it isn't today."""
        loc = self._local(dt)
        return loc.strftime("%H:%M") if loc.date() == self._local(now).date() \
            else loc.strftime("%a %H:%M")

    def _eta_phrase(self, eta: datetime, now: datetime) -> str:
        mins = (eta - now).total_seconds() / 60.0
        if mins < 1:
            return "now"
        if mins <= 90:
            return f"in ~{round(mins)} min"
        return f"at {self._local(eta).strftime('%H:%M')}"

    @staticmethod
    def _flight_seq(sub: Subscriber, flight) -> str:
        return _seq_id("th", sub.id, flight.serial, f"{flight.launch_day:%Y%m%d}")

    @staticmethod
    def _digest_seq(sub: Subscriber) -> str:
        return _seq_id("th", sub.id, "outlook")

    @staticmethod
    def _key(sub: Subscriber, flight, atype: AlertType) -> tuple:
        return (sub.id, flight.serial, flight.launch_day, atype.value)

    def _live_actions(self, serial: str, lat: float, lon: float,
                      copy: bool = False) -> list[dict]:
        acts = [{"action": "view", "label": "Navigate",
                 "url": f"geo:{lat:.5f},{lon:.5f}?q={lat:.5f},{lon:.5f}"}]
        if copy:
            acts.append({"action": "copy", "label": "Copy coords",
                         "value": f"{lat:.5f}, {lon:.5f}"})
        acts.extend(self._track_action(serial))
        return acts

    def _inbound_msg(self, flight, prediction: Prediction, m: Match,
                     now: datetime) -> NtfyMessage:
        sub = m.subscriber
        stype = _plain(flight.type or "Sonde", 32)
        title = (f"{stype} lands {self._eta_phrase(prediction.land_eta, now)} · "
                 f"{_dist(m.distance_km, sub.units)} {m.compass} of {_plain(sub.name, 40)}")
        return self._msg(
            sub, now, title=title, body=self._body(flight, prediction, m),
            priority=4, tags=["balloon"],
            click=self._map_url(prediction.land_lat, prediction.land_lon),
            actions=self._live_actions(flight.serial, prediction.land_lat,
                                       prediction.land_lon),
            sequence_id=self._flight_seq(sub, flight), kind=AlertType.INBOUND.value,
            alert_keys=[self._key(sub, flight, AlertType.INBOUND)])

    def _update_msg(self, flight, prediction: Prediction, m: Match, moved: float,
                    now: datetime) -> NtfyMessage:
        sub = m.subscriber
        stype = _plain(flight.type or "Sonde", 32)
        title = (f"Update: {stype} lands {self._eta_phrase(prediction.land_eta, now)} · "
                 f"{_dist(m.distance_km, sub.units)} {m.compass} of {_plain(sub.name, 40)}")
        body = (self._body(flight, prediction, m)
                + f"\nMoved {_dist(moved, sub.units)} since last alert.")
        return self._msg(
            sub, now, title=title, body=body, priority=3,
            tags=["balloon", "arrows_counterclockwise"],
            click=self._map_url(prediction.land_lat, prediction.land_lon),
            actions=self._live_actions(flight.serial, prediction.land_lat,
                                       prediction.land_lon),
            sequence_id=self._flight_seq(sub, flight), kind=AlertType.UPDATE.value,
            alert_keys=[self._key(sub, flight, AlertType.UPDATE)])

    def _left_area_msg(self, flight, prediction: Prediction, sub: Subscriber,
                       d: float, now: datetime) -> NtfyMessage:
        stype = _plain(flight.type or "Sonde", 32)
        name = _plain(sub.name, 40)
        compass = compass_point(bearing_deg(sub.lat, sub.lon, prediction.land_lat,
                                            prediction.land_lon))
        title = (f"{stype} now expected outside {name}'s area · "
                 f"{_dist(d, sub.units)} {compass}")
        body = (
            f"{_plain(flight.serial)} ({stype}) is now predicted to land at "
            f"{prediction.land_lat:.4f}, {prediction.land_lon:.4f} "
            f"(±{_dist(prediction.uncertainty_radius_km, sub.units)}), "
            f"{_dist(d, sub.units)} {compass} of {name} - outside its "
            f"{_dist(sub.radius_km, sub.units)} circle.\n"
            f"ETA {self._hhmm_tz(prediction.land_eta)}"
        )
        return self._msg(
            sub, now, title=title, body=body, priority=3,
            tags=["balloon", "arrow_right"],
            click=self._map_url(prediction.land_lat, prediction.land_lon),
            actions=self._live_actions(flight.serial, prediction.land_lat,
                                       prediction.land_lon),
            sequence_id=self._flight_seq(sub, flight), kind=AlertType.LEFT_AREA.value,
            alert_keys=[self._key(sub, flight, AlertType.LEFT_AREA)])

    def _landed_msg(self, flight, sub: Subscriber, distance_km: float,
                    now: datetime) -> NtfyMessage:
        stype = _plain(flight.type or "Sonde", 32)
        name = _plain(sub.name, 40)
        compass = compass_point(bearing_deg(sub.lat, sub.lon, flight.last_lat,
                                            flight.last_lon))
        title = f"{stype} landed {_dist(distance_km, sub.units)} {compass} of {name}"
        heard = (f" at {self._hhmm_tz(flight.last_seen)}"
                 if flight.last_seen is not None else "")
        alt = (f", alt {_alt(flight.last_alt, sub.units)}"
               if flight.last_alt is not None else "")
        body = (
            f"{_plain(flight.serial)} ({stype}) last heard{heard}\n"
            f"{flight.last_lat:.5f}, {flight.last_lon:.5f}{alt}\n"
            f"{_dist(distance_km, sub.units)} {compass} of {name}"
        )
        return self._msg(
            sub, now, title=title, body=body, priority=4,
            tags=["balloon", "white_check_mark"],
            click=self._map_url(flight.last_lat, flight.last_lon),
            actions=self._live_actions(flight.serial, flight.last_lat,
                                       flight.last_lon, copy=True),
            sequence_id=self._flight_seq(sub, flight), kind=AlertType.LANDED.value,
            alert_keys=[self._key(sub, flight, AlertType.LANDED)])

    def _airborne_msg(self, flight, sub: Subscriber, det: dict,
                      prediction: Prediction | None, d: float | None,
                      now: datetime) -> NtfyMessage:
        stype = _plain(flight.type or "Sonde", 32)
        name = _plain(sub.name, 40)
        site = _plain(det.get("site_name") or det.get("site_id") or "launch site", 60)
        p = float(det.get("p") or 0.0)
        title = f"{site} launch is up · forecast gave {p:.0%} near {name}"
        lines = [f"{stype} {_plain(flight.serial)} launched from {site} at "
                 f"{self._hhmm_tz(flight.first_seen)}."]
        if prediction is not None and d is not None:
            compass = compass_point(bearing_deg(sub.lat, sub.lon, prediction.land_lat,
                                                prediction.land_lon))
            where = "inside" if d <= sub.radius_km else "outside"
            lines.append(f"Currently predicted to land {_dist(d, sub.units)} {compass} "
                         f"of {name} ({where} its {_dist(sub.radius_km, sub.units)} "
                         f"circle) at {self._hhmm_tz(prediction.land_eta)}.")
        lines.append(f"Tracking it now - this notification updates if it heads "
                     f"for {name}.")
        click = (self._map_url(prediction.land_lat, prediction.land_lon)
                 if prediction is not None
                 else self.cfg.notify.track_url_template.format(
                     serial=urllib.parse.quote(flight.serial, safe="")))
        return self._msg(
            sub, now, title=title, body="\n".join(lines), priority=3,
            tags=["balloon", "rocket"], click=click,
            actions=self._track_action(flight.serial),
            sequence_id=self._flight_seq(sub, flight), kind=AlertType.AIRBORNE.value,
            alert_keys=[self._key(sub, flight, AlertType.AIRBORNE)])

    def _outlook_line(self, it: dict, sub: Subscriber, now: datetime) -> str:
        launch = _parse_dt(it["launch_time"])
        b = bearing_deg(sub.lat, sub.lon, it["land_lat"], it["land_lon"])
        eta = _parse_dt(it.get("land_eta"))
        lands = f"lands ~{self._local(eta).strftime('%H:%M')}, " if eta else "lands "
        rad = (f" (±{_dist5(it['radius_km'], sub.units)})"
               if it.get("radius_km") is not None else "")
        return (f"{self._when(launch, now)} {it['site_name']} · {it['p']:.0%} · "
                f"{lands}~{_dist5(it['distance_km'], sub.units)} {compass_point(b)}{rad}")

    def _outlook_digest_msg(self, sub: Subscriber, current: dict[str, dict],
                            fell: list[dict], cycle: datetime | None,
                            now: datetime) -> NtfyMessage:
        name = _plain(sub.name, 40)
        items = sorted(current.values(), key=lambda it: it["launch_time"])
        best = max(items, key=lambda it: it["p"])
        if len(items) == 1:
            it = items[0]
            title = (f"{it['site_name']} launch "
                     f"{self._when(_parse_dt(it['launch_time']), now)} · "
                     f"{it['p']:.0%} chance near {name}")
        else:
            title = f"{len(items)} launches may land near {name} · best {best['p']:.0%}"
        lines = [self._outlook_line(it, sub, now) for it in items]
        if fell:
            lines.append("")
            lines.append("No longer likely: " + "; ".join(
                f"{it.get('site_name')} {self._when(_parse_dt(it['launch_time']), now)}"
                f" (was {float(it.get('p') or 0):.0%})" for it in fell))
        lines.append("")
        lines.append(self._outlook_footer(sub, cycle))
        firm = any(it["firm"] for it in items)
        return self._msg(
            sub, now, title=title, body="\n".join(lines), priority=3 if firm else 2,
            tags=["crystal_ball"],
            click=self._map_url(best["land_lat"], best["land_lon"], zoom=9),
            sequence_id=self._digest_seq(sub), kind=AlertType.OUTLOOK.value)

    def _outlook_gone_msg(self, sub: Subscriber, fell: list[dict],
                          now: datetime) -> NtfyMessage:
        name = _plain(sub.name, 40)
        lines = [f"The forecast no longer has a launch likely to land near {name}:"]
        lines += [f"{it.get('site_name')} {self._when(_parse_dt(it['launch_time']), now)}"
                  f" - was {float(it.get('p') or 0):.0%}" for it in fell]
        return self._msg(
            sub, now, title=f"No launches likely near {name} any more",
            body="\n".join(lines), priority=2, tags=["crystal_ball"],
            sequence_id=self._digest_seq(sub), kind=AlertType.OUTLOOK.value)

    def _outlook_footer(self, sub: Subscriber, cycle: datetime | None) -> str:
        thr = (sub.outlook_min_p if sub.outlook_min_p is not None
               else self.cfg.outlook.notify_probability)
        src = f"GFS {cycle.astimezone(timezone.utc):%d %b %HZ} forecast" if cycle \
            else "Forecast"
        return (f"{src}; % = chance of landing inside your "
                f"{_dist(sub.radius_km, sub.units)} circle (alerts from {thr:.0%}). "
                f"Updates here if it changes.")

    def _body(self, flight, prediction: Prediction, m: Match) -> str:
        units = m.subscriber.units
        return (
            f"{_plain(flight.serial)} ({_plain(flight.type or '?', 32)}) predicted to land at\n"
            f"{prediction.land_lat:.4f}, {prediction.land_lon:.4f} "
            f"(±{_dist(prediction.uncertainty_radius_km, units)})\n"
            f"ETA {self._hhmm_tz(prediction.land_eta)} · {_dist(m.distance_km, units)} "
            f"{m.compass} of {_plain(m.subscriber.name, 40)}\n"
            f"Wind source: {prediction.source.value}"
        )

    def _map_url(self, lat: float, lon: float, zoom: int = 13) -> str:
        return self.cfg.notify.map_url_template.format(
            lat=round(lat, 5), lon=round(lon, 5), zoom=zoom)

    def _track_action(self, serial: str) -> list[dict]:
        url = self.cfg.notify.track_url_template.format(
            serial=urllib.parse.quote(serial, safe=""))
        return [{"action": "view", "label": "Open track", "url": url}]
