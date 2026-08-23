"""ntfy notifications + alert lifecycle.

* :class:`NtfyMessage` - the publish contract (title/priority/tags/click/actions).
* :class:`NtfySink` - pluggable transport; :class:`HttpNtfySink` posts to a real
  ntfy server, :class:`FakeNtfySink` records messages for tests.
* :class:`AlertManager` - INBOUND (descent-gated) / UPDATE (throttled) / LANDED
  lifecycle with persistent de-dup.

Secrets: a subscriber stores only a *token reference* (the name of a token
saved in the DB); :class:`HttpNtfySink` resolves it to the bearer token at
send time via its injected ``token_lookup`` (normally ``Store.get_ntfy_token``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .config import Config, display_tzinfo
from windfall.geo import bearing_deg, compass_point, haversine_km
from .geofence import Match, geofence_matches
from .models import AlertType, FlightState, Prediction, Subscriber
from .outlook import outlook_serial
from .store import Store

log = logging.getLogger(__name__)

_KM_PER_MI = 1.609344
_M_PER_FT = 0.3048


def _dist(km: float, units: str) -> str:
    return f"{km / _KM_PER_MI:.1f} mi" if units == "imperial" else f"{km:.1f} km"


def _alt(m: float, units: str) -> str:
    return f"{m / _M_PER_FT:.0f} ft" if units == "imperial" else f"{m:.0f} m"


@dataclass(slots=True)
class NtfyMessage:
    server: str
    topic: str
    title: str
    body: str
    priority: int = 3
    tags: list[str] = field(default_factory=list)
    click: str | None = None
    actions: list[str] = field(default_factory=list)
    token_ref: str | None = None
    markdown: bool = False


class NtfySink:
    def send(self, msg: NtfyMessage) -> bool:  # pragma: no cover - interface
        raise NotImplementedError


class FakeNtfySink(NtfySink):
    """Records messages instead of sending - the offline test sink."""

    def __init__(self):
        self.sent: list[NtfyMessage] = []

    def send(self, msg: NtfyMessage) -> bool:
        self.sent.append(msg)
        return True


class HttpNtfySink(NtfySink):
    """POSTs to a real ntfy server via stdlib urllib (no extra dependency).

    ``token_lookup`` maps a token name (``Subscriber.ntfy_token_ref``) to its
    bearer token, normally ``Store.get_ntfy_token`` - resolved per send so a
    token saved or rotated in the web UI takes effect immediately."""

    def __init__(self, timeout: float = 10.0, token_lookup=None):
        self.timeout = timeout
        self.token_lookup = token_lookup

    def send(self, msg: NtfyMessage) -> bool:
        import urllib.request

        url = f"{msg.server.rstrip('/')}/{msg.topic}"
        headers = {
            "Title": msg.title,
            "Priority": str(msg.priority),
        }
        if msg.tags:
            headers["Tags"] = ",".join(msg.tags)
        if msg.click:
            headers["Click"] = msg.click
        if msg.actions:
            headers["Actions"] = "; ".join(msg.actions)
        if msg.markdown:
            headers["Markdown"] = "yes"
        token = (self.token_lookup(msg.token_ref)
                 if msg.token_ref and self.token_lookup else None)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(
            url, data=msg.body.encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return 200 <= resp.status < 300
        except Exception:
            log.exception("ntfy send failed for topic %s", msg.topic)
            return False


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AlertManager:
    """Lifecycle-aware alerting with persistent de-dup."""

    def __init__(self, cfg: Config, store: Store, sink: NtfySink):
        self.cfg = cfg
        self.store = store
        self.sink = sink
        self._tz = display_tzinfo(cfg)   # human-facing ETA timezone (see config)

    # ---- INBOUND / UPDATE (called per descent prediction) ----------------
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
        for m in geofence_matches(prediction.land_lat, prediction.land_lon, subscribers):
            sub = m.subscriber
            if not sub.notify_enabled:
                continue  # watch-only location: matched for the map, never pushed
            inbound = self.store.get_alert(sub.id, flight.serial, flight.launch_day, AlertType.INBOUND)
            if inbound is None:
                msg = self._inbound_msg(flight, prediction, m)
                if self.store.record_alert(sub.id, flight.serial, flight.launch_day,
                                           AlertType.INBOUND, m.distance_km,
                                           prediction.land_lat, prediction.land_lon, now):
                    if self.sink.send(msg):
                        sent.append(msg)
            else:
                upd = self._maybe_update(flight, prediction, m, inbound, now)
                if upd is not None:
                    sent.append(upd)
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
        msg = self._update_msg(flight, prediction, m, moved)
        self.store.upsert_alert(sub.id, flight.serial, flight.launch_day, AlertType.UPDATE,
                                m.distance_km, prediction.land_lat, prediction.land_lon, now)
        return msg if self.sink.send(msg) else None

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
            if not sub.active or not sub.notify_enabled:
                continue
            d = haversine_km(sub.lat, sub.lon, flight.last_lat, flight.last_lon)
            inside = d <= sub.radius_km
            had_inbound = self.store.get_alert(
                sub.id, flight.serial, flight.launch_day, AlertType.INBOUND) is not None
            if not (inside or had_inbound):
                continue
            if self.store.record_alert(sub.id, flight.serial, flight.launch_day,
                                       AlertType.LANDED, d, flight.last_lat,
                                       flight.last_lon, now):
                msg = self._landed_msg(flight, sub, d)
                if self.sink.send(msg):
                    sent.append(msg)
        return sent

    # ---- OUTLOOK (called per applied outlook refresh) ---------------------
    def handle_outlook(
        self, rows: list[dict], subscribers: list[Subscriber],
        now: datetime | None = None,
    ) -> list[NtfyMessage]:
        """Heads-up alerts for future launches likely to land inside a watched
        circle: probability ≥ ``outlook.notify_probability`` and launch within
        ``outlook.notify_lead_hours`` (multi-day leads are too volatile to
        push; the dashboard shows the whole horizon). One alert per
        (subscriber, site, launch instant), ever - forecasts flip between
        cycles, and de-dup beats a retract/re-alert seesaw."""
        now = now or _utcnow()
        lead = self.cfg.outlook.notify_lead_hours * 3600.0
        sent: list[NtfyMessage] = []
        for row in rows:
            launch = row["launch_time"]
            until = (launch - now).total_seconds()
            if not (0.0 < until <= lead) or row.get("land_lat") is None:
                continue
            for sub in subscribers:
                if not sub.active or not sub.notify_enabled or sub.id is None:
                    continue
                p = (row.get("probs") or {}).get(sub.id, 0.0)
                if p < self.cfg.outlook.notify_probability:
                    continue
                d = haversine_km(sub.lat, sub.lon, row["land_lat"], row["land_lon"])
                if self.store.record_alert(
                        sub.id, outlook_serial(row["site_id"], launch),
                        launch.date(), AlertType.OUTLOOK, d,
                        row["land_lat"], row["land_lon"], now):
                    msg = self._outlook_msg(row, sub, p, d)
                    if self.sink.send(msg):
                        sent.append(msg)
        return sent

    # ---- message formatting ----------------------------------
    def _inbound_msg(self, flight, prediction: Prediction, m: Match) -> NtfyMessage:
        sub = m.subscriber
        title = (f"Tally-ho: {flight.type or 'sonde'} inbound "
                 f"{_dist(m.distance_km, sub.units)} {m.compass}")
        body = self._body(flight, prediction, m)
        return NtfyMessage(
            server=sub.ntfy_server, topic=sub.ntfy_topic, title=title, body=body,
            priority=4, tags=["balloon", "round_pushpin"],
            click=self._map_url(prediction.land_lat, prediction.land_lon),
            actions=self._track_action(flight.serial),
            token_ref=sub.ntfy_token_ref, markdown=True,
        )

    def _update_msg(self, flight, prediction: Prediction, m: Match, moved: float) -> NtfyMessage:
        sub = m.subscriber
        title = (f"Tally-ho: {flight.type or 'sonde'} update "
                 f"{_dist(m.distance_km, sub.units)} {m.compass}")
        body = (self._body(flight, prediction, m)
                + f"\nMoved {_dist(moved, sub.units)} since last alert.")
        return NtfyMessage(
            server=sub.ntfy_server, topic=sub.ntfy_topic, title=title, body=body,
            priority=3, tags=["balloon", "arrows_counterclockwise"],
            click=self._map_url(prediction.land_lat, prediction.land_lon),
            actions=self._track_action(flight.serial),
            token_ref=sub.ntfy_token_ref, markdown=True,
        )

    def _landed_msg(self, flight, sub: Subscriber, distance_km: float) -> NtfyMessage:
        title = (f"Tally-ho: {flight.type or 'sonde'} LANDED "
                 f"{_dist(distance_km, sub.units)} away")
        body = (
            f"**{flight.serial}** ({flight.type or '?'}) last seen at "
            f"{flight.last_lat:.5f}, {flight.last_lon:.5f}, "
            f"alt {_alt(flight.last_alt, sub.units)}.\n"
            f"Distance from you: {_dist(distance_km, sub.units)}."
        )
        return NtfyMessage(
            server=sub.ntfy_server, topic=sub.ntfy_topic, title=title, body=body,
            priority=5, tags=["balloon", "white_check_mark"],
            click=self._map_url(flight.last_lat, flight.last_lon),
            actions=self._track_action(flight.serial),
            token_ref=sub.ntfy_token_ref, markdown=True,
        )

    def _outlook_msg(self, row: dict, sub: Subscriber, p: float,
                     distance_km: float) -> NtfyMessage:
        launch_local = row["launch_time"].astimezone(self._tz)
        b = bearing_deg(sub.lat, sub.lon, row["land_lat"], row["land_lon"])
        title = (f"Tally-ho: outlook - launch {launch_local.strftime('%a %H:%M')} "
                 f"may land {_dist(distance_km, sub.units)} {compass_point(b)}")
        eta = row.get("land_eta")
        eta_s = eta.astimezone(self._tz).strftime("%a %H:%M %Z") if eta else "?"
        radius = row.get("radius_km")
        body = (
            f"**{row.get('site_name') or row['site_id']}** launch "
            f"{launch_local.strftime('%a %d %b %H:%M %Z')}\n"
            f"predicted landing {row['land_lat']:.5f}, {row['land_lon']:.5f}\n"
            f"ETA {eta_s} · {_dist(distance_km, sub.units)} "
            f"{compass_point(b)} of you\n"
            f"{p:.0%} chance inside your {_dist(sub.radius_km, sub.units)} circle"
            + (f" · ±{_dist(radius, sub.units)}" if radius is not None else "")
        )
        return NtfyMessage(
            server=sub.ntfy_server, topic=sub.ntfy_topic, title=title, body=body,
            priority=3, tags=["balloon", "crystal_ball"],
            click=self._map_url(row["land_lat"], row["land_lon"]),
            token_ref=sub.ntfy_token_ref, markdown=True,
        )

    def _body(self, flight, prediction: Prediction, m: Match) -> str:
        eta = prediction.land_eta.astimezone(self._tz).strftime("%H:%M:%S %Z")
        units = m.subscriber.units
        return (
            f"**{flight.serial}** ({flight.type or '?'}) predicted landing\n"
            f"{prediction.land_lat:.5f}, {prediction.land_lon:.5f}\n"
            f"ETA {eta} · {_dist(m.distance_km, units)} {m.compass} of you\n"
            f"uncertainty ±{_dist(prediction.uncertainty_radius_km, units)} "
            f"· source {prediction.source.value}"
        )

    def _map_url(self, lat: float, lon: float) -> str:
        return self.cfg.notify.map_url_template.format(lat=lat, lon=lon)

    def _track_action(self, serial: str) -> list[str]:
        url = self.cfg.notify.track_url_template.format(serial=serial)
        return [f"view, Open track, {url}"]
