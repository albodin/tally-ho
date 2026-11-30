"""Local dashboard + self-service onboarding web UI (optional `api` extra).

A small FastAPI app that (1) shows live flights, landing predictions and sent
alerts on a Leaflet map + tables, and (2) lets you add/edit/remove *watched
locations* (subscribers) from the browser. It writes only the ``subscribers``
table; the running ``tallyho run`` daemon hot-reloads subscribers from the DB
every ``subscriber_reload_seconds``, so changes take effect with no restart.

Design notes:
* ``fastapi``/``pydantic``/``uvicorn`` are imported lazily (inside the functions
  below) so the core engine still imports and tests offline without the `api`
  extra - mirroring how ``sondehub``/``rasterio``/``herbie`` are isolated.
* This module deliberately does NOT use ``from __future__ import annotations``:
  the request models and route handlers are defined *inside* ``create_app``, and
  FastAPI resolves handler type hints via ``get_type_hints`` - stringized
  annotations would fail to find those locally-scoped classes.
* ntfy tokens are write-only: ``PUT /api/tokens/{name}`` is the single place a
  raw token is accepted, and no response ever carries a value (listings show a
  last-4 hint). A subscriber holds only the token's *name*; its request model
  has no token field and forbids extras, so a token can't land in the wrong
  table.
* Everything but ``/api/health``, ``/login`` and ``POST /api/login`` requires a
  session cookie (see :mod:`tallyho.auth`); the account is created by the
  first-run setup wizard (:mod:`tallyho.setup`). Every response carries a CSP
  and the usual hardening headers; cross-site state changes are refused.
* A saved token is bound to one ntfy server origin: subscribers and test
  sends that would carry it to another host are rejected (and the send path
  refuses too), so "write-only" also means "can't be exfiltrated".
* GET endpoints read through ``store.reader()`` - a separate read-only SQLite
  connection - so dashboard queries never queue behind ingest's write lock.
"""

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import secrets
import signal
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from windfall.geo import haversine_km

from . import settings_meta
from .config import Config, display_tz_name
from .models import (ALERT_KINDS, NTFY_TOPIC_RE, QUIET_TIME_RE, Subscriber,
                     ntfy_origin, ntfy_server_error)
from .store import Store

log = logging.getLogger(__name__)

_STATIC = Path(__file__).resolve().parent / "static"
_INDEX_HTML = _STATIC / "index.html"
_LOGIN_HTML = _STATIC / "login.html"
_SETTINGS_HTML = _STATIC / "settings.html"
_LOCATIONS_HTML = _STATIC / "locations.html"

STATS_TICK = 30.0   # periodic stats doorbell; drives the "last frame age" health line


async def _data_version_watcher(store: Store, bus, interval: float = 2.0) -> None:
    """Standalone ``tallyho web`` (and CLI writes like ``tallyho token set`` while
    ``run`` is up) write from a *different* SQLite connection, so Store.on_change
    never sees them. PRAGMA data_version bumps only for out-of-connection commits,
    so this emits a coarse ``changed`` doorbell for exactly those and never
    double-fires under ``tallyho run``, where daemon and web share one connection
    (same-connection commits don't bump it)."""
    last = store.data_version()
    while True:
        await asyncio.sleep(interval)
        v = store.data_version()
        if v != last:
            last = v
            bus.publish("changed")   # client maps to refreshAll()


def heartbeat_age(cfg: Config) -> float | None:
    """Seconds since the daemon last saw a frame (via the heartbeat file), or
    None when no valid heartbeat exists. Shared by ``/api/health`` and the
    ``tallyho health`` CLI fallback."""
    try:
        ts = Path(cfg.health_file).read_text().strip()
        last = datetime.fromisoformat(ts)
    except (OSError, ValueError):
        return None
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - last).total_seconds()


def _trigger_restart(delay: float = 0.5) -> None:
    """Deliver SIGINT to our own process shortly after the pending response has
    flushed (build_server's ``timeout_graceful_shutdown`` also drains it).

    Under ``tallyho run`` uvicorn is on a daemon thread and installs no signal
    handlers, so the signal raises KeyboardInterrupt in the daemon's main loop -
    its existing clean-shutdown path. Standalone ``tallyho web`` runs uvicorn on
    the main thread, which treats SIGINT as its own graceful shutdown. Either
    way the process exits cleanly and a supervisor (docker-compose ``restart:
    unless-stopped``) starts it back up on the current config.toml."""
    timer = threading.Timer(delay, lambda: os.kill(os.getpid(), signal.SIGINT))
    timer.daemon = True
    timer.start()


def _clean(x):
    """NaN/Inf -> None so the result is strict, parseable JSON (empty altitude
    buckets in the accuracy metrics report as NaN means)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _track_burst(track: list, burst_alt: float | None) -> dict | None:
    """The observed burst point of a flown track: its apogee breadcrumb, shown
    only when the tracker actually recorded a burst (``burst_alt`` set; a
    flight caught mid-descent never gets one). The breadcrumb marks where it
    happened; the reported altitude is the recorded ``burst_alt`` - the true
    apogee, which downsampling may have thinned out of the track."""
    if burst_alt is None:
        return None
    top = max((p for p in track if p[2] is not None),
              key=lambda p: p[2], default=None)
    if top is None:
        return None
    return {"lat": top[0], "lon": top[1], "alt": burst_alt}


def _trim_flown(path: list, lat: float, lon: float, alt: float | None) -> list:
    """Drop the predicted-path points the sonde has already flown past.

    The stored path starts where the sonde was when the prediction ran; by the
    next map refresh a fast sonde has overtaken its first point(s), and
    anchoring the line on the live marker without trimming makes it double
    back into a visible V. Everything up to and including the point nearest
    the sonde is dropped, so the line leaves the marker forward along the
    remaining prediction. Nearness mixes horizontal metres with the altitude
    difference - a pre-burst path passes twice over similar ground, and
    altitude is what separates the ascent leg from the descent leg."""
    best_i, best_d = 0, math.inf
    for i, (plat, plon, palt) in enumerate(path):
        d = haversine_km(lat, lon, plat, plon) * 1000.0
        if alt is not None and palt is not None:
            d += abs(alt - palt)
        if d < best_d:
            best_i, best_d = i, d
    return path[best_i + 1:]


def _metrics_json(m) -> dict:
    """Serialize :class:`windfall.replay.Metrics` to a JSON-safe dict."""
    return {
        "n_flights": m.n_flights,
        "n_predictions": m.n_predictions,
        "mean_final_error_km": _clean(m.mean_final_error_km),
        "n_final": m.n_final,       # flights followed to the ground (behind the mean)
        "calibration_rate": _clean(m.calibration_rate),
        "radius_scale_for_target": _clean(m.radius_scale_for_target),
        "bucket_mean_error_km": {k: _clean(v) for k, v in m.bucket_mean_error_km.items()},
        "bucket_median_error_km": {k: _clean(v) for k, v in m.bucket_median_error_km.items()},
        "bucket_counts": m.bucket_counts,
        # Everything above scores descent predictions; pre-burst estimates
        # (sonde still climbing) are a looser problem with their own numbers.
        "preburst": {
            "n_predictions": m.n_preburst,
            "calibration_rate": _clean(m.preburst_calibration_rate),
            "bucket_mean_error_km": {
                k: _clean(v) for k, v in m.preburst_bucket_mean_error_km.items()},
            "bucket_median_error_km": {
                k: _clean(v) for k, v in m.preburst_bucket_median_error_km.items()},
            "bucket_counts": m.preburst_bucket_counts,
        },
    }


def _clamp(n: int, lo: int, hi: int) -> int:
    return max(lo, min(int(n), hi))


def _serialize_subscriber(s: Subscriber) -> dict:
    """Subscriber -> JSON dict. Note: emits ``ntfy_token_ref`` (a saved token's
    name), never an actual token - there is no token field to leak."""
    return {
        "id": s.id,
        "name": s.name,
        "lat": s.lat,
        "lon": s.lon,
        "radius_km": s.radius_km,
        "ntfy_server": s.ntfy_server,
        "ntfy_topic": s.ntfy_topic,
        "ntfy_token_ref": s.ntfy_token_ref,
        "units": s.units,
        "notify": s.notify_enabled,
        "active": s.active,
        "created_at": s.created_at.isoformat() if s.created_at else None,
        # per-location alert preferences
        "alert_types": list(s.alert_types),
        "quiet_start": s.quiet_start,
        "quiet_end": s.quiet_end,
        "outlook_min_p": s.outlook_min_p,
    }


def create_app(cfg: Config, store: Store, ntfy_sink=None, bus=None,
               config_path: str | Path | None = None, outlook_refresh=None,
               outlook_status=None):
    """Build the FastAPI app. ``store`` is injected so tests can pass an
    in-memory Store and the CLI can pass ``Store(cfg.db_path)``. ``ntfy_sink``
    (an :class:`~tallyho.notify.NtfySink`) is likewise injectable so the
    ``/api/test-ntfy`` route can be exercised without real network I/O; when
    ``None`` it lazily builds an :class:`~tallyho.notify.HttpNtfySink`. ``bus``
    (an :class:`~tallyho.events.EventBus`) is injectable so a test can publish
    into the same instance the ``/api/events`` endpoint fans out from; when
    ``None`` a fresh one is built. ``config_path`` is the config.toml the
    settings editor writes; when ``None`` (embedders/tests that don't wire one)
    the settings page is read-only. ``outlook_refresh`` is the daemon's
    request-a-recompute callback (``App._request_outlook_refresh``); when
    ``None`` (standalone ``tallyho web`` - a different process with no worker)
    ``POST /api/outlook/refresh`` reports 409 instead. ``outlook_status`` is
    the matching what-is-in-flight query (``App._outlook_status``), returning
    ``{"busy": bool, "progress": {"stage", "done", "total"} | None}`` - it
    gates double-requests and drives the dashboard's Recompute button state
    and stage tag via ``GET /api/outlook``."""
    try:
        from fastapi import FastAPI, HTTPException, Request, Response
        from fastapi.responses import FileResponse, JSONResponse
        from fastapi.sse import EventSourceResponse, ServerSentEvent
        from fastapi.staticfiles import StaticFiles
        from pydantic import BaseModel, ConfigDict, Field
        from starlette.middleware.sessions import SessionMiddleware
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(
            "the web UI needs FastAPI; install it with: pip install '.[api]'"
        ) from exc

    from pydantic import field_validator, model_validator

    from .auth import (MAX_PASSWORD_LEN, MIN_PASSWORD_LEN, SESSION_COOKIE,
                       SESSION_MAX_AGE, LoginLimiter, OriginGuard, RequireSession,
                       SecurityHeaders, SessionRegistry, hash_password,
                       session_secret, verify_password)
    from .events import EventBus
    if bus is None:
        bus = EventBus()
    reader = store.reader()      # read-only connection for the GET endpoints
    sessions = SessionRegistry(store, reader)
    store.prune_sessions()

    @asynccontextmanager
    async def lifespan(app):
        bus.attach_loop(asyncio.get_running_loop())  # capture the web thread's loop
        store.on_change = bus.publish                # cross-thread publishing starts here
        watcher = asyncio.create_task(_data_version_watcher(store, bus))
        try:
            yield
        finally:
            watcher.cancel()
            store.on_change = None                   # stop publishing into a dead loop
            bus.close()
            if reader is not store:
                reader.close()

    def _check_server(v: str) -> str:
        v = v.strip()
        err = ntfy_server_error(v)
        if err is not None:
            raise ValueError(f"ntfy server URL {err}")
        return v.rstrip("/")

    def _check_token_binding(server: str, token_ref: str | None) -> None:
        """A token goes only to the origin it was saved for - refuse to wire
        it to any other server (the send path enforces this too)."""
        if not token_ref:
            return
        entry = store.get_ntfy_token(token_ref)
        if entry is None:
            return   # unknown name: alerts go unauthenticated (UI warns)
        if entry["server"] is None:
            raise HTTPException(status_code=422, detail=(
                f"token {token_ref!r} isn't bound to a server yet - re-save it "
                "under ntfy tokens with its server URL first"))
        if entry["server"] != ntfy_origin(server):
            raise HTTPException(status_code=422, detail=(
                f"token {token_ref!r} is saved for {entry['server']}, not "
                f"{ntfy_origin(server)} - use a token saved for this server"))

    class SubscriberIn(BaseModel):
        # Reject unknown fields so a stray `ntfy_token` (a secret) is a 422, not
        # a silent write - tokens go only through PUT /api/tokens/{name}.
        model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
        name: str = Field(min_length=1)
        lat: float = Field(ge=-90, le=90)
        lon: float = Field(ge=-180, le=180)
        radius_km: float = Field(gt=0)
        ntfy_server: str = "https://ntfy.sh"
        # Blank topic == watch-only: the location is tracked and shown on the map
        # but never sends an ntfy alert (run without ntfy configured).
        ntfy_topic: str = ""
        # NAME of a saved ntfy token (see /api/tokens), never the token itself
        ntfy_token_ref: str | None = None
        units: Literal["metric", "imperial"] = "metric"
        active: bool = True
        # Alert preferences. None/omitted = every kind; [] = push nothing
        # (still tracked + on the map, like a watch-only location).
        alert_types: list[Literal["outlook", "inbound", "update", "landed"]] | None = None
        # quiet hours, "HH:MM" in the display timezone (blank = none); both or neither
        quiet_start: str | None = None
        quiet_end: str | None = None
        # this location's outlook threshold (0-1); None = the global setting
        outlook_min_p: float | None = Field(default=None, ge=0, le=1)

        @field_validator("ntfy_server")
        @classmethod
        def _server(cls, v: str) -> str:
            return _check_server(v)

        @field_validator("ntfy_topic")
        @classmethod
        def _topic(cls, v: str) -> str:
            if v and not NTFY_TOPIC_RE.fullmatch(v):
                raise ValueError("ntfy topic must be 1-64 letters, digits, - or _")
            return v

        @field_validator("quiet_start", "quiet_end")
        @classmethod
        def _hhmm(cls, v: str | None) -> str | None:
            if v is None or v == "":
                return None
            if not QUIET_TIME_RE.fullmatch(v):
                raise ValueError("quiet hours must be HH:MM (24 h), e.g. 22:00")
            return v

        @model_validator(mode="after")
        def _quiet_pair(self):
            if (self.quiet_start is None) != (self.quiet_end is None):
                raise ValueError("set both quiet-hours times, or neither")
            return self

    class ActiveIn(BaseModel):
        model_config = ConfigDict(extra="forbid")
        active: bool

    class TestNtfyIn(BaseModel):
        # Same no-secret-in-body rule as SubscriberIn: only a token *reference*
        # (a saved token's name) is accepted, never a raw token; extras are a 422.
        model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
        # Both required and non-blank: a test must name an explicit destination,
        # so an omitted/blank server is a 422 rather than a silent ntfy.sh fallback.
        ntfy_server: str = Field(min_length=1)
        ntfy_topic: str = Field(min_length=1)  # a blank topic can't be tested
        ntfy_token_ref: str | None = None

        @field_validator("ntfy_server")
        @classmethod
        def _server(cls, v: str) -> str:
            return _check_server(v)

        @field_validator("ntfy_topic")
        @classmethod
        def _topic(cls, v: str) -> str:
            if not NTFY_TOPIC_RE.fullmatch(v):
                raise ValueError("ntfy topic must be 1-64 letters, digits, - or _")
            return v

    def _to_subscriber(p: SubscriberIn, sub_id: int | None = None) -> Subscriber:
        return Subscriber(
            id=sub_id, name=p.name, lat=p.lat, lon=p.lon, radius_km=p.radius_km,
            ntfy_server=p.ntfy_server, ntfy_topic=p.ntfy_topic,
            ntfy_token_ref=p.ntfy_token_ref or None, units=p.units, active=p.active,
            alert_types=(ALERT_KINDS if p.alert_types is None
                         else tuple(k for k in ALERT_KINDS if k in p.alert_types)),
            quiet_start=p.quiet_start, quiet_end=p.quiet_end,
            outlook_min_p=p.outlook_min_p,
        )

    app = FastAPI(title="tally-ho", docs_url="/api/docs",
                  openapi_url="/api/openapi.json", lifespan=lifespan)
    # Outermost first: security headers on everything, then the cross-site
    # guard, then the session cookie, then the guard that needs it. The
    # signing secret persists in the DB, so sessions survive restarts.
    app.add_middleware(RequireSession, sessions=sessions)
    app.add_middleware(SessionMiddleware, secret_key=session_secret(store),
                       session_cookie=SESSION_COOKIE, max_age=SESSION_MAX_AGE,
                       same_site="lax", https_only=cfg.web.secure_cookies)
    app.add_middleware(OriginGuard)
    app.add_middleware(SecurityHeaders)
    # CSS/JS + vendored Leaflet; auth-exempt (see PUBLIC_PREFIX) so the login
    # page can load its stylesheet.
    app.mount("/static", StaticFiles(directory=_STATIC), name="static")

    limiter = LoginLimiter()
    # Verifying against this when the username is unknown keeps the response
    # time indistinguishable from a wrong password.
    dummy_hash = hash_password(secrets.token_urlsafe(16))

    class LoginIn(BaseModel):
        model_config = ConfigDict(extra="forbid")
        username: str = Field(min_length=1, max_length=64)
        password: str = Field(max_length=MAX_PASSWORD_LEN)

    class PasswordIn(BaseModel):
        model_config = ConfigDict(extra="forbid")
        current_password: str = Field(max_length=MAX_PASSWORD_LEN)
        new_password: str = Field(min_length=MIN_PASSWORD_LEN,
                                  max_length=MAX_PASSWORD_LEN)

    # ---- pages + auth ------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(str(_INDEX_HTML), media_type="text/html",
                            headers={"Cache-Control": "no-store"})

    @app.get("/login", include_in_schema=False)
    def login_page():
        return FileResponse(str(_LOGIN_HTML), media_type="text/html",
                            headers={"Cache-Control": "no-store"})

    @app.get("/settings", include_in_schema=False)
    def settings_page():
        # not in auth.PUBLIC_PATHS, so RequireSession 302s anonymous visitors
        return FileResponse(str(_SETTINGS_HTML), media_type="text/html",
                            headers={"Cache-Control": "no-store"})

    @app.get("/locations", include_in_schema=False)
    def locations_page():
        # watched locations + their alert preferences + ntfy tokens; behind
        # the login like /settings
        return FileResponse(str(_LOCATIONS_HTML), media_type="text/html",
                            headers={"Cache-Control": "no-store"})

    def _check_password(username: str, password: str, key: str) -> bool:
        """Verify under the limiter (429 when locked out). Unknown users verify
        against a dummy hash so timing doesn't reveal which names exist."""
        wait = limiter.begin(key)
        if wait > 0:
            raise HTTPException(status_code=429,
                                detail=f"Too many failed attempts; retry in {wait:.0f}s")
        ok = False
        try:
            stored = store.get_user_hash(username)
            ok = verify_password(password, stored or dummy_hash) and stored is not None
        finally:
            limiter.finish(key, ok)
        return ok

    @app.post("/api/login")
    def login(payload: LoginIn, request: Request):
        key = request.client.host if request.client else "?"
        if not _check_password(payload.username, payload.password, key):
            raise HTTPException(status_code=401, detail="Invalid username or password")
        sessions.revoke(request.session.get("sid"))   # replace, don't stack
        request.session.clear()
        request.session["sid"] = sessions.create(payload.username)
        return {"ok": True, "user": payload.username}

    @app.post("/api/logout")
    def logout(request: Request):
        sessions.revoke(request.session.get("sid"))   # the cookie dies everywhere
        request.session.clear()
        return {"ok": True}

    @app.post("/api/password")
    def change_password(payload: PasswordIn, request: Request):
        """Change the signed-in account's password and sign out every OTHER
        session (a stolen cookie stops working; this browser stays in)."""
        user = request.state.user
        key = "pw:" + (request.client.host if request.client else "?")
        if not _check_password(user, payload.current_password, key):
            raise HTTPException(status_code=401, detail="Current password is wrong")
        store.set_user_password(user, hash_password(payload.new_password))
        n = sessions.revoke_all(user, keep=request.session.get("sid"))
        log.info("password changed for %r via web UI; %d other session(s) "
                 "signed out", user, n)
        return {"ok": True}

    @app.get("/api/config")
    def client_config():
        """Front-end bootstrap config. ``tz`` is the IANA timezone the dashboard
        renders all times in (from ``TZ``/``TALLYHO_DISPLAY_TZ``); the browser
        formats with it so the clock matches the server's configured zone rather
        than each viewer's local one. ``colors`` is the ``[colors]`` section (the
        map palette), injected as CSS variables before the first paint."""
        return {"tz": display_tz_name(cfg), "colors": asdict(cfg.colors)}

    @app.get("/api/health")
    def health():
        """Unauthenticated container healthcheck: 200 while the pipeline is
        fresh, 503 once the heartbeat goes stale. Minimal body - the dashboard's
        richer numbers live on the authenticated /api/stats."""
        age = heartbeat_age(cfg)
        status = "ok" if age is not None and age < cfg.health_stale_seconds else "stale"
        body = {"status": status,
                "last_frame_age_s": None if age is None else round(age, 1)}
        return body if status == "ok" else JSONResponse(body, status_code=503)

    @app.get("/api/stats")
    def stats():
        age = heartbeat_age(cfg)
        return {
            "db_path": store.path,
            "active_flights": len(reader.active_flights()),
            "subscribers": len(reader.list_subscribers(active_only=False)),
            "last_frame_age_s": None if age is None else round(age, 1),
        }

    @app.get("/api/events", response_class=EventSourceResponse, include_in_schema=False)
    async def events():
        """SSE doorbell stream: a coalesced event name per changed dataset (see
        Store.on_change), no payload since the browser refetches the affected
        endpoint. Session-protected like the rest of /api/* (the pure-ASGI
        RequireSession guard 401s an unauthenticated open before this runs; auth
        is checked once, so an expired session only bites on the next reconnect).

        Every doorbell carries ``data={}`` on purpose: an empty ``data={}``
        serializes to a ``data: {}`` line so the browser fires the listener,
        whereas ``data=None`` omits the ``data:`` line and the event never fires."""
        client = bus.register()
        try:
            yield ServerSentEvent(event="stats", data={})   # confirm liveness on connect
            while not bus.closed:
                try:
                    async with asyncio.timeout(STATS_TICK):
                        await client.event.wait()
                except TimeoutError:
                    # Nothing changed, but "last frame age" moves with wall-clock
                    # time; tick the health line. Doubles as an app-level keepalive
                    # on top of FastAPI's 15 s ping.
                    yield ServerSentEvent(event="stats", data={})
                    continue
                client.event.clear()
                names, client.dirty = client.dirty, set()
                for name in sorted(names):
                    yield ServerSentEvent(event=name, data={})
        finally:
            bus.unregister(client)

    # ---- dashboard reads -------------------------------------------------
    @app.get("/api/flights")
    def flights(include_landed: bool = False, limit: int = 200):
        out = []
        for r in reader.recent_flights(limit=_clamp(limit, 1, 1000),
                                       include_landed=include_landed):
            row = dict(r)
            row["prediction"] = reader.latest_prediction(
                r["serial"], date.fromisoformat(r["launch_day"]))
            out.append(row)
        return out

    @app.get("/api/flights/{serial}/{launch_day}/history")
    def flight_history(serial: str, launch_day: date, request: Request):
        """One flight's full prediction time-series, each scored against a
        reference point: the recorded actual landing once the flight is down,
        else the *latest* prediction (drift - how far the predicted landing has
        moved). The dashboard's per-sonde history panel reads this.

        ETag'd: this is the page's heaviest response (a LANDED flight ships its
        whole flown track) and the dashboard re-polls it every 15 s while the
        panel is open, so unchanged data revalidates as a bodyless 304 instead
        of re-downloading."""
        flight = reader.get_flight(serial, launch_day)
        if flight is None:
            raise HTTPException(status_code=404, detail="flight not found")
        preds = reader.predictions_for(serial, launch_day)  # oldest first
        landing = reader.get_landing(serial, launch_day)
        if landing is not None:
            reference = "landing"
            ref_lat, ref_lon = landing["land_lat"], landing["land_lon"]
        elif preds:
            reference = "latest_prediction"
            ref_lat, ref_lon = preds[-1]["land_lat"], preds[-1]["land_lon"]
        else:
            reference = None
        out_preds = [{
            "predicted_at": p["predicted_at"],
            "land_lat": p["land_lat"],
            "land_lon": p["land_lon"],
            "land_eta": p["land_eta"],
            "source": p["source"],
            "uncertainty_radius_km": _clean(p["uncertainty_radius_km"]),
            "alt_at_pred": _clean(p["alt_at_pred"]),
            "distance_km": _clean(
                haversine_km(p["land_lat"], p["land_lon"], ref_lat, ref_lon)),
        } for p in preds]
        # Active flights' flown tracks are already on the map (refreshMap); ship
        # the track only for LANDED flights, whose track nothing else draws.
        # The observed burst point rides along for the overlay's burst marker.
        track = ([[t["lat"], t["lon"], t["alt"]]
                  for t in reader.track_for(serial, launch_day)]
                 if flight["state"] == "LANDED" else [])
        payload = {
            "serial": serial,
            "launch_day": launch_day.isoformat(),
            "flight": flight,
            "landing": landing,
            "distance_reference": reference,
            "track": track,
            "burst": _track_burst(track, flight["burst_alt"]),
            "predictions": out_preds,
        }
        # Serialize once so the ETag is a hash of the exact bytes served
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":"))
        etag = f'"{hashlib.sha256(body.encode()).hexdigest()[:32]}"'
        headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        return Response(content=body, media_type="application/json",
                        headers=headers)

    @app.get("/api/alerts")
    def alerts(limit: int = 10, offset: int = 0):
        """One page of sent alerts, newest first. ``items`` is the page;
        ``total`` is the full unpaged count so the dashboard can render page
        controls (the table grows without bound, so we ship a page at a time
        rather than the whole history)."""
        limit, offset = _clamp(limit, 1, 500), max(0, offset)
        return {"items": reader.recent_alerts(limit=limit, offset=offset),
                "total": reader.count_alerts(), "limit": limit, "offset": offset}

    @app.delete("/api/alerts")
    def clear_alerts():
        """Wipe the recent-alerts history. Alerts for flights still in the air
        are kept - their rows are the de-dup record, so deleting them would
        re-send the notifications."""
        deleted = store.clear_alerts()
        log.info("cleared alert history: %d row(s)", deleted)
        return {"deleted": deleted}

    @app.get("/api/outlook")
    def outlook(limit: int = 5, offset: int = 0):
        """One page of upcoming hypothetical launches (the future-launch
        outlook) grouped by launch site: ``limit``/``offset`` count *sites*,
        each shipped complete with all its launches so groups never split
        across pages. Sites are ordered by their soonest upcoming launch,
        launches chronological within a site, per-watched-location landing
        probabilities resolved to names; ``total`` is the unpaged site count
        for page controls. Paths are omitted - the map endpoint carries them.
        ``gfs_cycle``/``computed_at`` sit at the top level (the table is
        wholesale-replaced per refresh, so they are uniform; null when empty).
        ``busy`` and ``progress`` (which stage a refresh is in - forecast
        download, site list, per-launch runs - with x-of-y counts) mirror the
        daemon so every open dashboard keeps its Recompute button state and
        busy tag honest, not just the tab that clicked."""
        limit, offset = _clamp(limit, 1, 200), max(0, offset)
        names = {s.id: s.name for s in reader.list_subscribers(active_only=False)}
        sites = []
        gfs_cycle = computed_at = None
        for g in reader.list_outlook_grouped(limit=limit, offset=offset):
            rows = []
            for r in g["rows"]:
                probs = sorted(
                    ({"id": sid, "name": names.get(sid, f"#{sid}"), "p": p}
                     for sid, p in r["probs"].items()),
                    key=lambda x: x["p"], reverse=True)
                rows.append({
                    "launch_time": r["launch_time"], "land_lat": r["land_lat"],
                    "land_lon": r["land_lon"], "land_eta": r["land_eta"],
                    "radius_km": r["radius_km"], "n_members": r["n_members"],
                    "probs": probs, "p_max": probs[0]["p"] if probs else 0.0,
                })
                gfs_cycle, computed_at = r["gfs_cycle"], r["computed_at"]
            sites.append({
                "site_id": g["site_id"], "site_name": g["site_name"],
                "site_lat": g["site_lat"], "site_lon": g["site_lon"],
                "n_launches": len(rows),
                "p_max": max(r["p_max"] for r in rows),
                "rows": rows,
            })
        st = outlook_status() if outlook_status else {}
        return {"enabled": bool(cfg.outlook.enabled),
                "notify_probability": cfg.outlook.notify_probability,
                "busy": bool(st.get("busy")), "progress": st.get("progress"),
                "gfs_cycle": gfs_cycle, "computed_at": computed_at,
                "sites": sites, "total": reader.count_outlook_sites(),
                "limit": limit, "offset": offset}

    @app.post("/api/outlook/refresh")
    def refresh_outlook():
        """Request an outlook recompute now (all nearby sites - the table is
        wholesale-replaced per refresh, so there is no per-site recompute).
        Fire-and-forget: the worker computes in the background and the result
        lands via the ``outlook`` SSE event. While a refresh is already in
        flight the request is a no-op (``requested: false``) - the button is
        disabled then, but a stale tab or a race can still POST."""
        if not cfg.outlook.enabled:
            raise HTTPException(status_code=409, detail="the outlook is disabled "
                                "- enable it under Settings first")
        if outlook_refresh is None:
            raise HTTPException(status_code=409, detail="outlook recompute needs "
                                "the daemon's worker - use the dashboard served "
                                "by 'tallyho run', not the standalone web UI")
        if outlook_status is not None and outlook_status().get("busy"):
            return {"requested": False, "busy": True}
        outlook_refresh()
        return {"requested": True, "busy": True}

    @app.get("/api/map")
    def map_data(landings_limit: int = 50, outlook_limit: int = 500):
        """One GeoJSON FeatureCollection for the map. NOTE: GeoJSON coordinates
        are [longitude, latitude] - the reverse of Leaflet's (lat, lon).
        ``outlook_limit`` caps the outlook features at the soonest N launches -
        a wide watch area can hold thousands, and a path polyline for each
        would swamp both the payload and Leaflet.

        Feature kinds: ``launch`` (where the flight started), ``track`` (the
        actual flown path LineString, launch → current position), ``flight``
        (current position), ``path`` (the predicted trajectory LineString,
        current position → landing), ``prediction`` (the predicted landing point
        + uncertainty), ``landing`` (actual recorded landing), ``subscriber``
        (watched location), and ``outlook``/``outlook_path`` (a hypothetical
        future launch's predicted landing + simulated trajectory - see
        tallyho.outlook). ``track``/``path`` features carry optional
        ``burst_lat/lon/alt`` properties - the observed burst point (the track's
        apogee, once a burst was recorded) and the predicted one (from a
        pre-burst prediction) respectively - for the burst markers."""
        landings_limit = _clamp(landings_limit, 0, 1000)
        outlook_limit = _clamp(outlook_limit, 0, 5000)
        features = []
        # Current fix per active flight, for stitching the track/path lines to
        # the live marker below. The flight row updates every frame, but the
        # track breadcrumb is downsampled (~250 m / 30 s) and the path is a
        # snapshot from the last prediction run - without stitching, both
        # lines visibly trail/miss the marker.
        live_fix: dict[tuple, list] = {}
        flight_rows: dict[tuple, dict] = {}
        for f in reader.active_flights():
            flight_rows[(f["serial"], f["launch_day"])] = f
            if f["launch_lat"] is not None and f["launch_lon"] is not None:
                features.append({
                    "type": "Feature",
                    "geometry": {"type": "Point",
                                 "coordinates": [f["launch_lon"], f["launch_lat"]]},
                    "properties": {
                        "kind": "launch", "serial": f["serial"], "ftype": f["type"],
                        "first_seen": f["first_seen"],
                    },
                })
            if f["last_lat"] is None or f["last_lon"] is None:
                continue
            live_fix[(f["serial"], f["launch_day"])] = [f["last_lon"], f["last_lat"]]
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [f["last_lon"], f["last_lat"]]},
                "properties": {
                    "kind": "flight", "serial": f["serial"], "ftype": f["type"],
                    "state": f["state"], "alt": f["last_alt"],
                },
            })
        for tr in reader.latest_tracks_for_active():
            # track rows store [lat, lon, alt]; GeoJSON wants [lon, lat]
            coords = [[pt[1], pt[0]] for pt in tr["track"]]
            # extend to the live marker (the last kept breadcrumb trails it)
            fix = live_fix.get((tr["serial"], tr["launch_day"]))
            if fix is not None and coords and coords[-1] != fix:
                coords.append(fix)
            if len(coords) < 2:
                continue
            props = {"kind": "track", "serial": tr["serial"]}
            frow = flight_rows.get((tr["serial"], tr["launch_day"]))
            burst = _track_burst(tr["track"], frow["burst_alt"] if frow else None)
            if burst is not None:
                props.update(burst_lat=burst["lat"], burst_lon=burst["lon"],
                             burst_alt=burst["alt"])
            features.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": props,
            })
        for pp in reader.latest_paths_for_active():
            path = pp["path"]
            # re-anchor on the live marker: trim the points the sonde has
            # already flown past (see _trim_flown), then start the line at the
            # marker itself. Skips drawing entirely when the sonde has caught
            # up with its own predicted landing (nothing left to show).
            fix = live_fix.get((pp["serial"], pp["launch_day"]))
            if fix is not None and path:
                frow = flight_rows.get((pp["serial"], pp["launch_day"]))
                path = _trim_flown(path, fix[1], fix[0],
                                   frow["last_alt"] if frow else None)
                # path rows store [lat, lon, alt]; GeoJSON wants [lon, lat]
                coords = [fix] + [[pt[1], pt[0]] for pt in path]
            else:
                coords = [[pt[1], pt[0]] for pt in path]
            if len(coords) < 2:
                continue
            props = {
                "kind": "path", "serial": pp["serial"], "source": pp["source"],
                "eta": pp["land_eta"],
            }
            if pp["burst_lat"] is not None and pp["burst_lon"] is not None:
                props.update(burst_lat=pp["burst_lat"], burst_lon=pp["burst_lon"],
                             burst_alt=pp["burst_alt"])
            features.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": props,
            })
        for p in reader.latest_predictions_for_active():
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [p["land_lon"], p["land_lat"]]},
                "properties": {
                    "kind": "prediction", "serial": p["serial"], "source": p["source"],
                    "eta": p["land_eta"], "uncertainty_radius_km": p["uncertainty_radius_km"],
                },
            })
        for lnd in reader.recent_landings(limit=landings_limit):
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lnd["land_lon"], lnd["land_lat"]]},
                "properties": {
                    "kind": "landing", "serial": lnd["serial"], "ftype": lnd["flight_type"],
                    "alt": lnd["land_alt"], "landed_at": lnd["landed_at"],
                    "detected_by": lnd["detected_by"],
                },
            })
        for s in reader.list_subscribers(active_only=False):
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [s.lon, s.lat]},
                "properties": {
                    "kind": "subscriber", "id": s.id, "name": s.name,
                    "radius_km": s.radius_km, "active": s.active,
                    "notify": s.notify_enabled,
                },
            })
        for o in reader.list_outlook(limit=outlook_limit):
            # future-launch outlook: predicted landing + full simulated path,
            # on their own toggleable layer
            if o["land_lat"] is None or o["land_lon"] is None:
                continue
            p_max = max(o["probs"].values(), default=0.0)
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point",
                             "coordinates": [o["land_lon"], o["land_lat"]]},
                "properties": {
                    "kind": "outlook", "site_id": o["site_id"],
                    "site_name": o["site_name"], "launch_time": o["launch_time"],
                    "eta": o["land_eta"], "radius_km": o["radius_km"],
                    "p_max": p_max,
                },
            })
            coords = [[pt[1], pt[0]] for pt in o["path"]]
            if len(coords) >= 2:
                features.append({
                    "type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": coords},
                    # launch_time + p_max let the map draw only likely
                    # launches' paths and pair a path with its marker
                    "properties": {"kind": "outlook_path", "site_id": o["site_id"],
                                   "launch_time": o["launch_time"], "p_max": p_max},
                })
        return {"type": "FeatureCollection", "features": features}

    @app.get("/api/accuracy")
    def accuracy(limit: int = 10, offset: int = 0, window: int = 200):
        """Score saved predictions against actual recorded landings. ``summary``
        aggregates the whole scoring window (the most recent ``window`` scored
        flights) so the headline stats stay stable as you page - descent
        predictions in the headline and altitude buckets, pre-burst estimates
        apart under ``summary.preburst``; ``flights`` is
        one page of that window's per-flight final errors, newest first, with
        ``total`` the full count so the dashboard can page it."""
        from windfall.replay import accuracy_from_store, aggregate

        limit, offset = _clamp(limit, 1, 500), max(0, offset)
        results = accuracy_from_store(reader, limit=_clamp(window, 1, 5000))
        flights = [{
            "serial": r.serial, "launch_day": r.launch_day,
            "truth_lat": r.truth_lat, "truth_lon": r.truth_lon,
            "final_error_km": r.final_error_km, "n_predictions": r.n_predictions,
            # "projected": lost before touchdown - scored against its final
            # prediction, so it has no final error of its own
            "truth": r.truth_source,
        } for r in results[offset:offset + limit]]
        return {"summary": _metrics_json(aggregate(results)) if results else None,
                "flights": flights, "total": len(results),
                "limit": limit, "offset": offset}

    @app.delete("/api/accuracy")
    def clear_accuracy():
        """Wipe the accuracy history (recorded landings + finished flights'
        prediction series). Active flights' current predictions are kept."""
        deleted = store.clear_accuracy()
        log.info("cleared accuracy history: %s", deleted)
        return {"deleted": deleted}

    # ---- watched-location (subscriber) CRUD ------------------------------
    @app.get("/api/subscribers")
    def list_subs(active_only: bool = False):
        return [_serialize_subscriber(s) for s in reader.list_subscribers(active_only=active_only)]

    @app.get("/api/subscribers/{sub_id}")
    def get_sub(sub_id: int):
        s = store.get_subscriber(sub_id)
        if s is None:
            raise HTTPException(status_code=404, detail="subscriber not found")
        return _serialize_subscriber(s)

    @app.post("/api/subscribers", status_code=201)
    def create_sub(payload: SubscriberIn):
        _check_token_binding(payload.ntfy_server, payload.ntfy_token_ref)
        sid = store.add_subscriber(_to_subscriber(payload))
        return _serialize_subscriber(store.get_subscriber(sid))

    @app.put("/api/subscribers/{sub_id}")
    def update_sub(sub_id: int, payload: SubscriberIn):
        _check_token_binding(payload.ntfy_server, payload.ntfy_token_ref)
        if not store.update_subscriber(_to_subscriber(payload, sub_id=sub_id)):
            raise HTTPException(status_code=404, detail="subscriber not found")
        return _serialize_subscriber(store.get_subscriber(sub_id))

    @app.post("/api/subscribers/{sub_id}/active")
    def set_active(sub_id: int, payload: ActiveIn):
        if not store.set_subscriber_active(sub_id, payload.active):
            raise HTTPException(status_code=404, detail="subscriber not found")
        return _serialize_subscriber(store.get_subscriber(sub_id))

    @app.delete("/api/subscribers/{sub_id}")
    def delete_sub(sub_id: int):
        if not store.delete_subscriber(sub_id):
            raise HTTPException(status_code=404, detail="subscriber not found")
        return {"deleted": sub_id}

    # ---- ntfy tokens (write-only: a saved value never leaves the server) --
    class TokenIn(BaseModel):
        # The one place a raw secret is accepted, behind the session cookie.
        # ``server`` binds it: the token is only ever sent to that origin.
        model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
        token: str = Field(min_length=1, max_length=512)
        server: str = "https://ntfy.sh"

        @field_validator("server")
        @classmethod
        def _server(cls, v: str) -> str:
            return _check_server(v)

    def _valid_token_name(name: str) -> str:
        # Path-segment-safe and dropdown-friendly; same charset the UI enforces.
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", name):
            raise HTTPException(
                status_code=422,
                detail="token name must be 1-64 chars of letters, digits, _ . -")
        return name

    @app.get("/api/tokens")
    def list_tokens():
        """Saved-token metadata (name, last-4 hint, reference count) - values
        are never returned by any route."""
        return reader.list_ntfy_tokens()

    @app.put("/api/tokens/{name}")
    def put_token(name: str, payload: TokenIn):
        """Save or replace a token, bound to its ntfy server. The daemon
        resolves tokens per send, so a new/rotated value takes effect without
        a restart."""
        store.set_ntfy_token(_valid_token_name(name), payload.token, payload.server)
        return next(t for t in store.list_ntfy_tokens() if t["name"] == name)

    @app.delete("/api/tokens/{name}")
    def delete_token(name: str):
        refs = store.ntfy_token_refs(name)
        if refs:
            raise HTTPException(
                status_code=409,
                detail=f"token {name!r} is used by {refs} watched location(s) - "
                       "point them at another token first")
        if not store.delete_ntfy_token(name):
            raise HTTPException(status_code=404, detail="token not found")
        return {"deleted": name}

    @app.post("/api/test-ntfy")
    def test_ntfy(payload: TestNtfyIn):
        """Send a one-off test notification so a user can confirm an ntfy setup
        before saving a watched location. A token is used only by *reference*
        (a saved token's name), resolved at send time exactly like a live alert
        - no raw token is ever accepted in the request body."""
        from .notify import HttpNtfySink, NtfyMessage

        token_ref = payload.ntfy_token_ref or None
        _check_token_binding(payload.ntfy_server, token_ref)
        # If no token is saved under that name, send unauthenticated (works for
        # public topics) and warn - rather than pretend a private topic is
        # reachable when live alerts would also lack the token.
        token_missing = bool(token_ref) and store.get_ntfy_token(token_ref) is None
        msg = NtfyMessage(
            server=payload.ntfy_server, topic=payload.ntfy_topic,
            title="Tally-ho test", priority=3, tags=["balloon", "white_check_mark"],
            body="✅ Test notification from your tally-ho dashboard - "
                 "ntfy is wired up correctly.",
            token_ref=None if token_missing else token_ref,
        )
        sink = (ntfy_sink if ntfy_sink is not None
                else HttpNtfySink(token_lookup=store.get_ntfy_token))
        if not sink.send(msg):
            detail = ("ntfy server didn't accept the message - check the "
                      "server URL and topic")
            if token_ref and not token_missing:
                detail += (f", and that the token {token_ref!r} is "
                           "valid for this topic")
            raise HTTPException(status_code=502, detail=detail + ".")
        note = None
        if token_missing:
            note = (f"sent without auth - no token named {token_ref!r} is saved, "
                    "so a private topic would be rejected. Save it under ntfy "
                    "tokens before relying on alerts.")
        return {"ok": True, "note": note}

    # ---- settings (config.toml editor) + restart ---------------------------
    # Restart-required keys changed since this process started - the file has
    # them but a startup-captured consumer doesn't, so the UI keeps showing a
    # "restart to apply" notice until the process actually restarts.
    pending_restart: set = set()

    class SettingsIn(BaseModel):
        # ``values`` is keyed by dotted setting name ("tracker.burst_drop_m",
        # "db_path"). Validation is manual (settings_meta) rather than pydantic:
        # the schema is generated from the Config dataclasses, and per-field
        # error messages must map back to dotted keys for the form.
        model_config = ConfigDict(extra="forbid")
        values: dict

    @app.get("/api/settings")
    def get_settings():
        """The full config schema (reflected off the Config dataclasses, help
        text mined from the packaged template) plus the live effective values.
        Fields overridden by a TALLYHO_* env var are flagged - the environment
        beats the file, so editing them here would silently do nothing."""
        body = settings_meta.describe(cfg)
        body["config_path"] = str(config_path) if config_path is not None else None
        body["writable"] = config_path is not None
        body["pending_restart"] = sorted(pending_restart)
        return body

    @app.put("/api/settings")
    def put_settings(payload: SettingsIn):
        """Persist changed settings to config.toml (comment-preserving, via the
        same tomlkit writer as the setup wizard) and hot-apply them by mutating
        the live Config object the daemon's components share. Most knobs are
        read per iteration and take effect immediately; RESTART_REQUIRED ones
        are captured at startup, so they're written + reported back for the
        UI's restart notice. Under a standalone ``tallyho web`` process the
        hot-apply only reaches this process - the daemon picks the file up on
        its next restart."""
        if config_path is None:
            raise HTTPException(
                status_code=503,
                detail="settings editing is unavailable: this server was "
                       "started without a config file path")
        from .setup import write_config_values

        changed, errors = settings_meta.validate_update(cfg, payload.values)
        if errors:
            raise HTTPException(status_code=422, detail={
                "message": "invalid settings", "errors": errors})
        if changed:
            try:
                # file first (source of truth), then the in-memory overlay
                write_config_values(config_path, changed)
            except OSError as exc:
                raise HTTPException(status_code=500,
                                    detail=f"could not write {config_path}: {exc}")
            settings_meta.apply_values(cfg, changed)
            pending_restart.update(settings_meta.restart_required_in(changed))
            log.info("settings updated via web UI: %s",
                     ", ".join(settings_meta.dotted_keys(changed)))
        return {"ok": True,
                "changed": settings_meta.dotted_keys(changed),
                "restart_required": settings_meta.restart_required_in(changed),
                "pending_restart": sorted(pending_restart)}

    @app.post("/api/restart")
    def restart():
        """Cleanly exit the process just after this response flushes, so the
        supervisor (docker-compose ``restart: unless-stopped``) starts it fresh
        on the current config.toml. Without a supervisor the process simply
        stops - the settings page warns about that before calling this."""
        log.warning("restart requested via web UI")
        _trigger_restart()
        return {"ok": True}

    return app


def build_server(cfg: Config, store: Store, host: str = "127.0.0.1", port: int = 8080,
                 config_path: str | Path | None = None, outlook_refresh=None,
                 outlook_status=None):
    """Build a (not-yet-running) ``uvicorn.Server`` for the dashboard, sharing the
    given ``store``. Call ``.run()`` on it to serve - in the main thread for the
    standalone ``tallyho web``, or on a daemon thread inside ``tallyho run`` (the
    Store is thread-safe, so both the daemon and the UI can share one)."""
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "the web UI needs uvicorn; install it with: pip install '.[api]'"
        ) from exc
    app = create_app(cfg, store, config_path=config_path,
                     outlook_refresh=outlook_refresh, outlook_status=outlook_status)
    # Bound graceful shutdown so a lingering SSE stream (an in-flight response)
    # can't hold uvicorn open: after 3 s it's dropped and the generator's
    # `finally` still runs. (timeout_keep_alive governs idle connections between
    # requests, not an active stream, so it needs no tuning.)
    config = uvicorn.Config(app, host=host, port=port,
                            log_level=cfg.log_level.lower(),
                            timeout_graceful_shutdown=3)
    return uvicorn.Server(config)


def run_web(cfg: Config, host: str = "127.0.0.1", port: int = 8080,
            config_path: str | Path | None = None) -> int:  # pragma: no cover - needs network
    """Run the dashboard with uvicorn as a standalone process (own DB handle).
    NOTE: settings saved here reach the daemon (a different process) only via
    the config file, i.e. on its next restart."""
    store = Store(cfg.db_path)
    if store.count_users() == 0:
        log.error("no account yet - run 'tallyho run' once to complete first-run setup")
        store.close()
        return 2
    server = build_server(cfg, store, host=host, port=port, config_path=config_path)
    log.info("serving tally-ho web UI on http://%s:%d (login required)", host, port)
    server.run()  # blocks until interrupted
    return 0
