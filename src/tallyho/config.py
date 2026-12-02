"""Configuration loading.

The prediction-engine knobs (tracker/profile/descent/integrator/ensemble/
uncertainty/predict/dem/gfs) live in :mod:`windfall.config`; tally-ho's
:class:`Config` subclasses it with the service-level sections (ingest, alerts,
web, storage), so one flat TOML file still configures everything and the
engine sees identical tuning in the live app and in offline backtests.

Config comes from a TOML file plus environment-variable overrides
(``TALLYHO_<SECTION>_<KEY>``). Secrets (ntfy tokens) are NEVER stored here -
they are saved via the web UI (or ``tallyho token set``) into the DB's
write-only token table, and subscribers reference them by name.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field, fields
from datetime import timezone, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import windfall.config as engine_config

log = logging.getLogger(__name__)
from windfall.config import (  # noqa: F401  (re-exported: app code + tests use these)
    DEMConfig,
    DescentConfig,
    EnsembleConfig,
    GFSConfig,
    IntegratorConfig,
    PredictConfig,
    ProfileConfig,
    TrackerConfig,
    UncertaintyConfig,
)


@dataclass(slots=True)
class IngestConfig:
    # Subscribe to all radiosondes; filter client-side.
    reorder_hold_seconds: float = 3.0      # reorder window
    dedup_ttl_seconds: float = 60.0        # how long to remember dedup keys
    reconnect_base_seconds: float = 1.0    # exponential backoff base
    reconnect_max_seconds: float = 120.0   # backoff ceiling
    reconnect_jitter: float = 0.3          # +/- fraction jitter
    # A sonde first heard mid-air is missing its ascent (wind profile, launch
    # site, burst context) and predicts poorly until backfilled from SondeHub's
    # history API - see tallyho.backfill.
    backfill_enabled: bool = True
    backfill_timeout_seconds: float = 60.0  # per history fetch
    # A tracked flight silent this long gets one history fetch too: frames the
    # daemon missed (it was down while the sondes flew on, or the stream
    # dropped) are still in SondeHub, and replaying them closes the flight out
    # with its real fate - a landing during the downtime becomes a real LANDED
    # with ground truth - instead of a timeout expiry hours later.
    backfill_silent_seconds: float = 300.0
    # SondeHub returns everything it has for a serial, and serials get reused
    # (a recovered sonde relaunched): fetched history is cut at the last
    # silence longer than this, so an older flight can't be glued onto today's.
    backfill_max_gap_hours: float = 6.0
    # Frames stamped further than this into the future are dropped at ingest:
    # a bad uploader clock would otherwise pin the reorder buffer and leave a
    # flight that never times out. Sonde clocks run seconds ahead, not minutes.
    max_future_seconds: float = 300.0
    # Reconnect when the connected stream delivers nothing for this long (0 =
    # never). The global firehose is never quiet, so silence means a wedged
    # connection that the MQTT client would otherwise sit on indefinitely.
    stall_reconnect_seconds: float = 120.0


@dataclass(slots=True)
class ROIConfig:
    capture_margin_km: float = 300.0      # capture ROI = subscriber circles + this


@dataclass(slots=True)
class NotifyConfig:
    # The "Map" button on launch and outlook pushes (a tap opens the full
    # message in ntfy): {lat}/{lon} = the predicted landing, {zoom} = 13 for a
    # launched flight, 9 for an outlook forecast (optional placeholder).
    map_url_template: str = "https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map={zoom}/{lat}/{lon}"
    track_url_template: str = "https://sondehub.org/{serial}"   # "Open track" button
    update_move_km: float = 5.0           # UPDATE alert if landing moves > this
    update_throttle_seconds: float = 600.0  # >=1 per 10 min per flight/sub
    request_timeout_seconds: float = 10.0


@dataclass(slots=True)
class OutlookConfig:
    # Hypothetical future launches: simulate the scheduled launches of nearby
    # sites over the next horizon_days on GFS forecast winds, list/map the
    # predicted landings, and alert when one becomes likely to land inside a
    # watched circle. Needs its own extended-horizon GFS download (a separate
    # cache dir - the inventory scan treats one dir as one product).
    enabled: bool = False
    horizon_days: int = 3                 # how far ahead to simulate
    site_margin_km: float = 150.0         # sites within radius + this of a location
    launch_offset_minutes: float = -45.0  # release before the listed synoptic hour
    refresh_hours: float = 6.0            # recompute at least this often
    notify_lead_hours: float = 48.0       # alert only inside this window
    notify_probability: float = 0.15      # alert when this member fraction lands inside
    # The outlook push is one evolving digest per location; it is re-sent only
    # when a launch's chance moves by at least notify_change, a launch newly
    # qualifies or drops out, or one "firms up" (inside notify_firm_hours at
    # notify_firm_probability or more - that push uses default priority, the
    # rest are silent).
    notify_change: float = 0.2
    notify_firm_hours: float = 12.0
    notify_firm_probability: float = 0.5
    wind_sigma_scale: float = 1.0         # widen ensemble wind spread for long leads
    # Parallel launch simulations per refresh (0 = auto: half the cores capped
    # at 4, like predict.workers). The pool threads renice themselves, so more
    # workers shortens the "predicting launches x/y" pass without crowding out
    # ingest or a live descent prediction.
    workers: int = 0
    # "threads" or "processes". A sweep is hundreds of independent ensembles of
    # small-array numpy - work that never releases the GIL for long, so a
    # 12-thread pool measured ~1.2 cores of 32. "processes" gives each worker
    # its own interpreter and genuinely uses the cores, at the cost of a spawn
    # per refresh. With the mmap stores on (gfs.cube_store / dem.tile_store)
    # the workers share one physical copy of the cubes and tiles they touch;
    # gfs.cube_cache_mb and dem.tile_cache_mb are split across the pool as the
    # backstop. Worth it for a wide horizon on a many-core host; threads are
    # fine for a few sites.
    pool: str = "threads"
    # Planned-launch cap per refresh, chronologically first kept (0 = no cap).
    # The site filter already bounds the list (sites near watched circles x
    # schedule x horizon); set this only if a dense region's refresh occupies
    # the worker pool longer than you like.
    max_launches: int = 0
    gfs_product: str = "pgrb2.0p50"       # coarser grid for extended hours
    # Where the extended-horizon files go. Empty = share [gfs] path (the
    # default: reuses the existing volume/mount - readers and pruning are
    # product-scoped, so the coarser files never mix into live cycles).
    gfs_path: str = ""
    gfs_step_hours: int = 3               # forecast-hour step of the download
    gfs_keep_hours: float = 18.0          # prune outlook cycles older than this


@dataclass(slots=True)
class ColorsConfig:
    # Dashboard map colors + opacities. Served by /api/config and injected as
    # CSS variables when the dashboard page loads (dashboard.js), so an edit
    # applies on the next page load - no restart. settings_meta keys the kind
    # off this section: fields ending in "_opacity" are floats in [0, 1],
    # everything else is a "#rrggbb" hex color (a color picker in the UI).
    track: str = "#5ad1c8"               # flown-track line
    track_opacity: float = 0.85
    path_measured: str = "#4ea1ff"       # predicted path, measured winds
    path_gfs: str = "#a98bff"            # predicted path, model (GFS) winds
    path_extrapolation: str = "#8b9bb0"  # predicted path, extrapolated winds
    path_opacity: float = 0.8
    prediction: str = "#ffb454"          # predicted landing marker + uncertainty circle
    prediction_fill_opacity: float = 0.08  # uncertainty-circle fill
    landing: str = "#7bd88f"             # actual-landing dot
    landing_fill_opacity: float = 0.35
    watch: str = "#7bd88f"               # active watched-location ring
    watch_opacity: float = 0.95          # ring stroke (active; inactive is fixed)
    watch_fill_opacity: float = 0.15     # ring fill (active)
    outlook: str = "#e07be0"             # future-outlook marker + uncertainty circle
    outlook_fill_opacity: float = 0.06   # outlook uncertainty-circle fill
    outlook_path: str = "#e07be0"        # outlook predicted-path line
    outlook_path_opacity: float = 0.5


@dataclass(slots=True)
class WebConfig:
    # Local dashboard / onboarding UI (optional `api` extra). Login required
    # (account created by the first-run setup wizard), so LAN binds are fine -
    # the Docker image binds 0.0.0.0 inside the container. Sessions travel
    # plain HTTP; put a TLS reverse proxy in front for anything beyond a LAN.
    enabled: bool = True   # serve the dashboard in-process from `tallyho run`
    host: str = "127.0.0.1"
    port: int = 8080
    # Mark the session cookie Secure (sent over HTTPS only). Turn on when the
    # dashboard is served through a TLS reverse proxy; leave off for plain
    # http:// on a LAN, or the browser will never send the cookie back.
    secure_cookies: bool = False


@dataclass(slots=True)
class Config(engine_config.Config):
    """Engine config + the live service's sections."""

    db_path: str = "data/tallyho.db"
    health_file: str = "data/heartbeat"   # last-frame timestamp for the healthcheck
    health_stale_seconds: float = 120.0   # healthcheck: last frame must be newer
    tick_seconds: float = 15.0            # maintenance cadence (timeouts, heartbeat)
    subscriber_reload_seconds: float = 300.0  # re-read subscribers/ROI cadence
    # Delete finished flights' time series (prediction history, flown track,
    # predicted path, alert records) once they're older than this many days;
    # flight and landing summaries are kept for climatology. 0 = keep forever.
    history_retention_days: float = 0.0
    # IANA timezone for human-facing times (dashboard clock + ntfy ETAs). Empty
    # means "auto": honor the standard ``TZ`` env var (set via docker-compose),
    # else UTC. See :func:`display_tz_name`.
    display_tz: str = ""
    ingest: IngestConfig = field(default_factory=IngestConfig)
    roi: ROIConfig = field(default_factory=ROIConfig)
    notify: NotifyConfig = field(default_factory=NotifyConfig)
    outlook: OutlookConfig = field(default_factory=OutlookConfig)
    web: WebConfig = field(default_factory=WebConfig)
    colors: ColorsConfig = field(default_factory=ColorsConfig)


def load_config(path: str | Path | None = None) -> Config:
    """Load config from a TOML file (if given/present), then env overrides.

    Env override format: ``TALLYHO_<SECTION>_<KEY>`` (e.g.
    ``TALLYHO_INTEGRATOR_DT_SECONDS=2``). Top-level keys use
    ``TALLYHO_<KEY>`` (e.g. ``TALLYHO_DB_PATH``). Engine sections are
    addressed exactly like the app's own.
    """
    cfg = engine_config.load_config(path, cls=Config, env_prefix="TALLYHO_")
    _check_colors(cfg)
    return cfg


_HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")


def _check_colors(cfg: Config) -> None:
    """Map colors reach the dashboard's marker HTML and get alpha suffixes
    appended, so only ``#rrggbb`` is safe. The settings editor enforces that;
    a hand-edited file or env override doesn't - fall back to the default."""
    defaults = ColorsConfig()
    for f in fields(ColorsConfig):
        if f.name.endswith("_opacity"):
            continue
        value = getattr(cfg.colors, f.name)
        if not (isinstance(value, str) and _HEX_COLOR.fullmatch(value)):
            log.warning("colors.%s = %r is not a #rrggbb color; using %s",
                        f.name, value, getattr(defaults, f.name))
            setattr(cfg.colors, f.name, getattr(defaults, f.name))
        else:
            setattr(cfg.colors, f.name, value.lower())


def display_tz_name(cfg: Config | None = None) -> str:
    """Validated IANA timezone name for human-facing times.

    Resolution order: an explicit ``cfg.display_tz`` (``TALLYHO_DISPLAY_TZ``),
    then the standard ``TZ`` env var (how docker-compose passes it), then UTC.
    An unset or unrecognized name (e.g. missing tzdata) falls back to ``"UTC"``
    with a warning, so a typo degrades gracefully instead of crashing the app.
    """
    name = ((cfg.display_tz if cfg else "") or os.environ.get("TZ") or "").strip()
    # Strip a leading ':' - `TZ=:/etc/localtime` and `TZ=:America/New_York` are
    # both valid for glibc, but ZoneInfo wants the bare name.
    name = name.lstrip(":")
    if not name or name.upper() == "UTC":
        return "UTC"
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        log.warning(
            "unknown timezone %r - set TZ to an IANA name like 'America/New_York'; "
            "showing times in UTC", name)
        return "UTC"
    return name


def display_tzinfo(cfg: Config | None = None) -> tzinfo:
    """:class:`~datetime.tzinfo` for :func:`display_tz_name`. UTC uses the stdlib
    fixed offset so the common case needs no tzdata on the host/image."""
    name = display_tz_name(cfg)
    return timezone.utc if name == "UTC" else ZoneInfo(name)
