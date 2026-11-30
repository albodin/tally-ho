"""Future-launch outlook: what might land near us over the next few days.

Live tracking only predicts sondes already in the air. The outlook simulates
*hypothetical* future launches - the scheduled launches of nearby sites over
the next ``outlook.horizon_days`` - on GFS forecast winds, so the dashboard
(and an ntfy alert, once a launch becomes likely enough) can say "Sunday's 00Z
from site X probably lands 12 km east of you" days ahead.

Launch sites come from two places, merged:

* **SondeHub's site registry** (``/sites``): curated positions plus scheduled
  launch times, so a fresh install predicts from day one.
* **This receiver's own history** (:meth:`Store.launch_sites`): clusters of
  observed launch positions, with typical launch hours inferred from when
  flights were first heard - covering sites the registry doesn't list.

Winds come from an extended-horizon GFS download (coarser
``outlook.gfs_product``, fetched by ``App._outlook_gfs_loop``) that shares the
live cache dir by default - inventory scans and pruning are scoped by the
product token in the filenames, so the two products' cycles never mix
(``outlook.gfs_path`` still splits them into separate dirs if set). The live
cache only holds f000-f012, and the wind source silently clamps past its
horizon rather than erroring, so :meth:`refresh_once` explicitly guards each
launch against the cache's real coverage.

Structured like :mod:`tallyho.backfill`: pure helpers (offline-testable) + a
worker thread that does the network fetch off the consumer thread and fans the
per-launch ensemble runs across a small reniced pool (``outlook.workers`` -
the shared GFS/DEM caches are internally locked, the same guarantees the
prediction pool relies on), with results drained and applied on the consumer thread
(``App.apply_outlook``) so store writes and alert decisions stay single-threaded.
The worker owns its *own* DEM ground function - the instances are internally
locked, and a second one shares no lock with the hot loop.
"""

from __future__ import annotations

import copy
import gzip
import json
import logging
import math
import threading
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from windfall.atmosphere import RHO0
from windfall.climatology import Climatology
from windfall.gfs import HerbieGFSSource, estimate_burst_alt
from windfall.geo import haversine_km
from windfall.predictor import LaunchPrediction, predict_launch

from .config import Config
from .models import Subscriber
from .predict_worker import _auto_workers, renice_worker

log = logging.getLogger(__name__)

SITES_URL = "https://api.v2.sondehub.org/sites"

# SondeHub type codes (rs_types) -> sonde family, for climatology lookups and
# the per-type burst table. Unknown codes stay None - only priors degrade.
_RS_TYPE_FAMILY = {
    "41": "RS41",
    "42": "RS41",
    "92": "RS92",
    "7": "DFM",
    "17": "DFM",
    "62": "M10",
    "63": "M20",
    "77": "M10",
    "34": "IMET",
    "35": "IMET",
}

# A flight lasts ~3 h; a launch needs forecast files covering it, with slack.
_FLIGHT_COVER_HOURS = 4.0
# Select the wind bracketing pair at mid-flight, not at launch (see
# HerbieGFSSource.outlook_field).
_MID_FLIGHT_MINUTES = 100.0


@dataclass(slots=True)
class LaunchSite:
    site_id: str
    name: str
    lat: float
    lon: float
    alt_m: float = 0.0
    launch_times: list = field(default_factory=list)  # [(hour, minute)] UTC
    ascent_rate: float | None = None
    burst_alt: float | None = None
    descent_rate: float | None = None       # sea-level m/s, per the registry
    family: str | None = None               # RS41/RS92/DFM/...
    source: str = "sondehub"                # "sondehub" | "local"
    # Whether launch_times are *scheduled synoptic* hours (release actually
    # happens launch_offset_minutes earlier) or observed release times
    # (learned from history - already real, no offset).
    synoptic_times: bool = True


def _loads_maybe_gzip(data: bytes) -> dict:
    """JSON body that may arrive gzip-compressed: the SondeHub API serves
    ``Content-Encoding: gzip`` (CloudFront) and stdlib urllib does not
    auto-decompress, so sniff the magic bytes instead of trusting headers."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return json.loads(data)


def fetch_sites(timeout: float = 30.0) -> dict:  # pragma: no cover - network
    """The SondeHub launch-site registry, keyed by station id."""
    req = urllib.request.Request(SITES_URL, headers={"User-Agent": "tally-ho"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return _loads_maybe_gzip(resp.read())


def _parse_time(token: str) -> tuple[int, int] | None:
    """One registry ``times`` entry -> (hour, minute) UTC, or None.

    Observed formats: ``D:HH:MM`` (leading single-digit day selector; 0 =
    every day) and plain ``HH:MM[:SS]``. A single-digit first token is read as
    the day selector - a site launching at 06Z is listed as ``0:06:00``, not
    ``6:00:00``."""
    parts = token.strip().split(":")
    try:
        if len(parts) == 3 and len(parts[0]) == 1 and int(parts[0]) <= 7:
            h, m = int(parts[1]), int(parts[2])
        elif len(parts) in (2, 3):
            h, m = int(parts[0]), int(parts[1])
        else:
            return None
    except ValueError:
        return None
    if 0 <= h <= 23 and 0 <= m <= 59:
        return (h, m)
    return None


def parse_sites(raw: dict) -> list[LaunchSite]:
    """Registry dict -> LaunchSites. ``position`` is **[lon, lat]** (GeoJSON
    order). Sites with no parseable launch times default to the synoptic
    00Z + 12Z pair; junk entries are skipped with a log line."""
    out: list[LaunchSite] = []
    for sid, s in raw.items():
        if not isinstance(s, dict):
            continue
        pos = s.get("position")
        if not (isinstance(pos, (list, tuple)) and len(pos) == 2):
            continue
        try:
            lon, lat = float(pos[0]), float(pos[1])
        except (TypeError, ValueError):
            continue
        times = [t for t in (_parse_time(str(x)) for x in s.get("times") or [])
                 if t is not None]
        if not times:
            if s.get("times"):
                log.debug("site %s: unparseable times %r; assuming 00Z+12Z",
                          sid, s.get("times"))
            times = [(0, 0), (12, 0)]
        times = sorted(set(times))
        family = None
        for rt in s.get("rs_types") or []:
            code = str(rt[0] if isinstance(rt, (list, tuple)) and rt else rt)
            family = _RS_TYPE_FAMILY.get(code)
            if family is None and code[:2].upper() in ("RS", "DF", "M1", "M2", "IM"):
                family = code.upper()
            if family:
                break

        def _num(key: str) -> float | None:
            try:
                v = s.get(key)
                return float(v) if v is not None else None
            except (TypeError, ValueError):
                return None

        try:
            alt = float(s.get("alt") or 0.0)
        except (TypeError, ValueError):
            alt = 0.0
        out.append(LaunchSite(
            site_id=str(sid),
            name=str(s.get("station_name") or sid),
            lat=lat, lon=lon, alt_m=alt,
            launch_times=times,
            ascent_rate=_num("ascent_rate"),
            burst_alt=_num("burst_altitude"),
            descent_rate=_num("descent_rate"),
            family=family,
            source="sondehub",
            synoptic_times=True,
        ))
    return out


def infer_launch_hours(first_seens: list[datetime],
                       min_flights: int = 3) -> list[tuple[int, int]]:
    """Typical launch times of a learned site, from when its flights were
    first heard: hour-of-day modes with at least ``min_flights`` flights, each
    with the median observed minute. First-heard trails actual release by a
    few minutes, which is exactly the right bias to keep - these feed the
    simulation directly, no synoptic offset."""
    by_hour: dict[int, list[int]] = {}
    for d in first_seens:
        by_hour.setdefault(d.hour, []).append(d.minute)
    out = []
    for hour, minutes in by_hour.items():
        if len(minutes) < min_flights:
            continue
        out.append((hour, sorted(minutes)[len(minutes) // 2]))
    return sorted(out)


def local_sites_from_store(store, ground_fn, min_flights: int = 4) -> list[LaunchSite]:
    """Launch sites learned from this receiver's own flight history."""
    out: list[LaunchSite] = []
    for row in store.launch_sites(min_flights=min_flights):
        lat, lon = float(row["lat"]), float(row["lon"])
        hours = infer_launch_hours(store.launch_first_seens(lat, lon))
        out.append(LaunchSite(
            site_id=f"local:{lat:.2f},{lon:.2f}",
            name=f"Learned site ({lat:.2f}, {lon:.2f})",
            lat=lat, lon=lon,
            alt_m=float(ground_fn(lat, lon)),
            launch_times=hours or [(0, 0), (12, 0)],
            family=row.get("type"),
            source="local",
            # inferred times are observed release times; the 00Z+12Z fallback
            # is a synoptic schedule like the registry's
            synoptic_times=not hours,
        ))
    return out


def merge_sites(api: list[LaunchSite], local: list[LaunchSite],
                dedup_km: float = 10.0) -> list[LaunchSite]:
    """Registry sites + learned sites, minus learned duplicates of a registry
    site (the registry entry wins - it has the real schedule; local
    climatology still tunes its burst altitude downstream)."""
    out = list(api)
    for site in local:
        if any(haversine_km(site.lat, site.lon, a.lat, a.lon) <= dedup_km
               for a in api):
            continue
        out.append(site)
    return out


def filter_sites_near(sites: list[LaunchSite], subscribers: list[Subscriber],
                      margin_km: float) -> list[LaunchSite]:
    """Sites close enough to any active watched location that their sondes
    could drift in: within circle radius + ``margin_km``."""
    subs = [s for s in subscribers if s.active]
    return [site for site in sites
            if any(haversine_km(site.lat, site.lon, s.lat, s.lon)
                   <= s.radius_km + margin_km for s in subs)]


def plan_launches(
    sites: list[LaunchSite], now: datetime, horizon_days: int,
    offset_minutes: float,
) -> list[tuple[LaunchSite, datetime]]:
    """Expand each site's schedule over the horizon into concrete future
    launch instants, chronological. ``offset_minutes`` (typically negative)
    shifts *synoptic* schedule entries to the actual release time; learned
    observed times pass through unshifted."""
    end = now + timedelta(days=horizon_days)
    out: list[tuple[LaunchSite, datetime]] = []
    day0 = now.date()
    for site in sites:
        offset = timedelta(minutes=offset_minutes) if site.synoptic_times else timedelta()
        for d in range(horizon_days + 1):
            day = day0 + timedelta(days=d)
            for hour, minute in site.launch_times:
                t = datetime(day.year, day.month, day.day, hour, minute,
                             tzinfo=timezone.utc) + offset
                if now < t <= end:
                    out.append((site, t))
    out.sort(key=lambda x: x[1])
    return out


def predict_site_launch(cfg: Config, source, ground_fn, climatology,
                        site: LaunchSite, launch: datetime,
                        cycle: datetime) -> LaunchPrediction | None:
    """Simulate one hypothetical launch: the site's schedule entry flown on
    forecast winds, ensemble and all.

    Module-level and given every collaborator explicitly, because it runs both
    on the worker's own thread pool and - in ``outlook.pool = "processes"``
    mode - inside worker processes that built their own source, ground model
    and climatology from the pickled config (see :mod:`tallyho.outlook_proc`).
    Pure apart from those reads, so both routes give identical rows."""
    profile = source.profile_at(site.lat, site.lon, launch)
    if profile is None or profile.is_empty():
        log.debug("outlook: no wind profile at %s for %s", site.site_id, launch)
        return None
    wind_fn = source.outlook_field(
        site.lat, site.lon, t0=launch,
        select_at=launch + timedelta(minutes=_MID_FLIGHT_MINUTES))
    site_burst = _site_burst(climatology, site)
    burst_alt = estimate_burst_alt(
        current_alt=site.alt_m, ascent_rate=None, burst_timer=None,
        sonde_type=site.family,
        site_burst_alt=site_burst if site_burst is not None else site.burst_alt,
        cfg=cfg,
    )
    # this site's learned fall-speed law v = b * rho^-alpha, where known (the
    # site's own flights first: two sites flying one sonde type can rig it to
    # fall at very different speeds)
    alpha = alpha_sd = descent_b = b_spread = None
    chute_fn = getattr(climatology, "chute", None)
    if chute_fn is not None:
        chute = chute_fn(site.family, None, site.lat, site.lon,
                         scope=cfg.descent.chute_scope)
        if chute is not None:
            descent_b, alpha, alpha_sd = chute.b, chute.alpha, chute.alpha_sigma
            b_spread = max(cfg.ensemble.b_sigma_rel_preburst, chute.b_sigma)
    else:
        learned = getattr(climatology, "descent_exponent", lambda _f: None)(site.family)
        alpha, alpha_sd = learned if learned is not None else (None, None)
        descent_b = climatology.descent_b(site.family)
        if descent_b is not None:
            learned_sd = getattr(climatology, "descent_b_spread", lambda _f: None)(site.family)
            if learned_sd is not None:
                b_spread = max(cfg.ensemble.b_sigma_rel_preburst, learned_sd)
    if descent_b is None and site.descent_rate:
        # registry descent_rate is sea-level m/s
        a = alpha if alpha is not None else cfg.descent.density_exponent
        descent_b = min(cfg.descent.b_max,
                        max(cfg.descent.b_min,
                            site.descent_rate * RHO0 ** a))
    # stable per (site, launch, cycle): identical refreshes don't jitter,
    # a new forecast cycle legitimately redraws
    seed = zlib.crc32(f"{site.site_id}|{launch.isoformat()}|"
                      f"{cycle.isoformat()}".encode())
    return predict_launch(
        lat=site.lat, lon=site.lon, alt=site.alt_m, launch_time=launch,
        cfg=cfg, ground_fn=ground_fn, wind_fn=wind_fn,
        profile=profile,
        ascent_rate=site.ascent_rate or 5.0,
        burst_alt=burst_alt, descent_b=descent_b, seed=seed,
        descent_alpha=alpha, descent_alpha_sigma=alpha_sd,
        descent_b_sigma_rel=b_spread,
        climb_profile=_site_climb(climatology, site),
    )


def _site_climb(climatology, site):
    """The site's learned climb-rate profile (its own flights only: another
    site's balloons say little about this one's), or None."""
    fn = getattr(climatology, "climb_profile", None)
    prof = fn(site.lat, site.lon, site.family) if fn is not None else None
    return prof if prof is not None and prof.scope == "site" else None


def _site_burst(climatology, site) -> float | None:
    """Median burst altitude of this site's own past flights - nothing wider:
    the registry's per-site figure is the better fallback here."""
    try:
        return climatology.burst_alt(site.lat, site.lon, site.family, site_only=True)
    except TypeError:       # a climatology without the cross-site fallback
        return climatology.burst_alt(site.lat, site.lon, site.family)


def outlook_serial(site_id: str, launch_time: datetime) -> str:
    """Synthetic serial for the alerts de-dup row. Paired with
    ``launch_day = launch_time.date()`` it is unique per launch instant under
    the existing UNIQUE(subscriber_id, serial, launch_day, alert_type)."""
    return f"{site_id}@{launch_time:%H:%M}"


class OutlookWorker:
    """Sites + schedule + ensemble runs, off the consumer thread.

    ``request_refresh()`` (any thread) hands in a subscriber snapshot and
    wakes the worker; refreshes coalesce - only the latest snapshot is
    processed. ``drain()`` (consumer thread) returns completed row lists for
    ``App.apply_outlook`` to store and alert on. ``sites_fetch_fn`` and
    ``source_factory`` are injectable for offline tests; the real factory
    builds a :class:`HerbieGFSSource` on the outlook's own cache dir per
    refresh, so a settings edit takes effect on the next pass."""

    _SITES_TTL_S = 12 * 3600.0

    def __init__(self, cfg: Config, store, sites_fetch_fn=None,
                 source_factory=None, clock=None):
        self.cfg = cfg
        self.store = store
        self.sites_fetch_fn = sites_fetch_fn or fetch_sites
        # Injectable "what time is it" so tests whose fake forecast horizons
        # are pinned to a fixture date don't rot as real time advances past
        # them; production uses real UTC now.
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        # Default cache dir is the live [gfs] one (reuses its volume/mount);
        # the product filter keeps the two sources' cycles from mixing there.
        self.source_factory = source_factory or (
            lambda: HerbieGFSSource(cfg,
                                    path=cfg.outlook.gfs_path or cfg.gfs.path,
                                    product=cfg.outlook.gfs_product))
        self.climatology = Climatology(store)
        self._ground = None                  # built lazily on the worker thread
        self._sites_cache: tuple[float, list[LaunchSite]] | None = None
        self._snapshot: list[Subscriber] | None = None
        self._snapshot_lock = threading.Lock()
        self._kick = threading.Event()
        self._computing = False              # worker-thread write; racy reads fine
        # (stage, done, total) while a refresh runs, else None - see progress
        self._progress: tuple[str, int, int] | None = None
        self._results: list[list[dict]] = []
        self._results_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ---- consumer-thread API ------------------------------------------------
    def request_refresh(self, subscribers: list[Subscriber]) -> None:
        """Queue a refresh against this subscriber snapshot (coalescing: a
        newer request replaces an unstarted older one)."""
        with self._snapshot_lock:
            self._snapshot = list(subscribers)
        self._kick.set()
        self._ring()                         # busy flipped true → update buttons

    @property
    def busy(self) -> bool:
        """A refresh is somewhere in flight: requested, computing, or computed
        but not yet applied by the consumer thread. Drives the dashboard's
        Recompute button (disabled while true) via ``GET /api/outlook``."""
        with self._snapshot_lock:
            pending = self._snapshot is not None
        with self._results_lock:
            undrained = bool(self._results)
        return pending or self._computing or undrained

    @property
    def progress(self) -> tuple[str, int, int] | None:
        """Where a running refresh currently is, as ``(stage, done, total)``:
        ``("sites", 0, 0)`` while the site list is built (registry fetch, DEM
        ground init), then ``("predict", n, total)`` with ``n`` launches
        simulated so far of the ones under the forecast horizon. None while
        idle. Written from the worker (or its pool), so a reader may see a
        tick stale - fine for a dashboard tag."""
        return self._progress

    def drain(self) -> list[list[dict]]:
        """Completed refreshes since the last drain, oldest first."""
        with self._results_lock:
            out, self._results = self._results, []
        return out

    def _ring(self, event: str = "outlook") -> None:
        """Ring the SSE doorbell so open dashboards refetch ``/api/outlook``
        and see the ``busy`` flag flip. Row writes ring on their own through
        the store; this covers the transitions that write nothing (a request
        queued, a refresh that produced no rows). Progress ticks ring the
        lighter ``outlook_progress`` name instead, which the dashboard maps to
        the table refetch alone - no map redraw per tick."""
        cb = self.store.on_change
        if cb is not None:
            cb(event)

    def _set_progress(self, stage: str, done: int, total: int) -> None:
        self._progress = (stage, done, total)
        self._ring("outlook_progress")

    # ---- worker thread ------------------------------------------------------
    def start(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="outlook", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        self._kick.set()

    def _loop(self) -> None:
        renice_worker()          # all outlook compute is deferrable
        while not self._stop.is_set():
            if not self._kick.wait(timeout=1.0):
                continue
            self._kick.clear()
            if self._stop.is_set():
                break
            self._run_one()

    def run_pending(self) -> int:
        """Process a pending request inline - the worker loop minus the
        thread. For tests (deterministic) and thread-less embedders."""
        n = 0
        while self._kick.is_set():
            self._kick.clear()
            self._run_one()
            n += 1
        return n

    def _run_one(self) -> None:
        # _computing raised before the snapshot is consumed so busy never
        # flickers false mid-handoff; the finally ring re-enables buttons even
        # when the refresh fails or produces nothing.
        self._computing = True
        try:
            with self._snapshot_lock:
                subs, self._snapshot = self._snapshot, None
            if subs is None:
                return
            try:
                rows = self.refresh_once(subs)
            except Exception:  # noqa: BLE001 - the outlook is best-effort
                log.exception("outlook refresh failed")
                return
            if rows is not None:
                with self._results_lock:
                    self._results.append(rows)
        finally:
            self._computing = False
            self._ring()

    # ---- the guts (directly testable) ---------------------------------------
    def refresh_once(self, subscribers: list[Subscriber],
                     now: datetime | None = None) -> list[dict] | None:
        """One full outlook computation. Returns row dicts for
        :meth:`Store.replace_outlook` - or None when the outlook should not
        run / has no data yet, which keeps any prior rows in place (stale
        beats empty; the UI shows their age). ``now`` is injectable so tests
        can pin the launch planning to their fixture clock.

        While it runs, :attr:`progress` (mirrored to open dashboards via the
        ``outlook_progress`` doorbell) names the stage and its x-of-y count;
        the finally clears it however the refresh ends."""
        if not self.cfg.outlook.enabled:
            return None
        subs = [s for s in subscribers if s.active and s.id is not None]
        if not subs:
            return None
        try:
            self._set_progress("sites", 0, 0)
            sites = self._near_sites(subs)
            if not sites:
                log.info("outlook: no launch sites near any watched location")
                return []
            source = self.source_factory()
            cov = source.coverage()
            if cov is None:
                log.info("outlook: no %s GFS cycle in %s yet",
                         self.cfg.outlook.gfs_product,
                         self.cfg.outlook.gfs_path or self.cfg.gfs.path)
                return None
            cycle, max_valid = cov
            now = now or self.clock()
            launches = plan_launches(sites, now, self.cfg.outlook.horizon_days,
                                     self.cfg.outlook.launch_offset_minutes)
            cap = self.cfg.outlook.max_launches
            if cap > 0 and len(launches) > cap:
                log.warning("outlook: %d planned launches, computing the first "
                            "%d (outlook.max_launches)", len(launches), cap)
                launches = launches[:cap]
            cfg = self._ensemble_cfg()
            # coverage guard up front, so the pool (and the x-of-y total) only
            # sees launches whose whole flight fits under the forecast horizon
            todo = [(site, launch) for site, launch in launches
                    if launch + timedelta(hours=_FLIGHT_COVER_HOURS) <= max_valid]
            if len(todo) < len(launches):
                log.info("outlook: %d launch(es) beyond the downloaded horizon "
                         "(cycle %s covers to %s)", len(launches) - len(todo),
                         cycle.isoformat(), max_valid.isoformat())
            rows = self._predict_all(cfg, source, todo, subs, cycle, now)
            if self._stop.is_set():
                return None   # interrupted by stop(): a partial sweep must not replace the table
            log.info("outlook: %d candidate launch(es) predicted", len(rows))
            return rows
        finally:
            # cleared without a ring: in production _run_one's finally rings
            # "outlook" immediately after, which refetches the tag anyway
            self._progress = None

    def _predict_all(self, cfg: Config, source, todo: list[tuple[LaunchSite, datetime]],
                     subs: list[Subscriber], cycle: datetime,
                     now: datetime) -> list[dict]:
        """Simulate the ``todo`` launches, fanned across ``outlook.workers``
        threads (0 = auto, sized like the prediction pool; 1 = inline, no
        pool). Results come back in launch order regardless of completion
        order, and the per-(site, launch, cycle) seeds make them identical to
        a sequential run. Concurrency is safe on the same grounds as the
        prediction pool: the GFS cube/inventory caches and the DEM ground are
        internally locked, and predict_launch shares no other mutable state.
        Pool threads renice themselves, so a 60-launch burst degrades outlook
        latency, not ingest or a live descent prediction. The x-of-y progress
        counts *completed* launches, incremented under a lock so the tag is
        monotone."""
        total = len(todo)
        self._set_progress("predict", 0, total)
        results: list[dict | None] = [None] * total
        done = 0
        done_lock = threading.Lock()

        def one(i: int) -> None:
            nonlocal done
            # stop(): the rest of the queued sweep becomes no-ops, so shutdown
            # (and a settings-UI restart) isn't held hostage by it - at
            # interpreter exit, pool threads still drain every queued item
            if self._stop.is_set():
                return
            site, launch = todo[i]
            lp = self._predict_one(cfg, source, site, launch, cycle)
            if lp is not None:
                results[i] = self._row(site, launch, lp, subs, cycle, now)
            with done_lock:
                done += 1
                self._set_progress("predict", done, total)

        def in_threads() -> None:
            with ThreadPoolExecutor(max_workers=w,
                                    thread_name_prefix="outlook-pred",
                                    initializer=renice_worker) as pool:
                # list() propagates a worker's exception to _run_one's
                # catch-all, like the sequential loop did
                list(pool.map(one, range(total)))

        w = self.cfg.outlook.workers
        w = max(1, min(16, w if w > 0 else _auto_workers()))
        if w == 1 or total <= 1:
            for i in range(total):
                one(i)
        elif self.cfg.outlook.pool == "processes":
            from concurrent.futures.process import BrokenProcessPool
            try:
                self._predict_in_processes(cfg, todo, subs, cycle, now, results, w)
            except BrokenProcessPool:
                # A worker died - realistically the OOM killer (decode
                # transients, or the mmap stores disabled/unwritable so every
                # process held its own cubes and tiles). A slow refresh beats
                # no refresh, and the log names the budgets to turn down.
                log.warning("outlook: worker process pool broke; finishing on "
                            "threads (lower outlook.workers, gfs.cube_cache_mb "
                            "or dem.tile_cache_mb)")
                results[:] = [None] * total
                done = 0
                self._set_progress("predict", 0, total)
                in_threads()
        else:
            in_threads()
        return [r for r in results if r is not None]

    def _predict_in_processes(self, cfg: Config, todo: list, subs: list[Subscriber],
                              cycle: datetime, now: datetime,
                              results: list, w: int) -> None:
        """The same sweep across worker *processes* - the only way past the GIL
        for this workload (see :mod:`tallyho.outlook_proc`).

        Chunks are contiguous in launch order, which is chronological: each
        process then works a time slice and touches only the forecast files
        covering it, instead of every process decoding every file. Four chunks
        per worker keeps that locality while still balancing the tail. Rows are
        still built here, so subscriber probabilities and the store write stay
        exactly where they were."""
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        from windfall.config import split_worker_budgets

        from . import outlook_proc

        total = len(todo)
        jobs = [(site, launch, cycle) for site, launch in todo]
        chunk = max(1, total // (w * 4))
        # spawn, never fork: the app process is full of threads by now
        pool = ProcessPoolExecutor(
            max_workers=w,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=outlook_proc.init_worker,
            # workers split the cache budgets so the pool as a whole stays
            # within the configured MBs instead of multiplying them by w
            initargs=(split_worker_budgets(cfg, w),),
        )
        try:
            for i, lp in enumerate(pool.map(outlook_proc.predict_in_worker, jobs,
                                            chunksize=chunk)):
                if self._stop.is_set():
                    break    # finally: drop the queued chunks, don't wait
                if lp is not None:
                    site, launch = todo[i]
                    results[i] = self._row(site, launch, lp, subs, cycle, now)
                self._set_progress("predict", i + 1, total)
        finally:
            stopping = self._stop.is_set()
            pool.shutdown(wait=not stopping, cancel_futures=stopping)

    def _predict_one(self, cfg: Config, source, site: LaunchSite,
                     launch: datetime, cycle: datetime) -> LaunchPrediction | None:
        return predict_site_launch(cfg, source, self._ground_fn(),
                                   self.climatology, site, launch, cycle)

    def _row(self, site: LaunchSite, launch: datetime, lp: LaunchPrediction,
             subs: list[Subscriber], cycle: datetime, now: datetime) -> dict:
        probs: dict[int, float] = {}
        for sub in subs:
            if lp.n_requested > 0:
                inside = sum(1 for la, lo in lp.members
                             if haversine_km(sub.lat, sub.lon, la, lo)
                             <= sub.radius_km)
                p = inside / lp.n_requested
            else:
                # ensemble off: all-or-nothing on the deterministic landing
                p = 1.0 if (haversine_km(sub.lat, sub.lon, lp.land_lat, lp.land_lon)
                            <= sub.radius_km) else 0.0
            if p > 0.0:
                probs[sub.id] = round(p, 3)
        return {
            "site_id": site.site_id, "site_name": site.name,
            "site_lat": site.lat, "site_lon": site.lon,
            "launch_time": launch,
            "land_lat": lp.land_lat, "land_lon": lp.land_lon,
            "land_eta": lp.land_eta, "radius_km": lp.radius_km,
            "burst_lat": lp.burst_lat, "burst_lon": lp.burst_lon,
            "burst_alt": lp.burst_alt,
            "path": [[round(la, 5), round(lo, 5), round(al, 1)]
                     for la, lo, al in lp.path],
            "probs": probs, "n_members": lp.n_members,
            "gfs_cycle": cycle, "computed_at": now,
        }

    # ---- internals ----------------------------------------------------------
    def _ground_fn(self):
        # No lock on the lazy init: _near_sites forces it on the coordinating
        # thread before _predict_all's pool can call this concurrently.
        if self._ground is None:
            from windfall.dem import ReloadableGround  # heavy deps stay lazy
            self._ground = ReloadableGround(self.cfg.dem)
        return self._ground

    def _ensemble_cfg(self) -> Config:
        """A config copy with the ensemble wind spread widened for long-lead
        forecasts (``outlook.wind_sigma_scale``); the shared live Config is
        never mutated."""
        scale = self.cfg.outlook.wind_sigma_scale
        if scale == 1.0:
            return self.cfg
        cfg = copy.deepcopy(self.cfg)
        cfg.ensemble.wind_sigma_extrapolated_mps *= scale
        cfg.ensemble.wind_bias_sigma_mps *= scale
        return cfg

    def _near_sites(self, subs: list[Subscriber]) -> list[LaunchSite]:
        api = self._api_sites()
        local = local_sites_from_store(self.store, self._ground_fn())
        merged = merge_sites(api, local)
        return filter_sites_near(merged, subs, self.cfg.outlook.site_margin_km)

    def _api_sites(self) -> list[LaunchSite]:
        cached = self._sites_cache
        if cached is not None and time.monotonic() - cached[0] < self._SITES_TTL_S:
            return cached[1]
        try:
            raw = self.sites_fetch_fn()
            sites = parse_sites(raw)
        except Exception:  # noqa: BLE001 - registry down != outlook down
            log.exception("outlook: sites fetch failed%s",
                          "; using cached registry" if cached else
                          "; continuing with learned sites only")
            return cached[1] if cached else []
        log.info("outlook: %d site(s) in the SondeHub registry", len(sites))
        self._sites_cache = (time.monotonic(), sites)
        return sites
