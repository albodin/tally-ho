"""GFS fallback wind source.

Used when a flight is first seen mid-descent (no ascent profile) or for a
pre-burst estimate. There is **no external predictor binary** - GFS is just an
alternate way to fill the *same* binned ``(u, v)(alt)`` / ``rho(alt)`` profile
the measured path produces, then the **identical** descent integrator runs.

Beyond the column fallback, the source exposes a full **4-D wind field**
(:meth:`GFSWindSource.wind_field`): bilinear in lat/lon, linear in altitude
between isobaric levels, linear in time between the two forecast valid hours
bracketing the prediction. The integrator queries it at its *current* position
every step, so a trajectory drifting 100 km samples the winds where it actually
is - not a frozen column at the release point.

Layers:
* pure, testable helpers (``parse_grib_path``, ``select_bracketing``,
  :class:`WindCube`, ``build_profile_from_levels``, ``estimate_burst_alt``,
  ``pressure_to_altitude``);
* :class:`StaticGFSSource` - a fixed profile for tests/demos;
* :class:`HerbieGFSSource` - reads downloaded GRIB regions via cfgrib/xarray
  (lazy import). The GRIB is fetched by the ``gfs-downloader`` cron.
"""

from __future__ import annotations

import bisect
import copy
import logging
import math
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from . import mmstore
from .atmosphere import G0, P0_PA, R_D, T0_K, isa_density
from .config import Config
from .geo import BBox, normalize_lon
from .predictor import GFSWindSource
from .profile import FlightProfile

log = logging.getLogger(__name__)

# Herbie archives to consult, in order: NOAA's NODD cloud mirrors only. They
# publish the .idx sidecar our level-subset downloads need, serve identical
# files within minutes of each other, and are what NOAA asks automated
# pullers to use. Left out on purpose:
# * nomads - Akamai rate-limits it per IP and answers with a 302 challenge
#   page (no Location, 718-byte body) that ``requests.head`` reports as ok,
#   so Herbie calls the file "found" and the subset download then fails.
#   Observed on ~50% of requests after one outlook pass (2026-08-23).
# * ncar_rda (GFS) / pando (HRRR) - Herbie's last-resort fallbacks, reached
#   whenever an hour isn't published yet. RDA has no index files (a hit would
#   pull the whole ~500 MB GRIB), and on 2026-08-22 it served an expired
#   self-signed cert, which Herbie doesn't catch: every not-yet-published
#   hour became a 60-line SSL traceback.
HERBIE_SOURCES = ["aws", "google", "azure"]

# Typical burst altitudes by sonde type (m), for pre-burst estimates until the
# receiver has its own per-site history. RS41 / DFM sit at the medians seen
# on real flights; the old 35 / 33 km put a new install's every pre-burst
# estimate several km long.
_TYPE_BURST_ALT = {
    "RS41": 32_000.0,
    "RS92": 33_000.0,
    "DFM": 32_000.0,
    "M10": 30_000.0,
    "M20": 30_000.0,
    "IMET": 30_000.0,
}
_DEFAULT_BURST_ALT = 30_000.0
# Physical ceiling for a *timer-derived* burst estimate. The telemetry
# ``burst_timer`` is frequently the burst-KILL countdown (e.g. 30600 s, or a
# 65535 sentinel), not time-to-burst - taken at face value it would put burst
# at 100+ km. Estimates above this ceiling mean the timer wasn't time-to-burst;
# fall through to the site/type default instead.
_MAX_BURST_ALT = 38_000.0


@dataclass(slots=True)
class GFSLevel:
    """One GFS isobaric level sample at a point."""

    height_m: float          # geopotential height (≈ geometric) of the level
    u: float                 # eastward wind, m/s
    v: float                 # northward wind, m/s
    pressure_pa: float | None = None
    temp_k: float | None = None


def pressure_to_altitude(pressure_pa: float) -> float:
    """ISA-inverse altitude (m) for a pressure (Pa) - fallback when GFS
    geopotential height is unavailable. Valid through the troposphere/low
    stratosphere covering the sonde regime."""
    lapse = 0.0065
    if pressure_pa >= 22_632.0:   # below ~11 km
        return (T0_K / lapse) * (1.0 - (pressure_pa / P0_PA) ** (R_D * lapse / G0))
    # isothermal layer above the tropopause
    h_trop = 11_000.0
    p_trop = 22_632.0
    t_trop = 216.65
    return h_trop + (R_D * t_trop / G0) * math.log(p_trop / pressure_pa)


def density_at(level: GFSLevel) -> float | None:
    if level.pressure_pa is not None and level.temp_k is not None and level.temp_k > 0:
        return level.pressure_pa / (R_D * level.temp_k)
    return None


def build_profile_from_levels(
    levels: list[GFSLevel], bin_size_m: float = 150.0
) -> FlightProfile:
    """Convert GFS isobaric levels to the binned profile the integrator uses."""
    prof = FlightProfile(bin_size_m=bin_size_m)
    for lv in sorted(levels, key=lambda x: x.height_m):
        rho = density_at(lv)
        if rho is None:
            rho = isa_density(lv.height_m)
        prof.add_sample(lv.height_m, lv.u, lv.v, rho)
    return prof


def estimate_burst_alt(
    *,
    current_alt: float,
    ascent_rate: float | None,
    burst_timer: float | None,
    sonde_type: str | None,
    site_burst_alt: float | None = None,
    cfg: Config | None = None,
) -> float:
    """Estimate burst altitude for a pre-burst prediction.

    Priority: burst_timer + ascent rate → site climatology (the median observed
    burst altitude of past flights launched nearby - same balloon batch, same
    fill, twice daily) → sonde-type default → generic default. Never below the
    current altitude."""
    if burst_timer is not None and burst_timer > 0 and ascent_rate is not None and ascent_rate > 0:
        est = current_alt + ascent_rate * burst_timer
        if est <= _MAX_BURST_ALT:
            return max(est, current_alt + 100.0)
        # implausibly high → the timer was a kill countdown, not time-to-burst
    if site_burst_alt is not None and 5_000.0 < site_burst_alt <= _MAX_BURST_ALT:
        return max(site_burst_alt, current_alt + 100.0)
    if sonde_type:
        for key, alt in _TYPE_BURST_ALT.items():
            if sonde_type.upper().startswith(key):
                return max(alt, current_alt + 100.0)
    return max(_DEFAULT_BURST_ALT, current_alt + 100.0)


# ---- GRIB inventory (pure, filename-based) ---------------------------------

_CYCLE_RE = re.compile(r"\.t(\d{2})z\.")
# GFS subsets carry ``.f003``; HRRR files are ``...wrfprsf03.grib2`` etc.
_FXX_RE = re.compile(r"(?:\.f|wrf(?:prs|sfc|nat)f)(\d{2,3})(?=$|[._])")
_DATE_RE = re.compile(r"(20\d{6})")
# GFS product token, e.g. "pgrb2.0p25" / "pgrb2.0p50"; HRRR names carry none.
_PRODUCT_RE = re.compile(r"pgrb2[a-z]*\.\d+p\d+")


@dataclass(slots=True, frozen=True)
class GribFileInfo:
    """Cycle/forecast-hour identity of one downloaded GRIB file."""

    path: str
    cycle: datetime          # run time, tz-aware UTC
    fxx: int                 # forecast hour
    product: str | None = None   # "pgrb2.0p25" etc.; None when the name has no token

    @property
    def valid_time(self) -> datetime:
        return self.cycle + timedelta(hours=self.fxx)


def parse_grib_path(path) -> GribFileInfo | None:
    """Parse cycle date/hour + forecast hour (+ product token) from a
    Herbie-style GRIB path,
    e.g. ``.../gfs/20260609/subset_ab12__gfs.t06z.pgrb2.0p25.f003``. The date
    usually lives in the parent directory name; the *last* date-looking token in
    the path is the one nearest the file. Returns None if it doesn't parse."""
    s = str(path)
    name = Path(s).name
    m_cyc = _CYCLE_RE.search(name)
    m_fxx = _FXX_RE.search(name)
    dates = _DATE_RE.findall(s)
    if not (m_cyc and m_fxx and dates):
        return None
    try:
        day = datetime.strptime(dates[-1], "%Y%m%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    m_prod = _PRODUCT_RE.search(name)
    return GribFileInfo(path=s, cycle=day + timedelta(hours=int(m_cyc.group(1))),
                        fxx=int(m_fxx.group(1)),
                        product=m_prod.group(0) if m_prod else None)


def select_bracketing(
    infos: list[GribFileInfo], when: datetime,
    min_age_hours: float = 0.0,
) -> tuple[GribFileInfo, GribFileInfo] | None:
    """Pick the two files whose valid times bracket ``when``, from the *newest
    cycle that can bracket it*. The newest run is the best forecast, and mixing
    cycles would interpolate between inconsistent model states - but a cycle
    only counts once its files actually surround ``when``: while a new cycle is
    still downloading (or only partly published) its hours arrive out of
    order, and taking it on sight meant flying a prediction on winds clamped
    hours off, or lerped across a multi-hour hole, when the previous cycle had
    the right pair sitting complete. When no cycle brackets ``when`` the newest
    one is used with ``when`` clamped to its ends, as before.

    Cycles *run after* ``when`` are refused outright - None when nothing else
    exists, never a future cycle. Live this never triggers (runs are always in
    the past), but a backtest cache may hold cycles newer than the flight, and
    serving one silently would be lookahead bias - a forecast that did not
    exist when the sonde flew, biasing the score it was meant to measure.
    ``min_age_hours`` models *publication latency* the same way: a 12Z GFS
    cycle isn't on the open-data bucket until ~15:45Z, so a backtest of a 13Z
    flight must not use it even though the run time itself is in the past.
    Live this is a no-op too - the cache only ever holds cycles that were
    already published."""
    if not infos:
        return None
    cutoff = when - timedelta(hours=min_age_hours)
    past = sorted({i.cycle for i in infos if i.cycle <= cutoff}, reverse=True)
    if not past:
        log.warning(
            "no GRIB cycle published by %s (publication latency %.1f h) - "
            "refusing the %d future cycle(s) in the cache rather than look ahead",
            when.isoformat(), min_age_hours, len({i.cycle for i in infos}))
        return None
    max_gap = _bracket_gap_limit(infos)
    newest: list[GribFileInfo] | None = None
    for cycle in past:
        cands = sorted((i for i in infos if i.cycle == cycle), key=lambda i: i.fxx)
        if newest is None:
            newest = cands
        before = [i for i in cands if i.valid_time <= when]
        after = [i for i in cands if i.valid_time >= when]
        if before and after and (
                max_gap is None
                or after[0].valid_time - before[-1].valid_time <= max_gap):
            return (before[-1], after[0])
    # nothing brackets ``when``: the newest cycle, clamped to its ends
    cands = newest
    before = [i for i in cands if i.valid_time <= when]
    after = [i for i in cands if i.valid_time >= when]
    lo = before[-1] if before else cands[0]
    hi = after[0] if after else cands[-1]
    if not after and when - hi.valid_time > _STALE_GRACE:
        _warn_stale(cands[0].cycle, hi.valid_time, when)
    return (lo, hi)


def _bracket_gap_limit(infos: list[GribFileInfo]) -> timedelta | None:
    """The widest gap between two files that still counts as a clean bracket:
    twice the cache's own forecast step (the smallest spacing between
    consecutive hours of any cycle - 1 h live, 3 h for the outlook's extended
    files). A wider gap is a hole in a cycle that is still arriving. None when
    the cache has no two hours of one cycle to measure a step from."""
    by_cycle: dict[datetime, set[int]] = {}
    for i in infos:
        by_cycle.setdefault(i.cycle, set()).add(i.fxx)
    step: int | None = None
    for hours in by_cycle.values():
        fx = sorted(hours)
        for a, b in zip(fx, fx[1:]):
            if step is None or b - a < step:
                step = b - a
    return timedelta(hours=2 * step) if step else None


# Past the newest cycle's last forecast hour select_bracketing clamps (winds
# held constant) - right for a few minutes of overrun, silently wrong once the
# downloader has been failing for hours. Warn once per cycle beyond this.
_STALE_GRACE = timedelta(hours=1)
_stale_warned: set[datetime] = set()


def _warn_stale(cycle: datetime, horizon: datetime, when: datetime) -> None:
    if cycle in _stale_warned:
        return
    if len(_stale_warned) > 256:      # bounded: cycles only ever move forward
        _stale_warned.clear()
    _stale_warned.add(cycle)
    log.warning(
        "newest GRIB cycle %s only covers to %s, %.1f h before %s - winds held "
        "constant past its last forecast hour (are downloads failing?)",
        cycle.isoformat(), horizon.isoformat(),
        (when - horizon).total_seconds() / 3600.0, when.isoformat())


def cycle_coverage(infos: list[GribFileInfo]) -> tuple[datetime, datetime] | None:
    """``(cycle, max valid_time)`` of the newest cycle in the inventory, or
    None when it is empty. Callers planning predictions at future times must
    check this: :func:`select_bracketing` *clamps* past the last forecast hour
    (winds held constant) rather than erroring, so a query beyond the horizon
    would silently use stale winds."""
    if not infos:
        return None
    cycle = max(i.cycle for i in infos)
    return (cycle, max(i.valid_time for i in infos if i.cycle == cycle))


# ---- 4-D wind field (pure numpy interpolation, testable offline) -----------

def window_indices(
    lats: np.ndarray, lons: np.ndarray, lat: float, lon: float, half_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Indices of the ``±half_deg`` window around (lat, lon) on a regular
    lat/lon grid, plus the window's longitude axis in a convention
    :meth:`WindCube._qlon` resolves correctly.

    GFS files are global (download subsets *levels*, not area): a full cube is
    ~1 GB of float arrays, the windowed one a few MB. Longitudes are matched on
    the circle, so a window crossing the grid's 0/360 seam comes back as a
    non-contiguous index set ordered west→east with an unwrapped, ascending
    axis. None when the window misses the grid entirely (regional file)."""
    lat_idx = np.where(np.abs(lats - lat) <= half_deg)[0]
    qlon = lon % 360.0
    start = qlon - half_deg
    offset = (lons - start) % 360.0
    lon_idx = np.where(offset <= 2.0 * half_deg)[0]
    if lat_idx.size == 0 or lon_idx.size == 0:
        return None
    order = np.argsort(offset[lon_idx])
    lon_idx = lon_idx[order]
    lons_out = start + offset[lon_idx]
    if lons_out[-1] >= 360.0:     # keep east-of-Greenwich windows resolvable
        lons_out = lons_out - 360.0
    return lat_idx, lon_idx, lons_out


def _level_first(a) -> np.ndarray:
    """Coerce a (lat, lon) grid to (1, lat, lon) - the level axis leads."""
    a = np.asarray(a, dtype=float)
    return a[None] if a.ndim == 2 else a


def _axis_pos(axis: np.ndarray, x: float) -> tuple[int, int, float]:
    """Bracketing indices + fractional weight along a sorted-ascending axis,
    clamped at the ends."""
    if x <= axis[0] or axis.size == 1:
        return 0, 0, 0.0
    if x >= axis[-1]:
        n = axis.size - 1
        return n, n, 0.0
    j = int(np.searchsorted(axis, x))
    j0 = j - 1
    return j0, j, float((x - axis[j0]) / (axis[j] - axis[j0]))


@dataclass(slots=True)
class WindCube:
    """One forecast hour's (level, lat, lon) grids, ready for interpolation.

    ``wind_at`` is bilinear in the horizontal and linear in altitude along each
    corner column's own geopotential heights - the correct order (interpolate
    vertically per column first, then blend horizontally), since level heights
    vary across the grid."""

    valid_time: datetime
    lats: np.ndarray         # (nlat,) ascending
    lons: np.ndarray         # (nlon,) ascending, in the grid's own convention
    heights: np.ndarray      # (nlev, nlat, nlon) metres, level axis ascending
    u: np.ndarray            # (nlev, nlat, nlon)
    v: np.ndarray
    temp_k: np.ndarray | None = None
    pressure_pa: np.ndarray | None = None    # (nlev,)
    # Projected-grid support (HRRR's Lambert-conformal 3 km grid): when set,
    # ``lats``/``lons`` hold the grid's regular y/x axes in METRES and ``proj``
    # maps (lat_deg, lon_deg) -> (y_m, x_m). All interpolation logic is shared.
    proj: Callable[[float, float], "tuple[float, float]"] | None = None
    # Arrays are memory-mapped from a cube-store sidecar: file-backed pages
    # shared by every process and reclaimable by the kernel, so the cache
    # weighs them at zero against its memory budget (see _CubeCache).
    mmapped: bool = False

    @classmethod
    def from_grid(cls, *, valid_time, lats, lons, heights, u, v,
                  temp_k=None, pressure_pa=None, proj=None) -> "WindCube":
        """Normalise raw GRIB arrays: latitudes are usually stored descending,
        levels by descending pressure; sort everything ascending."""
        lats = np.asarray(lats, dtype=float)
        lons = np.asarray(lons, dtype=float)
        heights = _level_first(heights)
        u = _level_first(u)
        v = _level_first(v)
        if temp_k is not None:
            temp_k = _level_first(temp_k)
        if pressure_pa is not None:
            pressure_pa = np.atleast_1d(np.asarray(pressure_pa, dtype=float))
        if lats.size > 1 and lats[0] > lats[-1]:
            lats = lats[::-1].copy()
            heights = heights[:, ::-1]
            u, v = u[:, ::-1], v[:, ::-1]
            temp_k = temp_k[:, ::-1] if temp_k is not None else None
        if lons.size > 1 and lons[0] > lons[-1]:
            lons = lons[::-1].copy()
            heights = heights[:, :, ::-1]
            u, v = u[:, :, ::-1], v[:, :, ::-1]
            temp_k = temp_k[:, :, ::-1] if temp_k is not None else None
        order = np.argsort(np.nanmean(heights.reshape(heights.shape[0], -1), axis=1))
        if not np.array_equal(order, np.arange(order.size)):
            # fancy indexing copies every array - skipped when already sorted
            # (assemble_cube pre-sorts, so the decode peak holds one cube less)
            heights, u, v = heights[order], u[order], v[order]
            temp_k = temp_k[order] if temp_k is not None else None
            pressure_pa = pressure_pa[order] if pressure_pa is not None else None
        return cls(valid_time=valid_time, lats=lats, lons=lons,
                   heights=np.ascontiguousarray(heights),
                   u=np.ascontiguousarray(u), v=np.ascontiguousarray(v),
                   temp_k=np.ascontiguousarray(temp_k) if temp_k is not None else None,
                   pressure_pa=pressure_pa, proj=proj)

    def _qlon(self, lon: float) -> float:
        # GFS native grids run 0..360; regional subsets keep that convention
        return lon % 360.0 if self.lons[-1] > 180.0 else normalize_lon(lon)

    def _corners(self, lat: float, lon: float):
        if self.proj is not None:
            y, x = self.proj(lat, lon)
            i0, i1, wy = _axis_pos(self.lats, y)
            j0, j1, wx = _axis_pos(self.lons, x)
        else:
            i0, i1, wy = _axis_pos(self.lats, lat)
            j0, j1, wx = _axis_pos(self.lons, self._qlon(lon))
        return (
            (i0, j0, (1.0 - wy) * (1.0 - wx)),
            (i0, j1, (1.0 - wy) * wx),
            (i1, j0, wy * (1.0 - wx)),
            (i1, j1, wy * wx),
        )

    def wind_at(self, lat: float, lon: float, alt: float) -> tuple[float, float]:
        out_u = 0.0
        out_v = 0.0
        for i, j, w in self._corners(lat, lon):
            if w <= 0.0:
                continue
            h = self.heights[:, i, j]
            out_u += w * float(np.interp(alt, h, self.u[:, i, j]))
            out_v += w * float(np.interp(alt, h, self.v[:, i, j]))
        return (out_u, out_v)

    def column_arrays(self, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Horizontally-blended ``(heights, u, v)`` level arrays at a point -
        the fast path behind the column cache (one vector op per corner)."""
        nlev = self.heights.shape[0]
        h = np.zeros(nlev)
        uu = np.zeros(nlev)
        vv = np.zeros(nlev)
        for i, j, w in self._corners(lat, lon):
            if w <= 0.0:
                continue
            h += w * self.heights[:, i, j]
            uu += w * self.u[:, i, j]
            vv += w * self.v[:, i, j]
        return h, uu, vv

    @property
    def nbytes(self) -> int:
        """Resident size of the decoded grids - what the cube cache budgets."""
        n = self.heights.nbytes + self.u.nbytes + self.v.nbytes
        if self.temp_k is not None:
            n += self.temp_k.nbytes
        return n

    def column(self, lat: float, lon: float) -> list[GFSLevel]:
        """The horizontally-interpolated level column at a point."""
        nlev = self.heights.shape[0]
        h = np.zeros(nlev)
        uu = np.zeros(nlev)
        vv = np.zeros(nlev)
        tt = np.zeros(nlev) if self.temp_k is not None else None
        for i, j, w in self._corners(lat, lon):
            if w <= 0.0:
                continue
            h += w * self.heights[:, i, j]
            uu += w * self.u[:, i, j]
            vv += w * self.v[:, i, j]
            if tt is not None:
                tt += w * self.temp_k[:, i, j]
        return [
            GFSLevel(
                height_m=float(h[k]), u=float(uu[k]), v=float(vv[k]),
                pressure_pa=float(self.pressure_pa[k]) if self.pressure_pa is not None else None,
                temp_k=float(tt[k]) if tt is not None else None,
            )
            for k in range(nlev)
        ]


@dataclass(slots=True)
class VarGrid:
    """One GRIB variable's (level, lat, lon) grids, as read per-shortName."""

    lats: np.ndarray
    lons: np.ndarray
    levels_hpa: np.ndarray   # (nlev,)
    vals: np.ndarray         # (nlev, nlat, nlon)

    def by_level(self) -> dict[float, np.ndarray]:
        # round to kill float jitter between messages of the same file
        return {round(float(l), 3): self.vals[k] for k, l in enumerate(self.levels_hpa)}


def assemble_cube(
    valid_time: datetime,
    u: VarGrid | None,
    v: VarGrid | None,
    gh: VarGrid | None = None,
    t: VarGrid | None = None,
    proj=None,
) -> WindCube | None:
    """Build a :class:`WindCube` from independently-read variable grids.

    GFS pgrb2 carries HGT/TMP on more isobaric levels than UGRD/VGRD, so the
    variables cannot be read through one cfgrib filter (the winds get dropped as
    conflicting). Instead each variable is read alone and joined here on the
    levels that have *both* wind components; heights/temperature come from
    gh/t where those levels exist, ISA-inverse heights otherwise. Temperature is
    attached only when it covers every wind level (partial columns would bias
    the density profile).
    """
    if u is None or v is None:
        return None
    v_by = v.by_level()
    gh_by = gh.by_level() if gh is not None else {}
    t_by = t.by_level() if t is not None else {}
    common = [
        (k, round(float(lvl), 3)) for k, lvl in enumerate(u.levels_hpa)
        if round(float(lvl), 3) in v_by
    ]
    if not common:
        return None
    # Write every level straight into its final slot - ascending height,
    # ascending lat/lon axes - so WindCube.from_grid finds the arrays already
    # normalised and keeps them instead of fancy-index copying all four. At
    # 0.25° global that copy was a whole extra cube (~1 GB) alive at the decode
    # peak. Same values in the same places as sorting afterwards: the level
    # order is the same mean-height argsort from_grid would compute.
    lat_sl = (slice(None, None, -1) if u.lats.size > 1 and u.lats[0] > u.lats[-1]
              else slice(None))
    lon_sl = (slice(None, None, -1) if u.lons.size > 1 and u.lons[0] > u.lons[-1]
              else slice(None))

    def mean_height(lvl: float) -> float:
        if lvl in gh_by:
            return float(np.nanmean(gh_by[lvl]))
        return pressure_to_altitude(lvl * 100.0)

    order = np.argsort(np.array([mean_height(lvl) for _, lvl in common]))
    common = [common[i] for i in order]
    nlat, nlon = u.vals.shape[1], u.vals.shape[2]
    heights = np.empty((len(common), nlat, nlon), dtype=float)
    uu = np.empty_like(heights)
    vv = np.empty_like(heights)
    temps = np.empty_like(heights)
    have_all_temps = bool(t_by)
    pressures = np.empty(len(common), dtype=float)
    for i, (k, lvl) in enumerate(common):
        pressures[i] = lvl * 100.0
        uu[i] = u.vals[k][lat_sl, lon_sl]
        vv[i] = v_by[lvl][lat_sl, lon_sl]
        if lvl in gh_by:
            heights[i] = gh_by[lvl][lat_sl, lon_sl]
        else:
            heights[i].fill(pressure_to_altitude(lvl * 100.0))
        if lvl in t_by:
            temps[i] = t_by[lvl][lat_sl, lon_sl]
        else:
            have_all_temps = False
    if not have_all_temps:
        del temps        # don't hold a dead cube-sized array through from_grid
        temps = None
    return WindCube.from_grid(
        valid_time=valid_time,
        lats=np.asarray(u.lats, dtype=float)[lat_sl].copy(),
        lons=np.asarray(u.lons, dtype=float)[lon_sl].copy(),
        heights=heights, u=uu, v=vv, temp_k=temps,
        pressure_pa=pressures, proj=proj,
    )


def _interp_sorted(x: float, xs: list, ys: list) -> float:
    """Linear interpolation of ``ys`` at ``x`` over ascending ``xs``, clamped at
    the ends. Pure-python scalar path: for one query against a short (~30-level)
    column this is ~3x faster than ``np.interp`` (whose cost here is the
    Python->C call boundary, not the arithmetic) - and this runs twice per
    integrator step, per ensemble member."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, x)
    x0 = xs[i - 1]
    x1 = xs[i]
    if x1 == x0:
        return ys[i - 1]
    t = (x - x0) / (x1 - x0)
    return ys[i - 1] + t * (ys[i] - ys[i - 1])


class CubePairWind:
    """Time-interpolating 4-D wind field between two forecast valid times.

    Callable as ``(lat_deg, lon_deg, alt_m, sim_seconds) -> (u, v)`` with the
    simulation time measured from the anchor ``t0`` (the prediction time) - the
    signature the integrator's ``wind_fn`` hook expects.

    Sampling is column-cached: queries are bucketed to ~5 km / 5 min (far finer
    than the 0.25° grid and hourly steps carrying the data), and each bucket
    pre-blends one ``(heights, u, v)`` column. A per-step call is then a dict
    hit + two ``np.interp`` - without this, every integrator step costs 16
    corner interpolations and an ensemble refresh stalls the ingest thread."""

    _Q_INV_DEG = 20.0        # 1/20° ≈ 5 km buckets
    _Q_SECONDS = 300.0
    _CACHE_MAX = 4096

    def __init__(self, a: WindCube, b: WindCube, t0: datetime):
        if b.valid_time < a.valid_time:
            a, b = b, a
        self.a = a
        self.b = b
        self._t0 = t0.timestamp()
        self._ta = a.valid_time.timestamp()
        span = b.valid_time.timestamp() - self._ta
        self._span = span if span > 0 else None
        self._cols: dict[tuple, tuple[list, list, list]] = {}
        self._cols_c: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def _w(self, sim_t: float) -> float:
        if self._span is None:
            return 0.0
        return min(1.0, max(0.0, (self._t0 + sim_t - self._ta) / self._span))

    def _column(self, lat: float, lon: float, sim_t: float):
        key = (round(lat * self._Q_INV_DEG), round(lon * self._Q_INV_DEG),
               int((self._t0 + sim_t) // self._Q_SECONDS))
        col = self._cols.get(key)
        if col is None:
            ha, ua, va = self.a.column_arrays(lat, lon)
            w = self._w(sim_t)
            if w <= 0.0:
                arrs = (ha, ua, va)
            else:
                hb, ub, vb = self.b.column_arrays(lat, lon)
                if hb.shape != ha.shape:
                    arrs = (hb, ub, vb) if w >= 0.5 else (ha, ua, va)
                else:
                    arrs = (ha + w * (hb - ha), ua + w * (ub - ua), va + w * (vb - va))
            # Store the blended column as python lists: the per-step query is a
            # scalar bisect+lerp (_interp_sorted), far cheaper than np.interp's
            # call overhead. The one-time tolist() amortises over the bucket's hits.
            col = (arrs[0].tolist(), arrs[1].tolist(), arrs[2].tolist())
            # FIFO-evict rather than clear(): a full clear mid-integration makes
            # every subsequent step a 16-corner recompute at once
            while len(self._cols) >= self._CACHE_MAX:
                self._cols.pop(next(iter(self._cols)))
            self._cols[key] = col
        return col

    def __call__(self, lat: float, lon: float, alt: float, sim_t: float = 0.0):
        h, u, v = self._column(lat, lon, sim_t)
        return (_interp_sorted(alt, h, u), _interp_sorted(alt, h, v))

    def _column_c(self, lat: float, lon: float, sim_t: float):
        """:meth:`_column` as ``(heights, u + jv)`` ndarrays for the batch path:
        one complex np.interp serves both components, and the cached lists
        aren't re-converted on every call."""
        key = (round(lat * self._Q_INV_DEG), round(lon * self._Q_INV_DEG),
               int((self._t0 + sim_t) // self._Q_SECONDS))
        col = self._cols_c.get(key)
        if col is None:
            h, u, v = self._column(lat, lon, sim_t)
            col = (np.asarray(h), np.asarray(u) + 1j * np.asarray(v))
            while len(self._cols_c) >= self._CACHE_MAX:
                self._cols_c.pop(next(iter(self._cols_c)))
            self._cols_c[key] = col
        return col

    def batch_c(self, lats: np.ndarray, lons: np.ndarray, alts: np.ndarray,
                sim_t: float = 0.0, shared: bool = False,
                grounds: np.ndarray | None = None) -> np.ndarray:
        """Vectorised :meth:`__call__` over member arrays, returned as one
        complex ``u + jv`` array. At ensemble sizes the cost is
        numpy call dispatch, not flops - the complex form halves the calls, and
        the blend's batch keeps the pairing through its own arithmetic.

        Default (``shared=False``): groups members by the same ~5 km column
        bucket - few, because ensemble members cluster - computes each column
        once (reusing the scalar cache), and batch-interpolates. Bit-for-bit
        the scalar per-member result: both take the bucket's first-computed
        column and np.interp clamps like ``_interp_sorted``.

        ``shared=True``: sample ONE column at the member centroid and give it
        to every member - a single np.interp instead of one per bucket. An
        approximation: it drops the horizontal wind variation *across the
        member cloud* (~10 km against the 0.25°/~28 km grid), which is far
        smaller than the wind noise a Monte-Carlo ensemble adds on purpose.
        Callers that need per-position exactness keep the default."""
        lats = np.asarray(lats, dtype=float)
        lons = np.asarray(lons, dtype=float)
        alts = np.asarray(alts, dtype=float)
        if shared:
            # np.add.reduce, not .mean(): the mean wrapper's dtype/axis logic is
            # ~5x the reduction itself at member counts
            lat0 = float(np.add.reduce(lats)) / lats.size
            # wrap-aware longitude mean (members can straddle the antimeridian)
            ref = float(lons[0])
            d = (lons - ref + 180.0) % 360.0 - 180.0
            lon0 = normalize_lon(ref + float(np.add.reduce(d)) / d.size)
            h, wc = self._column_c(lat0, lon0, sim_t)
            return np.interp(alts, h, wc)
        n = alts.shape[0]
        out = np.empty(n, dtype=np.complex128)
        klat = np.round(lats * self._Q_INV_DEG).astype(np.int64)
        klon = np.round(lons * self._Q_INV_DEG).astype(np.int64)
        # one integer key per member (klon is bounded well under the multiplier),
        # then group by unique bucket in C - no per-member Python loop
        key = klat * 1_000_003 + klon
        uniq, inv = np.unique(key, return_inverse=True)
        for b in range(uniq.size):
            idx = np.nonzero(inv == b)[0]
            i0 = int(idx[0])
            h, wc = self._column_c(float(lats[i0]), float(lons[i0]), sim_t)
            out[idx] = np.interp(alts[idx], h, wc)
        return out

    def batch(self, lats: np.ndarray, lons: np.ndarray, alts: np.ndarray,
              sim_t: float = 0.0, shared: bool = False,
              grounds: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`batch_c` unpacked to a ``(u, v)`` array pair - the batch wind
        protocol the vectorised ensemble consumes. ``grounds`` is part of that
        protocol (the blend uses it for its AGL floor); a bare model field has
        no floor, so it is accepted and ignored."""
        wc = self.batch_c(lats, lons, alts, sim_t, shared=shared)
        return wc.real, wc.imag

    def column_levels(self, lat: float, lon: float, sim_t: float = 0.0) -> list[GFSLevel]:
        cols_a = self.a.column(lat, lon)
        w = self._w(sim_t)
        if w <= 0.0:
            return cols_a
        cols_b = self.b.column(lat, lon)
        if len(cols_a) != len(cols_b):
            return cols_a if w < 0.5 else cols_b
        out = []
        for la, lb in zip(cols_a, cols_b):
            temp = None
            if la.temp_k is not None and lb.temp_k is not None:
                temp = la.temp_k + w * (lb.temp_k - la.temp_k)
            out.append(GFSLevel(
                height_m=la.height_m + w * (lb.height_m - la.height_m),
                u=la.u + w * (lb.u - la.u),
                v=la.v + w * (lb.v - la.v),
                pressure_pa=la.pressure_pa,
                temp_k=temp,
            ))
        return out


def select_series(
    infos: list[GribFileInfo], when: datetime, min_age_hours: float = 0.0,
    horizon_hours: float = 0.0,
) -> list[GribFileInfo] | None:
    """:func:`select_bracketing`'s pair, extended with the same cycle's later
    forecast hours out to ``when + horizon_hours`` (and one file past it, so
    the horizon itself is bracketed) - the files a prediction made at ``when``
    will fly through. A two-file field holds the wind constant past its second
    valid time; a pre-burst estimate runs two hours beyond that. Stops at the
    first hole in the cycle (hours still downloading). ``horizon_hours <= 0``
    is just the pair."""
    sel = select_bracketing(infos, when, min_age_hours)
    if sel is None:
        return None
    out = [sel[0]] if sel[1].path == sel[0].path else [sel[0], sel[1]]
    if horizon_hours <= 0.0:
        return out
    end = when + timedelta(hours=horizon_hours)
    step = out[-1].valid_time - out[0].valid_time if len(out) == 2 else None
    later = sorted((i for i in infos
                    if i.cycle == out[-1].cycle and i.fxx > out[-1].fxx),
                   key=lambda i: i.fxx)
    for nxt in later:
        if out[-1].valid_time >= end:
            break
        gap = nxt.valid_time - out[-1].valid_time
        if step is not None and gap > 2 * step:
            break                       # a hole: the hours past it aren't usable yet
        out.append(nxt)
        step = step or gap
    return out


class CubeSeriesWind:
    """A 4-D wind field across several forecast valid times: a chain of
    :class:`CubePairWind` segments, each serving the times between its two
    cubes. Same callable / ``batch`` / ``batch_c`` protocol as one pair - a
    drop-in wherever a pair is used, but a prediction that runs hours past
    ``t0`` keeps following the forecast instead of freezing at the second
    file's valid time."""

    def __init__(self, cubes: list[WindCube], t0: datetime):
        cubes = sorted(cubes, key=lambda c: c.valid_time)
        if len(cubes) == 1:
            cubes = [cubes[0], cubes[0]]
        self._pairs = [CubePairWind(a, b, t0) for a, b in zip(cubes, cubes[1:])]
        t0s = t0.timestamp()
        # segment k serves sim times before its second cube's valid time; the
        # last one serves everything after (clamped, like a lone pair)
        self._ends = [p.b.valid_time.timestamp() - t0s for p in self._pairs[:-1]]
        self.a = self._pairs[0].a
        self.b = self._pairs[-1].b

    def _seg(self, sim_t: float) -> CubePairWind:
        return self._pairs[bisect.bisect_right(self._ends, sim_t)]

    def __call__(self, lat: float, lon: float, alt: float, sim_t: float = 0.0):
        return self._seg(sim_t)(lat, lon, alt, sim_t)

    def batch_c(self, lats, lons, alts, sim_t: float = 0.0, shared: bool = False,
                grounds=None) -> np.ndarray:
        return self._seg(sim_t).batch_c(lats, lons, alts, sim_t, shared=shared)

    def batch(self, lats, lons, alts, sim_t: float = 0.0, shared: bool = False,
              grounds=None) -> tuple[np.ndarray, np.ndarray]:
        return self._seg(sim_t).batch(lats, lons, alts, sim_t, shared=shared)

    def column_levels(self, lat: float, lon: float, sim_t: float = 0.0) -> list[GFSLevel]:
        return self._seg(sim_t).column_levels(lat, lon, sim_t)


def series_field(sel: list[GribFileInfo] | None, when: datetime, load):
    """The wind field for :func:`select_series`'s files: a :class:`CubePairWind`
    for the bracketing pair, a :class:`CubeSeriesWind` when later forecast
    hours follow. ``load(info)`` returns a file's cube or None; an unreadable
    bracketing file means no field, an unreadable later one just ends the
    chain there."""
    if not sel:
        return None
    cubes: list[WindCube] = []
    for k, info in enumerate(sel):
        cube = load(info)
        if cube is None:
            if k < 2:
                return None
            break
        cubes.append(cube)
    if len(cubes) <= 2:
        return CubePairWind(cubes[0], cubes[-1], t0=when)
    return CubeSeriesWind(cubes, t0=when)


class StaticGFSSource(GFSWindSource):
    """A fixed profile returned for any location/time - for tests and demos."""

    def __init__(self, profile: FlightProfile):
        self._profile = profile

    def profile_at(self, lat: float, lon: float, when: datetime) -> FlightProfile | None:
        # return a copy so callers can attach a gfs_fill without mutating ours
        return copy.deepcopy(self._profile)

    def wind_filler(self, lat: float, lon: float, when: datetime):
        prof = self._profile
        return lambda alt: prof.wind(alt)

    def wind_field(self, lat: float, lon: float, when: datetime):
        prof = self._profile
        return lambda la, lo, alt, sim_t: prof.wind(alt)


def scan_inventory(path: Path, product: str | None = None) -> list[GribFileInfo]:
    """Cycle/forecast-hour inventory of every GRIB under ``path``, parsed
    from filenames alone (shared by the GFS and HRRR sources). ``product``
    filters to one GFS product token - this is what lets the live 0p25 cache
    and the outlook's coarser extended-horizon files share one directory
    without their cycles mixing."""
    infos: list[GribFileInfo] = []
    try:
        if path.exists():
            for p in path.rglob("*"):
                # skip Herbie .idx sidecars, cube-store internals (the
                # ``<grib>.cube.lock`` file and anything inside ``<grib>.cube/``
                # inherit GRIB-parseable names from the file they shadow), and
                # in-flight downloads staging under ``.staging/`` - those only
                # become visible via promote_staged()'s rename, so a reader
                # can never decode a half-written file
                if (not p.is_file() or p.suffix in (".idx", ".lock")
                        or p.parent.suffix == ".cube"
                        or _STAGING_DIR in p.parts):
                    continue
                info = parse_grib_path(p)
                if info is not None and (product is None or info.product == product):
                    infos.append(info)
    except OSError:
        log.exception("failed to scan GRIB inventory at %s", path)
    return infos


# ---- cube store (decode once, mmap everywhere) -----------------------------

_CUBE_VARS = ("heights", "u", "v", "temp_k")


def cube_store_dir(grib_path: str | Path) -> Path:
    """Sidecar directory holding a GRIB file's decoded cube."""
    return Path(str(grib_path) + ".cube")


def save_cube_store(grib_path: str | Path, cube: WindCube) -> bool:
    """Persist a decoded global cube next to its GRIB, stacked as one float32
    ``fields.npy`` (float32 out-resolves GRIB's own packing, at half the disk
    and page cache). False when the dir isn't writable - caller keeps the
    in-RAM cube."""
    if cube.proj is not None:      # projected grids (HRRR) are never stored
        return False
    fields = [getattr(cube, name) for name in _CUBE_VARS]
    names = [n for n, f in zip(_CUBE_VARS, fields) if f is not None]
    stack = np.stack([np.asarray(f, dtype=np.float32)
                      for f in fields if f is not None])
    meta = {
        "valid_time": cube.valid_time.isoformat(),
        "vars": names,
        "pressure_pa": (None if cube.pressure_pa is None
                        else [float(x) for x in cube.pressure_pa]),
        **mmstore.src_stamp(grib_path),
    }
    return mmstore.save_dir(cube_store_dir(grib_path),
                            {"fields": stack, "lats": cube.lats,
                             "lons": cube.lons}, meta)


def load_cube_store(grib_path: str | Path) -> WindCube | None:
    """The stored cube for a GRIB file, arrays memory-mapped read-only, or
    None when there is no sidecar (or it predates a re-download of the GRIB)."""
    stamp = mmstore.src_stamp(grib_path)
    if not stamp:       # GRIB unreadable/gone - the sidecar can't be trusted
        return None
    loaded = mmstore.load_dir(cube_store_dir(grib_path), expect=stamp)
    if loaded is None:
        return None
    meta, arrays = loaded
    try:
        fields = arrays["fields"]
        by_name = dict(zip(meta["vars"], fields))
        pressure = meta.get("pressure_pa")
        return WindCube(
            valid_time=datetime.fromisoformat(meta["valid_time"]),
            lats=np.array(arrays["lats"], dtype=float),
            lons=np.array(arrays["lons"], dtype=float),
            heights=by_name["heights"], u=by_name["u"], v=by_name["v"],
            temp_k=by_name.get("temp_k"),
            pressure_pa=None if pressure is None else np.asarray(pressure, dtype=float),
            mmapped=True,
        )
    except (KeyError, ValueError):
        return None


_CUBE_TMP_MAX_AGE_S = 3600.0


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return float("inf")       # vanished meanwhile: nothing to prune


def prune_cube_stores(path: Path) -> int:
    """Delete ``*.cube`` sidecars whose GRIB is gone (pruned by another
    product's sweep, or removed by hand). Safe regardless of product scoping:
    a sidecar without its source can never validate its stamp again."""
    n = 0
    try:
        stores = [p for p in path.rglob("*.cube") if p.is_dir()]
        # A save interrupted mid-write (worker killed) leaves its tmp dir; the
        # pid in the name is gone, so nothing else will ever clean it. Only
        # old ones, though: a fresh tmp dir is another process's save in
        # flight right now - deleting it under the writer just wastes its
        # decode (and races its rename). No real save takes anywhere near this.
        cutoff = time.time() - _CUBE_TMP_MAX_AGE_S
        stale_tmp = [p for p in path.rglob("*.cube.tmp*")
                     if p.is_dir() and _mtime(p) < cutoff]
    except OSError:
        return 0
    for tmp in stale_tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    for store in stores:
        if not store.with_name(store.name[:-len(".cube")]).exists():
            shutil.rmtree(store, ignore_errors=True)
            n += 1
    return n


class _CubeCache:
    """Thread-safe (file, window-bucket) -> WindCube cache shared by the
    Herbie sources. The lock guards only the bookkeeping dicts; the GRIB scan
    itself runs *unlocked*, deduplicated per key by an in-flight event - so
    concurrent misses on the same key pay the multi-second cfgrib scan once,
    while misses on different files/buckets scan in parallel. (One lock held
    across the whole load convoyed the outlook's launch pool - and every live
    prediction queued behind it - into a single serial loader, 2026-07-20.)

    Hosts set ``_CUBE_TTL_S`` (lease-by-use lifetime: every hit re-stamps its
    cube; a cube nothing touched for the TTL unloads), ``_CUBE_CACHE_MAX`` (OOM
    backstop, LRU-evicted) and ``_ABSENT_MAX``, override
    ``_cube_budget_bytes()`` to bound the resident set by memory rather than by
    count, and call ``_init_cube_cache()`` from ``__init__``. ``_CUBE_HOLD_S``
    protects the actively-sampled working set from budget trims (see
    ``_evict``)."""

    _CUBE_HOLD_S = 120.0
    _ABSENT_RETRY_S = 600.0

    def _cube_budget_bytes(self) -> float:
        """Bytes of decoded cube to keep resident. Hosts override from config;
        unbounded here so the count cap alone applies."""
        return float("inf")

    def _cube_hard_limit_bytes(self) -> float:
        """Ceiling the resident set never exceeds, active working set or not
        (``_CUBE_HOLD_S`` exempts cubes in use from the ordinary budget).
        Unbounded by default - GFS shares one global cube per file, so its
        working set is a handful of cubes. Hosts whose cubes are keyed per
        flight area (HRRR windows) set it: dozens of simultaneous flights each
        holding their own pair would otherwise all count as "in use"."""
        return float("inf")

    def _init_cube_cache(self) -> None:
        self._cubes: dict[tuple, WindCube] = {}
        self._used_at: dict[tuple, float] = {}   # key -> monotonic last touch
        self._cube_bytes = 0                     # resident total, for the budget
        # Buckets that yielded no cube (window off-grid, unreadable file):
        # kept out of _cubes so real cubes never get evicted to re-discover a
        # known-empty bucket with another full-file scan. Critical for HRRR:
        # a flight outside the CONUS grid would otherwise re-scan gigabyte
        # files on every prediction.
        # key -> None (permanent: the file has nothing usable) or a monotonic
        # retry-at time (the load raised - see _cached_cube)
        self._absent: dict[tuple, float | None] = {}
        self._loading: dict[tuple, threading.Event] = {}
        self._cube_lock = threading.Lock()

    def _cached_cube(self, key: tuple, load) -> WindCube | None:
        """The cube for ``key``, loading it via ``load()`` (a no-arg callable
        returning WindCube | None) on a miss."""
        while True:
            with self._cube_lock:
                if key in self._absent:
                    retry_at = self._absent[key]
                    if retry_at is None or time.monotonic() < retry_at:
                        return None
                    del self._absent[key]        # transient mark lapsed: retry
                cube = self._cubes.pop(key, None)
                if cube is not None:
                    self._cubes[key] = cube   # LRU: a hit refreshes recency...
                    self._used_at[key] = time.monotonic()  # ...and renews the lease
                    return cube
                ev = self._loading.get(key)
                if ev is None:
                    self._loading[key] = ev = threading.Event()
                    break                     # this thread is the loader
            # Another thread is scanning this key: wait it out, then re-check
            # the cache. Normally that's a hit; if the load failed (absent) or
            # the cube was already evicted, the loop resolves it afresh.
            ev.wait()
        cube = None
        transient = True     # until load() returns: an exception is transient
        try:
            cube = load()
            transient = False
        except Exception:
            # A load that *raised* (I/O error, MemoryError, a lock failure) is
            # no verdict on the file: mark it absent only for a while, so one
            # bad moment doesn't cost that forecast hour its model winds for
            # the file's whole lifetime. A None return is the deterministic
            # "nothing usable here" and stays remembered.
            log.exception("loading wind cube %s failed; retrying in %.0f s",
                          key[0], self._ABSENT_RETRY_S)
        finally:
            with self._cube_lock:
                if cube is None:
                    self._mark_absent(key, transient=transient)
                else:
                    self._evict()
                    self._cubes[key] = cube
                    self._used_at[key] = time.monotonic()
                    self._cube_bytes += self._weight(cube)
                del self._loading[key]
                ev.set()
        return cube

    @staticmethod
    def _weight(cube: WindCube) -> int:
        """What a cube costs against the memory budget: its arrays for an
        in-RAM cube, nothing for a memory-mapped one - mapped pages are shared
        page cache the kernel reclaims under pressure, not anonymous memory
        this process is holding. The count backstop still bounds mapped cubes.
        getattr: hosts cache duck-typed cubes (HRRR's projected ones, test
        fakes), which are never mapped."""
        return 0 if getattr(cube, "mmapped", False) else cube.nbytes

    def _drop(self, key: tuple) -> None:
        """Unload one cube (call under _cube_lock)."""
        cube = self._cubes.pop(key, None)
        if cube is not None:
            self._cube_bytes -= self._weight(cube)
        self._used_at.pop(key, None)

    def _evict(self) -> None:
        """Unload cubes whose lease lapsed - untouched for _CUBE_TTL_S because
        their flights are over or their cycle was superseded - then trim to the
        memory budget and the count backstop, least-recently-used first. Called
        just before an insert, under _cube_lock, so the resident set can exceed
        the budget by the one cube about to land.

        Cubes touched within _CUBE_HOLD_S are never trimmed, budget
        notwithstanding: they are the pair the predictions are sampling *right
        now*, and dropping one buys no memory - the very next access re-decodes
        it (with its multi-GB transient) and evicts its partner in turn.
        Observed live once a level-rich 0.25° cube outgrew the budget on its
        own: four full GRIB decodes per prediction, ~40-110 s each, forever.
        The budget bounds what sits *idle*; the active working set is the
        floor below which trimming is self-defeating."""
        now = time.monotonic()
        for k in [k for k, t in self._used_at.items() if now - t > self._CUBE_TTL_S]:
            self._drop(k)
        budget = self._cube_budget_bytes()
        while self._cubes and (len(self._cubes) >= self._CUBE_CACHE_MAX
                               or self._cube_bytes > budget):
            victim = next((k for k in self._cubes
                           if now - self._used_at[k] >= self._CUBE_HOLD_S), None)
            if victim is None:      # everything left is in active use
                break
            self._drop(victim)
        hard = self._cube_hard_limit_bytes()
        while self._cubes and self._cube_bytes > hard:
            self._drop(next(iter(self._cubes)))   # LRU, hold notwithstanding

    def _mark_absent(self, key: tuple, transient: bool = False) -> None:
        """Remember a bucket that produced no cube (call under _cube_lock).
        New download cycles bring new file paths, so a mark never blocks a
        fresh cycle - it only stops re-scanning a file known to be empty. A
        ``transient`` mark (the load raised) lapses after _ABSENT_RETRY_S."""
        while len(self._absent) >= self._ABSENT_MAX:
            self._absent.pop(next(iter(self._absent)))
        self._absent[key] = (time.monotonic() + self._ABSENT_RETRY_S
                             if transient else None)


class HerbieGFSSource(_CubeCache, GFSWindSource):
    """Read downloaded GFS GRIB and serve the 4-D interpolating wind field.

    The ``gfs-downloader`` cron writes one cycle's files into ``path`` - level-subset but spatially *global* (GRIB byte ranges are
    per-message). The inventory is scanned from *filenames* (cycle + forecast
    hour), the two files bracketing the prediction time are decoded into
    :class:`WindCube`s - by default one whole-grid cube per file, shared by
    every flight and launch site (``gfs.global_cubes``), or windowed
    ``±gfs.window_deg`` around a single flight where memory is tighter than
    CPU. With ``gfs.cube_store`` (default) a decoded cube is written once as a
    ``.cube`` sidecar next to the GRIB and memory-mapped by every process that
    wants it - one decode and one physical copy machine-wide, with concurrent
    misses queueing on a file lock; ``gfs.cube_cache_mb`` bounds whatever
    still lands in RAM (store off, or an unwritable cache dir). All sampling
    interpolates - never nearest-file / nearest-gridpoint. Requires
    cfgrib/xarray (lazy import); degrades to None if unavailable so the
    predictor falls back to measured winds only."""

    _INVENTORY_TTL_S = 60.0
    # Cube cache tuning (semantics in _CubeCache): lease-by-use holds exactly
    # the areas being predicted, sized by the fleet, not by a guess. A fixed
    # FIFO cap of 6 thrashed here: 16 spread flights re-paid the multi-second
    # GRIB scan on nearly every prediction (2026-07-18). Since global cubes
    # (2026-07-20) the real bound is gfs.cube_cache_mb - one key per file, so
    # the count cap only has to outnumber a cycle's forecast hours.
    _CUBE_TTL_S = 900.0
    _CUBE_CACHE_MAX = 256
    _ABSENT_MAX = 4096       # (file, bucket) marks are just dict keys

    def __init__(self, cfg: Config, path: str | Path | None = None,
                 product: str | None = None):
        self.cfg = cfg
        self.path = Path(path if path is not None else cfg.gfs.path)
        # Filter the inventory to one product token so two sources (the live
        # 0p25 and the outlook's 0p50) can share a cache dir without a cycle
        # blending files of different grids. None = accept everything.
        self.product = product
        # Shared by the host's prediction pool and the outlook's launch pool:
        # see _CubeCache for the per-key load dedup. The inventory gets its
        # own lock so a cheap filename scan is never queued behind cube
        # bookkeeping.
        self._init_cube_cache()
        self._inv: list[GribFileInfo] = []
        self._inv_at: float | None = None
        self._inv_lock = threading.Lock()

    # ---- public API --------------------------------------------------------
    def profile_at(self, lat: float, lon: float, when: datetime) -> FlightProfile | None:  # pragma: no cover - needs GRIB
        pair = self._pair(when, lat, lon)
        if pair is None:
            return None
        levels = pair.column_levels(lat, lon, 0.0)
        if not levels:
            return None
        return build_profile_from_levels(levels, self.cfg.profile.bin_size_m)

    def wind_field(self, lat: float, lon: float, when: datetime):  # pragma: no cover - needs GRIB
        return self._pair(when, lat, lon)

    def coverage(self) -> tuple[datetime, datetime] | None:
        """``(cycle, max valid_time)`` of the newest cached cycle (see
        :func:`cycle_coverage`)."""
        return cycle_coverage(self._inventory())

    def outlook_field(self, lat: float, lon: float, t0: datetime,
                      select_at: datetime):  # pragma: no cover - needs GRIB
        """4-D field anchored at ``t0`` but built from the forecast-hour pair
        bracketing ``select_at``. With 3-hourly extended files a whole ~3 h
        flight rides one pair; selecting at mid-flight instead of launch keeps
        the clamped ends of the blend near the flight rather than hours away."""
        sel = select_bracketing(self._inventory(), select_at,
                                self.cfg.gfs.publication_latency_hours)
        if sel is None:
            return None
        a = self._cube(sel[0], lat, lon)
        b = a if sel[1].path == sel[0].path else self._cube(sel[1], lat, lon)
        if a is None or b is None:
            return None
        return CubePairWind(a, b, t0=t0)

    def wind_filler(self, lat: float, lon: float, when: datetime):  # pragma: no cover - needs GRIB
        # Lazy: edge-fill is rarely hit on the measured path, so don't read GRIB
        # until wind() actually queries outside the sampled range.
        holder: dict[str, CubePairWind | None] = {}

        def fill(alt: float):
            if "p" not in holder:
                holder["p"] = self._pair(when, lat, lon)
            pair = holder["p"]
            if pair is None:
                return None
            return pair(lat, lon, alt, 0.0)

        return fill

    # ---- internals ----------------------------------------------------------
    def _inventory(self) -> list[GribFileInfo]:
        with self._inv_lock:
            now = time.monotonic()
            if self._inv_at is not None and now - self._inv_at < self._INVENTORY_TTL_S:
                return self._inv
            self._inv = scan_inventory(self.path, self.product)
            self._inv_at = now
            return self._inv

    def _pair(self, when: datetime, lat: float, lon: float):  # pragma: no cover - needs GRIB
        sel = select_series(self._inventory(), when,
                            self.cfg.gfs.publication_latency_hours,
                            self.cfg.gfs.lookahead_hours)
        return series_field(sel, when, lambda info: self._cube(info, lat, lon))

    def _cube_budget_bytes(self) -> float:
        return max(0.0, self.cfg.gfs.cube_cache_mb) * 1e6

    def _cube(self, info: GribFileInfo, lat: float, lon: float) -> WindCube | None:
        # With global_cubes the whole grid is decoded once per file and every
        # flight and launch site shares it - decoding costs the same either
        # way (cfgrib scans all message headers regardless of the window), so
        # a per-bucket key just re-pays it for every site more than ~1° from
        # the last. Windowed mode keeps the old key for memory-tight hosts;
        # either way the resident set is bounded by gfs.cube_cache_mb.
        key = ((info.path,) if self.cfg.gfs.global_cubes
               else (info.path, round(lat), round(lon)))
        return self._cached_cube(key, lambda: self._load_cube(info, lat, lon))

    def _load_cube(self, info: GribFileInfo, lat: float,
                   lon: float) -> WindCube | None:  # pragma: no cover - needs GRIB
        """One cube for a GRIB file: the cube-store sidecar memory-mapped when
        one exists (or can be written), else decoded straight to RAM. Runs
        outside the cache lock (see _CubeCache), so distinct files load
        concurrently."""
        if not (self.cfg.gfs.global_cubes and self.cfg.gfs.cube_store):
            return self._decode_cube(info, lat, lon)
        cube = load_cube_store(info.path)
        if cube is not None:
            return cube
        # One decoder per file machine-wide: concurrent misses - other worker
        # processes, the outlook sweep racing a live prediction - queue on the
        # file lock and map the winner's sidecar instead of each decoding and
        # holding a private copy.
        with mmstore.locked(str(info.path) + ".cube.lock"):
            cube = load_cube_store(info.path)
            if cube is not None:
                return cube
            decoded = self._decode_cube(info, lat, lon)
            if decoded is not None and save_cube_store(info.path, decoded):
                return load_cube_store(info.path) or decoded
            return decoded

    def _decode_cube(self, info: GribFileInfo, lat: float,
                     lon: float) -> WindCube | None:  # pragma: no cover - needs GRIB
        """One cube decoded from GRIB - the whole grid under ``global_cubes``,
        else windowed around the flight. DECODE_GATE bounds how many of these
        multi-hundred-MB decodes run at once in this process."""
        try:
            import xarray as xr
        except ImportError:
            log.warning("xarray/cfgrib not installed; GFS source disabled")
            return None
        window = None if self.cfg.gfs.global_cubes else self.cfg.gfs.window_deg
        try:
            with mmstore.DECODE_GATE:
                grids = self._read_vars(xr, info.path, lat, lon, window)
                if grids is None:
                    # The file carries HGT/TMP on more isobaric levels than
                    # UGRD/VGRD, so cfgrib dropped the winds from the combined
                    # open; per-shortName opens can never conflict. Costs one
                    # header scan per variable instead of one per file.
                    grids = {
                        short: self._read_var(xr, info.path, short, lat, lon, window)
                        for short in ("u", "v", "gh", "t")
                    }
                cube = assemble_cube(info.valid_time, **grids)
        except Exception as exc:
            # propagate (re-labelled) so the cache marks it absent only
            # transiently - see _CubeCache._cached_cube
            raise RuntimeError(f"failed to load GFS cube from {info.path}") from exc
        if cube is None:
            log.warning("GFS file %s has no usable wind levels", info.path)
        return cube

    @staticmethod
    def _window(lats: np.ndarray, lons: np.ndarray, lat: float, lon: float,
                window_deg: float | None):
        """``(lat_idx, lon_idx, lons)`` for the subgrid to keep, or
        ``(None, None, lons)`` to keep the whole grid - which is what
        ``window_deg=None`` (global cubes) and a window that misses the grid
        entirely (a regional subset from another deployment) both mean."""
        if window_deg is None:
            return None, None, lons
        win = window_indices(lats, lons, lat, lon, window_deg)
        if win is None:
            return None, None, lons
        lat_idx, lon_idx, lons_out = win
        return lat_idx, lon_idx, lons_out

    @classmethod
    def _read_vars(cls, xr, path: str, lat: float, lon: float,
                   window_deg: float | None) -> dict | None:  # pragma: no cover - needs GRIB
        """All four variables from **one** cfgrib open, or None when the file's
        levels conflict and they must be read separately.

        Opening per shortName is the safe way to read GFS pgrb2 - HGT/TMP can
        live on more isobaric levels than UGRD/VGRD, and cfgrib silently drops
        the conflicting wind variables from a combined open. But each open
        re-scans every message header in the file (~1.6 s on a 40 MB 0.5°
        file, and the single biggest cost in a prediction), so try the one
        open first and detect the drop by u/v going missing: level-subset
        downloads - what the in-app downloader writes - carry all four on the
        same levels and read 2.2x faster this way."""
        try:
            ds = xr.open_dataset(
                path, engine="cfgrib",
                backend_kwargs={"indexpath": "", "filter_by_keys": {
                    "typeOfLevel": "isobaricInhPa"}},
            )
        except Exception:
            return None
        try:
            if "u" not in ds or "v" not in ds:
                return None
            lats = np.asarray(ds["latitude"].values, dtype=float)
            lons = np.asarray(ds["longitude"].values, dtype=float)
            levels = np.atleast_1d(ds["isobaricInhPa"].values).astype(float)
            lat_idx, lon_idx, lons = cls._window(lats, lons, lat, lon, window_deg)
            if lat_idx is not None:
                lats = lats[lat_idx]
            out: dict[str, VarGrid | None] = {}
            for short in ("u", "v", "gh", "t"):
                if short not in ds:
                    out[short] = None
                    continue
                vals = _level_first(ds[short].values)
                if lat_idx is not None:
                    vals = vals[:, lat_idx][:, :, lon_idx]
                out[short] = VarGrid(lats=lats, lons=lons, levels_hpa=levels,
                                     vals=vals)
            return out
        except Exception:
            log.exception("combined GRIB read failed for %s; reading per-variable",
                          path)
            return None
        finally:
            ds.close()

    @classmethod
    def _read_var(cls, xr, path: str, short: str, lat: float, lon: float,
                  window_deg: float | None) -> VarGrid | None:  # pragma: no cover - needs GRIB
        """Read one variable's isobaric (level, lat, lon) grids - the whole
        grid, or windowed ``±window_deg`` around the flight - or None when the
        file doesn't carry it (e.g. pre-TMP downloads)."""
        try:
            # indexpath="": don't read/write cfgrib's on-disk pickle index -
            # parallel backtest workers race on it (truncated index -> EOFError
            # noise); a fresh header scan per open costs ~a second.
            ds = xr.open_dataset(
                path, engine="cfgrib",
                backend_kwargs={"indexpath": "", "filter_by_keys": {
                    "typeOfLevel": "isobaricInhPa", "shortName": short}},
            )
        except Exception:
            return None
        try:
            if short not in ds:
                return None
            lats = np.asarray(ds["latitude"].values, dtype=float)
            lons = np.asarray(ds["longitude"].values, dtype=float)
            vals = _level_first(ds[short].values)
            lat_idx, lon_idx, lons = cls._window(lats, lons, lat, lon, window_deg)
            if lat_idx is not None:
                lats = lats[lat_idx]
                vals = vals[:, lat_idx][:, :, lon_idx]
            return VarGrid(
                lats=lats,
                lons=lons,
                levels_hpa=np.atleast_1d(ds["isobaricInhPa"].values).astype(float),
                vals=vals,
            )
        finally:
            ds.close()


def prune_grib_cache(path: Path, keep_hours: float,
                     now: datetime | None = None,
                     product: str | None = None) -> int:
    """Delete cached GRIB files (and their ``.idx`` sidecars) whose *cycle* is
    older than ``keep_hours``. Returns the number of GRIB files removed.
    No-op when ``keep_hours <= 0``. ``product`` scopes the sweep to one GFS
    product's files - mandatory discipline in a shared cache dir, where the
    outlook's aggressive pruning must not eat the live 0p25 cycles (or a
    backtest archive) that happen to live alongside."""
    if keep_hours <= 0:
        return 0
    if now is None:
        now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=keep_hours)
    n = 0
    for info in scan_inventory(path, product):
        if info.cycle >= cutoff:
            continue
        p = Path(info.path)
        for victim in (p, *p.parent.glob(p.name + "*.idx")):
            try:
                victim.unlink(missing_ok=True)
            except OSError:
                log.warning("could not prune %s", victim)
        shutil.rmtree(cube_store_dir(p), ignore_errors=True)
        try:
            Path(str(p) + ".cube.lock").unlink(missing_ok=True)
        except OSError:
            pass
        n += 1
    # Sidecars orphaned some other way (their GRIB pruned by the other
    # product's sweep, or deleted by hand) are dead weight either way.
    prune_cube_stores(path)
    if n:
        log.info("pruned %d GRIB file(s) older than %.0f h from %s",
                 n, keep_hours, path)
    return n


# ---- download staging -------------------------------------------------------
#
# Herbie streams GRIB byte ranges straight into its target file, and
# scan_inventory would hand that growing file to a reader: observed live
# 2026-07-23, where a mid-download open decoded a cube carrying only the first
# few top-of-atmosphere levels (winds clamped to ~1-5 hPa for the whole
# descent), and an open early enough to find no u/v at all marked the path
# absent for good. Downloads therefore land in ``<dest>/.staging/`` and are
# renamed into place only when complete - the staging dir lives under ``dest``
# so the rename is same-filesystem, i.e. atomic: readers see either no file or
# a whole one.

_STAGING_DIR = ".staging"


def staging_dir(dest: str | Path) -> Path:
    """Where in-flight Herbie downloads for ``dest`` are written (skipped by
    ``scan_inventory``) before ``promote_staged`` makes them visible."""
    return Path(dest) / _STAGING_DIR


def promote_staged(local: str | Path, dest: str | Path) -> Path:
    """Move a finished download from ``dest``'s staging dir to its mirror
    path under ``dest``, returning the final path."""
    local = Path(local)
    dest = Path(dest)
    final = dest / local.relative_to(staging_dir(dest))
    final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(local, final)
    return final


def staged_target(H, search: str, dest: str | Path) -> Path | None:
    """Where ``promote_staged`` will land a staging Herbie's subset for
    ``search`` - so callers can skip forecast hours already promoted - or
    None when the path can't be predicted (callers just re-download)."""
    try:
        local = Path(H.get_localFilePath(search))
        return Path(dest) / local.relative_to(staging_dir(dest))
    except Exception:
        return None


def prune_staging(dest: str | Path, keep_hours: float,
                  now: datetime | None = None) -> int:
    """Delete staging leftovers older than ``keep_hours`` - partial GRIBs from
    a crashed download plus the .idx sidecars Herbie writes next to them - and
    any date dirs emptied by that. By mtime, not cycle: a staged file is
    garbage once its download promoted a fresh copy or moved on, while one
    younger than the cutoff may be another product's (or process's) download
    still in flight. Returns the number of files removed."""
    stage = staging_dir(dest)
    if keep_hours <= 0 or not stage.exists():
        return 0
    if now is None:
        now = datetime.now(timezone.utc)
    cutoff = now.timestamp() - keep_hours * 3600.0
    n = 0
    # deepest-first so files empty their dirs before the rmdir attempt
    for p in sorted(stage.rglob("*"), reverse=True):
        try:
            if p.is_dir():
                p.rmdir()               # only ever removes empty dirs
            elif p.stat().st_mtime < cutoff:
                p.unlink()
                n += 1
        except OSError:
            continue
    if n:
        log.info("pruned %d stale staged download(s) from %s", n, stage)
    return n


def download_gfs_cycle(
    cfg: Config,
    box: BBox | None,
    fxx: list[int] | None = None,
    levels: str | None = None,
    run_date: datetime | None = None,
    product: str = "pgrb2.0p25",
    dest: str | Path | None = None,
    keep_hours: float | None = None,
    workers: int | None = None,
    progress_cb=None,
    should_stop=None,
) -> list:
    """Download one GFS cycle's wind region into ``dest`` (default
    ``cfg.gfs.path``) via Herbie. Shared by the in-app timer thread and the standalone
    ``scripts/gfs_download.py``. Returns the downloaded file paths (empty list if
    there's nothing to do or Herbie is unavailable - caller degrades gracefully).
    Files stage under ``dest/.staging`` and are renamed into ``dest`` only when
    complete, so concurrent readers never decode a partial GRIB (see
    ``promote_staged``).

    ``run_date`` pins a specific (possibly historical) cycle instead of the
    latest - NOAA's AWS open-data archive keeps GFS back to 2021, so backtests
    can use the forecast that was actually available at flight time. Latest-mode
    downloads prune cycles older than ``keep_hours`` (default ``gfs.keep_hours``)
    afterwards; pinned (historical) downloads never prune, so backtest archives
    are safe.

    ``product``/``dest`` let the outlook's coarser extended-horizon files (e.g.
    ``pgrb2.0p50``) live alongside the live 0p25 cache: readers and the prune
    below scope themselves to one product token, so sharing a directory is
    safe. ``workers`` (default ``gfs.download_workers``) fetches that many
    forecast hours concurrently - each is an independent ranged HTTP download
    to its own file, and one hour at a time leaves most of the pipe idle.

    ``progress_cb(done, total)`` is called on the calling thread after each
    forecast hour finishes (success or failure), so an embedding UI can show
    "x of y files"; a raising callback is logged, never fatal.

    ``should_stop()`` (a no-arg callable, e.g. a stop Event's ``is_set``) is
    polled before each forecast hour and between completions: once true,
    queued hours are cancelled, in-flight ones finish, and the pass returns
    what it has without pruning - so a shutdown never waits out a whole
    100-file outlook cycle (exit-time thread joins would otherwise run every
    queued download first)."""
    pinned = run_date is not None
    if box is None:
        log.warning("no capture ROI (no active subscribers); skipping GFS download")
        return []
    fxx = cfg.gfs.download_fxx if fxx is None else fxx
    levels = cfg.gfs.download_levels if levels is None else levels
    if keep_hours is None:
        keep_hours = cfg.gfs.keep_hours
    workers = max(1, min(16, workers if workers is not None
                         else cfg.gfs.download_workers))
    try:
        from herbie import Herbie
    except ImportError:
        log.error("herbie not installed; pip install '.[gfs]' to enable GFS download")
        return []
    try:
        # herbie >=~2024 renamed the helper to ``HerbieLatest``; older releases
        # exported it as ``Herbie_latest``. Accept either.
        from herbie import HerbieLatest
    except ImportError:  # pragma: no cover - version-dependent
        from herbie import Herbie_latest as HerbieLatest

    dest = Path(dest if dest is not None else cfg.gfs.path)
    dest.mkdir(parents=True, exist_ok=True)

    # Herbie's first arg is a *date*, not the string "latest". Anchor the most
    # recently published cycle once (probing fxx=0), then pull every forecast
    # hour from that same run so the cycle is consistent across fxx.
    if run_date is None:
        try:  # pragma: no cover - needs network + herbie
            run_date = HerbieLatest(
                model="gfs", product=product, fxx=0, save_dir=str(dest),
                priority=HERBIE_SOURCES,
            ).date
        except Exception:
            log.exception("failed to find latest GFS cycle; skipping GFS download")
            return []
    if not pinned:
        # Latest-mode passes run often (see GFSConfig.download_cadence_hours),
        # so most find the newest cycle already complete in the cache: answer
        # that from filenames instead of probing the archive once per hour.
        cyc = run_date if run_date.tzinfo else run_date.replace(tzinfo=timezone.utc)
        have = {i.fxx for i in scan_inventory(dest, product) if i.cycle == cyc}
        if have.issuperset(fxx):
            log.debug("GFS cycle %s already complete in %s", run_date, dest)
            return []
    log.info("downloading GFS for bbox=%s cycle=%s fxx=%s", box, run_date, fxx)

    stopping = should_stop if should_stop is not None else (lambda: False)

    def fetch(fh: int):  # pragma: no cover - needs network + herbie
        if stopping():
            return None
        try:
            H = Herbie(run_date, model="gfs", product=product, fxx=fh,
                       save_dir=str(staging_dir(dest)),
                       priority=HERBIE_SOURCES)
            if H.grib is None or H.idx is None:
                # A cycle publishes sequentially over ~1-2 h: the outlook's
                # tail hours (f165+) trail f000 by most of that, and a
                # subset download needs the .idx sidecar anyway. Ordinary
                # lag, not an error - the next pass picks them up.
                log.info("GFS fxx=%dh not published yet; skipping until next pass", fh)
                return None
            final = staged_target(H, levels, dest)
            if final is not None and final.exists():
                return final          # this cycle hour is already promoted
            # overwrite: a partial staged by a crashed run must not be trusted
            local = promote_staged(H.download(levels, overwrite=True), dest)
            log.info("downloaded GFS fxx=%dh -> %s", fh, local)
            return local
        except Exception:
            log.exception("failed to download GFS fxx=%dh", fh)
            return None

    # Concurrent per-hour fetches: each Herbie object is independent and writes
    # its own file, so this parallelizes cleanly (like the DEM tile workers).
    # Progress ticks come from as_completed (completion order), not pool.map
    # (submission order), so a slow first hour doesn't freeze the count.
    from concurrent.futures import ThreadPoolExecutor, as_completed

    stopped = False
    with ThreadPoolExecutor(max_workers=workers,
                            thread_name_prefix="gfs-dl") as pool:
        futs = [pool.submit(fetch, fh) for fh in fxx]
        for done, _ in enumerate(as_completed(futs), start=1):
            if stopping():
                stopped = True
                for f in futs:
                    f.cancel()        # queued hours never start
                break
            if progress_cb is not None:
                try:
                    progress_cb(done, len(futs))
                except Exception:  # noqa: BLE001 - a UI callback can't sink the pass
                    log.exception("GFS download progress callback failed")
        out = [p for f in futs
               if not f.cancelled() and (p := f.result()) is not None]
    if stopped:
        log.info("GFS download stopped early (%d of %d files)", len(out), len(fxx))
        return out    # partial cycle: never prune older, complete ones for it
    if out and not pinned:  # pragma: no cover - needs network + herbie
        prune_grib_cache(dest, keep_hours, product=product)
        prune_staging(dest, keep_hours)
    return out


def make_gfs_source(cfg: Config) -> GFSWindSource | None:
    """Return a GFS source if enabled and the cache dir exists, else None.
    Scoped to the live product (0p25) so the outlook's coarser files sharing
    the same cache dir never blend into a live prediction's cycle."""
    if not cfg.gfs.enabled:
        return None
    if not Path(cfg.gfs.path).exists():
        log.warning("GFS enabled but path %s missing; GFS source disabled", cfg.gfs.path)
        return None
    return HerbieGFSSource(cfg, product="pgrb2.0p25")
