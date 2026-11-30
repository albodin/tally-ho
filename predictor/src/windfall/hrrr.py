"""HRRR wind source + HRRR-over-GFS composition.

HRRR is NOAA's 3 km CONUS model, cycled hourly - dramatically better
boundary-layer and terrain-flow winds than GFS's 0.25° where it exists. Its
pressure-level files top out near 50 hPa (~20-21 km), so GFS still owns the
column above; :class:`CompositeWindSource` samples HRRR below a configured
ceiling and GFS above, with a linear blend across the seam.

The HRRR grid is **Lambert conformal**, not lat/lon: cfgrib exposes 2-D
latitude/longitude arrays and the projection parameters in the GRIB attributes.
Rather than regridding, :class:`LambertGrid` implements the (spherical) forward
LCC transform, and the shared :class:`~windfall.gfs.WindCube` interpolates on
the regular projected y/x axes - identical bilinear/level/time logic to GFS.

Files are full-CONUS (1799x1059 per level - gigabytes as float arrays), so only
a window around the flight is materialised per load (``hrrr.window_deg``).

Everything heavy stays behind lazy imports; the pure pieces (projection,
composition, factory) are tested offline.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import mmstore
from .config import Config
from .gfs import (
    HERBIE_SOURCES,
    CubePairWind,
    GFSWindSource,
    GribFileInfo,
    VarGrid,
    WindCube,
    _CubeCache,
    assemble_cube,
    build_profile_from_levels,
    make_gfs_source,
    promote_staged,
    scan_inventory,
    select_series,
    series_field,
    staged_target,
    staging_dir,
)
from .profile import FlightProfile

log = logging.getLogger(__name__)


# ---- Lambert conformal grid (pure math, testable offline) -------------------

@dataclass(slots=True)
class LambertGrid:
    """Forward Lambert-conformal transform + the grid's regular y/x axes.

    Spherical LCC per the GRIB2 template NCEP uses (sphere radius 6 371 229 m).
    ``proj(lat, lon) -> (y_m, x_m)`` feeds :class:`WindCube`'s projected mode;
    axes are anchored so the first grid point sits at (0, 0).
    """

    n: float                 # cone constant
    rf: float                # R * F (projection scale numerator)
    rho0: float              # radial coordinate of the latitude of origin
    lon0_rad: float          # central meridian, radians
    x0: float                # projected coords of the first grid point...
    y0: float                # ...so axes can be anchored at (0, 0)
    dx: float
    dy: float
    nx: int
    ny: int
    # GRIB's uvRelativeToGrid flag: the wind components point along the grid's
    # own x/y axes, not east/north. True for every operational HRRR file.
    uv_grid_relative: bool = True

    R_SPHERE = 6_371_229.0   # GRIB2 sphere for NCEP LCC grids

    # HRRR CONUS defaults, used when a GRIB attribute is missing.
    _DEFAULTS = {
        "GRIB_Latin1InDegrees": 38.5,
        "GRIB_Latin2InDegrees": 38.5,
        "GRIB_LaDInDegrees": 38.5,
        "GRIB_LoVInDegrees": 262.5,
        "GRIB_latitudeOfFirstGridPointInDegrees": 21.138123,
        "GRIB_longitudeOfFirstGridPointInDegrees": 237.280472,
        "GRIB_DxInMetres": 3000.0,
        "GRIB_DyInMetres": 3000.0,
    }

    @classmethod
    def from_attrs(cls, attrs: dict, nx: int, ny: int) -> "LambertGrid":
        def get(key: str) -> float:
            return float(attrs.get(key, cls._DEFAULTS[key]))

        lat1 = math.radians(get("GRIB_Latin1InDegrees"))
        lat2 = math.radians(get("GRIB_Latin2InDegrees"))
        lad = math.radians(get("GRIB_LaDInDegrees"))
        lov = math.radians(get("GRIB_LoVInDegrees"))
        if abs(lat1 - lat2) < 1e-9:
            n = math.sin(lat1)
        else:
            n = (math.log(math.cos(lat1) / math.cos(lat2))
                 / math.log(math.tan(math.pi / 4 + lat2 / 2)
                            / math.tan(math.pi / 4 + lat1 / 2)))
        f = math.cos(lat1) * math.tan(math.pi / 4 + lat1 / 2) ** n / n
        rf = cls.R_SPHERE * f
        rho0 = rf / math.tan(math.pi / 4 + lad / 2) ** n
        grid = cls(n=n, rf=rf, rho0=rho0, lon0_rad=lov, x0=0.0, y0=0.0,
                   dx=get("GRIB_DxInMetres"), dy=get("GRIB_DyInMetres"),
                   nx=nx, ny=ny,
                   uv_grid_relative=bool(int(attrs.get("GRIB_uvRelativeToGrid", 1))))
        grid.y0, grid.x0 = grid.proj(
            get("GRIB_latitudeOfFirstGridPointInDegrees"),
            get("GRIB_longitudeOfFirstGridPointInDegrees"))
        return grid

    def proj(self, lat: float, lon: float) -> tuple[float, float]:
        """(lat°, lon°) → (y_m, x_m) relative to the first grid point."""
        rho = self.rf / math.tan(math.pi / 4 + math.radians(lat) / 2) ** self.n
        dlon = math.radians(lon) - self.lon0_rad
        dlon = (dlon + math.pi) % (2 * math.pi) - math.pi
        a = self.n * dlon
        x = rho * math.sin(a)
        y = self.rho0 - rho * math.cos(a)
        return (y - self.y0, x - self.x0)

    def rotation(self, y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(cos, sin)`` of the angle from true north to grid north at the
        grid points ``y`` x ``x`` (metres on this grid's axes), shaped
        ``(len(y), len(x))``. On a Lambert grid "up" only means north on the
        central meridian; away from it the axes turn by ``n * (lon - lon0)`` -
        more than 20 degrees toward the HRRR grid's east and west edges."""
        ya = np.asarray(y, dtype=float)[:, None] + self.y0
        xa = np.asarray(x, dtype=float)[None, :] + self.x0
        ang = np.arctan2(xa, self.rho0 - ya)
        return np.cos(ang), np.sin(ang)

    def y_axis(self) -> np.ndarray:
        return np.arange(self.ny, dtype=float) * self.dy

    def x_axis(self) -> np.ndarray:
        return np.arange(self.nx, dtype=float) * self.dx

    def window(self, lat: float, lon: float, half_deg: float) -> tuple[slice, slice]:
        """Index slices covering ``±half_deg`` around (lat, lon), clamped to the
        grid. The window's projected extent is taken from its 4 corners plus the
        edge midpoints (the LCC image of a lat/lon box is curved)."""
        pts = [(lat + dy * half_deg, lon + dx * half_deg)
               for dy in (-1.0, 0.0, 1.0) for dx in (-1.0, 0.0, 1.0)]
        ys, xs = zip(*(self.proj(la, lo) for la, lo in pts))
        i0 = max(0, int(min(ys) // self.dy) - 1)
        i1 = min(self.ny, int(max(ys) // self.dy) + 2)
        j0 = max(0, int(min(xs) // self.dx) - 1)
        j1 = min(self.nx, int(max(xs) // self.dx) + 2)
        return (slice(i0, i1), slice(j0, j1))


# The operational HRRR CONUS grid (wrfprs): fixed since 2016, and what
# LambertGrid._DEFAULTS describes. Used to pre-check coverage without opening
# any file.
_HRRR_NX, _HRRR_NY = 1799, 1059


# ---- HRRR source -------------------------------------------------------------

class HerbieHRRRSource(_CubeCache, GFSWindSource):
    """Read downloaded HRRR prs GRIB and serve the 4-D interpolating wind field.

    Same shape as :class:`~windfall.gfs.HerbieGFSSource` - filename inventory,
    newest-cycle valid-time bracketing, :class:`CubePairWind` time-lerp - except
    cubes carry the Lambert projection and only a window around the flight is
    loaded (full-CONUS files would not fit in memory). Requires cfgrib/xarray
    (lazy import); degrades to None so the caller falls back to GFS/measured."""

    _INVENTORY_TTL_S = 60.0
    # Lease-by-use lifetime like HerbieGFSSource: hits re-stamp, untouched
    # cubes unload after the TTL. The backstop stays small because full-CONUS
    # windows are ~50-100 MB each.
    _CUBE_TTL_S = 900.0
    _CUBE_CACHE_MAX = 6
    _ABSENT_MAX = 4096       # (file, bucket) marks are just dict keys

    def _cube_budget_bytes(self) -> float:
        return max(0.0, self.cfg.hrrr.cube_cache_mb) * 1e6

    def _cube_hard_limit_bytes(self) -> float:
        # HRRR cubes are per (file, ~1° bucket), so at the 00/12Z launch peak
        # every flight in a wide ROI holds its own pair "in use" and the hold
        # window alone would let the set grow without bound. Twice the budget
        # caps it while still giving an undersized budget some slack.
        return 2.0 * self._cube_budget_bytes()

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.path = Path(cfg.hrrr.path)
        # Shared by the host app's prediction worker pool - see _CubeCache
        # for the per-key load dedup (and why the absent marks matter for the
        # small HRRR cache). The inventory scan gets its own lock so a cheap
        # filename listing is never queued behind cube bookkeeping.
        self._init_cube_cache()
        self._inv: list[GribFileInfo] = []
        self._inv_at: float | None = None
        self._inv_lock = threading.Lock()
        # canonical CONUS grid, for covers() - files' own attrs still rule
        # what actually gets windowed at load
        self._grid_hint = LambertGrid.from_attrs({}, nx=_HRRR_NX, ny=_HRRR_NY)

    def covers(self, lat: float, lon: float) -> bool:
        """Whether (lat, lon)'s window can intersect the CONUS grid - pure
        math on the canonical projection, no file open. Gates every lookup:
        without it, each flight outside CONUS (any European sonde) pays full
        cfgrib header scans per variable per new cycle file just to learn the
        window is empty, and logs a warning for each."""
        try:
            ysl, xsl = self._grid_hint.window(lat, lon, self.cfg.hrrr.window_deg)
        except Exception:  # projection blows up only far off-grid (polar caps)
            return False
        return ysl.start < ysl.stop and xsl.start < xsl.stop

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

    def wind_filler(self, lat: float, lon: float, when: datetime):  # pragma: no cover - needs GRIB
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
            self._inv = scan_inventory(self.path)
            self._inv_at = now
            return self._inv

    def _pair(self, when: datetime, lat: float, lon: float) -> CubePairWind | None:  # pragma: no cover - needs GRIB
        if not self.covers(lat, lon):
            log.debug("(%.2f, %.2f) is outside the HRRR grid; using fallback winds",
                      lat, lon)
            return None
        sel = select_series(self._inventory(), when,
                            self.cfg.hrrr.publication_latency_hours,
                            self.cfg.hrrr.lookahead_hours)
        return series_field(sel, when, lambda info: self._cube(info, lat, lon))

    def _cube(self, info: GribFileInfo, lat: float, lon: float) -> WindCube | None:
        # window-bucketed cache: flights within the same ~1° share a cube, and
        # the window half-width (≥3°) dwarfs any drift across the bucket
        key = (info.path, round(lat), round(lon))
        return self._cached_cube(key, lambda: self._load_cube(info, lat, lon))

    def _load_cube(self, info: GribFileInfo, lat: float,
                   lon: float) -> WindCube | None:  # pragma: no cover - needs GRIB
        """One windowed cube read from GRIB. Runs outside the cache lock (see
        _CubeCache), so distinct files/buckets scan concurrently - bounded by
        DECODE_GATE, since each read materialises the full-CONUS grids before
        windowing."""
        try:
            import xarray as xr
        except ImportError:
            log.warning("xarray/cfgrib not installed; HRRR source disabled")
            return None
        try:
            with mmstore.DECODE_GATE:
                grids: dict[str, VarGrid | None] = {}
                proj = None
                lam: LambertGrid | None = None
                both = self._read_vars(xr, info.path, lat, lon)
                if both is not None:
                    grids, lam = both
                    proj = lam.proj
                else:
                    # the variables don't share one level set (or the combined
                    # open failed): one header scan per variable instead
                    for short in ("u", "v", "gh", "t"):
                        got = self._read_var(xr, info.path, short, lat, lon)
                        if got is None:
                            grids[short] = None
                            continue
                        grids[short], grid = got
                        proj = proj or grid.proj
                        if short == "u":
                            lam = grid
                cube = assemble_cube(info.valid_time, proj=proj, **grids)
                if cube is not None and lam is not None:
                    winds_to_earth(cube, lam)
        except Exception as exc:
            # transient-absent in the cache (see _CubeCache._cached_cube)
            raise RuntimeError(f"failed to load HRRR cube from {info.path}") from exc
        if cube is None:
            log.warning("HRRR file %s has no usable wind levels", info.path)
        return cube

    def _read_vars(self, xr, path: str, lat: float, lon: float):  # pragma: no cover - needs GRIB
        """All four variables' windows from **one** cfgrib open - ``(grids,
        grid)`` - or None when that can't be trusted and they must be read one
        by one. Each open re-scans every message header of a full-CONUS file;
        the downloader's level-subset files carry u/v/gh/t on the same levels,
        so one open reads them all - about a fifth less CPU per cube on a real
        file (10.5 s vs 12.8 s; decoding the 160 full-grid messages is the
        rest). cfgrib silently drops variables whose levels conflict -
        detected by u/v going missing, like
        :meth:`HerbieGFSSource._read_vars`."""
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
            da = ds["u"]
            ny, nx = da.sizes.get("y", 0), da.sizes.get("x", 0)
            if not (ny and nx):
                return None
            grid = LambertGrid.from_attrs(dict(da.attrs), nx=nx, ny=ny)
            ysl, xsl = grid.window(lat, lon, self.cfg.hrrr.window_deg)
            if ysl.start >= ysl.stop or xsl.start >= xsl.stop:
                return None        # off the grid: let the per-variable path say so
            levels = np.atleast_1d(ds["isobaricInhPa"].values).astype(float)
            ys, xs = grid.y_axis()[ysl], grid.x_axis()[xsl]
            out: dict[str, VarGrid | None] = {}
            for short in ("u", "v", "gh", "t"):
                if short not in ds:
                    out[short] = None
                    continue
                vals = ds[short].isel(y=ysl, x=xsl).values
                if vals.ndim == 2:
                    vals = vals[None]
                out[short] = VarGrid(lats=ys, lons=xs, levels_hpa=levels,
                                     vals=np.asarray(vals, dtype=float))
            return out, grid
        except Exception:
            log.exception("combined HRRR read failed for %s; reading per-variable", path)
            return None
        finally:
            ds.close()

    def _read_var(self, xr, path: str, short: str, lat: float, lon: float):  # pragma: no cover - needs GRIB
        """One variable's (level, y, x) window around (lat, lon), plus the
        Lambert grid built from that variable's GRIB attributes. Returns None
        when the file doesn't carry the variable."""
        try:
            # indexpath="": no shared on-disk cfgrib index - parallel backtest
            # workers race on it (see HerbieGFSSource._read_var).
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
            da = ds[short]
            ny = da.sizes.get("y", 0)
            nx = da.sizes.get("x", 0)
            if not (ny and nx):
                return None    # not a projected grid - wrong product
            grid = LambertGrid.from_attrs(dict(da.attrs), nx=nx, ny=ny)
            ysl, xsl = grid.window(lat, lon, self.cfg.hrrr.window_deg)
            if ysl.start >= ysl.stop or xsl.start >= xsl.stop:
                log.warning("(%.2f, %.2f) is outside the HRRR grid", lat, lon)
                return None
            vals = da.isel(y=ysl, x=xsl).values
            if vals.ndim == 2:
                vals = vals[None]
            var = VarGrid(
                lats=grid.y_axis()[ysl],
                lons=grid.x_axis()[xsl],
                levels_hpa=np.atleast_1d(ds["isobaricInhPa"].values).astype(float),
                vals=np.asarray(vals, dtype=float),
            )
            return var, grid
        finally:
            ds.close()


def winds_to_earth(cube: WindCube, grid: LambertGrid) -> None:
    """Turn a projected cube's wind components from grid-relative (along the
    Lambert grid's x/y axes, as HRRR files store them) to east/north, in
    place. Everything downstream - the measured profile, GFS, the integrator
    - works in east/north; unrotated, HRRR winds away from the grid's central
    meridian point up to 20 degrees off, tens of percent of the wind speed as
    error. No-op for a file that already carries earth-relative winds."""
    if not grid.uv_grid_relative or cube.proj is None:
        return
    c, s = grid.rotation(cube.lats, cube.lons)
    c = c.astype(cube.u.dtype, copy=False)
    s = s.astype(cube.u.dtype, copy=False)
    u = cube.u * c
    u += cube.v * s
    v = cube.v * c
    v -= cube.u * s
    cube.u, cube.v = u, v


# ---- HRRR-over-GFS composition ------------------------------------------------

def blend_fields(primary, fallback, ceiling_m: float, ramp_m: float):
    """A 4-D wind callable sampling ``primary`` below ``ceiling_m - ramp_m``,
    ``fallback`` above ``ceiling_m``, linearly blended in between. Carries the
    ``.batch`` / ``.batch_c`` protocol when both fields do, so ensembles over
    the composite stay on the vectorised path instead of sampling member by
    member."""
    lo = ceiling_m - max(ramp_m, 1.0)

    def wind(lat: float, lon: float, alt: float, sim_t: float = 0.0):
        if alt <= lo:
            return primary(lat, lon, alt, sim_t)
        if alt >= ceiling_m:
            return fallback(lat, lon, alt, sim_t)
        w = (ceiling_m - alt) / (ceiling_m - lo)
        pu, pv = primary(lat, lon, alt, sim_t)
        fu, fv = fallback(lat, lon, alt, sim_t)
        return (w * pu + (1.0 - w) * fu, w * pv + (1.0 - w) * fv)

    p_batch = getattr(primary, "batch_c", None)
    f_batch = getattr(fallback, "batch_c", None)
    if p_batch is None or f_batch is None:
        return wind

    def batch_c(lats, lons, alts, sim_t: float = 0.0, shared: bool = False,
                grounds=None) -> np.ndarray:
        alts = np.asarray(alts, dtype=float)
        # an ensemble's members sit within a few hundred metres of each other
        # in altitude: almost every call is wholly one side of the seam
        a_min, a_max = float(alts.min()), float(alts.max())
        if a_max <= lo:
            return p_batch(lats, lons, alts, sim_t, shared=shared)
        if a_min >= ceiling_m:
            return f_batch(lats, lons, alts, sim_t, shared=shared)
        lats = np.asarray(lats, dtype=float)
        lons = np.asarray(lons, dtype=float)
        w = np.clip((ceiling_m - alts) / (ceiling_m - lo), 0.0, 1.0)
        out = np.zeros(alts.shape[0], dtype=np.complex128)
        need_p = w > 0.0
        need_f = w < 1.0
        if need_p.any():
            out[need_p] += w[need_p] * p_batch(lats[need_p], lons[need_p],
                                               alts[need_p], sim_t, shared=shared)
        if need_f.any():
            out[need_f] += (1.0 - w[need_f]) * f_batch(
                lats[need_f], lons[need_f], alts[need_f], sim_t, shared=shared)
        return out

    def batch(lats, lons, alts, sim_t: float = 0.0, shared: bool = False,
              grounds=None):
        wc = batch_c(lats, lons, alts, sim_t, shared=shared)
        return wc.real, wc.imag

    wind.batch_c = batch_c
    wind.batch = batch
    return wind


class CompositeWindSource(GFSWindSource):
    """HRRR below the ceiling, GFS above - one source.

    Degrades per-call: if either side has no data for the prediction time, the
    other serves the whole column (HRRR alone clamps above its top level -
    still better than nothing; GFS alone is the pre-HRRR behaviour)."""

    def __init__(self, primary: GFSWindSource, fallback: GFSWindSource,
                 ceiling_m: float = 20_000.0, ramp_m: float = 1_500.0):
        self.primary = primary
        self.fallback = fallback
        self.ceiling_m = ceiling_m
        self.ramp_m = ramp_m

    def wind_field(self, lat: float, lon: float, when: datetime):
        pf = self.primary.wind_field(lat, lon, when)
        ff = self.fallback.wind_field(lat, lon, when)
        if pf is None:
            return ff
        if ff is None:
            return pf
        return blend_fields(pf, ff, self.ceiling_m, self.ramp_m)

    def wind_filler(self, lat: float, lon: float, when: datetime):
        p_fill = self.primary.wind_filler(lat, lon, when)
        f_fill = self.fallback.wind_filler(lat, lon, when)
        if p_fill is None:
            return f_fill
        if f_fill is None:
            return p_fill

        def fill(alt: float):
            if alt < self.ceiling_m:
                got = p_fill(alt)
                if got is not None:
                    return got
            return f_fill(alt)

        return fill

    def profile_at(self, lat: float, lon: float, when: datetime) -> FlightProfile | None:
        """Merged column: HRRR bins below the ceiling, GFS bins above."""
        base = self.fallback.profile_at(lat, lon, when)
        fine = self.primary.profile_at(lat, lon, when)
        if fine is None:
            return base
        if base is None:
            return fine
        merged = FlightProfile(bin_size_m=fine.bin_size_m, gap_fill_m=fine.gap_fill_m)
        for b in fine._bins.values():
            if b.alt < self.ceiling_m:
                merged.add_sample(b.alt, b.u, b.v, b.rho, lat=b.lat, lon=b.lon, t=b.t)
        for b in base._bins.values():
            if b.alt >= self.ceiling_m:
                merged.add_sample(b.alt, b.u, b.v, b.rho, lat=b.lat, lon=b.lon, t=b.t)
        return merged if not merged.is_empty() else base


# ---- download + factory --------------------------------------------------------

def download_hrrr_cycle(
    cfg: Config,
    fxx: list[int] | None = None,
    levels: str | None = None,
    run_date: datetime | None = None,
    should_stop=None,
) -> list:
    """Download one HRRR cycle's pressure-level winds into ``cfg.hrrr.path`` via
    Herbie. No spatial subsetting exists at download time (byte ranges are
    per-message), so files are full-CONUS but variable-subset; the reader
    windows them at load. ``run_date`` pins a historical cycle (NOAA's AWS
    archive keeps HRRR back to 2014) for lookahead-free backtests. Latest-mode
    downloads prune cycles older than ``hrrr.keep_hours`` afterwards; pinned
    downloads never prune. ``should_stop()`` is polled before each forecast
    hour, like :func:`~windfall.gfs.download_gfs_cycle`'s."""
    pinned = run_date is not None
    fxx = cfg.hrrr.download_fxx if fxx is None else fxx
    levels = cfg.hrrr.download_levels if levels is None else levels
    try:
        from herbie import Herbie
    except ImportError:
        log.error("herbie not installed; pip install 'windfall[gfs]' to enable HRRR download")
        return []
    try:
        from herbie import HerbieLatest
    except ImportError:  # pragma: no cover - version-dependent
        from herbie import Herbie_latest as HerbieLatest

    dest = Path(cfg.hrrr.path)
    dest.mkdir(parents=True, exist_ok=True)

    if run_date is None:
        try:  # pragma: no cover - needs network + herbie
            run_date = HerbieLatest(
                model="hrrr", product="prs", fxx=0, save_dir=str(dest),
                priority=HERBIE_SOURCES,
            ).date
        except Exception:
            log.exception("failed to find latest HRRR cycle; skipping HRRR download")
            return []
    log.info("downloading HRRR cycle=%s fxx=%s", run_date, fxx)

    out = []
    for fh in fxx:  # pragma: no cover - needs network + herbie
        if should_stop is not None and should_stop():
            log.info("HRRR download stopped early (%d of %d files)", len(out), len(fxx))
            return out    # partial cycle: skip the prune
        try:
            # staged + promoted like download_gfs_cycle: readers never see a
            # file Herbie is still streaming byte ranges into
            h = Herbie(run_date, model="hrrr", product="prs", fxx=fh,
                       save_dir=str(staging_dir(dest)),
                       priority=HERBIE_SOURCES)
            if h.idx is None:
                # Cycle files publish sequentially; later fxx lag f00 by
                # minutes, and subset downloads need the .idx sidecar.
                log.info("HRRR fxx=%dh not published yet; skipping until next poll", fh)
                continue
            final = staged_target(h, levels, dest)
            if final is not None and final.exists():
                out.append(final)     # this cycle hour is already promoted
                continue
            local = promote_staged(h.download(levels, overwrite=True), dest)
            log.info("downloaded HRRR fxx=%dh -> %s", fh, local)
            out.append(local)
        except Exception:
            log.exception("failed to download HRRR fxx=%dh", fh)
    if out and not pinned:  # pragma: no cover - needs network + herbie
        from .gfs import prune_grib_cache, prune_staging
        prune_grib_cache(dest, cfg.hrrr.keep_hours)
        prune_staging(dest, cfg.hrrr.keep_hours)
    return out


def make_hrrr_source(cfg: Config) -> GFSWindSource | None:
    """Return an HRRR source if enabled and the cache dir exists, else None."""
    if not cfg.hrrr.enabled:
        return None
    if not Path(cfg.hrrr.path).exists():
        log.warning("HRRR enabled but path %s missing; HRRR source disabled",
                    cfg.hrrr.path)
        return None
    return HerbieHRRRSource(cfg)


def make_wind_source(cfg: Config) -> GFSWindSource | None:
    """The model wind source the predictor should use: HRRR-over-GFS when both
    are wired, either alone otherwise, None when neither."""
    gfs = make_gfs_source(cfg)
    hrrr = make_hrrr_source(cfg)
    if hrrr is None:
        return gfs
    if gfs is None:
        log.warning("HRRR without GFS: winds above ~%.0f km clamp to the HRRR "
                    "ceiling - enable GFS for the upper column",
                    cfg.hrrr.ceiling_m / 1000.0)
        return hrrr
    return CompositeWindSource(hrrr, gfs, ceiling_m=cfg.hrrr.ceiling_m,
                               ramp_m=cfg.hrrr.blend_ramp_m)
