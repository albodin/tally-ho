"""Terrain (DEM) termination.

We terminate the descent at true ground elevation rather than 0 m MSL - the
single biggest improvement over chasemapper-class predictors, decisive in
terrain.

The engine only needs a ``ground_fn(lat, lon) -> elevation_m``. Four
implementations:

* :class:`FlatGround` - constant elevation; the offline/test fallback.
* :class:`CallableGround` - wrap an arbitrary function (synthetic terrain).
* :class:`CopernicusDEM` - bilinear lookups into Copernicus **GLO-30** (30 m,
  global) 1°x1° tiles, resolved by their global naming scheme.
* :class:`IndexedDEM` - bilinear lookups into *any* geographic-CRS GeoTIFF
  tile set, indexed by each file's bounds: drop USGS **3DEP** 1/3-arc-second
  (10 m) tiles in the directory for Wasatch-grade terrain, or mix
  resolutions - the finest tile covering the point wins.

rasterio dataset handles are not thread-safe, so reads are lock-guarded and
opened datasets cached. :func:`make_ground_model` picks per
``dem.source`` (auto/glo30/tiles) when enabled, tiles are present and rasterio
is importable, else degrades to flat ground.

Both raster models sample whole resident tiles with numpy, and both expose
``batch(lats, lons)`` alongside the scalar call - an ensemble asks for ~100k
elevations per prediction, and a rasterio windowed read per point is ~340x the
cost of the vectorised sample. Batching applies cell memoisation exactly as
the scalar path does, so it changes speed and nothing else. With
``dem.tile_store`` (default) a decoded tile is written once as a ``.dem``
sidecar next to its GeoTIFF and memory-mapped by every process that needs it -
one physical copy machine-wide, reclaimable by the kernel, costing nothing
against ``dem.tile_cache_mb``; with the store off (or a read-only DEM mount)
tiles are held in RAM per process, LRU-evicted within the budget.

Tiles get on disk one of two ways: :func:`download_dem_tiles` pulls the GLO-30
tiles covering a bbox from the AWS Open Data mirror (the app runs it on an
in-app timer thread when ``dem.download_in_process``), or the user drops any
tile set in ``dem.path`` by hand. :class:`ReloadableGround` is the stable
``ground_fn`` handle the app hands the tracker/predictor - ``reload()`` re-runs
the factory so tiles that arrived after startup are picked up mid-flight.
"""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Callable

import numpy as np

from . import mmstore
from .config import DEMConfig
from .geo import BBox

log = logging.getLogger(__name__)


class FlatGround:
    """Constant ground elevation (offline fallback / sea-level baseline)."""

    def __init__(self, elevation_m: float = 0.0):
        self.elevation_m = elevation_m

    def __call__(self, lat: float, lon: float) -> float:
        return self.elevation_m

    def batch(self, lats, lons) -> np.ndarray:
        return np.full(len(lats), self.elevation_m, dtype=float)


class CallableGround:
    """Adapt any ``(lat, lon) -> elevation`` function to the ground interface."""

    def __init__(self, fn: Callable[[float, float], float]):
        self.fn = fn

    def __call__(self, lat: float, lon: float) -> float:
        return self.fn(lat, lon)

    def batch(self, lats, lons) -> np.ndarray:
        return np.array([self.fn(la, lo) for la, lo in zip(lats, lons)], dtype=float)


def tile_name(lat: float, lon: float) -> str:
    """Copernicus GLO-30 COG tile name covering (lat, lon).

    Tiles key on the integer-degree SW corner, e.g. (45.3, 7.8) -> the
    ``...N45_00_E007_00...`` tile."""
    ns_deg = math.floor(lat)
    ew_deg = math.floor(lon)
    ns = f"N{ns_deg:02d}" if ns_deg >= 0 else f"S{-ns_deg:02d}"
    ew = f"E{ew_deg:03d}" if ew_deg >= 0 else f"W{-ew_deg:03d}"
    return f"Copernicus_DSM_COG_10_{ns}_00_{ew}_00_DEM"


def tiles_for_bbox(box: BBox) -> list[str]:
    """Every GLO-30 tile name needed to cover ``box`` (for pre-fetch)."""
    names: list[str] = []
    lat = math.floor(box.min_lat)
    while lat <= math.floor(box.max_lat):
        lon = math.floor(box.min_lon)
        while lon <= math.floor(box.max_lon):
            names.append(tile_name(lat + 0.5, lon + 0.5))
            lon += 1
        lat += 1
    return names


def sample_bilinear(ds, lat: float, lon: float, fallback: float = 0.0) -> float:
    """Bilinear elevation read from an open (geographic-CRS) raster dataset.
    Uses the tuple window form, so test fakes don't need rasterio installed."""
    import numpy as np

    inv = ~ds.transform
    col_f, row_f = inv * (lon, lat)
    c0, r0 = int(math.floor(col_f)), int(math.floor(row_f))
    # clamp to valid 2x2 window
    c0 = min(max(c0, 0), ds.width - 2)
    r0 = min(max(r0, 0), ds.height - 2)
    block = ds.read(1, window=((r0, r0 + 2), (c0, c0 + 2))).astype("float64")
    nodata = ds.nodata
    if nodata is not None:
        block = np.where(block == nodata, np.nan, block)
    if np.all(np.isnan(block)):
        return fallback
    # bilinear weights from the fractional position within the cell
    fc = min(max(col_f - c0, 0.0), 1.0)
    fr = min(max(row_f - r0, 0.0), 1.0)
    w = np.array([[(1 - fr) * (1 - fc), (1 - fr) * fc],
                  [fr * (1 - fc), fr * fc]])
    vals = np.nan_to_num(block, nan=np.nanmean(block))
    return float(np.sum(w * vals))


class _ResidentTile:
    """One raster held whole in RAM and sampled with numpy.

    The vectorised twin of :func:`sample_bilinear` - same clamping, same
    nodata handling, same arithmetic, agreeing with it to ~1e-13 m - but
    reading from an array already in memory instead of a rasterio windowed
    read per point. The inverse affine is kept as its six coefficients so
    rotated rasters work too, though DEM grids are north-up in practice."""

    __slots__ = ("arr", "_ia", "_ib", "_ic", "_id", "_ie", "_if", "nodata",
                 "mmapped")

    def __init__(self, ds):
        self.arr = ds.read(1)
        inv = ~ds.transform
        self._ia, self._ib, self._ic = inv.a, inv.b, inv.c
        self._id, self._ie, self._if = inv.d, inv.e, inv.f
        nodata = getattr(ds, "nodata", None)
        self.nodata = float(nodata) if nodata is not None else None
        self.mmapped = False

    @classmethod
    def from_parts(cls, arr, inv: tuple, nodata: float | None,
                   mmapped: bool) -> "_ResidentTile":
        """Rebuild a tile from stored parts (see the tile store in
        ``_RasterGround._resident``) instead of a rasterio read."""
        t = cls.__new__(cls)
        t.arr = arr
        t._ia, t._ib, t._ic, t._id, t._ie, t._if = (float(x) for x in inv)
        t.nodata = float(nodata) if nodata is not None else None
        t.mmapped = mmapped
        return t

    @property
    def nbytes(self) -> int:
        return self.arr.nbytes

    @property
    def weight(self) -> int:
        """Cost against the tile budget: nothing when memory-mapped - those
        pages are shared, kernel-reclaimable page cache, not memory this
        process is holding."""
        return 0 if self.mmapped else self.arr.nbytes

    def sample(self, lats: np.ndarray, lons: np.ndarray,
               fallback: float) -> np.ndarray:
        h, w = self.arr.shape
        col_f = self._ia * lons + self._ib * lats + self._ic
        row_f = self._id * lons + self._ie * lats + self._if
        c0 = np.clip(np.floor(col_f), 0, w - 2).astype(np.intp)
        r0 = np.clip(np.floor(row_f), 0, h - 2).astype(np.intp)
        fc = np.clip(col_f - c0, 0.0, 1.0)
        fr = np.clip(row_f - r0, 0.0, 1.0)
        c1, r1 = c0 + 1, r0 + 1
        v00, v01 = self.arr[r0, c0], self.arr[r0, c1]
        v10, v11 = self.arr[r1, c0], self.arr[r1, c1]
        # NaN pixels are holes too (float rasters often encode voids that
        # way, nodata tag or not) - unmasked they would make the ground NaN,
        # so a descent never "reaches" it and integrates out its whole budget
        if self.nodata is not None or self.arr.dtype.kind == "f":
            block = np.stack((v00, v01, v10, v11)).astype(float)
            bad = np.isnan(block)
            if self.nodata is not None:
                bad |= block == self.nodata
            n_ok = (~bad).sum(axis=0)
            # nodata corners take the block's mean of the good ones, as
            # sample_bilinear's nan_to_num(nanmean) does; nansum/count avoids
            # numpy's all-NaN warning on a fully-nodata block
            mean = np.where(n_ok > 0,
                            np.where(bad, 0.0, block).sum(axis=0)
                            / np.maximum(n_ok, 1), 0.0)
            block = np.where(bad, mean, block)
            v00, v01, v10, v11 = block
            out = ((1.0 - fr) * ((1.0 - fc) * v00 + fc * v01)
                   + fr * ((1.0 - fc) * v10 + fc * v11))
            return np.where(n_ok == 0, fallback, out)
        return ((1.0 - fr) * ((1.0 - fc) * v00 + fc * v01)
                + fr * ((1.0 - fc) * v10 + fc * v11))


class _RasterGround:
    """Shared machinery of the two raster-backed ground models: per-cell
    memoisation, the RAM-resident tile cache, and the scalar/batch lookups.

    Subclasses supply the tile-resolution policy - ``_MEMO_SCALE`` (cells per
    degree, the raster's native resolution), ``_tile_key(lat, lon)`` naming the
    tile covering a point, and ``_dataset(key)`` opening it."""

    _MEMO_MAX = 200_000
    _MEMO_SCALE = 3600.0

    def _init_raster(self, fallback: float, tile_cache_mb: float,
                     tile_store: bool = True) -> None:
        self.fallback = fallback
        self._lock = threading.Lock()
        self._datasets: dict[str, object] = {}   # tile key -> open rasterio dataset
        # The integrator queries ground every step (thousands of reads per
        # prediction, re-run per telemetry frame), and consecutive steps often
        # fall in the same DEM cell. Memoise per native-resolution cell so
        # repeat lookups skip the raster entirely - and so that a batched
        # lookup returns exactly what a sequence of scalar ones would.
        self._memo: dict[tuple[int, int], float] = {}
        self._memo_old: dict[tuple[int, int], float] = {}
        self._tile_budget = max(0.0, tile_cache_mb) * 1e6
        self._tile_store = tile_store
        self._tile_arrays: dict[str, _ResidentTile] = {}
        self._tile_bytes = 0
        # Tiles that failed to read: ground lookups run on the ingest thread
        # (the tracker asks every descent frame), so a corrupt tile must
        # degrade to the fallback elevation - never raise into the caller.
        self._bad: set[str] = set()

    # ---- subclass hooks -----------------------------------------------------
    def _tile_key(self, lat: float, lon: float) -> str | None:
        raise NotImplementedError

    def _dataset(self, key: str):
        raise NotImplementedError

    def _tile_failed(self, key: str, exc: BaseException) -> None:
        """Retire a tile whose read raised: logged once, then every lookup
        over it takes the fallback (a reload - new tiles downloaded - retries
        it). Call under ``_lock``."""
        if key not in self._bad:
            log.warning("DEM tile %s unreadable (%s: %s); using %.0f m fallback "
                        "elevation there", key, type(exc).__name__, exc,
                        self.fallback)
        self._bad.add(key)
        tile = self._tile_arrays.pop(key, None)
        if tile is not None:
            self._tile_bytes -= tile.weight
        ds = self._datasets.pop(key, None)
        if ds is not None:
            try:
                ds.close()
            except Exception:
                pass

    def _open_dataset(self, key: str | None):
        """``_dataset(key)`` that never raises and skips retired tiles. Call
        under ``_lock``."""
        if key is None or key in self._bad:
            return None
        try:
            return self._dataset(key)
        except Exception as exc:
            self._tile_failed(key, exc)
            return None

    def _sample_tile(self, key: str, ds, lats: list, lons: list) -> list | None:
        """Elevations for points inside one tile, or None when the tile turns
        out unreadable (then retired - see ``_tile_failed``). Call under
        ``_lock``."""
        try:
            tile = self._resident(key, ds)
            if tile is None:
                return [sample_bilinear(ds, la, lo, fallback=self.fallback)
                        for la, lo in zip(lats, lons)]
            return tile.sample(np.array(lats, dtype=float),
                               np.array(lons, dtype=float),
                               self.fallback).tolist()
        except Exception as exc:
            self._tile_failed(key, exc)
            return None

    # ---- resident tiles -----------------------------------------------------
    def _resident(self, key: str, ds) -> _ResidentTile | None:
        """The resident array for a tile - memory-mapped from a ``.dem``
        sidecar when the tile store is on, else read whole into RAM. None when
        the cache is disabled or the read failed - callers fall back to
        per-point rasterio reads. Call under ``_lock``."""
        if self._tile_budget <= 0:
            return None
        tile = self._tile_arrays.pop(key, None)
        if tile is not None:
            self._tile_arrays[key] = tile        # LRU: a hit refreshes recency
            return tile
        tile = self._tile_from_store(ds) if self._tile_store else None
        if tile is None:
            try:
                tile = _ResidentTile(ds)
            except Exception:
                log.exception("could not read %s into memory; using per-point reads",
                              key)
                return None
            if self._tile_store:
                # Persist the decoded array so every other process (and the
                # next run) maps this one copy instead of re-reading its own.
                tile = self._tile_to_store(ds, tile) or tile
        while self._tile_arrays and self._tile_bytes + tile.weight > self._tile_budget:
            k, old = next(iter(self._tile_arrays.items()))
            del self._tile_arrays[k]
            self._tile_bytes -= old.weight
        self._tile_arrays[key] = tile
        self._tile_bytes += tile.weight
        return tile

    @staticmethod
    def _store_paths(ds) -> tuple[str, dict] | None:
        """``(sidecar dir, source stamp)`` for a dataset's tile store, or None
        when the dataset has no usable on-disk path (test fakes, VRTs)."""
        path = str(getattr(ds, "name", "") or "")
        if not path:
            return None
        stamp = mmstore.src_stamp(path)
        if not stamp:
            return None
        return path + ".dem", stamp

    def _tile_from_store(self, ds) -> _ResidentTile | None:
        got = self._store_paths(ds)
        if got is None:
            return None
        store, stamp = got
        loaded = mmstore.load_dir(store, expect=stamp)
        if loaded is None:
            return None
        meta, arrays = loaded
        try:
            return _ResidentTile.from_parts(arrays["arr"], meta["inv"],
                                            meta.get("nodata"), mmapped=True)
        except (KeyError, ValueError, TypeError):
            return None

    def _tile_to_store(self, ds, tile: _ResidentTile) -> _ResidentTile | None:
        got = self._store_paths(ds)
        if got is None:
            return None
        store, stamp = got
        with mmstore.locked(store + ".lock"):
            other = self._tile_from_store(ds)   # raced: map the winner's copy
            if other is not None:
                return other
            meta = {"inv": [tile._ia, tile._ib, tile._ic,
                            tile._id, tile._ie, tile._if],
                    "nodata": tile.nodata, **stamp}
            if not mmstore.save_dir(store, {"arr": tile.arr}, meta):
                return None                     # read-only mount: RAM tile it is
            return self._tile_from_store(ds)

    def _recall(self, cell: tuple[int, int]) -> float | None:
        """This cell's memoised elevation, from either generation."""
        hit = self._memo.get(cell)
        if hit is None:
            hit = self._memo_old.get(cell)
        return hit

    def _remember(self, cell: tuple[int, int], elev: float) -> None:
        """Memoise a cell, retiring the older half of the cache when full.

        Two generations rather than pop-oldest-on-insert: popping a dict's
        first key repeatedly leaves a growing run of tombstones that
        ``next(iter(...))`` must walk past, so each insert past the cap creeps
        toward O(n) - measured at 92 us a call and 61% of a whole prediction
        once the ensemble started asking for ~800k elevations. Rotating costs
        one dict drop per _MEMO_MAX inserts and keeps every other operation a
        plain dict hit."""
        if len(self._memo) >= self._MEMO_MAX:
            self._memo_old = self._memo
            self._memo = {}
        self._memo[cell] = elev

    def _cell(self, lat: float, lon: float) -> tuple[int, int]:
        return (int(lat * self._MEMO_SCALE), int(lon * self._MEMO_SCALE))

    # ---- lookups ------------------------------------------------------------
    def __call__(self, lat: float, lon: float) -> float:  # pragma: no cover - needs rasterio+tiles
        cell = self._cell(lat, lon)
        with self._lock:
            hit = self._recall(cell)
            if hit is not None:
                return hit
            key = self._tile_key(lat, lon)
            ds = self._open_dataset(key)
            if ds is None:
                return self.fallback
            vals = self._sample_tile(key, ds, [lat], [lon])
            if vals is None:
                return self.fallback     # not memoised: a reload may fix it
            elev = float(vals[0])
            self._remember(cell, elev)
            return elev

    def batch(self, lats, lons) -> np.ndarray:  # pragma: no cover - needs rasterio+tiles
        """Elevations for many points at once - one vectorised sample per tile
        touched, instead of a rasterio read per point.

        Memoisation is applied exactly as the scalar path applies it: the first
        point falling in a cell fixes that cell's value for every later point,
        within this batch and after it. So a batched descent lands where a
        per-point one does, to the bit - this buys speed only."""
        lat_l = np.asarray(lats, dtype=float).tolist()
        lon_l = np.asarray(lons, dtype=float).tolist()
        out = np.empty(len(lat_l), dtype=float)
        with self._lock:
            cells = []
            need: dict[tuple[int, int], int] = {}   # cell -> first point needing it
            for i, (la, lo) in enumerate(zip(lat_l, lon_l)):
                cell = self._cell(la, lo)
                cells.append(cell)
                hit = self._recall(cell)
                if hit is not None:
                    out[i] = hit
                else:
                    need.setdefault(cell, i)
            if need:
                fresh = self._sample_cells(need, lat_l, lon_l)
                for i, cell in enumerate(cells):
                    val = fresh.get(cell)
                    if val is not None:
                        out[i] = val
        return out

    def _sample_cells(self, need: dict, lat_l: list,
                      lon_l: list) -> dict:  # pragma: no cover - needs rasterio+tiles
        """One representative point per unseen cell, grouped so each tile is
        opened and sampled once. Cells over a missing tile take the fallback
        without being memoised - the tile may be downloaded later. Call under
        ``_lock``."""
        by_tile: dict[str | None, list[tuple[tuple[int, int], int]]] = {}
        for cell, i in need.items():
            by_tile.setdefault(self._tile_key(lat_l[i], lon_l[i]), []).append((cell, i))
        fresh: dict[tuple[int, int], float] = {}
        for key, items in by_tile.items():
            ds = self._open_dataset(key)
            vals = (self._sample_tile(key, ds, [lat_l[i] for _, i in items],
                                      [lon_l[i] for _, i in items])
                    if ds is not None else None)
            if vals is None:
                for cell, _ in items:
                    fresh[cell] = self.fallback
                continue
            for (cell, _), val in zip(items, vals):
                self._remember(cell, float(val))
                fresh[cell] = float(val)
        return fresh

    def close(self) -> None:  # pragma: no cover
        with self._lock:
            self._bad.clear()
            self._tile_arrays.clear()
            self._tile_bytes = 0
            for ds in self._datasets.values():
                try:
                    ds.close()
                except Exception:
                    pass
            self._datasets.clear()
            self._memo.clear()
            self._memo_old.clear()


class CopernicusDEM(_RasterGround):
    """Bilinear ground lookups into GLO-30 tiles via rasterio."""

    _MEMO_SCALE = 3600.0     # GLO-30's native 1-arcsec cell

    def __init__(self, path: str, fallback_elevation_m: float = 0.0,
                 tile_cache_mb: float = 2048.0, tile_store: bool = True):
        self.path = Path(path)
        self._missing: set[str] = set()
        self._init_raster(fallback_elevation_m, tile_cache_mb, tile_store)

    def _tile_key(self, lat: float, lon: float) -> str:
        return tile_name(lat, lon)

    def _dataset(self, key: str):  # pragma: no cover - needs rasterio+tiles
        return self._open(key)

    def _open(self, name: str):  # pragma: no cover - needs rasterio+tiles
        if name in self._datasets:
            return self._datasets[name]
        if name in self._missing:
            return None
        try:
            import rasterio  # lazy: only needed when a real DEM is configured
        except ImportError:
            log.warning("rasterio not installed; DEM disabled (pip install '.[dem]')")
            self._missing.add(name)
            return None
        candidates = [
            self.path / f"{name}.tif",
            self.path / name / f"{name}.tif",
        ]
        for cand in candidates:
            if cand.exists():
                try:
                    ds = rasterio.open(cand)
                except Exception as exc:
                    # truncated/corrupt file (e.g. a pre-validation partial
                    # download): move it aside so the downloader - which skips
                    # tiles already on disk - fetches a fresh copy
                    self._quarantine(cand, exc)
                    self._missing.add(name)
                    return None
                self._datasets[name] = ds
                return ds
        self._missing.add(name)
        return None

    @staticmethod
    def _quarantine(path: Path, exc: BaseException) -> None:  # pragma: no cover - needs rasterio
        bad = path.with_name(path.name + ".corrupt")
        try:
            path.replace(bad)
            log.warning("DEM tile %s unreadable (%s); moved aside to %s so the "
                        "next download pass re-fetches it", path.name, exc, bad.name)
        except OSError:
            log.warning("DEM tile %s unreadable (%s); using the fallback "
                        "elevation there", path.name, exc)


class IndexedDEM(_RasterGround):
    """Bounds-indexed bilinear lookups into an arbitrary GeoTIFF tile set.

    Built for USGS 3DEP 1/3-arc-second (10 m) 1°x1° tiles - a good pick
    for Wasatch terrain - but accepts any geographic-CRS rasters: the directory
    is scanned once, each file's bounds recorded, and a lookup opens (and
    caches) the finest-resolution tile covering the point. Projected-CRS files
    are skipped with a warning (use 3DEP's standard GeoTIFF product, which is
    geographic NAD83 ≈ WGS84 at DEM accuracy)."""

    _MEMO_SCALE = 10800.0    # 3DEP native resolution is 1/3 arcsec

    def __init__(self, path: str, fallback_elevation_m: float = 0.0, opener=None,
                 tile_cache_mb: float = 2048.0, tile_store: bool = True):
        self.path = Path(path)
        self._opener = opener            # injectable for tests; None → rasterio
        self._index_cache: list[tuple[tuple[float, float, float, float], float, str]] | None = None
        self._init_raster(fallback_elevation_m, tile_cache_mb, tile_store)

    def _open_raw(self, p):
        if self._opener is not None:
            return self._opener(p)
        try:
            import rasterio
        except ImportError:
            log.warning("rasterio not installed; DEM disabled (pip install '.[dem]')")
            return None
        try:
            return rasterio.open(p)
        except Exception:
            log.warning("unreadable raster %s; skipping", p)
            return None

    def _index(self) -> list:
        if self._index_cache is not None:
            return self._index_cache
        tiles = []
        for p in sorted(self.path.rglob("*")):
            if p.suffix.lower() not in (".tif", ".tiff"):
                continue
            ds = self._open_raw(p)
            if ds is None:
                continue
            crs = getattr(ds, "crs", None)
            if crs is not None and not getattr(crs, "is_geographic", True):
                log.warning("DEM tile %s is not in a geographic CRS; skipping "
                            "(use e.g. the 3DEP 1/3-arcsec GeoTIFF product)", p)
                ds.close()
                continue
            b = ds.bounds
            tiles.append(((b.left, b.bottom, b.right, b.top),
                          float(max(ds.res)), str(p)))
            ds.close()
        if not tiles:
            log.warning("no usable rasters under %s; flat fallback", self.path)
        else:
            log.info("indexed %d DEM tile(s) under %s", len(tiles), self.path)
        self._index_cache = tiles
        return tiles

    def _tile_for(self, lat: float, lon: float) -> str | None:
        best = None
        for (left, bottom, right, top), res, p in self._index():
            if left <= lon <= right and bottom <= lat <= top:
                if best is None or res < best[0]:
                    best = (res, p)
        return best[1] if best else None

    def _tile_key(self, lat: float, lon: float) -> str | None:
        return self._tile_for(lat, lon)

    def _dataset(self, key: str):
        ds = self._datasets.get(key)
        if ds is None:
            ds = self._open_raw(key)
            if ds is None:
                return None
            self._datasets[key] = ds
        return ds


def detect_source(path: Path) -> str:
    """'glo30' when GLO-30-named tiles are present, else 'tiles'."""
    for p in path.rglob("Copernicus_DSM_*"):
        return "glo30"
    return "tiles"


def make_ground_model(cfg: DEMConfig) -> Callable[[float, float], float]:
    """Return the best available ground model (degrade path)."""
    if not cfg.enabled:
        log.info("DEM disabled in config; using flat sea-level ground")
        return FlatGround(0.0)
    path = Path(cfg.path)
    if not path.exists():
        log.warning("DEM path %s missing; using flat sea-level ground", path)
        return FlatGround(0.0)
    try:
        import rasterio  # noqa: F401
    except ImportError:
        log.warning("rasterio not installed; using flat sea-level ground")
        return FlatGround(0.0)
    source = getattr(cfg, "source", "auto")
    if source == "auto":
        source = detect_source(path)
    cache_mb = getattr(cfg, "tile_cache_mb", 2048.0)
    store = getattr(cfg, "tile_store", True)
    if source == "tiles":
        return IndexedDEM(str(path), tile_cache_mb=cache_mb, tile_store=store)
    return CopernicusDEM(str(path), tile_cache_mb=cache_mb, tile_store=store)


class ReloadableGround:
    """Stable ``ground_fn`` handle whose backing model can be rebuilt at runtime.

    The tracker and predictor capture ``ground_fn`` once at construction, but
    the in-app DEM downloader adds tiles while they run. ``reload()`` re-runs
    :func:`make_ground_model` - re-detecting the source (an empty dir indexes
    as ``tiles``; the first downloaded GLO-30 tile flips it to ``glo30``) and
    dropping the old model's missing-tile/memo caches - so new tiles take
    effect without a restart."""

    def __init__(self, cfg: DEMConfig):
        self.cfg = cfg
        self._model = make_ground_model(cfg)

    def __call__(self, lat: float, lon: float) -> float:
        return self._model(lat, lon)

    def batch(self, lats, lons) -> np.ndarray:
        """Many elevations at once, through whatever model is current. Read
        ``_model`` once: a concurrent reload() must not split one batch across
        two models."""
        model = self._model
        fn = getattr(model, "batch", None)
        if fn is not None:
            return fn(lats, lons)
        return np.array([model(la, lo) for la, lo in zip(lats, lons)], dtype=float)

    def reload(self) -> None:
        old = self._model
        self._model = make_ground_model(self.cfg)
        self._close(old)

    def close(self) -> None:
        """Release the backing model's rasterio handles and resident tiles.

        Worth calling explicitly before a process exits: left to interpreter
        finalization, open GDAL datasets are torn down in an order that raises
        where nothing can report it any more, and a worker process ends its run
        printing bare ``Error in sys.excepthook`` pairs."""
        self._close(self._model)

    @staticmethod
    def _close(model) -> None:
        close = getattr(model, "close", None)
        if close is not None:
            close()


def _fetch_url(url: str, dest: Path) -> bool:
    """Stream ``url`` to ``dest``. True on success, False on 404 (the tile
    definitively doesn't exist - an ocean-only square), raise otherwise."""
    import shutil
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=60.0) as resp, dest.open("wb") as fh:
            shutil.copyfileobj(resp, fh, 256 * 1024)
            expected = resp.headers.get("Content-Length")
            written = fh.tell()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    # HTTPResponse.read(amt) returns b"" on a connection closed mid-body
    # rather than raising, so copyfileobj "succeeds" on a truncated tile -
    # which, renamed into place, is skipped by every later pass as already
    # on disk. Check the length (and the TIFF magic, against e.g. an HTML
    # error page) and raise, so the caller discards the .part and retries.
    _check_download(dest, written, expected)
    return True


_TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")   # classic + BigTIFF


class IncompleteDownload(OSError):
    """A fetched tile is shorter than advertised or not a TIFF at all."""


def _check_download(dest: Path, written: int, expected: str | None) -> None:
    if expected is not None:
        try:
            want = int(expected)
        except ValueError:
            want = None
        if want is not None and written != want:
            raise IncompleteDownload(
                f"{dest.name}: got {written} of {want} bytes")
    with dest.open("rb") as fh:
        head = fh.read(4)
    if head not in _TIFF_MAGIC:
        raise IncompleteDownload(f"{dest.name}: not a TIFF (starts {head!r})")


ABSENT_FILE = "absent_tiles.json"


def _load_absent(path: Path) -> set[str]:
    """Tile names recorded absent upstream; empty on any read/parse problem
    (worst case is one extra 404 round, re-recorded on the same pass)."""
    import json

    try:
        return {str(n) for n in json.loads(path.read_text())}
    except (OSError, ValueError, TypeError):
        return set()


def _save_absent(path: Path, absent: set[str]) -> bool:
    import json

    try:
        part = path.with_name(path.name + ".part")
        part.write_text(json.dumps(sorted(absent), indent=0) + "\n")
        part.replace(path)
        return True
    except OSError:
        log.warning("could not persist absent-tile list to %s; ocean squares "
                    "will be re-probed after a restart", path)
        return False


def download_dem_tiles(
    cfg: DEMConfig,
    box: BBox | None,
    *,
    skip: set[str] | None = None,
    fetch: Callable[[str, Path], bool] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[str]:
    """Download the GLO-30 tiles covering ``box`` into ``cfg.path``; returns the
    newly downloaded tile names. Shared by the in-app timer thread and any
    external scheduler. Idempotent: tiles already on disk (either GLO-30
    layout) are skipped, so once the ROI is covered every pass is a free
    existence check.

    ``skip`` is the caller's in-memory set of tiles absent upstream: a 404
    means an ocean-only square with no tile (sea-level fallback is correct
    there). New 404s are recorded in ``absent_tiles.json`` in the DEM dir as
    they are discovered (a restart even mid-pass keeps them) and merged back
    into ``skip`` each pass, so neither later passes nor restarts re-request
    them (delete the file to force a recheck, e.g. should
    Copernicus ever add coverage). Transient errors are logged and *not*
    recorded - the next pass retries. Fetches run on ``cfg.download_workers``
    threads (clamped 1..16). ``fetch`` is injectable for tests (it must be
    thread-safe if workers > 1); the default streams via urllib to a ``.part``
    file renamed into place, so a killed download never leaves a truncated
    .tif. ``should_stop()`` is polled before each tile: once true the
    remaining queue drains as no-ops, so a shutdown doesn't wait out a
    first pass over a big ROI (which can run for an hour)."""
    if box is None:
        log.debug("no capture ROI (no active subscribers); skipping DEM download")
        return []
    if fetch is None:
        fetch = _fetch_url
    if skip is None:
        skip = set()
    dest = Path(cfg.path)
    new: list[str] = []
    try:
        dest.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        log.error("DEM dir %s is not writable by this process (container runs "
                  "as its uid:gid - chown the host dir to match, or set "
                  "PUID/PGID); skipping DEM download pass", dest)
        return new
    absent_file = dest / ABSENT_FILE
    skip |= _load_absent(absent_file)
    absent_save_ok = True   # one warning per pass, not per ocean square

    def on_disk(name: str) -> bool:
        return (dest / f"{name}.tif").exists() or (dest / name / f"{name}.tif").exists()

    names = [n for n in tiles_for_bbox(box) if n not in skip]
    todo = [n for n in names if not on_disk(n)]
    # progress denominator: ROI tiles believed to exist upstream; 404s
    # discovered this pass drop out of it as they are found
    total = len(names)
    have = total - len(todo)
    lock = threading.Lock()
    abort = threading.Event()   # unwritable dir: fails every tile identically

    def fetch_one(name: str) -> None:
        nonlocal total, have, absent_save_ok
        if abort.is_set() or (should_stop is not None and should_stop()):
            return
        part = dest / f"{name}.tif.part"
        try:
            ok = fetch(cfg.download_url.format(name=name), part)
        except PermissionError:
            # one actionable line and no further fetches - not a traceback
            # (or a queue drain) per remaining tile
            with lock:
                if not abort.is_set():
                    abort.set()
                    log.error("DEM dir %s is not writable by this process "
                              "(container runs as its uid:gid - chown the host "
                              "dir to match, or set PUID/PGID); skipping DEM "
                              "download pass", dest)
            return
        except Exception:
            log.exception("DEM tile %s download failed; will retry next pass", name)
            part.unlink(missing_ok=True)
            return
        if not ok:
            part.unlink(missing_ok=True)
            with lock:
                skip.add(name)
                total -= 1
                log.info("no GLO-30 tile %s (ocean-only square); sea-level fallback there", name)
                # persist immediately - the first pass over a big ROI can run
                # for an hour, and a restart mid-pass must not re-probe these
                if absent_save_ok:
                    absent_save_ok = _save_absent(absent_file, skip)
            return
        part.replace(dest / f"{name}.tif")
        with lock:
            new.append(name)
            have += 1
            log.info("downloaded DEM tile %s (%d/%d for ROI)", name, have, total)

    if todo:
        from concurrent.futures import ThreadPoolExecutor

        workers = max(1, min(16, cfg.download_workers))
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="dem-fetch") as pool:
            list(pool.map(fetch_one, todo))
    if new:
        log.info("downloaded %d DEM tile(s) into %s", len(new), dest)
    return new
