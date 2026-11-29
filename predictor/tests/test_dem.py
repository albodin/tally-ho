"""Tests for DEM terrain termination.

The rasterio-backed lookups need real GLO-30 tiles and are not exercised here;
we test tile naming, the offline fallbacks, the factory degrade path, and that a
synthetic terrain actually moves the predicted landing (the terrain win)."""

import json

import pytest

from windfall.config import Config, DEMConfig
from windfall.dem import (
    CallableGround,
    FlatGround,
    ReloadableGround,
    download_dem_tiles,
    make_ground_model,
    tile_name,
    tiles_for_bbox,
)
from windfall.geo import BBox
from windfall.replay import replay_messages
from tests.conftest import fast_ensemble_cfg, simulate_flight


def test_tile_name_positive():
    assert tile_name(45.3, 7.8) == "Copernicus_DSM_COG_10_N45_00_E007_00_DEM"


def test_tile_name_negative():
    assert tile_name(-1.2, -3.5) == "Copernicus_DSM_COG_10_S02_00_W004_00_DEM"


def test_tiles_for_bbox():
    names = tiles_for_bbox(BBox(44.5, 6.5, 45.5, 7.5))
    # spans lat 44..45, lon 6..7 → 4 tiles
    assert len(names) == 4
    assert "Copernicus_DSM_COG_10_N44_00_E006_00_DEM" in names
    assert "Copernicus_DSM_COG_10_N45_00_E007_00_DEM" in names


def test_flat_ground():
    g = FlatGround(123.0)
    assert g(45, 7) == 123.0


def test_callable_ground():
    g = CallableGround(lambda lat, lon: lat * 10)
    assert g(4, 0) == 40


def test_factory_degrades_to_flat_when_disabled():
    g = make_ground_model(DEMConfig(enabled=False))
    assert isinstance(g, FlatGround)


def test_factory_degrades_to_flat_when_path_missing():
    g = make_ground_model(DEMConfig(enabled=True, path="/no/such/dem/dir"))
    assert isinstance(g, FlatGround)


def test_terrain_changes_landing_and_eta():
    # Flight that lands over high terrain: ground at 1500 m must terminate the
    # descent above where flat sea level would, shortening time-of-flight.
    f = simulate_flight(serial="TERR1", ground_alt=1500.0, burst_alt=20000)
    cfg = fast_ensemble_cfg()
    sea = replay_messages(f.frames, cfg=cfg, ground_fn=FlatGround(0.0))
    hill = replay_messages(f.frames, cfg=cfg, ground_fn=FlatGround(1500.0))
    # With ground at 1500 m, predictions terminate sooner → shorter sim time
    assert hill.records[0].sim_seconds < sea.records[0].sim_seconds
    # And the hill prediction (correct ground) matches truth better than sea
    assert hill.final_error_km < sea.final_error_km


# ---- bounds-indexed tile sets (3DEP-style) ----------------------------------

class _FakeInv:
    def __init__(self, left, top, res):
        self.left, self.top, self.res = left, top, res
        # The same mapping as its six affine coefficients (col = a*lon + b*lat
        # + c, row = d*lon + e*lat + f) - _ResidentTile keeps these, so without
        # them every fake silently fell back to per-point reads and the
        # resident-tile tests exercised nothing.
        self.a, self.b, self.c = 1.0 / res, 0.0, -left / res
        self.d, self.e, self.f = 0.0, -1.0 / res, top / res

    def __mul__(self, xy):
        lon, lat = xy
        return ((lon - self.left) / self.res, (self.top - lat) / self.res)


class _FakeTransform:
    def __init__(self, left, top, res):
        self._inv = _FakeInv(left, top, res)

    def __invert__(self):
        return self._inv


class _FakeRaster:
    def __init__(self, left, bottom, right, top, res_deg, elevation,
                 geographic=True, n=12):
        import numpy as np
        from types import SimpleNamespace
        self.bounds = SimpleNamespace(left=left, bottom=bottom, right=right, top=top)
        self.res = (res_deg, res_deg)
        self.crs = SimpleNamespace(is_geographic=geographic)
        self.width = self.height = n
        self.nodata = None
        self.transform = _FakeTransform(left, top, res_deg)
        self._grid = np.full((n, n), float(elevation))

    def read(self, band, window):
        (r0, r1), (c0, c1) = window
        return self._grid[r0:r1, c0:c1]

    def close(self):
        pass


def _fake_tileset(tmp_path):
    """Two overlapping tiles (coarse 1800 m, fine 1200 m), one projected-CRS
    impostor, and the opener mapping filenames to fakes."""
    fakes = {
        "coarse.tif": _FakeRaster(6.0, 44.0, 8.0, 46.0, 1 / 1200.0, 1800.0, n=2400),
        "fine.tif": _FakeRaster(6.8, 44.8, 7.2, 45.2, 1 / 10800.0, 1200.0, n=4320),
        "utm.tif": _FakeRaster(6.0, 44.0, 8.0, 46.0, 1 / 1200.0, 999.0,
                               geographic=False, n=2400),
    }
    for name in fakes:
        (tmp_path / name).touch()
    return lambda p: fakes.get(str(p).rsplit("/", 1)[-1])


def test_indexed_dem_picks_finest_covering_tile(tmp_path):
    from windfall.dem import IndexedDEM

    dem = IndexedDEM(str(tmp_path), opener=_fake_tileset(tmp_path))
    # inside both tiles → the finer one wins; the projected impostor is skipped
    assert dem(45.0, 7.0) == pytest.approx(1200.0)
    # only the coarse tile covers this point
    assert dem(44.2, 6.2) == pytest.approx(1800.0)
    # outside everything → fallback
    assert dem(50.0, 20.0) == 0.0
    # memoised repeat lookups stay consistent
    assert dem(45.0, 7.0) == pytest.approx(1200.0)


def test_indexed_dem_empty_dir_falls_back(tmp_path):
    from windfall.dem import IndexedDEM

    dem = IndexedDEM(str(tmp_path), fallback_elevation_m=42.0,
                     opener=lambda p: None)
    assert dem(45.0, 7.0) == 42.0


def test_detect_source(tmp_path):
    from windfall.dem import detect_source

    (tmp_path / "N40_tile.tif").touch()
    assert detect_source(tmp_path) == "tiles"
    (tmp_path / "Copernicus_DSM_COG_10_N40_00_W112_00_DEM.tif").touch()
    assert detect_source(tmp_path) == "glo30"


# ---- auto-download + runtime reload ------------------------------------------

_BOX_2X2 = BBox(44.5, 6.5, 45.5, 7.5)   # spans lat 44..45, lon 6..7 → 4 tiles
_OCEAN = "Copernicus_DSM_COG_10_N44_00_E006_00_DEM"


def test_download_dem_tiles_fetches_missing_and_remembers_404(tmp_path):
    calls: list[str] = []

    def fetch(url, dest):
        calls.append(url)
        if _OCEAN in url:
            return False          # 404: ocean-only square, no tile exists
        dest.write_bytes(b"tile")
        return True

    cfg = DEMConfig(path=str(tmp_path / "dem"))
    skip: set[str] = set()
    new = download_dem_tiles(cfg, _BOX_2X2, skip=skip, fetch=fetch)

    assert len(new) == 3 and _OCEAN not in new
    for name in new:
        assert (tmp_path / "dem" / f"{name}.tif").read_bytes() == b"tile"
    assert skip == {_OCEAN}
    # the URL template is applied per tile name
    assert all(u.startswith("https://copernicus-dem-30m") for u in calls)
    # no .part leftovers, including for the 404
    assert not list((tmp_path / "dem").glob("*.part"))

    # second pass: everything on disk or known-absent → zero fetches
    calls.clear()
    assert download_dem_tiles(cfg, _BOX_2X2, skip=skip, fetch=fetch) == []
    assert calls == []


def test_download_dem_tiles_absent_list_survives_restart(tmp_path):
    calls: list[str] = []

    def fetch(url, dest):
        calls.append(url)
        if _OCEAN in url:
            return False
        dest.write_bytes(b"tile")
        return True

    cfg = DEMConfig(path=str(tmp_path / "dem"))
    download_dem_tiles(cfg, _BOX_2X2, skip=set(), fetch=fetch)
    absent_file = tmp_path / "dem" / "absent_tiles.json"
    assert json.loads(absent_file.read_text()) == [_OCEAN]
    # atomic write: no .part leftovers (also guards the tile downloads)
    assert not list((tmp_path / "dem").glob("*.part"))

    # "restart": a fresh skip set - the persisted 404 is merged in, not re-fetched
    calls.clear()
    skip: set[str] = set()
    assert download_dem_tiles(cfg, _BOX_2X2, skip=skip, fetch=fetch) == []
    assert calls == []
    assert _OCEAN in skip


def test_download_dem_tiles_absent_saved_even_when_pass_aborts(tmp_path):
    # 404s persist as discovered: a pass that dies partway (here the
    # unwritable-dir abort) keeps the ocean squares found before the failure
    def fetch(url, dest):
        if _OCEAN in url:
            return False
        raise PermissionError(13, "Permission denied", str(dest))

    # single worker: the ocean 404 (first in tile order) lands before the abort
    cfg = DEMConfig(path=str(tmp_path / "dem"), download_workers=1)
    assert download_dem_tiles(cfg, _BOX_2X2, fetch=fetch) == []
    assert json.loads((tmp_path / "dem" / "absent_tiles.json").read_text()) == [_OCEAN]


def test_download_dem_tiles_logs_roi_progress(tmp_path, caplog):
    def fetch(url, dest):
        if _OCEAN in url:
            return False
        dest.write_bytes(b"tile")
        return True

    # single worker: deterministic tile order, so the ratios are exact
    cfg = DEMConfig(path=str(tmp_path / "dem"), download_workers=1)
    import logging

    with caplog.at_level(logging.INFO, logger="windfall.dem"):
        download_dem_tiles(cfg, _BOX_2X2, fetch=fetch)
    got = [r.getMessage() for r in caplog.records
           if r.getMessage().startswith("downloaded DEM tile ")]
    # the ocean square is hit first (lat/lon-ascending order) and drops out of
    # the denominator, so the three land tiles count up to a complete 3/3
    assert [m[m.index("("):] for m in got] == [
        "(1/3 for ROI)", "(2/3 for ROI)", "(3/3 for ROI)"]


def test_download_dem_tiles_corrupt_absent_list_is_rebuilt(tmp_path):
    dem = tmp_path / "dem"
    dem.mkdir()
    (dem / "absent_tiles.json").write_text("{not json")

    def fetch(url, dest):
        if _OCEAN in url:
            return False
        dest.write_bytes(b"tile")
        return True

    cfg = DEMConfig(path=str(dem))
    # corrupt file reads as empty (one extra 404 round) and is rewritten intact
    assert len(download_dem_tiles(cfg, _BOX_2X2, fetch=fetch)) == 3
    assert json.loads((dem / "absent_tiles.json").read_text()) == [_OCEAN]


def test_download_dem_tiles_parallel_workers_fetch_concurrently(tmp_path):
    import threading

    # releases only when two fetches are in flight at once: a sequential
    # implementation trips the timeout, breaks the barrier, and downloads nothing
    barrier = threading.Barrier(2, timeout=10)

    def fetch(url, dest):
        barrier.wait()
        if _OCEAN in url:
            return False
        dest.write_bytes(b"tile")
        return True

    cfg = DEMConfig(path=str(tmp_path / "dem"), download_workers=4)
    new = download_dem_tiles(cfg, _BOX_2X2, fetch=fetch)
    assert len(new) == 3
    assert json.loads((tmp_path / "dem" / "absent_tiles.json").read_text()) == [_OCEAN]


def test_download_dem_tiles_no_roi_is_a_noop(tmp_path):
    cfg = DEMConfig(path=str(tmp_path / "dem"))
    assert download_dem_tiles(cfg, None, fetch=lambda u, d: True) == []
    assert not (tmp_path / "dem").exists()   # not even the dir is created


def test_download_dem_tiles_unwritable_dir_aborts_pass_quietly(tmp_path, caplog):
    # An unwritable DEM dir (bind-mount ownership mismatch) fails every tile
    # identically: one actionable error line, pass aborted - not a traceback
    # per tile per pass.
    calls = []

    def denied(url, dest):
        calls.append(url)
        raise PermissionError(13, "Permission denied", str(dest))

    cfg = DEMConfig(path=str(tmp_path), download_workers=1)
    import logging

    with caplog.at_level(logging.ERROR, logger="windfall.dem"):
        assert download_dem_tiles(cfg, _BOX_2X2, fetch=denied) == []
    assert len(calls) == 1                      # aborted after the first tile
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "not writable" in errors[0].getMessage()


def test_download_dem_tiles_transient_error_retries_next_pass(tmp_path):
    def boom(url, dest):
        dest.write_bytes(b"trunc")   # partial write before the failure
        raise OSError("network down")

    cfg = DEMConfig(path=str(tmp_path))
    skip: set[str] = set()
    box = BBox(45.2, 7.2, 45.3, 7.3)   # single tile
    assert download_dem_tiles(cfg, box, skip=skip, fetch=boom) == []
    assert skip == set()               # NOT recorded as absent - retried later
    assert list(tmp_path.iterdir()) == []   # partial .part cleaned up

    # the retry (network back) succeeds
    def ok(url, dest):
        dest.write_bytes(b"tile")
        return True

    assert len(download_dem_tiles(cfg, box, skip=skip, fetch=ok)) == 1


def test_reloadable_ground_picks_up_downloaded_tiles(tmp_path, monkeypatch):
    # Startup with no DEM dir → flat ground; after tiles arrive (the in-app
    # downloader's job), reload() swaps in a real GLO-30 model without the
    # tracker/predictor ever seeing a new ground_fn object. rasterio is stubbed
    # so the factory's import gate passes in environments without it.
    import sys
    import types

    monkeypatch.setitem(sys.modules, "rasterio", types.ModuleType("rasterio"))
    cfg = DEMConfig(path=str(tmp_path / "dem"))
    g = ReloadableGround(cfg)
    assert isinstance(g._model, FlatGround)
    assert g(45.0, 7.0) == 0.0

    (tmp_path / "dem").mkdir()
    (tmp_path / "dem" / "Copernicus_DSM_COG_10_N45_00_E007_00_DEM.tif").touch()
    g.reload()

    from windfall.dem import CopernicusDEM

    assert isinstance(g._model, CopernicusDEM)   # auto-detected as glo30


class _GradientRaster(_FakeRaster):
    """A fake tile whose elevation varies per cell, so bilinear interpolation
    is observable - the flat fakes above return the same number whatever the
    sampler does, and can't tell two implementations apart."""

    def __init__(self, left, bottom, right, top, res_deg, n=64, nodata=None):
        import numpy as np
        super().__init__(left, bottom, right, top, res_deg, 0.0, n=n)
        self.nodata = nodata
        rows, cols = np.mgrid[0:n, 0:n]
        self._grid = (100.0 + 7.5 * rows + 3.25 * cols).astype(float)
        if nodata is not None:
            self._grid[0, 0] = nodata          # a lone hole
            self._grid[n - 1, :] = nodata      # a fully-dead row of blocks

    def read(self, band, window=None):
        if window is None:                     # whole-tile read (resident cache)
            return self._grid
        (r0, r1), (c0, c1) = window
        return self._grid[r0:r1, c0:c1]


def _gradient_dem(tmp_path, tile_cache_mb, nodata=None, fallback=0.0):
    from windfall.dem import IndexedDEM

    raster = _GradientRaster(6.0, 44.0, 8.0, 46.0, 2 / 64.0, n=64, nodata=nodata)
    (tmp_path / "grad.tif").touch()
    return IndexedDEM(str(tmp_path), fallback_elevation_m=fallback,
                      opener=lambda p: raster, tile_cache_mb=tile_cache_mb)


_GRAD_POINTS = [(44.05 + 0.031 * i, 6.05 + 0.047 * i) for i in range(40)]


def test_ground_batch_matches_scalar_lookups(tmp_path):
    """batch() returns exactly what the same points asked one at a time
    return - including how cell memoisation quantises them - so switching the
    ensemble to batched lookups changes speed and nothing else."""
    lats = [la for la, _ in _GRAD_POINTS]
    lons = [lo for _, lo in _GRAD_POINTS]
    scalar = _gradient_dem(tmp_path, tile_cache_mb=64.0)
    want = [scalar(la, lo) for la, lo in _GRAD_POINTS]

    batched = _gradient_dem(tmp_path, tile_cache_mb=64.0)
    got = batched.batch(lats, lons)

    assert list(got) == pytest.approx(want)
    assert len(set(want)) > 1, "gradient tile should give varying elevations"


def test_resident_tile_matches_per_point_reads(tmp_path):
    """The RAM-resident numpy sampler agrees with the rasterio windowed read
    it replaces; tile_cache_mb = 0 keeps the old path available."""
    lats = [la for la, _ in _GRAD_POINTS]
    lons = [lo for _, lo in _GRAD_POINTS]
    resident = _gradient_dem(tmp_path, tile_cache_mb=64.0).batch(lats, lons)
    windowed = _gradient_dem(tmp_path, tile_cache_mb=0.0).batch(lats, lons)
    assert list(resident) == pytest.approx(list(windowed))


def test_resident_tile_handles_nodata_like_windowed_reads(tmp_path):
    """Blocks with some nodata corners take the good corners' mean; blocks with
    none left fall back - both paths agreeing, as the flat-earth fallback for a
    fully-dead block is what stops a hole becoming a landing at 0 m."""
    pts = [(44.0 + 0.02 * i, 6.0 + 0.013 * i) for i in range(50)]
    pts += [(45.999, 7.999), (44.001, 6.001)]     # the dead row and the hole
    lats = [la for la, _ in pts]
    lons = [lo for _, lo in pts]
    resident = _gradient_dem(tmp_path, 64.0, nodata=-9999.0, fallback=-1.0)
    windowed = _gradient_dem(tmp_path, 0.0, nodata=-9999.0, fallback=-1.0)
    assert list(resident.batch(lats, lons)) == pytest.approx(
        list(windowed.batch(lats, lons)))


def test_memo_rotation_bounds_the_cache(tmp_path):
    """The memo retires a whole generation instead of popping the oldest key
    per insert: popping the first key of a dict repeatedly leaves tombstones
    that next(iter(...)) must walk, which measured 92 us a call once the
    ensemble asked for ~800k elevations."""
    dem = _gradient_dem(tmp_path, tile_cache_mb=64.0)
    dem._MEMO_MAX = 100
    for i in range(1000):
        dem(44.0 + i * 1e-4, 6.0 + i * 1e-4)
    assert len(dem._memo) <= dem._MEMO_MAX
    assert len(dem._memo_old) <= dem._MEMO_MAX
    # a point just memoised is still served from the live generation
    assert dem(44.0 + 999e-4, 6.0 + 999e-4) == pytest.approx(
        dem.batch([44.0 + 999e-4], [6.0 + 999e-4])[0])


def test_tile_cache_evicts_by_bytes(tmp_path):
    """The resident set is bounded by dem.tile_cache_mb, not tile count."""
    from windfall.dem import IndexedDEM

    rasters = {
        f"t{i}.tif": _GradientRaster(6.0 + 3 * i, 44.0, 8.0 + 3 * i, 46.0,
                                     2 / 64.0, n=64)
        for i in range(4)
    }
    for name in rasters:
        (tmp_path / name).touch()
    one_tile_mb = 64 * 64 * 8 / 1e6
    dem = IndexedDEM(str(tmp_path),
                     opener=lambda p: rasters.get(str(p).rsplit("/", 1)[-1]),
                     tile_cache_mb=one_tile_mb * 2.5)
    for i in range(4):
        dem.batch([45.0], [6.5 + 3 * i])
    assert len(dem._tile_arrays) <= 2
    assert dem._tile_bytes <= one_tile_mb * 2.5 * 1e6


# ---- the tile store (decode once, mmap everywhere) ---------------------------

def _named_gradient_dem(tmp_path, tile_cache_mb=64.0, nodata=None,
                        tile_store=True):
    """A gradient DEM whose fake dataset carries a real on-disk ``name`` -
    what the tile store keys its sidecar and source stamp on."""
    from windfall.dem import IndexedDEM

    tif = tmp_path / "grad.tif"
    if not tif.exists():
        tif.write_bytes(b"pretend-geotiff")
    raster = _GradientRaster(6.0, 44.0, 8.0, 46.0, 2 / 64.0, n=64,
                             nodata=nodata)
    raster.name = str(tif)
    return IndexedDEM(str(tmp_path), opener=lambda p: raster,
                      tile_cache_mb=tile_cache_mb, tile_store=tile_store)


def test_tile_store_writes_sidecar_and_maps_it(tmp_path):
    lats = [la for la, _ in _GRAD_POINTS]
    lons = [lo for _, lo in _GRAD_POINTS]
    plain = _named_gradient_dem(tmp_path, tile_store=False).batch(lats, lons)

    dem = _named_gradient_dem(tmp_path)
    stored = dem.batch(lats, lons)
    assert (tmp_path / "grad.tif.dem").is_dir()     # sidecar written
    tile = next(iter(dem._tile_arrays.values()))
    assert tile.mmapped
    assert dem._tile_bytes == 0                     # mapped tiles weigh nothing
    assert stored == pytest.approx(plain.tolist())

    # a second consumer (another process, in production) maps the same sidecar
    again = _named_gradient_dem(tmp_path)
    assert again.batch(lats, lons) == pytest.approx(plain.tolist())
    assert next(iter(again._tile_arrays.values())).mmapped


def test_tile_store_preserves_nodata_handling(tmp_path):
    lats = [44.02, 45.99]                            # near the dead row/hole
    lons = [6.02, 7.99]
    plain = _named_gradient_dem(tmp_path, nodata=-9999.0,
                                tile_store=False).batch(lats, lons)
    stored = _named_gradient_dem(tmp_path, nodata=-9999.0).batch(lats, lons)
    assert stored == pytest.approx(plain.tolist())


def test_tile_store_unwritable_falls_back_to_ram(tmp_path, monkeypatch):
    import windfall.mmstore as mmstore

    monkeypatch.setattr(mmstore, "save_dir", lambda *a, **k: False)
    lats = [la for la, _ in _GRAD_POINTS]
    lons = [lo for _, lo in _GRAD_POINTS]
    plain = _named_gradient_dem(tmp_path, tile_store=False).batch(lats, lons)
    dem = _named_gradient_dem(tmp_path)
    assert dem.batch(lats, lons) == pytest.approx(plain.tolist())
    tile = next(iter(dem._tile_arrays.values()))
    assert not tile.mmapped                          # RAM tile, budget applies
    assert dem._tile_bytes == tile.nbytes


def test_tile_store_stale_after_tile_change(tmp_path):
    lats = [la for la, _ in _GRAD_POINTS]
    lons = [lo for _, lo in _GRAD_POINTS]
    _named_gradient_dem(tmp_path).batch(lats, lons)  # writes the sidecar
    (tmp_path / "grad.tif").write_bytes(b"a different, re-downloaded tile!")
    dem = _named_gradient_dem(tmp_path)
    got = dem.batch(lats, lons)                      # stale sidecar rejected
    assert got == pytest.approx(
        _named_gradient_dem(tmp_path, tile_store=False).batch(lats, lons).tolist())
    assert next(iter(dem._tile_arrays.values())).mmapped   # re-written, re-mapped


# ---- corrupt / hostile tiles never raise into a ground lookup ---------------

class _ExplodingRaster(_GradientRaster):
    """A tile that opens but fails on every read - a truncated GeoTIFF whose
    header parses but whose data blocks are missing."""

    def read(self, band, window=None):
        raise OSError("TIFFReadEncodedTile: read error")


@pytest.mark.parametrize("cache_mb", [64.0, 0.0])
def test_unreadable_tile_falls_back_instead_of_raising(tmp_path, caplog, cache_mb):
    from windfall.dem import IndexedDEM

    raster = _ExplodingRaster(6.0, 44.0, 8.0, 46.0, 2 / 64.0, n=64)
    (tmp_path / "bad.tif").touch()
    dem = IndexedDEM(str(tmp_path), fallback_elevation_m=-1.0,
                     opener=lambda p: raster, tile_cache_mb=cache_mb)
    with caplog.at_level("WARNING", logger="windfall.dem"):
        assert dem(45.0, 7.0) == -1.0
        assert list(dem.batch([45.0, 45.1], [7.0, 7.1])) == [-1.0, -1.0]
        assert dem(45.2, 7.2) == -1.0
    # logged once, not per lookup
    assert sum("fallback elevation there" in r.getMessage()
               for r in caplog.records) == 1


def test_open_failure_falls_back_instead_of_raising(tmp_path):
    from windfall.dem import IndexedDEM

    calls = {"n": 0}

    def opener(p):
        calls["n"] += 1
        if calls["n"] == 1:                       # the index scan succeeds...
            return _GradientRaster(6.0, 44.0, 8.0, 46.0, 2 / 64.0, n=64)
        raise RuntimeError("not recognized as a supported file format")

    (tmp_path / "t.tif").touch()
    dem = IndexedDEM(str(tmp_path), fallback_elevation_m=-2.0, opener=opener)
    assert dem(45.0, 7.0) == -2.0                 # ...the lookup's open doesn't


def test_resident_tile_treats_nan_pixels_as_holes(tmp_path):
    """A float raster with NaN voids and no nodata tag: the resident sampler
    must not return NaN ground (a descent would never reach it)."""
    import math

    from windfall.dem import IndexedDEM

    raster = _GradientRaster(6.0, 44.0, 8.0, 46.0, 2 / 64.0, n=64)
    raster._grid[10:12, 10:12] = float("nan")     # a fully-void 2x2 block
    raster._grid[20, 20] = float("nan")           # a lone void
    (tmp_path / "nan.tif").touch()
    pts = [(44.0 + 0.02 * i, 6.0 + 0.013 * i) for i in range(50)]
    pts += [(46.0 - 10.5 * 2 / 64.0, 6.0 + 10.5 * 2 / 64.0)]
    lats = [la for la, _ in pts]
    lons = [lo for _, lo in pts]
    resident = IndexedDEM(str(tmp_path), fallback_elevation_m=-1.0,
                          opener=lambda p: raster, tile_cache_mb=64.0)
    windowed = IndexedDEM(str(tmp_path), fallback_elevation_m=-1.0,
                          opener=lambda p: raster, tile_cache_mb=0.0)
    got = list(resident.batch(lats, lons))
    assert not any(math.isnan(v) for v in got)
    assert got == pytest.approx(list(windowed.batch(lats, lons)))


class _Resp:
    def __init__(self, body: bytes, length: int | None):
        import io
        self._buf = io.BytesIO(body)
        self.headers = {} if length is None else {"Content-Length": str(length)}

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize("body,length,ok", [
    (b"II*\x00" + b"x" * 100, 104, True),
    (b"II*\x00" + b"x" * 50, 104, False),        # connection closed mid-body
    (b"<html>rate limited</html>", None, False),  # not a TIFF at all
])
def test_fetch_url_rejects_truncated_downloads(tmp_path, monkeypatch, body, length, ok):
    import urllib.request

    from windfall import dem as dem_mod

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda url, timeout=None: _Resp(body, length))
    dest = tmp_path / "t.tif.part"
    if ok:
        assert dem_mod._fetch_url("http://x/t.tif", dest) is True
    else:
        with pytest.raises(dem_mod.IncompleteDownload):
            dem_mod._fetch_url("http://x/t.tif", dest)


def test_truncated_download_is_not_promoted(tmp_path):
    """The pass discards a short tile and retries it next pass instead of
    renaming a partial file into place (where on_disk() would skip it
    forever)."""
    from windfall.dem import IncompleteDownload

    cfg = DEMConfig(path=str(tmp_path / "dem"), download_workers=1)
    box = BBox(45.2, 7.2, 45.4, 7.4)

    def short(url, part):
        part.write_bytes(b"II*\x00partial")
        raise IncompleteDownload("got 11 of 9999 bytes")

    assert download_dem_tiles(cfg, box, fetch=short) == []
    assert list((tmp_path / "dem").glob("*.tif*")) == []


def test_download_dem_tiles_stops_when_asked(tmp_path):
    cfg = DEMConfig(path=str(tmp_path / "dem"), download_workers=1)
    box = BBox(44.5, 6.5, 47.5, 9.5)          # several tiles
    fetched = []

    def fetch(url, part):
        fetched.append(url)
        part.write_bytes(b"II*\x00")
        return True

    stop = {"now": False}

    def fetch_then_stop(url, part):
        stop["now"] = True
        return fetch(url, part)

    new = download_dem_tiles(cfg, box, fetch=fetch_then_stop,
                             should_stop=lambda: stop["now"])
    assert len(fetched) == 1 and len(new) == 1
