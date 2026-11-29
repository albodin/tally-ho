"""Memory-management tests: the mmap array store, the GFS cube store, cache
weighting of mapped data, sidecar pruning, and worker budget splitting."""

import json
import os
from datetime import datetime, timezone

import numpy as np
import pytest

from windfall import mmstore
from windfall.config import Config, split_worker_budgets
from windfall.gfs import (
    WindCube,
    _CubeCache,
    cube_store_dir,
    load_cube_store,
    prune_grib_cache,
    save_cube_store,
)


# ---- the generic array store -------------------------------------------------

def test_mmstore_roundtrip_maps_arrays(tmp_path):
    arrays = {"a": np.arange(12.0).reshape(3, 4), "b": np.ones(5, dtype=np.float32)}
    assert mmstore.save_dir(tmp_path / "x.store", arrays, {"tag": "t"})
    loaded = mmstore.load_dir(tmp_path / "x.store")
    assert loaded is not None
    meta, got = loaded
    assert meta["tag"] == "t"
    np.testing.assert_array_equal(got["a"], arrays["a"])
    np.testing.assert_array_equal(got["b"], arrays["b"])
    # served memory-mapped, not copied - the whole point of the store
    assert all(isinstance(arr, np.memmap) for arr in got.values())
    assert not got["a"].flags.writeable


def test_mmstore_expect_mismatch_reads_as_absent(tmp_path):
    mmstore.save_dir(tmp_path / "x.store", {"a": np.zeros(2)}, {"src_size": 10})
    assert mmstore.load_dir(tmp_path / "x.store", expect={"src_size": 10}) is not None
    assert mmstore.load_dir(tmp_path / "x.store", expect={"src_size": 11}) is None


def test_mmstore_version_mismatch_reads_as_absent(tmp_path):
    mmstore.save_dir(tmp_path / "x.store", {"a": np.zeros(2)}, {})
    meta_path = tmp_path / "x.store" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["version"] = 999
    meta_path.write_text(json.dumps(meta))
    assert mmstore.load_dir(tmp_path / "x.store") is None


def test_mmstore_missing_dir_reads_as_absent(tmp_path):
    assert mmstore.load_dir(tmp_path / "nope.store") is None


def test_mmstore_unwritable_dir_returns_false(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    try:
        assert not mmstore.save_dir(ro / "x.store", {"a": np.zeros(2)}, {})
    finally:
        ro.chmod(0o755)


def test_mmstore_overwrites_stale_predecessor(tmp_path):
    mmstore.save_dir(tmp_path / "x.store", {"a": np.zeros(3)}, {"gen": 1})
    mmstore.save_dir(tmp_path / "x.store", {"a": np.ones(4)}, {"gen": 2})
    meta, got = mmstore.load_dir(tmp_path / "x.store")
    assert meta["gen"] == 2
    np.testing.assert_array_equal(got["a"], np.ones(4))


def test_mmstore_locked_is_usable_repeatedly(tmp_path):
    lock = tmp_path / "x.lock"
    for _ in range(2):
        with mmstore.locked(lock):
            pass
    assert lock.exists()


def test_src_stamp_of_missing_file_is_empty(tmp_path):
    assert mmstore.src_stamp(tmp_path / "nope") == {}
    (tmp_path / "yes").write_bytes(b"abc")
    stamp = mmstore.src_stamp(tmp_path / "yes")
    assert stamp["src_size"] == 3 and "src_mtime_ns" in stamp


# ---- the GFS cube store ------------------------------------------------------

_VT = datetime(2026, 7, 20, 6, 0, tzinfo=timezone.utc)


def _cube(temp: bool = True, pressure: bool = True) -> WindCube:
    lats = np.array([44.0, 45.0])
    lons = np.array([6.0, 7.0])
    heights = np.array([[[100.0, 120.0], [110.0, 130.0]],
                        [[5000.0, 5100.0], [5050.0, 5150.0]]])
    u = np.array([[[1.0, 2.0], [3.0, 4.0]], [[10.0, 11.0], [12.0, 13.0]]])
    v = -u
    return WindCube.from_grid(
        valid_time=_VT, lats=lats, lons=lons, heights=heights, u=u, v=v,
        temp_k=(u + 250.0) if temp else None,
        pressure_pa=[85000.0, 50000.0] if pressure else None,
    )


def _grib(tmp_path, name="subset_a__gfs.t06z.pgrb2.0p25.f003"):
    p = tmp_path / name
    p.write_bytes(b"grib-bytes")
    return p


def test_cube_store_roundtrip_is_mmapped_float32(tmp_path):
    grib = _grib(tmp_path)
    cube = _cube()
    assert save_cube_store(grib, cube)
    got = load_cube_store(grib)
    assert got is not None and got.mmapped
    assert got.valid_time == cube.valid_time
    assert got.u.dtype == np.float32
    for name in ("heights", "u", "v", "temp_k"):
        np.testing.assert_allclose(np.asarray(getattr(got, name)),
                                   getattr(cube, name), rtol=1e-6)
    np.testing.assert_allclose(got.pressure_pa, cube.pressure_pa)
    # and it interpolates like the original
    np.testing.assert_allclose(got.wind_at(44.5, 6.5, 2000.0),
                               cube.wind_at(44.5, 6.5, 2000.0), rtol=1e-5)


def test_cube_store_optional_fields_roundtrip(tmp_path):
    grib = _grib(tmp_path)
    assert save_cube_store(grib, _cube(temp=False, pressure=False))
    got = load_cube_store(grib)
    assert got is not None and got.temp_k is None and got.pressure_pa is None


def test_cube_store_stale_after_redownload(tmp_path):
    grib = _grib(tmp_path)
    save_cube_store(grib, _cube())
    grib.write_bytes(b"a re-downloaded, different file")
    assert load_cube_store(grib) is None


def test_cube_store_requires_source_present(tmp_path):
    grib = _grib(tmp_path)
    save_cube_store(grib, _cube())
    grib.unlink()
    assert load_cube_store(grib) is None


def test_cube_store_never_stores_projected_grids(tmp_path):
    grib = _grib(tmp_path)
    cube = _cube()
    cube.proj = lambda lat, lon: (lat, lon)
    assert not save_cube_store(grib, cube)
    assert not cube_store_dir(grib).exists()


# ---- cache weighting ---------------------------------------------------------

class _Host(_CubeCache):
    _CUBE_TTL_S = 900.0
    _CUBE_CACHE_MAX = 8
    _ABSENT_MAX = 8

    def __init__(self, budget: float):
        self._budget = budget
        self._init_cube_cache()

    def _cube_budget_bytes(self) -> float:
        return self._budget


def test_cache_weighs_mmapped_cubes_at_zero():
    """Mapped cubes are shared, kernel-reclaimable page cache - they must not
    evict each other out of a budget meant for anonymous RAM."""
    host = _Host(budget=100.0)      # far below one cube's arrays
    for i in range(3):
        cube = _cube()
        cube.mmapped = True
        assert host._cached_cube((f"m{i}",), lambda c=cube: c) is cube
    assert len(host._cubes) == 3
    assert host._cube_bytes == 0


def test_cache_never_evicts_the_active_pair():
    """A budget smaller than the working pair must not thrash: cubes touched
    within _CUBE_HOLD_S stay resident even over budget. Dropping them saves
    nothing - the next access re-decodes and evicts the partner in turn (the
    observed four-decodes-per-prediction live failure once one 0.25° float64
    cube outgrew cube_cache_mb on its own)."""
    host = _Host(budget=100.0)      # far below one cube's arrays
    a, b = _cube(), _cube()
    loads = {"n": 0}

    def load(c):
        loads["n"] += 1
        return c

    host._cached_cube(("a",), lambda: load(a))
    host._cached_cube(("b",), lambda: load(b))
    assert host._cached_cube(("a",), lambda: load(a)) is a
    assert host._cached_cube(("b",), lambda: load(b)) is b
    assert loads["n"] == 2          # the pair loaded once, never re-loaded
    assert host._cube_bytes == a.nbytes + b.nbytes


def test_cache_evicts_idle_cubes_to_budget():
    """The budget still bounds what sits idle: a cube past the hold window is
    trimmed on the next insert, while the fresh one is kept."""
    host = _Host(budget=100.0)
    a, b = _cube(), _cube()
    host._cached_cube(("a",), lambda: a)
    host._cached_cube(("b",), lambda: b)
    # a idles past the hold window (but inside the TTL lease)
    host._used_at[("a",)] -= _Host._CUBE_HOLD_S + 60.0
    host._cached_cube(("c",), lambda: _cube())
    assert ("a",) not in host._cubes
    assert ("b",) in host._cubes and ("c",) in host._cubes


def test_cache_count_backstop_applies_to_idle_mmapped():
    host = _Host(budget=float("inf"))
    for i in range(12):             # _CUBE_CACHE_MAX = 8
        cube = _cube()
        cube.mmapped = True
        host._cached_cube((f"m{i}",), lambda c=cube: c)
        # age each cube out of the hold window so the count cap can act
        host._used_at[(f"m{i}",)] -= _Host._CUBE_HOLD_S + 60.0
    assert len(host._cubes) == 8


# ---- pruning -----------------------------------------------------------------

def test_prune_removes_cube_sidecars_and_orphans(tmp_path):
    day_old = tmp_path / "20260607"
    fresh = tmp_path / "20260610"
    day_old.mkdir()
    fresh.mkdir()
    old_grib = day_old / "subset_a__gfs.t06z.pgrb2.0p25.f003"
    old_grib.write_bytes(b"old")
    save_cube_store(old_grib, _cube())
    (day_old / (old_grib.name + ".cube.lock")).touch()
    new_grib = fresh / "subset_b__gfs.t18z.pgrb2.0p25.f001"
    new_grib.write_bytes(b"new")
    save_cube_store(new_grib, _cube())
    # a sidecar whose GRIB is already gone (pruned by another product's sweep)
    orphan = fresh / "subset_c__gfs.t12z.pgrb2.0p50.f000.cube"
    orphan.mkdir()
    (orphan / "meta.json").write_text("{}")
    # a save interrupted mid-write by a killed worker
    stale_tmp = fresh / (new_grib.name + ".cube.tmp99999")
    stale_tmp.mkdir()
    (stale_tmp / "fields.npy").write_bytes(b"partial")
    two_h_ago = __import__("time").time() - 7200
    os.utime(stale_tmp, (two_h_ago, two_h_ago))
    # ...while one minutes old is another process's save in flight
    live_tmp = fresh / (new_grib.name + ".cube.tmp88888")
    live_tmp.mkdir()

    now = datetime(2026, 6, 10, 20, 0, tzinfo=timezone.utc)
    assert prune_grib_cache(tmp_path, keep_hours=48.0, now=now) == 1
    assert not old_grib.exists()
    assert not cube_store_dir(old_grib).exists()
    assert not (day_old / (old_grib.name + ".cube.lock")).exists()
    assert not orphan.exists()
    assert not stale_tmp.exists()
    assert live_tmp.exists()
    assert new_grib.exists()
    assert cube_store_dir(new_grib).exists()    # live sidecar kept


# ---- worker budget splitting -------------------------------------------------

def test_split_worker_budgets_divides_and_floors():
    cfg = Config()
    cfg.gfs.cube_cache_mb = 1024.0
    cfg.dem.tile_cache_mb = 2048.0
    out = split_worker_budgets(cfg, 4)
    assert out.gfs.cube_cache_mb == 256.0
    assert out.dem.tile_cache_mb == 512.0
    # floors keep a worker able to hold one cube / one tile...
    out = split_worker_budgets(cfg, 32)
    assert out.gfs.cube_cache_mb == 256.0
    assert out.dem.tile_cache_mb == 64.0
    # ...but never raise a budget above what was configured
    cfg.gfs.cube_cache_mb = 128.0
    cfg.dem.tile_cache_mb = 32.0
    out = split_worker_budgets(cfg, 8)
    assert out.gfs.cube_cache_mb == 128.0
    assert out.dem.tile_cache_mb == 32.0


def test_split_worker_budgets_is_a_deep_copy():
    cfg = Config()
    before = cfg.gfs.cube_cache_mb
    out = split_worker_budgets(cfg, 4)
    assert out.gfs is not cfg.gfs and out.dem is not cfg.dem
    out.gfs.cube_cache_mb = 1.0
    assert cfg.gfs.cube_cache_mb == before


# ---- failure handling ----------------------------------------------------------

def test_locked_degrades_when_flock_fails(tmp_path, monkeypatch, caplog):
    """ENOLCK (NFS without a lock daemon) must not fail the decode the lock
    only dedups - the body runs unlocked, with one warning."""
    import errno
    import fcntl

    def no_lock(fd, op):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", no_lock)
    monkeypatch.setattr(mmstore, "_lock_warned", False)
    ran = []
    with caplog.at_level("WARNING", logger="windfall.mmstore"):
        for _ in range(2):
            with mmstore.locked(tmp_path / "x.lock"):
                ran.append(True)
    assert ran == [True, True]
    assert sum("flock unavailable" in r.getMessage() for r in caplog.records) == 1


def test_cache_load_failure_is_retried_after_ttl():
    """A load that RAISED is no verdict on the file: the absent mark lapses
    and the next lookup retries - a None return stays remembered."""
    host = _Host(budget=float("inf"))
    calls = {"boom": 0, "none": 0}

    def boom():
        calls["boom"] += 1
        raise MemoryError("transient")

    def none():
        calls["none"] += 1
        return None

    assert host._cached_cube(("b",), boom) is None
    assert host._cached_cube(("b",), boom) is None     # within the retry window
    assert calls["boom"] == 1
    host._absent[("b",)] -= host._ABSENT_RETRY_S + 1   # window lapses
    cube = _cube()
    assert host._cached_cube(("b",), lambda: cube) is cube

    assert host._cached_cube(("n",), none) is None
    host._absent  # permanent mark: no retry-at time
    assert host._absent[("n",)] is None
    assert host._cached_cube(("n",), none) is None
    assert calls["none"] == 1


def test_cache_hard_limit_evicts_even_active_cubes():
    """Hosts keyed per flight area (HRRR) cap the resident set outright: the
    hold window must not let dozens of in-use pairs grow it without bound."""

    class Capped(_Host):
        def _cube_hard_limit_bytes(self):
            return 2.5 * _cube().nbytes

    host = Capped(budget=0.0)
    for k in "abcde":
        host._cached_cube((k,), lambda: _cube())
    assert host._cube_bytes <= 2.5 * _cube().nbytes + _cube().nbytes
    assert len(host._cubes) <= 3
    assert ("e",) in host._cubes            # the newest always lands


def test_split_worker_budgets_divides_hrrr_budget():
    cfg = Config()
    cfg.hrrr.cube_cache_mb = 1024.0
    assert split_worker_budgets(cfg, 4).hrrr.cube_cache_mb == 256.0
    assert split_worker_budgets(cfg, 32).hrrr.cube_cache_mb == 128.0
