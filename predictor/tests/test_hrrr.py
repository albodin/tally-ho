"""Tests for the HRRR source's pure pieces: the Lambert
projection, projected-grid WindCube sampling, HRRR-over-GFS composition, and
the wind-source factory. GRIB reading itself needs cfgrib + real files and is
exercised in deployment, like the GFS reader."""

import math
from datetime import datetime, timezone

import numpy as np
import pytest

from windfall.config import Config
from windfall.gfs import StaticGFSSource, WindCube, parse_grib_path
from windfall.hrrr import (
    CompositeWindSource,
    HerbieHRRRSource,
    LambertGrid,
    blend_fields,
    make_wind_source,
)
from windfall.profile import FlightProfile

WHEN = datetime(2026, 6, 9, 12, 0, tzinfo=timezone.utc)


def _hrrr_grid() -> LambertGrid:
    return LambertGrid.from_attrs({}, nx=1799, ny=1059)


# ---- Lambert projection ------------------------------------------------------

def test_lambert_anchor_is_first_gridpoint():
    g = _hrrr_grid()
    y, x = g.proj(21.138123, 237.280472)
    assert abs(y) < 1.0 and abs(x) < 1.0


def test_lambert_central_meridian_hits_grid_centre():
    # The HRRR grid is built symmetric about LoV (-97.5°): the centre column is
    # index (1799-1)/2 = 899; the standard parallel row lands near 529.
    g = _hrrr_grid()
    y, x = g.proj(38.5, -97.5)
    assert x / g.dx == pytest.approx(899.0, abs=0.5)
    assert y / g.dy == pytest.approx(529.0, abs=0.5)


def test_lambert_local_scale_is_true_at_standard_parallel():
    g = _hrrr_grid()
    y1, x1 = g.proj(38.5, -97.5)
    y2, x2 = g.proj(38.5 + 3000.0 / 111_195.0, -97.5)   # ~3 km due north
    assert (y2 - y1) == pytest.approx(3000.0, rel=0.001)
    assert abs(x2 - x1) < 1.0
    # east of the central meridian x grows, west it shrinks
    assert g.proj(38.5, -96.5)[1] > x1 > g.proj(38.5, -98.5)[1]


def test_lambert_lon_wrap():
    g = _hrrr_grid()
    # the same meridian expressed as 262.5 or -97.5 must project identically
    assert g.proj(40.0, 262.5) == pytest.approx(g.proj(40.0, -97.5))


def test_window_slices_cover_query_and_clamp():
    g = _hrrr_grid()
    ysl, xsl = g.window(40.6, -111.9, 3.0)     # Salt Lake City
    assert 0 <= ysl.start < ysl.stop <= g.ny
    assert 0 <= xsl.start < xsl.stop <= g.nx
    # the window must contain the query point itself
    y, x = g.proj(40.6, -111.9)
    assert ysl.start * g.dy <= y <= (ysl.stop - 1) * g.dy
    assert xsl.start * g.dx <= x <= (xsl.stop - 1) * g.dx
    # ±3° of latitude is ~666 km → roughly 222 rows plus margin, well clamped
    assert 150 < (ysl.stop - ysl.start) < 400
    # a corner query clamps instead of going out of range
    ysl2, xsl2 = g.window(21.2, -122.6, 3.0)
    assert ysl2.start == 0 and xsl2.start == 0


# ---- projected-grid WindCube -------------------------------------------------

def test_windcube_projected_sampling():
    # A 3x3 grid in projected metres; proj is a fake equirectangular mapping so
    # expected values are easy to compute. u varies linearly with x.
    def proj(lat, lon):
        return (lat * 1000.0, lon * 1000.0)

    y_axis = np.array([0.0, 1000.0, 2000.0])
    x_axis = np.array([0.0, 1000.0, 2000.0])
    heights = np.tile(np.array([0.0, 5000.0])[:, None, None], (1, 3, 3))
    u = np.zeros((2, 3, 3))
    u[:, :, 1] = 10.0
    u[:, :, 2] = 20.0
    v = np.ones_like(u)
    cube = WindCube.from_grid(valid_time=WHEN, lats=y_axis, lons=x_axis,
                              heights=heights, u=u, v=v, proj=proj)
    assert cube.wind_at(0.0, 1.0, 1000.0)[0] == pytest.approx(10.0)
    assert cube.wind_at(0.0, 0.5, 1000.0)[0] == pytest.approx(5.0)   # bilinear x
    assert cube.wind_at(1.5, 2.0, 0.0)[0] == pytest.approx(20.0)
    assert cube.wind_at(0.0, 2.0, 9999.0)[1] == pytest.approx(1.0)


# ---- HRRR-over-GFS composition -------------------------------------------------

def _const_field(u, v):
    return lambda lat, lon, alt, sim_t=0.0: (u, v)


def test_blend_fields_ramp():
    f = blend_fields(_const_field(10.0, 0.0), _const_field(0.0, 10.0),
                     ceiling_m=20_000.0, ramp_m=2_000.0)
    assert f(0, 0, 5_000.0) == (10.0, 0.0)            # HRRR below the ramp
    assert f(0, 0, 25_000.0) == (0.0, 10.0)           # GFS above the ceiling
    u, v = f(0, 0, 19_000.0)                          # half-way up the ramp
    assert u == pytest.approx(5.0) and v == pytest.approx(5.0)


def _profile_const(u, v, top=30_000.0, step=500.0):
    p = FlightProfile(bin_size_m=250.0)
    alt = 100.0
    while alt < top:
        p.add_sample(alt, u, v)
        alt += step
    return p


def test_composite_source_field_profile_and_filler():
    hrrr = StaticGFSSource(_profile_const(10.0, 0.0, top=20_000.0))
    gfs = StaticGFSSource(_profile_const(0.0, 10.0))
    src = CompositeWindSource(hrrr, gfs, ceiling_m=20_000.0, ramp_m=1_000.0)

    field = src.wind_field(40.0, -111.0, WHEN)
    assert field(40.0, -111.0, 5_000.0, 0.0)[0] == pytest.approx(10.0)
    assert field(40.0, -111.0, 25_000.0, 0.0)[1] == pytest.approx(10.0)

    prof = src.profile_at(40.0, -111.0, WHEN)
    assert prof.wind(5_000.0)[0] == pytest.approx(10.0)    # HRRR bins below
    assert prof.wind(25_000.0)[1] == pytest.approx(10.0)   # GFS bins above

    fill = src.wind_filler(40.0, -111.0, WHEN)
    assert fill(5_000.0)[0] == pytest.approx(10.0)
    assert fill(25_000.0)[1] == pytest.approx(10.0)


class _DrySource(StaticGFSSource):
    """A source with no data for the requested time."""

    def __init__(self):
        super().__init__(FlightProfile())

    def profile_at(self, lat, lon, when):
        return None

    def wind_field(self, lat, lon, when):
        return None

    def wind_filler(self, lat, lon, when):
        return None


def test_composite_degrades_when_either_side_is_dry():
    gfs = StaticGFSSource(_profile_const(0.0, 10.0))
    src = CompositeWindSource(_DrySource(), gfs, ceiling_m=20_000.0)
    assert src.wind_field(40, -111, WHEN)(0, 0, 5_000.0, 0.0)[1] == pytest.approx(10.0)
    assert src.profile_at(40, -111, WHEN).wind(5_000.0)[1] == pytest.approx(10.0)

    hrrr = StaticGFSSource(_profile_const(10.0, 0.0, top=20_000.0))
    src2 = CompositeWindSource(hrrr, _DrySource(), ceiling_m=20_000.0)
    assert src2.wind_field(40, -111, WHEN)(0, 0, 5_000.0, 0.0)[0] == pytest.approx(10.0)
    assert src2.profile_at(40, -111, WHEN).wind(5_000.0)[0] == pytest.approx(10.0)


# ---- inventory + factory --------------------------------------------------------

def test_parse_grib_path_hrrr_names():
    info = parse_grib_path("hrrr/20260609/subset_ab12__hrrr.t06z.wrfprsf03.grib2")
    assert info is not None
    assert info.cycle.hour == 6 and info.fxx == 3
    assert info.valid_time.hour == 9


def test_make_wind_source_matrix(tmp_path):
    cfg = Config()
    cfg.gfs.path = str(tmp_path / "gfs")
    cfg.hrrr.path = str(tmp_path / "hrrr")

    # nothing enabled → None
    assert make_wind_source(cfg) is None

    # HRRR enabled but path missing → still None
    cfg.hrrr.enabled = True
    assert make_wind_source(cfg) is None

    # HRRR alone
    (tmp_path / "hrrr").mkdir()
    src = make_wind_source(cfg)
    assert isinstance(src, HerbieHRRRSource)

    # both → composite with HRRR primary, honouring the configured ceiling
    cfg.gfs.enabled = True
    (tmp_path / "gfs").mkdir()
    cfg.hrrr.ceiling_m = 19_000.0
    src = make_wind_source(cfg)
    assert isinstance(src, CompositeWindSource)
    assert isinstance(src.primary, HerbieHRRRSource)
    assert src.ceiling_m == 19_000.0

    # GFS alone when HRRR is disabled again
    cfg.hrrr.enabled = False
    from windfall.gfs import HerbieGFSSource
    assert isinstance(make_wind_source(cfg), HerbieGFSSource)


def test_covers_gates_off_grid_lookups(tmp_path):
    # covers() is pure projection math on the canonical CONUS grid: it must
    # short-circuit _pair for off-grid flights (no inventory, no file scans,
    # no per-variable warning spam) while letting CONUS flights through.
    cfg = Config()
    cfg.hrrr.path = str(tmp_path)
    src = HerbieHRRRSource(cfg)

    assert src.covers(39.0, -98.0)          # Kansas
    assert src.covers(47.6, -122.3)         # Seattle
    assert not src.covers(47.15, 12.09)     # Austria (the log-spam case)
    assert not src.covers(-37.8, 144.9)     # Melbourne
    assert not src.covers(-90.0, 0.0)       # pole: projection blows up → False

    def boom():
        raise AssertionError("inventory must not be consulted off-grid")

    src._inventory = boom
    assert src._pair(WHEN, 47.15, 12.09) is None
    assert src.wind_field(47.15, 12.09, WHEN) is None


# ---- grid-relative winds -------------------------------------------------------

def test_lambert_rotation_is_cone_constant_times_longitude_offset():
    """Grid north only is true north on the central meridian; elsewhere the
    axes turn by n * (lon - lon0)."""
    g = _hrrr_grid()
    for lat, lon in ((38.5, -97.5), (40.0, -110.0), (30.0, -85.0), (35.0, -80.0)):
        y, x = g.proj(lat, lon)
        c, s = g.rotation(np.array([y]), np.array([x]))
        assert math.degrees(math.atan2(s[0, 0], c[0, 0])) == pytest.approx(
            math.degrees(g.n) * math.radians(lon + 97.5), abs=1e-6)
    y, x = g.proj(40.0, -110.0)
    c, s = g.rotation(np.array([y]), np.array([x]))
    assert math.degrees(math.atan2(s[0, 0], c[0, 0])) == pytest.approx(-7.78, abs=0.01)


def test_winds_to_earth_recovers_a_true_westerly():
    """HRRR stores u/v along the grid's own axes. A wind blowing due east
    12.5 degrees west of the central meridian, written the way the file would
    hold it, must come back as (10, 0) - read unrotated it points 8 degrees
    off."""
    from windfall.hrrr import winds_to_earth

    g = _hrrr_grid()
    lat, lon = 40.0, -110.0
    y0, x0 = g.proj(lat, lon)
    y1, x1 = g.proj(lat, lon + 0.01)               # a step due east on the earth
    east = math.atan2(y1 - y0, x1 - x0)            # ...as a direction on the grid
    ug, vg = 10.0 * math.cos(east), 10.0 * math.sin(east)
    assert vg == pytest.approx(-1.35, abs=0.02)    # what the engine used to fly on
    ys = np.array([y0 - 3000.0, y0, y0 + 3000.0])
    xs = np.array([x0 - 3000.0, x0, x0 + 3000.0])
    heights = np.tile(np.array([0.0, 5000.0])[:, None, None], (1, 3, 3))
    cube = WindCube.from_grid(valid_time=WHEN, lats=ys, lons=xs, heights=heights,
                              u=np.full((2, 3, 3), ug), v=np.full((2, 3, 3), vg),
                              proj=g.proj)
    winds_to_earth(cube, g)
    u, v = cube.wind_at(lat, lon, 1000.0)
    assert u == pytest.approx(10.0, abs=0.01) and v == pytest.approx(0.0, abs=0.01)

    # a file whose winds are already east/north is left alone
    earth = LambertGrid.from_attrs({"GRIB_uvRelativeToGrid": 0}, nx=1799, ny=1059)
    assert earth.uv_grid_relative is False
    cube2 = WindCube.from_grid(valid_time=WHEN, lats=ys, lons=xs, heights=heights,
                               u=np.full((2, 3, 3), 10.0), v=np.zeros((2, 3, 3)),
                               proj=earth.proj)
    winds_to_earth(cube2, earth)
    assert cube2.wind_at(lat, lon, 1000.0) == pytest.approx((10.0, 0.0))


class _BatchField:
    """A field with the batch protocol whose wind depends on altitude."""

    def __init__(self, k):
        self.k = k
        self.calls = 0

    def __call__(self, lat, lon, alt, sim_t=0.0):
        return (self.k * alt / 1000.0, -self.k)

    def batch_c(self, lats, lons, alts, sim_t=0.0, shared=False, grounds=None):
        self.calls += 1
        alts = np.asarray(alts, dtype=float)
        return self.k * alts / 1000.0 - 1j * self.k


def test_blend_fields_batch_matches_scalar_across_the_seam():
    """Ensembles sample the composite through .batch_c: same numbers as the
    scalar call below, inside and above the ramp, and only the side(s) a call
    actually needs are evaluated."""
    hrrr, gfs = _BatchField(1.0), _BatchField(3.0)
    f = blend_fields(hrrr, gfs, ceiling_m=20_000.0, ramp_m=2_000.0)
    alts = np.array([500.0, 17_999.0, 18_500.0, 19_500.0, 20_000.0, 26_000.0])
    z = np.zeros_like(alts)
    got = f.batch_c(z, z, alts, 0.0)
    for a, w in zip(alts, got):
        u, v = f(0.0, 0.0, float(a))
        assert w.real == pytest.approx(u) and w.imag == pytest.approx(v)
    u, v = f.batch(z, z, alts, 0.0, shared=True)
    assert np.allclose(u, got.real) and np.allclose(v, got.imag)
    hrrr.calls = gfs.calls = 0
    f.batch_c(z[:3], z[:3], np.array([900.0, 1000.0, 1100.0]), 0.0, shared=True)
    assert (hrrr.calls, gfs.calls) == (1, 0)       # wholly below the ramp
    f.batch_c(z[:2], z[:2], np.array([25_000.0, 26_000.0]), 0.0)
    assert (hrrr.calls, gfs.calls) == (1, 1)       # wholly above the ceiling

    # a side without the protocol: the blend stays scalar-only
    plain = blend_fields(_const_field(1.0, 0.0), gfs, 20_000.0, 2_000.0)
    assert not hasattr(plain, "batch_c")
